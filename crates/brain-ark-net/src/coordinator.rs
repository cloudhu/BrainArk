//! 协调器：单点定序、按目标分片路由、每 tick 一次屏障。
//!
//! 为什么要有协调器而不是全互联：定序必须是**唯一**的。浮点加法不满足结合律，
//! 同一条脉冲在两边以不同顺序落到同一层膜上，最低位就会不同。让一个进程握有
//! 全部脉冲的排序权，所有分片就都按同一条序列投递，单机与分布式才谈得上逐位一致。
//!
//! 代价是协调器成为带宽与延迟的瓶颈：每 tick 收全量、发全量。这条路径在
//! 神经元数上万、跨片投射稀疏时够用；再往上要走「按分片成对交换」而不是星形中继，
//! 那时仍需一个定序者，但可以只定序、不转发。

use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use brain_ark_chain::{ResultHasher, to_hex};
use brain_ark_core::{NeuronId, ShardMap};

use crate::protocol::{Firing, Message, PROTOCOL_VERSION, Spike};
use crate::transport::{NetError, read_message, tune, write_message};

/// 一次分布式运行的汇总。
#[derive(Debug, Clone)]
pub struct Summary {
    /// 推进的 tick 数。
    pub ticks: u64,
    /// 全网累计发放数。
    pub spikes: u64,
    /// 全网累计投递数。
    pub delivered: u64,
    /// 各分片神经元数。
    pub neurons: Vec<u32>,
    /// 墙钟耗时。
    ///
    /// 协调器上这是整轮运行的时间；分片上它从注册完成起算，**包含等待别片**的
    /// 时间，因此会明显大于协调器给出的同一轮耗时。要比较各片的计算量，看
    /// [`Summary::compute`]，不要看这个字段。
    pub elapsed: Duration,
    /// 跨分片投递的脉冲数。
    ///
    /// 这是「协同」的直接证据：为 0 说明各片各跑各的，分片只是把一个进程切成
    /// 几个互不相干的局部网络，扩出来的不是一颗更大的脑。
    pub cross: u64,
    /// 调度执行耗时，不含收发与等待。
    ///
    /// 只有分片会用上它；协调器不跑仿真，此值为零。这个数才反映各片真正分到
    /// 多少计算——按脑区分片时它往往极不均衡，而墙钟时间会把不均衡掩盖掉。
    pub compute: Duration,
    /// 发放序列的规范化哈希。
    ///
    /// 分片侧是本片自己的发放子序列，协调器侧是全网合并后的序列。它是算力凭证里
    /// 唯一无法事后伪造的字段：凭证的其余部分（神经元数、tick 区间）都由配置决定，
    /// 只有它取决于真的算过什么。
    pub result_hash: [u8; 32],
}

/// 启动协调器，等待 `map.len()` 个分片接入并推进 `ticks` 个 tick。
///
/// # Errors
///
/// 监听失败、分片握手不合规、对端断开或报文非法时返回错误。
pub fn serve(
    addr: &str,
    map: &ShardMap,
    ticks: u64,
    on_progress: impl FnMut(u64),
) -> Result<Summary, NetError> {
    let listener = TcpListener::bind(addr)?;
    serve_on(listener, map, ticks, on_progress)
}

/// 在已绑定的监听器上启动协调器。
///
/// 分开这一层是为了让测试能用系统分配的端口：先绑 0 号端口、再取实际端口，
/// 免得固定端口在并发测试或本机已有服务时撞车。
///
/// # Panics
///
/// 握手阶段已确认每个分片各接入一次，收尾处的 `expect` 因此不可达；
/// 若真被触发，说明上面的握手逻辑被改坏了。
///
/// # Errors
///
/// 分片握手不合规、对端断开或报文非法时返回错误。
pub fn serve_on(
    listener: TcpListener,
    map: &ShardMap,
    ticks: u64,
    mut on_progress: impl FnMut(u64),
) -> Result<Summary, NetError> {
    let shards = map.len();
    if shards == 0 {
        return Err(NetError::Protocol("分片数为 0".to_owned()));
    }

    let mut streams: Vec<Option<TcpStream>> = (0..shards).map(|_| None).collect();
    let mut neurons = vec![0_u32; shards];
    // 第一片报到时记下配置指纹，其余分片必须一致。
    let mut config: Option<u64> = None;
    for _ in 0..shards {
        let (mut stream, peer) = listener.accept()?;
        tune(&stream)?;
        let (protocol, index, declared, count, digest) = match read_message(&mut stream)? {
            Message::Hello {
                protocol,
                shard,
                shards,
                neurons,
                config,
            } => (protocol, shard, neurons, shards, config),
            other => {
                return Err(NetError::Protocol(format!(
                    "{peer} 的首条消息不是 Hello：{other:?}"
                )));
            }
        };
        if protocol != PROTOCOL_VERSION {
            let reason = format!("协议版本 {protocol} 与协调器 {PROTOCOL_VERSION} 不一致");
            let _ = write_message(
                &mut stream,
                &Message::Abort {
                    reason: reason.clone(),
                },
            );
            notify_pending(&mut streams, &reason);
            return Err(NetError::Protocol(reason));
        }
        match config {
            None => config = Some(digest),
            Some(expected) if expected == digest => {}
            Some(expected) => {
                // 两片拓扑不同却协议相容：这不会报错，只会让结果悄悄偏离单机。
                // 与其事后对着两份栅格找差异，不如在握手时拒绝。
                let reason = format!(
                    "分片 {index} 的配置指纹 {digest:#x} 与先到的 {expected:#x} 不一致；\
                     各分片的 --scale/--seed 必须相同"
                );
                let _ = write_message(
                    &mut stream,
                    &Message::Abort {
                        reason: reason.clone(),
                    },
                );
                notify_pending(&mut streams, &reason);
                return Err(NetError::Protocol(reason));
            }
        }
        if count as usize != shards {
            let reason = format!("分片声明总数 {count} 与协调器的 {shards} 不一致");
            let _ = write_message(
                &mut stream,
                &Message::Abort {
                    reason: reason.clone(),
                },
            );
            notify_pending(&mut streams, &reason);
            return Err(NetError::Protocol(reason));
        }
        let slot = usize::try_from(index)
            .map_err(|_| NetError::Protocol(format!("分片号 {index} 非法")))?;
        if slot >= shards {
            return Err(NetError::Protocol(format!("分片号 {index} 越界")));
        }
        if streams[slot].is_some() {
            let reason = format!("分片 {index} 重复接入");
            // 先回一句人话再断开：否则对端只看到「连接被重置」，得去翻协调器日志。
            let _ = write_message(
                &mut stream,
                &Message::Abort {
                    reason: reason.clone(),
                },
            );
            notify_pending(&mut streams, &reason);
            return Err(NetError::Protocol(reason));
        }
        neurons[slot] = declared;
        write_message(
            &mut stream,
            &Message::Welcome {
                shard: index,
                ticks,
            },
        )?;
        streams[slot] = Some(stream);
    }

    let mut streams: Vec<TcpStream> = streams
        .into_iter()
        .map(|stream| stream.expect("握手后每个分片都应有连接"))
        .collect();

    let started = Instant::now();
    let mut spikes_total = vec![0_u64; shards];
    let mut delivered_total = vec![0_u64; shards];
    let mut cross = 0_u64;
    // 逐片一份哈希器 + 一份全网哈希器。逐片那份专门用来复核各片自报的结果：
    // 协调器本来就要收下每一批发放，重算一遍不额外花时间，也不需要重跑仿真。
    let mut shard_hashers: Vec<ResultHasher> = (0..shards).map(|_| ResultHasher::new()).collect();
    let mut global = ResultHasher::new();
    // 每 tick 复用的缓冲。发放数在十万量级，逐 tick 新建两个 Vec 会成为可见开销。
    let mut shard_ids: Vec<u64> = Vec::new();
    let mut tick_ids: Vec<u64> = Vec::new();

    for tick in 0..ticks {
        let mut spikes: Vec<Spike> = Vec::new();
        let mut firings: Vec<Firing> = Vec::new();
        tick_ids.clear();

        for (index, stream) in streams.iter_mut().enumerate() {
            match read_message(stream)? {
                Message::Tick {
                    tick: reported,
                    spikes: mut batch,
                    firings: mut fires,
                    spikes_total: total,
                } => {
                    if reported != tick {
                        return Err(NetError::Protocol(format!(
                            "分片 {index} 报告 tick {reported}，协调器在 {tick}"
                        )));
                    }
                    spikes_total[index] = total;
                    shard_ids.clear();
                    shard_ids.extend(fires.iter().map(|firing| firing.id));
                    shard_ids.sort_unstable();
                    for &id in &shard_ids {
                        shard_hashers[index].push(tick, id);
                    }
                    tick_ids.extend_from_slice(&shard_ids);
                    spikes.append(&mut batch);
                    firings.append(&mut fires);
                }
                Message::Abort { reason } => {
                    return Err(NetError::Protocol(format!("分片 {index} 中止：{reason}")));
                }
                other => {
                    return Err(NetError::Protocol(format!(
                        "分片 {index} 在 tick {tick} 发来 {other:?}"
                    )));
                }
            }
        }

        // 全网序列按编号排序，与各片自己的顺序无关：这才是外部验证方能独立复算的
        // 规范序——他们拿到的是一份发放列表，不知道自己是怎么切片的。
        tick_ids.sort_unstable();
        for &id in &tick_ids {
            global.push(tick, id);
        }

        // 全局规范序。各分片随后按同一序列投递，跨机器的浮点累加顺序因此与单机一致。
        spikes.sort_unstable_by_key(|spike| (spike.pre, spike.index));

        let mut routed: Vec<Vec<Spike>> = vec![Vec::new(); shards];
        for spike in spikes {
            let owner = owner_of(map, spike.target)?;
            if owner_of(map, spike.pre)? != owner {
                cross += 1;
            }
            routed[owner].push(spike);
        }
        let mut remote_firings: Vec<Vec<Firing>> = vec![Vec::new(); shards];
        for firing in firings {
            let owner = owner_of(map, firing.id)?;
            for (index, bucket) in remote_firings.iter_mut().enumerate() {
                if index != owner {
                    bucket.push(firing);
                }
            }
        }

        for (index, stream) in streams.iter_mut().enumerate() {
            let reply = Message::Reply {
                tick,
                delivered: std::mem::take(&mut routed[index]),
                firings: std::mem::take(&mut remote_firings[index]),
            };
            write_message(stream, &reply)?;
        }

        on_progress(tick + 1);
    }

    for (index, stream) in streams.iter_mut().enumerate() {
        write_message(stream, &Message::Done)?;
        match read_message(stream)? {
            Message::Finished {
                spikes_total: total,
                delivered,
                neurons: declared,
                result_hash,
                ..
            } => {
                // 自报哈希与协调器按收到的发放复算的值必须一致。这一步不花额外
                // 计算——数据早在手上——但它把「凭证里的结果」绑到了「实际发生的事」。
                // 少了它，一片可以跑得敷衍、报得漂亮，而账本看不出任何异常。
                let expected = shard_hashers[index].finish();
                if result_hash != expected {
                    return Err(NetError::Protocol(format!(
                        "分片 {index} 自报结果哈希 {} 与协调器复算的 {} 不符",
                        to_hex(&result_hash),
                        to_hex(&expected)
                    )));
                }
                if declared != neurons[index] {
                    return Err(NetError::Protocol(format!(
                        "分片 {index} 接入时报 {neurons} 个神经元，收尾时报 {declared} 个",
                        neurons = neurons[index]
                    )));
                }
                spikes_total[index] = total;
                delivered_total[index] = delivered;
            }
            other => {
                return Err(NetError::Protocol(format!(
                    "分片 {index} 收尾报告异常：{other:?}"
                )));
            }
        }
    }

    Ok(Summary {
        ticks,
        spikes: spikes_total.iter().sum(),
        delivered: delivered_total.iter().sum(),
        neurons,
        cross,
        elapsed: started.elapsed(),
        // 协调器不跑仿真，这里没有「计算耗时」可言。
        compute: Duration::ZERO,
        result_hash: global.finish(),
    })
}

/// 把中止原因告诉已经接入的分片。
///
/// 不这么做，无辜的分片只会收到「连接被重置」，而真正的原因（同伴配错了规模）
/// 只留在协调器日志里——排障的人得同时看 N 个窗口才能拼出来。
fn notify_pending(streams: &mut [Option<TcpStream>], reason: &str) {
    for stream in streams.iter_mut().flatten() {
        let _ = write_message(
            stream,
            &Message::Abort {
                reason: reason.to_owned(),
            },
        );
    }
}

/// 按编号里的脑区槽位判断归属。
fn owner_of(map: &ShardMap, id: u64) -> Result<usize, NetError> {
    map.owner_of_slot(NeuronId(id).slot())
        .ok_or_else(|| NetError::Protocol(format!("目标 {id} 的脑区不属于任何分片")))
}
