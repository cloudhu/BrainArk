//! 分片驱动：把一次 tick 拆成「前半段 → 同步 → 后半段」。
//!
//! 同步点卡在 `integrate_and_fire` 与 `apply_plasticity` 之间，不是随手选的：
//!
//! - 放在发放之后，是因为脉冲要等本 tick 的发放结果才产生；
//! - 放在可塑性之前，是因为跨片 STDP 需要别片**本 tick** 的突触后放电时间。
//!   若等整条链跑完再同步，对端的发放要下一 tick 才可见，权重更新晚一拍，
//!   轨迹就与单机分叉——而这类偏差只表现为「分布式数值略有不同」，极难归因。
//!
//! 每 tick 只有一次往返，因为回执里同时装了下一 tick 要投递的脉冲和本 tick
//! 别片的放电时间。传导延迟至少 1 tick，恰好够一次往返。
//!
//! **上行的只有跨片脉冲。** 目标就在本片的脉冲留在本地缓冲区，等回执到了再与
//! 跨片脉冲合并、按 `(pre, index)` 排序后投递——排序之后的顺序与「全部上行再
//! 下发」完全相同（同一批键的两种排序方式），但本片内的连接不再占用带宽。
//! 这一步很关键：按脑区连续切时跨片往往不到三成，却曾让全部脉冲都走一遍网络。

use std::net::TcpStream;
use std::time::{Duration, Instant};

use bevy_app::App;
use brain_ark_chain::ResultHasher;
use brain_ark_core::{
    Activity, BrainClock, BrainConfig, IdRegistry, Metrics, NeuronId, PendingSpike, RemoteActivity,
    ShardHeadSchedule, ShardTailSchedule, SpikeQueue, SpikeRouting, Stimulus, StimulusQueue,
    Target,
};

use crate::coordinator::Summary;
use crate::protocol::{Firing, Message, PROTOCOL_VERSION, Spike};
use crate::transport::{NetError, read_message, tune, write_message};

/// 刺激计划。
///
/// 刺激不在网络上广播，而是各分片按同一份计划各自注入：`sense_stimuli` 只对
/// 本片拥有的感觉神经元起作用，因此「同一计划、不同分片」等价于「全网广播」，
/// 却省掉一条每 tick 都要同步的消息，也不会因为广播顺序不同而引入差异。
#[derive(Debug, Clone, Default)]
pub struct Plan {
    /// 要注入的刺激；`None` 表示不刺激。
    pub stimulus: Option<Stimulus>,
    /// 每隔多少 tick 重注一次。必须大于 0。
    pub period: u64,
}

impl Plan {
    /// 以固定周期重注同一刺激。
    #[must_use]
    pub fn periodic(stimulus: Stimulus, period: u64) -> Self {
        Self {
            stimulus: Some(stimulus),
            period: period.max(1),
        }
    }
}

/// 一个已连接的分片终端。
#[derive(Debug)]
pub struct Shard {
    stream: TcpStream,
    index: u32,
    shards: u32,
}

impl Shard {
    /// 连接协调器。
    ///
    /// # Errors
    ///
    /// 连接失败时返回错误。
    pub fn connect(addr: &str, index: u32, shards: u32) -> Result<Self, NetError> {
        let stream = TcpStream::connect(addr)?;
        tune(&stream)?;
        Ok(Self {
            stream,
            index,
            shards,
        })
    }

    /// 完成握手并推进 `ticks` 个 tick。
    ///
    /// # Errors
    ///
    /// 握手被拒、对端断开或报文异常时返回错误。
    pub fn run(
        mut self,
        app: &mut App,
        ticks: u64,
        plan: &Plan,
        config: &BrainConfig,
    ) -> Result<Summary, NetError> {
        let neurons = app.world().resource::<IdRegistry>().len() as u32;
        write_message(
            &mut self.stream,
            &Message::Hello {
                protocol: PROTOCOL_VERSION,
                shard: self.index,
                shards: self.shards,
                neurons,
                config: config.digest(),
            },
        )?;

        let planned = match read_message(&mut self.stream)? {
            Message::Welcome { ticks, .. } => ticks,
            Message::Abort { reason } => {
                return Err(NetError::Protocol(format!("协调器拒绝接入：{reason}")));
            }
            other => {
                return Err(NetError::Protocol(format!("握手回执异常：{other:?}")));
            }
        };
        if planned != 0 && planned != ticks {
            return Err(NetError::Protocol(format!(
                "协调器计划 {planned} 个 tick，分片却要跑 {ticks} 个"
            )));
        }

        // 从这一刻起，脉冲不再直接进本地队列，而是交给协调器定序。
        app.world_mut().resource_mut::<SpikeQueue>().routing = SpikeRouting::Sequenced;

        let started = Instant::now();
        // 只累计调度本身的时间：如果把收发与等待也算进来，各片的数字就等于
        // 「谁先接入谁最久」，与它实际承担的计算量无关。
        let mut compute = Duration::ZERO;
        let mut cross = 0_u64;
        let mut hasher = ResultHasher::new();
        for tick in 0..ticks {
            if let Some(stimulus) = &plan.stimulus
                && plan.period > 0
                && tick % plan.period == 0
            {
                app.world_mut()
                    .resource_mut::<StimulusQueue>()
                    .pending
                    .push(stimulus.clone());
            }

            let clock = Instant::now();
            app.world_mut().run_schedule(ShardHeadSchedule);
            compute += clock.elapsed();

            let (spikes, mut local, firings, outward) = collect(app);
            cross += outward;
            hash_firings(&mut hasher, tick, &firings);
            let spikes_total = app.world().resource::<Metrics>().total_spikes;
            write_message(
                &mut self.stream,
                &Message::Tick {
                    tick,
                    spikes,
                    firings,
                    spikes_total,
                },
            )?;

            match read_message(&mut self.stream)? {
                Message::Reply {
                    tick: reported,
                    delivered,
                    firings,
                } => {
                    if reported != tick {
                        return Err(NetError::Protocol(format!(
                            "回执 tick {reported} 与本地 {tick} 不一致"
                        )));
                    }
                    // 先记别片放电（后半段要用），再补投脉冲（下一 tick 用）。
                    record(app, &firings);
                    // 跨片脉冲与本地脉冲一起排序：两者是同一批键的两个子集，
                    // 合并后排序与「全部上行再下发」得到的序列逐项相同。
                    let mut merged = delivered;
                    merged.append(&mut local);
                    merged.sort_unstable_by_key(|spike| (spike.pre, spike.index));
                    inject(app, &merged);
                }
                Message::Abort { reason } => {
                    return Err(NetError::Protocol(format!("协调器中止：{reason}")));
                }
                other => {
                    return Err(NetError::Protocol(format!("回执异常：{other:?}")));
                }
            }

            let clock = Instant::now();
            app.world_mut().run_schedule(ShardTailSchedule);
            compute += clock.elapsed();
        }

        match read_message(&mut self.stream)? {
            Message::Done => {}
            Message::Abort { reason } => {
                return Err(NetError::Protocol(format!("协调器中止：{reason}")));
            }
            other => return Err(NetError::Protocol(format!("收尾指令异常：{other:?}"))),
        }

        let metrics = *app.world().resource::<Metrics>();
        let tick = app.world().resource::<BrainClock>().tick;
        let neurons = app.world().resource::<IdRegistry>().len() as u32;
        let result_hash = hasher.finish();
        write_message(
            &mut self.stream,
            &Message::Finished {
                tick,
                spikes_total: metrics.total_spikes,
                delivered: metrics.delivered,
                neurons,
                result_hash,
            },
        )?;

        Ok(Summary {
            ticks: tick,
            spikes: metrics.total_spikes,
            delivered: metrics.delivered,
            neurons: vec![neurons],
            cross,
            elapsed: started.elapsed(),
            compute,
            result_hash,
        })
    }
}

/// 把本 tick 的发放按编号排序后喂进哈希。
///
/// 必须先排序：`collect` 遍历 ECS 查询，拿到的顺序由原型布局决定，不是编号序。
/// 直接把那个顺序喂进去，同一份计算在不同进程上会得到不同的哈希——而结果哈希的
/// 全部意义就是「同配置、同区间、逐位相同」。
fn hash_firings(hasher: &mut ResultHasher, tick: u64, firings: &[Firing]) {
    let mut ids: Vec<u64> = firings.iter().map(|firing| firing.id).collect();
    ids.sort_unstable();
    for id in ids {
        hasher.push(tick, id);
    }
}

/// 取出本 tick 的脉冲与会发放。
///
/// 返回值依次是：需要上行的跨片脉冲、留待本地投递的脉冲、本 tick 发放、
/// 以及跨片脉冲数。最后这一项由分片自己数出来，全部相加应当等于协调器统计的
/// 跨片总数——两处口径独立，正好互相校验。
fn collect(app: &mut App) -> (Vec<Spike>, Vec<Spike>, Vec<Firing>, u64) {
    let time = app.world().resource::<BrainClock>().time;
    let world = app.world_mut();

    let outbound = std::mem::take(&mut world.resource_mut::<SpikeQueue>().outbound);
    let mut remote = Vec::with_capacity(outbound.len() / 4 + 1);
    let mut local = Vec::with_capacity(outbound.len());
    {
        let registry = world.resource::<IdRegistry>();
        for emission in outbound {
            let (target, is_remote) = match emission.target {
                Target::Local(entity) => match registry.id(entity) {
                    Some(id) => (id.0, false),
                    // 本地目标没有编号，说明它是绕过建网流程塞进来的实体。
                    // 静默丢弃会让它「活着但从不影响别人」，比直接报错更难发现。
                    None => continue,
                },
                Target::Remote(id) => (id.0, true),
            };
            let spike = Spike {
                pre: emission.pre.0,
                index: emission.index,
                target,
                charge: emission.charge,
                inhibitory: emission.inhibitory,
                arrive_at: emission.arrive_at,
            };
            if is_remote {
                remote.push(spike);
            } else {
                local.push(spike);
            }
        }
    }

    let mut firings = Vec::new();
    let mut query = world.query::<(&NeuronId, &Activity)>();
    for (id, activity) in query.iter(world) {
        // 按位比较而不是 `==`：这里的「同一 tick」指的是同一个 `clock.time`
        // 被原样写回，要求逐位相同；用近似容差反而会漏掉应当算作本 tick 的发放。
        if activity
            .last_spike()
            .is_some_and(|fired| fired.to_bits() == time.to_bits())
        {
            firings.push(Firing { id: id.0, time });
        }
    }
    let remote_count = remote.len() as u64;
    (remote, local, firings, remote_count)
}

/// 把协调器定序后的脉冲补进本地队列。
///
/// 追加到队尾而不是插到队头：本地队列此刻只剩下上一 tick 未能投递的脉冲，
/// 与单机在同一时刻的队列内容一致，顺序也一致。
fn inject(app: &mut App, delivered: &[Spike]) {
    if delivered.is_empty() {
        return;
    }
    let world = app.world_mut();
    let mut pending = Vec::with_capacity(delivered.len());
    {
        let registry = world.resource::<IdRegistry>();
        for spike in delivered {
            if let Some(entity) = registry.entity(NeuronId(spike.target)) {
                pending.push(PendingSpike::with_kind(
                    entity,
                    spike.charge,
                    spike.inhibitory,
                    spike.arrive_at,
                ));
            }
        }
    }
    world.resource_mut::<SpikeQueue>().pending.extend(pending);
}

/// 记录别片本 tick 的发放，供跨片 STDP 使用。
fn record(app: &mut App, firings: &[Firing]) {
    let mut remote = app.world_mut().resource_mut::<RemoteActivity>();
    for firing in firings {
        remote.record(NeuronId(firing.id), firing.time);
    }
}
