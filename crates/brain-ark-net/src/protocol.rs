//! 协调器与分片之间的报文。
//!
//! 一个 tick 只有一来一回两条消息：
//!
//! - 分片 → 协调器：`Tick`，带上本 tick 发放产生的脉冲与放电时间；
//! - 协调器 → 分片：`Reply`，带上**全局定序后**、目标落在本片的那批脉冲，
//!   以及别片本 tick 的放电时间（供跨片 STDP 结算）。
//!
//! 为什么放电时间要和脉冲挤在同一次往返里：跨片 STDP 若晚一拍结算，权重轨迹会
//! 与单机分叉；而脉冲本身有 1–2 tick 的传导延迟，正好够一次往返。把两者合并，
//! 每 tick 只付一次网络延迟。
//!
//! 顺序不依赖到达顺序：`Reply.delivered` 已由协调器按 `(pre, index)` 排好，
//! 分片照单投递即可。

use crate::wire::{Reader, Writer};

/// 协议版本。两端不一致时直接拒绝，而不是带着偏移跑完全程。
///
/// 2：`Hello` 增加配置指纹。旧分片连上新协调器会被版本号挡住，
/// 不会出现「字段错位却解出合理数字」。
/// 3：`Finished` 增加结果哈希，由协调器逐片复核。
pub const PROTOCOL_VERSION: u16 = 3;

/// 线路上的一条脉冲。目标只以全局编号出现。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spike {
    /// 突触前编号。
    pub pre: u64,
    /// 突触在出站列表中的下标，用于定序。
    pub index: u32,
    /// 突触后编号。
    pub target: u64,
    /// 电荷或电导强度。
    pub charge: f32,
    /// 是否抑制性。
    pub inhibitory: bool,
    /// 到达时间（s）。
    pub arrive_at: f32,
}

/// 一次发放。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Firing {
    /// 神经元编号。
    pub id: u64,
    /// 发放时刻（s）。
    pub time: f32,
}

/// 报文。
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    /// 分片上线。
    Hello {
        /// 协议版本。
        protocol: u16,
        /// 分片下标。
        shard: u32,
        /// 分片总数。
        shards: u32,
        /// 本片神经元数。
        neurons: u32,
        /// 建网配置的指纹，见 `BrainConfig::digest`。
        ///
        /// 各分片独立构造拓扑，参数写错不会自己暴露：协议仍然相容，全程不报错，
        /// 结果只是「和单机差一点」。协调器比对所有分片的指纹，把它变成一次明确的拒绝。
        config: u64,
    },
    /// 协调器确认。
    Welcome {
        /// 分片下标。
        shard: u32,
        /// 计划推进的 tick 数；0 表示由分片自行决定。
        ticks: u64,
    },
    /// 分片本 tick 的产出。
    Tick {
        /// tick 序号。
        tick: u64,
        /// 待定序的脉冲。
        spikes: Vec<Spike>,
        /// 本 tick 发放过的神经元。
        firings: Vec<Firing>,
        /// 本片累计发放数。
        spikes_total: u64,
    },
    /// 协调器定序后的回执。
    Reply {
        /// tick 序号。
        tick: u64,
        /// 目标落在本片、已按规范序排好的脉冲。
        delivered: Vec<Spike>,
        /// 别片本 tick 的放电时间。
        firings: Vec<Firing>,
    },
    /// 协调器通知收尾。
    Done,
    /// 分片收尾报告。
    Finished {
        /// 最终 tick。
        tick: u64,
        /// 累计发放数。
        spikes_total: u64,
        /// 累计投递数。
        delivered: u64,
        /// 本片神经元数。
        neurons: u32,
        /// 本片发放序列的规范化哈希。
        ///
        /// 协调器每 tick 都收到了这批发放，因此能自己重算一遍再比对——这是**零成本**
        /// 的核对，不需要重跑仿真。它挡住的是"凭证里的结果与实际跑出来的不符"，
        /// 挡不住"根本没跑"：后者只有抽查重算才能发现。
        result_hash: [u8; 32],
    },
    /// 任一端出错，对面据此收尾。
    Abort {
        /// 原因。
        reason: String,
    },
}

impl Message {
    /// 编码为载荷。
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut writer = Writer::with_capacity(64);
        match self {
            Self::Hello {
                protocol,
                shard,
                shards,
                neurons,
                config,
            } => {
                writer.u8(1);
                // u16 单独写：版本号只会用到很小，但留足空间不亏。
                writer.u32(u32::from(*protocol));
                writer.u32(*shard);
                writer.u32(*shards);
                writer.u32(*neurons);
                writer.u64(*config);
            }
            Self::Welcome { shard, ticks } => {
                writer.u8(2);
                writer.u32(*shard);
                writer.u64(*ticks);
            }
            Self::Tick {
                tick,
                spikes,
                firings,
                spikes_total,
            } => {
                writer.u8(3);
                writer.u64(*tick);
                writer.u32(spikes.len() as u32);
                for spike in spikes {
                    writer.u64(spike.pre);
                    writer.u32(spike.index);
                    writer.u64(spike.target);
                    writer.f32(spike.charge);
                    writer.bool(spike.inhibitory);
                    writer.f32(spike.arrive_at);
                }
                writer.u32(firings.len() as u32);
                for firing in firings {
                    writer.u64(firing.id);
                    writer.f32(firing.time);
                }
                writer.u64(*spikes_total);
            }
            Self::Reply {
                tick,
                delivered,
                firings,
            } => {
                writer.u8(4);
                writer.u64(*tick);
                writer.u32(delivered.len() as u32);
                for spike in delivered {
                    writer.u64(spike.pre);
                    writer.u32(spike.index);
                    writer.u64(spike.target);
                    writer.f32(spike.charge);
                    writer.bool(spike.inhibitory);
                    writer.f32(spike.arrive_at);
                }
                writer.u32(firings.len() as u32);
                for firing in firings {
                    writer.u64(firing.id);
                    writer.f32(firing.time);
                }
            }
            Self::Done => writer.u8(5),
            Self::Finished {
                tick,
                spikes_total,
                delivered,
                neurons,
                result_hash,
            } => {
                writer.u8(6);
                writer.u64(*tick);
                writer.u64(*spikes_total);
                writer.u64(*delivered);
                writer.u32(*neurons);
                writer.bytes(result_hash);
            }
            Self::Abort { reason } => {
                writer.u8(7);
                writer.str(reason);
            }
        }
        writer.into_inner()
    }

    /// 从载荷解码。
    ///
    /// # Errors
    ///
    /// 标签未知、字段缺失或尾部有多余字节时返回错误。
    pub fn decode(payload: &[u8]) -> Result<Self, String> {
        let mut reader = Reader::new(payload);
        let tag = reader.u8().map_err(str::to_owned)?;
        let message = match tag {
            1 => Self::Hello {
                protocol: reader.u32().map_err(str::to_owned)? as u16,
                shard: reader.u32().map_err(str::to_owned)?,
                shards: reader.u32().map_err(str::to_owned)?,
                neurons: reader.u32().map_err(str::to_owned)?,
                config: reader.u64().map_err(str::to_owned)?,
            },
            2 => Self::Welcome {
                shard: reader.u32().map_err(str::to_owned)?,
                ticks: reader.u64().map_err(str::to_owned)?,
            },
            3 => Self::Tick {
                tick: reader.u64().map_err(str::to_owned)?,
                spikes: read_spikes(&mut reader)?,
                firings: read_firings(&mut reader)?,
                spikes_total: reader.u64().map_err(str::to_owned)?,
            },
            4 => Self::Reply {
                tick: reader.u64().map_err(str::to_owned)?,
                delivered: read_spikes(&mut reader)?,
                firings: read_firings(&mut reader)?,
            },
            5 => Self::Done,
            6 => Self::Finished {
                tick: reader.u64().map_err(str::to_owned)?,
                spikes_total: reader.u64().map_err(str::to_owned)?,
                delivered: reader.u64().map_err(str::to_owned)?,
                neurons: reader.u32().map_err(str::to_owned)?,
                result_hash: read_hash(&mut reader)?,
            },
            7 => Self::Abort {
                reason: reader.str().map_err(str::to_owned)?.to_owned(),
            },
            other => return Err(format!("未知报文标签 {other}")),
        };
        reader.finish().map_err(str::to_owned)?;
        Ok(message)
    }
}

fn read_spikes(reader: &mut Reader<'_>) -> Result<Vec<Spike>, String> {
    reader
        .list(|reader| {
            Ok(Spike {
                pre: reader.u64()?,
                index: reader.u32()?,
                target: reader.u64()?,
                charge: reader.f32()?,
                inhibitory: reader.bool()?,
                arrive_at: reader.f32()?,
            })
        })
        .map_err(str::to_owned)
}

/// 读一个 32 字节的哈希。
///
/// 线路上的字节串带长度前缀，所以这里必须显式核对长度。不核对的话，一个零长度
/// 字段会被悄悄补成零哈希——而全零恰好是「什么都没发生」的合法取值，于是一个
/// 编码错误会伪装成一次干净的空运行。
fn read_hash(reader: &mut Reader<'_>) -> Result<[u8; 32], String> {
    reader
        .bytes()
        .map_err(str::to_owned)?
        .try_into()
        .map_err(|_| "结果哈希的长度不是 32 字节".to_owned())
}

fn read_firings(reader: &mut Reader<'_>) -> Result<Vec<Firing>, String> {
    reader
        .list(|reader| {
            Ok(Firing {
                id: reader.u64()?,
                time: reader.f32()?,
            })
        })
        .map_err(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spike() -> Spike {
        Spike {
            pre: 0x0000_0001_0000_0002,
            index: 17,
            target: 0x0000_0005_0000_0009,
            charge: -9.5,
            inhibitory: true,
            arrive_at: 0.037,
        }
    }

    #[test]
    fn tick_roundtrip_is_bit_exact() {
        let message = Message::Tick {
            tick: 42,
            spikes: vec![spike(), spike()],
            firings: vec![Firing { id: 7, time: 0.016 }],
            spikes_total: 9001,
        };
        let decoded = Message::decode(&message.encode()).expect("解码失败");
        assert_eq!(message, decoded);
        // 浮点必须逐位相同，不能只比近似值。
        let Message::Tick { spikes, .. } = decoded else {
            panic!("类型变了");
        };
        assert_eq!(spikes[0].charge.to_bits(), (-9.5_f32).to_bits());
        assert_eq!(spikes[0].arrive_at.to_bits(), 0.037_f32.to_bits());
    }

    #[test]
    fn all_variants_roundtrip() {
        let messages = vec![
            Message::Hello {
                protocol: PROTOCOL_VERSION,
                shard: 1,
                shards: 3,
                neurons: 41,
                config: 0xabcd_1234,
            },
            Message::Welcome {
                shard: 1,
                ticks: 200,
            },
            Message::Reply {
                tick: 9,
                delivered: vec![spike()],
                firings: vec![],
            },
            Message::Done,
            Message::Finished {
                tick: 200,
                spikes_total: 12,
                delivered: 34,
                neurons: 56,
                result_hash: [7; 32],
            },
            Message::Abort {
                reason: "对端超时".to_owned(),
            },
        ];
        for message in messages {
            assert_eq!(
                Message::decode(&message.encode()).expect("解码失败"),
                message,
                "往返不一致: {message:?}"
            );
        }
    }

    #[test]
    fn unknown_tag_is_rejected() {
        assert!(Message::decode(&[99]).is_err());
    }

    #[test]
    fn truncated_message_is_rejected() {
        let bytes = Message::Tick {
            tick: 1,
            spikes: vec![spike()],
            firings: vec![],
            spikes_total: 1,
        }
        .encode();
        for cut in 1..bytes.len() {
            assert!(
                Message::decode(&bytes[..cut]).is_err(),
                "截到 {cut} 字节仍被接受，解码器读越界了"
            );
        }
    }
}
