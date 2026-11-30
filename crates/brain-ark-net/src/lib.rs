//! Brain Ark 的跨终端通信层。
//!
//! 目标不是让单个大脑跑得更快，而是让多个终端连成一颗**更大**的脑：单机受
//! 内存与单步时间限制，容量只能靠加机器。为此本层只做三件事：
//!
//! 1. **稳定身份**：神经元以 [`brain_ark_core::NeuronId`] 寻址，跨进程可辨；
//! 2. **单点定序**：所有脉冲经协调器排成一条规范序，投递顺序与单机一致；
//! 3. **每 tick 一次屏障**：严格 lockstep，宁可慢，也要可复现。
//!
//! 每轮结束还要交出一份**可复核的结果哈希**。这不是附加功能：链上按算力计酬时，
//! 「跑了多少」若靠客户端自己报，账本毫无意义；而本层的 lockstep 恰好保证了
//! 同配置、同区间必然逐位相同，于是哈希可以被验证方独立复算。所以本层依赖
//! `brain-ark-chain` 取那一份哈希定义——**同一个概念只能有一处实现**，两边各写
//! 一份是把「签名对不上」变成幽灵故障的最短路径。反过来账本不依赖本层。
//!
//! 一条必须说清楚的话：分布式**不会**让每 tick 更快。每 tick 至少一次往返，
//! 神经元少的时候它一定比单机慢。它的收益要到「单机装不下」的规模才出现，
//! 而届时的瓶颈会从算力转到跨片脉冲量——所以分区要按脑区切，让跨片投射稀疏，
//! 而不是把一片脑区劈成八份。

pub mod coordinator;
pub mod protocol;
pub mod shard;
pub mod transport;
pub mod wire;

pub use coordinator::{Summary, serve, serve_on};
pub use protocol::{Firing, Message, PROTOCOL_VERSION, Spike};
pub use shard::{Plan, Shard};
pub use transport::NetError;
