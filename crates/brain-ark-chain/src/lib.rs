//! 脑舟算力账本：账户、算力凭证、账本与乐观验证。
//!
//! 设计文档见 `docs/design/token-economy.md`。这里只实现其中标记为「可实现」的第一层：
//! 账户与签名、算力计量、账本状态机、随机抽查判定。
//!
//! 三条边界是刻意的，不该被后来的改动悄悄突破：
//!
//! 1. **账本不认识神经网络。** 本 crate 不依赖 `brain-ark-core`；计量层是唯一的接缝，
//!    它把一次仿真运行翻译成一份可验证的凭证。
//! 2. **奖励金额不接受自填。** 由协议按凭证折算，账本只做核对。
//! 3. **不做共识与网络。** 单写入者是 v1 的明确选择，接口留给上层。

pub mod account;
pub mod block;
pub mod emission;
pub mod encode;
pub mod error;
pub mod ledger;
pub mod meter;
pub mod tx;
pub mod verify;

pub use account::{Account, AccountId, SECRET_KEY_LEN, verify, verify_as};
pub use block::{Block, BlockHeader, merkle_root};
pub use emission::{emitted_until, epoch_reward, supply_ceiling};
pub use encode::{Decode, Decoder, Encode, from_hex, to_hex};
pub use error::ChainError;
pub use ledger::{AccountState, Ledger};
pub use meter::{
    Aggregate, ComputeReceipt, MAX_SHARDS, NEURON_TICKS_PER_UNIT, ResultHasher, Share, WorkOrder,
    aggregate, result_hash,
};
pub use tx::{Transaction, TxBody};
pub use verify::{AuditPolicy, Verdict, judge};
