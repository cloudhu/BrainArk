//! 算力计量：把"跑了一段仿真"翻译成"一份可验证的凭证"。
//!
//! 这里是账本与神经网络之间唯一的接缝。本 crate 不依赖 `brain-ark-core`：
//! `WorkOrder` 只记录配置指纹与 tick 区间，`result_hash` 由调用方按规范序喂入，
//! 结果的物理含义留在上层。这样账本可以独立测试，也不会被仿真内部结构绑死。
//!
//! **计酬锚定 `neuron-ticks`，不锚定墙钟时间。** 墙钟可以被 `sleep`、被降频、
//! 被后台任务注水；而"神经元数 × tick 数"由配置和结果共同约束，验证方可以精确复算。

use crate::account::{Account, AccountId, PUBLIC_KEY_LEN, SIGNATURE_LEN, verify_as};
use crate::encode::{Encode, put_fixed, put_u32, put_u64};
use crate::error::ChainError;

/// 多少 `neuron-ticks` 折算一个奖励单位。
///
/// 取整是**向下**的，且允许结果为 0。理由：如果不足一个单位也给 1，那么把同一份
/// 工作量拆成一千份就能领一千次——拆分成了印钞机。向下取整让拆分无收益。
pub const NEURON_TICKS_PER_UNIT: u64 = 1_000_000;

/// 一段被完整执行的仿真区间。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkOrder {
    /// `BrainConfig::digest()`。绑定拓扑、规模与种子。
    pub config_digest: u64,
    /// 起始 tick（含）。
    pub tick_start: u64,
    /// 结束 tick（不含）。
    pub tick_end: u64,
    /// 整脑神经元数。
    pub neuron_total: u32,
}

impl WorkOrder {
    /// 检查区间与规模是否合法。
    ///
    /// # Errors
    ///
    /// 区间为空或反向、神经元数为 0 时返回 [`ChainError::InvalidParameter`]。
    pub fn validate(&self) -> Result<(), ChainError> {
        if self.tick_end <= self.tick_start {
            return Err(ChainError::InvalidParameter("tick range"));
        }
        if self.neuron_total == 0 {
            return Err(ChainError::InvalidParameter("neuron_total"));
        }
        Ok(())
    }

    /// 覆盖的 tick 数。
    ///
    /// # Errors
    ///
    /// 区间非法时返回错误。
    pub fn ticks(&self) -> Result<u64, ChainError> {
        self.validate()?;
        self.tick_end
            .checked_sub(self.tick_start)
            .ok_or(ChainError::InvalidParameter("tick range"))
    }

    /// 工作量：神经元数 × tick 数。
    ///
    /// # Errors
    ///
    /// 区间非法或乘积溢出时返回错误。
    pub fn neuron_ticks(&self) -> Result<u64, ChainError> {
        u64::from(self.neuron_total)
            .checked_mul(self.ticks()?)
            .ok_or(ChainError::Overflow)
    }

    /// 折算成奖励单位（向下取整）。
    ///
    /// # Errors
    ///
    /// 区间非法或乘积溢出时返回错误。
    pub fn reward_units(&self) -> Result<u64, ChainError> {
        Ok(self.neuron_ticks()? / NEURON_TICKS_PER_UNIT)
    }
}

impl Encode for WorkOrder {
    fn encode_into(&self, out: &mut Vec<u8>) {
        put_u64(out, self.config_digest);
        put_u64(out, self.tick_start);
        put_u64(out, self.tick_end);
        put_u32(out, self.neuron_total);
    }
}

/// 客户端提交的算力凭证。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeReceipt {
    /// 工作区间。
    pub order: WorkOrder,
    /// 区间内全部发放记录的规范化哈希。
    pub result_hash: [u8; 32],
    /// 发放总数。仅作核对，不参与计酬。
    pub spikes: u64,
    /// 投递总数。仅作核对，不参与计酬。
    pub delivered: u64,
    /// 墙钟耗时（毫秒）。**不参与计酬**，只用于诊断。
    pub wall_ms: u64,
    /// 工作者地址。
    pub worker: AccountId,
    /// 工作者公钥。
    pub public_key: [u8; PUBLIC_KEY_LEN],
    /// 签名。
    pub signature: [u8; SIGNATURE_LEN],
}

impl ComputeReceipt {
    /// 构造并签名一份凭证。
    #[must_use]
    pub fn sign(
        account: &Account,
        order: WorkOrder,
        result_hash: [u8; 32],
        spikes: u64,
        delivered: u64,
        wall_ms: u64,
    ) -> Self {
        let worker = account.id();
        let public_key = account.public_key();
        let message = signing_message(&order, &result_hash, spikes, delivered, wall_ms, worker);
        let signature = account.sign(&message);
        Self {
            order,
            result_hash,
            spikes,
            delivered,
            wall_ms,
            worker,
            public_key,
            signature,
        }
    }

    /// 验证凭证签名与地址绑定。
    ///
    /// # Errors
    ///
    /// 公钥与地址不符、签名非法、区间非法时返回对应错误。
    pub fn verify(&self) -> Result<(), ChainError> {
        self.order.validate()?;
        let message = self.signing_message();
        verify_as(self.worker, &self.public_key, &message, &self.signature)
    }

    /// 凭证哈希，用作账本里的事实键。
    #[must_use]
    pub fn hash(&self) -> [u8; 32] {
        *blake3::hash(&self.encode()).as_bytes()
    }

    fn signing_message(&self) -> Vec<u8> {
        signing_message(
            &self.order,
            &self.result_hash,
            self.spikes,
            self.delivered,
            self.wall_ms,
            self.worker,
        )
    }
}

fn signing_message(
    order: &WorkOrder,
    result_hash: &[u8; 32],
    spikes: u64,
    delivered: u64,
    wall_ms: u64,
    worker: AccountId,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(96);
    order.encode_into(&mut out);
    put_fixed(&mut out, result_hash);
    put_u64(&mut out, spikes);
    put_u64(&mut out, delivered);
    put_u64(&mut out, wall_ms);
    worker.encode_into(&mut out);
    out
}

impl Encode for ComputeReceipt {
    fn encode_into(&self, out: &mut Vec<u8>) {
        self.order.encode_into(out);
        put_fixed(out, &self.result_hash);
        put_u64(out, self.spikes);
        put_u64(out, self.delivered);
        put_u64(out, self.wall_ms);
        self.worker.encode_into(out);
        put_fixed(out, &self.public_key);
        put_fixed(out, &self.signature);
    }
}

/// 由发放序列计算结果哈希。
///
/// 调用方**必须按规范序**提供 `(tick, neuron_id)`。顺序参与哈希，因为发放的时刻
/// 是下游读取的信息：总数相同而时序不同，是两个不同的计算。
///
/// `neuron_id` 用 `u64` 而不是仿真里的 `NeuronId` 类型，是为了让本 crate 不依赖
/// `brain-ark-core`；调用方把编号转成整数即可，两边编号本来就是稳定的。
#[must_use]
pub fn result_hash<I>(firings: I) -> [u8; 32]
where
    I: IntoIterator<Item = (u64, u64)>,
{
    let mut hasher = blake3::Hasher::new();
    for (tick, neuron) in firings {
        hasher.update(&tick.to_le_bytes());
        hasher.update(&neuron.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account::SECRET_KEY_LEN;

    fn account(byte: u8) -> Account {
        Account::from_seed(&[byte; SECRET_KEY_LEN])
    }

    fn order(neurons: u32, ticks: u64) -> WorkOrder {
        WorkOrder {
            config_digest: 42,
            tick_start: 0,
            tick_end: ticks,
            neuron_total: neurons,
        }
    }

    #[test]
    fn neuron_ticks_multiply() {
        assert_eq!(order(1_000, 1_000).neuron_ticks().unwrap(), 1_000_000);
    }

    #[test]
    fn small_work_earns_nothing() {
        // 向下取整：999_999 neuron-ticks 不足一个单位。
        assert_eq!(order(999, 1_000).reward_units().unwrap(), 0);
    }

    #[test]
    fn splitting_work_does_not_multiply_reward() {
        // 把 1_000_000 neuron-ticks 拆成 1000 份，每份 1000，全部不足一个单位。
        let whole = order(1_000, 1_000).reward_units().unwrap();
        let split: u64 = (0..1_000)
            .map(|_| order(1, 1).reward_units().unwrap())
            .sum();
        assert_eq!(whole, 1);
        assert_eq!(split, 0);
    }

    #[test]
    fn empty_range_is_rejected() {
        assert_eq!(
            order(10, 0).ticks(),
            Err(ChainError::InvalidParameter("tick range"))
        );
    }

    #[test]
    fn receipt_signature_covers_result() {
        let worker = account(3);
        let hash = result_hash([(0, 1), (1, 2)]);
        let receipt = ComputeReceipt::sign(&worker, order(1_000, 1_000), hash, 2, 2, 5);
        receipt.verify().expect("凭证应当有效");

        let mut tampered = receipt.clone();
        tampered.result_hash = [9; 32];
        assert_eq!(tampered.verify(), Err(ChainError::BadSignature));
    }

    #[test]
    fn receipt_signature_covers_worker() {
        let worker = account(3);
        let hash = result_hash([]);
        let receipt = ComputeReceipt::sign(&worker, order(1_000, 1_000), hash, 0, 0, 5);

        let mut tampered = receipt.clone();
        tampered.worker = account(4).id();
        // 换成别人的地址但保留原公钥：地址绑定检查先于验签，必须拒绝。
        assert_eq!(tampered.verify(), Err(ChainError::AddressMismatch));
    }

    #[test]
    fn result_hash_depends_on_order() {
        let forward = result_hash([(0, 1), (1, 2)]);
        let reversed = result_hash([(1, 2), (0, 1)]);
        assert_ne!(forward, reversed);
    }
}
