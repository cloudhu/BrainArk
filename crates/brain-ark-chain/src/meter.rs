//! 算力计量：把"跑了一段仿真"翻译成"一份可验证的凭证"。
//!
//! 这里是账本与神经网络之间唯一的接缝。本 crate 不依赖 `brain-ark-core`：
//! `WorkOrder` 只记录配置指纹与 tick 区间，`result_hash` 由调用方按规范序喂入，
//! 结果的物理含义留在上层。这样账本可以独立测试，也不会被仿真内部结构绑死。
//!
//! **计酬锚定 `neuron-ticks`，不锚定墙钟时间。** 墙钟可以被 `sleep`、被降频、
//! 被后台任务注水；而"神经元数 × tick 数"由配置和结果共同约束，验证方可以精确复算。
//!
//! **分布式运行按份额出凭证。** 一片只算自己那批神经元，所以每片签一份、记下自己是
//! 第几片共几片，由 [`aggregate`] 合计。逐份向下取整使合计**永远不大于**整脑一次
//! 跑完的折算值——切片因此不会变成印钞手段。

use crate::account::{Account, AccountId, PUBLIC_KEY_LEN, SIGNATURE_LEN, verify_as};
use crate::encode::{Decode, Decoder, Encode, put_fixed, put_u8, put_u32, put_u64};
use crate::error::ChainError;

/// 多少 `neuron-ticks` 折算一个奖励单位。
///
/// 取整是**向下**的，且允许结果为 0。理由：如果不足一个单位也给 1，那么把同一份
/// 工作量拆成一千份就能领一千次——拆分成了印钞机。向下取整让拆分无收益。
pub const NEURON_TICKS_PER_UNIT: u64 = 1_000_000;

/// 允许声明的最大分片数。
///
/// 这不是协议上的限制，而是防御：合计时要按 `of` 开一张位图，若不设上限，一份
/// 声明了 `of = u32::MAX` 的凭证就能让验证方申请 4 GB 内存。现实中一片脑区一个
/// 分片，六万已经远超任何可用的划分。
pub const MAX_SHARDS: u32 = 65_536;

/// 一份凭证在整脑里占的份额。
///
/// 没有这个字段，凭证只说"我算了 560 个神经元"，而验证方无从判断 560 是不是
/// 这一片应有的数——`--balance` 下各片负载本来就不同，凭空多报几倍也不会露馅。
/// 有了 `(index, of)`，验证方可以按配置重算分区，逐片核对。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Share {
    /// 第几片，从 0 开始。
    pub index: u32,
    /// 总共几片。
    pub of: u32,
}

impl Share {
    /// 构造并校验。
    ///
    /// # Errors
    ///
    /// `of` 为 0、超过 [`MAX_SHARDS`]、或 `index` 越界时返回
    /// [`ChainError::InvalidParameter`]。
    pub fn new(index: u32, of: u32) -> Result<Self, ChainError> {
        if of == 0 || of > MAX_SHARDS || index >= of {
            return Err(ChainError::InvalidParameter("share"));
        }
        Ok(Self { index, of })
    }
}

impl Encode for Share {
    fn encode_into(&self, out: &mut Vec<u8>) {
        put_u32(out, self.index);
        put_u32(out, self.of);
    }
}

impl Decode for Share {
    fn decode_from(decoder: &mut Decoder<'_>) -> Result<Self, ChainError> {
        Self::new(decoder.u32()?, decoder.u32()?)
    }
}

/// 一段被完整执行的仿真区间。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkOrder {
    /// `BrainConfig::digest()`。绑定拓扑、规模与种子。
    pub config_digest: u64,
    /// 起始 tick（含）。
    pub tick_start: u64,
    /// 结束 tick（不含）。
    pub tick_end: u64,
    /// 本份凭证覆盖的神经元数。
    ///
    /// 单机跑整脑时它就是整脑总数；分片跑时是**本片**的数量。锚定"自己实际算的
    /// 那部分"而不是整脑总数，是为了让每一片都对得起自己那份钱：拿整脑总数报账，
    /// 四片各报一次就等于把同一个脑卖了四遍。
    pub neuron_total: u32,
    /// 属于哪一片；`None` 表示单机一次跑完整脑。
    pub share: Option<Share>,
}

impl WorkOrder {
    /// 检查区间与规模是否合法。
    ///
    /// # Errors
    ///
    /// 区间为空或反向、神经元数为 0、份额越界时返回 [`ChainError::InvalidParameter`]。
    pub fn validate(&self) -> Result<(), ChainError> {
        if self.tick_end <= self.tick_start {
            return Err(ChainError::InvalidParameter("tick range"));
        }
        if self.neuron_total == 0 {
            return Err(ChainError::InvalidParameter("neuron_total"));
        }
        if let Some(share) = self.share {
            // 只构造一次以触发校验：`Share` 的合法域（`index < of <= MAX_SHARDS`）
            // 定义在那一处，这里再写一遍判据就是把同一条规则维护成两份。
            Share::new(share.index, share.of)?;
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
        match self.share {
            // 判别式取 0/1，与"有无份额"一一对应。写成 `as u8` 会把 `None` 和
            // `Some(Share { index: 0, .. })` 混成同一个字节。
            None => put_u8(out, 0),
            Some(share) => {
                put_u8(out, 1);
                share.encode_into(out);
            }
        }
    }
}

impl Decode for WorkOrder {
    fn decode_from(decoder: &mut Decoder<'_>) -> Result<Self, ChainError> {
        let config_digest = decoder.u64()?;
        let tick_start = decoder.u64()?;
        let tick_end = decoder.u64()?;
        let neuron_total = decoder.u32()?;
        let share = match decoder.u8()? {
            0 => None,
            1 => Some(Share::decode_from(decoder)?),
            _ => return Err(ChainError::BadEncoding),
        };
        Ok(Self {
            config_digest,
            tick_start,
            tick_end,
            neuron_total,
            share,
        })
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

    /// 从规范字节解析。
    ///
    /// 解析之后**必须**调用 [`ComputeReceipt::verify`]：这里只保证结构完整，不保证
    /// 签名有效，也不保证字段之间自洽。
    ///
    /// # Errors
    ///
    /// 字节不足、判别式非法或尾部有多余内容时返回 [`ChainError::BadEncoding`]。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ChainError> {
        let mut decoder = Decoder::new(bytes);
        let receipt = Self::decode_from(&mut decoder)?;
        decoder.finish()?;
        Ok(receipt)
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

impl Decode for ComputeReceipt {
    fn decode_from(decoder: &mut Decoder<'_>) -> Result<Self, ChainError> {
        Ok(Self {
            order: WorkOrder::decode_from(decoder)?,
            result_hash: decoder.fixed::<32>()?,
            spikes: decoder.u64()?,
            delivered: decoder.u64()?,
            wall_ms: decoder.u64()?,
            worker: AccountId::decode_from(decoder)?,
            public_key: decoder.fixed::<PUBLIC_KEY_LEN>()?,
            signature: decoder.fixed::<SIGNATURE_LEN>()?,
        })
    }
}

/// 整脑拆成多份凭证后的合计。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Aggregate {
    /// 覆盖的 tick 数。
    pub ticks: u64,
    /// 各份神经元数之和。
    pub neuron_total: u64,
    /// 各份 neuron-ticks 之和。
    pub neuron_ticks: u64,
    /// 各份奖励之和。
    pub reward_units: u64,
    /// 同样的工作量若由整脑一次跑完，能折算出的奖励。
    ///
    /// 它不会小于 [`Aggregate::reward_units`]。差额是被逐份向下取整截掉的余数，
    /// 也就是说切片只会少拿，不会多拿。
    pub whole_units: u64,
    /// 参与的分片数。
    pub shares: u32,
}

/// 把一次分布式运行的各份凭证合成一个总量。
///
/// 这个函数存在的理由不是省几行加法，而是把"什么才算同一轮运行"钉下来：
/// 配置指纹必须相同、tick 区间必须相同、份额必须互不相同且凑满。少了这条约束，
/// 把八份互不相关的凭证加在一起就能虚报算力，而被合计数看起来完全正常。
///
/// 它**不证明**工作真的发生过。凭证只证明"该地址签了这份结果"；是否真的算过，
/// 要靠抽查重算。这两件事不能混为一谈。
///
/// # Errors
///
/// 凭证列表为空、任一份签名无效、配置或区间不一致、份额重复或不全、
/// 数值溢出时返回对应错误。
pub fn aggregate(receipts: &[ComputeReceipt]) -> Result<Aggregate, ChainError> {
    let first = receipts
        .first()
        .ok_or(ChainError::InvalidParameter("empty receipts"))?;
    let expected = first
        .order
        .share
        .ok_or(ChainError::InvalidParameter("share"))?;
    let mut seen = vec![false; expected.of as usize];
    let mut neuron_total = 0_u64;
    let mut neuron_ticks = 0_u64;
    let mut reward_units = 0_u64;

    for receipt in receipts {
        receipt.verify()?;
        let order = &receipt.order;
        let share = order.share.ok_or(ChainError::InvalidParameter("share"))?;
        if share.of != expected.of {
            return Err(ChainError::InvalidParameter("mixed shard counts"));
        }
        if order.config_digest != first.order.config_digest {
            return Err(ChainError::InvalidParameter("config_digest"));
        }
        if order.tick_start != first.order.tick_start || order.tick_end != first.order.tick_end {
            return Err(ChainError::InvalidParameter("tick range"));
        }
        let slot = share.index as usize;
        if seen[slot] {
            return Err(ChainError::DuplicateShare(share.index));
        }
        seen[slot] = true;
        neuron_total = neuron_total
            .checked_add(u64::from(order.neuron_total))
            .ok_or(ChainError::Overflow)?;
        neuron_ticks = neuron_ticks
            .checked_add(order.neuron_ticks()?)
            .ok_or(ChainError::Overflow)?;
        reward_units = reward_units
            .checked_add(order.reward_units()?)
            .ok_or(ChainError::Overflow)?;
    }

    if receipts.len() != expected.of as usize {
        return Err(ChainError::IncompleteShares {
            expected: expected.of,
            got: receipts.len() as u32,
        });
    }

    Ok(Aggregate {
        ticks: first.order.ticks()?,
        neuron_total,
        neuron_ticks,
        reward_units,
        whole_units: neuron_ticks / NEURON_TICKS_PER_UNIT,
        shares: expected.of,
    })
}

/// 增量计算 [`result_hash`] 的哈希器。
///
/// 分布式运行不能把整段发放列表攒下来再算：900 个 tick、几十万条记录，攒完等于
/// 用内存换停机。所以开放流式接口，让协调器和分片边跑边算。
#[derive(Debug, Clone)]
pub struct ResultHasher {
    inner: blake3::Hasher,
}

impl ResultHasher {
    /// 新建一个空的哈希器。
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: blake3::Hasher::new(),
        }
    }

    /// 追加一条发放。
    pub fn push(&mut self, tick: u64, neuron: u64) {
        self.inner.update(&tick.to_le_bytes());
        self.inner.update(&neuron.to_le_bytes());
    }

    /// 取出当前哈希，不消耗自身。
    ///
    /// 不消耗是为了让协调器能在收尾时同时读出「全局」与「某一片」两个值，
    /// 而不必把中间状态搬来搬去。
    #[must_use]
    pub fn finish(&self) -> [u8; 32] {
        *self.inner.finalize().as_bytes()
    }
}

impl Default for ResultHasher {
    fn default() -> Self {
        Self::new()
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
    let mut hasher = ResultHasher::new();
    for (tick, neuron) in firings {
        hasher.push(tick, neuron);
    }
    hasher.finish()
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
            share: None,
        }
    }

    fn shared(neurons: u32, ticks: u64, index: u32, of: u32) -> WorkOrder {
        WorkOrder {
            share: Some(Share::new(index, of).expect("份额合法")),
            ..order(neurons, ticks)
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

    #[test]
    fn receipt_survives_a_round_trip() {
        let worker = account(5);
        let receipt = ComputeReceipt::sign(
            &worker,
            shared(560, 300, 2, 4),
            result_hash([(0, 7), (3, 9)]),
            2,
            2,
            11,
        );
        let bytes = receipt.encode();
        let parsed = ComputeReceipt::from_bytes(&bytes).expect("应当能解析回来");
        assert_eq!(parsed, receipt);
        assert_eq!(parsed.hash(), receipt.hash());
        parsed.verify().expect("解析回来的凭证签名仍有效");
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        // 尾部余料必须拒绝：否则同一份凭证有两个字节表示、两个哈希，
        // 而它们指向同一笔清算。
        let worker = account(5);
        let mut bytes =
            ComputeReceipt::sign(&worker, order(1_000, 1_000), result_hash([]), 0, 0, 0).encode();
        bytes.push(0);
        assert_eq!(
            ComputeReceipt::from_bytes(&bytes),
            Err(ChainError::BadEncoding)
        );
    }

    #[test]
    fn truncated_bytes_are_rejected() {
        let worker = account(5);
        let bytes =
            ComputeReceipt::sign(&worker, order(1_000, 1_000), result_hash([]), 0, 0, 0).encode();
        assert_eq!(
            ComputeReceipt::from_bytes(&bytes[..bytes.len() - 1]),
            Err(ChainError::BadEncoding)
        );
    }

    #[test]
    fn share_must_point_inside_the_run() {
        assert_eq!(Share::new(4, 4), Err(ChainError::InvalidParameter("share")));
        assert_eq!(Share::new(0, 0), Err(ChainError::InvalidParameter("share")));
        assert!(Share::new(3, 4).is_ok());
    }

    #[test]
    fn absurd_shard_counts_are_rejected() {
        // 不设上限的话，一份声明 of = u32::MAX 的凭证能让验证方开 4 GB 位图。
        assert_eq!(
            Share::new(0, MAX_SHARDS + 1),
            Err(ChainError::InvalidParameter("share"))
        );
    }

    /// 一份两片的凭证集，每片 400 个神经元、跑 300 tick。
    fn two_shards(ticks: u64) -> Vec<ComputeReceipt> {
        (0..2)
            .map(|index| {
                let worker = account(index as u8 + 1);
                ComputeReceipt::sign(
                    &worker,
                    shared(400, ticks, index, 2),
                    result_hash([(0, u64::from(index))]),
                    1,
                    1,
                    7,
                )
            })
            .collect()
    }

    #[test]
    fn aggregate_sums_shares() {
        let total = aggregate(&two_shards(300)).expect("两片合法");
        assert_eq!(total.shares, 2);
        // 400 + 400：合计的是「整轮跑了多少神经元」，不是某一份额的数。
        assert_eq!(total.neuron_total, 800);
        assert_eq!(total.neuron_ticks, 800 * 300);
        assert_eq!(total.neuron_ticks, total.neuron_total * total.ticks);
        // 240 000 neuron-ticks 不足一个单位。
        assert_eq!(total.reward_units, 0);
        assert_eq!(total.whole_units, 0);
    }

    #[test]
    fn sharding_never_earns_more_than_running_whole() {
        // 这是整条计酬规则的算术保证：floor(a) + floor(b) <= floor(a + b)。
        // 逐份取整只会截掉余数，切片因此不能变成印钞手段。
        for neurons in [1_u32, 3, 400, 1_234] {
            for ticks in [1_u64, 17, 300] {
                for of in [2_u32, 3, 4, 8] {
                    let receipts: Vec<ComputeReceipt> = (0..of)
                        .map(|index| {
                            ComputeReceipt::sign(
                                &account(1),
                                shared(neurons, ticks, index, of),
                                result_hash([]),
                                0,
                                0,
                                0,
                            )
                        })
                        .collect();
                    let split = aggregate(&receipts).expect("合计合法");
                    let whole = WorkOrder {
                        neuron_total: neurons * of,
                        ..order(0, ticks)
                    };
                    assert!(
                        split.reward_units <= whole.reward_units().expect("折算合法"),
                        "{of} 片各 {neurons} 个神经元跑 {ticks} tick 竟然多拿了钱"
                    );
                }
            }
        }
    }

    #[test]
    fn duplicate_share_is_rejected() {
        let first = two_shards(300);
        let mut receipts = first.clone();
        receipts[1].order.share = receipts[0].order.share;
        // 改了份额就破坏了签名，验签先拦下；这里要的结论是「不可能被悄悄合计」。
        assert!(aggregate(&receipts).is_err());
    }

    #[test]
    fn missing_share_is_rejected() {
        let receipts = two_shards(300);
        assert_eq!(
            aggregate(&receipts[..1]),
            Err(ChainError::IncompleteShares {
                expected: 2,
                got: 1
            })
        );
    }

    #[test]
    fn mixing_runs_is_rejected() {
        let receipts = two_shards(300);
        let mut other = two_shards(301);
        other[1].order.config_digest = 7;
        let other_worker = account(9);
        other[1] = ComputeReceipt::sign(&other_worker, other[1].order, result_hash([]), 0, 0, 0);
        let mut mixed = receipts;
        mixed[1] = other[1].clone();
        assert_eq!(
            aggregate(&mixed),
            Err(ChainError::InvalidParameter("config_digest"))
        );
    }

    #[test]
    fn whole_brain_receipt_is_rejected_by_aggregate() {
        // 单机凭证没有份额，混进分片合计里就没有「凑满」可言。
        let single = ComputeReceipt::sign(&account(1), order(800, 300), result_hash([]), 0, 0, 0);
        assert_eq!(
            aggregate(&[single]),
            Err(ChainError::InvalidParameter("share"))
        );
    }

    #[test]
    fn receipts_travel_as_hex_text() {
        // 凭证要能离开这台机器：十六进制落盘、别的进程读回、验签、合计。
        // 这是 `brain-ark-cli receipts` 子命令走的全部路径。
        let originals = two_shards(300);
        let texts: Vec<String> = originals
            .iter()
            .map(|receipt| crate::encode::to_hex(&receipt.encode()))
            .collect();
        let parsed: Vec<ComputeReceipt> = texts
            .iter()
            .map(|text| {
                let bytes = crate::encode::from_hex(text).expect("十六进制合法");
                ComputeReceipt::from_bytes(&bytes).expect("能解析回凭证")
            })
            .collect();
        assert_eq!(parsed, originals);
        let total = aggregate(&parsed).expect("合计成立");
        assert_eq!(total.neuron_total, 800);
    }
}
