//! 账本状态机。
//!
//! `apply` 是一个纯函数：给定相同初始状态与相同区块，必然得到相同结果。
//! 这条性质是抽查验证能成立的前提——验证方重放区块后必须能算出同样的状态根。
//!
//! 实现上每个区块都在账户表的克隆上应用，全部校验通过才提交。代价是每块一次
//! `O(账户数)` 的拷贝，v1 的账户规模下可以接受；换来的是"失败的区块不会留下
//! 半个状态"这一更强的不变量，它比那点拷贝开销重要得多。

use std::collections::BTreeMap;

use crate::account::{Account, AccountId};
use crate::block::{Block, BlockHeader, merkle_root};
use crate::encode::{Encode, put_u64};
use crate::error::ChainError;
use crate::tx::{Transaction, TxBody};

/// 单个账户的状态。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AccountState {
    /// 可用余额。
    pub balance: u64,
    /// 质押金额。不可转出，是惩罚机制的前提。
    pub staked: u64,
    /// 下一笔交易应使用的 `nonce`。
    pub nonce: u64,
}

/// 账本。
#[derive(Debug, Clone)]
pub struct Ledger {
    accounts: BTreeMap<AccountId, AccountState>,
    /// 已被验证方确认的算力凭证，与应付金额。
    verified: BTreeMap<[u8; 32], u64>,
    /// 已发放的凭证，防止同一份算力被领两次。
    paid: BTreeMap<[u8; 32], u64>,
    height: u64,
    tip: [u8; 32],
    supply: u64,
    issuer: AccountId,
}

impl Ledger {
    /// 以指定发行方创建空账本。
    #[must_use]
    pub fn new(issuer: AccountId) -> Self {
        Self {
            accounts: BTreeMap::new(),
            verified: BTreeMap::new(),
            paid: BTreeMap::new(),
            height: 0,
            tip: [0_u8; 32],
            supply: 0,
            issuer,
        }
    }

    /// 登记一份通过验证的算力凭证及其应付金额。
    ///
    /// 重复登记同一凭证且金额相同是幂等的：验证方的重试不应被当成错误。
    /// 同一凭证对应不同金额则必须拒绝，否则金额可以被事后改写。
    ///
    /// # Errors
    ///
    /// 金额为 0 时返回 [`ChainError::InvalidParameter`]；同一凭证已登记为不同金额时
    /// 返回 [`ChainError::RewardMismatch`]。
    pub fn register_receipt(
        &mut self,
        receipt_hash: [u8; 32],
        reward: u64,
    ) -> Result<(), ChainError> {
        if reward == 0 {
            return Err(ChainError::InvalidParameter("reward"));
        }
        match self.verified.get(&receipt_hash) {
            Some(existing) if *existing == reward => Ok(()),
            Some(existing) => Err(ChainError::RewardMismatch {
                expected: *existing,
                got: reward,
            }),
            None => {
                self.verified.insert(receipt_hash, reward);
                Ok(())
            }
        }
    }

    /// 构造下一个区块：预演交易、算出状态根、由发行方签名。
    ///
    /// 出块方必须走这个入口。手工拼一个 `Block` 也能凑出结构合法的头部，但
    /// `state_root` 是"应用之后"的值——不预演一遍根本算不出来。这不是人为限制，
    /// 而是状态根的定义本身。
    ///
    /// # Errors
    ///
    /// 账户不是发行方时返回 [`ChainError::NotIssuer`]；交易非法（余额、nonce、
    /// 凭证未登记或重复领取）时返回对应错误。
    pub fn propose(
        &self,
        txs: Vec<Transaction>,
        timestamp_ms: u64,
        issuer: &Account,
    ) -> Result<Block, ChainError> {
        if issuer.id() != self.issuer {
            return Err(ChainError::NotIssuer);
        }

        let mut accounts = self.accounts.clone();
        let mut paid = self.paid.clone();
        let mut supply = self.supply;
        for tx in &txs {
            tx.verify()?;
            apply_transaction(
                &mut accounts,
                &mut paid,
                &self.verified,
                self.issuer,
                tx,
                &mut supply,
            )?;
        }

        let mut block = Block {
            header: BlockHeader {
                height: self.height.checked_add(1).ok_or(ChainError::Overflow)?,
                prev_hash: self.tip,
                merkle_root: merkle_root(&txs),
                timestamp_ms,
                issuer: self.issuer,
                issuer_public_key: issuer.public_key(),
                state_root: state_root(&accounts),
                signature: [0_u8; 64],
            },
            txs,
        };
        block.sign(issuer)?;
        Ok(block)
    }

    /// 应用一个区块。
    ///
    /// # Errors
    ///
    /// 链不连续、签发者未授权、默克尔根不符、交易签名或 nonce 非法、余额或质押不足、
    /// 凭证未登记或重复领取、状态根不符，都会返回对应的 [`ChainError`]。
    /// 失败时账本状态**完全不变**。
    pub fn apply(&mut self, block: &Block) -> Result<(), ChainError> {
        let expected_height = self.height.checked_add(1).ok_or(ChainError::Overflow)?;
        if block.header.height != expected_height {
            return Err(ChainError::ChainBroken);
        }
        if block.header.prev_hash != self.tip {
            return Err(ChainError::ChainBroken);
        }
        if block.header.issuer != self.issuer {
            return Err(ChainError::NotIssuer);
        }
        // 验签而不是只比 issuer 字段：字段可以随便填，私钥不能。
        block.header.verify()?;
        if block.merkle_root() != block.header.merkle_root {
            return Err(ChainError::BadMerkleRoot);
        }

        let mut accounts = self.accounts.clone();
        let mut paid = self.paid.clone();
        let mut supply = self.supply;

        for tx in &block.txs {
            tx.verify()?;
            apply_transaction(
                &mut accounts,
                &mut paid,
                &self.verified,
                self.issuer,
                tx,
                &mut supply,
            )?;
        }

        if state_root(&accounts) != block.header.state_root {
            return Err(ChainError::BadStateRoot);
        }

        self.accounts = accounts;
        self.paid = paid;
        self.supply = supply;
        self.height = block.header.height;
        self.tip = block.hash();
        Ok(())
    }

    /// 当前账本状态根。外部可用它核对"我重放出来的状态是否与链上一致"。
    #[must_use]
    pub fn state_root(&self) -> [u8; 32] {
        state_root(&self.accounts)
    }

    /// 某个账户的完整状态。
    #[must_use]
    pub fn account(&self, id: AccountId) -> AccountState {
        self.accounts.get(&id).copied().unwrap_or_default()
    }

    /// 当前高度。
    #[must_use]
    pub fn height(&self) -> u64 {
        self.height
    }

    /// 链顶哈希。
    #[must_use]
    pub fn tip(&self) -> [u8; 32] {
        self.tip
    }

    /// 累计发行量。
    #[must_use]
    pub fn total_supply(&self) -> u64 {
        self.supply
    }

    /// 授权的发行方。
    #[must_use]
    pub fn issuer(&self) -> AccountId {
        self.issuer
    }

    /// 某份凭证是否已经发放。
    #[must_use]
    pub fn is_paid(&self, receipt_hash: &[u8; 32]) -> bool {
        self.paid.contains_key(receipt_hash)
    }
}

fn apply_transaction(
    accounts: &mut BTreeMap<AccountId, AccountState>,
    paid: &mut BTreeMap<[u8; 32], u64>,
    verified: &BTreeMap<[u8; 32], u64>,
    issuer: AccountId,
    tx: &Transaction,
    supply: &mut u64,
) -> Result<(), ChainError> {
    // `entry` 而不是 `get`：新账户必须被真正创建出来，否则一笔来自空账户的转账
    // 会"扣不到钱却给收款方加钱"——凭空造币。
    {
        let sender = accounts.entry(tx.from).or_default();
        if sender.nonce != tx.nonce {
            return Err(ChainError::BadNonce {
                expected: sender.nonce,
                got: tx.nonce,
            });
        }
    }

    match &tx.body {
        TxBody::Transfer { to, amount } => {
            let available = accounts.get(&tx.from).map_or(0, |state| state.balance);
            if available < *amount {
                return Err(ChainError::InsufficientFunds {
                    available,
                    needed: *amount,
                });
            }
            if let Some(sender) = accounts.get_mut(&tx.from) {
                sender.balance -= *amount;
                sender.nonce = sender.nonce.checked_add(1).ok_or(ChainError::Overflow)?;
            }
            let receiver = accounts.entry(*to).or_default();
            receiver.balance = receiver
                .balance
                .checked_add(*amount)
                .ok_or(ChainError::Overflow)?;
        }
        TxBody::Stake { amount } => {
            let available = accounts.get(&tx.from).map_or(0, |state| state.balance);
            if available < *amount {
                return Err(ChainError::InsufficientFunds {
                    available,
                    needed: *amount,
                });
            }
            if let Some(sender) = accounts.get_mut(&tx.from) {
                sender.balance -= *amount;
                sender.staked = sender
                    .staked
                    .checked_add(*amount)
                    .ok_or(ChainError::Overflow)?;
                sender.nonce = sender.nonce.checked_add(1).ok_or(ChainError::Overflow)?;
            }
        }
        TxBody::Unstake { amount } => {
            let staked = accounts.get(&tx.from).map_or(0, |state| state.staked);
            if staked < *amount {
                return Err(ChainError::InsufficientStake {
                    available: staked,
                    needed: *amount,
                });
            }
            if let Some(sender) = accounts.get_mut(&tx.from) {
                sender.staked -= *amount;
                sender.balance = sender
                    .balance
                    .checked_add(*amount)
                    .ok_or(ChainError::Overflow)?;
                sender.nonce = sender.nonce.checked_add(1).ok_or(ChainError::Overflow)?;
            }
        }
        TxBody::Payout {
            receipt_hash,
            to,
            amount,
        } => {
            // 铸币权只属于发行方。没有这一条，任何账户都能签一笔 Payout 给自己发钱。
            if tx.from != issuer {
                return Err(ChainError::NotIssuer);
            }
            let expected = verified
                .get(receipt_hash)
                .copied()
                .ok_or(ChainError::UnknownReceipt)?;
            if *amount != expected {
                return Err(ChainError::RewardMismatch {
                    expected,
                    got: *amount,
                });
            }
            if paid.contains_key(receipt_hash) {
                // 同一份算力只能领一次。用 UnknownReceipt 而不是新错误类型：
                // 对调用方而言，"这份凭证不能用"两种原因的处理方式相同。
                return Err(ChainError::UnknownReceipt);
            }
            *supply = supply.checked_add(*amount).ok_or(ChainError::Overflow)?;
            paid.insert(*receipt_hash, *amount);
            if let Some(sender) = accounts.get_mut(&tx.from) {
                sender.nonce = sender.nonce.checked_add(1).ok_or(ChainError::Overflow)?;
            }
            let receiver = accounts.entry(*to).or_default();
            receiver.balance = receiver
                .balance
                .checked_add(*amount)
                .ok_or(ChainError::Overflow)?;
        }
    }
    Ok(())
}

fn state_root(accounts: &BTreeMap<AccountId, AccountState>) -> [u8; 32] {
    let mut buffer = Vec::new();
    // 依赖 `BTreeMap` 的键序，而不是插入顺序：否则两台机器重放同一批交易，
    // 会因为这个 map 的内部布局不同而算出不同的根。
    for (id, state) in accounts {
        id.encode_into(&mut buffer);
        put_u64(&mut buffer, state.balance);
        put_u64(&mut buffer, state.staked);
        put_u64(&mut buffer, state.nonce);
    }
    *blake3::hash(&buffer).as_bytes()
}
