//! 区块、默克尔根与哈希链。

use crate::account::{Account, AccountId, PUBLIC_KEY_LEN, SIGNATURE_LEN, verify_as};
use crate::encode::{Encode, put_fixed, put_u64};
use crate::error::ChainError;
use crate::tx::Transaction;

/// 区块头。
///
/// 区块哈希只覆盖区块头：交易集合已经被 `merkle_root` 绑住，重复覆盖只会让
/// 哈希计算变贵而不增加任何保证。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockHeader {
    /// 区块高度，从 1 开始。
    pub height: u64,
    /// 前一个区块的哈希。
    pub prev_hash: [u8; 32],
    /// 交易集合的默克尔根。
    pub merkle_root: [u8; 32],
    /// 出块时间（Unix 毫秒）。仅作展示，不参与任何判定——墙钟不可信。
    pub timestamp_ms: u64,
    /// 签发者。v1 只接受单一发行方。
    pub issuer: AccountId,
    /// 签发者公钥。地址是公钥哈希、不可逆，验签必须带公钥。
    pub issuer_public_key: [u8; PUBLIC_KEY_LEN],
    /// 应用完本区块全部交易后的账本状态根。
    pub state_root: [u8; 32],
    /// 签发者对区块头的签名。
    ///
    /// 没有这一条，`issuer` 只是一个普通字段：任何人都能构造一个 issuer 字段
    /// 正确的区块，账本无法区分"发行方出的块"和"冒充发行方出的块"。
    pub signature: [u8; SIGNATURE_LEN],
}

impl BlockHeader {
    /// 签名覆盖的字节：除签名本身以外的全部字段。
    fn signing_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128);
        put_u64(&mut out, self.height);
        put_fixed(&mut out, &self.prev_hash);
        put_fixed(&mut out, &self.merkle_root);
        put_u64(&mut out, self.timestamp_ms);
        self.issuer.encode_into(&mut out);
        put_fixed(&mut out, &self.issuer_public_key);
        put_fixed(&mut out, &self.state_root);
        out
    }

    /// 验证签发者签名与地址绑定。
    ///
    /// # Errors
    ///
    /// 公钥与 `issuer` 不符时返回 [`ChainError::AddressMismatch`]，
    /// 签名非法时返回 [`ChainError::BadSignature`]。
    pub fn verify(&self) -> Result<(), ChainError> {
        let message = self.signing_bytes();
        verify_as(
            self.issuer,
            &self.issuer_public_key,
            &message,
            &self.signature,
        )
    }
}

/// 一个区块。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// 区块头。
    pub header: BlockHeader,
    /// 交易集合，按顺序应用。
    pub txs: Vec<Transaction>,
}

impl Block {
    /// 由发行方签名。
    ///
    /// 出块时必须调用。账本会验签，未签名的区块一律拒绝——这样"谁能出块"
    /// 就不再取决于区块头里写了什么，而取决于谁真的持有那把私钥。
    ///
    /// # Errors
    ///
    /// 传入账户不是区块声明的签发者时返回 [`ChainError::NotIssuer`]。
    pub fn sign(&mut self, issuer: &Account) -> Result<(), ChainError> {
        if issuer.id() != self.header.issuer {
            return Err(ChainError::NotIssuer);
        }
        self.header.issuer_public_key = issuer.public_key();
        let message = self.header.signing_bytes();
        self.header.signature = issuer.sign(&message);
        Ok(())
    }

    /// 按当前交易集合重新计算默克尔根。
    #[must_use]
    pub fn merkle_root(&self) -> [u8; 32] {
        merkle_root(&self.txs)
    }

    /// 区块哈希。
    #[must_use]
    pub fn hash(&self) -> [u8; 32] {
        *blake3::hash(&self.header.encode()).as_bytes()
    }
}

impl Encode for BlockHeader {
    /// 完整编码，含签名。用于计算区块哈希。
    ///
    /// 签名覆盖的字节由 [`BlockHeader::signing_bytes`] 单独给出：两者不能混用，
    /// 否则"签名里包含签名"会变成自指，永远算不出来。
    fn encode_into(&self, out: &mut Vec<u8>) {
        put_u64(out, self.height);
        put_fixed(out, &self.prev_hash);
        put_fixed(out, &self.merkle_root);
        put_u64(out, self.timestamp_ms);
        self.issuer.encode_into(out);
        put_fixed(out, &self.issuer_public_key);
        put_fixed(out, &self.state_root);
        put_fixed(out, &self.signature);
    }
}

/// 计算交易集合的默克尔根。
///
/// 叶子与内部节点使用**不同的域前缀**（RFC 6962 的做法）。这不是洁癖：
/// 比特币早期把最后一个节点复制来凑成对，导致 `[a]` 与 `[a, a]` 得到相同的根，
/// 攻击者可以增删交易而保持根不变（CVE-2012-2459）。加前缀之后，两种结构的
/// 哈希必然不同。
#[must_use]
pub fn merkle_root(txs: &[Transaction]) -> [u8; 32] {
    if txs.is_empty() {
        return [0_u8; 32];
    }

    let mut level: Vec<[u8; 32]> = txs.iter().map(leaf_hash).collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            // 奇数个时复制末尾节点，但因为有域前缀，不会与"真的存在两个相同交易"混淆。
            let right = pair.get(1).unwrap_or(&pair[0]);
            next.push(node_hash(&pair[0], right));
        }
        level = next;
    }
    level[0]
}

fn leaf_hash(tx: &Transaction) -> [u8; 32] {
    let mut buffer = Vec::with_capacity(33);
    buffer.push(0x00);
    buffer.extend_from_slice(&tx.hash());
    *blake3::hash(&buffer).as_bytes()
}

fn node_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut buffer = Vec::with_capacity(65);
    buffer.push(0x01);
    buffer.extend_from_slice(left);
    buffer.extend_from_slice(right);
    *blake3::hash(&buffer).as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account::{Account, SECRET_KEY_LEN};
    use crate::tx::TxBody;

    fn account(byte: u8) -> Account {
        Account::from_seed(&[byte; SECRET_KEY_LEN])
    }

    fn tx(nonce: u64) -> Transaction {
        let alice = account(1);
        let bob = account(2);
        Transaction::sign(
            &alice,
            nonce,
            TxBody::Transfer {
                to: bob.id(),
                amount: 1,
            },
        )
    }

    #[test]
    fn empty_tree_is_zero() {
        assert_eq!(merkle_root(&[]), [0_u8; 32]);
    }

    #[test]
    fn single_leaf_differs_from_duplicated_leaf() {
        // CVE-2012-2459 的形状：复制末节点凑对时，[a] 与 [a, a] 必须仍然不同。
        let one = merkle_root(&[tx(0)]);
        let duplicated = merkle_root(&[tx(0), tx(0)]);
        assert_ne!(one, duplicated);
    }

    #[test]
    fn order_matters() {
        let forward = merkle_root(&[tx(0), tx(1)]);
        let reversed = merkle_root(&[tx(1), tx(0)]);
        assert_ne!(forward, reversed);
    }

    #[test]
    fn block_hash_covers_state_root() {
        let alice = account(5);
        let mut block = Block {
            header: BlockHeader {
                height: 1,
                prev_hash: [0; 32],
                merkle_root: [0; 32],
                timestamp_ms: 0,
                issuer: alice.id(),
                issuer_public_key: alice.public_key(),
                state_root: [0; 32],
                signature: [0; 64],
            },
            txs: Vec::new(),
        };
        let before = block.hash();
        block.header.state_root = [1; 32];
        assert_ne!(before, block.hash());
    }
}
