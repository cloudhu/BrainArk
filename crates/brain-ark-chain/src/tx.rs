//! 交易。
//!
//! 一笔交易由发送方签名，签名覆盖 `(from, public_key, nonce, body)` 的规范编码。
//! `nonce` 单调递增且严格连续，这是防重放的唯一手段：没有它，一笔转账可以被
//! 原样重复提交直到余额耗尽。

use crate::account::{Account, AccountId, PUBLIC_KEY_LEN, SIGNATURE_LEN, verify_as};
use crate::encode::{Encode, put_fixed, put_u8, put_u64};
use crate::error::ChainError;

/// 交易体。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TxBody {
    /// 转账。
    Transfer {
        /// 收款方。
        to: AccountId,
        /// 金额。
        amount: u64,
    },
    /// 质押。质押中的金额不可转出，是惩罚机制能够生效的前提。
    Stake {
        /// 质押金额。
        amount: u64,
    },
    /// 解除质押。
    Unstake {
        /// 解押金额。
        amount: u64,
    },
    /// 发放算力奖励。
    ///
    /// 只能由被授权的发行方签名，金额由协议按凭证折算。
    Payout {
        /// 被结算的算力凭证哈希。
        receipt_hash: [u8; 32],
        /// 奖励接收方。
        to: AccountId,
        /// 金额。账本会与凭证折算结果核对，不接受自填。
        amount: u64,
    },
}

impl Encode for TxBody {
    fn encode_into(&self, out: &mut Vec<u8>) {
        // 判别式取声明顺序，一旦发布就不能重排：重排会让旧交易的签名含义改变。
        match self {
            Self::Transfer { to, amount } => {
                put_u8(out, 0);
                to.encode_into(out);
                put_u64(out, *amount);
            }
            Self::Stake { amount } => {
                put_u8(out, 1);
                put_u64(out, *amount);
            }
            Self::Unstake { amount } => {
                put_u8(out, 2);
                put_u64(out, *amount);
            }
            Self::Payout {
                receipt_hash,
                to,
                amount,
            } => {
                put_u8(out, 3);
                put_fixed(out, receipt_hash);
                to.encode_into(out);
                put_u64(out, *amount);
            }
        }
    }
}

/// 一笔已签名交易。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transaction {
    /// 发送方地址。
    pub from: AccountId,
    /// 发送方公钥。地址是公钥哈希、不可逆，所以必须随交易携带。
    pub public_key: [u8; PUBLIC_KEY_LEN],
    /// 发送方的交易序号，从 0 开始，严格连续。
    pub nonce: u64,
    /// 交易体。
    pub body: TxBody,
    /// 签名。
    pub signature: [u8; SIGNATURE_LEN],
}

impl Transaction {
    /// 构造并签名一笔交易。
    #[must_use]
    pub fn sign(account: &Account, nonce: u64, body: TxBody) -> Self {
        let from = account.id();
        let public_key = account.public_key();
        let message = signing_message(from, &public_key, nonce, &body);
        let signature = account.sign(&message);
        Self {
            from,
            public_key,
            nonce,
            body,
            signature,
        }
    }

    /// 验证签名与地址绑定。
    ///
    /// # Errors
    ///
    /// 公钥哈希与 `from` 不符时返回 [`ChainError::AddressMismatch`]；
    /// 签名非法时返回 [`ChainError::BadSignature`]。
    pub fn verify(&self) -> Result<(), ChainError> {
        let message = self.signing_message();
        verify_as(self.from, &self.public_key, &message, &self.signature)
    }

    /// 交易哈希。覆盖全部字段，含签名。
    #[must_use]
    pub fn hash(&self) -> [u8; 32] {
        *blake3::hash(&self.encode()).as_bytes()
    }

    fn signing_message(&self) -> Vec<u8> {
        signing_message(self.from, &self.public_key, self.nonce, &self.body)
    }
}

fn signing_message(
    from: AccountId,
    public_key: &[u8; PUBLIC_KEY_LEN],
    nonce: u64,
    body: &TxBody,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    from.encode_into(&mut out);
    put_fixed(&mut out, public_key);
    put_u64(&mut out, nonce);
    body.encode_into(&mut out);
    out
}

impl Encode for Transaction {
    fn encode_into(&self, out: &mut Vec<u8>) {
        self.from.encode_into(out);
        put_fixed(out, &self.public_key);
        put_u64(out, self.nonce);
        self.body.encode_into(out);
        put_fixed(out, &self.signature);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account::SECRET_KEY_LEN;

    fn account(byte: u8) -> Account {
        Account::from_seed(&[byte; SECRET_KEY_LEN])
    }

    #[test]
    fn signature_covers_nonce() {
        let alice = account(1);
        let bob = account(2);
        let tx = Transaction::sign(
            &alice,
            0,
            TxBody::Transfer {
                to: bob.id(),
                amount: 10,
            },
        );
        let mut tampered = tx.clone();
        tampered.nonce = 1;
        assert_eq!(tampered.verify(), Err(ChainError::BadSignature));
    }

    #[test]
    fn signature_covers_amount() {
        let alice = account(1);
        let bob = account(2);
        let tx = Transaction::sign(
            &alice,
            0,
            TxBody::Transfer {
                to: bob.id(),
                amount: 10,
            },
        );
        let mut tampered = tx.clone();
        tampered.body = TxBody::Transfer {
            to: bob.id(),
            amount: 1_000,
        };
        assert_eq!(tampered.verify(), Err(ChainError::BadSignature));
    }

    #[test]
    fn different_bodies_encode_differently() {
        let bob = account(2);
        let a = TxBody::Transfer {
            to: bob.id(),
            amount: 1,
        };
        let b = TxBody::Stake { amount: 1 };
        assert_ne!(a.encode(), b.encode());
    }
}
