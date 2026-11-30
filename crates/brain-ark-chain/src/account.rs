//! 账户、地址与签名。
//!
//! Ed25519 而不是 secp256k1：签名是确定性的（同一消息永远得到同一签名），
//! 不存在随机数复用导致私钥泄露这一类事故；同时签名与验证都更快。
//!
//! 地址取公钥的 `blake3` 前缀而非公钥本身。好处有三：交易里短、不必反复暴露公钥、
//! 将来换签名算法时地址格式不必变。代价是**无法从地址恢复公钥**，所以交易必须
//! 自带公钥——验证时先核对「公钥哈希 == 声明的地址」，再验签，两步缺一不可。

use std::fmt;
use std::fmt::Write as _;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

use crate::encode::{Decode, Decoder, Encode, put_fixed};
use crate::error::ChainError;

/// 地址长度（字节）。20 字节 = 160 位，碰撞概率在可预见规模下可忽略。
pub const ADDRESS_LEN: usize = 20;
/// 公钥长度（字节）。
pub const PUBLIC_KEY_LEN: usize = 32;
/// 私钥种子长度（字节）。
pub const SECRET_KEY_LEN: usize = 32;
/// 签名长度（字节）。
pub const SIGNATURE_LEN: usize = 64;

/// 账户地址：公钥哈希的前 20 字节。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AccountId([u8; ADDRESS_LEN]);

impl AccountId {
    /// 由公钥导出地址。
    #[must_use]
    pub fn from_public(public: &[u8; PUBLIC_KEY_LEN]) -> Self {
        let digest = blake3::hash(public);
        let mut bytes = [0_u8; ADDRESS_LEN];
        bytes.copy_from_slice(&digest.as_bytes()[..ADDRESS_LEN]);
        Self(bytes)
    }

    /// 原始字节。
    #[must_use]
    pub fn bytes(&self) -> &[u8; ADDRESS_LEN] {
        &self.0
    }

    /// 转成小写十六进制。
    #[must_use]
    pub fn to_hex(&self) -> String {
        let mut text = String::with_capacity(ADDRESS_LEN * 2);
        for byte in self.0 {
            // 写入 String 不会失败，这里无需处理错误。
            let _ = write!(text, "{byte:02x}");
        }
        text
    }

    /// 解析十六进制地址。大小写均可。
    ///
    /// # Errors
    ///
    /// 长度不是 40 个字符、或含非十六进制字符时返回 [`ChainError::BadHex`]。
    pub fn from_hex(text: &str) -> Result<Self, ChainError> {
        let raw = text.as_bytes();
        if raw.len() != ADDRESS_LEN * 2 {
            return Err(ChainError::BadHex);
        }
        let mut bytes = [0_u8; ADDRESS_LEN];
        let (pairs, _) = raw.as_chunks::<2>();
        for (slot, pair) in bytes.iter_mut().zip(pairs) {
            let high = hex_value(pair[0])?;
            let low = hex_value(pair[1])?;
            *slot = (high << 4) | low;
        }
        Ok(Self(bytes))
    }
}

impl Encode for AccountId {
    fn encode_into(&self, out: &mut Vec<u8>) {
        put_fixed(out, &self.0);
    }
}

impl Decode for AccountId {
    fn decode_from(decoder: &mut Decoder<'_>) -> Result<Self, ChainError> {
        Ok(Self(decoder.fixed::<ADDRESS_LEN>()?))
    }
}

impl fmt::Display for AccountId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

fn hex_value(byte: u8) -> Result<u8, ChainError> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(ChainError::BadHex),
    }
}

/// 持有私钥的账户。
///
/// 私钥只存在于内存与本机密钥文件，任何接口都不提供导出：一旦有了 `secret_bytes()`
/// 这类方法，它迟早会被日志、调试输出或序列化路径带出去。需要持久化时由调用方
/// 直接写文件，把风险留在明确的边界上。
pub struct Account {
    signing: SigningKey,
}

impl Account {
    /// 从系统熵生成新账户。
    ///
    /// # Errors
    ///
    /// 系统熵不可用时返回 [`ChainError::Entropy`]。此时拒绝生成，而不是退回时间戳
    /// 之类的弱种子：弱密钥比没有密钥更危险，因为它看起来是有效的。
    pub fn generate() -> Result<Self, ChainError> {
        let mut seed = [0_u8; SECRET_KEY_LEN];
        getrandom::fill(&mut seed).map_err(|_| ChainError::Entropy)?;
        Ok(Self::from_seed(&seed))
    }

    /// 从 32 字节种子重建账户（用于加载本机密钥文件）。
    ///
    /// 测试里也用这个入口固定密钥，避免用随机账户写不可复现的断言。
    #[must_use]
    pub fn from_seed(seed: &[u8; SECRET_KEY_LEN]) -> Self {
        Self {
            signing: SigningKey::from_bytes(seed),
        }
    }

    /// 地址。
    #[must_use]
    pub fn id(&self) -> AccountId {
        AccountId::from_public(&self.public_key())
    }

    /// 公钥。
    #[must_use]
    pub fn public_key(&self) -> [u8; PUBLIC_KEY_LEN] {
        self.signing.verifying_key().to_bytes()
    }

    /// 对消息签名。
    ///
    /// Ed25519 对任意长度消息都能签，不存在"消息太长签不了"的失败分支；
    /// 这里用 `expect` 是因为该不变量由算法保证，而不是因为懒得处理错误。
    #[must_use]
    pub fn sign(&self, message: &[u8]) -> [u8; SIGNATURE_LEN] {
        self.signing.sign(message).to_bytes()
    }
}

/// 用给定公钥验证签名。
///
/// # Errors
///
/// 公钥无法解压为合法曲线点、签名格式非法、或签名与消息不匹配时，
/// 一律返回 [`ChainError::BadSignature`]。
pub fn verify(
    public: &[u8; PUBLIC_KEY_LEN],
    message: &[u8],
    signature: &[u8; SIGNATURE_LEN],
) -> Result<(), ChainError> {
    let key = VerifyingKey::from_bytes(public).map_err(|_| ChainError::BadSignature)?;
    let parsed = Signature::try_from(signature.as_slice()).map_err(|_| ChainError::BadSignature)?;
    // `verify_strict` 而不是 `verify`：严格模式拒绝非规范的标量与混合阶公钥，
    // 这两类可延展性在多方验证场景里会被用来制造"同一签名多种解释"。
    key.verify_strict(message, &parsed)
        .map_err(|_| ChainError::BadSignature)
}

/// 核对「公钥哈希 == 声明地址」并验签。
///
/// # Errors
///
/// 公钥与声明地址不符时返回 [`ChainError::AddressMismatch`]；签名非法时返回
/// [`ChainError::BadSignature`]。两步的顺序不能颠倒：先验签再比地址，等于允许
/// 用别人的公钥冒充，只要签名是那把自己的。
pub fn verify_as(
    claimed: AccountId,
    public: &[u8; PUBLIC_KEY_LEN],
    message: &[u8],
    signature: &[u8; SIGNATURE_LEN],
) -> Result<(), ChainError> {
    if AccountId::from_public(public) != claimed {
        return Err(ChainError::AddressMismatch);
    }
    verify(public, message, signature)
}

impl fmt::Debug for Account {
    /// 只打印地址。私钥不得进入任何日志或 `dbg!` 输出。
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Account")
            .field("id", &self.id().to_hex())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_account(byte: u8) -> Account {
        Account::from_seed(&[byte; SECRET_KEY_LEN])
    }

    #[test]
    fn signature_roundtrip() {
        let account = deterministic_account(7);
        let message = b"brain ark";
        let signature = account.sign(message);
        verify(&account.public_key(), message, &signature).expect("签名应当通过验证");
    }

    #[test]
    fn tampered_message_is_rejected() {
        let account = deterministic_account(7);
        let signature = account.sign(b"brain ark");
        assert_eq!(
            verify(&account.public_key(), b"brain arj", &signature),
            Err(ChainError::BadSignature)
        );
    }

    #[test]
    fn address_must_match_public_key() {
        let alice = deterministic_account(1);
        let bob = deterministic_account(2);
        let message = b"transfer";
        let signature = bob.sign(message);
        // 用 Bob 的签名冒充 Alice：公钥哈希不等于声明地址，必须在验签之前就被拒绝。
        assert_eq!(
            verify_as(alice.id(), &bob.public_key(), message, &signature),
            Err(ChainError::AddressMismatch)
        );
    }

    #[test]
    fn hex_roundtrip() {
        let account = deterministic_account(9);
        let id = account.id();
        let parsed = AccountId::from_hex(&id.to_hex()).expect("十六进制应当可解析");
        assert_eq!(parsed, id);
    }

    #[test]
    fn malformed_hex_is_rejected() {
        assert_eq!(AccountId::from_hex("zz"), Err(ChainError::BadHex));
        assert_eq!(AccountId::from_hex(""), Err(ChainError::BadHex));
    }

    #[test]
    fn debug_does_not_leak_secret() {
        let account = deterministic_account(3);
        let text = format!("{account:?}");
        assert!(text.contains(&account.id().to_hex()));
        assert!(!text.contains("signing"));
    }
}
