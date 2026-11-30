//! 账本可能失败的方式。
//!
//! 每一条都对应一个具体的拒绝理由，而不是统一的 `Invalid`。理由是：账本的错误
//! 会直接变成"这笔钱为什么没到账"，运维需要能区分"签名不对"和"nonce 跳号"。
//! 用字符串装错误信息会让调用方只能靠匹配文本，那等于没有类型。

use std::fmt;

/// 账本与凭证操作中的错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChainError {
    /// 系统熵不可用，无法生成密钥。
    ///
    /// 这时必须失败而不是退回时间戳做种子：弱密钥比没有密钥更危险。
    Entropy,
    /// 十六进制串长度或字符非法。
    BadHex,
    /// 公钥导出的地址与交易声明的发送方不一致。
    ///
    /// 攻击者可以拿别人的公钥配上自己的地址，这条检查把两者绑死。
    AddressMismatch,
    /// 签名验证失败。
    BadSignature,
    /// `nonce` 不是期望值。严格相等，不接受跳号。
    BadNonce {
        /// 账本期望的 `nonce`。
        expected: u64,
        /// 交易实际携带的 `nonce`。
        got: u64,
    },
    /// 可用余额不足。`available` 不含已质押部分。
    InsufficientFunds {
        /// 可用余额。
        available: u64,
        /// 本次需要支出的金额。
        needed: u64,
    },
    /// 质押余额不足。
    InsufficientStake {
        /// 已质押金额。
        available: u64,
        /// 本次需要质押或解押的金额。
        needed: u64,
    },
    /// 区块高度或前序哈希与链顶不符。
    ChainBroken,
    /// 区块签发者不是被授权的发行方。
    NotIssuer,
    /// 区块头记录的默克尔根与交易集合不符。
    BadMerkleRoot,
    /// 应用区块后算出的状态根与区块头不符。
    ///
    /// 这是"账本被篡改"的兜底检查：任何一笔被偷偷改动的余额都会让状态根对不上。
    BadStateRoot,
    /// 引用的算力凭证不存在。
    UnknownReceipt,
    /// 奖励金额与凭证折算结果不符。
    ///
    /// 金额由协议计算，不接受发送方自填——否则发行方可以随意铸币。
    RewardMismatch {
        /// 协议按凭证算出的金额。
        expected: u64,
        /// 交易声明的金额。
        got: u64,
    },
    /// 数值运算溢出。
    Overflow,
    /// 规范字节无法解析回结构。
    ///
    /// 截断、长度不符、或尾部有余料都归到这里。尾部余料必须拒绝：否则同一份凭证
    /// 会有两个字节表示、两个哈希，而它们指向同一笔清算。
    BadEncoding,
    /// 参数超出允许范围。
    InvalidParameter(&'static str),
    /// 合计中出现同一份额号两次。
    ///
    /// 两片算的是同一批神经元，合计时把它们相加等于凭空多算一份算力。
    DuplicateShare(u32),
    /// 合计的份额不全。
    ///
    /// 少一片就让整轮合计作废，而不是按已有份额付——否则「漏报最贵那片」
    /// 会成为降低被抽查面的手段。
    IncompleteShares {
        /// 凭证声明的份额总数。
        expected: u32,
        /// 实际收到的份数。
        got: u32,
    },
}

impl fmt::Display for ChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Entropy => write!(f, "系统熵不可用，拒绝生成弱密钥"),
            Self::BadHex => write!(f, "十六进制串格式非法"),
            Self::AddressMismatch => write!(f, "公钥与声明的地址不一致"),
            Self::BadSignature => write!(f, "签名验证失败"),
            Self::BadNonce { expected, got } => {
                write!(f, "nonce 不连续：期望 {expected}，收到 {got}")
            }
            Self::InsufficientFunds { available, needed } => {
                write!(f, "余额不足：可用 {available}，需要 {needed}")
            }
            Self::InsufficientStake { available, needed } => {
                write!(f, "质押不足：已质押 {available}，需要 {needed}")
            }
            Self::ChainBroken => write!(f, "区块未接在当前链顶之后"),
            Self::NotIssuer => write!(f, "区块签发者不是授权的发行方"),
            Self::BadMerkleRoot => write!(f, "默克尔根与交易集合不符"),
            Self::BadStateRoot => write!(f, "状态根不符，账本可能被篡改"),
            Self::UnknownReceipt => write!(f, "引用的算力凭证不存在"),
            Self::RewardMismatch { expected, got } => {
                write!(f, "奖励金额不符：协议算出 {expected}，交易声明 {got}")
            }
            Self::Overflow => write!(f, "数值溢出"),
            Self::BadEncoding => write!(f, "规范字节无法解析"),
            Self::InvalidParameter(name) => write!(f, "参数超出允许范围：{name}"),
            Self::DuplicateShare(index) => write!(f, "份额 {index} 在合计中出现了两次"),
            Self::IncompleteShares { expected, got } => {
                write!(f, "份额不全：应有 {expected} 片，收到 {got} 片")
            }
        }
    }
}

impl std::error::Error for ChainError {}
