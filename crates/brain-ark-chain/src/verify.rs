//! 乐观抽查。
//!
//! 这不是零知识证明，是"默认相信、随机抽查、抓到重罚"。它不给数学保证，
//! 但能把作弊的期望收益压到负数——这是当前能做的最诚实的一档。
//!
//! 判定的安全性只依赖一个前提：**账户有可被没收的质押**。没有质押的账户，
//! 惩罚只是一句话，换个地址就能重来。所以账本把质押作为发行的前置条件。

use crate::error::ChainError;

/// 抽查结论。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// 重算结果与提交一致。
    Verified,
    /// 重算结果不同，判定作弊。
    Faulted,
}

/// 比对一个凭证提交的结果哈希与重算结果。
#[must_use]
pub fn judge(expected: &[u8; 32], recomputed: &[u8; 32]) -> Verdict {
    if expected == recomputed {
        Verdict::Verified
    } else {
        Verdict::Faulted
    }
}

/// 抽查策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuditPolicy {
    /// 抽查比例，百分比，取值 1..=100。
    pub sample_percent: u8,
    /// 抓到作弊时没收的倍数，相对单次收益。`1` 表示只没收本次收益。
    pub penalty_multiple: u32,
}

impl AuditPolicy {
    /// 检查参数是否在允许范围内。
    ///
    /// # Errors
    ///
    /// 抽查比例为 0 或超过 100、处罚倍数小于 1 时返回 [`ChainError::InvalidParameter`]。
    pub fn validate(&self) -> Result<(), ChainError> {
        if self.sample_percent == 0 || self.sample_percent > 100 {
            return Err(ChainError::InvalidParameter("sample_percent"));
        }
        if self.penalty_multiple == 0 {
            return Err(ChainError::InvalidParameter("penalty_multiple"));
        }
        Ok(())
    }

    /// 作弊的期望收益是否为负。
    ///
    /// 设单次收益为 `R`、抽查率 `p`、没收倍数 `k`，期望收益为
    /// `R × (1 - p × (1 + k))`。要它为负，需要 `p × (1 + k) > 1`。
    ///
    /// 这个判据只用整数比较，不引入浮点：策略参数一旦参与共识，
    /// 浮点在不同平台上的舍入差异会让"是否安全"的结论不一致。
    #[must_use]
    pub fn cheating_unprofitable(&self) -> bool {
        u64::from(self.sample_percent) * (1 + u64::from(self.penalty_multiple)) > 100
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_results_verify() {
        let hash = [7_u8; 32];
        assert_eq!(judge(&hash, &hash), Verdict::Verified);
    }

    #[test]
    fn different_results_fault() {
        assert_eq!(judge(&[1; 32], &[2; 32]), Verdict::Faulted);
    }

    #[test]
    fn ten_percent_sampling_needs_a_large_penalty() {
        // 只抽 10% 时，没收倍数必须超过 9 才让作弊亏本。
        let weak = AuditPolicy {
            sample_percent: 10,
            penalty_multiple: 5,
        };
        let strong = AuditPolicy {
            sample_percent: 10,
            penalty_multiple: 12,
        };
        assert!(!weak.cheating_unprofitable());
        assert!(strong.cheating_unprofitable());
    }

    #[test]
    fn full_sampling_is_always_safe() {
        let policy = AuditPolicy {
            sample_percent: 100,
            penalty_multiple: 1,
        };
        assert!(policy.cheating_unprofitable());
    }

    #[test]
    fn invalid_policies_are_rejected() {
        let zero_sample = AuditPolicy {
            sample_percent: 0,
            penalty_multiple: 1,
        };
        assert_eq!(
            zero_sample.validate(),
            Err(ChainError::InvalidParameter("sample_percent"))
        );
        let zero_penalty = AuditPolicy {
            sample_percent: 10,
            penalty_multiple: 0,
        };
        assert_eq!(
            zero_penalty.validate(),
            Err(ChainError::InvalidParameter("penalty_multiple"))
        );
    }
}
