//! 发行曲线。
//!
//! 参数是经济设计，不是技术常数：这里的数值只保证"总量收敛"这一条数学性质，
//! 是否合理要在上线前用不同规模下的模拟跑过发行曲线才能定。

/// 第 0 个 epoch 的区块奖励。
pub const INITIAL_REWARD: u64 = 50;
/// 减半间隔（区块数）。
pub const HALVING_INTERVAL: u64 = 210_000;
/// 最多减半次数。超过之后奖励为 0，防止移位溢出。
pub const MAX_HALVINGS: u64 = 64;

/// 高度 `height` 所在 epoch 的区块奖励。
#[must_use]
pub fn epoch_reward(height: u64) -> u64 {
    let halvings = height / HALVING_INTERVAL;
    if halvings >= MAX_HALVINGS {
        // 不移位而是直接返回 0：`>> 64` 在 Rust 里是 panic 而不是 0。
        0
    } else {
        INITIAL_REWARD >> halvings
    }
}

/// 截止到 `height`（不含）累计发行的上限。
///
/// 用于核对"账本里的 `total_supply` 有没有超过曲线"——超过就说明有人绕过了
/// 协议铸币。
#[must_use]
pub fn emitted_until(height: u64) -> u128 {
    let mut total = 0_u128;
    let mut epoch = 0_u64;
    while epoch < MAX_HALVINGS {
        let start = epoch.saturating_mul(HALVING_INTERVAL);
        if start >= height {
            break;
        }
        let blocks = (height - start).min(HALVING_INTERVAL);
        total += u128::from(epoch_reward(start)) * u128::from(blocks);
        epoch += 1;
    }
    total
}

/// 全部 epoch 发行完毕后的总量上限。
///
/// 等于把 [`emitted_until`] 跑到最后一格，**不是**等比级数的理论极限
/// `50 × 210000 × 2 = 21 000 000`。奖励是整数，每次减半都向下截断，
/// 真实上限因此略小于理论值。用实际值当上界，是因为账本核对时比较的正是前者；
/// 拿理论极限去判"是否超发"，判断会永远偏松。
#[must_use]
pub fn supply_ceiling() -> u128 {
    emitted_until(HALVING_INTERVAL.saturating_mul(MAX_HALVINGS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reward_halves_at_interval() {
        assert_eq!(epoch_reward(0), INITIAL_REWARD);
        assert_eq!(epoch_reward(HALVING_INTERVAL - 1), INITIAL_REWARD);
        assert_eq!(epoch_reward(HALVING_INTERVAL), INITIAL_REWARD / 2);
        assert_eq!(epoch_reward(HALVING_INTERVAL * 2), INITIAL_REWARD / 4);
    }

    #[test]
    fn reward_reaches_zero_without_panicking() {
        // 移位量达到 64 时若直接 `>>` 会 panic，这条守着那个分支。
        assert_eq!(epoch_reward(HALVING_INTERVAL * MAX_HALVINGS), 0);
        assert_eq!(epoch_reward(u64::MAX), 0);
    }

    #[test]
    fn emission_converges_to_ceiling() {
        // 跑完所有 epoch，累计发行必须等于上限。
        let height = HALVING_INTERVAL * MAX_HALVINGS;
        assert_eq!(emitted_until(height), supply_ceiling());
    }

    #[test]
    fn ceiling_sits_below_the_analytic_limit() {
        // 整数截断的后果必须被显式承认：真实上限严格小于 50 × 210000 × 2。
        let analytic = u128::from(INITIAL_REWARD) * u128::from(HALVING_INTERVAL) * 2;
        assert!(
            supply_ceiling() < analytic,
            "若这里相等，说明减半没有发生截断，前面的文档该更新了"
        );
    }

    #[test]
    fn emission_is_monotonic() {
        let mut previous = 0;
        for height in [0, 1, HALVING_INTERVAL, HALVING_INTERVAL * 3 + 7] {
            let current = emitted_until(height);
            assert!(current >= previous, "发行量不应下降");
            previous = current;
        }
    }
}
