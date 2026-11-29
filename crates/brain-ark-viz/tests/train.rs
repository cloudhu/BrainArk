//! 训练驱动测试：确定性、可塑性确实落到权重上、网络没有在训练中被打死，
//! 以及一条**边界断言**——当前模型达不到类别分离，这条测试守的就是这个结论。
//!
//! 最后一条看起来像在测试「失败」。它有实际用处：哪天模型的判别裕度真的转正了，
//! 这条测试会失败，提醒我们把学习页那段「为什么学不会」的说明改掉。
//! 反过来，若没有它，界面上的解释与代码就会慢慢各说各话。

use bevy::ecs::entity::Entity;
use brain_ark_core::{BrainConfig, BrainHandles, Modality};
use brain_ark_viz::face::{CHANNEL_FEATURES, extract_features_from_image};
use brain_ark_viz::samples::sample_face;
use brain_ark_viz::train::{LearningCurve, Trainer, TrainingItem};

/// 4 个样本、2 个类别。样本量刻意压小：这里验的是驱动逻辑，不是收敛。
fn items() -> Vec<TrainingItem> {
    let mut result = Vec::new();
    for identity in 0..2 {
        for variation in 0..2 {
            let image = sample_face(identity, variation);
            let features = extract_features_from_image(&image);
            result.push(TrainingItem {
                label: identity,
                modality: Modality::Vision,
                channels: CHANNEL_FEATURES
                    .iter()
                    .copied()
                    .zip(features.channels)
                    .collect(),
            });
        }
    }
    result
}

fn targets(handles: &BrainHandles) -> Vec<Entity> {
    let mut entities = Vec::new();
    for id in brain_ark_core::FacePatchId::all() {
        entities.extend(handles.face_patches.get(&id).into_iter().flatten().copied());
    }
    entities
}

fn config(seed: u64) -> BrainConfig {
    BrainConfig {
        seed,
        face_patch: 2,
        cortical: 2,
        interneurons: true,
        auditory: 0,
        language: 0,
        ..BrainConfig::default()
    }
}

fn train(seed: u64, epochs: usize) -> LearningCurve {
    let mut trainer = Trainer::new(config(seed), items(), targets, epochs);
    trainer.run_to_end()
}

#[test]
fn curve_covers_every_epoch() {
    let curve = train(42, 3);
    // `total_epochs` 是训练轮数，不含未训练的基线；故统计行数为 训练轮数 + 1。
    assert_eq!(curve.epochs.len(), 4, "应包含基线在内的 4 行统计");
    assert_eq!(curve.samples, 4);
    assert_eq!(curve.classes, 2);
    assert_eq!(curve.baseline().map(|stats| stats.epoch), Some(0));
    assert_eq!(curve.latest().map(|stats| stats.epoch), Some(3));
    assert!(
        curve
            .epochs
            .iter()
            .all(|stats| (0.0..=1.0).contains(&stats.accuracy))
    );
    assert!(
        curve
            .epochs
            .iter()
            .all(|stats| stats.mean_weight.is_finite())
    );
}

#[test]
fn training_is_deterministic() {
    let first = train(42, 2);
    let second = train(42, 2);
    for (a, b) in first.epochs.iter().zip(second.epochs.iter()) {
        assert_eq!(
            a.accuracy.to_bits(),
            b.accuracy.to_bits(),
            "同种子准确率不一致"
        );
        assert_eq!(a.margin.to_bits(), b.margin.to_bits(), "同种子裕度不一致");
        assert_eq!(
            a.mean_weight.to_bits(),
            b.mean_weight.to_bits(),
            "同种子权重不一致"
        );
    }
}

/// 一次训练必须真的动到权重，否则「学习页」演示的就不是可塑性。
#[test]
fn plasticity_actually_moves_weights() {
    let curve = train(42, 2);
    assert!(
        curve.weights_moved(),
        "训练后平均权重没有变化，STDP 没有落到突触上"
    );
}

/// 训练期间网络必须持续发放。
///
/// 这一条是被一次真实故障逼出来的：训练一度把网络打成静默，准确率、
/// 同类距离、异类距离同时归零，曲线看起来像「学到了零」，其实是没在跑。
/// 只看准确率发现不了这件事，必须看累计发放数是否还在增长。
#[test]
fn network_keeps_firing_during_training() {
    let curve = train(42, 2);
    let spikes: Vec<u64> = curve
        .epochs
        .iter()
        .map(|stats| stats.total_spikes)
        .collect();
    assert!(spikes[0] > 0, "基线评估阶段就没有脉冲");
    for pair in spikes.windows(2) {
        assert!(
            pair[1] > pair[0],
            "累计发放数没有增长（{} → {}），网络在训练中静默了",
            pair[0],
            pair[1]
        );
    }
}

/// 边界断言：当前模型达不到类别分离。
///
/// 若这条失败（判别裕度转正），说明模型边界变了：请同步修改
/// `crates/brain-ark-viz/src/ui/learn.rs` 里「为什么学不会」那两段说明，
/// 再放宽这里。不要让界面继续讲一个已经不成立的故事。
#[test]
fn class_separation_is_not_reached() {
    let curve = train(42, 3);
    let latest = curve.latest().expect("至少应有一个 epoch");
    assert!(
        latest.margin.abs() < 0.05,
        "判别裕度变成了 {:+.3}，模型边界可能已经改变",
        latest.margin
    );
    assert!(
        !curve.improved(),
        "准确率较基线提升了（{:.3} → {:.3}），学习页的结论需要重写",
        curve.baseline().map_or(0.0, |stats| stats.accuracy),
        latest.accuracy
    );
}
