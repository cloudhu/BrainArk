//! 临时探针：训练到底是「学不动」还是「把网络练死了」。
//!
//! 界面上的学习页一度显示准确率与两个距离全部归零，这有两种完全不同的解释：
//! 一是表征塌缩成同一个点，二是网络干脆不发放了。曲线长得一样，结论却相反。
//! 这里把每个 epoch 的累计发放增量打出来，并对照不同稳态速率。

use bevy::ecs::entity::Entity;
use brain_ark_core::{BrainConfig, Modality};
use brain_ark_viz::face::{CHANNEL_FEATURES, extract_features_from_image};
use brain_ark_viz::samples::sample_face;

use brain_ark_viz::train::{Trainer, TrainingItem};

fn items() -> Vec<TrainingItem> {
    let mut result = Vec::new();
    for identity in 0..4 {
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

fn targets(handles: &brain_ark_core::BrainHandles) -> Vec<Entity> {
    let mut entities = Vec::new();
    for id in brain_ark_core::FacePatchId::all() {
        entities.extend(handles.face_patches.get(&id).into_iter().flatten().copied());
    }
    entities
}

fn main() {
    for rate in [0.0_f32, 0.001, 0.0002] {
        let config = BrainConfig {
            seed: 42,
            face_patch: 4,
            cortical: 2,
            interneurons: true,
            auditory: 0,
            language: 0,
            ..BrainConfig::default()
        };
        let mut trainer = Trainer::new(config, items(), targets, 5);
        trainer.set_homeostasis_rate(rate);
        println!("--- 稳态速率 {rate} ---");
        let mut previous = 0_u64;
        while let Some(stats) = trainer.step() {
            println!(
                "  epoch {} acc={:.3} margin={:+.3} same={:.3} diff={:.3} w={:.4} 本轮发放={} 读出={:?}",
                stats.epoch,
                stats.accuracy,
                stats.margin,
                stats.same_mean,
                stats.diff_mean,
                stats.mean_weight,
                stats.total_spikes - previous,
                trainer.readout_activity()
            );
            previous = stats.total_spikes;
        }
        println!();
    }
}
