//! 容量：加宽感官入口 + 限制扇入之后，规模必须真的转化成表征能力。
//!
//! 这组用例守的是本项目的核心判断——「神经元更多」本身不是目的。此前的实测
//! 是：`scale=1000` 时有 76 062 个神经元，V1 的 3002 个细胞却只有 2 种发放
//! 时间序列、V2 的 3000 个只有 1 种。它们全都在发放，但发的是同一个东西。

use bevy_app::App;
use bevy_ecs::prelude::*;
use brain_ark_core::{
    BrainConfig, BrainPlugin, BrainSchedule, CorticalArea, Feature, Modality, Region, Stimulus,
    StimulusQueue, Synapses, Target, build_brain, observe,
};

fn app_with(config: &BrainConfig) -> App {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    build_brain(app.world_mut(), config);
    app
}

/// 注入面孔刺激跑若干 tick，返回 V1 的 `(模式数, 发放数, 沉默数)`。
fn run_face(config: &BrainConfig, ticks: u64) -> (usize, usize, usize) {
    let mut app = app_with(config);
    let stimulus = Stimulus::new(
        Modality::Vision,
        &[
            Feature::EyePair,
            Feature::Nose,
            Feature::Mouth,
            Feature::Contour,
        ],
    );
    for tick in 0..ticks {
        if tick % 10 == 0 {
            app.world_mut()
                .resource_mut::<StimulusQueue>()
                .pending
                .push(stimulus.clone());
        }
        app.world_mut().run_schedule(BrainSchedule);
    }
    observe::pattern_diversity(app.world_mut(), &Region::Cortex(CorticalArea::V1))
}

/// 指向某个脑区神经元的入边数。
fn in_degrees(app: &mut App, region: &Region) -> Vec<usize> {
    let targets: Vec<Entity> = {
        let mut query = app.world_mut().query::<(Entity, &Region)>();
        query
            .iter(app.world())
            .filter(|(_, actual)| *actual == region)
            .map(|(entity, _)| entity)
            .collect()
    };
    let index: std::collections::HashMap<Entity, usize> = targets
        .iter()
        .enumerate()
        .map(|(slot, entity)| (*entity, slot))
        .collect();
    let mut degrees = vec![0_usize; targets.len()];
    let mut query = app.world_mut().query::<&Synapses>();
    for synapses in query.iter(app.world()) {
        for synapse in &synapses.outgoing {
            let Target::Local(target) = synapse.target else {
                continue;
            };
            if let Some(&slot) = index.get(&target) {
                degrees[slot] += 1;
            }
        }
    }
    degrees
}

/// 扇入必须把每目标入度摁在常数上，否则扩容只是把下游打饱和。
///
/// 全连接时 V1 → Pl 的入度会从 `scale=1` 的 3 一路涨到 `scale=100` 的 300，
/// 每条 0.15，合计 45 mV，而静息到阈值只差 15 mV——那不是更大的脑，是饱和的脑。
#[test]
fn fanin_holds_in_degree_flat_as_the_brain_grows() {
    let mut means = Vec::new();
    for scale in [30, 100] {
        let mut app = app_with(&BrainConfig::scaled(scale).with_fanin(8));
        let degrees = in_degrees(&mut app, &Region::Cortex(CorticalArea::V1));
        assert!(!degrees.is_empty());
        let mean = degrees.iter().sum::<usize>() as f64 / degrees.len() as f64;
        means.push(mean);
        // 8 条来自视觉中继，另有 PV 归一化池的抑制入边（2 条）。
        assert!(
            (8.0..=16.0).contains(&mean),
            "scale={scale} 时 V1 的平均入度是 {mean:.1}，应当被扇入摁在 8~10 附近"
        );
    }
    assert!(
        (means[0] - means[1]).abs() < 4.0,
        "规模涨了 3 倍多，平均入度却从 {:.1} 变到 {:.1}：驱动强度在跟着规模变",
        means[0],
        means[1]
    );
}

/// 加宽感官入口之后，规模必须抬高活动模式的种类数。
///
/// 这是本轮的核心断言。没有这条，`--scale` 就只是个让仿真变慢的旋钮：
/// 实测未加宽入口时，`scale=1000` 的 V1 有 3002 个细胞却只有 2 种模式，
/// 与 `scale=1` 的 3 个细胞一模一样。
#[test]
fn scaling_raises_pattern_diversity() {
    const TICKS: u64 = 40;
    let small = run_face(&BrainConfig::scaled(30).with_fanin(8), TICKS);
    let large = run_face(&BrainConfig::scaled(100).with_fanin(8), TICKS);

    // 沉默的细胞不算模式：全场不发放时多样性看起来是 1，那是个假象。
    assert!(
        small.0 > 2,
        "scale=30 的 V1 只有 {} 种模式（发放 {}，沉默 {}），入口加宽没起作用",
        small.0,
        small.1,
        small.2
    );
    assert!(
        large.0 > small.0,
        "规模涨了 3 倍多，模式数却没涨：{} → {}（发放 {} / {}）",
        small.0,
        large.0,
        small.1,
        large.1
    );
}

/// 入口宽度为 1 时必须与旧拓扑一致，既有实验的基线不能因为加了旋钮而漂移。
#[test]
fn unit_sensory_width_keeps_the_legacy_topology() {
    let config = BrainConfig::scaled(10);
    assert_eq!(config.sensory, 10);
    let legacy = config.clone().with_fanin(0).with_fanout(0);
    let mut slim = legacy.clone();
    slim.sensory = 1;
    let synapses = |config: &BrainConfig| {
        let mut app = app_with(config);
        let mut query = app.world_mut().query::<&Synapses>();
        query
            .iter(app.world())
            .map(|s| s.outgoing.len())
            .sum::<usize>()
    };
    assert!(
        synapses(&slim) < synapses(&legacy),
        "入口从 1 加宽到 10，突触总数却没变"
    );
}
