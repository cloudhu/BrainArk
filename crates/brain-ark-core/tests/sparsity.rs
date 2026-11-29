//! 扇出上限：必须真的降突触数、不能掐断发散通路、且完全确定。
//!
//! 这三条是扩容的前提。少任何一条，`--scale` 要么跑不动，要么跑出来的东西
//! 已经不是原来那颗脑。

use bevy_app::App;
use brain_ark_core::{
    BrainConfig, BrainPlugin, IdRegistry, NeuronId, Region, Synapses, Target, build_brain,
};

fn app_with(config: &BrainConfig) -> App {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    build_brain(app.world_mut(), config);
    app
}

/// 全网突触总数。
fn synapse_count(app: &mut App) -> usize {
    let mut query = app.world_mut().query::<&Synapses>();
    query.iter(app.world()).map(|s| s.outgoing.len()).sum()
}

/// 每个神经元（按编号排序）的出突触指纹：`(源编号, 目标编号, 权重位模式)`。
///
/// 用编号而不是实体：实体是分配器发的，两次建网本就不同，拿它比会永远不等。
fn wiring(app: &mut App) -> Vec<(NeuronId, Vec<(NeuronId, u32)>)> {
    let ids: std::collections::HashMap<_, _> = app
        .world()
        .resource::<IdRegistry>()
        .iter()
        .map(|(id, entity)| (entity, id))
        .collect();
    let mut query = app
        .world_mut()
        .query::<(bevy_ecs::entity::Entity, &Synapses)>();
    let mut rows: Vec<(NeuronId, Vec<(NeuronId, u32)>)> = query
        .iter(app.world())
        .filter_map(|(entity, synapses)| {
            let source = *ids.get(&entity)?;
            let mut edges: Vec<(NeuronId, u32)> = synapses
                .outgoing
                .iter()
                .filter_map(|synapse| match synapse.target {
                    Target::Local(target) => Some((*ids.get(&target)?, synapse.weight.to_bits())),
                    Target::Remote(id) => Some((id, synapse.weight.to_bits())),
                })
                .collect();
            edges.sort_unstable();
            Some((source, edges))
        })
        .collect();
    rows.sort_unstable_by_key(|(source, _)| *source);
    rows
}

/// 指向某个脑区神经元的入边数，按目标分别统计。
fn in_degrees(app: &mut App, region: &Region) -> Vec<usize> {
    let targets: Vec<bevy_ecs::entity::Entity> = {
        let mut query = app
            .world_mut()
            .query::<(bevy_ecs::entity::Entity, &Region)>();
        query
            .iter(app.world())
            .filter(|(_, actual)| *actual == region)
            .map(|(entity, _)| entity)
            .collect()
    };
    let index: std::collections::HashMap<bevy_ecs::entity::Entity, usize> = targets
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

#[test]
fn fanout_lowers_the_synapse_count() {
    // 规模不能太小：小网的投影往往只有十几个目标，上限一放宽就等于全连，
    // 抽样省不下东西。实测 `scale=30, fanout=8` 是 70 670 → 30 590 条。
    let dense = synapse_count(&mut app_with(&BrainConfig::scaled(30)));
    let sparse = synapse_count(&mut app_with(&BrainConfig::scaled(30).with_fanout(8)));
    assert!(
        sparse * 2 < dense,
        "扇出上限没起作用：全连接 {dense} 条，限制后 {sparse} 条"
    );
}

#[test]
fn fanout_does_not_starve_a_divergent_projection() {
    // 丘脑中继只有个位数细胞、V1 有几十个。这时限制源扇出等于让多数 V1
    // 收不到任何输入——通路被掐断，而不是被稀疏化。实测正是这个 bug 把
    // `scale=1000` 时 V1 的发放迹从 0.13 打到 0.001。
    let config = BrainConfig::scaled(12).with_fanout(4);
    let mut app = app_with(&config);
    let degrees = in_degrees(&mut app, &Region::Cortex(brain_ark_core::CorticalArea::V1));
    assert!(!degrees.is_empty(), "V1 一个神经元都没有");
    let starved = degrees.iter().filter(|degree| **degree == 0).count();
    assert_eq!(
        starved,
        0,
        "{} 个 V1 神经元一条入边都没有（共 {} 个）",
        starved,
        degrees.len()
    );
}

#[test]
fn fanout_is_deterministic() {
    let config = BrainConfig::scaled(6).with_fanout(8);
    let first = wiring(&mut app_with(&config));
    let second = wiring(&mut app_with(&config));
    assert_eq!(
        first, second,
        "同一配置两次建网得到不同拓扑，分片与单机就不可能逐位相等"
    );
}

#[test]
fn fanout_changes_the_topology() {
    // 反过来说：限制扇出必须真的换了一张图。若两者相同，说明上限被静默忽略，
    // 而「扩容后耗时仍然平方增长」这类问题会以「参数没效果」的面目出现。
    let dense = wiring(&mut app_with(&BrainConfig::scaled(6)));
    let sparse = wiring(&mut app_with(&BrainConfig::scaled(6).with_fanout(8)));
    assert_ne!(dense, sparse, "加了扇出上限，拓扑却没变");
}
