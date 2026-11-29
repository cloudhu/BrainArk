//! 检视器的集成测试：探针的非侵入性、调度顺序、计数口径与实体覆盖。
//!
//! 这些断言守的是「界面上的数字没有说谎」。面板塌陷靠截图发现，
//! 数字错了却不会 panic——只能靠这里。

use bevy::prelude::*;
use brain_ark_core::{
    BrainClock, BrainConfig, BrainPlugin, BrainSchedule, Destroyed, Feature, Membrane, Metrics,
    Modality, Neuron, SimConfig, Synapses, build_brain,
};
use brain_ark_viz::inspector::{
    Filter, Inspector, PROBE_SYSTEMS, SIM_SYSTEMS, SortBy, install_probes,
};
use brain_ark_viz::sim;

/// 构造一个实例；`probe` 为真时装上检视器探针。
fn build(probe: bool) -> App {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    build_brain(app.world_mut(), &BrainConfig::default());
    if probe {
        install_probes(&mut app);
    }
    app
}

/// 按固定节律注入同一组刺激，跑 `ticks` 步。
fn run(app: &mut App, ticks: u64) {
    let channels = [
        (Feature::Edge, 0.9_f32),
        (Feature::Nose, 0.7),
        (Feature::Mouth, 0.5),
        (Feature::PitchMid, 0.8),
    ];
    for tick in 0..ticks {
        if tick % 5 == 0 {
            sim::push_stimuli(app, Modality::Vision, &channels[..3]);
            sim::push_stimuli(app, Modality::Audition, &channels[3..]);
        }
        app.world_mut().run_schedule(BrainSchedule);
    }
}

/// 探针只读时钟、只写自己的资源，因此不得改变仿真数值。
///
/// 这条断言的存在理由：如果观测会改变被观测对象，那么界面上看到的
/// 「模型行为」就不是模型本身的行为，后续所有调优推论都建在沙子上。
/// 而这类污染不会报错，只会让结果缓慢偏移。
#[test]
fn probes_do_not_change_simulation() {
    let mut plain = build(false);
    let mut probed = build(true);
    run(&mut plain, 200);
    run(&mut probed, 200);

    let plain_metrics = *plain.world().resource::<Metrics>();
    let probed_metrics = *probed.world().resource::<Metrics>();
    assert!(plain_metrics.total_spikes > 0, "未产生任何脉冲，测试无意义");
    assert_eq!(
        plain_metrics.total_spikes, probed_metrics.total_spikes,
        "装探针后累计发放变了：{} vs {}",
        plain_metrics.total_spikes, probed_metrics.total_spikes
    );
    assert_eq!(
        plain_metrics.delivered, probed_metrics.delivered,
        "装探针后累计投递变了"
    );

    // 逐个膜电位比到位：累计计数相同还不够，状态可能已经分叉。
    let mut plain_query = plain.world_mut().query::<&Membrane>();
    let mut plain_states: Vec<(u32, u32)> = plain_query
        .iter(plain.world())
        .map(|membrane| (membrane.potential.to_bits(), membrane.resting.to_bits()))
        .collect();
    let mut probed_query = probed.world_mut().query::<&Membrane>();
    let mut probed_states: Vec<(u32, u32)> = probed_query
        .iter(probed.world())
        .map(|membrane| (membrane.potential.to_bits(), membrane.resting.to_bits()))
        .collect();
    plain_states.sort_unstable();
    probed_states.sort_unstable();
    assert_eq!(plain_states, probed_states, "装探针后膜电位出现分叉");
}

/// 调度里确实多了 9 个探针，且执行顺序与名单一致。
#[test]
fn schedule_reports_every_system() {
    let mut inspector = Inspector::new();
    assert_eq!(
        inspector.nodes,
        SIM_SYSTEMS.len() + PROBE_SYSTEMS,
        "调度节点数应为 8 个仿真系统加 9 个探针"
    );

    inspector.step(1);
    assert!(
        inspector.order_ok,
        "调度实际执行顺序与 SIM_SYSTEMS 不一致——名单过期了，界面上的耗时会挂到错误的系统名下"
    );

    // 探针每 tick 写一次；跑过 n 个 tick 后采样次数应同步增长。
    inspector.step(9);
    assert_eq!(inspector.probe_samples(), 10, "探针采样次数应等于 tick 数");
}

/// 采样里的各列必须互相自洽，不能出现「遍历 138 个、发放 0 个、存活 0 个」这种矛盾。
#[test]
fn sample_counts_are_consistent() {
    let mut inspector = Inspector::new();
    inspector.step(50);
    let sample = inspector.sample;

    assert!(sample.alive > 0, "存活神经元数为 0");
    assert_eq!(
        sample.traversed[4], sample.alive,
        "integrate_and_fire 遍历的实体数应等于全部存活神经元"
    );
    assert_eq!(
        sample.traversed[6], sample.alive,
        "homeostasis 遍历全部神经元（其中只有兴奋性会被调整）"
    );
    assert_eq!(
        sample.work[4], sample.spikes,
        "一个神经元在一个 tick 内最多发放一次，发放神经元数应等于本 tick 脉冲数"
    );
    // 遍历突触数应与实体表里各行的突触数之和一致。
    let rows = inspector.collect_rows(Filter::default());
    let synapse_sum: u32 = rows.iter().map(|row| row.synapses).sum();
    assert_eq!(
        sample.synapses, synapse_sum,
        "采样里的突触总数与实体表不一致"
    );
    // 存活实体数不应少于神经元数：剩余的是每个 Resource 占的实体槽。
    assert!(
        sample.entities >= sample.alive,
        "存活实体 {} 少于神经元 {}",
        sample.entities,
        sample.alive
    );
}

/// 实体表覆盖每一个存活神经元，不重不漏。
#[test]
fn rows_cover_every_neuron() {
    let mut inspector = Inspector::new();
    inspector.step(20);

    let mut query = inspector
        .world_mut()
        .query_filtered::<Entity, (With<Neuron>, Without<Destroyed>)>();
    let expected = query.iter(inspector.world()).count();

    let rows = inspector.collect_rows(Filter::default());
    assert_eq!(rows.len(), expected, "实体表行数与存活神经元数不一致");

    let mut seen: Vec<u32> = rows.iter().map(|row| row.index).collect();
    let total = seen.len();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), total, "实体表出现重复实体");
}

/// 排序与筛选只改变呈现顺序与子集，不改变内容。
#[test]
fn sorting_and_filtering_only_reorder() {
    let mut inspector = Inspector::new();
    inspector.step(30);

    let all = inspector.collect_rows(Filter::default());
    let by_weight = inspector.collect_rows(Filter {
        sort: SortBy::Weight,
        ..Filter::default()
    });
    assert_eq!(all.len(), by_weight.len(), "排序改变了行数");
    for window in by_weight.windows(2) {
        assert!(
            window[0].weight_sum >= window[1].weight_sum,
            "按权重和排序后顺序不对：{} < {}",
            window[0].weight_sum,
            window[1].weight_sum
        );
    }
}

/// 组件明细里的权重统计必须与实体表、与组件本身对得上。
#[test]
fn detail_matches_weight_component() {
    let mut inspector = Inspector::new();
    inspector.step(40);

    let rows = inspector.collect_rows(Filter::default());
    let row = rows
        .iter()
        .max_by_key(|row| row.synapses)
        .expect("应有带突触的神经元");
    assert!(row.synapses > 0, "找不到带出站突触的神经元");

    let detail = inspector.detail(row.entity).expect("实体应存在");
    assert_eq!(
        detail.synapse_count as u32, row.synapses,
        "明细与实体表的突触数不一致"
    );
    assert_eq!(
        detail.transmitters.iter().sum::<usize>(),
        detail.synapse_count,
        "递质分布之和应等于突触数"
    );

    let actual: f32 = inspector
        .world()
        .get::<Synapses>(row.entity)
        .expect("应有 Synapses 组件")
        .outgoing
        .iter()
        .map(|synapse| synapse.weight)
        .sum();
    assert!(
        (actual - detail.weight_sum).abs() < 1e-4,
        "权重和与组件实际值不一致：{actual} vs {}",
        detail.weight_sum
    );
    assert!(
        detail.top_synapses.len() <= 8 && !detail.top_synapses.is_empty(),
        "权重最强列表应有内容且不超过 8 条"
    );
}

/// 时间推进后 tick 必须跟着走，否则界面上的「实时」是假的。
#[test]
fn tick_advances_with_steps() {
    let mut inspector = Inspector::new();
    assert_eq!(inspector.tick(), 0);
    inspector.step(7);
    assert_eq!(inspector.tick(), 7);
    assert_eq!(inspector.world().resource::<BrainClock>().tick, 7);
    let dt = inspector.world().resource::<SimConfig>().dt;
    assert!(
        (inspector.time() - 7.0 * dt).abs() < 1e-6,
        "仿真时间与 tick × dt 不一致"
    );
}
