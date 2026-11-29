//! 端到端：真起两个分片进程（线程），走真实 TCP，与单机逐位比对。
//!
//! 这是整个分布式改造唯一的判据。若「两片」与「一片」的结果不能逐位相同，
//! 后面所有扩容结论都无从谈起——因为你分不清差异是分布式引入的，还是模型本来就有。

use std::collections::HashMap;
use std::net::TcpListener;
use std::thread;

use bevy_app::App;
use brain_ark_core::{
    Activity, BrainConfig, BrainPlugin, BrainSchedule, Feature, Membrane, Modality, NeuronId,
    ShardMap, Stimulus, build_brain, build_shard,
};
use brain_ark_net::{Plan, Shard, serve_on};

fn config() -> BrainConfig {
    BrainConfig {
        brainstem: 2,
        cerebellum: 2,
        cortical: 2,
        face_patch: 2,
        auditory: 2,
        language: 2,
        hippocampus: 2,
        amygdala: 2,
        interneurons: true,
        sensory: 1,
        fanin: 0,
        fanout: 0,
        seed: 11,
    }
}

fn plan() -> Plan {
    Plan::periodic(
        Stimulus::new(Modality::Vision, &[Feature::EyePair, Feature::Nose]),
        5,
    )
}

/// 每个神经元的（膜电位位模式，累计发放数）。
fn snapshot(app: &mut App) -> HashMap<u64, (u32, u64)> {
    let world = app.world_mut();
    let mut query = world.query::<(&NeuronId, &Membrane, &Activity)>();
    query
        .iter(world)
        .map(|(id, membrane, activity)| {
            (id.0, (membrane.potential.to_bits(), activity.spike_count))
        })
        .collect()
}

/// 单机跑一轮，返回每个神经元的（膜电位位模式，累计发放数）。
fn run_monolithic(ticks: u64) -> HashMap<u64, (u32, u64)> {
    run_monolithic_with(&config(), ticks)
}

fn run_monolithic_with(config: &BrainConfig, ticks: u64) -> HashMap<u64, (u32, u64)> {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    build_brain(app.world_mut(), config);
    let stimulus_plan = plan();
    for tick in 0..ticks {
        if tick % stimulus_plan.period == 0
            && let Some(stimulus) = &stimulus_plan.stimulus
        {
            app.world_mut()
                .resource_mut::<brain_ark_core::StimulusQueue>()
                .pending
                .push(stimulus.clone());
        }
        app.world_mut().run_schedule(BrainSchedule);
    }
    snapshot(&mut app)
}

/// 按给定分片表跑一轮，返回协调器汇总与合并后的神经元快照。
fn run_distributed(
    map: &ShardMap,
    ticks: u64,
) -> (brain_ark_net::Summary, HashMap<u64, (u32, u64)>) {
    run_distributed_with(&config(), map, ticks)
}

fn run_distributed_with(
    config: &BrainConfig,
    map: &ShardMap,
    ticks: u64,
) -> (brain_ark_net::Summary, HashMap<u64, (u32, u64)>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("绑定端口失败");
    let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    let coordinator_map = map.clone();
    let coordinator = thread::spawn(move || {
        serve_on(listener, &coordinator_map, ticks, |_| {}).expect("协调器失败")
    });

    let mut workers = Vec::new();
    for shard in 0..map.len() {
        let addr = addr.clone();
        let map = map.clone();
        let config = config.clone();
        workers.push(thread::spawn(move || {
            let mut app = App::new();
            app.add_plugins(BrainPlugin);
            build_shard(app.world_mut(), &config, &map, shard).expect("分片构建失败");
            let client =
                Shard::connect(&addr, shard as u32, map.len() as u32).expect("连接协调器失败");
            let summary = client
                .run(&mut app, ticks, &plan(), &config)
                .expect("分片运行失败");
            (snapshot(&mut app), summary.cross)
        }));
    }

    let summary = coordinator.join().expect("协调器线程 panic");
    let mut merged: HashMap<u64, (u32, u64)> = HashMap::new();
    let mut shard_cross = 0_u64;
    for worker in workers {
        let (rows, cross) = worker.join().expect("分片线程 panic");
        shard_cross += cross;
        for (id, value) in rows {
            merged.insert(id, value);
        }
    }
    // 两处口径独立：协调器按「目标归属」统计，分片按「出站目标是否远端」统计。
    // 相等说明没有脉冲在中途被丢弃或重复路由。
    assert_eq!(
        shard_cross, summary.cross,
        "分片上报的跨片出站 {} 与协调器统计的跨片 {} 不一致",
        shard_cross, summary.cross
    );
    (summary, merged)
}

/// 汇总结论：逐个神经元比对，返回不一致的清单。
fn compare(expected: &HashMap<u64, (u32, u64)>, merged: &HashMap<u64, (u32, u64)>) -> Vec<String> {
    let mut mismatched = Vec::new();
    for (id, want) in expected {
        match merged.get(id) {
            None => mismatched.push(format!("{id}: 分布式里没有")),
            Some(got) if got != want => {
                mismatched.push(format!(
                    "{id}: 单机 电位{:?}/发放{}, 分布式 电位{:?}/发放{}",
                    f32::from_bits(want.0),
                    want.1,
                    f32::from_bits(got.0),
                    got.1
                ));
            }
            Some(_) => {}
        }
    }
    mismatched
}

#[test]
fn two_shards_over_tcp_match_single_process_bitwise() {
    const TICKS: u64 = 60;
    let expected = run_monolithic(TICKS);
    assert!(!expected.is_empty());

    let (summary, merged) = run_distributed(&ShardMap::contiguous(2), TICKS);
    assert_eq!(summary.ticks, TICKS);
    assert!(summary.spikes > 0, "整轮没有任何发放，这个用例没验到东西");
    assert_eq!(merged.len(), expected.len(), "合并后的神经元数与单机不一致");

    let mismatched = compare(&expected, &merged);
    assert!(
        mismatched.is_empty(),
        "{} 个神经元不一致：\n{}",
        mismatched.len(),
        mismatched.join("\n")
    );
}

/// 按神经元数均衡分区后，结果仍须与单机一致，且确实有脉冲跨片。
///
/// 均衡分区会把原本同属一体的脑区拆到两边（如 V1 与面孔斑块），跨片投射
/// 因此成为常态。这条用例防的是「均衡以后把突触目标算错」，那种错误不会崩，
/// 只会让某一片静默收不到输入。
#[test]
fn balanced_partition_matches_and_crosses_shards() {
    const TICKS: u64 = 60;
    let map = ShardMap::balanced(&config(), 2);
    let expected = run_monolithic(TICKS);

    let (summary, merged) = run_distributed(&map, TICKS);
    assert!(
        summary.cross > 0,
        "均衡分区下竟然没有跨片脉冲：分片只是各跑各的，不是一颗更大的脑"
    );

    let mismatched = compare(&expected, &merged);
    assert!(
        mismatched.is_empty(),
        "{} 个神经元不一致：\n{}",
        mismatched.len(),
        mismatched.join("\n")
    );
}

/// 扇出上限下，分片仍须与单机逐位一致，且确实有脉冲跨片。
///
/// 稀疏化用建网 RNG 抽样，而每个分片各自独立建网。若抽样依赖任何与进程有关
/// 的东西（哈希表遍历顺序、实体句柄、分配器状态），两片就会拿到两张不同的图，
/// 而且不会崩——只会在几十 tick 后慢慢差开。这条用例专门守这个坑。
#[test]
fn sparse_topology_matches_single_process_bitwise() {
    const TICKS: u64 = 60;
    let config = config().with_fanout(2);
    let expected = run_monolithic_with(&config, TICKS);
    assert!(!expected.is_empty());

    let map = ShardMap::balanced(&config, 2);
    let (summary, merged) = run_distributed_with(&config, &map, TICKS);
    assert!(
        summary.cross > 0,
        "稀疏化后一片跨片脉冲都没有，这条用例什么也没验证到"
    );

    let mismatched = compare(&expected, &merged);
    assert!(
        mismatched.is_empty(),
        "{} 个神经元不一致：\n{}",
        mismatched.len(),
        mismatched.join("\n")
    );
}

/// 扇入抽样下，分片仍须与单机逐位一致。
///
/// 扇入是按**目标**抽源的，比按源抽更容易写错：一条边的归属与它的两端都有关。
/// 若抽样顺序依赖了与进程相关的东西，两片就会拿到两张不同的图，而且不会崩。
#[test]
fn fanin_topology_matches_single_process_bitwise() {
    const TICKS: u64 = 60;
    let config = config().with_fanin(2);
    let expected = run_monolithic_with(&config, TICKS);
    assert!(!expected.is_empty());

    let map = ShardMap::balanced(&config, 2);
    let (summary, merged) = run_distributed_with(&config, &map, TICKS);
    assert!(summary.cross > 0, "扇入抽样后一片跨片脉冲都没有");

    let mismatched = compare(&expected, &merged);
    assert!(
        mismatched.is_empty(),
        "{} 个神经元不一致：\n{}",
        mismatched.len(),
        mismatched.join("\n")
    );
}

/// 分片号重复接入必须被拒绝，否则会静默用错拓扑跑完全程。
#[test]
fn duplicate_shard_is_rejected() {
    let map = ShardMap::contiguous(2);
    let listener = TcpListener::bind("127.0.0.1:0").expect("绑定端口失败");
    let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    let coordinator_map = map.clone();
    let coordinator = thread::spawn(move || serve_on(listener, &coordinator_map, 1, |_| {}));

    let mut errors = Vec::new();
    for _ in 0..2 {
        let addr = addr.clone();
        let map = map.clone();
        errors.push(thread::spawn(move || {
            let mut app = App::new();
            app.add_plugins(BrainPlugin);
            build_shard(app.world_mut(), &config(), &map, 0).expect("分片构建失败");
            let client = Shard::connect(&addr, 0, map.len() as u32).expect("连接失败");
            client.run(&mut app, 1, &plan(), &config()).map(|_| ())
        }));
    }
    let outcome = coordinator.join().expect("协调器线程 panic");
    assert!(outcome.is_err(), "重复分片号竟然被接受了");

    let results: Vec<_> = errors
        .into_iter()
        .map(|handle| handle.join().expect("分片线程 panic"))
        .collect();
    // 重复接入时协调器中止整个会话：它凑不齐 N 个**互不相同**的分片，
    // 继续跑下去只会用错误拓扑算出看似正常的结果。所以两边都必须失败。
    assert!(
        results.iter().all(Result::is_err),
        "重复分片号下仍有分片跑完了整轮：{results:?}"
    );
}
