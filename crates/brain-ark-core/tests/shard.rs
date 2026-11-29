//! 分片一致性测试：编号稳定、裁剪正确、单分片与单机逐位相同。

use std::collections::HashMap;

use bevy_app::App;
use brain_ark_core::{
    Activity, BrainClock, BrainConfig, BrainPlugin, BrainSchedule, IdRegistry, Membrane, NeuronId,
    Region, ShardHeadSchedule, ShardMap, ShardTailSchedule, Stimulus, StimulusQueue, Synapses,
    Target, build_brain, build_shard,
};

/// 一个够小、但三类连接都在的配置：视觉、面孔斑块、听觉、语言齐全。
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
        seed: 7,
    }
}

fn app_with_shard(map: &ShardMap, shard: usize) -> App {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    let handles = build_shard(app.world_mut(), &config(), map, shard).expect("分片构建失败");
    assert!(
        !handles.brainstem.is_empty() || !handles.v1.is_empty() || !handles.a1.is_empty(),
        "分片 {shard} 一个神经元都没拿到，分片表可能有脑区漏配"
    );
    app
}

fn potentials(app: &mut App) -> HashMap<NeuronId, u32> {
    let world = app.world_mut();
    let mut query = world.query::<(&NeuronId, &Membrane)>();
    query
        .iter(world)
        .map(|(id, membrane)| (*id, membrane.potential.to_bits()))
        .collect()
}

fn spikes(app: &mut App) -> HashMap<NeuronId, u64> {
    let world = app.world_mut();
    let mut query = world.query::<(&NeuronId, &Activity)>();
    query
        .iter(world)
        .map(|(id, activity)| (*id, activity.spike_count))
        .collect()
}

/// 读取某个调度里系统的执行顺序。
fn system_names(
    app: &mut App,
    label: impl bevy_ecs::schedule::ScheduleLabel + Clone,
) -> Vec<String> {
    // 调度图要跑过一次才初始化，空跑一次即可。
    app.world_mut().run_schedule(label.clone());
    let schedule = app.get_schedule(label).expect("调度不存在");
    schedule
        .systems()
        .expect("调度图不可读")
        .map(|(_, system)| system.name().to_string())
        .collect()
}

fn stimulus() -> Stimulus {
    Stimulus::new(
        brain_ark_core::Modality::Vision,
        &[
            brain_ark_core::Feature::EyePair,
            brain_ark_core::Feature::Nose,
        ],
    )
}

/// 全部分片归一个终端时，结果必须与单机逐位相同。
///
/// 这条是所有分布式结论的地基：如果「一片 = 单机」都不成立，
/// 多片之间的差异就分不清是分布式引入的，还是本来就有的。
#[test]
fn single_shard_matches_monolithic_bitwise() {
    let config = config();

    let mut mono = App::new();
    mono.add_plugins(BrainPlugin);
    build_brain(mono.world_mut(), &config);

    let map = ShardMap::contiguous(1);
    // 单分片走直连路由：这里验的是「分片裁剪没有改变网络」，
    // 而不是「定序器有没有把脉冲送回来」——后者由网络层的端到端用例负责。
    let mut sharded = app_with_shard(&map, 0);

    for tick in 0..120 {
        for app in [&mut mono, &mut sharded] {
            if tick % 5 == 0 {
                app.world_mut()
                    .resource_mut::<StimulusQueue>()
                    .pending
                    .push(stimulus());
            }
            app.world_mut().run_schedule(BrainSchedule);
        }
    }

    assert_eq!(
        potentials(&mut mono),
        potentials(&mut sharded),
        "膜电位不一致"
    );
    assert_eq!(spikes(&mut mono), spikes(&mut sharded), "发放计数不一致");
}

/// 把脑切成两片后，编号集合应当覆盖整颗脑，且没有重复。
#[test]
fn shards_partition_the_brain_without_gaps() {
    let config = config();
    let mut mono = App::new();
    mono.add_plugins(BrainPlugin);
    build_brain(mono.world_mut(), &config);
    let full: Vec<NeuronId> = {
        let world = mono.world_mut();
        let mut query = world.query::<&NeuronId>();
        let mut ids: Vec<NeuronId> = query.iter(world).copied().collect();
        ids.sort_unstable();
        ids
    };

    let map = ShardMap::contiguous(2);
    let mut union = Vec::new();
    for shard in 0..map.len() {
        let mut app = app_with_shard(&map, shard);
        let world = app.world_mut();
        let mut query = world.query::<&NeuronId>();
        union.extend(query.iter(world).copied());
    }
    union.sort_unstable();

    assert_eq!(
        union.len(),
        union.iter().collect::<std::collections::HashSet<_>>().len(),
        "编号重复，说明同一神经元被两片都收下了"
    );
    assert_eq!(union, full, "分片并集与整脑不一致");
}

/// 跨片突触必须改标为远端，且编号指向的分片确实持有该神经元。
#[test]
fn cross_shard_synapses_are_retargeted() {
    let map = ShardMap::contiguous(2);
    assert_eq!(map.len(), 2);

    // 每一片持有的编号。
    let mut owners: HashMap<NeuronId, usize> = HashMap::new();
    for shard in 0..map.len() {
        let mut app = app_with_shard(&map, shard);
        let world = app.world_mut();
        let mut query = world.query::<&NeuronId>();
        for id in query.iter(world) {
            owners.insert(*id, shard);
        }
    }

    let mut cross = 0_usize;
    for shard in 0..map.len() {
        let mut app = app_with_shard(&map, shard);
        let world = app.world_mut();
        let mut query = world.query::<(&NeuronId, &Synapses)>();
        for (pre, synapses) in query.iter(world) {
            for synapse in &synapses.outgoing {
                match synapse.target {
                    Target::Local(entity) => {
                        // 本地目标必须真的在本片，否则裁剪时漏掉了实体。
                        assert!(
                            world.get::<NeuronId>(entity).is_some(),
                            "{pre:?} 的本地突触指向了已被裁掉的实体"
                        );
                    }
                    Target::Remote(id) => {
                        cross += 1;
                        assert_ne!(
                            owners.get(&id),
                            Some(&shard),
                            "跨片目标其实在本片，标注错了"
                        );
                        assert!(owners.contains_key(&id), "跨片目标 {id:?} 不属于任何分片");
                    }
                }
            }
        }
    }
    assert!(
        cross > 0,
        "两片之间没有任何跨片突触，这个用例没有验证到东西"
    );
}

/// 分布式把链条拆成前后两段，顺序必须与完整链完全一致。
///
/// 拆错了不会报错，只会让 `apply_plasticity` 在错误的状态上结算，
/// 表现为「分布式结果差一点点」——最难查的一类偏差。
#[test]
fn head_and_tail_match_full_chain() {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);

    let full = system_names(&mut app, BrainSchedule);
    let mut split = system_names(&mut app, ShardHeadSchedule);
    split.extend(system_names(&mut app, ShardTailSchedule));
    assert_eq!(full, split, "拆分的两段与完整链顺序不一致");
}

/// 跨片 STDP 只靠回传的放电时间就能完成增强。
#[test]
fn remote_activity_drives_stdp() {
    use brain_ark_core::{
        Activity, Plasticity, PlasticityRule, RemoteActivity, SimConfig, Synapse,
    };

    let mut app = App::new();
    app.add_plugins(BrainPlugin);

    let remote = NeuronId(9);
    let pre = app
        .world_mut()
        .spawn((
            NeuronId(1),
            Activity {
                recent_spikes: vec![0.01],
                ..Default::default()
            },
            Synapses {
                outgoing: vec![Synapse::to_remote(
                    remote,
                    0.5,
                    0.001,
                    brain_ark_core::Transmitter::Glutamate,
                )],
            },
            Plasticity {
                rule: PlasticityRule::Stdp,
                eligibility: 1.0,
                last_spike_time: 0.01,
            },
        ))
        .id();

    // 突触后在 10 ms 后发放：典型的 LTP 时序。
    app.world_mut()
        .resource_mut::<RemoteActivity>()
        .record(remote, 0.02);
    app.world_mut().run_schedule(BrainSchedule);

    let weight = app.world().get::<Synapses>(pre).expect("突触丢了").outgoing[0].weight;
    let _ = SimConfig::default();
    assert!(weight > 0.5, "远端放电没有引起增强，权重仍是 {weight}");
}

/// 远端放电史同样受 16 条上限约束。
#[test]
fn remote_history_is_bounded() {
    use brain_ark_core::RemoteActivity;

    let mut remote = RemoteActivity::default();
    let id = NeuronId(3);
    for index in 0..40 {
        remote.record(id, index as f32 * 0.001);
    }
    assert_eq!(remote.last_spike(id), Some(39.0 * 0.001));
    // 最早的记录已被挤掉，回溯不到。
    assert_eq!(remote.latest_at_or_before(id, 0.0), None);
}

/// 未登记的实体不能混进发放链：查询按 `NeuronId` 取神经元。
#[test]
fn brain_clock_advances_regardless_of_shard() {
    let mut app = app_with_shard(&ShardMap::contiguous(2), 1);
    for _ in 0..10 {
        app.world_mut().run_schedule(BrainSchedule);
    }
    assert_eq!(app.world().resource::<BrainClock>().tick, 10);
}

// ---------------------------------------------------------------- 规模与分区

/// 配置推算的规模必须与真正建出来的世界一致。
///
/// 这两条是独立实现：一旦有人改了建网循环却忘了改 `region_size`，均衡分区就会
/// 按错误的权重切，表现为「某片特别慢」——而模型本身完全正常，极难归因。
#[test]
fn declared_size_matches_built_brain() {
    for scale in [1_usize, 3, 10] {
        let config = BrainConfig::scaled(scale);
        let declared = config.neuron_total();

        let mut app = App::new();
        app.add_plugins(BrainPlugin);
        build_brain(app.world_mut(), &config);
        let built = app.world().resource::<IdRegistry>().len();

        assert_eq!(
            declared, built,
            "scale={scale}：region_size 推算 {declared}，实建 {built}"
        );
    }
}

/// 均衡分区：不漏区、不重复、负载差不超过一个最大的区。
#[test]
fn balanced_split_is_complete_and_even() {
    for scale in [1_usize, 10] {
        let config = BrainConfig::scaled(scale);
        let total = config.neuron_total();
        for shards in [2_usize, 4] {
            let map = ShardMap::balanced(&config, shards);
            assert_eq!(map.len(), shards);

            // 每个脑区恰好归属一片。
            let mut seen: Vec<Region> = Vec::new();
            for index in 0..shards {
                seen.extend_from_slice(map.regions(index));
            }
            for region in Region::all() {
                let count = seen
                    .iter()
                    .filter(|candidate| **candidate == region)
                    .count();
                assert_eq!(
                    count, 1,
                    "scale={scale} {shards} 片：{region:?} 归属 {count} 次"
                );
            }

            let loads = map.loads(&config);
            assert_eq!(loads.iter().sum::<usize>(), total, "分片总数与整脑不符");

            let max = *loads.iter().max().expect("非空");
            let min = *loads.iter().min().expect("非空");
            // LPT 的理论界是「最重区 + 平均负载」，这里按那个上界断言，
            // 不写死一个具体数字，改配置时不必回头改测试。
            let largest = Region::all()
                .iter()
                .map(|region| config.region_size(region))
                .max()
                .expect("非空");
            assert!(
                max <= largest + total.div_ceil(shards),
                "scale={scale} {shards} 片：最重 {max} 超过上界（最大脑区 {largest} + 均值）"
            );
            assert!(min > 0, "scale={scale} {shards} 片：有分片一个神经元都没有");
        }
    }
}

/// 同样输入必须得到同样划分：各分片各自独立计算，算错一次就全盘错位。
#[test]
fn balanced_split_is_deterministic() {
    let config = BrainConfig::scaled(4);
    let first = ShardMap::balanced(&config, 4);
    let second = ShardMap::balanced(&config, 4);
    for index in 0..4 {
        assert_eq!(first.regions(index), second.regions(index));
    }
}
