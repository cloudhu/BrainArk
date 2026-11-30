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

/// 跑一轮分布式，并让每个分片按自己的 `Summary` 签一份凭证。
fn meter_run(
    map: &ShardMap,
    ticks: u64,
) -> (brain_ark_net::Summary, Vec<brain_ark_chain::ComputeReceipt>) {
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
        workers.push(thread::spawn(move || {
            let config = config();
            let mut app = App::new();
            app.add_plugins(BrainPlugin);
            build_shard(app.world_mut(), &config, &map, shard).expect("分片构建失败");
            let neurons = app.world().resource::<brain_ark_core::IdRegistry>().len();
            let client =
                Shard::connect(&addr, shard as u32, map.len() as u32).expect("连接协调器失败");
            let summary = client
                .run(&mut app, ticks, &plan(), &config)
                .expect("分片运行失败");

            let account = brain_ark_chain::Account::from_seed(&[shard as u8 + 1; 32]);
            let order = brain_ark_chain::WorkOrder {
                config_digest: config.digest(),
                tick_start: 0,
                tick_end: summary.ticks,
                neuron_total: u32::try_from(neurons).expect("神经元数超出 u32"),
                share: Some(
                    brain_ark_chain::Share::new(shard as u32, map.len() as u32).expect("份额合法"),
                ),
            };
            let receipt = brain_ark_chain::ComputeReceipt::sign(
                &account,
                order,
                summary.result_hash,
                summary.spikes,
                summary.delivered,
                summary.compute.as_millis() as u64,
            );
            (receipt, neurons as u64)
        }));
    }

    let summary = coordinator.join().expect("协调器线程 panic");
    let mut receipts = Vec::new();
    let mut shard_neurons = 0_u64;
    for worker in workers {
        let (receipt, neurons) = worker.join().expect("分片线程 panic");
        shard_neurons += neurons;
        receipts.push(receipt);
    }
    // 凭证里的神经元数必须与本片实际持有的数量一致：多报就等于凭空多算算力。
    let loads = map.loads(&config());
    for (index, receipt) in receipts.iter().enumerate() {
        assert_eq!(
            u64::from(receipt.order.neuron_total),
            loads[index] as u64,
            "分片 {index} 的凭证报了 {} 个神经元，实际持有 {} 个",
            receipt.order.neuron_total,
            loads[index]
        );
    }
    assert_eq!(
        shard_neurons,
        loads.iter().map(|load| *load as u64).sum::<u64>(),
        "各片神经元数之和与分区不符"
    );
    (summary, receipts)
}

/// 各分片自签的凭证能被合计成整轮工作量，且全网哈希可复现。
#[test]
fn shards_sign_receipts_that_aggregate_to_the_whole_run() {
    let map = ShardMap::contiguous(2);
    let ticks = 20;
    let (first, receipts) = meter_run(&map, ticks);

    for receipt in &receipts {
        receipt.verify().expect("凭证签名应当有效");
    }
    let total = brain_ark_chain::aggregate(&receipts).expect("合计应当成立");
    assert_eq!(total.shares, 2);
    assert_eq!(total.ticks, ticks);
    assert_eq!(total.neuron_ticks, total.neuron_total * ticks);
    // 逐份向下取整只会截掉余数，切片不会多拿钱。
    assert!(total.reward_units <= total.whole_units);

    // 同一配置重跑：全网哈希必须逐位相同。这正是「验证方能独立复算」的前提。
    let (second, _) = meter_run(&map, ticks);
    assert_eq!(
        first.result_hash, second.result_hash,
        "同一配置两次运行的全网结果哈希不同"
    );
}

/// 自报的结果哈希与协调器复算的值不符时必须中止。
///
/// 协调器本来就要收下每一批发放，重算一遍不额外花时间，也不需要重跑仿真。
/// 少了这道核对，一片可以跑得敷衍、报得漂亮，而凭证看不出任何异常——毕竟
/// 凭证里唯一不由配置决定的字段就是结果哈希。
#[test]
fn a_lying_result_hash_is_rejected() {
    use brain_ark_net::transport::{read_message, write_message};
    use brain_ark_net::{Message, PROTOCOL_VERSION};
    use std::net::TcpStream;

    let map = ShardMap::contiguous(1);
    let listener = TcpListener::bind("127.0.0.1:0").expect("绑定端口失败");
    let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    let coordinator_map = map.clone();
    let coordinator = thread::spawn(move || serve_on(listener, &coordinator_map, 1, |_| {}));

    let fake = thread::spawn(move || {
        let mut stream = TcpStream::connect(&addr).expect("连接协调器失败");
        write_message(
            &mut stream,
            &Message::Hello {
                protocol: PROTOCOL_VERSION,
                shard: 0,
                shards: 1,
                neurons: map_len(),
                config: config().digest(),
            },
        )
        .expect("握手失败");
        let _ = read_message(&mut stream).expect("读取 Welcome 失败");
        // 一 tick 什么都不发。
        write_message(
            &mut stream,
            &Message::Tick {
                tick: 0,
                spikes: Vec::new(),
                firings: Vec::new(),
                spikes_total: 0,
            },
        )
        .expect("上报 tick 失败");
        let _ = read_message(&mut stream).expect("读取 Reply 失败");
        let _ = read_message(&mut stream).expect("读取 Done 失败");
        // 收尾时报一个漂亮的假哈希。
        let _ = write_message(
            &mut stream,
            &Message::Finished {
                tick: 1,
                spikes_total: 0,
                delivered: 0,
                neurons: map_len(),
                result_hash: [0x5a; 32],
            },
        );
    });

    let outcome = coordinator.join().expect("协调器线程 panic");
    fake.join().expect("假分片线程 panic");
    let message = outcome.expect_err("谎报结果哈希竟然被接受了").to_string();
    assert!(
        message.contains("结果哈希"),
        "拒绝理由没有说清是哈希不符：{message}"
    );
}

fn map_len() -> u32 {
    u32::try_from(
        ShardMap::contiguous(1)
            .loads(&config())
            .iter()
            .sum::<usize>(),
    )
    .expect("神经元数超出 u32")
}

/// 单机重算一遍得到的结果哈希，必须等于分布式全网哈希。
///
/// 这是整个计酬故事的地基：账本无法证明「我真的算了」，但可以要求作弊者面对
/// 重算。若单机重算与分布式记账得不出同一个指纹，验算这条路根本不存在——
/// 那时候凭证只是客户端的一句话。
///
/// 顺带也堵住一条具体的作弊路径：谎报份额。一片若声称「我一个人跑了整脑」
/// （`of = 1`，神经元数报成整脑），它签出的哈希是自己那一小片的结果；
/// 抽查者按它声明的区间重算整脑后对不上，判定失效。
#[test]
fn global_hash_matches_a_monolithic_recount() {
    let map = ShardMap::contiguous(2);
    let ticks = 20;
    let (summary, _) = run_distributed(&map, ticks);
    assert_eq!(
        summary.result_hash,
        monolithic_hash(ticks),
        "分布式全网哈希与单机重算的结果不一致，验算无从下手"
    );
}

/// 单机跑一轮，边跑边按规范序累计结果哈希。
fn monolithic_hash(ticks: u64) -> [u8; 32] {
    let config = config();
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    build_brain(app.world_mut(), &config);
    let stimulus_plan = plan();
    let mut hasher = brain_ark_chain::ResultHasher::new();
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
        for id in brain_ark_core::observe::fired_now(app.world_mut()) {
            hasher.push(tick, id);
        }
    }
    hasher.finish()
}
