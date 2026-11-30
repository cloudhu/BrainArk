//! 无头实验运行器：注入刺激、推进仿真、输出指标与脉冲栅格 CSV。

mod wallet;

use std::{env, fs, path::PathBuf};

use bevy_app::App;
use bevy_ecs::prelude::*;
use brain_ark_chain::{
    Account, ComputeReceipt, Encode, ResultHasher, Share, WorkOrder, aggregate, from_hex, to_hex,
};
use brain_ark_core::{
    BrainClock, BrainConfig, BrainPlugin, BrainSchedule, CorticalArea, FacePatchId, Feature,
    IdRegistry, Metrics, Modality, NeuronId, Region, ShardMap, Stimulus, StimulusQueue, Synapses,
    Target, build_brain, build_shard, lesion_region, observe,
};

#[derive(Debug, Clone)]
struct Args {
    ticks: u64,
    stimulus: StimulusKind,
    interval: u64,
    lesion: Option<FacePatchId>,
    seed: u64,
    /// 规模倍数：默认 1（约 138 个神经元）。
    scale: usize,
    /// 每神经元出突触上限；0 表示不限制。
    fanout: usize,
    /// 每神经元入突触上限；0 表示不限制。
    fanin: usize,
    /// 感觉通道宽度；0 表示跟随 `--scale`（消融时填 1）。
    sensory: usize,
    /// 账户密钥文件；给出时才会签发算力凭证。
    account: Option<PathBuf>,
    out: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StimulusKind {
    Face,
    Object,
    /// 语音：走听觉通路，用来验证「视觉分片不参与、听觉分片接手」这个方向。
    Voice,
    None,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            ticks: 200,
            stimulus: StimulusKind::Face,
            interval: 10,
            lesion: None,
            seed: 42,
            scale: 1,
            fanout: 0,
            fanin: 0,
            sensory: 0,
            account: None,
            out: PathBuf::from("output/raster.csv"),
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut iter = env::args().skip(1);
    while let Some(flag) = iter.next() {
        let value = iter.next().ok_or_else(|| format!("{flag} 缺少参数值"))?;
        match flag.as_str() {
            "--ticks" => {
                args.ticks = value
                    .parse()
                    .map_err(|_| "ticks 必须是正整数".to_string())?;
            }
            "--interval" => {
                args.interval = value
                    .parse()
                    .map_err(|_| "interval 必须是正整数".to_string())?;
            }
            "--seed" => {
                args.seed = value.parse().map_err(|_| "seed 必须是整数".to_string())?;
            }
            "--scale" => {
                args.scale = value
                    .parse()
                    .map_err(|_| "scale 必须是正整数".to_string())?;
            }
            "--fanin" => {
                args.fanin = value
                    .parse()
                    .map_err(|_| "fanin 必须是非负整数".to_string())?;
            }
            "--sensory" => {
                args.sensory = value
                    .parse()
                    .map_err(|_| "sensory 必须是非负整数".to_string())?;
            }
            "--fanout" => {
                args.fanout = value
                    .parse()
                    .map_err(|_| "fanout 必须是非负整数".to_string())?;
            }
            "--stimulus" => {
                args.stimulus = match value.as_str() {
                    "face" => StimulusKind::Face,
                    "object" => StimulusKind::Object,
                    "voice" => StimulusKind::Voice,
                    "none" => StimulusKind::None,
                    other => return Err(format!("未知刺激类型: {other}")),
                };
            }
            "--lesion" => {
                args.lesion = Some(
                    FacePatchId::parse(&value).ok_or_else(|| format!("未知面孔斑块: {value}"))?,
                );
            }
            "--out" => args.out = PathBuf::from(value),
            "--account" => args.account = Some(PathBuf::from(value)),
            other => return Err(format!("未知参数: {other}")),
        }
    }
    if args.interval == 0 {
        return Err("interval 必须大于 0".to_string());
    }
    Ok(args)
}

fn stimulus_for(kind: StimulusKind) -> Option<Stimulus> {
    match kind {
        StimulusKind::Face => Some(Stimulus::new(
            Modality::Vision,
            &[
                Feature::EyePair,
                Feature::Nose,
                Feature::Mouth,
                Feature::Contour,
            ],
        )),
        StimulusKind::Object => Some(Stimulus::new(
            Modality::Vision,
            &[Feature::Edge, Feature::Orientation],
        )),
        StimulusKind::Voice => Some(Stimulus::new(
            Modality::Audition,
            &[
                Feature::PitchLow,
                Feature::PitchMid,
                Feature::Timbre,
                Feature::Rhythm,
            ],
        )),
        StimulusKind::None => None,
    }
}

/// 写出脉冲栅格。
///
/// 第一列是**全局编号**而不是实体句柄：实体编号只在产生它的进程里有效，
/// 拿它跨进程比对，两边的行永远对不上。按全局编号写，各分片的栅格合并起来
/// 才能与单机逐神经元、逐时刻地比对。
fn write_raster(path: &PathBuf, rows: &[(NeuronId, Vec<f32>)]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let mut content = String::from("neuron_id,spike_times\n");
    for (id, times) in rows {
        let encoded = times
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(";");
        let line = format!("{},{encoded}\n", id.0);
        content.push_str(&line);
    }
    // 按编号排序：合并多片时不必依赖写入顺序，肉眼比对也方便。
    let mut lines: Vec<&str> = content.lines().skip(1).collect();
    lines.sort_unstable();
    let mut sorted = String::from("neuron_id,spike_times\n");
    for line in lines {
        sorted.push_str(line);
        sorted.push('\n');
    }
    fs::write(path, sorted).map_err(|error| error.to_string())
}

/// 把栅格的行换成以全局编号为键。
fn with_ids(app: &mut App, rows: Vec<(Entity, Vec<f32>)>) -> Vec<(NeuronId, Vec<f32>)> {
    let registry = app.world().resource::<IdRegistry>();
    rows.into_iter()
        .filter_map(|(entity, times)| registry.id(entity).map(|id| (id, times)))
        .collect()
}

fn main() -> Result<(), String> {
    // 分布式模式用子命令，单机保持原来的纯参数形式：
    // 旧的命令行、脚本、实验记录都不必改。
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match argv.first().map(String::as_str) {
        Some("coordinator") => run_coordinator(&argv[1..]),
        Some("shard") => run_shard(&argv[1..]),
        Some("receipts") => run_receipts(&argv[1..]),
        Some("help" | "-h" | "--help") => {
            print_help();
            Ok(())
        }
        _ => run_single(),
    }
}

fn print_help() {
    println!("脑舟实验运行器");
    println!(
        "  单机：  brain-ark-cli [--ticks N] [--stimulus face|object|voice|none] [--interval N] [--seed N] [--scale K] [--fanin K] [--fanout K] [--sensory K] [--lesion PL] [--out 路径]"
    );
    println!("  协调器：brain-ark-cli coordinator --listen 127.0.0.1:7100 --shards N --ticks N");
    println!(
        "  分片：  brain-ark-cli shard --connect 127.0.0.1:7100 --index 0 --shards N --ticks N [--scale K] [--account 路径]"
    );
    println!("  合计：  brain-ark-cli receipts <凭证文件>...");
    println!();
    println!("分片模式下，刺激由各分片按同一份计划各自注入，只有持有对应感觉神经元的分片会响应。");
    println!("--scale K 把各脑区数量同时放大 K 倍，用于容量测试；各分片必须一致，协调器会核对。");
    println!(
        "--fanin K 限制每个神经元的入突触数（默认 0 不限制）。这是让规模变成分工的旋钮：\n\
         \x20          每个细胞从更大的上游群体里抽到不同子集，同调谐的细胞才会分化出不同响应。\n\
         \x20          它同时稳住驱动强度——全连接时 V1→Pl 的入度会从 3 涨到 300，直接饱和。"
    );
    println!(
        "--fanout K 限制每个神经元的出突触数（默认 0 不限制）。不限制时突触数随 K 的平方增长，\n\
         \x20          扩容必须配上它；与 --fanin 同时给时以 fanin 为准。"
    );
    println!(
        "--sensory K 设每条感觉通道的中继细胞数（默认随 --scale）。填 1 就是消融对照：\n\
         \x20          只加皮层、不加宽入口——此时规模放大十倍，V1 仍只有两种活动模式。"
    );
    println!("--balance 按神经元数均衡分区（默认按脑区个数连续切，负载可能差数倍）。");
    println!(
        "--account 路径 用该密钥文件签算力凭证（文件不存在则新建；给目录则各分片用\n\
         \x20          目录下的 shard-N.key）。凭证按 neuron-ticks 计酬，不按墙钟——\n\
         \x20          墙钟能被 sleep 注水，而神经元数×tick 数由配置锁定。分片各自签自己\n\
         \x20          那份并写入 output/shard-N.receipt，用 receipts 合计。\n\
         \x20          环境变量 BRAIN_ARK_ACCOUNT 等价于总是带这个参数，供 dist.bat 使用。"
    );
}

/// 命令行参数对。
struct Flags {
    pairs: Vec<(String, String)>,
}

/// 不带取值的开关。取值型参数统一是 `--名字 值` 的形式，开关必须单独列出，
/// 否则 `--balance` 会把后面的 `--index` 当成自己的值。
const SWITCHES: [&str; 1] = ["--balance"];

impl Flags {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut pairs = Vec::new();
        let mut iter = args.iter();
        while let Some(flag) = iter.next() {
            if !flag.starts_with("--") {
                return Err(format!("多余的参数: {flag}"));
            }
            if SWITCHES.contains(&flag.as_str()) {
                pairs.push((flag.clone(), String::new()));
                continue;
            }
            let value = iter.next().ok_or_else(|| format!("{flag} 缺少参数值"))?;
            pairs.push((flag.clone(), value.clone()));
        }
        Ok(Self { pairs })
    }

    fn present(&self, flag: &str) -> bool {
        self.pairs.iter().any(|(name, _)| name == flag)
    }

    fn get(&self, flag: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(name, _)| name == flag)
            .map(|(_, value)| value.as_str())
    }

    fn number<T: std::str::FromStr>(&self, flag: &str, default: T) -> Result<T, String> {
        match self.get(flag) {
            None => Ok(default),
            Some(value) => value
                .parse()
                .map_err(|_| format!("{flag} 需要一个数字，收到 {value}")),
        }
    }

    /// 规模与种子。单机、协调器、分片必须用同一个构造入口，
    /// 否则「分布式 = 单机」的比对就不成立，而差异又极难追。
    fn config(&self) -> Result<BrainConfig, String> {
        let scale: usize = self.number("--scale", 1)?;
        if scale == 0 {
            return Err("--scale 必须大于 0".to_owned());
        }
        let seed: u64 = self.number("--seed", 42)?;
        let fanout: usize = self.number("--fanout", 0)?;
        let fanin: usize = self.number("--fanin", 0)?;
        let sensory: usize = self.number("--sensory", 0)?;
        let mut config = BrainConfig::scaled(scale)
            .with_seed(seed)
            .with_fanin(fanin)
            .with_fanout(fanout);
        if sensory > 0 {
            config = config.with_sensory(sensory);
        }
        Ok(config)
    }

    fn stimulus(&self) -> Result<StimulusKind, String> {
        match self.get("--stimulus").unwrap_or("face") {
            "face" => Ok(StimulusKind::Face),
            "object" => Ok(StimulusKind::Object),
            "voice" => Ok(StimulusKind::Voice),
            "none" => Ok(StimulusKind::None),
            other => Err(format!("未知刺激类型: {other}")),
        }
    }
}

fn run_coordinator(args: &[String]) -> Result<(), String> {
    let flags = Flags::parse(args)?;
    let listen = flags.get("--listen").unwrap_or("127.0.0.1:7100").to_owned();
    let shards: usize = flags.number("--shards", 2)?;
    let ticks: u64 = flags.number("--ticks", 200)?;
    if shards == 0 {
        return Err("--shards 必须大于 0".to_owned());
    }

    let config = flags.config()?;
    let map = if flags.present("--balance") {
        ShardMap::balanced(&config, shards)
    } else {
        ShardMap::contiguous(shards)
    };
    println!("协调器监听 {listen}：等待 {shards} 个分片，推进 {ticks} tick");
    let loads = map.loads(&config);
    for (index, load) in loads.iter().enumerate() {
        let regions: Vec<&str> = map.regions(index).iter().map(Region::label).collect();
        println!("  分片 {index}：{load} 个神经元 · {}", regions.join("、"));
    }

    let summary = brain_ark_net::serve(&listen, &map, ticks, |done| {
        if done == ticks || done % 50 == 0 {
            println!("  tick {done}/{ticks}");
        }
    })
    .map_err(|error| error.to_string())?;

    let per_tick = summary.elapsed.as_secs_f64() * 1000.0 / summary.ticks.max(1) as f64;
    println!(
        "汇总：tick={} 发放={} 投递={} 跨片={} 神经元={:?} 耗时={:.3}s（{:.3} ms/tick）",
        summary.ticks,
        summary.spikes,
        summary.delivered,
        summary.cross,
        summary.neurons,
        summary.elapsed.as_secs_f64(),
        per_tick
    );
    // 全网结果哈希：各分片自报的哈希已逐片复核过，这个值是它们的合并序列。
    // 它不参与计酬（钱按各自的份额算），但它是「这一轮到底算了什么」的指纹，
    // 换台机器重跑同一配置应当得到同一个值。
    println!("result_hash={}", to_hex(&summary.result_hash));
    Ok(())
}

fn run_shard(args: &[String]) -> Result<(), String> {
    let flags = Flags::parse(args)?;
    let connect = flags
        .get("--connect")
        .unwrap_or("127.0.0.1:7100")
        .to_owned();
    let index: usize = flags.number("--index", 0)?;
    let shards: usize = flags.number("--shards", 2)?;
    let ticks: u64 = flags.number("--ticks", 200)?;
    let interval: u64 = flags.number("--interval", 5)?;
    let stimulus = flags.stimulus()?;
    let config = flags.config()?;
    let out = PathBuf::from(flags.get("--out").unwrap_or("output/shard.csv"));
    // 凭证默认落在分片各自的文件里：一个进程一份，凑巧同机多开也不会互相覆盖。
    let receipt_path = PathBuf::from(
        flags
            .get("--receipt")
            .map_or_else(|| format!("output/shard-{index}.receipt"), str::to_owned),
    );
    let account = match account_path(
        flags.get("--account").map(std::path::Path::new),
        &format!("shard-{index}.key"),
    ) {
        Some(path) => Some(wallet::load_or_create(&path)?),
        None => None,
    };

    if index >= shards {
        return Err(format!("--index {index} 超出 --shards {shards}"));
    }
    let map = if flags.present("--balance") {
        ShardMap::balanced(&config, shards)
    } else {
        ShardMap::contiguous(shards)
    };

    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    let handles = build_shard(app.world_mut(), &config, &map, index)
        .map_err(|error| format!("分片构建失败：{error}"))?;
    let neurons = app.world().resource::<IdRegistry>().len();

    let plan = match stimulus_for(stimulus) {
        Some(stimulus) => brain_ark_net::Plan::periodic(stimulus, interval),
        None => brain_ark_net::Plan::default(),
    };
    let client = brain_ark_net::Shard::connect(&connect, index as u32, shards as u32)
        .map_err(|error| format!("连接 {connect} 失败：{error}"))?;
    let summary = client
        .run(&mut app, ticks, &plan, &config)
        .map_err(|error| error.to_string())?;

    let rows = observe::spike_raster(app.world_mut());
    let raster = with_ids(&mut app, rows);
    write_raster(&out, &raster)?;
    println!(
        "分片 {index}：神经元={neurons}（V1={} 面孔={} 听觉={}）tick={} 发放={} 投递={} 计算={:.3}s 墙钟={:.3}s",
        handles.v1.len(),
        handles.face_patches.values().map(Vec::len).sum::<usize>(),
        handles.a1.len(),
        summary.ticks,
        summary.spikes,
        summary.delivered,
        summary.compute.as_secs_f64(),
        summary.elapsed.as_secs_f64()
    );
    println!("raster_written={}", out.display());

    let neurons = u32::try_from(neurons).map_err(|_| "神经元数超出 u32".to_owned())?;
    if let Some(account) = &account {
        let receipt = sign_run(
            account,
            &config,
            Metered {
                ticks: summary.ticks,
                neurons,
                result_hash: summary.result_hash,
                spikes: summary.spikes,
                delivered: summary.delivered,
                compute_ms: summary.compute.as_millis() as u64,
                share: Some(
                    Share::new(index as u32, shards as u32)
                        .map_err(|error| format!("份额非法：{error}"))?,
                ),
            },
        )?;
        if let Some(parent) = receipt_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|error| format!("创建 {} 失败：{error}", parent.display()))?;
        }
        fs::write(&receipt_path, to_hex(&receipt.encode()))
            .map_err(|error| format!("写入 {} 失败：{error}", receipt_path.display()))?;
        println!("receipt_written={}", receipt_path.display());
    }
    Ok(())
}

/// 统计全网突触条数，本地与跨片分开。
///
/// 扩容的真实成本正比于突触数而不是神经元数：每 tick 的积分与可塑性都要逐条
/// 走一遍。只报神经元数会让人误以为「翻倍只多一倍开销」。
fn count_synapses(world: &mut World) -> (usize, usize) {
    let mut query = world.query::<&Synapses>();
    let (mut local, mut remote) = (0_usize, 0_usize);
    for synapses in query.iter(world) {
        for synapse in &synapses.outgoing {
            match synapse.target {
                Target::Local(_) => local += 1,
                Target::Remote(_) => remote += 1,
            }
        }
    }
    (local, remote)
}

/// 账户清单的环境变量。
///
/// 与 `BRAIN_ARK_START` 同一套路：`dist.bat` 没法给每个分片传不同的令牌，而环境
/// 变量能被它拉起的每个窗口继承。给目录时各分片各用一份密钥，同机四片不会挤在
/// 同一个地址上。
const ACCOUNT_ENV: &str = "BRAIN_ARK_ACCOUNT";

/// 解析账户路径：命令行优先于环境变量；目录则按角色取文件名。
///
/// 返回值是 `None` 表示不签凭证——这是默认行为，因为大多数跑法只是测耗时，
/// 而建密钥文件是有副作用的。
fn account_path(explicit: Option<&std::path::Path>, fallback_name: &str) -> Option<PathBuf> {
    let path = match explicit {
        Some(path) => path.to_path_buf(),
        None => PathBuf::from(env::var(ACCOUNT_ENV).ok()?),
    };
    if path.is_dir() {
        Some(path.join(fallback_name))
    } else {
        Some(path)
    }
}

/// 一次运行里与计酬有关的量。
///
/// 单独抽出来是为了让「哪个数进入凭证」只有一处决定。若两个入口（单机、分片）
/// 各自拼一次 `WorkOrder`，迟早会有一个把整脑神经元数写进分片凭证——四片各报
/// 一次整脑，等于把同一个脑卖了四遍。
struct Metered {
    ticks: u64,
    neurons: u32,
    result_hash: [u8; 32],
    spikes: u64,
    delivered: u64,
    compute_ms: u64,
    share: Option<Share>,
}

/// 把一次运行签成算力凭证，并把可复核的量打印出来。
///
/// 打印 `receipt_hash` 与整条凭证的十六进制，是为了让凭证能离开这台机器：别的进程
/// 可以用 `receipts` 子命令把它读回来、验签、与其余份额合计。
fn sign_run(
    account: &Account,
    config: &BrainConfig,
    run: Metered,
) -> Result<ComputeReceipt, String> {
    let order = WorkOrder {
        config_digest: config.digest(),
        tick_start: 0,
        tick_end: run.ticks,
        neuron_total: run.neurons,
        share: run.share,
    };
    order
        .validate()
        .map_err(|error| format!("工作区间非法，拒绝签发凭证：{error}"))?;
    let neuron_ticks = order
        .neuron_ticks()
        .map_err(|error| format!("工作量计算失败：{error}"))?;
    let reward = order
        .reward_units()
        .map_err(|error| format!("奖励折算失败：{error}"))?;

    let receipt = ComputeReceipt::sign(
        account,
        order,
        run.result_hash,
        run.spikes,
        run.delivered,
        run.compute_ms,
    );
    println!(
        "worker={} share={} neurons={} ticks={}",
        receipt.worker,
        match run.share {
            Some(share) => format!("{}/{}", share.index, share.of),
            None => "整脑".to_owned(),
        },
        run.neurons,
        run.ticks
    );
    println!("result_hash={}", to_hex(&receipt.result_hash));
    println!("neuron_ticks={neuron_ticks} reward_units={reward}");
    println!("receipt_hash={}", to_hex(&receipt.hash()));
    Ok(receipt)
}

/// 合计一组凭证，作为 `receipts` 子命令的实现。
///
/// 这个入口存在的理由：单份凭证只说明"这一片算了多少"，而"这一轮整脑算了多少"
/// 必须由各片合起来才算得出来。合计不是简单相加——配置、区间、份额号都要对齐，
/// 否则八份互不相干的凭证加在一起能虚报出一个看起来很正常的数。
fn run_receipts(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("用法：brain-ark-cli receipts <凭证文件>...（每个文件是一行十六进制）".into());
    }
    let mut receipts = Vec::with_capacity(args.len());
    for path in args {
        let text = fs::read_to_string(path)
            .map_err(|error| format!("读取 {path} 失败：{error}"))?
            .trim()
            .to_owned();
        let bytes =
            from_hex(&text).map_err(|error| format!("{path} 不是合法的十六进制：{error}"))?;
        let receipt = ComputeReceipt::from_bytes(&bytes)
            .map_err(|error| format!("{path} 无法解析成凭证：{error}"))?;
        receipt
            .verify()
            .map_err(|error| format!("{path} 签名或字段无效：{error}"))?;
        receipts.push(receipt);
    }

    let total = aggregate(&receipts).map_err(|error| format!("合计失败：{error}"))?;
    println!(
        "shards={} ticks={} neurons={}",
        total.shares, total.ticks, total.neuron_total
    );
    println!("neuron_ticks={}", total.neuron_ticks);
    println!(
        "reward_units={} whole_units={}（差额是逐份向下取整截掉的余数）",
        total.reward_units, total.whole_units
    );
    Ok(())
}

fn run_single() -> Result<(), String> {
    let args = parse_args()?;
    // 先取账户：密钥文件读不出来就不要开始建网，免得跑完一轮才发现凭证签不了。
    let account = match account_path(args.account.as_deref(), "node.key") {
        Some(path) => Some(wallet::load_or_create(&path)?),
        None => None,
    };
    let mut app = App::new();
    app.add_plugins(BrainPlugin);

    let mut config = BrainConfig::scaled(args.scale)
        .with_seed(args.seed)
        .with_fanin(args.fanin)
        .with_fanout(args.fanout);
    // `--sensory 0` 表示跟随规模；填 1 就是「只加皮层、不加宽入口」的消融对照。
    if args.sensory > 0 {
        config = config.with_sensory(args.sensory);
    }
    let build_start = std::time::Instant::now();
    let _handles = build_brain(app.world_mut(), &config);
    let build = build_start.elapsed();

    if let Some(id) = args.lesion {
        let count = lesion_region(
            app.world_mut(),
            |region| matches!(region, Region::FacePatch(actual) if *actual == id),
        );
        println!("lesion={} destroyed={}", id.label(), count);
    }

    let stimulus = stimulus_for(args.stimulus);
    // 只计调度本身：建网与导出栅格都在这段之外，否则规模一放大，
    // 「每 tick 多久」会被一次性的构建成本稀释成一个好看但无意义的数。
    //
    // 逐 tick 记账只在给了 `--account` 时做：多一次全量查询会让既有的耗时基线
    // 全部失去可比性，而那些基线正是容量实验的依据。
    let mut hasher = ResultHasher::new();
    let mut compute = std::time::Duration::ZERO;
    for tick in 0..args.ticks {
        if tick % args.interval == 0
            && let Some(sample) = stimulus.as_ref()
        {
            app.world_mut()
                .resource_mut::<StimulusQueue>()
                .pending
                .push(sample.clone());
        }
        let clock = std::time::Instant::now();
        app.world_mut().run_schedule(BrainSchedule);
        compute += clock.elapsed();
        if account.is_some() {
            for id in observe::fired_now(app.world_mut()) {
                hasher.push(tick, id);
            }
        }
    }

    let (tick, time, total_spikes, delivered) = {
        let clock = app.world().resource::<BrainClock>();
        let metrics = app.world().resource::<Metrics>();
        (
            clock.tick,
            clock.time,
            metrics.total_spikes,
            metrics.delivered,
        )
    };
    let rows = observe::spike_raster(app.world_mut());
    let raster = with_ids(&mut app, rows);
    let v1 = observe::region_trace(
        app.world_mut(),
        Region::Cortex(brain_ark_core::CorticalArea::V1),
    );
    let mf = observe::region_trace(app.world_mut(), Region::FacePatch(FacePatchId::Mf));
    let am = observe::region_trace(app.world_mut(), Region::FacePatch(FacePatchId::Am));

    let neurons = app.world().resource::<IdRegistry>().len();
    let (synapses, remote_synapses) = count_synapses(app.world_mut());
    println!(
        "ticks={} time={:.3}s spikes={} delivered={} raster_rows={} neurons={neurons} \
         synapses={synapses} remote_synapses={remote_synapses} build={:.3}s",
        tick,
        time,
        total_spikes,
        delivered,
        raster.len(),
        build.as_secs_f64()
    );
    // 计算耗时与总计都报：前者说明算力花在哪，后者说明端到端等待有多重。
    println!(
        "compute={:.3}s（{:.3} ms/tick）",
        compute.as_secs_f64(),
        compute.as_secs_f64() * 1000.0 / args.ticks.max(1) as f64
    );
    println!("trace_v1={v1:.4} trace_mf={mf:.4} trace_am={am:.4}");
    // 神经元数增长不等于容量增长：同特征全连接下，多出来的细胞只是同一响应的
    // 副本。把「模式数/神经元数」报出来，才能判断这次放大到底买到了什么。
    let (v1_patterns, v1_active, v1_silent) =
        observe::pattern_diversity(app.world_mut(), &Region::Cortex(CorticalArea::V1));
    let (v2_patterns, v2_active, v2_silent) =
        observe::pattern_diversity(app.world_mut(), &Region::Cortex(CorticalArea::V2));
    let (am_patterns, am_active, am_silent) =
        observe::pattern_diversity(app.world_mut(), &Region::FacePatch(FacePatchId::Am));
    println!(
        "patterns_v1={v1_patterns}（发放 {v1_active} 沉默 {v1_silent}）\
         patterns_v2={v2_patterns}（发放 {v2_active} 沉默 {v2_silent}）\
         patterns_am={am_patterns}（发放 {am_active} 沉默 {am_silent}）"
    );

    write_raster(&args.out, &raster)?;
    println!("raster_written={}", args.out.display());

    if let Some(account) = &account {
        let receipt = sign_run(
            account,
            &config,
            Metered {
                ticks: tick,
                neurons: neurons as u32,
                result_hash: hasher.finish(),
                spikes: total_spikes,
                delivered,
                compute_ms: compute.as_millis() as u64,
                share: None,
            },
        )?;
        println!("receipt={}", to_hex(&receipt.encode()));
    }
    Ok(())
}
