//! 模型检视器：把 ECS 的结构与调度实况摊开，供模型工程师判断架构问题。
//!
//! 界面只是壳，真正要回答的是三个问题：
//!
//! 1. **链上有几个系统、各花多久**——先知道钱花在哪，再谈优化。
//! 2. **每个系统真的碰了多少神经元**——查询过滤后的实体数并不等于「参与计算」的
//!    数量：`homeostasis` 遍历所有神经元，但只有兴奋性细胞会被调整；把它俩混为
//!    一谈，会让人误以为抑制性细胞也在参与稳态。
//! 3. **单个实体挂了什么组件、值是多少**——权重、膜电位、可塑性状态、发射历史。
//!
//! # 探针不改变被观测对象
//!
//! 计时靠往 `BrainSchedule` 里插入 9 个探针（1 个链首 + 每个系统后各 1 个）。
//! 探针只读 `Instant`、只写自己的资源，不碰任何组件与仿真资源，因此不改变数值。
//! 这一点不能只靠「我觉得不会」，`tests/inspector.rs` 用同种子双实例逐位比对
//! 累计发放数来守着——否则「加了观测」可能悄悄改变被观测的对象，而这类改动
//! 最坏的地方在于它不会报错。
//!
//! # 这里没有「接收组件」
//!
//! 用户会期待「发射组件 / 接收组件」成对出现，但在这个模型里接收是**隐式**的：
//! 脉冲到达后直接改写 `Membrane::potential`（`systems::deliver_spikes`），
//! 没有单独的收件箱。这是有意的设计——突触后电位本身就是接收的载体，再加一层
//! 缓冲只会多一次拷贝和一份可能不同步的状态。界面上如实标出这一点，而不是
//! 硬凑一个「接收」面板出来。

use std::collections::VecDeque;
use std::time::Instant;

use bevy::app::App;
use bevy::prelude::*;
use brain_ark_core::components::CorticalLayer;
use brain_ark_core::{
    Activity, BrainClock, BrainConfig, BrainPlugin, BrainSchedule, CorticalArea, Destroyed, Drive,
    Feature, FeatureTuning, Glial, InterneuronKind, Kind, Membrane, Metrics, Modality, Neuron,
    Pacemaker, Plasticity, Region, SensoryInput, SimConfig, Spatial, Synapses, build_brain,
    systems,
};

use crate::sim;

/// 调度链上的 8 个仿真系统，顺序与 `BrainPlugin` 注册的链一致。
///
/// 这份名单是编译期常量（探针槽位要按下标对上），但界面不直接信它：
/// `Inspector::order_ok` 会拿调度实际执行顺序逐项比对，不一致就在界面上报警。
/// 名单与真相分开，才可能在名单过期时被发现。
pub const SIM_SYSTEMS: [&str; 8] = [
    "tick_clock",
    "sense_stimuli",
    "region_dynamics",
    "deliver_spikes",
    "integrate_and_fire",
    "apply_plasticity",
    "homeostasis",
    "update_traces",
];

/// 每个系统一句话说明它在干什么，用于界面的悬停提示。
pub const SYSTEM_ROLES: [&str; 8] = [
    "推进仿真时钟",
    "把外部刺激转成感受器电流",
    "脑干起搏：按周期注入脉冲",
    "按传导延迟投递脉冲到突触后膜",
    "膜电位积分、阈值发放与不应期",
    "STDP / 赫布权重更新",
    "胶质清除与激活率稳态",
    "更新 BOLD 代理迹",
];

/// 探针系统数量：链首 1 个 + 每个仿真系统后 1 个。
pub const PROBE_SYSTEMS: usize = SIM_SYSTEMS.len() + 1;

/// 耗时曲线的历史长度（tick 数）。
const HISTORY: usize = 160;

/// 每隔多少 tick 注入一次刺激。不给刺激，整张网络会静默，界面看起来像坏了。
const STIMULUS_PERIOD: u64 = 25;

/// 轮换注入的三组刺激，覆盖视觉、听觉、语言三条通路。
const STIMULI: [(Modality, &[(Feature, f32)]); 3] = [
    (
        Modality::Vision,
        &[
            (Feature::Edge, 0.9),
            (Feature::Nose, 0.7),
            (Feature::Mouth, 0.5),
        ],
    ),
    (
        Modality::Audition,
        &[
            (Feature::PitchMid, 0.8),
            (Feature::Timbre, 0.6),
            (Feature::Rhythm, 0.4),
        ],
    ),
    (
        Modality::Language,
        &[
            (Feature::Lexical, 0.7),
            (Feature::Semantic, 0.9),
            (Feature::Syntactic, 0.4),
        ],
    ),
];

// ---------------------------------------------------------------- 探针

/// 探针写回的耗时统计。`ema_us` 是指数平滑值，避免读数逐帧跳动看不清趋势。
#[derive(Resource, Default)]
pub struct ProbeStats {
    /// 最近一次采到的单系统耗时（µs）。
    pub last_us: [f32; 8],
    /// 指数平滑后的耗时（µs）。
    pub ema_us: [f32; 8],
    /// 累计采样次数（即跑过的 tick 数）。
    pub samples: u64,
    mark: Option<Instant>,
}

impl ProbeStats {
    fn begin(&mut self) {
        self.mark = Some(Instant::now());
        self.samples += 1;
    }

    /// 记录自上一个探针以来的耗时，记在 `slot` 名下。
    ///
    /// 平滑系数取 0.15：单次读数受调度抖动影响很大（debug 构建尤甚），
    /// 直接用瞬时值会让人误判「这个系统忽快忽慢」，而它其实只是被邻居的抖动带着走。
    fn mark(&mut self, slot: usize) {
        let now = Instant::now();
        if let Some(previous) = self.mark {
            let micros = now.duration_since(previous).as_secs_f64() as f32 * 1e6;
            self.last_us[slot] = micros;
            self.ema_us[slot] = if self.samples <= 1 {
                micros
            } else {
                self.ema_us[slot] * 0.85 + micros * 0.15
            };
        }
        self.mark = Some(now);
    }
}

fn probe_begin(mut stats: ResMut<ProbeStats>) {
    stats.begin();
}

fn probe_slot<const SLOT: usize>(mut stats: ResMut<ProbeStats>) {
    stats.mark(SLOT);
}

/// 把 9 个探针插进仿真调度链。
///
/// 用 `after / before` 定位而不是重建调度：重建意味着把链的顺序在 viz 里再抄一遍，
/// 与 core 的真相就成了两份，改一处忘一处不会有任何提示。插进去则不占地——
/// 探针不改变既有顺序，只在相邻两个系统之间多走一趟。
pub fn install_probes(app: &mut App) {
    app.init_resource::<ProbeStats>();
    app.add_systems(BrainSchedule, probe_begin.before(systems::tick_clock));
    app.add_systems(
        BrainSchedule,
        probe_slot::<0>
            .after(systems::tick_clock)
            .before(systems::sense_stimuli),
    );
    app.add_systems(
        BrainSchedule,
        probe_slot::<1>
            .after(systems::sense_stimuli)
            .before(systems::region_dynamics),
    );
    app.add_systems(
        BrainSchedule,
        probe_slot::<2>
            .after(systems::region_dynamics)
            .before(systems::deliver_spikes),
    );
    app.add_systems(
        BrainSchedule,
        probe_slot::<3>
            .after(systems::deliver_spikes)
            .before(systems::integrate_and_fire),
    );
    app.add_systems(
        BrainSchedule,
        probe_slot::<4>
            .after(systems::integrate_and_fire)
            .before(systems::apply_plasticity),
    );
    app.add_systems(
        BrainSchedule,
        probe_slot::<5>
            .after(systems::apply_plasticity)
            .before(systems::homeostasis),
    );
    app.add_systems(
        BrainSchedule,
        probe_slot::<6>
            .after(systems::homeostasis)
            .before(systems::update_traces),
    );
    app.add_systems(BrainSchedule, probe_slot::<7>.after(systems::update_traces));
}

// ---------------------------------------------------------------- 逐 tick 采样

/// 一个 tick 的调度快照。
#[derive(Clone, Copy, Default)]
pub struct TickSample {
    /// 仿真 tick。
    pub tick: u64,
    /// 整条链的耗时（µs）。
    pub total_us: f32,
    /// 本 tick 发放的脉冲数。
    pub spikes: u32,
    /// 本 tick 投递到突触后膜的脉冲数。
    pub delivered: u32,
    /// 每个系统「查询过滤后遍历到的实体数」。
    pub traversed: [u32; 8],
    /// 每个系统「本 tick 实际作用量」，各自的定义见 [`SystemWork`]。
    pub work: [u32; 8],
    /// 存活神经元总数。
    pub alive: u32,
    /// 突触总数。
    pub synapses: u32,
    /// 世界里的存活实体总数。
    pub entities: u32,
}

/// 各系统「本 tick 作用量」的口径。
///
/// 不同系统的作用量单位并不统一，硬要凑成一个数就会说谎。这里逐项写清楚，
/// 界面照抄这段文字作为列头提示：
///
/// - `tick_clock`：推进的 tick 数（恒为 1）
/// - `sense_stimuli`：被写入有效驱动的感觉神经元数
/// - `region_dynamics`：本 tick 触发的起搏脉冲数
/// - `deliver_spikes`：实际投递到突触后膜的脉冲数
/// - `integrate_and_fire`：本 tick 发放的神经元数
/// - `apply_plasticity`：遍历的突触条目数（不是神经元数）
/// - `homeostasis`：参与调整的兴奋性神经元数
/// - `update_traces`：参与迹更新的神经元数
pub const WORK_UNITS: [&str; 8] = [
    "tick",
    "被驱动神经元",
    "起搏脉冲",
    "投递脉冲",
    "发放神经元",
    "遍历突触",
    "稳态神经元",
    "迹更新神经元",
];

fn collect(app: &mut App, previous: (u64, u64), total_us: f32) -> TickSample {
    let world = app.world_mut();
    let (tick, time) = {
        let clock = world.resource::<BrainClock>();
        (clock.tick, clock.time)
    };
    let dt = world.resource::<SimConfig>().dt;
    let metrics = *world.resource::<Metrics>();

    let mut alive = 0_u32;
    let mut fired = 0_u32;
    let mut driven = 0_u32;
    let mut excitatory = 0_u32;
    let mut synapse_total = 0_u32;
    let mut senders = 0_u32;

    let mut neurons = world.query_filtered::<
        (&Activity, &Kind, Option<&Drive>, Option<&Synapses>),
        (With<Neuron>, Without<Destroyed>),
    >();
    for (activity, kind, drive, synapses) in neurons.iter(world) {
        alive += 1;
        if *kind == Kind::Excitatory {
            excitatory += 1;
        }
        // 「本 tick 发放」只能按时间戳判断：一个神经元在 5 ms 不应期内不会二次发放，
        // 而 dt 是 1 ms，所以恰在 `time` 上即是本 tick 的脉冲。用 `<= dt` 判定会
        // 把上一 tick 的脉冲也算进来，发放数虚高一倍。
        if activity
            .last_spike()
            .is_some_and(|spike| (time - spike).abs() < dt * 0.01)
        {
            fired += 1;
        }
        if drive.is_some_and(|drive| drive.current != 0.0 && time <= drive.until) {
            driven += 1;
        }
        if let Some(synapses) = synapses {
            senders += 1;
            synapse_total += synapses.outgoing.len() as u32;
        }
    }

    let mut paced = 0_u32;
    let mut pacemakers = world.query_filtered::<&Pacemaker, Without<Destroyed>>();
    for pacemaker in pacemakers.iter(world) {
        // 与 `systems::region_dynamics` 使用同一判据，否则这里显示的数字
        // 会和系统真正做的事不是同一件事。
        let period_ticks = (pacemaker.period / dt).max(1.0) as u64;
        if tick.is_multiple_of(period_ticks) {
            paced += 1;
        }
    }

    let sensory = world
        .query_filtered::<Entity, (With<SensoryInput>, Without<Destroyed>)>()
        .iter(world)
        .count() as u32;
    let pacemaker_entities = world
        .query_filtered::<Entity, (With<Pacemaker>, Without<Destroyed>)>()
        .iter(world)
        .count() as u32;
    let traced = world
        .query_filtered::<Entity, With<Activity>>()
        .iter(world)
        .count() as u32;
    // 用 `iter_entities` 数存活实体，不能用 `entities().len()`——后者返回的是
    // **槽位数**（本例 256），而不是活着的实体数（138）。这两个数字差得很远，
    // 报错了会让人以为存在大量未显示的非神经元实体。
    let entities = world.iter_entities().count() as u32;

    let spikes = metrics
        .total_spikes
        .saturating_sub(previous.0)
        .min(u64::from(u32::MAX)) as u32;
    let delivered = metrics
        .delivered
        .saturating_sub(previous.1)
        .min(u64::from(u32::MAX)) as u32;

    TickSample {
        tick,
        total_us,
        spikes,
        delivered,
        // `deliver_spikes` 是队列驱动而不是查询驱动：没有「固定的一组实体」。
        // 这里如实记 0，而不是拿某个不相关的查询硬凑一个数。
        traversed: [
            0,
            sensory,
            pacemaker_entities,
            0,
            alive,
            senders,
            alive,
            traced,
        ],
        work: [
            1,
            driven,
            paced,
            delivered,
            fired,
            synapse_total,
            excitatory,
            traced,
        ],
        alive,
        synapses: synapse_total,
        entities,
    }
}

// ---------------------------------------------------------------- 实体快照

/// 实体所属的粗分组，用于界面筛选。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionGroup {
    /// 皮层（V1/V2/V4/IT/运动/A1/A2/韦尼克/布洛卡/读出层）。
    Cortex,
    /// 面孔斑块。
    FacePatch,
    /// 皮层下（脑干、小脑、丘脑、海马、杏仁核）。
    Subcortical,
}

impl RegionGroup {
    /// 全部粗分组，供筛选按钮按固定顺序排列。
    pub const ALL: [Self; 3] = [Self::Cortex, Self::FacePatch, Self::Subcortical];

    /// 分组显示名。
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cortex => "皮层",
            Self::FacePatch => "面孔斑块",
            Self::Subcortical => "皮层下",
        }
    }
}

/// 实体表的一行。
#[derive(Clone, Copy)]
pub struct NeuronRow {
    /// 实体标识。
    pub entity: Entity,
    /// 实体索引（`Entity::index()`），便于与人读的编号对照。
    pub index: u32,
    /// 脑区短标签。
    pub region: &'static str,
    /// 粗分组。
    pub group: RegionGroup,
    /// 细胞类型。
    pub kind: &'static str,
    /// 模态。
    pub modality: &'static str,
    /// 偏好特征。
    pub feature: &'static str,
    /// 膜电位（mV）。
    pub potential: f32,
    /// 发放阈值（mV）。
    pub threshold: f32,
    /// 本 tick 是否发放。
    pub fired: bool,
    /// 出站突触数。
    pub synapses: u32,
    /// 出站权重之和。
    pub weight_sum: f32,
    /// 激活迹。
    pub trace: f32,
    /// 累计发放次数。
    pub spike_count: u64,
}

/// 排序方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortBy {
    /// 按实体索引。
    Index,
    /// 按权重和降序。
    Weight,
    /// 按膜电位降序。
    Potential,
    /// 按累计发放降序。
    Spikes,
}

impl SortBy {
    /// 全部排序方式，供排序按钮按固定顺序排列。
    pub const ALL: [Self; 4] = [Self::Index, Self::Weight, Self::Potential, Self::Spikes];

    /// 排序方式显示名。
    pub const fn label(self) -> &'static str {
        match self {
            Self::Index => "序号",
            Self::Weight => "权重和",
            Self::Potential => "膜电位",
            Self::Spikes => "发放数",
        }
    }
}

/// 筛选条件。
#[derive(Clone, Copy)]
pub struct Filter {
    /// 是否只看本 tick 发放的实体。
    pub only_fired: bool,
    /// 只显示某组；`None` 表示全部。
    pub group: Option<RegionGroup>,
    /// 排序方式。
    pub sort: SortBy,
}

impl Default for Filter {
    fn default() -> Self {
        Self {
            only_fired: false,
            group: None,
            sort: SortBy::Index,
        }
    }
}

// ---------------------------------------------------------------- 单实体明细

/// 一条出站突触的可读视图。
#[derive(Clone, Copy)]
pub struct SynapseView {
    /// 突触后实体的索引；跨分片目标没有本地实体，此值为 0。
    pub target_index: u32,
    /// 跨分片目标的全局编号；本分片内的突触为 `None`。
    pub remote: Option<brain_ark_core::NeuronId>,
    /// 权重。
    pub weight: f32,
    /// 传导延迟（s）。
    pub delay: f32,
    /// 递质名称。
    pub transmitter: &'static str,
}

/// 选中实体的完整组件明细。
///
/// 字段刻意用 `Option` 平铺而不是嵌套结构：界面上「这个实体没有这个组件」
/// 本身就是信息（比如只有感觉神经元才有 `Drive`），嵌套结构会把这个差别藏起来。
pub struct EntityDetail {
    /// 实体标识。
    pub entity: Entity,
    /// 实体索引。
    pub index: u32,
    /// 实体代数。
    pub generation: u32,
    /// 是否带 `Neuron` 标记。
    pub is_neuron: bool,
    /// 是否已被标记损毁。
    pub destroyed: bool,

    /// 脑区。
    pub region: &'static str,
    /// 细胞类型。
    pub kind: &'static str,
    /// 模态。
    pub modality: Option<&'static str>,
    /// 偏好特征。
    pub feature: Option<&'static str>,
    /// 响应增益。
    pub gain: Option<f32>,
    /// 皮层层次。
    pub layer: Option<&'static str>,
    /// 空间坐标。
    pub spatial: Option<(f32, f32, f32)>,

    /// 膜电位。
    pub potential: Option<f32>,
    /// 静息电位。
    pub resting: Option<f32>,
    /// 阈值。
    pub threshold: Option<f32>,
    /// 剩余不应期（s）。
    pub refractory_left: Option<f32>,
    /// 膜时间常数（s）。
    pub tau: Option<f32>,
    /// 不应期时长（s）。
    pub refractory: Option<f32>,

    /// 累计发放。
    pub spike_count: Option<u64>,
    /// 最近发放时间序列（最多 16 条）。
    pub recent_spikes: Vec<f32>,
    /// 首次发放时间。
    pub first_spike: Option<f32>,
    /// 激活迹。
    pub trace: Option<f32>,

    /// 出站突触数。
    pub synapse_count: usize,
    /// 权重和。
    pub weight_sum: f32,
    /// 平均权重。
    pub weight_mean: f32,
    /// 最小权重。
    pub weight_min: f32,
    /// 最大权重。
    pub weight_max: f32,
    /// 递质计数：谷氨酸 / GABA / 多巴胺。
    pub transmitters: [usize; 3],
    /// 权重绝对值最大的若干条突触。
    pub top_synapses: Vec<SynapseView>,

    /// 可塑性规则。
    pub plasticity_rule: Option<&'static str>,
    /// 资格迹。
    pub eligibility: Option<f32>,
    /// 可塑性记录的最近发放时间。
    pub plasticity_last_spike: Option<f32>,

    /// 感受器驱动（电流、截止时间）。
    pub drive: Option<(f32, f32)>,
    /// 起搏周期（s）。
    pub pacemaker: Option<f32>,
    /// 胶质清除率。
    pub glial: Option<f32>,
}

// ---------------------------------------------------------------- 检视器

/// 检视器持有的仿真实例与采样状态。
pub struct Inspector {
    app: App,
    /// 最近一个 tick 的调度快照。
    pub sample: TickSample,
    /// 单 tick 平均耗时的历史，用于画曲线。
    pub history: VecDeque<f32>,
    /// 调度节点数（含探针）。
    pub nodes: usize,
    /// 调度实际执行顺序与 [`SIM_SYSTEMS`] 是否一致。
    pub order_ok: bool,
    /// 下一次注入的刺激序号。
    stimulus_cursor: usize,
    /// 上一次采样时的累计计数，用于算增量。
    previous: (u64, u64),
}

impl Default for Inspector {
    fn default() -> Self {
        Self::new()
    }
}

impl Inspector {
    /// 以默认规模新建一个受检实例，并装上探针。
    pub fn new() -> Self {
        Self::with_config(BrainConfig::default())
    }

    /// 以指定配置新建实例。
    pub fn with_config(config: BrainConfig) -> Self {
        let mut app = App::new();
        app.add_plugins(BrainPlugin);
        build_brain(app.world_mut(), &config);
        install_probes(&mut app);
        let nodes = app
            .get_schedule(BrainSchedule)
            .map_or(0, Schedule::systems_len);
        Self {
            app,
            sample: TickSample::default(),
            history: VecDeque::new(),
            nodes,
            order_ok: false,
            stimulus_cursor: 0,
            previous: (0, 0),
        }
    }

    /// 推进若干个 tick，并采样。返回本次推进的平均单 tick 耗时（µs）。
    pub fn step(&mut self, ticks: u32) -> f32 {
        if ticks == 0 {
            return 0.0;
        }
        let mut total_micros = 0.0_f32;
        let mut sample = self.sample;
        for _ in 0..ticks {
            let tick = self.app.world().resource::<BrainClock>().tick;
            if tick.is_multiple_of(STIMULUS_PERIOD) {
                let (modality, channels) = STIMULI[self.stimulus_cursor % STIMULI.len()];
                self.stimulus_cursor = self.stimulus_cursor.wrapping_add(1);
                sim::push_stimuli(&mut self.app, modality, channels);
            }
            let start = Instant::now();
            self.app.world_mut().run_schedule(BrainSchedule);
            let micros = start.elapsed().as_secs_f64() as f32 * 1e6;
            total_micros += micros;

            // 每个 tick 都采样一次，只保留最后一个。
            // 若只在整批之后采一次，「本 tick 发放」实际是「本批 tick 合计」：
            // 速度调成 16× 时这个数会凭空放大 16 倍，看着合理却是错的，
            // 而这类错误不会在界面上露馅。`sample_counts_are_consistent` 守着它。
            sample = collect(&mut self.app, self.previous, micros);
            let metrics = *self.app.world().resource::<Metrics>();
            self.previous = (metrics.total_spikes, metrics.delivered);
        }
        let per_tick = total_micros / ticks as f32;

        self.sample = sample;

        self.history.push_back(per_tick);
        if self.history.len() > HISTORY {
            self.history.pop_front();
        }

        // 调度跑过一次之后才能拿到真实执行顺序，因此这一步只在首轮之后生效。
        if !self.order_ok {
            self.order_ok = self.check_order();
        }
        per_tick
    }

    /// 只推进一步，供单步按钮使用。
    pub fn step_once(&mut self) -> f32 {
        self.step(1)
    }

    /// 只读访问受检实例的世界，供测试与调试读取任意组件。
    pub fn world(&self) -> &World {
        self.app.world()
    }

    /// 可变访问受检实例的世界。仅在需要构造查询状态时使用，
    /// 不要借它直接改动仿真状态——那会让检视器变成第二个控制器。
    pub fn world_mut(&mut self) -> &mut World {
        self.app.world_mut()
    }

    /// 当前 tick。
    pub fn tick(&self) -> u64 {
        self.app.world().resource::<BrainClock>().tick
    }

    /// 仿真时间（s）。
    pub fn time(&self) -> f32 {
        self.app.world().resource::<BrainClock>().time
    }

    /// 神经递质浓度。
    pub fn neurochemicals(&self) -> (f32, f32, f32, f32) {
        let neuro = self
            .app
            .world()
            .resource::<brain_ark_core::Neurochemicals>();
        (neuro.dopamine, neuro.serotonin, neuro.gaba, neuro.glutamate)
    }

    /// 累计统计（发放、投递、损毁）。
    pub fn totals(&self) -> (u64, u64, u64) {
        let metrics = *self.app.world().resource::<Metrics>();
        (metrics.total_spikes, metrics.delivered, metrics.lesions)
    }

    /// 最近一个 tick 各系统的耗时（µs），取自探针。
    pub fn system_micros(&self) -> ([f32; 8], [f32; 8]) {
        let stats = self.app.world().resource::<ProbeStats>();
        (stats.ema_us, stats.last_us)
    }

    /// 探针累计采样次数。
    pub fn probe_samples(&self) -> u64 {
        self.app.world().resource::<ProbeStats>().samples
    }

    /// 采集实体表快照。
    ///
    /// 返回 `Vec` 而不是写进 `self`：界面需要同时持有「行列表」与「选中项」，
    /// 两者都在 `Inspector` 里就会互相借住。把行交给界面自己保管，借用关系
    /// 就只剩单向的。
    pub fn collect_rows(&mut self, filter: Filter) -> Vec<NeuronRow> {
        let world = self.app.world_mut();
        let (time, dt) = {
            let clock = world.resource::<BrainClock>();
            (clock.time, world.resource::<SimConfig>().dt)
        };

        let mut rows = Vec::with_capacity(128);
        let mut query = world.query_filtered::<(
            Entity,
            &Region,
            &Kind,
            Option<&InterneuronKind>,
            Option<&Modality>,
            Option<&FeatureTuning>,
            Option<&Membrane>,
            Option<&Activity>,
            Option<&Synapses>,
        ), (With<Neuron>, Without<Destroyed>)>();
        for (entity, region, kind, sub, modality, tuning, membrane, activity, synapses) in
            query.iter(world)
        {
            let group = group_of(region);
            if filter.group.is_some_and(|wanted| wanted != group) {
                continue;
            }
            let fired = activity
                .and_then(Activity::last_spike)
                .is_some_and(|spike| (time - spike).abs() < dt * 0.01);
            if filter.only_fired && !fired {
                continue;
            }
            let outgoing = synapses.map_or(0, |synapses| synapses.outgoing.len());
            let weight_sum = synapses.map_or(0.0, |synapses| {
                synapses
                    .outgoing
                    .iter()
                    .map(|synapse| synapse.weight)
                    .sum::<f32>()
            });
            rows.push(NeuronRow {
                entity,
                index: entity.index().index(),
                region: region_label(region),
                group,
                kind: kind_label(*kind, sub.copied()),
                modality: modality.map_or("—", |value| modality_label(*value)),
                feature: tuning.map_or("—", |tuning| feature_label(tuning.preferred)),
                potential: membrane.map_or(0.0, |membrane| membrane.potential),
                threshold: membrane.map_or(0.0, |membrane| membrane.threshold),
                fired,
                synapses: outgoing as u32,
                weight_sum,
                trace: activity.map_or(0.0, |activity| activity.trace),
                spike_count: activity.map_or(0, |activity| activity.spike_count),
            });
        }

        match filter.sort {
            SortBy::Index => rows.sort_by_key(|row| row.index),
            SortBy::Weight => {
                rows.sort_by(|a, b| b.weight_sum.total_cmp(&a.weight_sum));
            }
            SortBy::Potential => {
                rows.sort_by(|a, b| b.potential.total_cmp(&a.potential));
            }
            SortBy::Spikes => rows.sort_by_key(|row| std::cmp::Reverse(row.spike_count)),
        }
        rows
    }

    /// 读取单个实体的组件明细。实体不存在时返回 `None`。
    pub fn detail(&self, entity: Entity) -> Option<EntityDetail> {
        let world = self.app.world();
        let entity_ref = world.get_entity(entity).ok()?;
        let region = entity_ref.get::<Region>().map_or("—", region_label);
        let kind = entity_ref.get::<Kind>().map_or("—", |kind| {
            kind_label(*kind, entity_ref.get::<InterneuronKind>().copied())
        });

        let synapses = entity_ref.get::<Synapses>();
        let mut transmitters = [0_usize; 3];
        let mut weight_sum = 0.0_f32;
        let mut weight_min = f32::MAX;
        let mut weight_max = f32::MIN;
        let mut views = Vec::new();
        if let Some(synapses) = synapses {
            for synapse in &synapses.outgoing {
                weight_sum += synapse.weight;
                weight_min = weight_min.min(synapse.weight);
                weight_max = weight_max.max(synapse.weight);
                let index = match synapse.transmitter {
                    brain_ark_core::Transmitter::Glutamate => 0,
                    brain_ark_core::Transmitter::Gaba => 1,
                    brain_ark_core::Transmitter::Dopamine => 2,
                };
                transmitters[index] += 1;
                views.push(SynapseView {
                    target_index: synapse
                        .target
                        .local()
                        .map_or(0, |entity| entity.index().index()),
                    remote: match synapse.target {
                        brain_ark_core::Target::Remote(id) => Some(id),
                        brain_ark_core::Target::Local(_) => None,
                    },
                    weight: synapse.weight,
                    delay: synapse.delay,
                    transmitter: transmitter_label(synapse.transmitter),
                });
            }
            // 只留权重绝对值最大的几条：一张 60 条的突触表滚起来没人看，
            // 工程师要看的是「哪几条最强、指到哪」。
            views.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
            views.truncate(8);
        }

        let count = synapses.map_or(0, |synapses| synapses.outgoing.len());
        let activity = entity_ref.get::<Activity>();
        let membrane = entity_ref.get::<Membrane>();

        Some(EntityDetail {
            entity,
            index: entity.index().index(),
            generation: entity.generation().to_bits(),
            is_neuron: entity_ref.contains::<Neuron>(),
            destroyed: entity_ref.contains::<Destroyed>(),
            region,
            kind,
            modality: entity_ref
                .get::<Modality>()
                .map(|value| modality_label(*value)),
            feature: entity_ref
                .get::<FeatureTuning>()
                .map(|tuning| feature_label(tuning.preferred)),
            gain: entity_ref.get::<FeatureTuning>().map(|tuning| tuning.gain),
            layer: entity_ref
                .get::<CorticalLayer>()
                .map(|layer| layer_label(*layer)),
            spatial: entity_ref
                .get::<Spatial>()
                .map(|space| (space.x, space.y, space.z)),
            potential: membrane.map(|value| value.potential),
            resting: membrane.map(|value| value.resting),
            threshold: membrane.map(|value| value.threshold),
            refractory_left: membrane.map(|value| value.refractory_left),
            tau: membrane.map(|value| value.tau),
            refractory: membrane.map(|value| value.refractory),
            spike_count: activity.map(|value| value.spike_count),
            recent_spikes: activity.map_or(Vec::new(), |value| value.recent_spikes.clone()),
            first_spike: activity.and_then(|value| value.first_spike_time),
            trace: activity.map(|value| value.trace),
            synapse_count: count,
            weight_sum,
            weight_mean: if count == 0 {
                0.0
            } else {
                weight_sum / count as f32
            },
            weight_min: if count == 0 { 0.0 } else { weight_min },
            weight_max: if count == 0 { 0.0 } else { weight_max },
            transmitters,
            top_synapses: views,
            plasticity_rule: entity_ref
                .get::<Plasticity>()
                .map(|state| plasticity_label(state.rule)),
            eligibility: entity_ref
                .get::<Plasticity>()
                .map(|state| state.eligibility),
            plasticity_last_spike: entity_ref
                .get::<Plasticity>()
                .map(|state| state.last_spike_time),
            drive: entity_ref
                .get::<Drive>()
                .map(|drive| (drive.current, drive.until)),
            pacemaker: entity_ref.get::<Pacemaker>().map(|value| value.period),
            glial: entity_ref.get::<Glial>().map(|value| value.clearance),
        })
    }

    /// 拿调度实际执行顺序与 [`SIM_SYSTEMS`] 对照。
    fn check_order(&self) -> bool {
        let Some(schedule) = self.app.get_schedule(BrainSchedule) else {
            return false;
        };
        let Ok(systems) = schedule.systems() else {
            return false;
        };
        // 注意用 Display 而不是 Debug：`DebugName` 的 Debug 实现会给字符串加引号，
        // 于是 `ends_with("tick_clock")` 永远为假，校验会一直报「顺序不符」。
        let names: Vec<String> = systems
            .map(|(_, system)| system.name().to_string())
            .filter(|name| !name.contains("probe"))
            .collect();
        if names.len() != SIM_SYSTEMS.len() {
            return false;
        }
        names
            .iter()
            .zip(SIM_SYSTEMS)
            .all(|(name, expected)| name.ends_with(expected))
    }
}

// ---------------------------------------------------------------- 标签

/// 皮层分区短标签。
pub const fn area_label(area: CorticalArea) -> &'static str {
    match area {
        CorticalArea::V1 => "V1",
        CorticalArea::V2 => "V2",
        CorticalArea::V4 => "V4",
        CorticalArea::It => "IT",
        CorticalArea::Motor => "运动",
        CorticalArea::A1 => "A1",
        CorticalArea::A2 => "A2",
        CorticalArea::Wernicke => "韦尼克",
        CorticalArea::Broca => "布洛卡",
        CorticalArea::Readout => "读出层",
    }
}

/// 脑区短标签。
pub fn region_label(region: &Region) -> &'static str {
    match region {
        Region::Brainstem => "脑干",
        Region::Cerebellum => "小脑",
        Region::Thalamus => "丘脑",
        Region::Cortex(area) => area_label(*area),
        Region::Hippocampus => "海马",
        Region::Amygdala => "杏仁核",
        Region::FacePatch(id) => id.label(),
    }
}

/// 脑区的粗分组。
pub fn group_of(region: &Region) -> RegionGroup {
    match region {
        Region::FacePatch(_) => RegionGroup::FacePatch,
        Region::Cortex(_) => RegionGroup::Cortex,
        _ => RegionGroup::Subcortical,
    }
}

/// 特征短标签。
pub const fn feature_label(feature: Feature) -> &'static str {
    match feature {
        Feature::Edge => "边缘",
        Feature::Orientation => "朝向",
        Feature::EyePair => "双眼",
        Feature::Nose => "鼻",
        Feature::Mouth => "嘴",
        Feature::Contour => "轮廓",
        Feature::GenericObject => "物体",
        Feature::Tone => "音调",
        Feature::PitchLow => "低频",
        Feature::PitchMid => "中频",
        Feature::PitchHigh => "高频",
        Feature::Timbre => "音色",
        Feature::Rhythm => "节奏",
        Feature::Lexical => "词形",
        Feature::Semantic => "语义",
        Feature::Syntactic => "句法",
        Feature::Pressure => "压力",
        Feature::Chemical => "化学",
    }
}

/// 模态短标签。
pub const fn modality_label(modality: Modality) -> &'static str {
    match modality {
        Modality::Vision => "视觉",
        Modality::Audition => "听觉",
        Modality::Language => "语言",
        Modality::Olfaction => "嗅觉",
        Modality::Gustation => "味觉",
        Modality::Touch => "触觉",
        Modality::Proprioception => "本体感觉",
        Modality::Consciousness => "意识",
    }
}

/// 细胞类型标签，抑制性细胞带上亚型。
pub const fn kind_label(kind: Kind, sub: Option<InterneuronKind>) -> &'static str {
    match (kind, sub) {
        (Kind::Excitatory, _) => "兴奋性",
        (Kind::Inhibitory, Some(InterneuronKind::Pv)) => "抑制·PV",
        (Kind::Inhibitory, Some(InterneuronKind::Sst)) => "抑制·SST",
        (Kind::Inhibitory, None) => "抑制性",
        (Kind::Modulatory, _) => "调制性",
    }
}

/// 可塑性规则标签。
pub const fn plasticity_label(rule: brain_ark_core::PlasticityRule) -> &'static str {
    match rule {
        brain_ark_core::PlasticityRule::Hebb => "Hebb",
        brain_ark_core::PlasticityRule::Stdp => "STDP",
        brain_ark_core::PlasticityRule::Static => "静态",
    }
}

/// 递质标签。
pub const fn transmitter_label(transmitter: brain_ark_core::Transmitter) -> &'static str {
    match transmitter {
        brain_ark_core::Transmitter::Glutamate => "谷氨酸",
        brain_ark_core::Transmitter::Gaba => "GABA",
        brain_ark_core::Transmitter::Dopamine => "多巴胺",
    }
}

/// 皮层层次标签。
pub const fn layer_label(layer: CorticalLayer) -> &'static str {
    match layer {
        CorticalLayer::L1 => "L1",
        CorticalLayer::L2L3 => "L2/3",
        CorticalLayer::L4 => "L4",
        CorticalLayer::L5 => "L5",
        CorticalLayer::L6 => "L6",
    }
}
