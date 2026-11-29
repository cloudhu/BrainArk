//! 神经元实体上的组件定义。一个 `Entity` 对应一个神经元。

use bevy_ecs::component::Component;
use bevy_ecs::entity::Entity;

/// 标记：该实体是一个神经元。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Neuron;

/// 神经元的全局身份，跨进程、跨分片稳定。
///
/// 不能拿 `Entity` 当身份：它由「索引 + 代际」组成，只在自己的 `World` 里有效。
/// 两个进程各自建同一颗脑时编号碰巧相同也不能依赖——一旦某侧先裁剪掉一批实体，
/// Bevy 会把空出的槽位分配给后来的神经元，同一条突触就会指到另一个细胞身上，
/// 而这种错不会报错，只会让结果悄悄偏移。
///
/// 编号在建网时按**构造顺序**分配。只要配置与种子相同，任何进程算出的编号都一致，
/// 因此编号本身就是拓扑的一部分，不需要额外同步。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NeuronId(pub u64);

impl NeuronId {
    /// 以 `(脑区槽位, 区内序号)` 拼出编号。
    ///
    /// 高 32 位放槽位、低 32 位放序号，是为了让「按编号排序」等价于「按脑区再按
    /// 区内顺序排序」——规范序因此天然把同一脑区的脉冲排在一起，跨片消息可以
    /// 按区间切分，而不必逐条查路由表。
    pub const fn from_parts(slot: u32, ordinal: u32) -> Self {
        Self((slot as u64) << 32 | ordinal as u64)
    }

    /// 脑区槽位。
    pub const fn slot(self) -> u32 {
        (self.0 >> 32) as u32
    }

    /// 区内序号。
    pub const fn ordinal(self) -> u32 {
        self.0 as u32
    }
}

/// 标记：该神经元可接受外部刺激注入。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensoryInput;

/// 标记：该神经元已损毁，不发放也不接受脉冲。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Destroyed;

/// 膜电位与不应期状态。
///
/// 膜时间常数是**逐神经元**的：锥体细胞与中间神经元的积分速度差一个量级，
/// 这是快放电中间神经元能跟踪输入包络、从而给出分裂式抑制的物理前提。
/// 若全网络共用一个时间常数，快慢细胞的行为差异就无从表达。
#[derive(Component, Debug, Clone)]
pub struct Membrane {
    /// 当前膜电位（mV）。
    pub potential: f32,
    /// 静息电位（mV）。
    pub resting: f32,
    /// 发放阈值（mV）。
    pub threshold: f32,
    /// 剩余不应期（s）。
    pub refractory_left: f32,
    /// 膜时间常数（s）。
    pub tau: f32,
    /// 不应期时长（s）。
    pub refractory: f32,
}

/// 锥体细胞的默认膜时间常数（s）。
pub const TAU_PYRAMIDAL: f32 = 0.02;
/// 快放电（PV）中间神经元的默认膜时间常数（s）。
pub const TAU_PV: f32 = 0.008;
/// 生长抑素（SST）中间神经元的默认膜时间常数（s）。
pub const TAU_SST: f32 = 0.015;

impl Membrane {
    /// 以给定静息电位和阈值创建膜，时间常数取锥体细胞默认值。
    pub fn new(resting: f32, threshold: f32) -> Self {
        Self::with_cell(resting, threshold, TAU_PYRAMIDAL, 0.005)
    }

    /// 以给定静息电位、阈值与时间常数创建膜。
    pub fn with_tau(resting: f32, threshold: f32, tau: f32) -> Self {
        Self::with_cell(resting, threshold, tau, 0.005)
    }

    /// 指定全部膜参数的构造函数。
    pub fn with_cell(resting: f32, threshold: f32, tau: f32, refractory: f32) -> Self {
        Self {
            potential: resting,
            resting,
            threshold,
            refractory_left: 0.0,
            tau,
            refractory,
        }
    }
}

/// 神经元的主要递质类型。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// 兴奋性（谷氨酸能）。
    Excitatory,
    /// 抑制性（GABA 能）。
    Inhibitory,
    /// 调制性（多巴胺能）。
    Modulatory,
}

/// 抑制性中间神经元的亚型。
///
/// 两类细胞的分工来自解剖学而非建模便利：
///
/// - **PV（小清蛋白）篮状细胞**终止于锥体细胞的胞体周围，接收局部锥体细胞的
///   兴奋输入后快速回馈抑制。它按**兴奋总量**分配抑制，因此实现的是分裂式
///   归一化（divisive normalization），不是简单减法。
/// - **SST（生长抑素）细胞**终止于锥体细胞的远端树突，跨功能柱分布。它介导
///   跨特征的周边抑制，把相邻特征通道推开，从而放大特征间的对比。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterneuronKind {
    /// 快放电篮状细胞：胞体周围抑制。
    Pv,
    /// 树突靶向细胞：跨特征抑制。
    Sst,
}

impl InterneuronKind {
    /// 返回该亚型的短标签。
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pv => "PV",
            Self::Sst => "SST",
        }
    }
}

/// 脑区归属。
#[derive(Component, Debug, Clone, PartialEq, Eq, Hash)]
pub enum Region {
    /// 脑干：节律、觉醒与反射。
    Brainstem,
    /// 小脑：时序预测与误差修正。
    Cerebellum,
    /// 丘脑：中继与门控。
    Thalamus,
    /// 大脑皮层。
    Cortex(CorticalArea),
    /// 海马：记忆巩固。
    Hippocampus,
    /// 杏仁核：情绪效价。
    Amygdala,
    /// 面孔斑块（颞叶/梭状回）。
    FacePatch(FacePatchId),
}

impl Region {
    /// 稳定的脑区槽位，用于拼装 [`NeuronId`]。
    ///
    /// 这个映射一旦发布就**不能重排**：编号是拓扑的一部分，改了会让旧实验的
    /// 编号与磁盘上的记录错位。新增脑区只能追加到末尾。
    pub const fn slot(&self) -> u32 {
        match self {
            Self::Brainstem => 0,
            Self::Cerebellum => 1,
            Self::Thalamus => 2,
            Self::Hippocampus => 3,
            Self::Amygdala => 4,
            Self::Cortex(area) => 5 + area.slot(),
            Self::FacePatch(id) => 15 + id.slot(),
        }
    }

    /// 全部脑区，按槽位顺序。
    pub fn all() -> Vec<Self> {
        let mut all = vec![
            Self::Brainstem,
            Self::Cerebellum,
            Self::Thalamus,
            Self::Hippocampus,
            Self::Amygdala,
        ];
        all.extend(CorticalArea::all().into_iter().map(Self::Cortex));
        all.extend(FacePatchId::all().into_iter().map(Self::FacePatch));
        all
    }

    /// 按功能系统编排的顺序，供分片切分使用。
    ///
    /// 与 [`Region::all`] 的区别是这里把「视觉皮层 + 面孔斑块」放在一起，
    /// 再把听觉、语言、晚期视觉、边缘系统依次排开。按这个顺序连续切分，
    /// 跨片连接才会落在少数几条主通路上；若按槽位切成两片，V1 与面孔斑块
    /// 会被切开——那恰好是视觉通路里最粗的一条。
    pub fn functional_order() -> Vec<Self> {
        let mut order = vec![
            Self::Brainstem,
            Self::Cerebellum,
            Self::Thalamus,
            Self::Cortex(CorticalArea::V1),
            Self::Cortex(CorticalArea::V2),
        ];
        order.extend(FacePatchId::all().into_iter().map(Self::FacePatch));
        order.extend(
            [
                CorticalArea::A1,
                CorticalArea::A2,
                CorticalArea::Wernicke,
                CorticalArea::Broca,
                CorticalArea::Readout,
                CorticalArea::V4,
                CorticalArea::It,
                CorticalArea::Motor,
            ]
            .into_iter()
            .map(Self::Cortex),
        );
        order.push(Self::Hippocampus);
        order.push(Self::Amygdala);
        order
    }

    /// 面板与日志使用的短标签。
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Brainstem => "脑干",
            Self::Cerebellum => "小脑",
            Self::Thalamus => "丘脑",
            Self::Hippocampus => "海马",
            Self::Amygdala => "杏仁核",
            Self::Cortex(area) => area.label(),
            Self::FacePatch(id) => id.label(),
        }
    }
}

/// 皮层分区。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorticalArea {
    /// 初级视觉皮层。
    V1,
    /// 次级视觉皮层。
    V2,
    /// 高级视觉皮层。
    V4,
    /// 颞下皮层。
    It,
    /// 运动皮层。
    Motor,
    /// 初级听觉皮层：按频带组织，接收丘脑内侧膝状体的输入。
    A1,
    /// 次级听觉皮层：整合频带，形成音色与节奏表征。
    A2,
    /// 韦尼克区：颞上回后部，负责词汇与语义理解。
    Wernicke,
    /// 布洛卡区：额下回后部，负责句法与产出。
    Broca,
    /// 读出层：每个类别一个神经元，由表征层输入驱动。
    ///
    /// 它不是解剖学意义上的脑区，而是「如何从群体活动中读出一个决定」的
    /// 最小模型。训练时给对应神经元注入标签，STDP 由此建立表征到类别的映射；
    /// 没有这一层，纯无监督的 Hebbian 规则只会让所有通路一起增强，学不到分类。
    Readout,
}

impl CorticalArea {
    /// 稳定的皮层槽位。与 [`Region::slot`] 同理，只能追加不能重排。
    pub const fn slot(self) -> u32 {
        match self {
            Self::V1 => 0,
            Self::V2 => 1,
            Self::V4 => 2,
            Self::It => 3,
            Self::Motor => 4,
            Self::A1 => 5,
            Self::A2 => 6,
            Self::Wernicke => 7,
            Self::Broca => 8,
            Self::Readout => 9,
        }
    }

    /// 全部皮层分区，按槽位顺序。
    pub fn all() -> Vec<Self> {
        vec![
            Self::V1,
            Self::V2,
            Self::V4,
            Self::It,
            Self::Motor,
            Self::A1,
            Self::A2,
            Self::Wernicke,
            Self::Broca,
            Self::Readout,
        ]
    }

    /// 短标签。
    pub const fn label(self) -> &'static str {
        match self {
            Self::V1 => "V1",
            Self::V2 => "V2",
            Self::V4 => "V4",
            Self::It => "IT",
            Self::Motor => "M1",
            Self::A1 => "A1",
            Self::A2 => "A2",
            Self::Wernicke => "韦尼克",
            Self::Broca => "布洛卡",
            Self::Readout => "读出层",
        }
    }
}

/// 面孔斑块标识，对应猕猴颞下皮层的经典分区。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FacePatchId {
    /// 后外侧斑块。
    Pl,
    /// 中外侧斑块。
    Ml,
    /// 中梭状回斑块（人类同源区 FFA）。
    Mf,
    /// 前外侧斑块。
    Al,
    /// 前内侧斑块。
    Am,
}

impl FacePatchId {
    /// 稳定的斑块槽位。追加到末尾，不得重排。
    pub const fn slot(self) -> u32 {
        match self {
            Self::Pl => 0,
            Self::Ml => 1,
            Self::Mf => 2,
            Self::Al => 3,
            Self::Am => 4,
        }
    }

    /// 返回面板/CLI 使用的短标签。
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pl => "PL",
            Self::Ml => "ML",
            Self::Mf => "MF",
            Self::Al => "AL",
            Self::Am => "AM",
        }
    }

    /// 按层级顺序返回全部斑块（后部到前部）。
    pub const fn all() -> [Self; 5] {
        [Self::Pl, Self::Ml, Self::Mf, Self::Al, Self::Am]
    }

    /// 解析短标签，大小写不敏感。
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_uppercase().as_str() {
            "PL" => Some(Self::Pl),
            "ML" => Some(Self::Ml),
            "MF" => Some(Self::Mf),
            "AL" => Some(Self::Al),
            "AM" => Some(Self::Am),
            _ => None,
        }
    }
}

/// 感觉模态。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    /// 视觉。
    Vision,
    /// 听觉。
    Audition,
    /// 语言（词汇符号，可经听觉或视觉词形进入）。
    ///
    /// 与 `Audition` 分开：听一句话时，声学特征走听觉通路，而词的语义内容进入
    /// 语言区。两者在同一次感知里并行，但可分离地受损——纯音辨别正常而词义
    /// 理解不能，就是这种分离的临床形态。
    Language,
    /// 嗅觉。
    Olfaction,
    /// 味觉。
    Gustation,
    /// 触觉。
    Touch,
    /// 本体感觉。
    Proprioception,
    /// 意识广播节点。
    Consciousness,
}

/// 特征维度，用于构造选择性调谐。
///
/// 听觉频带刻意用离散的三档而非连续频率参数：`Feature` 是纯枚举，调谐配对
/// （`connect_tuned`）靠相等匹配建立"同类优先、异类侧抑"的拓扑。三档已足以
/// 表达低频—中频—高频的先后次序，同时不必把整个调谐系统改造成带参数的泛型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Feature {
    /// 边缘。
    Edge,
    /// 朝向。
    Orientation,
    /// 双眼对。
    EyePair,
    /// 鼻。
    Nose,
    /// 嘴。
    Mouth,
    /// 轮廓。
    Contour,
    /// 一般物体。
    GenericObject,
    /// 音调（丘脑层的中继通道）。
    Tone,
    /// 低频带（约 80–200 Hz，对应基频 F0 的低音区）。
    PitchLow,
    /// 中频带（约 200–800 Hz）。
    PitchMid,
    /// 高频带（约 800–3200 Hz）。
    PitchHigh,
    /// 音色：共振峰的相对分布，区分同一音高的不同发声者。
    Timbre,
    /// 节奏：能量包络的周期性。
    Rhythm,
    /// 词形：字符构成与长度等形态信息。
    Lexical,
    /// 语义：词汇所指的概念内容。
    Semantic,
    /// 句法：词类与组合合法性。
    Syntactic,
    /// 压力。
    Pressure,
    /// 化学信号。
    Chemical,
}

/// 神经元的特征调谐。
#[derive(Component, Debug, Clone, Copy)]
pub struct FeatureTuning {
    /// 偏好特征。
    pub preferred: Feature,
    /// 响应增益。
    pub gain: f32,
}

/// 突触后目标。
///
/// 同一个 `Vec<Synapse>` 里必须能同时装两种目标：本分片内的神经元用 `Entity`
/// 直接寻址（热路径，不做哈希查找），分片外的神经元只认 [`NeuronId`]。
///
/// 不把两者统一成 `NeuronId`，是因为投递一次脉冲要按目标改膜电位，而
/// `World::get_mut(Entity)` 是纯索引；换成按编号查表会在每次投递上多一次哈希，
/// 而跨片目标本来就是少数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// 同一 `World` 内的神经元。
    Local(Entity),
    /// 位于其他分片的神经元，只能按全局编号寻址。
    Remote(NeuronId),
}

impl Target {
    /// 若目标是本分片实体，返回其 `Entity`。
    pub const fn local(self) -> Option<Entity> {
        match self {
            Self::Local(entity) => Some(entity),
            Self::Remote(_) => None,
        }
    }

    /// 目标的全局编号。
    pub fn id(self, lookup: impl Fn(Entity) -> Option<NeuronId>) -> Option<NeuronId> {
        match self {
            Self::Local(entity) => lookup(entity),
            Self::Remote(id) => Some(id),
        }
    }
}

/// 一条出站突触。
#[derive(Debug, Clone)]
pub struct Synapse {
    /// 突触后目标。
    pub target: Target,
    /// 突触权重。
    pub weight: f32,
    /// 轴突传导延迟（s）。
    pub delay: f32,
    /// 递质类型。
    pub transmitter: Transmitter,
    /// 本突触已结算过的最晚突触前脉冲时间，用于保证一个脉冲对只学习一次。
    pub settled_pre: Option<f32>,
    /// 本突触已结算过的最晚突触后脉冲时间。
    pub settled_post: Option<f32>,
}

impl Synapse {
    /// 以初始权重创建一条本分片内的突触。
    pub fn new(target: Entity, weight: f32, delay: f32, transmitter: Transmitter) -> Self {
        Self::with_target(Target::Local(target), weight, delay, transmitter)
    }

    /// 以初始权重创建一条指向指定全局编号的跨分片突触。
    pub fn to_remote(target: NeuronId, weight: f32, delay: f32, transmitter: Transmitter) -> Self {
        Self::with_target(Target::Remote(target), weight, delay, transmitter)
    }

    /// 以给定目标类型创建突触。
    pub fn with_target(target: Target, weight: f32, delay: f32, transmitter: Transmitter) -> Self {
        Self {
            target,
            weight,
            delay,
            transmitter,
            settled_pre: None,
            settled_post: None,
        }
    }
}

/// 递质类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transmitter {
    /// 谷氨酸，兴奋性。
    Glutamate,
    /// GABA，抑制性。
    Gaba,
    /// 多巴胺，调制性。
    Dopamine,
}

impl Transmitter {
    /// 返回该递质对膜电位的方向系数。
    pub const fn scale(self) -> f32 {
        match self {
            Self::Glutamate => 1.0,
            Self::Gaba => -1.0,
            Self::Dopamine => 0.3,
        }
    }
}

/// 神经元的全部出站突触。保持「实体即神经元」的映射。
#[derive(Component, Debug, Clone, Default)]
pub struct Synapses {
    /// 出站突触列表。
    pub outgoing: Vec<Synapse>,
}

/// 可塑性规则与资格迹。
#[derive(Component, Debug, Clone)]
pub struct Plasticity {
    /// 使用的学习规则。
    pub rule: PlasticityRule,
    /// 资格迹强度。
    pub eligibility: f32,
    /// 最近一次发放时间（s）。
    pub last_spike_time: f32,
}

/// 学习规则。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlasticityRule {
    /// 赫布学习。
    Hebb,
    /// 脉冲时序依赖可塑性。
    Stdp,
    /// 权重固定。
    Static,
}

/// 活动历史与 BOLD 代理迹。
#[derive(Component, Debug, Clone, Default)]
pub struct Activity {
    /// 最近发放时间（s），最多保留 16 条。
    pub recent_spikes: Vec<f32>,
    /// 低通滤波后的激活强度。
    pub trace: f32,
    /// 累计发放次数。
    pub spike_count: u64,
    /// 首次发放时间。
    pub first_spike_time: Option<f32>,
}

impl Activity {
    /// 记录一次发放，并限制历史长度。
    pub fn record(&mut self, time: f32) {
        self.recent_spikes.push(time);
        if self.recent_spikes.len() > 16 {
            self.recent_spikes.remove(0);
        }
        self.spike_count += 1;
        if self.first_spike_time.is_none() {
            self.first_spike_time = Some(time);
        }
    }

    /// 返回最近一次发放时间。
    pub fn last_spike(&self) -> Option<f32> {
        self.recent_spikes.last().copied()
    }

    /// 返回不晚于 `time` 的最晚发放时间。
    pub fn latest_at_or_before(&self, time: f32) -> Option<f32> {
        self.recent_spikes
            .iter()
            .rev()
            .copied()
            .find(|spike| *spike <= time)
    }

    /// 返回严格早于 `time` 的最晚发放时间。
    pub fn latest_before(&self, time: f32) -> Option<f32> {
        self.recent_spikes
            .iter()
            .rev()
            .copied()
            .find(|spike| *spike < time)
    }

    /// 计算 `time` 时刻的指数迹：`Σ exp(-(time - t_i) / tau)`。
    ///
    /// 只累计不晚于 `time` 的脉冲，且最多回溯 `history_window` 个时间常数。
    pub fn trace_at(&self, time: f32, tau: f32, history_window: f32) -> f32 {
        let horizon = tau * history_window;
        self.recent_spikes
            .iter()
            .filter(|spike| **spike <= time && time - **spike <= horizon)
            .map(|spike| (-(time - spike) / tau).exp())
            .sum()
    }
}

/// 脑内空间坐标。
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct Spatial {
    /// 左右轴。
    pub x: f32,
    /// 前后轴。
    pub y: f32,
    /// 上下轴。
    pub z: f32,
}

/// 胶质细胞的递质清除率。
#[derive(Component, Debug, Clone, Copy)]
pub struct Glial {
    /// 每 tick 清除比例。
    pub clearance: f32,
}

/// 脑干起搏器配置。
#[derive(Component, Debug, Clone, Copy)]
pub struct Pacemaker {
    /// 发放周期（s）。
    pub period: f32,
}

/// 感觉神经元的持续去极化驱动。
///
/// 刺激强度通过感受器电流体现，而非单次大电荷投递；这样强度可以连续地
/// 调制发放率，而不是退化为「是否跨过阈值」的二值判决。
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct Drive {
    /// 每个仿真步注入的电流（mV/tick）。
    pub current: f32,
    /// 驱动截止时间（s）。
    pub until: f32,
}

impl Drive {
    /// 在 `time` 时刻返回有效电流；已过期则为 0。
    pub fn active_current(&self, time: f32) -> f32 {
        if time <= self.until {
            self.current
        } else {
            0.0
        }
    }
}

/// 皮层层次。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorticalLayer {
    /// 第 1 层。
    L1,
    /// 第 2/3 层。
    L2L3,
    /// 第 4 层。
    L4,
    /// 第 5 层。
    L5,
    /// 第 6 层。
    L6,
}
