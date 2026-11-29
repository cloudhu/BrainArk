//! 神经元实体上的组件定义。一个 `Entity` 对应一个神经元。

use bevy_ecs::component::Component;
use bevy_ecs::entity::Entity;

/// 标记：该实体是一个神经元。
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Neuron;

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

/// 一条出站突触。
#[derive(Debug, Clone)]
pub struct Synapse {
    /// 突触后神经元。
    pub target: Entity,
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
    /// 以初始权重创建一条尚未结算任何脉冲对的突触。
    pub fn new(target: Entity, weight: f32, delay: f32, transmitter: Transmitter) -> Self {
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
