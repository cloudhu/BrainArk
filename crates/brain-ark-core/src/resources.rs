//! 全局仿真资源：时钟、递质环境、脉冲队列与实验指标。

use std::collections::HashMap;

use bevy_ecs::{entity::Entity, resource::Resource};

use crate::components::{Feature, Modality, NeuronId, Region, Target};

/// 仿真时钟。
#[derive(Resource, Debug, Clone, Default)]
pub struct BrainClock {
    /// 当前 tick。
    pub tick: u64,
    /// 当前仿真时间（s）。
    pub time: f32,
}

/// 神经元编号登记表。
///
/// 编号按「脑区槽位 + 区内构造序号」分配，因此只取决于建网顺序，不取决于
/// 进程或分配器状态。同一个配置在任何分片上都会得到同一套编号。
#[derive(Resource, Debug, Default)]
pub struct IdRegistry {
    by_id: HashMap<NeuronId, Entity>,
    by_entity: HashMap<Entity, NeuronId>,
    next_in_slot: HashMap<u32, u32>,
}

impl IdRegistry {
    /// 为新构造的神经元分配编号并登记。
    pub fn register(&mut self, entity: Entity, region: Region) -> NeuronId {
        let slot = region.slot();
        let ordinal = self.next_in_slot.entry(slot).or_insert(0);
        let id = NeuronId::from_parts(slot, *ordinal);
        *ordinal += 1;
        self.by_id.insert(id, entity);
        self.by_entity.insert(entity, id);
        id
    }

    /// 按编号查找本分片实体。
    pub fn entity(&self, id: NeuronId) -> Option<Entity> {
        self.by_id.get(&id).copied()
    }

    /// 按实体查找编号。
    pub fn id(&self, entity: Entity) -> Option<NeuronId> {
        self.by_entity.get(&entity).copied()
    }

    /// 已登记神经元数。
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    /// 移除一条登记（分片裁剪时使用）。
    pub fn unregister(&mut self, entity: Entity) -> Option<NeuronId> {
        let id = self.by_entity.remove(&entity)?;
        self.by_id.remove(&id);
        Some(id)
    }

    /// 遍历全部 `(编号, 实体)`。顺序不保证，调用方需要确定性时应自行排序。
    pub fn iter(&self) -> impl Iterator<Item = (NeuronId, Entity)> + '_ {
        self.by_id.iter().map(|(id, entity)| (*id, *entity))
    }
}

/// 全局胶质清除率。
///
/// 单机时它就是全部胶质细胞清除率的均值；分布式时必须由协调器统一给出。
/// 若各分片各算各的，均值只会覆盖本分片，递质衰减速率随之分叉，几十个 tick
/// 后两边的多巴胺浓度就会差出可见的量——而这是个「看起来毫无问题」的偏差。
///
/// 它之所以能当常量：`Glial::clearance` 建网后不再变化。
#[derive(Resource, Debug, Clone, Copy)]
pub struct GlialClearance(pub f32);

impl Default for GlialClearance {
    fn default() -> Self {
        // 与 `spawn_neuron` 里的 `Glial { clearance: 0.001 }` 保持一致。
        Self(0.001)
    }
}

/// 全局神经递质浓度。
#[derive(Resource, Debug, Clone)]
pub struct Neurochemicals {
    /// 多巴胺。
    pub dopamine: f32,
    /// 血清素。
    pub serotonin: f32,
    /// GABA。
    pub gaba: f32,
    /// 谷氨酸。
    pub glutamate: f32,
}

impl Default for Neurochemicals {
    fn default() -> Self {
        Self {
            dopamine: 0.2,
            serotonin: 0.2,
            gaba: 0.5,
            glutamate: 0.5,
        }
    }
}

/// 一条已排队的脉冲。
///
/// `charge` 保留符号：兴奋性为正，抑制性为负（由递质方向系数决定）。但抑制性
/// 输入的**作用方式**不是把 `charge` 直接加到膜电位上——那样强抑制会把电位推到
/// 很深的负值，神经元进入长时间死区，网络只是从两态变成三态，并没有获得归一化。
/// 因此递送时按 `inhibitory` 标记改走电导公式，见 `systems::deliver_spikes`。
#[derive(Debug, Clone)]
pub struct PendingSpike {
    /// 突触后神经元。
    pub target: Entity,
    /// 到达时注入的电荷（兴奋性，mV）或电导强度（抑制性，mV）。
    pub charge: f32,
    /// 是否为抑制性（GABA 能）输入。
    pub inhibitory: bool,
    /// 到达时间（s）。
    pub arrive_at: f32,
}

impl PendingSpike {
    /// 以电荷符号推断兴奋/抑制，构造一条待投递脉冲。
    pub fn new(target: Entity, charge: f32, arrive_at: f32) -> Self {
        Self {
            target,
            charge,
            inhibitory: charge < 0.0,
            arrive_at,
        }
    }

    /// 构造一条明确指定方向的脉冲。
    pub const fn with_kind(target: Entity, charge: f32, inhibitory: bool, arrive_at: f32) -> Self {
        Self {
            target,
            charge,
            inhibitory,
            arrive_at,
        }
    }
}

/// 本 tick 产生的一条跨片待发脉冲。
///
/// 与 [`PendingSpike`] 的区别不只是目标类型：`Emission` 还要带 `pre` 与 `index`，
/// 好让协调器把各分片的脉冲重排成一条**全局规范序**。投递是按目标把电荷累加到
/// 膜电位上的浮点加法，加法的先后会影响最低位，所以顺序必须可复现，而不能
/// 依赖网络到达顺序或 Bevy 的遍历顺序。
#[derive(Debug, Clone)]
pub struct Emission {
    /// 突触前神经元的全局编号。
    pub pre: NeuronId,
    /// 该突触在突触前神经元出站列表中的下标。
    pub index: u32,
    /// 突触后目标。
    pub target: Target,
    /// 到达时注入的电荷或电导强度。
    pub charge: f32,
    /// 是否为抑制性输入。
    pub inhibitory: bool,
    /// 到达时间（s）。
    pub arrive_at: f32,
}

/// 跨分片脉冲的投递路径。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpikeRouting {
    /// 单机：脉冲直接进本地队列，按规范序投递。
    #[default]
    Direct,
    /// 分布式：脉冲先进 `outbound`，由协调器统一排序后再送回。
    Sequenced,
}

/// 按传导延迟排队的脉冲缓冲。
#[derive(Resource, Debug, Default)]
pub struct SpikeQueue {
    /// 尚未投递的脉冲。
    pub pending: Vec<PendingSpike>,
    /// 本 tick 待送交协调器定序的脉冲。
    pub outbound: Vec<Emission>,
    /// 投递路径。
    pub routing: SpikeRouting,
    /// 规范序排序用的复用缓冲，避免每 tick 重新分配。
    pub scratch: Vec<Emission>,
}

impl SpikeQueue {
    /// 清空全部队列（复位快速状态时使用）。
    pub fn clear(&mut self) {
        self.pending.clear();
        self.outbound.clear();
        self.scratch.clear();
    }
}

/// 远端神经元的放电史，供跨分片 STDP 读取。
///
/// 只保留与本地 `Activity` 同样的最近 16 条，理由相同：STDP 窗口是毫秒级，
/// 更久的历史不会被任何一条突触引用到，留着只是白占内存。
#[derive(Resource, Debug, Default)]
pub struct RemoteActivity {
    recent: HashMap<NeuronId, Vec<f32>>,
}

impl RemoteActivity {
    /// 上限与 `Activity` 保持一致。
    pub const HISTORY: usize = 16;

    /// 记录一次远端发放。
    pub fn record(&mut self, id: NeuronId, time: f32) {
        let history = self.recent.entry(id).or_default();
        history.push(time);
        if history.len() > Self::HISTORY {
            history.remove(0);
        }
    }

    /// 最近一次发放时间。
    pub fn last_spike(&self, id: NeuronId) -> Option<f32> {
        self.recent.get(&id).and_then(|h| h.last().copied())
    }

    /// 不晚于 `time` 的最晚发放时间。
    pub fn latest_at_or_before(&self, id: NeuronId, time: f32) -> Option<f32> {
        self.recent
            .get(&id)?
            .iter()
            .rev()
            .copied()
            .find(|spike| *spike <= time)
    }

    /// 严格早于 `time` 的最晚发放时间。
    pub fn latest_before(&self, id: NeuronId, time: f32) -> Option<f32> {
        self.recent
            .get(&id)?
            .iter()
            .rev()
            .copied()
            .find(|spike| *spike < time)
    }

    /// 是否记录过该神经元。
    pub fn contains(&self, id: NeuronId) -> bool {
        self.recent.contains_key(&id)
    }

    /// 清空全部记录。
    pub fn clear(&mut self) {
        self.recent.clear();
    }
}

/// 外部刺激。
#[derive(Debug, Clone)]
pub struct Stimulus {
    /// 刺激模态。
    pub modality: Modality,
    /// 刺激包含的特征。
    pub features: Vec<Feature>,
    /// 刺激强度。
    pub intensity: f32,
}

impl Stimulus {
    /// 构造一个单位强度刺激。
    pub fn new(modality: Modality, features: &[Feature]) -> Self {
        Self {
            modality,
            features: features.to_vec(),
            intensity: 1.0,
        }
    }
}

/// 待注入的外部刺激队列。
#[derive(Resource, Debug, Default)]
pub struct StimulusQueue {
    /// 尚未注入的刺激。
    pub pending: Vec<Stimulus>,
}

/// 仿真参数。
#[derive(Resource, Debug, Clone)]
pub struct SimConfig {
    /// 固定步长（s）。
    pub dt: f32,
    /// 膜时间常数（s）。每 tick 向静息电位泄漏 `dt / tau_membrane`。
    pub tau_membrane: f32,
    /// 不应期（s）。
    pub refractory: f32,
    /// 单位电荷（mV）。
    pub spike_charge: f32,
    /// 脑干起搏器单次注入的电荷（mV），需足以跨过阈值。
    pub pacemaker_charge: f32,
    /// 强度为 1.0 时感觉神经元每 tick 获得的电流（mV/tick）。
    pub drive_gain: f32,
    /// 刺激驱动的持续时间（s）。
    pub drive_duration: f32,
    /// GABA 反转电位（mV）。抑制性输入把膜电位拉向此值，而非无界相减。
    pub e_rev_inhibitory: f32,
    /// 抑制性电荷到电导的换算系数：`g = |charge| * gaba_gain`。
    pub gaba_gain: f32,
    /// 单次抑制允许的最大电导比例（0..1），防止数值爆炸。
    pub gaba_gain_max: f32,
    /// 权重下界。
    pub weight_min: f32,
    /// 权重上界。
    pub weight_max: f32,
    /// STDP 增强幅度。
    pub stdp_a_plus: f32,
    /// STDP 压抑幅度。
    pub stdp_a_minus: f32,
    /// STDP 时间窗（s）。
    pub stdp_tau: f32,
    /// STDP 迹的最长回溯倍数（以 `stdp_tau` 为单位）。
    pub stdp_history: f32,
    /// BOLD 代理迹时间常数。
    pub trace_tau: f32,
    /// 稳态目标激活率。
    pub homeostasis_target: f32,
    /// 稳态调整速率。
    pub homeostasis_rate: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dt: 0.001,
            tau_membrane: 0.02,
            refractory: 0.005,
            spike_charge: 9.0,
            pacemaker_charge: 18.0,
            drive_gain: 3.6,
            drive_duration: 0.02,
            e_rev_inhibitory: -78.0,
            gaba_gain: 0.08,
            gaba_gain_max: 0.85,
            weight_min: -2.0,
            weight_max: 2.0,
            stdp_a_plus: 0.02,
            stdp_a_minus: 0.015,
            stdp_tau: 0.05,
            stdp_history: 5.0,
            trace_tau: 0.02,
            homeostasis_target: 0.1,
            homeostasis_rate: 0.001,
        }
    }
}

impl SimConfig {
    /// 给定膜时间常数下每 tick 的泄漏比例。
    pub fn leak_ratio_for(&self, tau: f32) -> f32 {
        if tau <= f32::EPSILON {
            return 1.0;
        }
        (self.dt / tau).clamp(0.0, 1.0)
    }

    /// 锥体细胞默认时间常数下的泄漏比例。
    pub fn leak_ratio(&self) -> f32 {
        self.leak_ratio_for(self.tau_membrane)
    }

    /// 把抑制性突触的电荷换算成电导比例，并限幅。
    pub fn inhibitory_conductance(&self, charge: f32) -> f32 {
        (charge.abs() * self.gaba_gain).clamp(0.0, self.gaba_gain_max)
    }
}

/// 实验统计指标。
#[derive(Resource, Debug, Clone, Copy, Default)]
pub struct Metrics {
    /// 累计发放次数。
    pub total_spikes: u64,
    /// 累计投递脉冲数。
    pub delivered: u64,
    /// 累计损毁神经元数。
    pub lesions: u64,
}

/// 确定性伪随机数发生器。
#[derive(Resource, Debug, Clone)]
pub struct SimRng {
    state: u64,
}

impl SimRng {
    /// 以给定种子创建发生器。
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// 返回 [0, 1) 区间的下一个数。
    pub fn next_f32(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 11) as f32 / (1_u64 << 53) as f32
    }

    /// 返回 [min, max) 区间的下一个数。
    pub fn range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}
