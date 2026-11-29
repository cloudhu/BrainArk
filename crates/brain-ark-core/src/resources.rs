//! 全局仿真资源：时钟、递质环境、脉冲队列与实验指标。

use bevy_ecs::{entity::Entity, resource::Resource};

use crate::components::{Feature, Modality};

/// 仿真时钟。
#[derive(Resource, Debug, Clone, Default)]
pub struct BrainClock {
    /// 当前 tick。
    pub tick: u64,
    /// 当前仿真时间（s）。
    pub time: f32,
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

/// 按传导延迟排队的脉冲缓冲。
#[derive(Resource, Debug, Default)]
pub struct SpikeQueue {
    /// 尚未投递的脉冲。
    pub pending: Vec<PendingSpike>,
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
