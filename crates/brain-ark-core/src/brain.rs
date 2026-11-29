//! 脑区构建器：生成神经元实体并建立层级突触连接。

use std::collections::{HashMap, HashSet};

use bevy_ecs::{entity::Entity, prelude::With, world::World};

use crate::components::{
    Activity, CorticalArea, CorticalLayer, Drive, FacePatchId, Feature, FeatureTuning, Glial,
    InterneuronKind, Kind, Membrane, Modality, Neuron, NeuronId, Pacemaker, Plasticity,
    PlasticityRule, Region, SensoryInput, Spatial, Synapse, Synapses, TAU_PV, TAU_SST, Target,
    Transmitter,
};
use crate::resources::{GlialClearance, IdRegistry, SimRng};

/// 每个面孔斑块内 PV 归一化池的细胞数。
const PV_PER_PATCH: usize = 2;

/// A2 每个频带的神经元数。A2 做整合而非初级的频率分辨，故比 A1 少。
const A2_PER_BAND: usize = 2;

/// 听觉特征，按低频 → 高频 → 音色 → 节奏排列。
///
/// 顺序即 A1 的频率拓扑顺序：三档音高相邻排列，音色与节奏排在其后。
/// 界面与实验都按这个顺序读激活，因此顺序本身是公开契约。
pub const AUDITORY_FEATURES: [Feature; 5] = [
    Feature::PitchLow,
    Feature::PitchMid,
    Feature::PitchHigh,
    Feature::Timbre,
    Feature::Rhythm,
];

/// 语言特征，按词形 → 语义 → 句法排列。
pub const LANGUAGE_FEATURES: [Feature; 3] =
    [Feature::Lexical, Feature::Semantic, Feature::Syntactic];

/// 丘脑听觉中继 → A1 的权重。
const AUDITION_FEEDFORWARD: f32 = 0.9;
/// A1 → A2 的权重。
const A1_TO_A2: f32 = 1.6;
/// 丘脑语言中继 → 韦尼克区的权重。
const LANGUAGE_FEEDFORWARD: f32 = 0.9;
/// A2 → 韦尼克区：语音唤起词汇。跨特征汇聚，权重低于同构通路。
const A2_TO_WERNICKE: f32 = 0.35;
/// 韦尼克区 → 布洛卡区。
const WERNICKE_TO_BROCA: f32 = 1.6;

/// PV 池接收兴奋输出的权重。
const PV_POOL_FEEDFORWARD: f32 = 0.9;
/// PV 池回馈抑制的权重。
const PV_POOL_FEEDBACK: f32 = 1.1;
/// SST 接收本通道兴奋的权重。需足以让单个突触事件触发发放，否则抑制永不启动。
const SST_LATERAL_FEEDFORWARD: f32 = 1.8;
/// SST 抑制其他通道的权重。
const SST_LATERAL_FEEDBACK: f32 = 0.9;
/// PV 细胞之间的互抑权重。
const PV_MUTUAL: f32 = 0.5;
/// PV 抑制 SST 的权重：局部活动强时优先做局部归一化。
const PV_TO_SST: f32 = 0.6;

/// 构建脑网络时的规模配置。
#[derive(Debug, Clone)]
pub struct BrainConfig {
    /// 脑干起搏神经元数量。
    pub brainstem: usize,
    /// 小脑神经元数量。
    pub cerebellum: usize,
    /// V1/V2 皮层神经元数量。
    pub cortical: usize,
    /// 每个面孔斑块的神经元数量。
    pub face_patch: usize,
    /// 听觉皮层 A1 每个频带的神经元数量；`0` 表示不构建听觉通路。
    ///
    /// 设为 0 是为了让只关心视觉的实验（如身份比对）不必为不使用的脑区付出
    /// 仿真开销——每个实例都要跑数百个 tick，神经元数直接决定耗时。
    pub auditory: usize,
    /// 语言区（韦尼克/布洛卡）每个特征通道的神经元数量；`0` 表示不构建语言通路。
    pub language: usize,
    /// 海马神经元数量。
    pub hippocampus: usize,
    /// 杏仁核神经元数量。
    pub amygdala: usize,
    /// 是否生成抑制性中间神经元（PV / SST）。
    ///
    /// 该开关用于消融对照：同一网络去掉中间神经元后，增益控制与特征对比
    /// 应当同时消失。没有对照就只是「加了个部件」，无法判断它是否起作用。
    pub interneurons: bool,
    /// 每个 (模态, 特征) 的丘脑中继细胞数。
    ///
    /// 这是全脑的**信息入口宽度**，也是扩容能不能变成表征能力的关键。此前的
    /// 放大只加皮层细胞，而入口恒定 16 个中继细胞：16 维的输入摊给上千个皮层
    /// 细胞，它们只能互为副本——实测 `scale=1000` 时 V1 有 3002 个细胞全在发放，
    /// 却只有 2 种发放时间序列。
    ///
    /// 加宽入口后，每个皮层细胞从更大的源群体里抽到不同子集，同样的输入才能
    /// 分化出不同响应。**必须配合 [`Self::fanin`]**：入口一宽，每目标入度会随
    /// 规模暴涨，驱动强度失控。
    pub sensory: usize,
    /// 每个神经元最多接多少个上游；`0` 表示不限制（投影内全连接）。
    ///
    /// 与 [`Self::fanout`] 的区别是根本性的：扇出限制的是「一个细胞影响多少
    /// 下游」，扇入限制的是「一个细胞读多少上游」。只有后者能同时做到两件事：
    ///
    /// - 让每目标的入度与规模无关，驱动强度因此稳定（全连接时 V1→Pl 的入度
    ///   会从 `scale=1` 的 3 涨到 `scale=100` 的 300，每条 0.15，合计 45 mV，
    ///   远超 15 mV 的阈值差——那不是「更大的脑」，是饱和的脑）；
    /// - 让每个目标抽到**不同**的上游子集。源越多，两个目标抽到同一组的概率
    ///   越低，调谐相同的细胞也会分化出不同响应。
    ///
    /// 汇聚投影（目标远少于源，如两个 PV 归一化细胞要读全体兴奋细胞）不受此限：
    /// 判据见 [`fanin_applies`]。两者同时设置时 `fanin` 生效。
    pub fanin: usize,
    /// 每个神经元的出突触上限；`0` 表示不限制（投影内全连接）。
    ///
    /// 默认不限制，是为了让既有实验与分布式对拍逐位不变——拓扑一变，先前所有
    /// 基线都作废。扩容时才打开。
    ///
    /// 之所以必须存在这个旋钮：全连接下每个神经元的出突触数随投影规模线性增长
    /// （`--scale 100` 时平均已达 89 条），而每 tick 的积分与可塑性都要逐条走一遍，
    /// 于是耗时随神经元数**平方**增长。此时放大 `--scale` 买到的是「更密的脑」
    /// 而不是「更大的脑」，而真实皮层的连接概率恰恰随规模下降。
    ///
    /// 抽样只用建网 RNG 并按固定遍历顺序消耗，因此单片、分片、任何进程都得到
    /// 同一张拓扑；这一点是分布式逐位对拍的前提。
    pub fanout: usize,
    /// 确定性随机种子。
    pub seed: u64,
}

impl Default for BrainConfig {
    fn default() -> Self {
        Self {
            brainstem: 4,
            cerebellum: 6,
            cortical: 3,
            face_patch: 4,
            auditory: 3,
            language: 3,
            hippocampus: 4,
            amygdala: 3,
            interneurons: true,
            sensory: 1,
            fanin: 0,
            fanout: 0,
            seed: 42,
        }
    }
}

impl BrainConfig {
    /// 按倍数放大默认规模。
    ///
    /// 容量测试要的是「同一套结构、更多神经元」，所以按倍数放大而不是另立一套
    /// 参数：任何一档规模都只由一个整数决定，单机与分片才能确保在同一配置上比较。
    ///
    /// 抑制性中间神经元**不随之放大**（PV/SST 是固定数量的归一化池）。这是刻意的：
    /// 放大后每个池要抑制的兴奋细胞变多，若同时放大池，抑制强度占比不变，
    /// 就测不出「容量变大会不会压不住兴奋」这个真实问题。
    ///
    /// # 放大同时也在加密度
    ///
    /// 建网用的投影几乎都在目标群体内全连接，所以放大 `factor` 倍时突触数约按
    /// `factor²` 增长、平均出突触数按 `factor` 增长。实测：`scale=1` 每神经元
    /// 4.0 条出突触，`scale=100` 已到 89.2 条。若只是想「更多神经元」，必须配上
    /// [`Self::with_fanout`] 把每神经元的出突触数压住，否则测到的是「网络变密
    /// 之后会不会过载」，而不是「更多神经元能不能承担更多表征」。
    #[must_use]
    pub fn scaled(scale: usize) -> Self {
        let factor = scale.max(1);
        let base = Self::default();
        Self {
            brainstem: base.brainstem * factor,
            cerebellum: base.cerebellum * factor,
            cortical: base.cortical * factor,
            face_patch: base.face_patch * factor,
            auditory: base.auditory * factor,
            language: base.language * factor,
            hippocampus: base.hippocampus * factor,
            amygdala: base.amygdala * factor,
            sensory: factor,
            ..base
        }
    }

    /// 换种子。
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// 设出突触上限；`0` 表示不限制。
    #[must_use]
    pub fn with_fanout(mut self, fanout: usize) -> Self {
        self.fanout = fanout;
        self
    }

    /// 设入突触上限；`0` 表示不限制。
    #[must_use]
    pub fn with_fanin(mut self, fanin: usize) -> Self {
        self.fanin = fanin;
        self
    }

    /// 设感觉通道宽度（每个 (模态, 特征) 的中继细胞数）。
    ///
    /// 用于消融对照：把它设成 1 而其余放大不变，就是「只加皮层、不加宽入口」，
    /// 此时规模涨多少倍、V1 都只有两种模式——这是本项目最重要的一条对照。
    #[must_use]
    pub fn with_sensory(mut self, sensory: usize) -> Self {
        self.sensory = sensory.max(1);
        self
    }

    /// 建网时传给各条连线调用的预算。
    fn wiring_budget(&self) -> Budget {
        Budget {
            fanin: self.fanin,
            fanout: self.fanout,
        }
    }

    /// 某个脑区在这份配置下会建成多少个神经元。
    ///
    /// 与 [`build_brain`] 是两条独立实现，靠测试对齐（`tests/shard.rs` 里逐档比对
    /// 总数）。刻意不共用代码：若让建网反过来依赖这个函数，它就成了唯一真相，
    /// 一旦算错，建出来的脑也是错的——而现在错了只会让分区不均衡，不会改模型。
    #[must_use]
    pub fn region_size(&self, region: &Region) -> usize {
        let pools = if self.interneurons { PV_PER_PATCH } else { 0 };
        match region {
            Region::Brainstem => self.brainstem,
            Region::Cerebellum => self.cerebellum,
            Region::Thalamus => {
                // 视觉 6 条特征通道 + 触觉/嗅觉各 1，听觉与语言按配置加入。
                // 每条通道有 `sensory` 个中继细胞——这是全脑信息入口的宽度。
                let mut channels = 6 + 2;
                if self.auditory > 0 {
                    channels += AUDITORY_FEATURES.len();
                }
                if self.language > 0 {
                    channels += LANGUAGE_FEATURES.len();
                }
                channels * self.sensory.max(1)
            }
            Region::Cortex(area) => match area {
                CorticalArea::V1 => self.cortical + pools,
                CorticalArea::V2 => self.cortical,
                CorticalArea::A1 => {
                    if self.auditory > 0 {
                        self.auditory * AUDITORY_FEATURES.len() + pools
                    } else {
                        0
                    }
                }
                CorticalArea::A2 => {
                    if self.auditory > 0 {
                        A2_PER_BAND * AUDITORY_FEATURES.len()
                    } else {
                        0
                    }
                }
                CorticalArea::Wernicke => {
                    if self.language > 0 {
                        self.language * LANGUAGE_FEATURES.len() + pools
                    } else {
                        0
                    }
                }
                CorticalArea::Broca => {
                    if self.language > 0 {
                        self.language * LANGUAGE_FEATURES.len()
                    } else {
                        0
                    }
                }
                // 这些区尚未建网（见 README 的接线现状），计入会凭空造出负载。
                CorticalArea::Readout
                | CorticalArea::V4
                | CorticalArea::It
                | CorticalArea::Motor => 0,
            },
            // 每个斑块：兴奋细胞 + PV 池 + 按特征各一个 SST。
            Region::FacePatch(_) => {
                self.face_patch
                    + if self.interneurons {
                        PV_PER_PATCH + 4
                    } else {
                        0
                    }
            }
            Region::Hippocampus => self.hippocampus,
            Region::Amygdala => self.amygdala,
        }
    }

    /// 整颗脑的神经元数。
    #[must_use]
    pub fn neuron_total(&self) -> usize {
        Region::all()
            .iter()
            .map(|region| self.region_size(region))
            .sum()
    }

    /// 规模与种子的指纹。
    ///
    /// 分布式部署里最容易发生的静默故障，是某个分片漏改了一个参数：拓扑不同却
    /// 协议相容，跑完全程不报错，结果只是「和单机差一点」。让各分片上报这个指纹，
    /// 协调器就能在握手阶段把它变成一条明确的拒绝。
    #[must_use]
    pub fn digest(&self) -> u64 {
        // FNV-1a：不需要抗碰撞，只需要便宜、稳定、跨进程一致。
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |value: u64| {
            for byte in value.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for count in [
            self.brainstem,
            self.cerebellum,
            self.cortical,
            self.face_patch,
            self.auditory,
            self.language,
            self.hippocampus,
            self.amygdala,
        ] {
            mix(count as u64);
        }
        mix(u64::from(self.interneurons));
        mix(self.sensory as u64);
        mix(self.fanin as u64);
        mix(self.fanout as u64);
        mix(self.seed);
        hash
    }
}

/// 构建结果中的关键实体集合，供实验与断言使用。
#[derive(Debug, Default)]
pub struct BrainHandles {
    /// V1 神经元。
    pub v1: Vec<Entity>,
    /// V1 的抑制性中间神经元。
    pub v1_interneurons: Vec<Entity>,
    /// V2 神经元。
    pub v2: Vec<Entity>,
    /// 各面孔斑块的兴奋性神经元。
    pub face_patches: HashMap<FacePatchId, Vec<Entity>>,
    /// 各面孔斑块的抑制性中间神经元（PV 在前，SST 在后）。
    pub face_interneurons: HashMap<FacePatchId, Vec<Entity>>,
    /// 初级听觉皮层神经元，按 [`AUDITORY_FEATURES`] 的频带顺序分组。
    pub a1: Vec<Entity>,
    /// A1 的 PV 归一化池。
    pub a1_interneurons: Vec<Entity>,
    /// 次级听觉皮层神经元，分组顺序同 A1。
    pub a2: Vec<Entity>,
    /// 韦尼克区神经元，按 [`LANGUAGE_FEATURES`] 顺序分组。
    pub wernicke: Vec<Entity>,
    /// 布洛卡区神经元，分组顺序同韦尼克区。
    pub broca: Vec<Entity>,
    /// 语言区的 PV 归一化池。
    pub language_interneurons: Vec<Entity>,
    /// 脑干起搏神经元。
    pub brainstem: Vec<Entity>,
    /// 小脑神经元。
    pub cerebellum: Vec<Entity>,
}

fn spawn_neuron(
    world: &mut World,
    region: Region,
    modality: Modality,
    feature: Feature,
    kind: Kind,
    at: Spatial,
    sensory: bool,
) -> Entity {
    let region_for_id = region.clone();
    // 先把这个实体的句柄用完再登记：登记要可变借用世界，而句柄本身也持有世界，
    // 两者不能同时存在。
    let entity_id = {
        let mut spawned = world.spawn((
            Neuron,
            region,
            modality,
            FeatureTuning {
                preferred: feature,
                gain: 1.0,
            },
            kind,
            Membrane::new(-70.0, -55.0),
            Activity::default(),
            Synapses::default(),
            Plasticity {
                rule: PlasticityRule::Stdp,
                eligibility: 1.0,
                last_spike_time: 0.0,
            },
            Glial { clearance: 0.001 },
            Drive::default(),
            at,
        ));
        if sensory {
            spawned.insert(SensoryInput);
        }
        spawned.id()
    };

    // 编号由脑区槽位与该区构造序号拼成，与整体构造顺序无关。
    // 这样即使将来只构造部分脑区，同一批神经元的编号也不会变。
    let id = world
        .resource_mut::<IdRegistry>()
        .register(entity_id, region_for_id);
    world.entity_mut(entity_id).insert(id);
    entity_id
}

/// 生成一个抑制性中间神经元。
///
/// 三个参数必须与锥体细胞分开，否则中间神经元只是「递质为 GABA 的锥体细胞」：
///
/// - **更短的膜时间常数**：PV 为 8 ms，锥体为 20 ms。快积分使它跟踪输入的包络
///   而非峰值，抑制才能随兴奋总量连续缩放。
/// - **更高的阈值**（−52 / −54 mV）：需要多路兴奋汇聚才发放，避免单个突触事件
///   就触发抑制，把信号在源头抹平。
/// - **更短的不应期**（2 ms）：不设上限地允许高频发放，抑制才能跟上强输入。
fn spawn_interneuron(
    world: &mut World,
    region: Region,
    modality: Modality,
    feature: Feature,
    subtype: InterneuronKind,
    at: Spatial,
) -> Entity {
    let (tau, threshold, refractory) = match subtype {
        InterneuronKind::Pv => (TAU_PV, -52.0, 0.002),
        InterneuronKind::Sst => (TAU_SST, -54.0, 0.004),
    };
    let entity = spawn_neuron(
        world,
        region,
        modality,
        feature,
        Kind::Inhibitory,
        at,
        false,
    );
    let mut cell = world.entity_mut(entity);
    cell.insert(subtype);
    // 抑制性突触的可塑性规则与谷氨酸能 STDP 不同（iSTDP 依赖突触后放电率），
    // 本模型未实现，故置为静态。宁可不动，也不要用错误规则改写抑制强度。
    cell.insert(Plasticity {
        rule: PlasticityRule::Static,
        eligibility: 1.0,
        last_spike_time: 0.0,
    });
    if let Some(mut membrane) = cell.get_mut::<Membrane>() {
        membrane.tau = tau;
        membrane.threshold = threshold;
        membrane.refractory = refractory;
    }
    entity
}

/// 只连接偏好**不同**特征的神经元，用于侧抑制。
// 这三个函数是建网用的连线 DSL：参数就是一条投射的物理属性（源、目标、权重、
// 递质、延迟、抽样上限）。打包成结构体只是把这些名字搬到另一个地方写，22 个
// 调用点反而更难读；等出现第四类投射参数时再拆。
#[allow(clippy::too_many_arguments)]
fn connect_lateral(
    world: &mut World,
    from: &[Entity],
    to: &[Entity],
    weight: f32,
    transmitter: Transmitter,
    delay: f32,
    rng: &mut SimRng,
    budget: Budget,
) {
    // 扇入优先：侧抑制同样该让每个 SST 细胞读不同的源子集。
    if fanin_applies(from.len(), to.len(), budget.fanin) {
        for &target in to {
            let Some(preferred) = world
                .get::<FeatureTuning>(target)
                .map(|tuning| tuning.preferred)
            else {
                continue;
            };
            let candidates: Vec<Entity> = from
                .iter()
                .copied()
                .filter(|source| {
                    *source != target
                        && world
                            .get::<FeatureTuning>(*source)
                            .is_some_and(|tuning| tuning.preferred != preferred)
                })
                .collect();
            if candidates.is_empty() {
                continue;
            }
            for pick in sample_indices(candidates.len(), budget.fanin, rng) {
                let Some(mut synapses) = world.get_mut::<Synapses>(candidates[pick]) else {
                    continue;
                };
                synapses.outgoing.push(Synapse::new(
                    target,
                    weight * rng.range(0.9, 1.1),
                    delay,
                    transmitter,
                ));
            }
        }
        return;
    }
    let fanout = budget.fanout;
    for &source in from {
        let Some(preferred) = world
            .get::<FeatureTuning>(source)
            .map(|tuning| tuning.preferred)
        else {
            continue;
        };
        let targets: Vec<Entity> = to
            .iter()
            .copied()
            .filter(|target| {
                *target != source
                    && world
                        .get::<FeatureTuning>(*target)
                        .is_some_and(|tuning| tuning.preferred != preferred)
            })
            .collect();
        if targets.is_empty() {
            continue;
        }
        let Some(mut synapses) = world.get_mut::<Synapses>(source) else {
            continue;
        };
        if !fanout_applies(from.len(), targets.len(), fanout) {
            for target in targets {
                synapses.outgoing.push(Synapse::new(
                    target,
                    weight * rng.range(0.9, 1.1),
                    delay,
                    transmitter,
                ));
            }
            continue;
        }
        for pick in sample_indices(targets.len(), fanout, rng) {
            synapses.outgoing.push(Synapse::new(
                targets[pick],
                weight * rng.range(0.9, 1.1),
                delay,
                transmitter,
            ));
        }
    }
}

/// 从 `count` 个候选里等概率取 `keep` 个互不重复的下标（部分 Fisher–Yates）。
///
/// 只洗前 `keep` 张牌，因此代价是 `O(keep)` 而不是 `O(count)`——扩容后候选群体
/// 可能有上万个，逐个洗完只为挑出几十个不值得。
///
/// 返回值已排序。排序决定的是随机权重的消耗顺序，不是「抽到了谁」；固定它，
/// 任何分片算出的拓扑（连每条突触的初始权重）都一模一样。
fn sample_indices(count: usize, keep: usize, rng: &mut SimRng) -> Vec<usize> {
    if keep >= count {
        return (0..count).collect();
    }
    let mut pool: Vec<usize> = (0..count).collect();
    for slot in 0..keep {
        // 只在尚未抽取的 [slot, count) 里取，抽过的位置不会被二次抽中。
        let span = count - slot;
        let offset = (rng.next_f32() * span as f32) as usize;
        pool.swap(slot, slot + offset.min(span - 1));
    }
    pool.truncate(keep);
    pool.sort_unstable();
    pool
}

/// 稀疏化后每个目标群体**平均**还应保留的入突触数下限。
///
/// 没有这个下限，抽样会把通路掐断而不是削减冗余。权重在 0.8–1.8 之间、单个
/// 突触抬起膜电位约 1–2 mV，而静息到阈值差 15 mV，需要十来个输入同时到才发放；
/// 若限制后每个目标平均只剩一两条，发放就变成碰运气。实测 `--scale 100
/// --fanout 128` 时丘脑 → V1 恰好卡在「够覆盖但入度不足」，V1 的发放迹掉了一半
/// （0.117 → 0.064），而 `scale=300` 越过边界后自行恢复——非单调的行为比慢更难查。
const MIN_CONVERGENCE: usize = 8;

/// 连线预算：每个目标最多接几个上游、每个源最多投几个下游。
///
/// 两者都为 0 表示不限制。绑成一个结构体，是为了让二十多个调用点少一个参数，
/// 也让「这两个是同一类东西」在签名上看得见。
#[derive(Clone, Copy)]
struct Budget {
    fanin: usize,
    fanout: usize,
}

/// 汇聚投影至少要保留多少倍的扩散余量，才允许按目标侧抽样。
///
/// 一个 PV 归一化细胞要读全体兴奋细胞——它的入度必须等于群体规模，否则
/// 「总活动」这个分母就不对了。所以目标数远少于源数时，投影是汇聚的，
/// 不能按扇入上限抽样。判据取「目标数 × 8 ≥ 源数」。
const MIN_FANIN_SPREAD: usize = 8;

/// 这条投影是否该按**目标侧**抽样。
///
/// 扇入是让规模变成分工的旋钮：每个目标从源群体里抽到不同的子集，调谐相同的
/// 细胞也会长出各自的响应。但只对「源多、目标也不少」的投影成立；汇聚投影
/// （两个 PV 细胞读三千个兴奋细胞、四个 SST 细胞读一个通道）必须全连。
fn fanin_applies(from: usize, to: usize, fanin: usize) -> bool {
    fanin > 0 && from > fanin && to.saturating_mul(MIN_FANIN_SPREAD) >= from
}

/// 这条投影是否该限制扇出。
///
/// 判据不是「目标比上限多就抽样」。丘脑中继只有 6 个细胞、对应皮层有上千个，
/// 源全部连满也只够覆盖一小部分目标；此时限制源扇出等于让大多数皮层细胞
/// 收不到输入——那是把通路掐断，不是稀疏化。
///
/// 所以只有**源多到限制之后目标群体仍有足够入度**时，抽样才是在削减冗余。
/// 达不到，说明这条投影本来就是发散的，其总量只会是 `from × to`，而 `from`
/// 很小，不会成为瓶颈。
fn fanout_applies(from: usize, to: usize, fanout: usize) -> bool {
    fanout > 0 && to > fanout && from.saturating_mul(fanout) >= to.saturating_mul(MIN_CONVERGENCE)
}

#[allow(clippy::too_many_arguments)]
fn connect(
    world: &mut World,
    from: &[Entity],
    to: &[Entity],
    weight: f32,
    transmitter: Transmitter,
    delay: f32,
    rng: &mut SimRng,
    budget: Budget,
) {
    // 扇入优先：它同时决定驱动强度和分工，比扇出更根本。
    if fanin_applies(from.len(), to.len(), budget.fanin) {
        for &target in to {
            let candidates: Vec<Entity> = from
                .iter()
                .copied()
                .filter(|source| *source != target)
                .collect();
            for pick in sample_indices(candidates.len(), budget.fanin, rng) {
                let Some(mut synapses) = world.get_mut::<Synapses>(candidates[pick]) else {
                    continue;
                };
                synapses.outgoing.push(Synapse::new(
                    target,
                    weight * rng.range(0.9, 1.1),
                    delay,
                    transmitter,
                ));
            }
        }
        return;
    }
    let fanout = budget.fanout;
    // 不限扇出时走原路径：连 rng 的消耗次数都与旧实现一致，既有实验的
    // 权重序列逐位不变。
    let limited = fanout_applies(from.len(), to.len(), fanout);
    for &source in from {
        let Some(mut synapses) = world.get_mut::<Synapses>(source) else {
            continue;
        };
        if !limited {
            for &target in to {
                if source == target {
                    continue;
                }
                synapses.outgoing.push(Synapse::new(
                    target,
                    weight * rng.range(0.9, 1.1),
                    delay,
                    transmitter,
                ));
            }
            continue;
        }
        let candidates: Vec<Entity> = to
            .iter()
            .copied()
            .filter(|target| *target != source)
            .collect();
        for pick in sample_indices(candidates.len(), fanout, rng) {
            synapses.outgoing.push(Synapse::new(
                candidates[pick],
                weight * rng.range(0.9, 1.1),
                delay,
                transmitter,
            ));
        }
    }
}

/// 仅连接偏好同一特征的神经元。
///
/// 全连接会把各特征通路的响应平均成一个标量，身份信息随之消失；
/// 按调谐配对后，每条特征通路独立传递，下游才读得出「哪种特征更强」。
#[allow(clippy::too_many_arguments)]
fn connect_tuned(
    world: &mut World,
    from: &[Entity],
    to: &[Entity],
    weight: f32,
    transmitter: Transmitter,
    delay: f32,
    rng: &mut SimRng,
    budget: Budget,
) {
    // 扇入优先。按调谐配对之后再抽：每个目标只读同特征源群体里的一个子集，
    // 同特征的细胞因此不再共享同一组输入。
    if fanin_applies(from.len(), to.len(), budget.fanin) {
        for &target in to {
            let Some(preferred) = world
                .get::<FeatureTuning>(target)
                .map(|tuning| tuning.preferred)
            else {
                continue;
            };
            let candidates: Vec<Entity> = from
                .iter()
                .copied()
                .filter(|source| {
                    world
                        .get::<FeatureTuning>(*source)
                        .is_some_and(|tuning| tuning.preferred == preferred)
                })
                .collect();
            if candidates.is_empty() {
                continue;
            }
            for pick in sample_indices(candidates.len(), budget.fanin, rng) {
                let Some(mut synapses) = world.get_mut::<Synapses>(candidates[pick]) else {
                    continue;
                };
                synapses.outgoing.push(Synapse::new(
                    target,
                    weight * rng.range(0.9, 1.1),
                    delay,
                    transmitter,
                ));
            }
        }
        return;
    }
    let fanout = budget.fanout;
    for &source in from {
        let Some(preferred) = world
            .get::<FeatureTuning>(source)
            .map(|tuning| tuning.preferred)
        else {
            continue;
        };
        let targets: Vec<Entity> = to
            .iter()
            .copied()
            .filter(|target| {
                world
                    .get::<FeatureTuning>(*target)
                    .is_some_and(|tuning| tuning.preferred == preferred)
            })
            .collect();
        if targets.is_empty() {
            continue;
        }
        let Some(mut synapses) = world.get_mut::<Synapses>(source) else {
            continue;
        };
        if !fanout_applies(from.len(), targets.len(), fanout) {
            for target in targets {
                synapses.outgoing.push(Synapse::new(
                    target,
                    weight * rng.range(0.9, 1.1),
                    delay,
                    transmitter,
                ));
            }
            continue;
        }
        for pick in sample_indices(targets.len(), fanout, rng) {
            synapses.outgoing.push(Synapse::new(
                targets[pick],
                weight * rng.range(0.9, 1.1),
                delay,
                transmitter,
            ));
        }
    }
}

fn patch_features(id: FacePatchId) -> [Feature; 4] {
    match id {
        FacePatchId::Ml => [
            Feature::EyePair,
            Feature::Contour,
            Feature::Mouth,
            Feature::Nose,
        ],
        FacePatchId::Pl | FacePatchId::Mf | FacePatchId::Al | FacePatchId::Am => [
            Feature::EyePair,
            Feature::Nose,
            Feature::Mouth,
            Feature::Contour,
        ],
    }
}

/// 在给定世界中构建一个完整的脑网络。
pub fn build_brain(world: &mut World, config: &BrainConfig) -> BrainHandles {
    // 编号表必须与建网同时存在：没有它就分不出稳定身份。
    world.init_resource::<IdRegistry>();
    let mut rng = SimRng::new(config.seed);
    let mut handles = BrainHandles::default();

    // 丘脑中继：每个特征一条门控通道。听觉与语言按配置条件加入——只做视觉
    // 实验的实例不必为未使用的通路付仿真开销。
    let mut sensory_specs: Vec<(Modality, Feature)> = vec![
        (Modality::Vision, Feature::Edge),
        (Modality::Vision, Feature::Orientation),
        (Modality::Vision, Feature::EyePair),
        (Modality::Vision, Feature::Nose),
        (Modality::Vision, Feature::Mouth),
        (Modality::Vision, Feature::Contour),
    ];
    if config.auditory > 0 {
        sensory_specs.extend(
            AUDITORY_FEATURES
                .iter()
                .map(|feature| (Modality::Audition, *feature)),
        );
    }
    if config.language > 0 {
        sensory_specs.extend(
            LANGUAGE_FEATURES
                .iter()
                .map(|feature| (Modality::Language, *feature)),
        );
    }
    sensory_specs.push((Modality::Touch, Feature::Pressure));
    sensory_specs.push((Modality::Olfaction, Feature::Chemical));
    // 每条特征通道有 `sensory` 个中继细胞。宽度为 1 时与旧拓扑完全一致
    // （也不消耗建网 RNG），既有实验的权重序列因此逐位不变。
    let width = config.sensory.max(1);
    let mut sensory: HashMap<Feature, Vec<Entity>> = HashMap::new();
    for (index, (modality, feature)) in sensory_specs.iter().enumerate() {
        let mut cells = Vec::with_capacity(width);
        for slot in 0..width {
            let entity = spawn_neuron(
                world,
                Region::Thalamus,
                *modality,
                *feature,
                Kind::Excitatory,
                Spatial {
                    x: -0.8,
                    y: -0.4 + index as f32 * 0.05,
                    z: slot as f32 * 0.005,
                },
                true,
            );
            if width > 1 {
                // 中继细胞之间的增益差不是装饰：`sense_stimuli` 按调制模态与调谐
                // 匹配驱动，同一条通道的细胞若增益全等，就会在同一 tick 一起发放，
                // 加宽多少倍都只相当于一个细胞。
                //
                // 差异必须够大。±15% 时 600 个中继对同一刺激的输出几乎相同，
                // 下游的「组合」就退化成「求和」——实测 V1 的 302 个细胞只能分出
                // 8 种模式。真实通路里 LGN 细胞本就分快慢、中心-外周、阈值高低，
                // 这里用 ±40% 的增益差做一个粗糙的对应。
                if let Some(mut tuning) = world.get_mut::<FeatureTuning>(entity) {
                    tuning.gain = rng.range(0.6, 1.4);
                }
            }
            cells.push(entity);
        }
        sensory.insert(*feature, cells);
    }

    let vision_sensory: Vec<Entity> = sensory_specs
        .iter()
        .filter(|(modality, _)| *modality == Modality::Vision)
        .filter_map(|(_, feature)| sensory.get(feature))
        .flat_map(|cells| cells.iter().copied())
        .collect();

    for index in 0..config.cortical {
        let feature = if index % 2 == 0 {
            Feature::Edge
        } else {
            Feature::Orientation
        };
        let entity = spawn_neuron(
            world,
            Region::Cortex(CorticalArea::V1),
            Modality::Vision,
            feature,
            Kind::Excitatory,
            Spatial {
                x: -0.4,
                y: -0.2,
                z: 0.1 + index as f32 * 0.05,
            },
            false,
        );
        world.entity_mut(entity).insert(CorticalLayer::L4);
        handles.v1.push(entity);
    }

    if config.interneurons {
        // V1 的归一化池：视觉输入一进来就按总体活动压缩，后续层读到的才是被
        // 归一化过的对比度，而不是原始亮度。
        for index in 0..PV_PER_PATCH {
            handles.v1_interneurons.push(spawn_interneuron(
                world,
                Region::Cortex(CorticalArea::V1),
                Modality::Vision,
                Feature::GenericObject,
                InterneuronKind::Pv,
                Spatial {
                    x: -0.4,
                    y: -0.25,
                    z: 0.1 + index as f32 * 0.06,
                },
            ));
        }
    }

    for index in 0..config.cortical {
        let feature = if index % 2 == 0 {
            Feature::Orientation
        } else {
            Feature::Edge
        };
        handles.v2.push(spawn_neuron(
            world,
            Region::Cortex(CorticalArea::V2),
            Modality::Vision,
            feature,
            Kind::Excitatory,
            Spatial {
                x: -0.2,
                y: -0.1,
                z: 0.1 + index as f32 * 0.05,
            },
            false,
        ));
    }

    for (patch_index, id) in FacePatchId::all().into_iter().enumerate() {
        let features = patch_features(id);
        let mut neurons = Vec::new();
        for index in 0..config.face_patch {
            neurons.push(spawn_neuron(
                world,
                Region::FacePatch(id),
                Modality::Vision,
                features[index % features.len()],
                Kind::Excitatory,
                Spatial {
                    x: 0.1 + patch_index as f32 * 0.15,
                    y: 0.2,
                    z: 0.2 + index as f32 * 0.04,
                },
                false,
            ));
        }
        handles.face_patches.insert(id, neurons);
    }

    if config.interneurons {
        for (patch_index, id) in FacePatchId::all().into_iter().enumerate() {
            let x = 0.1 + patch_index as f32 * 0.15;
            let mut cells = Vec::new();
            // PV 是**归一化池**：不区分特征，接收该斑块全部兴奋输出，再抑制全部。
            // 抑制必须由总活动驱动、并作用于整个群体，才构成分裂式归一化的分母。
            // 若按通道一一对应，PV 只会压抑自己的输入源，得到的仅是等比增益衰减。
            for index in 0..PV_PER_PATCH {
                cells.push(spawn_interneuron(
                    world,
                    Region::FacePatch(id),
                    Modality::Vision,
                    Feature::GenericObject,
                    InterneuronKind::Pv,
                    Spatial {
                        x,
                        y: 0.25,
                        z: 0.2 + index as f32 * 0.06,
                    },
                ));
            }
            // SST 是**侧抑制**：按特征各一个，接收本通道兴奋，抑制其他通道。
            // 它把各通道的响应差拉开，与 PV 的「全体等比缩放」是两件事。
            for (index, feature) in patch_features(id).into_iter().enumerate() {
                cells.push(spawn_interneuron(
                    world,
                    Region::FacePatch(id),
                    Modality::Vision,
                    feature,
                    InterneuronKind::Sst,
                    Spatial {
                        x,
                        y: 0.15,
                        z: 0.2 + index as f32 * 0.04,
                    },
                ));
            }
            handles.face_interneurons.insert(id, cells);
        }
    }

    // ---- 听觉通路：丘脑内侧膝状体 → A1（频率拓扑）→ A2（音色/节奏整合）----
    if config.auditory > 0 {
        for (band, feature) in AUDITORY_FEATURES.iter().enumerate() {
            for index in 0..config.auditory {
                handles.a1.push(spawn_neuron(
                    world,
                    Region::Cortex(CorticalArea::A1),
                    Modality::Audition,
                    *feature,
                    Kind::Excitatory,
                    Spatial {
                        x: -0.5,
                        y: 0.1,
                        z: -0.1 + band as f32 * 0.05 + index as f32 * 0.01,
                    },
                    false,
                ));
            }
        }
        if config.interneurons {
            // A1 的归一化池：声压整体升降不该改变声纹判断，故先按总活动压缩。
            for index in 0..PV_PER_PATCH {
                handles.a1_interneurons.push(spawn_interneuron(
                    world,
                    Region::Cortex(CorticalArea::A1),
                    Modality::Audition,
                    Feature::Tone,
                    InterneuronKind::Pv,
                    Spatial {
                        x: -0.5,
                        y: 0.05,
                        z: -0.1 + index as f32 * 0.06,
                    },
                ));
            }
        }
        for (band, feature) in AUDITORY_FEATURES.iter().enumerate() {
            for index in 0..A2_PER_BAND {
                handles.a2.push(spawn_neuron(
                    world,
                    Region::Cortex(CorticalArea::A2),
                    Modality::Audition,
                    *feature,
                    Kind::Excitatory,
                    Spatial {
                        x: -0.3,
                        y: 0.15,
                        z: -0.1 + band as f32 * 0.05 + index as f32 * 0.01,
                    },
                    false,
                ));
            }
        }
    }

    // ---- 语言通路：丘脑词形中继 → 韦尼克区（理解）→ 布洛卡区（句法/产出）----
    if config.language > 0 {
        for (slot, feature) in LANGUAGE_FEATURES.iter().enumerate() {
            for index in 0..config.language {
                handles.wernicke.push(spawn_neuron(
                    world,
                    Region::Cortex(CorticalArea::Wernicke),
                    Modality::Language,
                    *feature,
                    Kind::Excitatory,
                    Spatial {
                        x: 0.0,
                        y: 0.35,
                        z: -0.1 + slot as f32 * 0.05 + index as f32 * 0.01,
                    },
                    false,
                ));
            }
        }
        if config.interneurons {
            for index in 0..PV_PER_PATCH {
                handles.language_interneurons.push(spawn_interneuron(
                    world,
                    Region::Cortex(CorticalArea::Wernicke),
                    Modality::Language,
                    Feature::Semantic,
                    InterneuronKind::Pv,
                    Spatial {
                        x: 0.0,
                        y: 0.3,
                        z: -0.1 + index as f32 * 0.06,
                    },
                ));
            }
        }
        for (slot, feature) in LANGUAGE_FEATURES.iter().enumerate() {
            for index in 0..config.language {
                handles.broca.push(spawn_neuron(
                    world,
                    Region::Cortex(CorticalArea::Broca),
                    Modality::Language,
                    *feature,
                    Kind::Excitatory,
                    Spatial {
                        x: 0.2,
                        y: 0.4,
                        z: -0.1 + slot as f32 * 0.05 + index as f32 * 0.01,
                    },
                    false,
                ));
            }
        }
    }

    for index in 0..config.brainstem {
        let entity = spawn_neuron(
            world,
            Region::Brainstem,
            Modality::Proprioception,
            Feature::GenericObject,
            Kind::Modulatory,
            Spatial {
                x: 0.0,
                y: -0.6,
                z: -0.3 + index as f32 * 0.05,
            },
            false,
        );
        world.entity_mut(entity).insert(Pacemaker {
            period: 0.1 + index as f32 * 0.01,
        });
        handles.brainstem.push(entity);
    }

    for index in 0..config.cerebellum {
        handles.cerebellum.push(spawn_neuron(
            world,
            Region::Cerebellum,
            Modality::Proprioception,
            Feature::Pressure,
            Kind::Excitatory,
            Spatial {
                x: 0.0,
                y: -0.3,
                z: -0.2 + index as f32 * 0.04,
            },
            true,
        ));
    }

    for index in 0..config.hippocampus {
        spawn_neuron(
            world,
            Region::Hippocampus,
            Modality::Consciousness,
            Feature::GenericObject,
            Kind::Excitatory,
            Spatial {
                x: 0.4,
                y: 0.4,
                z: -0.1 + index as f32 * 0.04,
            },
            false,
        );
    }

    for index in 0..config.amygdala {
        spawn_neuron(
            world,
            Region::Amygdala,
            Modality::Consciousness,
            Feature::Chemical,
            Kind::Modulatory,
            Spatial {
                x: 0.3,
                y: 0.3,
                z: -0.2 + index as f32 * 0.04,
            },
            false,
        );
    }

    connect(
        world,
        &vision_sensory,
        &handles.v1,
        0.8,
        Transmitter::Glutamate,
        0.001,
        &mut rng,
        config.wiring_budget(),
    );
    connect(
        world,
        &handles.v1,
        &handles.v2,
        0.5,
        Transmitter::Glutamate,
        0.001,
        &mut rng,
        config.wiring_budget(),
    );
    connect(
        world,
        &handles.v1,
        &handles.face_patches[&FacePatchId::Pl],
        0.15,
        Transmitter::Glutamate,
        0.002,
        &mut rng,
        config.wiring_budget(),
    );

    for id in FacePatchId::all() {
        let neurons = &handles.face_patches[&id];
        if id == FacePatchId::Pl {
            for &neuron in neurons {
                let preferred = world
                    .get::<FeatureTuning>(neuron)
                    .map_or(Feature::GenericObject, |tuning| tuning.preferred);
                // 每个 Pl 神经元按自己的调谐接一条该特征通道的中继。通道加宽后
                // 从整条通道里随机挑一个——同特征的 Pl 细胞因此接到不同的中继，
                // 而总驱动仍是单条突触的量级，不需要改权重。宽度为 1 时不消耗
                // 建网 RNG，旧拓扑的权重序列保持不变。
                if let Some(sources) = sensory.get(&preferred)
                    && !sources.is_empty()
                {
                    let source = if sources.len() == 1 {
                        sources[0]
                    } else {
                        let pick = (rng.next_f32() * sources.len() as f32) as usize;
                        sources[pick.min(sources.len() - 1)]
                    };
                    connect(
                        world,
                        &[source],
                        &[neuron],
                        0.9,
                        Transmitter::Glutamate,
                        0.001,
                        &mut rng,
                        config.wiring_budget(),
                    );
                }
            }
        }
    }

    for (from, to) in [
        (FacePatchId::Pl, FacePatchId::Ml),
        (FacePatchId::Ml, FacePatchId::Mf),
        (FacePatchId::Mf, FacePatchId::Al),
        (FacePatchId::Al, FacePatchId::Am),
    ] {
        connect_tuned(
            world,
            &handles.face_patches[&from],
            &handles.face_patches[&to],
            1.8,
            Transmitter::Glutamate,
            0.002,
            &mut rng,
            config.wiring_budget(),
        );
    }

    if config.interneurons {
        // V1 归一化池。
        connect(
            world,
            &handles.v1,
            &handles.v1_interneurons,
            PV_POOL_FEEDFORWARD,
            Transmitter::Glutamate,
            0.001,
            &mut rng,
            config.wiring_budget(),
        );
        connect(
            world,
            &handles.v1_interneurons,
            &handles.v1,
            PV_POOL_FEEDBACK,
            Transmitter::Gaba,
            0.001,
            &mut rng,
            config.wiring_budget(),
        );

        for id in FacePatchId::all() {
            let excitatory = handles.face_patches[&id].clone();
            let cells = handles.face_interneurons[&id].clone();
            let pv: Vec<Entity> = cells
                .iter()
                .copied()
                .filter(|entity| {
                    world.get::<InterneuronKind>(*entity) == Some(&InterneuronKind::Pv)
                })
                .collect();
            let sst: Vec<Entity> = cells
                .iter()
                .copied()
                .filter(|entity| {
                    world.get::<InterneuronKind>(*entity) == Some(&InterneuronKind::Sst)
                })
                .collect();

            // 归一化池：全体兴奋 → PV → 全体兴奋。
            // 分母必须是总体活动，作用范围也必须是整个群体；按通道一一对应只会
            // 得到等比衰减，不是归一化。
            connect(
                world,
                &excitatory,
                &pv,
                PV_POOL_FEEDFORWARD,
                Transmitter::Glutamate,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
            connect(
                world,
                &pv,
                &excitatory,
                PV_POOL_FEEDBACK,
                Transmitter::Gaba,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
            // 侧抑制：本通道兴奋 → SST(本通道) → 其他通道。
            // 与归一化池是两种不同的运算：这里拉开通道之间的差，而不是等比缩放。
            connect_tuned(
                world,
                &excitatory,
                &sst,
                SST_LATERAL_FEEDFORWARD,
                Transmitter::Glutamate,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
            connect_lateral(
                world,
                &sst,
                &excitatory,
                SST_LATERAL_FEEDBACK,
                Transmitter::Gaba,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
            // PV 之间互抑，避免归一化池自身饱和而失去对总活动的追踪。
            connect(
                world,
                &pv,
                &pv,
                PV_MUTUAL,
                Transmitter::Gaba,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
            // PV 抑制 SST：局部活动强时优先做局部归一化。
            connect(
                world,
                &pv,
                &sst,
                PV_TO_SST,
                Transmitter::Gaba,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
        }
    }

    // ---- 听觉与语言通路的连接 ----
    if config.auditory > 0 {
        for feature in AUDITORY_FEATURES {
            let Some(sources) = sensory.get(&feature) else {
                continue;
            };
            connect_tuned(
                world,
                sources,
                &handles.a1,
                AUDITION_FEEDFORWARD,
                Transmitter::Glutamate,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
        }
        connect_tuned(
            world,
            &handles.a1,
            &handles.a2,
            A1_TO_A2,
            Transmitter::Glutamate,
            0.001,
            &mut rng,
            config.wiring_budget(),
        );
        if config.interneurons {
            connect(
                world,
                &handles.a1,
                &handles.a1_interneurons,
                PV_POOL_FEEDFORWARD,
                Transmitter::Glutamate,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
            connect(
                world,
                &handles.a1_interneurons,
                &handles.a1,
                PV_POOL_FEEDBACK,
                Transmitter::Gaba,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
        }
    }

    if config.language > 0 {
        for feature in LANGUAGE_FEATURES {
            let Some(sources) = sensory.get(&feature) else {
                continue;
            };
            connect_tuned(
                world,
                sources,
                &handles.wernicke,
                LANGUAGE_FEEDFORWARD,
                Transmitter::Glutamate,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
        }
        connect_tuned(
            world,
            &handles.wernicke,
            &handles.broca,
            WERNICKE_TO_BROCA,
            Transmitter::Glutamate,
            0.002,
            &mut rng,
            config.wiring_budget(),
        );
        if config.interneurons {
            connect(
                world,
                &handles.wernicke,
                &handles.language_interneurons,
                PV_POOL_FEEDFORWARD,
                Transmitter::Glutamate,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
            connect(
                world,
                &handles.language_interneurons,
                &handles.wernicke,
                PV_POOL_FEEDBACK,
                Transmitter::Gaba,
                0.001,
                &mut rng,
                config.wiring_budget(),
            );
        }
    }

    // 语音唤起词汇：A2 的音色与节奏输出汇聚到韦尼克区。
    // 这是跨特征映射（声学 → 语义），故用全连接而非按调谐配对。
    if config.auditory > 0 && config.language > 0 {
        connect(
            world,
            &handles.a2,
            &handles.wernicke,
            A2_TO_WERNICKE,
            Transmitter::Glutamate,
            0.002,
            &mut rng,
            config.wiring_budget(),
        );
    }

    // 全局清除率只取决于胶质细胞的静态参数，建网时定死即可：
    // 递质衰减于是变成纯粹的本地计算，分布式下无需每 tick 交换。
    let clearance = {
        let mut query = world.query::<&Glial>();
        let (sum, count) = query
            .iter(world)
            .fold((0.0_f32, 0_usize), |(sum, count), glia| {
                (sum + glia.clearance, count + 1)
            });
        if count == 0 {
            GlialClearance::default().0
        } else {
            sum / count as f32
        }
    };
    world.insert_resource(GlialClearance(clearance));

    handles
}

// ---------------------------------------------------------------- 分片

/// 分片方案：哪些脑区归哪个终端。
///
/// 分区按**脑区**而非按神经元均匀哈希，是因为脑区内部连接密集、脑区之间投射稀疏。
/// 按脑区切，跨片流量正比于区际投射；按哈希切，任意一条突触都可能跨片，
/// 跨片脉冲会随神经元数平方增长，扩容立刻被网络吃掉。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardMap {
    regions: Vec<Vec<Region>>,
}

impl ShardMap {
    /// 按脑区顺序连续切成 `count` 片。
    ///
    /// 分区顺序经过编排：脑干/小脑/丘脑 → 视觉皮层 → 面孔斑块 → 听觉 → 语言 →
    /// 晚期视觉与运动 → 海马/杏仁核。二分为「感觉与知觉」和「联合与边缘」，
    /// 四分则大致对应四个功能系统，跨片投射都落在少数几条主通路上。
    pub fn contiguous(count: usize) -> Self {
        let count = count.max(1);
        let all = Region::functional_order();
        let total = all.len().max(1);
        let mut regions = vec![Vec::new(); count];
        for (index, region) in all.into_iter().enumerate() {
            // 按比例分配，余数自然落在前几片，避免最后一片独大。
            let shard = index * count / total;
            regions[shard].push(region);
        }
        Self { regions }
    }

    /// 按神经元数均衡划分。
    ///
    /// [`Self::contiguous`] 按脑区的**个数**切，看起来均匀，实际可能相差数倍：
    /// 面孔斑块一个区就有 230 个神经元，而运动区至今是 0。负载不均的分片里，
    /// 最重的那片决定整轮耗时，加机器换不来任何加速。
    ///
    /// 这里按各区的实际神经元数做最长处理时间优先（LPT）分配：先放最大的区，
    /// 每次放进当前最轻的片。LPT 不保证最优，但对这种 18 个区的规模，
    /// 与最优解的差距可以忽略，且结果完全确定。
    #[must_use]
    pub fn balanced(config: &BrainConfig, count: usize) -> Self {
        let count = count.max(1);
        let mut items: Vec<(usize, Region, usize)> = Region::functional_order()
            .into_iter()
            .enumerate()
            .map(|(order, region)| {
                let size = config.region_size(&region);
                (order, region, size)
            })
            .collect();
        // 大区优先；同尺寸按功能序，保证任何进程算出来的分配都一模一样。
        items.sort_by(|left, right| right.2.cmp(&left.2).then(left.0.cmp(&right.0)));

        let mut regions: Vec<Vec<Region>> = vec![Vec::new(); count];
        let mut loads = vec![0_usize; count];
        for (_, region, size) in items {
            let mut target = 0;
            for index in 1..count {
                if (loads[index], index) < (loads[target], target) {
                    target = index;
                }
            }
            loads[target] += size;
            regions[target].push(region);
        }
        Self { regions }
    }

    /// 各分片的神经元数（按配置推算，不必建网）。
    #[must_use]
    pub fn loads(&self, config: &BrainConfig) -> Vec<usize> {
        self.regions
            .iter()
            .map(|regions| {
                regions
                    .iter()
                    .map(|region| config.region_size(region))
                    .sum()
            })
            .collect()
    }

    /// 以显式的脑区归属构造，主要供测试与定制部署使用。
    #[must_use]
    pub fn new(regions: Vec<Vec<Region>>) -> Self {
        Self { regions }
    }

    /// 分片数。
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    /// 是否没有分片。
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// 指定分片负责的脑区。
    pub fn regions(&self, shard: usize) -> &[Region] {
        &self.regions[shard]
    }

    /// 某脑区归属的分片下标。
    pub fn owner_of(&self, region: &Region) -> Option<usize> {
        self.regions
            .iter()
            .position(|shard| shard.iter().any(|candidate| candidate == region))
    }

    /// 按编号里的脑区槽位查归属。
    ///
    /// 协调器用它决定一条脉冲该发给谁。有了它，协调器不必知道任何神经元的
    /// 完整名单，只凭目标编号的高 32 位就能路由——否则每 tick 都要维护一张
    /// 神经元到分片的表，规模一大就成了瓶颈。
    pub fn owner_of_slot(&self, slot: u32) -> Option<usize> {
        self.regions
            .iter()
            .position(|shard| shard.iter().any(|region| region.slot() == slot))
    }
}

/// 在一个分片中构建脑网络。
///
/// 先按同一配置建出整颗脑，再按归属裁剪掉不属于本片的神经元，并把跨片突触改标
/// 为 [`Target::Remote`]。之所以「先建后裁」而不是按需构造，是因为连接是跨脑区
/// 建立的，只造一半就得先把整张拓扑算出来——而拓扑本身与分片方式无关，
/// 共用同一条构建路径才能保证「全部分片 = 单机」逐位相等。
///
/// 代价是启动时每片都要短暂持有整颗脑。这只在神经元数远超单机内存时才成为问题；
/// 到那一步再改成「先出拓扑、后按片实例化」，接口不需要变。
///
/// # Errors
///
/// 分片下标越界，或拓扑中出现了不属于任何分片的脑区时返回错误。
pub fn build_shard(
    world: &mut World,
    config: &BrainConfig,
    map: &ShardMap,
    shard: usize,
) -> Result<BrainHandles, String> {
    if shard >= map.len() {
        return Err(format!("分片下标 {shard} 超出范围（共 {} 片）", map.len()));
    }
    let handles = build_brain(world, config);

    // 1. 本片保留哪些实体。
    let keep: HashSet<Entity> = {
        let mut query = world.query::<(Entity, &Region)>();
        query
            .iter(world)
            .filter(|(_, region)| map.owner_of(region) == Some(shard))
            .map(|(entity, _)| entity)
            .collect()
    };

    // 2. 跨片突触改标。必须在裁剪之前做：裁剪之后实体已不存在，
    //    连「它原来是谁」都查不到了。
    // 编号表先拷出来：下面要可变借用世界里的突触，不能再回头读资源。
    let ids: HashMap<Entity, NeuronId> = world
        .resource::<IdRegistry>()
        .iter()
        .map(|(id, entity)| (entity, id))
        .collect();
    let mut dangling = 0_usize;
    {
        let mut query = world.query_filtered::<&mut Synapses, With<Neuron>>();
        for mut synapses in query.iter_mut(world) {
            for synapse in &mut synapses.outgoing {
                let Target::Local(target) = synapse.target else {
                    continue;
                };
                if keep.contains(&target) {
                    continue;
                }
                match ids.get(&target).copied() {
                    Some(id) => synapse.target = Target::Remote(id),
                    // 拓扑里指向一个没有编号的实体，说明建网漏登记了神经元。
                    // 静默删除会让「分布式结果差一点」变成一个查不出来的谜。
                    None => dangling += 1,
                }
            }
        }
    }
    if dangling > 0 {
        return Err(format!("{dangling} 条突触的目标没有 NeuronId"));
    }

    // 3. 裁掉别的分片，并同步清理编号表。
    //
    // 只按 `NeuronId` 取实体：Bevy 0.20 里每个资源也占一个实体槽位，
    // 若用 `query::<Entity>()` 全量扫，会把资源和调度一起 despawn 掉。
    let dropped: Vec<Entity> = {
        let mut query = world.query::<(Entity, &NeuronId)>();
        query
            .iter(world)
            .filter(|(entity, _)| !keep.contains(entity))
            .map(|(entity, _)| entity)
            .collect()
    };
    for entity in dropped {
        world.resource_mut::<IdRegistry>().unregister(entity);
        world.despawn(entity);
    }

    Ok(retain_handles(handles, &keep))
}

/// 只保留仍存在的句柄。
fn retain_handles(mut handles: BrainHandles, keep: &HashSet<Entity>) -> BrainHandles {
    let alive = |entity: &Entity| keep.contains(entity);
    handles.v1.retain(alive);
    handles.v1_interneurons.retain(alive);
    handles.v2.retain(alive);
    handles.a1.retain(alive);
    handles.a1_interneurons.retain(alive);
    handles.a2.retain(alive);
    handles.wernicke.retain(alive);
    handles.broca.retain(alive);
    handles.language_interneurons.retain(alive);
    handles.brainstem.retain(alive);
    handles.cerebellum.retain(alive);
    for neurons in handles.face_patches.values_mut() {
        neurons.retain(alive);
    }
    for neurons in handles.face_interneurons.values_mut() {
        neurons.retain(alive);
    }
    handles
}
