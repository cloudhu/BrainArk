//! 脑区构建器：生成神经元实体并建立层级突触连接。

use std::collections::HashMap;

use bevy_ecs::{entity::Entity, world::World};

use crate::components::{
    Activity, CorticalArea, CorticalLayer, Drive, FacePatchId, Feature, FeatureTuning, Glial,
    InterneuronKind, Kind, Membrane, Modality, Neuron, Pacemaker, Plasticity, PlasticityRule,
    Region, SensoryInput, Spatial, Synapse, Synapses, TAU_PV, TAU_SST, Transmitter,
};
use crate::resources::SimRng;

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
            seed: 42,
        }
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
    let mut entity = world.spawn((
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
        entity.insert(SensoryInput);
    }
    entity.id()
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
fn connect_lateral(
    world: &mut World,
    from: &[Entity],
    to: &[Entity],
    weight: f32,
    transmitter: Transmitter,
    delay: f32,
    rng: &mut SimRng,
) {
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
        if let Some(mut synapses) = world.get_mut::<Synapses>(source) {
            for target in targets {
                synapses.outgoing.push(Synapse::new(
                    target,
                    weight * rng.range(0.9, 1.1),
                    delay,
                    transmitter,
                ));
            }
        }
    }
}

fn connect(
    world: &mut World,
    from: &[Entity],
    to: &[Entity],
    weight: f32,
    transmitter: Transmitter,
    delay: f32,
    rng: &mut SimRng,
) {
    for &source in from {
        let Some(mut synapses) = world.get_mut::<Synapses>(source) else {
            continue;
        };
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
    }
}

/// 仅连接偏好同一特征的神经元。
///
/// 全连接会把各特征通路的响应平均成一个标量，身份信息随之消失；
/// 按调谐配对后，每条特征通路独立传递，下游才读得出「哪种特征更强」。
fn connect_tuned(
    world: &mut World,
    from: &[Entity],
    to: &[Entity],
    weight: f32,
    transmitter: Transmitter,
    delay: f32,
    rng: &mut SimRng,
) {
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
        if let Some(mut synapses) = world.get_mut::<Synapses>(source) {
            for target in targets {
                synapses.outgoing.push(Synapse::new(
                    target,
                    weight * rng.range(0.9, 1.1),
                    delay,
                    transmitter,
                ));
            }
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
    let mut sensory: HashMap<Feature, Entity> = HashMap::new();
    for (index, (modality, feature)) in sensory_specs.iter().enumerate() {
        let entity = spawn_neuron(
            world,
            Region::Thalamus,
            *modality,
            *feature,
            Kind::Excitatory,
            Spatial {
                x: -0.8,
                y: -0.4 + index as f32 * 0.05,
                z: 0.0,
            },
            true,
        );
        sensory.insert(*feature, entity);
    }

    let vision_sensory: Vec<Entity> = sensory_specs
        .iter()
        .filter(|(modality, _)| *modality == Modality::Vision)
        .filter_map(|(_, feature)| sensory.get(feature).copied())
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
    );
    connect(
        world,
        &handles.v1,
        &handles.v2,
        0.5,
        Transmitter::Glutamate,
        0.001,
        &mut rng,
    );
    connect(
        world,
        &handles.v1,
        &handles.face_patches[&FacePatchId::Pl],
        0.15,
        Transmitter::Glutamate,
        0.002,
        &mut rng,
    );

    for id in FacePatchId::all() {
        let neurons = &handles.face_patches[&id];
        if id == FacePatchId::Pl {
            for &neuron in neurons {
                let preferred = world
                    .get::<FeatureTuning>(neuron)
                    .map_or(Feature::GenericObject, |tuning| tuning.preferred);
                if let Some(&source) = sensory.get(&preferred) {
                    connect(
                        world,
                        &[source],
                        &[neuron],
                        0.9,
                        Transmitter::Glutamate,
                        0.001,
                        &mut rng,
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
        );
        connect(
            world,
            &handles.v1_interneurons,
            &handles.v1,
            PV_POOL_FEEDBACK,
            Transmitter::Gaba,
            0.001,
            &mut rng,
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
            );
            connect(
                world,
                &pv,
                &excitatory,
                PV_POOL_FEEDBACK,
                Transmitter::Gaba,
                0.001,
                &mut rng,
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
            );
            connect_lateral(
                world,
                &sst,
                &excitatory,
                SST_LATERAL_FEEDBACK,
                Transmitter::Gaba,
                0.001,
                &mut rng,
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
            );
        }
    }

    // ---- 听觉与语言通路的连接 ----
    if config.auditory > 0 {
        for feature in AUDITORY_FEATURES {
            let Some(&source) = sensory.get(&feature) else {
                continue;
            };
            connect_tuned(
                world,
                &[source],
                &handles.a1,
                AUDITION_FEEDFORWARD,
                Transmitter::Glutamate,
                0.001,
                &mut rng,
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
            );
            connect(
                world,
                &handles.a1_interneurons,
                &handles.a1,
                PV_POOL_FEEDBACK,
                Transmitter::Gaba,
                0.001,
                &mut rng,
            );
        }
    }

    if config.language > 0 {
        for feature in LANGUAGE_FEATURES {
            let Some(&source) = sensory.get(&feature) else {
                continue;
            };
            connect_tuned(
                world,
                &[source],
                &handles.wernicke,
                LANGUAGE_FEEDFORWARD,
                Transmitter::Glutamate,
                0.001,
                &mut rng,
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
            );
            connect(
                world,
                &handles.language_interneurons,
                &handles.wernicke,
                PV_POOL_FEEDBACK,
                Transmitter::Gaba,
                0.001,
                &mut rng,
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
        );
    }

    handles
}
