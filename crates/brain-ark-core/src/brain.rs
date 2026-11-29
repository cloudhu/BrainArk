//! 脑区构建器：生成神经元实体并建立层级突触连接。

use std::collections::HashMap;

use bevy_ecs::{entity::Entity, world::World};

use crate::components::{
    Activity, CorticalArea, CorticalLayer, Drive, FacePatchId, Feature, FeatureTuning, Glial, Kind,
    Membrane, Modality, Neuron, Pacemaker, Plasticity, PlasticityRule, Region, SensoryInput,
    Spatial, Synapse, Synapses, Transmitter,
};
use crate::resources::SimRng;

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
    /// 海马神经元数量。
    pub hippocampus: usize,
    /// 杏仁核神经元数量。
    pub amygdala: usize,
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
            hippocampus: 4,
            amygdala: 3,
            seed: 42,
        }
    }
}

/// 构建结果中的关键实体集合，供实验与断言使用。
#[derive(Debug, Default)]
pub struct BrainHandles {
    /// V1 神经元。
    pub v1: Vec<Entity>,
    /// V2 神经元。
    pub v2: Vec<Entity>,
    /// 各面孔斑块的神经元。
    pub face_patches: HashMap<FacePatchId, Vec<Entity>>,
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

    let sensory_specs: [(Modality, Feature); 9] = [
        (Modality::Vision, Feature::Edge),
        (Modality::Vision, Feature::Orientation),
        (Modality::Vision, Feature::EyePair),
        (Modality::Vision, Feature::Nose),
        (Modality::Vision, Feature::Mouth),
        (Modality::Vision, Feature::Contour),
        (Modality::Audition, Feature::Tone),
        (Modality::Touch, Feature::Pressure),
        (Modality::Olfaction, Feature::Chemical),
    ];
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
        connect(
            world,
            neurons,
            neurons,
            0.4,
            Transmitter::Gaba,
            0.001,
            &mut rng,
        );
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

    handles
}
