//! 脑舟仿真核心：基于 Bevy ECS 的无头人脑神经网络模拟。
//!
//! 一个 [`bevy_ecs::entity::Entity`] 对应一个神经元；组件描述膜电位、权重、
//! 递质与脑区；系统按固定步长链式执行生理过程。

pub mod brain;
pub mod components;
pub mod observe;
pub mod resources;
pub mod systems;

use bevy_app::{App, Plugin};
use bevy_ecs::schedule::{IntoScheduleConfigs, Schedule, ScheduleLabel};

pub use brain::{AUDITORY_FEATURES, BrainConfig, BrainHandles, LANGUAGE_FEATURES, build_brain};
pub use components::{
    Activity, CorticalArea, Destroyed, Drive, FacePatchId, Feature, FeatureTuning, Glial,
    InterneuronKind, Kind, Membrane, Modality, Neuron, Pacemaker, Plasticity, PlasticityRule,
    Region, SensoryInput, Spatial, Synapse, Synapses, TAU_PV, TAU_PYRAMIDAL, TAU_SST, Transmitter,
};
pub use resources::{
    BrainClock, Metrics, Neurochemicals, PendingSpike, SimConfig, SimRng, SpikeQueue, Stimulus,
    StimulusQueue,
};
pub use systems::lesion_region;

/// 固定步长仿真的调度标签。
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BrainSchedule;

/// 注册资源与仿真调度链的 Bevy 插件。
pub struct BrainPlugin;

impl Plugin for BrainPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<BrainClock>()
            .init_resource::<Neurochemicals>()
            .init_resource::<SimConfig>()
            .init_resource::<Metrics>()
            .init_resource::<SpikeQueue>()
            .init_resource::<StimulusQueue>();

        let mut schedule = Schedule::new(BrainSchedule);
        schedule.add_systems(
            (
                systems::tick_clock,
                systems::sense_stimuli,
                systems::region_dynamics,
                systems::deliver_spikes,
                systems::integrate_and_fire,
                systems::apply_plasticity,
                systems::homeostasis,
                systems::update_traces,
            )
                .chain(),
        );
        app.add_schedule(schedule);
    }
}
