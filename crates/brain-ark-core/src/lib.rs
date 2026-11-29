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

pub use brain::{
    AUDITORY_FEATURES, BrainConfig, BrainHandles, LANGUAGE_FEATURES, ShardMap, build_brain,
    build_shard,
};
pub use components::{
    Activity, CorticalArea, Destroyed, Drive, FacePatchId, Feature, FeatureTuning, Glial,
    InterneuronKind, Kind, Membrane, Modality, Neuron, NeuronId, Pacemaker, Plasticity,
    PlasticityRule, Region, SensoryInput, Spatial, Synapse, Synapses, TAU_PV, TAU_PYRAMIDAL,
    TAU_SST, Target, Transmitter,
};
pub use resources::{
    BrainClock, Emission, GlialClearance, IdRegistry, Metrics, Neurochemicals, PendingSpike,
    RemoteActivity, SimConfig, SimRng, SpikeQueue, SpikeRouting, Stimulus, StimulusQueue,
};
pub use systems::lesion_region;

/// 固定步长仿真的调度标签。
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BrainSchedule;

/// 分片驱动的前半段：同步点之前的系统。
///
/// 分布式时必须把这一步单独跑，因为在 `integrate_and_fire` 之后、`apply_plasticity`
/// 之前要做一次全片同步：跨片 STDP 需要读到对端**本 tick** 的放电时间。若把整个
/// 链条一次跑完再同步，对端放电要等到下一 tick 才可见，跨片突触的学习会晚一拍，
/// 权重轨迹随之与单机分叉。
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShardHeadSchedule;

/// 分片驱动的后半段：同步点之后的系统。
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShardTailSchedule;

/// 注册资源与仿真调度链的 Bevy 插件。
pub struct BrainPlugin;

impl Plugin for BrainPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<BrainClock>()
            .init_resource::<Neurochemicals>()
            .init_resource::<SimConfig>()
            .init_resource::<Metrics>()
            .init_resource::<SpikeQueue>()
            .init_resource::<StimulusQueue>()
            .init_resource::<IdRegistry>()
            .init_resource::<RemoteActivity>()
            .init_resource::<GlialClearance>();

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

        // 前后两段与完整链共用同一批系统函数，顺序由 `tests` 里的名单校验守着。
        let mut head = Schedule::new(ShardHeadSchedule);
        head.add_systems(
            (
                systems::tick_clock,
                systems::sense_stimuli,
                systems::region_dynamics,
                systems::deliver_spikes,
                systems::integrate_and_fire,
            )
                .chain(),
        );
        let mut tail = Schedule::new(ShardTailSchedule);
        tail.add_systems(
            (
                systems::apply_plasticity,
                systems::homeostasis,
                systems::update_traces,
            )
                .chain(),
        );
        app.add_schedule(head).add_schedule(tail);
    }
}
