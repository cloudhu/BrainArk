//! `FixedUpdate` 链条中的生理过程系统。

use bevy_ecs::{entity::Entity, prelude::*, world::World};

use crate::components::{
    Activity, Destroyed, FeatureTuning, Glial, Membrane, Modality, Pacemaker, Plasticity,
    PlasticityRule, Region, SensoryInput, Synapses,
};
use crate::resources::{
    BrainClock, Metrics, Neurochemicals, PendingSpike, SimConfig, SpikeQueue, StimulusQueue,
};

/// 推进仿真时钟。
pub fn tick_clock(mut clock: ResMut<BrainClock>, cfg: Res<SimConfig>) {
    clock.tick += 1;
    clock.time = clock.tick as f32 * cfg.dt;
}

/// 把外部刺激转成感觉神经元的脉冲。
pub fn sense_stimuli(
    mut stimuli: ResMut<StimulusQueue>,
    mut spikes: ResMut<SpikeQueue>,
    clock: Res<BrainClock>,
    cfg: Res<SimConfig>,
    neurons: Query<(Entity, &Modality, &FeatureTuning), (With<SensoryInput>, Without<Destroyed>)>,
) {
    let batch = std::mem::take(&mut stimuli.pending);
    for stimulus in batch {
        for (entity, modality, tuning) in neurons.iter() {
            if *modality == stimulus.modality && stimulus.features.contains(&tuning.preferred) {
                spikes.pending.push(PendingSpike {
                    target: entity,
                    charge: stimulus.intensity * tuning.gain * cfg.spike_charge,
                    arrive_at: clock.time,
                });
            }
        }
    }
}

/// 膜电位积分、阈值发放与不应期。
pub fn integrate_and_fire(
    mut neurons: Query<
        (
            &mut Membrane,
            &mut Activity,
            Option<Mut<Plasticity>>,
            Option<&Synapses>,
        ),
        Without<Destroyed>,
    >,
    mut spikes: ResMut<SpikeQueue>,
    clock: Res<BrainClock>,
    cfg: Res<SimConfig>,
    neuro: Res<Neurochemicals>,
    mut metrics: ResMut<Metrics>,
) {
    let modulation = 1.0 + neuro.dopamine;
    for (mut membrane, mut activity, plasticity, synapses) in neurons.iter_mut() {
        if membrane.potential < membrane.threshold || membrane.refractory_left > 0.0 {
            membrane.potential += (membrane.resting - membrane.potential) * cfg.leak;
            membrane.refractory_left = (membrane.refractory_left - cfg.dt).max(0.0);
            continue;
        }

        activity.record(clock.time);
        metrics.total_spikes += 1;
        if let Some(mut state) = plasticity {
            state.last_spike_time = clock.time;
        }
        if let Some(synapses) = synapses {
            for synapse in &synapses.outgoing {
                spikes.pending.push(PendingSpike {
                    target: synapse.target,
                    charge: synapse.weight
                        * synapse.transmitter.scale()
                        * cfg.spike_charge
                        * modulation,
                    arrive_at: clock.time + synapse.delay,
                });
            }
        }
        membrane.potential = membrane.resting;
        membrane.refractory_left = cfg.refractory;
    }
}

/// 按传导延迟投递脉冲到突触后膜。
pub fn deliver_spikes(
    mut spikes: ResMut<SpikeQueue>,
    clock: Res<BrainClock>,
    mut neurons: Query<&mut Membrane, Without<Destroyed>>,
    mut metrics: ResMut<Metrics>,
) {
    let batch = std::mem::take(&mut spikes.pending);
    let mut deferred = Vec::with_capacity(batch.len());
    for spike in batch {
        if spike.arrive_at > clock.time {
            deferred.push(spike);
            continue;
        }
        if let Ok(mut membrane) = neurons.get_mut(spike.target) {
            membrane.potential += spike.charge;
            metrics.delivered += 1;
        }
    }
    spikes.pending = deferred;
}

/// STDP / 赫布权重更新。
pub fn apply_plasticity(
    mut senders: Query<(&mut Synapses, &Activity, Option<Mut<Plasticity>>)>,
    receivers: Query<&Activity>,
    cfg: Res<SimConfig>,
) {
    for (mut synapses, pre, plasticity) in senders.iter_mut() {
        let Some(mut state) = plasticity else {
            continue;
        };
        if state.rule == PlasticityRule::Static {
            continue;
        }
        let Some(last_pre) = pre.last_spike() else {
            continue;
        };
        let eligibility = state.eligibility.max(0.1);
        state.eligibility *= 0.999;

        for synapse in &mut synapses.outgoing {
            let Ok(post) = receivers.get(synapse.target) else {
                continue;
            };
            let Some(last_post) = post.last_spike() else {
                continue;
            };
            let delta = last_post - last_pre;
            if delta.abs() > cfg.stdp_tau {
                continue;
            }
            let dw = if state.rule == PlasticityRule::Hebb {
                cfg.stdp_a_plus * (-delta.abs() / cfg.stdp_tau).exp()
            } else if delta >= 0.0 {
                cfg.stdp_a_plus * (-delta / cfg.stdp_tau).exp()
            } else {
                -cfg.stdp_a_minus * (delta / cfg.stdp_tau).exp()
            };
            synapse.weight =
                (synapse.weight + dw * eligibility).clamp(cfg.weight_min, cfg.weight_max);
        }
    }
}

/// 脑干起搏与全局稳态调节。
pub fn region_dynamics(
    pacemakers: Query<(Entity, &Pacemaker), Without<Destroyed>>,
    mut spikes: ResMut<SpikeQueue>,
    clock: Res<BrainClock>,
    cfg: Res<SimConfig>,
) {
    for (entity, pacemaker) in pacemakers.iter() {
        let period_ticks = (pacemaker.period / cfg.dt).max(1.0) as u64;
        if clock.tick.is_multiple_of(period_ticks) {
            spikes.pending.push(PendingSpike {
                target: entity,
                charge: cfg.spike_charge,
                arrive_at: clock.time,
            });
        }
    }
}

/// 胶质清除与激活率稳态。
pub fn homeostasis(
    mut neurons: Query<(&mut Membrane, &Activity), Without<Destroyed>>,
    mut neuro: ResMut<Neurochemicals>,
    glia: Query<&Glial>,
    cfg: Res<SimConfig>,
) {
    let glia_count = glia.iter().count().max(1) as f32;
    let clearance = glia.iter().map(|g| g.clearance).sum::<f32>() / glia_count;
    neuro.dopamine *= 1.0 - clearance;
    neuro.serotonin *= 1.0 - clearance;
    neuro.gaba *= 1.0 - clearance;
    neuro.glutamate *= 1.0 - clearance;

    for (mut membrane, activity) in neurons.iter_mut() {
        let error = activity.trace - cfg.homeostasis_target;
        membrane.resting = (membrane.resting - error * cfg.homeostasis_rate).clamp(-90.0, -40.0);
    }
}

/// 更新 BOLD 代理迹。
pub fn update_traces(
    mut neurons: Query<&mut Activity>,
    clock: Res<BrainClock>,
    cfg: Res<SimConfig>,
) {
    for mut activity in neurons.iter_mut() {
        let fired = activity
            .last_spike()
            .is_some_and(|time| clock.time - time <= cfg.dt);
        let target = f32::from(fired);
        activity.trace += (target - activity.trace) * (cfg.dt / cfg.trace_tau);
    }
}

/// 损毁匹配给定脑区的全部神经元，返回损毁数量。
pub fn lesion_region(world: &mut World, matches: impl Fn(&Region) -> bool) -> usize {
    let targets: Vec<Entity> = {
        let mut query = world.query::<(Entity, &Region)>();
        query
            .iter(world)
            .filter(|(_, region)| matches(region))
            .map(|(entity, _)| entity)
            .collect()
    };
    for entity in &targets {
        world.entity_mut(*entity).insert(Destroyed);
    }
    targets.len()
}
