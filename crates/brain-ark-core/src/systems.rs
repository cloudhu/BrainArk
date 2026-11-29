//! `FixedUpdate` 链条中的生理过程系统。

use bevy_ecs::{entity::Entity, prelude::*, world::World};

use crate::components::{
    Activity, Destroyed, Drive, FeatureTuning, Kind, Membrane, Modality, NeuronId, Pacemaker,
    Plasticity, PlasticityRule, Region, SensoryInput, Synapses, Target,
};
use crate::resources::{
    BrainClock, Emission, GlialClearance, Metrics, Neurochemicals, PendingSpike, RemoteActivity,
    SimConfig, SpikeQueue, SpikeRouting, StimulusQueue,
};

/// 推进仿真时钟。
pub fn tick_clock(mut clock: ResMut<BrainClock>, cfg: Res<SimConfig>) {
    clock.tick += 1;
    clock.time = clock.tick as f32 * cfg.dt;
}

/// 把外部刺激转成感觉神经元上的持续去极化电流。
///
/// 强度调制的是感受器电流而非单次电荷，因此下游发放率随强度连续变化，
/// 不会退化成「是否跨过阈值」的二值判决。
pub fn sense_stimuli(
    mut stimuli: ResMut<StimulusQueue>,
    mut neurons: Query<
        (&Modality, &FeatureTuning, &mut Drive),
        (With<SensoryInput>, Without<Destroyed>),
    >,
    clock: Res<BrainClock>,
    cfg: Res<SimConfig>,
) {
    let batch = std::mem::take(&mut stimuli.pending);
    for stimulus in batch {
        for (modality, tuning, mut drive) in neurons.iter_mut() {
            if *modality == stimulus.modality && stimulus.features.contains(&tuning.preferred) {
                drive.current = stimulus.intensity * tuning.gain * cfg.drive_gain;
                drive.until = clock.time + cfg.drive_duration;
            }
        }
    }
}

/// 膜电位积分、阈值发放与不应期。
///
/// 发放产生的脉冲先收集成 [`Emission`] 并按 `(突触前编号, 突触下标)` 排序，
/// 再决定是直接投递还是交给协调器。排序这一步不是洁癖：投递是对膜电位做浮点
/// 加法，加法顺序不同、最低位就不同，而「同种子可复现」正是全部实验对照的前提。
/// 若沿用 Bevy 的遍历顺序，顺序会随实体所属的 archetype 变化——加一个新组件就
/// 可能重排，分布式下更无从对齐。
pub fn integrate_and_fire(
    mut neurons: Query<
        (
            &NeuronId,
            &mut Membrane,
            &mut Activity,
            Option<Mut<Plasticity>>,
            Option<&Synapses>,
            Option<&mut Drive>,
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
    // 复用上一 tick 的缓冲区，避免每 tick 重新分配。
    let mut emissions = std::mem::take(&mut spikes.scratch);
    emissions.clear();

    for (id, mut membrane, mut activity, plasticity, synapses, drive) in neurons.iter_mut() {
        membrane.refractory_left = (membrane.refractory_left - cfg.dt).max(0.0);
        if membrane.refractory_left > 0.0 {
            membrane.potential = membrane.resting;
            continue;
        }

        let current = match drive {
            Some(mut drive) => {
                if clock.time > drive.until {
                    drive.current = 0.0;
                }
                drive.active_current(clock.time)
            }
            None => 0.0,
        };
        membrane.potential += current;
        let leak = cfg.leak_ratio_for(membrane.tau);
        membrane.potential += (membrane.resting - membrane.potential) * leak;

        if membrane.potential < membrane.threshold {
            continue;
        }

        activity.record(clock.time);
        metrics.total_spikes += 1;
        if let Some(mut state) = plasticity {
            state.last_spike_time = clock.time;
        }
        if let Some(synapses) = synapses {
            for (index, synapse) in synapses.outgoing.iter().enumerate() {
                let charge =
                    synapse.weight * synapse.transmitter.scale() * cfg.spike_charge * modulation;
                emissions.push(Emission {
                    pre: *id,
                    index: index as u32,
                    target: synapse.target,
                    charge,
                    inhibitory: charge < 0.0,
                    arrive_at: clock.time + synapse.delay,
                });
            }
        }
        membrane.potential = membrane.resting;
        membrane.refractory_left = membrane.refractory;
    }

    emissions.sort_unstable_by_key(|spike| (spike.pre, spike.index));

    if spikes.routing == SpikeRouting::Direct {
        for emission in &emissions {
            match emission.target.local() {
                Some(entity) => spikes.pending.push(PendingSpike::with_kind(
                    entity,
                    emission.charge,
                    emission.inhibitory,
                    emission.arrive_at,
                )),
                // 单机模式下不该出现远端目标：出现了说明用分片建网却按单机驱动，
                // 静默丢弃会让结果缺一块而看不出原因，故在调试构建里直接断言。
                None => debug_assert!(false, "单机路由遇到跨分片目标 {:?}", emission.target),
            }
        }
    } else {
        spikes.outbound.append(&mut emissions);
    }
    spikes.scratch = emissions;
}

/// 按传导延迟投递脉冲到突触后膜。
///
/// 兴奋性输入直接抬高膜电位；抑制性输入则**按电导**作用，把膜电位拉向 GABA
/// 反转电位。两者的区别是本质性的：
///
/// - 负电流叠加会让强抑制把电位推到 −100 mV 以下，此后需要几十个 tick 才能
///   爬回阈值，网络多出一个「死态」；
/// - 电导形式下抑制电流随膜电位自动减弱（`E_Cl - V` 逼近 0），电位不会低于
///   反转电位，抑制强度只压缩响应幅度、不改变工作点，这才是分裂式归一化。
pub fn deliver_spikes(
    mut spikes: ResMut<SpikeQueue>,
    clock: Res<BrainClock>,
    cfg: Res<SimConfig>,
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
            if spike.inhibitory {
                let conductance = cfg.inhibitory_conductance(spike.charge);
                membrane.potential += (cfg.e_rev_inhibitory - membrane.potential) * conductance;
            } else {
                membrane.potential += spike.charge;
            }
            metrics.delivered += 1;
        }
    }
    spikes.pending = deferred;
}

/// STDP / 赫布权重更新。
///
/// 每个突触记录已结算过的突触前/后脉冲时间，同一脉冲对只学习一次。
/// 权重使用乘性软边界（`1 - w/w_max`），因此不会在若干 tick 内被推到硬边界并
/// 让整张网络退化成等权矩阵。
pub fn apply_plasticity(
    mut senders: Query<(&mut Synapses, &Activity, Option<&Plasticity>)>,
    receivers: Query<&Activity>,
    remote: Res<RemoteActivity>,
    cfg: Res<SimConfig>,
) {
    let span = cfg.stdp_tau * cfg.stdp_history;

    for (mut synapses, pre, plasticity) in senders.iter_mut() {
        let Some(state) = plasticity else {
            continue;
        };
        if state.rule == PlasticityRule::Static {
            continue;
        }
        let gain = state.eligibility.max(0.0);
        let is_hebb = state.rule == PlasticityRule::Hebb;
        let pre_last = pre.last_spike();

        for synapse in &mut synapses.outgoing {
            // 突触后可能在别的分片：那边只回传放电时间戳，不搬整个 `Activity`。
            // STDP 只用到「最近一次」与「严格早于某时刻的最近一次」，两者都只依赖
            // 时间戳，因此回传时间与持有完整组件在数值上等价。
            let post_last = match synapse.target {
                Target::Local(entity) => match receivers.get(entity) {
                    Ok(post) => post.last_spike(),
                    Err(_) => continue,
                },
                Target::Remote(id) => remote.last_spike(id),
            };

            // LTP：每个突触后脉冲结算一次，突触前取不晚于它的最近脉冲。
            if post_last != synapse.settled_post {
                synapse.settled_post = post_last;
                if let Some(t_post) = post_last
                    && let Some(t_pre) = pre.latest_at_or_before(t_post)
                {
                    let delta = t_post - t_pre;
                    if delta <= span {
                        let trace = (-delta / cfg.stdp_tau).exp();
                        let headroom = (1.0 - synapse.weight / cfg.weight_max).max(0.0);
                        let dw = cfg.stdp_a_plus * trace * headroom * gain;
                        synapse.weight =
                            (synapse.weight + dw).clamp(cfg.weight_min, cfg.weight_max);
                    }
                }
            }

            // LTD：每个突触前脉冲结算一次，突触后取严格早于它的最近脉冲。
            // 与 LTP 使用不同的触发脉冲，同一时刻共同发放不会被重复计账。
            if is_hebb || pre_last == synapse.settled_pre {
                continue;
            }
            synapse.settled_pre = pre_last;
            let Some(t_pre) = pre_last else {
                continue;
            };
            let post_before = match synapse.target {
                Target::Local(entity) => receivers
                    .get(entity)
                    .ok()
                    .and_then(|post| post.latest_before(t_pre)),
                Target::Remote(id) => remote.latest_before(id, t_pre),
            };
            let Some(t_post) = post_before else {
                continue;
            };
            let delta = t_pre - t_post;
            if delta > span {
                continue;
            }
            let trace = (-delta / cfg.stdp_tau).exp();
            let headroom = (1.0 - synapse.weight / cfg.weight_min).max(0.0);
            let dw = cfg.stdp_a_minus * trace * headroom * gain;
            synapse.weight = (synapse.weight - dw).clamp(cfg.weight_min, cfg.weight_max);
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
            spikes.pending.push(PendingSpike::with_kind(
                entity,
                cfg.pacemaker_charge,
                false,
                clock.time,
            ));
        }
    }
}

/// 胶质清除与激活率稳态。
///
/// 稳态只作用于锥体细胞。中间神经元的兴奋性稳态可塑性走另一套机制（依赖
/// 突触后放电率的 iSTDP），把它一起拉进「按平均激活率调整静息电位」的循环里，
/// 会让 PV 细胞的阈值实际漂移，抑制强度随之不受控。
pub fn homeostasis(
    mut neurons: Query<(&mut Membrane, &Activity, &Kind), Without<Destroyed>>,
    mut neuro: ResMut<Neurochemicals>,
    clearance: Res<GlialClearance>,
    cfg: Res<SimConfig>,
) {
    // 清除率取全局常量而非现场统计本分片的胶质细胞：分片后均值只会覆盖本片，
    // 递质衰减速率随之分叉，几十个 tick 后两边浓度就差了可见的量，
    // 而这种偏差不会触发任何断言，只表现为「分布式结果略有不同」。
    let clearance = clearance.0;
    neuro.dopamine *= 1.0 - clearance;
    neuro.serotonin *= 1.0 - clearance;
    neuro.gaba *= 1.0 - clearance;
    neuro.glutamate *= 1.0 - clearance;

    for (mut membrane, activity, kind) in neurons.iter_mut() {
        if *kind != Kind::Excitatory {
            continue;
        }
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
