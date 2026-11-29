//! 仿真实例的构建与驱动，供各模态共用。
//!
//! 视觉、听觉、语言三个模态与训练流程走的是同一条路径：
//! 新建实例 → 复位快速状态 → 推刺激 → 跑固定 tick → 读嵌入。
//! 把这套流程收在一处，是为了让「同种子受控对比」这个前提对所有模态**一致**，
//! 而不是每个模块各写一份、各自漏掉某一步复位——漏掉复位不会报错，只会让
//! 第二个样本的结果里混入第一个样本的余温，而这类错误只能靠数值异常才发现。

use bevy::app::App;
use bevy::ecs::entity::Entity;
use brain_ark_core::{
    Activity, BrainClock, BrainConfig, BrainHandles, BrainPlugin, BrainSchedule, Drive, Feature,
    Membrane, Metrics, Modality, Neurochemicals, SimConfig, SpikeQueue, Stimulus, StimulusQueue,
    build_brain,
};

/// 一次刺激呈现的默认时长（tick）。
pub const PRESENT_TICKS: u64 = 400;

/// 低于此强度的通道不注入，避免噪声通道参与积分。
const MIN_CHANNEL_STRENGTH: f32 = 0.05;

/// 每多少 tick 重复注入一次刺激。
///
/// 刺激的作用是感受器电流，会随时间衰减（`drive_until` 只覆盖 20 ms），
/// 因此必须周期性重注，而不能只在开头推一次。
const STIMULUS_PERIOD: u64 = 5;

/// 构建实例并生成脑网络。随机种子取自 `config.seed`，不另设参数，
/// 避免「调用方传了一个 seed、配置文件里又是另一个」这种静默分歧。
pub fn new_brain(config: BrainConfig) -> (App, BrainHandles) {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    let handles = build_brain(app.world_mut(), &config);
    (app, handles)
}

/// 复位快速状态（膜电位、活动史、驱动、递质），保留突触权重。
///
/// 若不复位，第二个样本总是发生在第一个样本之后的网络状态里，序效应会压过
/// 样本本身的差异——实测过：同一个人先后呈现两次，嵌入距离反而大于不同人。
pub fn reset_fast_state(app: &mut App) {
    {
        let mut query = app
            .world_mut()
            .query::<(&mut Membrane, &mut Activity, &mut Drive)>();
        for (mut membrane, mut activity, mut drive) in query.iter_mut(app.world_mut()) {
            membrane.potential = membrane.resting;
            membrane.refractory_left = 0.0;
            activity.recent_spikes.clear();
            activity.trace = 0.0;
            activity.spike_count = 0;
            activity.first_spike_time = None;
            drive.current = 0.0;
            drive.until = 0.0;
        }
    }
    app.world_mut().resource_mut::<SpikeQueue>().pending.clear();
    app.world_mut()
        .resource_mut::<StimulusQueue>()
        .pending
        .clear();
    *app.world_mut().resource_mut::<Neurochemicals>() = Neurochemicals::default();
}

/// 把一组通道强度推入刺激队列。
pub fn push_stimuli(app: &mut App, modality: Modality, channels: &[(Feature, f32)]) {
    for &(feature, strength) in channels {
        if strength > MIN_CHANNEL_STRENGTH {
            app.world_mut()
                .resource_mut::<StimulusQueue>()
                .pending
                .push(Stimulus {
                    modality,
                    features: vec![feature],
                    intensity: strength,
                });
        }
    }
}

/// 推进 `ticks` 个仿真步。
pub fn advance(app: &mut App, ticks: u64) {
    for _ in 0..ticks {
        app.world_mut().run_schedule(BrainSchedule);
    }
}

/// 呈现一组通道：周期性重注刺激并推进仿真。
pub fn present_channels(
    app: &mut App,
    modality: Modality,
    channels: &[(Feature, f32)],
    ticks: u64,
) {
    for tick in 0..ticks {
        if tick % STIMULUS_PERIOD == 0 {
            push_stimuli(app, modality, channels);
        }
        app.world_mut().run_schedule(BrainSchedule);
    }
}

/// 呈现前的发放计数快照。
///
/// 取快照而不是只看 `first_spike_time`，是因为后者只在首个脉冲时写入，
/// 之后再呈现同一实体不会更新——增量必须自己算。
pub fn snapshot_counts(app: &App, entities: &[Entity]) -> Vec<u64> {
    let world = app.world();
    entities
        .iter()
        .map(|entity| {
            world
                .get::<Activity>(*entity)
                .map_or(0, |activity| activity.spike_count)
        })
        .collect()
}

/// 当前仿真 tick。
pub fn current_tick(app: &App) -> u64 {
    app.world().resource::<BrainClock>().tick
}

/// 当前累计发放数。
pub fn total_spikes(app: &App) -> u64 {
    app.world().resource::<Metrics>().total_spikes
}

/// 呈现后的嵌入：先各神经元的发放增量，再各神经元的首次发放潜伏期。
///
/// 两段都必需：发放数反映稳态率，潜伏期是强度的连续函数，量化噪声远小于
/// 计数。只取其一要么丢掉强度信息，要么把差异量化成整数台阶。
pub fn embedding_since(
    app: &App,
    entities: &[Entity],
    baseline: &[u64],
    start_tick: u64,
    ticks: u64,
) -> Vec<f32> {
    let dt = app.world().resource::<SimConfig>().dt;
    let world = app.world();
    let mut embedding = Vec::with_capacity(entities.len() * 2);
    for (entity, before) in entities.iter().zip(baseline) {
        let after = world
            .get::<Activity>(*entity)
            .map_or(*before, |activity| activity.spike_count);
        embedding.push(after.saturating_sub(*before) as f32);
    }
    for (entity, before) in entities.iter().zip(baseline) {
        let latency = world
            .get::<Activity>(*entity)
            .filter(|activity| activity.spike_count > *before)
            .and_then(|activity| activity.first_spike_time)
            .map_or(ticks as f32 / 10.0, |time| {
                (time / dt - start_tick as f32) / 10.0
            });
        embedding.push(latency);
    }
    embedding
}

/// 平均绝对距离。
pub fn mean_abs_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return f32::MAX;
    }
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
}

/// 把距离映射到 `0..=1` 的相似度，`d = 0` 时为 1。
pub fn similarity_from_distance(distance: f32, scale: f32) -> f32 {
    1.0 / (1.0 + distance / scale)
}

/// 归一化为单位向量；零向量保持不变。
pub fn normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for value in vector.iter_mut() {
            *value /= norm;
        }
    }
}
