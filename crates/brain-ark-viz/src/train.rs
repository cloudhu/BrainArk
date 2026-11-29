//! 多 epoch 的 STDP 训练驱动与学习曲线。
//!
//! 训练不是「换个算法」，而是让同一个网络反复经历刺激，由突触可塑性自行改变
//! 权重。为此必须守住三条：
//!
//! 1. **必须有监督信号**。纯 Hebbian 的 STDP 只会让共激活的通路一起增强；
//!    实测把 24 个词反复呈现 3 轮，准确率从 0.333 掉到 0.292，权重净下降（LTD），
//!    因为没有任何东西告诉网络「哪些词该归为一类」。所以要有一层读出神经元，
//!    训练时给正确类别注入标签，STDP 才能建立「表征 → 类别」的映射。
//! 2. **评估时冻结可塑性**。否则评估本身就在训练，曲线单调上升只能说明
//!    「测试集被记住了」，说明不了任何泛化能力。
//! 3. **基线必须来自同一个网络**。epoch 0 在训练之前测，之后每个 epoch 用同一
//!    批权重的前提就是第 2 条。

use bevy::app::App;
use bevy::ecs::entity::Entity;
use brain_ark_core::{
    Activity, BrainClock, BrainConfig, BrainHandles, BrainSchedule, CorticalArea, Drive, Feature,
    FeatureTuning, Glial, Kind, Membrane, Modality, Neuron, Plasticity, PlasticityRule, Region,
    SimConfig, Spatial, Synapse, Synapses, TAU_PYRAMIDAL, Transmitter,
};

use crate::sim::{
    PRESENT_TICKS, embedding_since, mean_abs_distance, new_brain, push_stimuli, reset_fast_state,
    snapshot_counts, total_spikes,
};

/// 训练阶段的样本呈现时长（tick）。
///
/// 比评估短：训练要重复很多遍，而权重变化在头一百多个 tick 里就已发生；
/// 评估则沿用与判定完全一致的时长，读数才能和界面上的结论对得上。
pub const TRAIN_TICKS: u64 = 220;

/// 每多少 tick 重注一次刺激与标签。
const INJECT_PERIOD: u64 = 5;

/// 表征层到读出层的初始权重。
///
/// 所有类别从同一权重起步，之后靠 STDP 分化。若一开始就给随机权重，
/// 「学会了」和「碰巧抽到好初值」就分不开。
///
/// 取值刻意偏低：实测 0.55 时三个读出神经元在评估阶段就已同步发放
/// （19/19/19），权重再怎么变也拉不开差距；压到 0.18 后它们低于阈值，
/// 只能靠训练中增强的突触先跨过阈值，分化才有意义。
const READOUT_WEIGHT: f32 = 0.35;

/// 读出神经元之间的互抑权重。
///
/// 没有竞争时，Hebbian 增强会把所有类别的读出权重一起抬高：实测权重从
/// 0.56 升到 0.69，准确率却停在 0.08——网络确实在学，但学的是「全都加强」，
/// 不是「分开」。互抑构成赢者通吃，迫使不同读出神经元专精不同类别。
const READOUT_INHIBITION: f32 = 0.45;

/// 训练时给标签读出神经元注入的电流（mV/tick）。需足以让它在标签到达时发放。
const LABEL_DRIVE: f32 = 5.5;

/// 标签信号相对刺激起始的延迟（tick）。
///
/// 若在第 0 个 tick 就点亮读出神经元，它会在表征层第一批脉冲到达之前发放，
/// STDP 看到的顺序是「读出先、表征后」，判为反因果而给 LTD。让标签等一拍，
/// 因果方向才是对的。
///
/// 需要如实说明：这一项**没有**改变训练结果（实测与延迟为 0 时逐位相同）。
/// 保留它是因为方向本身没错，只是根因不在这里——真正的原因是表征塌缩，
/// 详见 `ui::learn` 页底部的说明。
const LABEL_ONSET: u64 = 12;

/// 表征层到读出层的突触延迟（s）。
const READOUT_DELAY: f32 = 0.003;

/// 一个训练样本。
#[derive(Debug, Clone)]
pub struct TrainingItem {
    /// 类别标签：`0..classes`，必须从 0 连续编号。
    pub label: usize,
    /// 刺激模态。
    pub modality: Modality,
    /// 通道与强度。
    pub channels: Vec<(Feature, f32)>,
}

/// 单个 epoch 的评估结果。
#[derive(Debug, Clone, Copy)]
pub struct EpochStats {
    /// epoch 序号，0 为未训练基线。
    pub epoch: usize,
    /// 读出层分类准确率：呈现样本后，发放最强的读出神经元即为预测类别。
    pub accuracy: f32,
    /// 判别裕度：异类平均距离 − 同类平均距离，越大说明分得越开。
    pub margin: f32,
    /// 同类样本对的平均嵌入距离。
    pub same_mean: f32,
    /// 异类样本对的平均嵌入距离。
    pub diff_mean: f32,
    /// 网络平均突触权重，用于确认 STDP 确实改动了权重。
    pub mean_weight: f32,
    /// 累计发放数。
    pub total_spikes: u64,
}

/// 学习曲线。
#[derive(Debug, Clone, Default)]
pub struct LearningCurve {
    /// 每个 epoch 的统计，首项为基线。
    pub epochs: Vec<EpochStats>,
    /// 样本数。
    pub samples: usize,
    /// 类别数。
    pub classes: usize,
}

impl LearningCurve {
    /// 未训练基线。
    pub fn baseline(&self) -> Option<&EpochStats> {
        self.epochs.first()
    }

    /// 最后一个 epoch。
    pub fn latest(&self) -> Option<&EpochStats> {
        self.epochs.last()
    }

    /// 准确率是否较基线提升。
    pub fn improved(&self) -> bool {
        match (self.baseline(), self.latest()) {
            (Some(base), Some(last)) => last.accuracy > base.accuracy + f32::EPSILON,
            _ => false,
        }
    }

    /// 权重是否真的变化过。若不变，说明训练没有落到可塑性上。
    pub fn weights_moved(&self) -> bool {
        match (self.baseline(), self.latest()) {
            (Some(base), Some(last)) => (last.mean_weight - base.mean_weight).abs() > 1e-6,
            _ => false,
        }
    }
}

/// 逐步执行的训练器：每调用一次 [`Trainer::step`] 推进一个 epoch。
///
/// 做成可增量执行而不是一次性跑完，是为了让界面每帧推进一格、显示进度，
/// 而不是点完按钮后整个窗口卡住数秒——卡住的界面会让用户以为程序崩了。
pub struct Trainer {
    app: App,
    entities: Vec<Entity>,
    readout: Vec<Entity>,
    items: Vec<TrainingItem>,
    curve: LearningCurve,
    total_epochs: usize,
}

impl Trainer {
    /// 构建训练器。`targets` 给出作为表征的神经元集合，读出层从它们取输入。
    pub fn new(
        config: BrainConfig,
        items: Vec<TrainingItem>,
        targets: fn(&BrainHandles) -> Vec<Entity>,
        total_epochs: usize,
    ) -> Self {
        let (mut app, handles) = new_brain(config);
        // 训练期间关闭稳态可塑性（resting 电位随活动漂移）。
        //
        // 反复刺激会持续抬高活动，稳态系统随之把静息电位一路压低，网络越来越
        // 难发放，实测判别裕度从 +7.2 掉到 +0.15——那是「适应」，不是「学会」。
        // 训练场景需要固定静息点，把这个外部变量拿掉，才能看出可塑性本身做了什么。
        app.world_mut().resource_mut::<SimConfig>().homeostasis_rate = 0.0;
        let entities = targets(&handles);
        let classes = items.iter().map(|item| item.label + 1).max().unwrap_or(0);
        let readout = spawn_readout(&mut app, &entities, classes);
        let samples = items.len();
        Self {
            app,
            entities,
            readout,
            items,
            curve: LearningCurve {
                epochs: Vec::new(),
                samples,
                classes,
            },
            total_epochs,
        }
    }

    /// 覆盖训练期的稳态速率。
    ///
    /// 默认关闭（见 `new` 的说明）；此入口留给对照实验，用来量出稳态对学习的影响，
    /// 免得「关掉某个机制」变成一句没有证据的经验之谈。
    pub fn set_homeostasis_rate(&mut self, rate: f32) {
        self.app
            .world_mut()
            .resource_mut::<SimConfig>()
            .homeostasis_rate = rate;
    }

    /// 学习曲线。
    pub fn curve(&self) -> &LearningCurve {
        &self.curve
    }

    /// 各类别读出神经元最近一次呈现的发放数。
    ///
    /// 既供界面显示「网络此刻认为属于哪类」，也用于排查训练不收敛：
    /// 若全部为 0，说明读出层根本没被驱动起来，问题不在学习率而在输入强度。
    pub fn readout_activity(&self) -> Vec<u64> {
        let world = self.app.world();
        self.readout
            .iter()
            .map(|entity| {
                world
                    .get::<Activity>(*entity)
                    .map_or(0, |activity| activity.spike_count)
            })
            .collect()
    }

    /// 总 epoch 数（不含基线）。
    pub fn total_epochs(&self) -> usize {
        self.total_epochs
    }

    /// 是否已跑完全部 epoch（含基线）。
    pub fn is_done(&self) -> bool {
        self.curve.epochs.len() > self.total_epochs
    }

    /// 推进一个 epoch；已完成时返回 `None`。
    pub fn step(&mut self) -> Option<EpochStats> {
        if self.is_done() {
            return None;
        }
        let epoch = self.curve.epochs.len();
        // epoch 0 只测基线，不训练。
        if epoch > 0 {
            self.train_epoch();
        }
        let stats = self.evaluate(epoch);
        self.curve.epochs.push(stats);
        Some(stats)
    }

    /// 跑完剩余 epoch，返回完整曲线。用于无头测试。
    pub fn run_to_end(&mut self) -> LearningCurve {
        while self.step().is_some() {}
        self.curve.clone()
    }

    /// 训练一轮：依次呈现全部样本，同时注入标签，保留权重只复位快速状态。
    fn train_epoch(&mut self) {
        for index in 0..self.items.len() {
            reset_fast_state(&mut self.app);
            for tick in 0..TRAIN_TICKS {
                if tick % INJECT_PERIOD == 0 {
                    let (modality, channels, label) = {
                        let item = &self.items[index];
                        (item.modality, item.channels.clone(), item.label)
                    };
                    push_stimuli(&mut self.app, modality, &channels);
                    // 标签信号晚于刺激一拍出现，避免「读出先于表征」的反因果配对。
                    if tick < LABEL_ONSET {
                        continue;
                    }
                    // 标签信号：只在该样本出现时点亮正确的那一个读出神经元。
                    // STDP 由此把「此刻活跃的表征」与「正确类别」绑定起来。
                    let Some(&target) = self.readout.get(label) else {
                        continue;
                    };
                    let until = self.app.world().resource::<BrainClock>().time + 0.02;
                    if let Some(mut drive) = self.app.world_mut().get_mut::<Drive>(target) {
                        drive.current = LABEL_DRIVE;
                        drive.until = until;
                    }
                }
                self.app.world_mut().run_schedule(BrainSchedule);
            }
        }
        // 每个 epoch 结束做一次突触缩放：每个读出神经元收到的总权重保持不变，
        // 内部则可分化。没有这一步，STDP 只能整体抬高权重——实测三个读出神经元
        // 的发放数始终相同（19/19/19 → 11/11/11），因为它们共享同一份输入，
        // 而局部 LTP 不会削弱同组的其他突触，竞争无从产生。
        normalize_readout_weights(&mut self.app, &self.entities, &self.readout);
    }

    /// 评估：冻结可塑性后逐个呈现样本，看读出层判对几个。
    fn evaluate(&mut self, epoch: usize) -> EpochStats {
        let frozen = freeze_plasticity(&mut self.app);
        let mut embeddings = Vec::with_capacity(self.items.len());
        let mut correct = 0_usize;
        for index in 0..self.items.len() {
            let embedding = present_and_read(
                &mut self.app,
                &self.entities,
                &self.items[index],
                PRESENT_TICKS,
            );
            let predicted = top_readout(&self.app, &self.readout);
            if predicted == Some(self.items[index].label) {
                correct += 1;
            }
            embeddings.push(embedding);
        }
        restore_plasticity(&mut self.app, frozen);

        let labels: Vec<usize> = self.items.iter().map(|item| item.label).collect();
        let (same_mean, diff_mean) = pair_distance_means(&embeddings, &labels);
        let accuracy = if self.items.is_empty() {
            0.0
        } else {
            correct as f32 / self.items.len() as f32
        };
        EpochStats {
            epoch,
            accuracy,
            margin: diff_mean - same_mean,
            same_mean,
            diff_mean,
            mean_weight: mean_weight(&mut self.app),
            total_spikes: total_spikes(&self.app),
        }
    }
}

/// 建立读出层：每个类别一个神经元，接收全部表征输入。
fn spawn_readout(app: &mut App, sources: &[Entity], classes: usize) -> Vec<Entity> {
    let mut neurons = Vec::with_capacity(classes);
    for _ in 0..classes {
        let entity = app
            .world_mut()
            .spawn((
                Neuron,
                Region::Cortex(CorticalArea::Readout),
                Modality::Consciousness,
                FeatureTuning {
                    preferred: Feature::GenericObject,
                    gain: 1.0,
                },
                Kind::Excitatory,
                Membrane::with_cell(-70.0, -55.0, TAU_PYRAMIDAL, 0.005),
                Activity::default(),
                Synapses::default(),
                Plasticity {
                    rule: PlasticityRule::Stdp,
                    eligibility: 1.0,
                    last_spike_time: 0.0,
                },
                Glial { clearance: 0.001 },
                Drive::default(),
                Spatial::default(),
            ))
            .id();
        neurons.push(entity);
    }
    for &source in sources {
        if let Some(mut synapses) = app.world_mut().get_mut::<Synapses>(source) {
            for &target in &neurons {
                synapses.outgoing.push(Synapse::new(
                    target,
                    READOUT_WEIGHT,
                    READOUT_DELAY,
                    Transmitter::Glutamate,
                ));
            }
        }
    }
    // 读出层内部互抑（侧抑制）。
    for &source in &neurons {
        if let Some(mut synapses) = app.world_mut().get_mut::<Synapses>(source) {
            for &target in &neurons {
                if source == target {
                    continue;
                }
                synapses.outgoing.push(Synapse::new(
                    target,
                    READOUT_INHIBITION,
                    READOUT_DELAY,
                    Transmitter::Gaba,
                ));
            }
        }
    }
    neurons
}

/// 呈现一个样本并读回嵌入。
///
/// 写成自由函数而非 `Trainer` 的方法，是为了让 `app` / `entities` / `items`
/// 三个字段各自独立借用——写成 `&mut self` 方法会整体借用，调用方再想传
/// `&self.items[i]` 就会撞上借用检查。
fn present_and_read(
    app: &mut App,
    entities: &[Entity],
    item: &TrainingItem,
    ticks: u64,
) -> Vec<f32> {
    reset_fast_state(app);
    let start = crate::sim::current_tick(app);
    let baseline = snapshot_counts(app, entities);
    crate::sim::present_channels(app, item.modality, &item.channels, ticks);
    embedding_since(app, entities, &baseline, start, ticks)
}

/// 读出发放最强的读出神经元；全部未发放时返回 `None`（记为判错，而不是默认第一类）。
fn top_readout(app: &App, readout: &[Entity]) -> Option<usize> {
    let world = app.world();
    let mut best = None;
    let mut best_count = 0_u64;
    for (index, entity) in readout.iter().enumerate() {
        let count = world
            .get::<Activity>(*entity)
            .map_or(0, |activity| activity.spike_count);
        if count > best_count {
            best_count = count;
            best = Some(index);
        }
    }
    best
}

/// 临时把可塑性规则置为 `Static`，返回原值以便恢复。
///
/// `apply_plasticity` 遇到 `Static` 会整段跳过，不改权重。跳过也意味着不更新
/// `settled_*` 标记；这里安全，因为每次呈现前都做了 `reset_fast_state`，
/// 活动史被清空，恢复后不会把评估期间的旧脉冲对重放一遍。
fn freeze_plasticity(app: &mut App) -> Vec<(Entity, PlasticityRule)> {
    let mut saved = Vec::new();
    let mut query = app.world_mut().query::<(Entity, &mut Plasticity)>();
    for (entity, mut plasticity) in query.iter_mut(app.world_mut()) {
        if plasticity.rule != PlasticityRule::Static {
            saved.push((entity, plasticity.rule));
            plasticity.rule = PlasticityRule::Static;
        }
    }
    saved
}

fn restore_plasticity(app: &mut App, saved: Vec<(Entity, PlasticityRule)>) {
    for (entity, rule) in saved {
        if let Some(mut plasticity) = app.world_mut().get_mut::<Plasticity>(entity) {
            plasticity.rule = rule;
        }
    }
}

/// 平均突触权重。
fn mean_weight(app: &mut App) -> f32 {
    let mut query = app.world_mut().query::<&Synapses>();
    let mut sum = 0.0_f32;
    let mut count = 0_usize;
    {
        let world = app.world();
        for synapses in query.iter(world) {
            for synapse in &synapses.outgoing {
                sum += synapse.weight;
                count += 1;
            }
        }
    }
    if count == 0 { 0.0 } else { sum / count as f32 }
}

/// 同类与异类样本对的平均嵌入距离。每对计两次，均值不受影响。
fn pair_distance_means(embeddings: &[Vec<f32>], labels: &[usize]) -> (f32, f32) {
    let count = embeddings.len();
    if count < 2 {
        return (0.0, 0.0);
    }
    let mut same_sum = 0.0_f32;
    let mut same_count = 0_usize;
    let mut diff_sum = 0.0_f32;
    let mut diff_count = 0_usize;
    for i in 0..count {
        for j in (i + 1)..count {
            let distance = mean_abs_distance(&embeddings[i], &embeddings[j]);
            if labels[i] == labels[j] {
                same_sum += distance;
                same_count += 1;
            } else {
                diff_sum += distance;
                diff_count += 1;
            }
        }
    }
    let same_mean = if same_count == 0 {
        0.0
    } else {
        same_sum / same_count as f32
    };
    let diff_mean = if diff_count == 0 {
        0.0
    } else {
        diff_sum / diff_count as f32
    };
    (same_mean, diff_mean)
}

/// 突触缩放：把每个读出神经元收到的总输入权重拉回初始总和。
///
/// 生物上的对应物是稳态可塑性（homeostatic synaptic scaling）。在这里它承担
/// 一个具体职责：制造竞争。没有它，STDP 的 LTP 会无差别地抬高所有输入，
/// 所有读出神经元的响应始终一致；有了它，增强某个输入就必须按比例削弱同组的
/// 其他输入，不同类别才可能分化出不同的「偏好表征」。
fn normalize_readout_weights(app: &mut App, sources: &[Entity], readout: &[Entity]) {
    let target_total = READOUT_WEIGHT * sources.len() as f32;
    if target_total <= f32::EPSILON {
        return;
    }
    for &target in readout {
        let mut total = 0.0_f32;
        {
            let world = app.world();
            for &source in sources {
                if let Some(synapses) = world.get::<Synapses>(source) {
                    for synapse in &synapses.outgoing {
                        if synapse.target.local() == Some(target) {
                            total += synapse.weight;
                        }
                    }
                }
            }
        }
        if total <= f32::EPSILON {
            continue;
        }
        let scale = target_total / total;
        for &source in sources {
            if let Some(mut synapses) = app.world_mut().get_mut::<Synapses>(source) {
                for synapse in &mut synapses.outgoing {
                    if synapse.target.local() == Some(target) {
                        synapse.weight *= scale;
                    }
                }
            }
        }
    }
}
