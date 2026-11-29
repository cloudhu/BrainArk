//! 图像特征 → Brain Ark 身份嵌入 → 同人判定。
//!
//! 注意：这是演示级仿真，不是生产级人脸识别。判定依据是「同一套确定性仿真
//! 对图像特征产生的稳定响应」，而非经标注数据训练的模型。

use std::path::Path;

use bevy::app::App;
use bevy::ecs::entity::Entity;
use brain_ark_core::{
    Activity, BrainClock, BrainConfig, BrainHandles, BrainPlugin, BrainSchedule, Drive,
    FacePatchId, Feature, Membrane, Metrics, Modality, Neurochemicals, Region, SimConfig,
    SpikeQueue, Stimulus, StimulusQueue, build_brain, observe,
};
use image::{GenericImageView, ImageBuffer, Luma};

/// 用于驱动仿真通道的视觉特征。
pub const CHANNEL_FEATURES: [Feature; 7] = [
    Feature::Edge,
    Feature::Orientation,
    Feature::EyePair,
    Feature::Nose,
    Feature::Mouth,
    Feature::Contour,
    Feature::GenericObject,
];

/// 身份判定阈值（融合相似度）。
///
/// 由 6 个合成身份 × 3 个样本（18 个同人样本对 / 135 个异人样本对）标定，
/// 在抑制性中间神经元开启的条件下取 0.66：TPR = 1.000、FPR = 0.052。
///
/// 两类样本仍有重叠（同人最低 0.694，异人最高 0.741），因此不存在能完全分开
/// 的阈值，0.66 是「TPR 保持 1.0 前提下 FPR 最低」的位置。**未经真实照片验证**，
/// 真实数据上的最优阈值必然不同。
pub const SAME_PERSON_THRESHOLD: f32 = 0.66;

/// 仿真嵌入 L1 距离的尺度：距离等于该值时相似度为 0.5。
///
/// 取值必须随网络动力学重新标定。加入抑制性中间神经元后，嵌入距离整体放大约
/// 一倍（同人 L1 0.65 → 1.35），沿用旧尺度 12 会让同人与异人分别映射到 0.949
/// 与 0.902——相差 0.047，仿真项在判定中几乎不起作用。现按「同人平均距离的
/// 2 倍」取 2.5，使同人落在 0.67 附近、异人落在 0.38 附近。
const EMBEDDING_SCALE: f32 = 2.5;

/// 图像特征 L1 距离的尺度：距离等于该值时相似度为 0.5。
const IMAGE_SCALE: f32 = 0.012;

/// 每个刺激块的呈现时长（tick）。
const PRESENT_TICKS: u64 = 400;

/// 从图像直接提取的确定性特征。
#[derive(Debug, Clone)]
pub struct FaceFeatures {
    /// 90 维归一化图像特征（8×8 亮度块 + 方向直方图 + 行列投影 + 镜像差 + 对比度）。
    pub vector: Vec<f32>,
    /// 7 个仿真通道的刺激强度，范围 0.35..=1.0。
    pub channels: [f32; CHANNEL_FEATURES.len()],
}

/// 一次完整仿真后的身份签名。
#[derive(Debug, Clone)]
pub struct FaceSignature {
    /// 图像特征向量。
    pub features: Vec<f32>,
    /// 仿真身份嵌入：各面孔斑块每个神经元的发放数与首次发放潜伏期（各 30 维）。
    pub embedding: Vec<f32>,
    /// PL/ML/MF/AL/AM 的平均激活迹。
    pub patch_traces: [f32; 5],
    /// 本次呈现的发放总数。
    pub total_spikes: u64,
}

/// 判定结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// 同一人。
    SamePerson,
    /// 不同人。
    DifferentPerson,
}

/// 判定详情。
#[derive(Debug, Clone, Copy)]
pub struct Comparison {
    /// 仿真身份嵌入余弦相似度。
    pub simulation_similarity: f32,
    /// 原始图像特征余弦相似度。
    pub image_similarity: f32,
    /// 加权融合相似度。
    pub fused_similarity: f32,
    /// 判定结论。
    pub verdict: Verdict,
}

fn normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for value in vector.iter_mut() {
            *value /= norm;
        }
    }
}

/// 平均绝对距离。
fn mean_abs_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return f32::MAX;
    }
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
}

/// 把距离映射到 `0..=1` 的相似度，`d = 0` 时为 1。
fn similarity_from_distance(distance: f32, scale: f32) -> f32 {
    1.0 / (1.0 + distance / scale)
}

fn sobel_bins(image: &ImageBuffer<Luma<u8>, Vec<u8>>) -> [f32; 8] {
    let mut bins = [0.0_f32; 8];
    let (width, height) = image.dimensions();
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let at = |dx: i32, dy: i32| -> f32 {
                let px = (x.cast_signed() + dx) as u32;
                let py = (y.cast_signed() + dy) as u32;
                f32::from(image.get_pixel(px, py)[0])
            };
            let gx =
                -at(-1, -1) - 2.0 * at(-1, 0) - at(-1, 1) + at(1, -1) + 2.0 * at(1, 0) + at(1, 1);
            let gy =
                -at(-1, -1) - 2.0 * at(0, -1) - at(1, -1) + at(-1, 1) + 2.0 * at(0, 1) + at(1, 1);
            let magnitude = (gx * gx + gy * gy).sqrt();
            if magnitude < 8.0 {
                continue;
            }
            let angle = gy.atan2(gx).rem_euclid(std::f32::consts::PI);
            let bin = (angle / std::f32::consts::PI * 8.0) as usize;
            bins[bin.min(7)] += magnitude;
        }
    }
    let total: f32 = bins.iter().sum();
    if total > 0.0 {
        for value in &mut bins {
            *value /= total;
        }
    }
    bins
}

const SIDE: usize = 64;

/// 梯度幅值图，用于五官几何测量。
fn gradient_map(gray: &ImageBuffer<Luma<u8>, Vec<u8>>) -> Vec<f32> {
    let mut map = vec![0.0_f32; SIDE * SIDE];
    for y in 1..SIDE - 1 {
        for x in 1..SIDE - 1 {
            let at = |dx: usize, dy: usize| f32::from(gray.get_pixel(dx as u32, dy as u32)[0]);
            let gx = -at(x - 1, y - 1) - 2.0 * at(x - 1, y) - at(x - 1, y + 1)
                + at(x + 1, y - 1)
                + 2.0 * at(x + 1, y)
                + at(x + 1, y + 1);
            let gy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                + at(x - 1, y + 1)
                + 2.0 * at(x, y + 1)
                + at(x + 1, y + 1);
            map[y * SIDE + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    map
}

/// 脸部内部掩膜：排除轮廓本身。
///
/// 轮廓是人脸共有的最强边缘，若把它算进通道，所有正脸会得到同一组数值，
/// 身份信息被完全淹没。
fn inside_face(x: usize, y: usize) -> bool {
    let dx = (x as f32 - 32.0) / 24.0;
    let dy = (y as f32 - 32.0) / 33.0;
    dx * dx + dy * dy <= 1.0
}

fn region_energy(map: &[f32], rows: std::ops::Range<usize>, inside_only: bool) -> f32 {
    let mut total = 0.0;
    for y in rows {
        for x in 0..SIDE {
            if inside_only && !inside_face(x, y) {
                continue;
            }
            total += map[y * SIDE + x];
        }
    }
    total
}

/// 眼区的水平离心度：双眼越分开，能量越偏离中轴。
fn eye_separation(map: &[f32]) -> f32 {
    let mut weighted = 0.0;
    let mut total = 0.0;
    for y in 8..36 {
        for x in 0..SIDE {
            if !inside_face(x, y) {
                continue;
            }
            let energy = map[y * SIDE + x];
            weighted += energy * (x as f32 - 32.0).abs();
            total += energy;
        }
    }
    if total <= f32::EPSILON {
        0.0
    } else {
        (weighted / total / 24.0).clamp(0.0, 1.0)
    }
}

/// 垂直方向的重心位置（归一化到给定行区间）。
fn band_centroid_row(map: &[f32], rows: std::ops::Range<usize>) -> f32 {
    let mut weighted = 0.0;
    let mut total = 0.0;
    for y in rows.clone() {
        for x in 0..SIDE {
            if !inside_face(x, y) {
                continue;
            }
            let energy = map[y * SIDE + x];
            weighted += energy * y as f32;
            total += energy;
        }
    }
    let span = (rows.end - rows.start).max(1) as f32;
    if total <= f32::EPSILON {
        0.5
    } else {
        ((weighted / total - rows.start as f32) / span).clamp(0.0, 1.0)
    }
}

/// 下半脸的能量水平跨度，反映嘴部宽度。
fn mouth_width(map: &[f32]) -> f32 {
    let mut columns = [0.0_f32; SIDE];
    for y in 38..58 {
        for x in 0..SIDE {
            if !inside_face(x, y) {
                continue;
            }
            columns[x] += map[y * SIDE + x];
        }
    }
    let peak = columns.iter().copied().fold(0.0_f32, f32::max);
    if peak <= f32::EPSILON {
        return 0.0;
    }
    let active = columns.iter().filter(|value| **value > peak * 0.5).count();
    (active as f32 / SIDE as f32 * 1.6).clamp(0.0, 1.0)
}

/// 方向分布的熵，反映纹理复杂度。
fn orientation_entropy(bins: &[f32; 8]) -> f32 {
    let entropy = bins
        .iter()
        .filter(|value| **value > 0.0)
        .map(|value| -value * value.ln())
        .sum::<f32>();
    (entropy / 8.0_f32.ln()).clamp(0.0, 1.0)
}

/// 从内存图像提取特征。居中裁剪为正方形后缩放至 64×64 灰度图。
///
/// 描述子刻意保留空间布局：8×8 网格的局部亮度块 + 方向直方图 + 行列投影，
/// 而不是整图统计量。只保留全局统计会让所有正脸看起来几乎一样。
pub fn extract_features_from_image(image: &image::DynamicImage) -> FaceFeatures {
    let (width, height) = image.dimensions();
    let side = width.min(height);
    let left = (width - side) / 2;
    let top = (height - side) / 2;
    let cropped = image.crop_imm(left, top, side, side);
    let gray = cropped
        .resize_exact(
            SIDE as u32,
            SIDE as u32,
            image::imageops::FilterType::Triangle,
        )
        .to_luma8();

    let mut vector = Vec::with_capacity(90);
    let grid = 8;
    let block = SIDE / grid;
    for block_y in 0..grid {
        for block_x in 0..grid {
            let mut sum = 0.0;
            for y in block_y * block..(block_y + 1) * block {
                for x in block_x * block..(block_x + 1) * block {
                    sum += f32::from(gray.get_pixel(x as u32, y as u32)[0]);
                }
            }
            vector.push(sum / (block * block) as f32 / 255.0);
        }
    }

    let bins = sobel_bins(&gray);
    vector.extend_from_slice(&bins);

    for row in 0..grid {
        let sum: u32 = (0..SIDE)
            .map(|x| u32::from(gray.get_pixel(x as u32, (row * block) as u32)[0]))
            .sum();
        vector.push(sum as f32 / SIDE as f32 / 255.0);
    }
    for column in 0..grid {
        let sum: u32 = (0..SIDE)
            .map(|y| u32::from(gray.get_pixel((column * block) as u32, y as u32)[0]))
            .sum();
        vector.push(sum as f32 / SIDE as f32 / 255.0);
    }

    let mut mirror_diff = 0.0;
    for y in 0..SIDE {
        for x in 0..SIDE / 2 {
            mirror_diff += (i32::from(gray.get_pixel(x as u32, y as u32)[0])
                - i32::from(gray.get_pixel((SIDE - 1 - x) as u32, y as u32)[0]))
            .unsigned_abs() as f32;
        }
    }
    vector.push(mirror_diff / (SIDE * SIDE / 2) as f32 / 255.0 * 2.0);

    let mean = vector.iter().sum::<f32>() / vector.len() as f32;
    let variance = vector
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f32>()
        / vector.len() as f32;
    vector.push(variance.sqrt());

    let gradient = gradient_map(&gray);
    let interior = region_energy(&gradient, 0..SIDE, true).max(f32::EPSILON);
    let upper_share = region_energy(&gradient, 8..36, true) / interior;
    let lower_share = region_energy(&gradient, 38..60, true) / interior;
    let channels = [
        eye_separation(&gradient),
        band_centroid_row(&gradient, 8..36),
        mouth_width(&gradient),
        band_centroid_row(&gradient, 38..60),
        upper_share.clamp(0.0, 1.0),
        lower_share.clamp(0.0, 1.0),
        orientation_entropy(&bins),
    ]
    .map(|value| 0.35 + 0.65 * value.clamp(0.0, 1.0));

    normalize(&mut vector);
    FaceFeatures { vector, channels }
}

/// 从文件提取特征。
///
/// # Errors
///
/// 图像不存在、格式不支持或解码失败时返回错误字符串。
pub fn extract_features(path: &Path) -> Result<FaceFeatures, String> {
    let image = image::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(extract_features_from_image(&image))
}

/// 构建一个用于身份比对的仿真实例。
fn build_instance(seed: u64, interneurons: bool) -> (App, BrainHandles) {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    let config = BrainConfig {
        seed,
        face_patch: 6,
        cortical: 4,
        interneurons,
        ..BrainConfig::default()
    };
    let handles = build_brain(app.world_mut(), &config);
    (app, handles)
}

/// 把图像通道强度推入刺激队列。
fn push_stimuli(app: &mut App, features: &FaceFeatures) {
    for (feature, strength) in CHANNEL_FEATURES.iter().zip(features.channels) {
        if strength > 0.05 {
            app.world_mut()
                .resource_mut::<StimulusQueue>()
                .pending
                .push(Stimulus {
                    modality: Modality::Vision,
                    features: vec![*feature],
                    intensity: strength,
                });
        }
    }
}

/// 复位快速状态（膜电位、活动史、驱动、递质），保留突触权重。
///
/// 若不复位，第二次呈现总是发生在第一次之后的网络状态里，序效应会压过
/// 图像差异，同一个人也会被判成不同人。
fn reset_fast_state(app: &mut App) {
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

/// 在当前实例上呈现一个刺激，返回这一段呈现产生的发放模式。
fn present(app: &mut App, handles: &BrainHandles, features: &FaceFeatures) -> FaceSignature {
    reset_fast_state(app);
    let before_total = app.world().resource::<Metrics>().total_spikes;
    let start_tick = app.world().resource::<BrainClock>().tick;
    let mut tracked: Vec<(FacePatchId, Entity, u64)> = Vec::new();
    {
        let world = app.world();
        for id in FacePatchId::all() {
            for entity in &handles.face_patches[&id] {
                let count = world
                    .get::<Activity>(*entity)
                    .map_or(0, |activity| activity.spike_count);
                tracked.push((id, *entity, count));
            }
        }
    }

    for tick in 0..PRESENT_TICKS {
        if tick % 5 == 0 {
            push_stimuli(app, features);
        }
        app.world_mut().run_schedule(BrainSchedule);
    }

    let patch_traces =
        FacePatchId::all().map(|id| observe::region_trace(app.world_mut(), Region::FacePatch(id)));

    let mut embedding = Vec::with_capacity(tracked.len() * 2);
    let dt = app.world().resource::<SimConfig>().dt;
    {
        let world = app.world();
        // 发放数：反映稳态率；首次发放潜伏期：强度的连续函数，量化噪声远小于计数。
        for (_, entity, before) in &tracked {
            let after = world
                .get::<Activity>(*entity)
                .map_or(*before, |activity| activity.spike_count);
            embedding.push((after.saturating_sub(*before)) as f32);
        }
        for (_, entity, before) in &tracked {
            let latency = world
                .get::<Activity>(*entity)
                .filter(|activity| activity.spike_count > *before)
                .and_then(|activity| activity.first_spike_time)
                .map_or(PRESENT_TICKS as f32 / 10.0, |time| {
                    (time / dt - start_tick as f32) / 10.0
                });
            embedding.push(latency);
        }
    }
    let total_spikes = app
        .world()
        .resource::<Metrics>()
        .total_spikes
        .saturating_sub(before_total);

    FaceSignature {
        features: features.vector.clone(),
        embedding,
        patch_traces,
        total_spikes,
    }
}

/// 用 Brain Ark 仿真把单个图像特征转化为身份签名（新建一个实例）。
pub fn simulate(features: &FaceFeatures, seed: u64) -> FaceSignature {
    let (mut app, handles) = build_instance(seed, true);
    present(&mut app, &handles, features)
}

/// 在**同一初始条件**的两个受控实例上分别呈现两张照片。
///
/// 两个实例同种子、同结构、同初始权重，唯一变量是输入图像，因此嵌入差异
/// 只来自刺激本身。曾尝试在一个大脑里先后呈现 A、B：实测同人样本的嵌入
/// 距离反而大于异人样本（L1 3.77 对 3.51），顺序效应压过了图像差异——
/// 第一次呈现改变了权重与静息电位，第二次已无法与之同条件比较。
pub fn simulate_pair(
    a: &FaceFeatures,
    b: &FaceFeatures,
    seed: u64,
) -> (FaceSignature, FaceSignature) {
    simulate_pair_with(a, b, seed, true)
}

/// 与 [`simulate_pair`] 相同，但可关闭抑制性中间神经元，用于消融对照。
///
/// 比对质量若在关闭抑制后不变，说明中间神经元在身份判别上并未起作用；
/// 没有这条对照，就无法排除「加了部件但指标没动」的情况。
pub fn simulate_pair_with(
    a: &FaceFeatures,
    b: &FaceFeatures,
    seed: u64,
    interneurons: bool,
) -> (FaceSignature, FaceSignature) {
    let (mut app_a, handles_a) = build_instance(seed, interneurons);
    let first = present(&mut app_a, &handles_a, a);
    let (mut app_b, handles_b) = build_instance(seed, interneurons);
    let second = present(&mut app_b, &handles_b, b);
    (first, second)
}

/// 比较两个身份签名。
pub fn compare(a: &FaceSignature, b: &FaceSignature) -> Comparison {
    let simulation_similarity = similarity_from_distance(
        mean_abs_distance(&a.embedding, &b.embedding),
        EMBEDDING_SCALE,
    );
    let image_similarity =
        similarity_from_distance(mean_abs_distance(&a.features, &b.features), IMAGE_SCALE);
    // 图像特征的可分性明显高于嵌入（标定时同/异距离比 8 倍对 3 倍），
    // 因此给它更高权重；嵌入仍参与，用于体现仿真响应。
    let fused_similarity = 0.4 * simulation_similarity + 0.6 * image_similarity;
    Comparison {
        simulation_similarity,
        image_similarity,
        fused_similarity,
        verdict: if fused_similarity >= SAME_PERSON_THRESHOLD {
            Verdict::SamePerson
        } else {
            Verdict::DifferentPerson
        },
    }
}
