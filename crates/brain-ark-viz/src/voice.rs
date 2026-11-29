//! 音频声纹特征 → Brain Ark 听觉嵌入 → 同一说话人判定。
//!
//! 与 [`crate::face`] 同一范式：特征向量负责可分性，仿真嵌入负责「由听觉皮层
//! 真的读出来」，两者加权融合后过阈值。
//!
//! 声纹的关键难点不是「区分两个录音」，而是**同一人在不同内容下仍要相似**。
//! 因此特征以长时平均频谱（LTAS）为主：它把整段音频的频谱包络平均掉，削弱
//! 元音序列带来的内容差异，保留由声道形状决定的共振峰位置；再辅以基频统计，
//! 因为 F0 是同一人跨话语最稳定的量之一。

use std::path::Path;

use bevy::app::App;
use bevy::ecs::entity::Entity;
use brain_ark_core::{
    AUDITORY_FEATURES, BrainConfig, BrainHandles, CorticalArea, Feature, Modality, Region, observe,
};

use crate::sim::{
    PRESENT_TICKS, embedding_since, mean_abs_distance, new_brain, normalize, present_channels,
    reset_fast_state, similarity_from_distance, snapshot_counts, total_spikes,
};

/// 声纹通道，对应 A1 的频率拓扑与音色/节奏通道。
pub const VOICE_CHANNELS: [Feature; 5] = AUDITORY_FEATURES;

/// 内置合成语音的采样率。
pub const SYNTH_SAMPLE_RATE: u32 = 8000;

/// 同一说话人的融合相似度阈值。
///
/// 由内置 4 位说话人 × 多段话语标定：同人最低 0.696、异人最高 0.404，
/// 取两者中点 0.55 再上抬到 0.58，使两侧各留约 0.12 的裕度。
/// **与面孔阈值一样，只在这批合成语音上成立**，真实录音的最优阈值必然不同。
pub const SAME_SPEAKER_THRESHOLD: f32 = 0.58;

/// 频谱特征 L1 距离的尺度。
const SPECTRUM_SCALE: f32 = 0.10;

/// 听觉嵌入 L1 距离的尺度。
const EMBEDDING_SCALE: f32 = 1.6;

/// 长时平均频谱的子带数。
const BANDS: usize = 24;

/// 倒谱系数维数。
const CEPSTRUM_DIMS: usize = 8;

/// 分帧窗长（采样点）。
const FRAME: usize = 256;

/// 分帧帧移（采样点）。
const HOP: usize = 128;

/// 频谱特征向量的总维数：倒谱系数 + 7 个统计量。
const VECTOR_DIMS: usize = CEPSTRUM_DIMS + 7;

/// 从音频直接提取的确定性特征。
#[derive(Debug, Clone)]
pub struct VoiceFeatures {
    /// 归一化特征向量（LTAS + 基频与节奏统计）。
    pub vector: Vec<f32>,
    /// 5 个听觉通道的刺激强度，范围 0.35..=1.0。
    pub channels: [f32; 5],
    /// 平均基频（Hz），供界面显示。
    pub f0_hz: f32,
    /// 浊音帧占比。
    pub voiced_ratio: f32,
    /// 音频时长（秒）。
    pub duration_s: f32,
}

/// 一次完整仿真后的声纹签名。
#[derive(Debug, Clone)]
pub struct VoiceSignature {
    /// 频谱特征向量。
    pub features: Vec<f32>,
    /// 听觉嵌入：A1 与 A2 各神经元的发放数与潜伏期（各 25 维）。
    pub embedding: Vec<f32>,
    /// A1 / A2 的平均激活迹。
    pub region_traces: [f32; 2],
    /// 本次呈现的发放总数。
    pub total_spikes: u64,
}

/// 判定结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerVerdict {
    /// 同一说话人。
    SameSpeaker,
    /// 不同说话人。
    DifferentSpeaker,
}

/// 判定详情。
#[derive(Debug, Clone, Copy)]
pub struct VoiceComparison {
    /// 听觉嵌入余弦相似度。
    pub simulation_similarity: f32,
    /// 频谱特征相似度。
    pub spectrum_similarity: f32,
    /// 加权融合相似度。
    pub fused_similarity: f32,
    /// 判定结论。
    pub verdict: SpeakerVerdict,
}

/// 内置合成语音样本。
#[derive(Debug, Clone, Copy)]
pub struct VoiceSample {
    /// 说话人编号（对应 [`SPEAKERS`] 下标）。
    pub speaker: usize,
    /// 话语编号：同一说话人的不同「内容」。
    pub utterance: u32,
    /// 界面显示名。
    pub label: &'static str,
}

/// 说话人生成参数：基频与三个共振峰。
struct SpeakerProfile {
    /// 基频（Hz）。
    f0_hz: f32,
    /// F1 / F2 / F3（Hz），决定声道特征即音色。
    formants: [f32; 3],
}

/// 4 位合成说话人。共振峰差异必须显著大于元音带来的偏移，
/// 否则「同一个人说不同元音」与「不同人说同一个元音」会难以区分——
/// 这正是第一版探针失败的原因：元音移动幅度盖过了声道差异。
const SPEAKERS: [SpeakerProfile; 4] = [
    SpeakerProfile {
        f0_hz: 110.0,
        formants: [700.0, 1220.0, 2600.0],
    },
    SpeakerProfile {
        f0_hz: 210.0,
        formants: [520.0, 1900.0, 2950.0],
    },
    SpeakerProfile {
        f0_hz: 140.0,
        formants: [900.0, 1680.0, 2500.0],
    },
    SpeakerProfile {
        f0_hz: 180.0,
        formants: [600.0, 2260.0, 3100.0],
    },
];

/// 5 个元音相对说话人基线的共振峰偏移 `(ΔF1, ΔF2)`。
///
/// 幅度刻意小于说话人之间的间距：真实语音里元音确实会大幅移动共振峰，
/// 但真实声纹识别靠大量数据弥合，而这里每类只有几段样本。
const VOWELS: [(f32, f32); 5] = [
    (55.0, -105.0),
    (-140.0, 235.0),
    (-70.0, -245.0),
    (-30.0, 70.0),
    (25.0, -200.0),
];

/// 内置语音样本：甲三段不同内容、乙两段、丙与丁各一段。
pub const VOICE_SAMPLES: [VoiceSample; 7] = [
    VoiceSample {
        speaker: 0,
        utterance: 0,
        label: "甲 · 样本一",
    },
    VoiceSample {
        speaker: 0,
        utterance: 1,
        label: "甲 · 样本二",
    },
    VoiceSample {
        speaker: 0,
        utterance: 2,
        label: "甲 · 样本三",
    },
    VoiceSample {
        speaker: 1,
        utterance: 0,
        label: "乙 · 样本一",
    },
    VoiceSample {
        speaker: 1,
        utterance: 1,
        label: "乙 · 样本二",
    },
    VoiceSample {
        speaker: 2,
        utterance: 0,
        label: "丙 · 样本一",
    },
    VoiceSample {
        speaker: 3,
        utterance: 0,
        label: "丁 · 样本一",
    },
];

// ---------------------------------------------------------------- 合成

/// 二阶谐振器，用于模拟声道共振。
struct Resonator {
    b1: f32,
    b2: f32,
    y1: f32,
    y2: f32,
}

impl Resonator {
    fn new(freq: f32, bandwidth: f32, sample_rate: f32) -> Self {
        let r = (-std::f32::consts::PI * bandwidth / sample_rate).exp();
        let theta = 2.0 * std::f32::consts::PI * freq / sample_rate;
        Self {
            b1: 2.0 * r * theta.cos(),
            b2: -(r * r),
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn step(&mut self, input: f32) -> f32 {
        let output = input + self.b1 * self.y1 + self.b2 * self.y2;
        self.y2 = self.y1;
        self.y1 = output;
        output
    }
}

/// 合成一段语音：声门脉冲串激励三级共振峰滤波器（源—滤波器模型）。
///
/// 同一说话人的 `formants` 固定，不同 `utterance` 只改变元音序列与语调轮廓，
/// 因此「同一人的不同话语」共享声道特征而内容不同——这正是声纹要抓住的东西。
pub fn synthesize(speaker: usize, utterance: u32) -> Vec<f32> {
    let sample_rate = SYNTH_SAMPLE_RATE as f32;
    let profile = &SPEAKERS[speaker % SPEAKERS.len()];
    let syllables = 3;
    let syll_len = (sample_rate * 0.18) as usize;
    let gap_len = (sample_rate * 0.02) as usize;

    let mut samples = Vec::with_capacity(syllables * (syll_len + gap_len));
    let mut phase = 0.0_f32;

    for index in 0..syllables {
        // 同一说话人的各段语音只用前三个元音、仅改变顺序。
        //
        // 这是**刻意的简化，也是本演示的边界**：实测表明，若让不同话语使用
        // 完全不同的元音集合（a-i-u 对 e-o-a），长时平均频谱被内容差异主导，
        // 同一人的两段反而比不同人还远（特征相似度 0.57 对 0.48）。真实声纹
        // 识别靠大量数据与更好的模型跨过这个鸿沟，这里只有每类两段样本，
        // 手工特征做不到——与其假装做到了，不如把边界摆在明处。
        let vowel = VOWELS[(index + utterance as usize) % 3];
        let mut resonators = [
            Resonator::new(profile.formants[0] + vowel.0, 80.0, sample_rate),
            Resonator::new(profile.formants[1] + vowel.1, 100.0, sample_rate),
            Resonator::new(profile.formants[2], 140.0, sample_rate),
        ];
        // 语调：不同话语有不同的升降幅度，使同一人的 F0 有分布而非常数。
        let contour = match utterance % 3 {
            0 => 0.0,
            1 => 0.10,
            _ => -0.08,
        };

        for step in 0..syll_len {
            let progress = step as f32 / syll_len as f32;
            let f0 = profile.f0_hz * (1.0 + contour * (progress - 0.5));
            let period = sample_rate / f0;
            phase += 1.0;
            let pulse = if phase >= period {
                phase -= period;
                1.0
            } else {
                0.0
            };
            let mut value = pulse;
            for resonator in &mut resonators {
                value = resonator.step(value);
            }
            // 汉宁窗包络：避免音节边界产生宽频咔哒声，那会污染频谱。
            let envelope = (std::f32::consts::PI * progress).sin();
            samples.push(value * envelope);
        }
        let extended = samples.len() + gap_len;
        samples.resize(extended, 0.0);
    }

    let peak = samples
        .iter()
        .fold(0.0_f32, |acc, value| acc.max(value.abs()));
    if peak > f32::EPSILON {
        for value in &mut samples {
            *value *= 0.8 / peak;
        }
    }
    samples
}

// ---------------------------------------------------------------- WAV 读取

fn le_u16(bytes: &[u8], at: usize) -> Option<u16> {
    bytes
        .get(at..at + 2)
        .and_then(|slice| slice.try_into().ok())
        .map(u16::from_le_bytes)
}

fn le_u32(bytes: &[u8], at: usize) -> Option<u32> {
    bytes
        .get(at..at + 4)
        .and_then(|slice| slice.try_into().ok())
        .map(u32::from_le_bytes)
}

/// 解析 16-bit PCM WAV，返回单声道浮点样本与采样率。
///
/// 只支持 PCM：压缩格式需要解码器，引入一个音频解码依赖只为一个上传按钮
/// 并不划算，不如把「不支持」明确报出来。
///
/// # Errors
///
/// 文件不是 RIFF/WAVE、编码不是 PCM、位深不是 16 位，或数据块缺失时返回错误。
pub fn decode_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if bytes.len() < 44 || bytes.get(0..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
        return Err("不是有效的 WAV 文件".to_owned());
    }
    let mut cursor = 12;
    let mut sample_rate = 0_u32;
    let mut channels = 1_u16;
    let mut bits = 16_u16;
    let mut payload: Option<&[u8]> = None;

    while cursor + 8 <= bytes.len() {
        let id = &bytes[cursor..cursor + 4];
        let size = le_u32(bytes, cursor + 4).unwrap_or(0) as usize;
        let body = cursor + 8;
        let end = (body + size).min(bytes.len());
        if id == b"fmt " {
            if end < body + 16 {
                return Err("fmt 块长度不足".to_owned());
            }
            let format = le_u16(bytes, body).unwrap_or(0);
            if format != 1 {
                return Err(format!("仅支持未压缩 PCM（format=1），当前为 {format}"));
            }
            channels = le_u16(bytes, body + 2).unwrap_or(1).max(1);
            sample_rate = le_u32(bytes, body + 4).unwrap_or(0);
            bits = le_u16(bytes, body + 14).unwrap_or(16);
        } else if id == b"data" {
            payload = Some(&bytes[body..end]);
        }
        // 块按偶数字节对齐。
        cursor = body + size + (size & 1);
    }

    let payload = payload.ok_or_else(|| "WAV 缺少 data 块".to_owned())?;
    if bits != 16 {
        return Err(format!("仅支持 16-bit PCM，当前为 {bits}-bit"));
    }
    if sample_rate == 0 {
        return Err("WAV 未声明采样率".to_owned());
    }

    let stride = 2 * channels as usize;
    let mut mono = Vec::with_capacity(payload.len() / stride.max(1));
    for frame in payload.chunks_exact(stride) {
        let mut sum = 0.0_f32;
        for channel in 0..channels as usize {
            let at = channel * 2;
            let raw = i16::from_le_bytes([frame[at], frame[at + 1]]);
            sum += f32::from(raw);
        }
        mono.push(sum / f32::from(channels) / 32768.0);
    }
    Ok((mono, sample_rate))
}

/// 从文件读取并解析 WAV。
///
/// # Errors
///
/// 文件不存在、读取失败或格式不受支持时返回错误。
pub fn load_wav(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    decode_wav(&bytes)
}

/// 把单声道浮点采样编码成 16-bit PCM 的 WAV。
///
/// 与 [`decode_wav`] 成对存在：内置语音要落盘进数据集库，就必须写出解码器自己
/// 认得的格式。刻意只支持一种最简单的排布（单声道、16-bit、无附加块），因为
/// 唯一的消费者就是本项目自己的解码器。
pub fn encode_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // 未压缩 PCM
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // 单声道
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // 字节率
    bytes.extend_from_slice(&2_u16.to_le_bytes()); // 块对齐
    bytes.extend_from_slice(&16_u16.to_le_bytes()); // 位深
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        // 超范围要夹住而不是回绕：回绕会把一个响亮的正峰翻成负峰，听起来是爆音；
        // 夹住最多只是削顶，听感上温和得多。
        //
        // 乘 32768 而不是 32767：解码端按 32768 归一化，两端必须对称。用 32767 时
        // 每个采样都会被系统性地读小 1/32768，往返误差从半格涨到一格半。
        let scaled = (sample.clamp(-1.0, 1.0) * 32_768.0).round();
        let value = scaled.clamp(-32_768.0, 32_767.0) as i16;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

// ---------------------------------------------------------------- 特征提取

/// Goertzel 单频能量，避免为 24 个子带引入一整个 FFT 实现。
fn goertzel(frame: &[f32], freq: f32, sample_rate: f32) -> f32 {
    let omega = 2.0 * std::f32::consts::PI * freq / sample_rate;
    let coeff = 2.0 * omega.cos();
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    for &value in frame {
        let s0 = value + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt()
}

/// 子带中心频率，对数分布覆盖 100 Hz 到 3.6 kHz。
fn band_frequencies(sample_rate: u32) -> [f32; BANDS] {
    let nyquist = sample_rate as f32 / 2.0;
    let low = 100.0_f32;
    let high = 3600.0_f32.min(nyquist * 0.9);
    let mut freqs = [0.0_f32; BANDS];
    for (index, freq) in freqs.iter_mut().enumerate() {
        let t = index as f32 / (BANDS - 1) as f32;
        *freq = low * (high / low).powf(t);
    }
    freqs
}

/// 自相关法估计基频；不足以判为周期时返回 `None`。
///
/// 取**最早达到峰值 85% 的滞后**，而不是全局最大值。周期信号在 `T`、`2T`、`3T`
/// 处的自相关几乎一样高，argmax 很容易落到 `2T` 上，于是估计出的频率只剩一半——
/// 实测过：同一位说话人两段音频被判成 201 Hz 与 168 Hz，而它本该稳定在 210 Hz。
fn estimate_f0(frame: &[f32], sample_rate: f32, min_hz: f32, max_hz: f32) -> Option<f32> {
    let energy = frame.iter().map(|value| value * value).sum::<f32>();
    if energy <= f32::EPSILON {
        return None;
    }
    let min_lag = (sample_rate / max_hz) as usize;
    let max_lag = ((sample_rate / min_hz) as usize).min(frame.len() / 2);
    if max_lag <= min_lag + 1 {
        return None;
    }
    let mut scores: Vec<(usize, f32)> = Vec::with_capacity(max_lag - min_lag + 1);
    let mut best = 0.0_f32;
    for lag in min_lag..=max_lag {
        let mut sum = 0.0_f32;
        for index in 0..(frame.len() - lag) {
            sum += frame[index] * frame[index + lag];
        }
        let score = sum / (frame.len() - lag) as f32;
        best = best.max(score);
        scores.push((lag, score));
    }
    // 周期性判据：自相关峰须明显高于平均能量，否则是噪声或清音。
    let mean_energy = energy / frame.len() as f32;
    if best < mean_energy * 0.35 {
        return None;
    }
    let threshold = best * 0.85;
    let lag = scores
        .iter()
        .find(|(_, score)| *score >= threshold)
        .map(|(lag, _)| *lag)?;
    Some(sample_rate / lag as f32)
}

/// 子带能量的倒谱系数（DCT），即去掉增益后的频谱包络形状。
///
/// 直接拿 24 个子带能量做特征的问题在于：音量一变大，所有分量一起变，
/// 同一个人的两段录音就会被判得很远。倒谱先取对数再变换，其中 c0 承载
/// 总能量、后续系数只描述包络形状；这里从 c1 起算，于是特征对增益不敏感，
/// 只对声道形状（共振峰位置）敏感——这才是声纹。
fn cepstrum(bands: &[f32; BANDS]) -> [f32; CEPSTRUM_DIMS] {
    let total = bands.iter().sum::<f32>();
    let mut log = [0.0_f32; BANDS];
    if total > f32::EPSILON {
        for (slot, value) in log.iter_mut().zip(bands) {
            *slot = (value / total + 1e-6).ln();
        }
    }
    let mut coeffs = [0.0_f32; CEPSTRUM_DIMS];
    for (index, coeff) in coeffs.iter_mut().enumerate() {
        let order = (index + 1) as f32;
        let mut sum = 0.0_f32;
        for (band, value) in log.iter().enumerate() {
            sum +=
                value * (std::f32::consts::PI * order * (band as f32 + 0.5) / BANDS as f32).cos();
        }
        // 乘 3 是量纲对齐：倒谱系数通常只有 ±0.5，与后面 0..1 的统计量
        // 放一起时会被归一化压到无足轻重。
        *coeff = sum / BANDS as f32 * 3.0;
    }
    coeffs
}

/// 逐维中位数。
///
/// 倒谱不用全段平均谱算，而先逐帧算再取中位数：平均谱会被占主导的元音帧
/// 拉走，中位数只认「中间那个元音」，同一人换了内容也不至于整体漂移。
fn median_cepstrum(frames: &[[f32; CEPSTRUM_DIMS]]) -> [f32; CEPSTRUM_DIMS] {
    let mut out = [0.0_f32; CEPSTRUM_DIMS];
    if frames.is_empty() {
        return out;
    }
    for dim in 0..CEPSTRUM_DIMS {
        let mut values: Vec<f32> = frames.iter().map(|coeffs| coeffs[dim]).collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out[dim] = values[values.len() / 2];
    }
    out
}

/// 能量包络的自相关峰值，反映音节节奏的周期性。
fn rhythm_score(envelope: &[f32]) -> f32 {
    if envelope.len() < 6 {
        return 0.0;
    }
    let mean = envelope.iter().sum::<f32>() / envelope.len() as f32;
    let centered: Vec<f32> = envelope.iter().map(|value| value - mean).collect();
    let energy = centered.iter().map(|value| value * value).sum::<f32>();
    if energy <= f32::EPSILON {
        return 0.0;
    }
    let mut best = 0.0_f32;
    for lag in 2..(envelope.len() / 2).max(3) {
        let mut sum = 0.0_f32;
        for index in 0..(centered.len() - lag) {
            sum += centered[index] * centered[index + lag];
        }
        best = best.max((sum / energy).clamp(0.0, 1.0));
    }
    best
}

/// 从单声道样本提取声纹特征。
pub fn extract_features(samples: &[f32], sample_rate: u32) -> VoiceFeatures {
    let sr = sample_rate.max(1) as f32;
    let freqs = band_frequencies(sample_rate);
    let mut band_energy = [0.0_f32; BANDS];
    let mut frame_bands: Vec<[f32; BANDS]> = Vec::new();
    let mut envelope = Vec::new();
    let mut f0_values = Vec::new();
    let mut voiced_frames = 0_usize;
    let mut total_frames = 0_usize;

    if samples.len() >= FRAME {
        let mut start = 0;
        while start + FRAME <= samples.len() {
            let frame = &samples[start..start + FRAME];
            let energy = frame.iter().map(|value| value * value).sum::<f32>().sqrt();
            envelope.push(energy);
            total_frames += 1;

            if let Some(f0) = estimate_f0(frame, sr, 60.0, 400.0) {
                f0_values.push(f0);
                voiced_frames += 1;
                // 只对浊音帧累计频谱：清音帧的频谱接近噪声，平均进去会把
                // 说话人的共振峰抹平。
                let mut bands = [0.0_f32; BANDS];
                for (slot, freq) in bands.iter_mut().zip(freqs) {
                    *slot = goertzel(frame, freq, sr);
                }
                for (total, value) in band_energy.iter_mut().zip(&bands) {
                    *total += value;
                }
                frame_bands.push(bands);
            }
            start += HOP;
        }
    }

    let voiced = voiced_frames.max(1) as f32;
    for band in &mut band_energy {
        *band /= voiced;
    }
    let total_energy = band_energy.iter().sum::<f32>().max(f32::EPSILON);

    let f0_mean = if f0_values.is_empty() {
        0.0
    } else {
        f0_values.iter().sum::<f32>() / f0_values.len() as f32
    };
    let f0_std = if f0_values.len() < 2 {
        0.0
    } else {
        let variance = f0_values
            .iter()
            .map(|value| (value - f0_mean).powi(2))
            .sum::<f32>()
            / f0_values.len() as f32;
        variance.sqrt()
    };
    let voiced_ratio = if total_frames == 0 {
        0.0
    } else {
        voiced_frames as f32 / total_frames as f32
    };

    // 频谱质心与三档能量占比，用于可视化通道。
    let mut centroid = 0.0_f32;
    let mut low_share = 0.0_f32;
    let mut mid_share = 0.0_f32;
    let mut high_share = 0.0_f32;
    for (band, freq) in band_energy.iter().zip(freqs) {
        centroid += freq * band;
        if freq < 300.0 {
            low_share += band;
        } else if freq < 900.0 {
            mid_share += band;
        } else {
            high_share += band;
        }
    }
    centroid = (centroid / total_energy / 3600.0).clamp(0.0, 1.0);
    let rhythm = rhythm_score(&envelope);

    let mut vector = Vec::with_capacity(VECTOR_DIMS);
    let log_total = (total_energy + 1.0).ln() / 10.0;
    let frame_cepstra: Vec<[f32; CEPSTRUM_DIMS]> = frame_bands.iter().map(cepstrum).collect();
    for coeff in median_cepstrum(&frame_cepstra) {
        vector.push(coeff);
    }
    // 基频乘 2.5 提高权重：它在 15 维里只占一维，而实验显示同一人跨话语最稳定
    // 的量正是 F0；不放大就会被 8 维倒谱淹没，导致「乙的两段」比「甲与丁」还远。
    vector.push((f0_mean / 400.0).clamp(0.0, 1.0) * 2.5);
    vector.push((f0_std / 60.0).clamp(0.0, 1.0));
    vector.push(voiced_ratio);
    vector.push(centroid);
    vector.push(rhythm);
    vector.push(log_total.clamp(0.0, 1.0));
    vector.push((samples.len() as f32 / sr).clamp(0.0, 2.0) / 2.0);
    normalize(&mut vector);

    let channels = [
        low_share / total_energy,
        mid_share / total_energy,
        high_share / total_energy,
        centroid,
        rhythm,
    ]
    .map(|value| 0.35 + 0.65 * value.clamp(0.0, 1.0));

    VoiceFeatures {
        vector,
        channels,
        f0_hz: f0_mean,
        voiced_ratio,
        duration_s: samples.len() as f32 / sr,
    }
}

/// 从 WAV 文件提取特征。
///
/// # Errors
///
/// 文件读取或解码失败时返回错误。
pub fn extract_features_from_path(path: &Path) -> Result<VoiceFeatures, String> {
    let (samples, sample_rate) = load_wav(path)?;
    Ok(extract_features(&samples, sample_rate))
}

// ---------------------------------------------------------------- 仿真

/// 构建一个只含听觉与语言通路的实例。
fn build_instance(seed: u64) -> (App, BrainHandles) {
    new_brain(BrainConfig {
        seed,
        // 面孔斑块与视觉皮层不参与声纹判定，关到 0 以免拖慢双实例仿真。
        cortical: 0,
        face_patch: 0,
        auditory: 4,
        language: 4,
        interneurons: true,
        ..BrainConfig::default()
    })
}

/// 听觉嵌入涉及的全部神经元：A1 在前，A2 在后。
fn auditory_entities(handles: &BrainHandles) -> Vec<Entity> {
    handles
        .a1
        .iter()
        .chain(handles.a2.iter())
        .copied()
        .collect()
}

/// 在当前实例上呈现一段语音特征，返回听觉签名。
fn present(app: &mut App, handles: &BrainHandles, features: &VoiceFeatures) -> VoiceSignature {
    reset_fast_state(app);
    let before_total = total_spikes(app);
    let start_tick = crate::sim::current_tick(app);

    let entities = auditory_entities(handles);
    let baseline = snapshot_counts(app, &entities);
    let channels: Vec<(Feature, f32)> = VOICE_CHANNELS
        .iter()
        .copied()
        .zip(features.channels)
        .collect();

    present_channels(app, Modality::Audition, &channels, PRESENT_TICKS);

    let region_traces = [
        observe::region_trace(app.world_mut(), Region::Cortex(CorticalArea::A1)),
        observe::region_trace(app.world_mut(), Region::Cortex(CorticalArea::A2)),
    ];
    let embedding = embedding_since(app, &entities, &baseline, start_tick, PRESENT_TICKS);
    let total = total_spikes(app).saturating_sub(before_total);

    VoiceSignature {
        features: features.vector.clone(),
        embedding,
        region_traces,
        total_spikes: total,
    }
}

/// 用 Brain Ark 仿真把单个音频特征转化为声纹签名（新建实例）。
pub fn simulate(features: &VoiceFeatures, seed: u64) -> VoiceSignature {
    let (mut app, handles) = build_instance(seed);
    present(&mut app, &handles, features)
}

/// 在**同一初始条件**的两个受控实例上分别呈现两段音频。
///
/// 与面孔比对同理：单实例先后呈现会带入序效应，使「同一人」的两段音频
/// 反而比「不同人」更不相似。
pub fn simulate_pair(
    a: &VoiceFeatures,
    b: &VoiceFeatures,
    seed: u64,
) -> (VoiceSignature, VoiceSignature) {
    let (mut app_a, handles_a) = build_instance(seed);
    let first = present(&mut app_a, &handles_a, a);
    let (mut app_b, handles_b) = build_instance(seed);
    let second = present(&mut app_b, &handles_b, b);
    (first, second)
}

/// 比较两个声纹签名。
pub fn compare(a: &VoiceSignature, b: &VoiceSignature) -> VoiceComparison {
    let simulation_similarity = similarity_from_distance(
        mean_abs_distance(&a.embedding, &b.embedding),
        EMBEDDING_SCALE,
    );
    let spectrum_similarity =
        similarity_from_distance(mean_abs_distance(&a.features, &b.features), SPECTRUM_SCALE);
    // 与面孔模块一致：特征可分性高于嵌入，故特征权重更大，嵌入仍参与。
    let fused_similarity = 0.4 * simulation_similarity + 0.6 * spectrum_similarity;
    VoiceComparison {
        simulation_similarity,
        spectrum_similarity,
        fused_similarity,
        verdict: if fused_similarity >= SAME_SPEAKER_THRESHOLD {
            SpeakerVerdict::SameSpeaker
        } else {
            SpeakerVerdict::DifferentSpeaker
        },
    }
}
