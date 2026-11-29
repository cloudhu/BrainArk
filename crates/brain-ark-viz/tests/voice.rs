//! 声纹测试：确定性、否定用例（不同人必须判为不同人）、有裕度的分离，以及 WAV 解析的失败路径。
//!
//! 断言里同时钉住「同类最低分」与「异类最高分」。只断言方向（同类 > 异类）是不够的：
//! 两者都塌到 0.5 附近时方向仍成立，但阈值已经毫无意义，界面会开始随机给结论。

use brain_ark_viz::voice::{
    SAME_SPEAKER_THRESHOLD, SYNTH_SAMPLE_RATE, SpeakerVerdict, VOICE_SAMPLES, VoiceComparison,
    VoiceFeatures, compare, decode_wav, extract_features, simulate, simulate_pair, synthesize,
};

fn features_of(index: usize) -> VoiceFeatures {
    let sample = &VOICE_SAMPLES[index];
    let pcm = synthesize(sample.speaker, sample.utterance);
    extract_features(&pcm, SYNTH_SAMPLE_RATE)
}

/// 逐个浮点按位比较。确定性断言要的是「一个 bit 都不差」，用容差反而会漏掉
/// 舍入路径上的变化；`assert_eq!` 直接比 `Vec<f32>` 会触发浮点比较的 lint。
fn assert_bits_equal(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what} 长度不同");
    for (index, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}[{index}] 不一致：{x} vs {y}"
        );
    }
}

fn compare_indices(a: usize, b: usize) -> VoiceComparison {
    let (first, second) = simulate_pair(&features_of(a), &features_of(b), 42);
    compare(&first, &second)
}

#[test]
fn synthesis_is_deterministic_and_bounded() {
    let a = synthesize(0, 0);
    let b = synthesize(0, 0);
    assert_eq!(a, b, "同样的说话人与话语必须产生同样的波形");
    assert!(a.len() > SYNTH_SAMPLE_RATE as usize / 2, "语音过短");
    assert!(
        a.iter().all(|value| (-1.0..=1.0).contains(value)),
        "采样值越界"
    );
    assert!(
        synthesize(0, 0) != synthesize(1, 0),
        "不同说话人产生了相同波形"
    );
}

#[test]
fn features_are_deterministic_and_plausible() {
    let a = features_of(0);
    let b = features_of(0);
    assert_bits_equal(&a.vector, &b.vector, "特征向量");
    assert_bits_equal(&a.channels, &b.channels, "通道强度");
    assert!(
        (80.0..=300.0).contains(&a.f0_hz),
        "基频估计不落在人声范围：{}",
        a.f0_hz
    );
    assert!(a.voiced_ratio > 0.3, "浊音比例过低：{}", a.voiced_ratio);
    assert!(
        a.channels.iter().all(|value| (0.0..=1.0).contains(value)),
        "通道强度越界：{:?}",
        a.channels
    );
}

/// 同一说话人的任意两段语音都必须判为同一人。
#[test]
fn same_speaker_is_judged_same() {
    for (i, left) in VOICE_SAMPLES.iter().enumerate() {
        for (j, right) in VOICE_SAMPLES.iter().enumerate().skip(i + 1) {
            if left.speaker != right.speaker {
                continue;
            }
            let comparison = compare_indices(i, j);
            assert_eq!(
                comparison.verdict,
                SpeakerVerdict::SameSpeaker,
                "{} vs {} 融合相似度 {:.3} 低于阈值 {SAME_SPEAKER_THRESHOLD}",
                left.label,
                right.label,
                comparison.fused_similarity
            );
        }
    }
}

/// 不同说话人的任意两段语音都必须判为不同人——这是否定用例，缺了它，
/// 一个「永远返回同一人」的实现也能让上面那条测试通过。
#[test]
fn different_speakers_are_judged_different() {
    for (i, left) in VOICE_SAMPLES.iter().enumerate() {
        for (j, right) in VOICE_SAMPLES.iter().enumerate().skip(i + 1) {
            if left.speaker == right.speaker {
                continue;
            }
            let comparison = compare_indices(i, j);
            assert_eq!(
                comparison.verdict,
                SpeakerVerdict::DifferentSpeaker,
                "{} vs {} 融合相似度 {:.3} 达到阈值 {SAME_SPEAKER_THRESHOLD}",
                left.label,
                right.label,
                comparison.fused_similarity
            );
        }
    }
}

/// 分离要有裕度，而不是刚好跨过阈值。
#[test]
fn separation_keeps_a_margin() {
    let mut lowest_same = f32::MAX;
    let mut highest_different = f32::MIN;
    for (i, left) in VOICE_SAMPLES.iter().enumerate() {
        for (j, right) in VOICE_SAMPLES.iter().enumerate().skip(i + 1) {
            let comparison = compare_indices(i, j);
            if left.speaker == right.speaker {
                lowest_same = lowest_same.min(comparison.fused_similarity);
            } else {
                highest_different = highest_different.max(comparison.fused_similarity);
            }
        }
    }
    let margin = lowest_same - highest_different;
    assert!(
        margin > 0.15,
        "同类最低 {lowest_same:.3}，异类最高 {highest_different:.3}，裕度只有 {margin:.3}"
    );
    // 阈值必须真的落在两群之间，否则界面上的判定与这条测试就不是同一件事。
    assert!(highest_different < SAME_SPEAKER_THRESHOLD);
    assert!(SAME_SPEAKER_THRESHOLD < lowest_same);
}

#[test]
fn signature_is_not_empty() {
    let signature = simulate(&features_of(0), 42);
    assert!(!signature.embedding.is_empty());
    assert!(signature.features.iter().all(|value| value.is_finite()));
    assert!(signature.total_spikes > 0, "呈现语音时没有任何脉冲");
}

#[test]
fn decode_rejects_malformed_input() {
    assert!(decode_wav(b"").is_err());
    assert!(decode_wav(b"not a wav file at all, definitely not").is_err());
    // RIFF/WAVE 头正确但缺 data 块。
    let mut header = Vec::new();
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&36_u32.to_le_bytes());
    header.extend_from_slice(b"WAVE");
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&16_u32.to_le_bytes());
    header.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    header.extend_from_slice(&1_u16.to_le_bytes()); // 单声道
    header.extend_from_slice(&8000_u32.to_le_bytes());
    header.extend_from_slice(&16000_u32.to_le_bytes());
    header.extend_from_slice(&2_u16.to_le_bytes());
    header.extend_from_slice(&16_u16.to_le_bytes());
    assert!(decode_wav(&header).is_err(), "缺少 data 块却解析成功");
}

#[test]
fn decode_reads_sixteen_bit_pcm() {
    let samples: [i16; 4] = [0, 16384, -16384, 32767];
    let mut bytes = Vec::new();
    let data_len = (samples.len() * 2) as u32;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&8000_u32.to_le_bytes());
    bytes.extend_from_slice(&16000_u32.to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }

    let (decoded, rate) = decode_wav(&bytes).expect("合法 PCM 应能解析");
    assert_eq!(rate, 8000);
    assert_eq!(decoded.len(), samples.len());
    for (value, expected) in decoded.iter().zip(samples) {
        assert!(
            (value - f32::from(expected) / 32768.0).abs() < 1e-6,
            "采样值还原错误：{value} vs {expected}"
        );
    }
}
