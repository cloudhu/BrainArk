//! 身份比对测试：确定性、否定用例（异人必须判为异人）与有裕度的分离。

use brain_ark_viz::face::{
    FaceFeatures, SAME_PERSON_THRESHOLD, Verdict, compare, extract_features_from_image,
    simulate_pair,
};
use image::{DynamicImage, GrayImage, Luma};

fn ellipse(img: &mut GrayImage, cx: i32, cy: i32, rx: i32, ry: i32, value: u8, background: u8) {
    for y in (cy - ry)..=(cy + ry) {
        for x in (cx - rx)..=(cx + rx) {
            if x < 0 || y < 0 || x >= 112 || y >= 112 {
                continue;
            }
            let nx = f64::from(x - cx) / f64::from(rx.max(1));
            let ny = f64::from(y - cy) / f64::from(ry.max(1));
            if nx * nx + ny * ny <= 1.0 {
                let filled = if value > background {
                    value
                } else {
                    background
                };
                img.put_pixel(x as u32, y as u32, Luma([filled]));
            }
        }
    }
}

/// 合成人脸：身份决定五官布局，variation 给出同身份的轻微抖动。
fn face(identity: usize, variation: u32) -> DynamicImage {
    let background = 50;
    let mut img = GrayImage::from_pixel(112, 112, Luma([background]));
    let jitter =
        |k: u32| -> i32 { (variation.wrapping_mul(5).wrapping_add(k) % 3).cast_signed() - 1 };

    let eye_dx = [24, 7, 17, 10][identity];
    let eye_y = [30, 46, 38, 52][identity];
    let eye_r = [6, 3, 5, 4][identity];
    let mouth_y = [88, 62, 76, 56][identity];
    let mouth_w = [22, 7, 16, 10][identity];

    ellipse(&mut img, 56, 56, 38, 48, 95, background);
    ellipse(
        &mut img,
        56 - eye_dx + jitter(1),
        eye_y + jitter(2),
        eye_r,
        eye_r - 1,
        215,
        background,
    );
    ellipse(
        &mut img,
        56 + eye_dx + jitter(3),
        eye_y + jitter(4),
        eye_r,
        eye_r - 1,
        215,
        background,
    );
    ellipse(&mut img, 56 + jitter(5), 62, 3, 9, 175, background);
    ellipse(
        &mut img,
        56 + jitter(6),
        mouth_y,
        mouth_w,
        3,
        195,
        background,
    );
    DynamicImage::ImageLuma8(img)
}

fn signature(features: &FaceFeatures) -> brain_ark_viz::face::FaceSignature {
    brain_ark_viz::face::simulate(features, 42)
}

#[test]
fn features_are_deterministic_and_normalized() {
    let image = face(2, 0);
    let a = extract_features_from_image(&image);
    let b = extract_features_from_image(&image);

    assert_eq!(a.vector.len(), 90);
    assert_eq!(a.vector, b.vector);
    assert!(
        a.channels
            .iter()
            .zip(b.channels)
            .all(|(x, y)| (x - y).abs() < 1e-6)
    );
    let norm = a
        .vector
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
    assert!(a.channels.iter().all(|value| (0.35..=1.0).contains(value)));
}

#[test]
fn identical_image_is_same_person() {
    let features = extract_features_from_image(&face(1, 0));
    let (a, b) = simulate_pair(&features, &features, 42);
    let result = compare(&a, &b);

    assert!((result.fused_similarity - 1.0).abs() < 1e-4, "{result:?}");
    assert_eq!(result.verdict, Verdict::SamePerson);
}

#[test]
fn different_faces_are_different_people() {
    // 眼距 24 对 7、嘴宽 22 对 7：正常人眼可辨的两个不同人。
    let left = extract_features_from_image(&face(0, 0));
    let right = extract_features_from_image(&face(1, 0));
    let (a, b) = simulate_pair(&left, &right, 42);
    let result = compare(&a, &b);

    assert_eq!(
        result.verdict,
        Verdict::DifferentPerson,
        "两张明显不同的脸被判为同一人：{result:?}"
    );
    assert!(
        result.fused_similarity < SAME_PERSON_THRESHOLD - 0.05,
        "判定正确但没有裕度：{result:?}"
    );
}

#[test]
fn same_identity_scores_higher_than_different() {
    let a = extract_features_from_image(&face(2, 0));
    let a_variant = extract_features_from_image(&face(2, 1));
    let other = extract_features_from_image(&face(3, 0));

    let (sa, sa_variant) = simulate_pair(&a, &a_variant, 42);
    let (sa_again, so) = simulate_pair(&a, &other, 42);

    let same = compare(&sa, &sa_variant).fused_similarity;
    let different = compare(&sa_again, &so).fused_similarity;

    // 发放数是整数，量化噪声把可达裕度限制在 0.2 附近；要求 0.15 已足以
    // 保证阈值两侧不重叠，而修复前的同类断言只要求 0.0007 的差。
    assert!(
        same > different + 0.15,
        "同人 {same:.4} 与异人 {different:.4} 区分度不足"
    );
    assert_eq!(compare(&sa, &sa_variant).verdict, Verdict::SamePerson);
    assert_eq!(compare(&sa_again, &so).verdict, Verdict::DifferentPerson);
}

#[test]
fn inverted_image_scores_lower() {
    let original = extract_features_from_image(&face(0, 0));
    let inverted_image = face(0, 0);
    let mut rgba = inverted_image.to_luma8();
    for pixel in rgba.pixels_mut() {
        pixel[0] = 255 - pixel[0];
    }
    let inverted = extract_features_from_image(&DynamicImage::ImageLuma8(rgba));

    let (sa, sb) = simulate_pair(&original, &inverted, 42);
    let result = compare(&sa, &sb);
    assert!(
        result.fused_similarity < SAME_PERSON_THRESHOLD,
        "负片被判为同一人：{result:?}"
    );
}

#[test]
fn simulation_produces_nonempty_embedding() {
    let features = extract_features_from_image(&face(1, 0));
    let result = signature(&features);
    assert_eq!(result.embedding.len(), 60);
    assert_eq!(result.patch_traces.len(), 5);
    assert!(result.total_spikes > 0);
}
