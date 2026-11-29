//! 阈值标定：合成身份集上测量同人/异人相似度分布。

use brain_ark_viz::face::{compare, extract_features_from_image, simulate_pair_with};
use image::{DynamicImage, GrayImage, Luma};

fn ellipse(img: &mut GrayImage, cx: i32, cy: i32, rx: i32, ry: i32, value: u8, bg: u8) {
    for y in (cy - ry)..=(cy + ry) {
        for x in (cx - rx)..=(cx + rx) {
            if x < 0 || y < 0 || x >= 96 || y >= 96 {
                continue;
            }
            let nx = f64::from(x - cx) / f64::from(rx.max(1));
            let ny = f64::from(y - cy) / f64::from(ry.max(1));
            if nx * nx + ny * ny <= 1.0 {
                let v = if value > bg { value } else { bg };
                img.put_pixel(x as u32, y as u32, Luma([v]));
            }
        }
    }
}

/// 不同身份 = 五官布局不同；同身份不同样本 = 亚像素抖动与亮度微变。
fn sample(identity: u32, variation: u32) -> DynamicImage {
    let bg = 45 + (identity % 4) as u8 * 6;
    let mut img = GrayImage::from_pixel(96, 96, Luma([bg]));
    let jitter =
        |k: u32| -> i32 { (variation.wrapping_mul(11).wrapping_add(k * 7) % 3).cast_signed() - 1 };

    let eye_dx = [22, 8, 16, 11, 19, 6][identity as usize % 6];
    let eye_y = [24, 40, 32, 44, 28, 36][identity as usize % 6];
    let eye_r = [6, 3, 5, 4, 6, 3][identity as usize % 6];
    let nose_y = [52, 44, 48, 40, 54, 46][identity as usize % 6];
    let mouth_y = [76, 56, 66, 50, 70, 60][identity as usize % 6];
    let mouth_w = [20, 7, 14, 9, 17, 6][identity as usize % 6];

    ellipse(&mut img, 48, 48, 31, 39, 95, bg);
    ellipse(
        &mut img,
        48 - eye_dx + jitter(1),
        eye_y + jitter(2),
        eye_r,
        eye_r - 1,
        215,
        bg,
    );
    ellipse(
        &mut img,
        48 + eye_dx + jitter(3),
        eye_y + jitter(4),
        eye_r,
        eye_r - 1,
        215,
        bg,
    );
    ellipse(&mut img, 48 + jitter(5), nose_y, 3, 7, 175, bg);
    ellipse(&mut img, 48 + jitter(6), mouth_y, mouth_w, 3, 195, bg);
    DynamicImage::ImageLuma8(img)
}

fn main() {
    let identities = 6_u32;
    let variations = 3_u32;
    let mut samples = Vec::new();
    for identity in 0..identities {
        for variation in 0..variations {
            let features = extract_features_from_image(&sample(identity, variation));
            samples.push((identity, features));
        }
    }

    // 消融对照：同一批样本、同一阈值扫描，只切换抑制性中间神经元。
    for interneurons in [false, true] {
        println!("========== interneurons={interneurons} ==========");
        evaluate(&samples, interneurons);
        println!();
    }
}

fn evaluate(samples: &[(u32, brain_ark_viz::face::FaceFeatures)], interneurons: bool) {
    let mut same = Vec::new();
    let mut diff = Vec::new();
    let mut d_img_same = Vec::new();
    let mut d_img_diff = Vec::new();
    let mut d_sim_same = Vec::new();
    let mut d_sim_diff = Vec::new();
    for i in 0..samples.len() {
        for j in (i + 1)..samples.len() {
            let (sa, sb) = simulate_pair_with(&samples[i].1, &samples[j].1, 42, interneurons);
            let result = compare(&sa, &sb);
            let l1 = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
            };
            let same_identity = samples[i].0 == samples[j].0;
            if same_identity {
                same.push(result.fused_similarity);
                d_img_same.push(l1(&sa.features, &sb.features));
                d_sim_same.push(l1(&sa.embedding, &sb.embedding));
            } else {
                diff.push(result.fused_similarity);
                d_img_diff.push(l1(&sa.features, &sb.features));
                d_sim_diff.push(l1(&sa.embedding, &sb.embedding));
            }
        }
    }

    let summarize = |v: &[f32]| {
        if v.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let min = v.iter().copied().fold(f32::INFINITY, f32::min);
        let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        (mean, min, max)
    };

    let (sm, smin, smax) = summarize(&same);
    let (dm, dmin, dmax) = summarize(&diff);
    println!(
        "same  n={} mean={sm:.4} min={smin:.4} max={smax:.4}",
        same.len()
    );
    println!(
        "diff  n={} mean={dm:.4} min={dmin:.4} max={dmax:.4}",
        diff.len()
    );

    println!(
        "L1 image: same mean={:.4} max={:.4} | diff mean={:.4} min={:.4}",
        d_img_same.iter().sum::<f32>() / d_img_same.len() as f32,
        d_img_same.iter().copied().fold(0.0f32, f32::max),
        d_img_diff.iter().sum::<f32>() / d_img_diff.len() as f32,
        d_img_diff.iter().copied().fold(f32::MAX, f32::min)
    );
    println!(
        "L1 embed: same mean={:.4} max={:.4} | diff mean={:.4} min={:.4}  ratio={:.2}",
        d_sim_same.iter().sum::<f32>() / d_sim_same.len() as f32,
        d_sim_same.iter().copied().fold(0.0f32, f32::max),
        d_sim_diff.iter().sum::<f32>() / d_sim_diff.len() as f32,
        d_sim_diff.iter().copied().fold(f32::MAX, f32::min),
        (d_sim_diff.iter().sum::<f32>() / d_sim_same.iter().sum::<f32>()).max(0.0)
    );

    println!("threshold sweep:");
    for threshold in [0.62_f32, 0.66, 0.70, 0.75, 0.80, 0.85, 0.88] {
        let tp = same.iter().filter(|v| **v >= threshold).count();
        let fp = diff.iter().filter(|v| **v >= threshold).count();
        println!(
            "  t={threshold:.2} TPR={:.3} FPR={:.3}",
            tp as f32 / same.len().max(1) as f32,
            fp as f32 / diff.len().max(1) as f32
        );
    }
}

#[allow(dead_code)]
fn dump() {}
