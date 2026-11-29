//! 把内置样例人脸落盘，并预跑四组比对给出预期结论。
//!
//! 运行：`cargo run -p brain-ark-viz --example make_demo`
//!
//! 产出 `demo_faces/` 下四张 PNG。它们与界面图片库里的内置样例是同一批图，
//! 因此这里打印的相似度应当与界面里点出来的数字完全一致——不一致就说明
//! 有人改了 `samples` 却没重跑标定。

use std::path::Path;

use brain_ark_viz::face::{
    SAME_PERSON_THRESHOLD, Verdict, compare, extract_features_from_image, simulate_pair,
};
use brain_ark_viz::samples::{SAMPLES, sample_face, upscaled};

/// 落盘尺寸：内置画布 112px，放大三倍后观感接近缩略图。
const DISPLAY_SCALE: u32 = 3;

fn save(image: &image::DynamicImage, dir: &Path, name: &str) -> String {
    let path = dir.join(name);
    upscaled(image, DISPLAY_SCALE)
        .save(&path)
        .unwrap_or_else(|error| panic!("写入 {} 失败：{error}", path.display()));
    path.display().to_string()
}

fn score(left: &image::DynamicImage, right: &image::DynamicImage) -> (f32, Verdict) {
    let features_left = extract_features_from_image(left);
    let features_right = extract_features_from_image(right);
    let (signature_left, signature_right) = simulate_pair(&features_left, &features_right, 42);
    let result = compare(&signature_left, &signature_right);
    (result.fused_similarity, result.verdict)
}

fn main() {
    let dir = Path::new("demo_faces");
    std::fs::create_dir_all(dir).expect("创建 demo_faces 目录失败");

    let mut images = Vec::new();
    println!("落盘内置样例：");
    for sample in SAMPLES {
        let image = sample_face(sample.identity, sample.variation);
        let path = save(&image, dir, sample.file_name);
        println!("  {:<14} -> {path}", sample.label);
        images.push(image);
    }

    println!(
        "\n预期结论（判定阈值 {:.0}%）：",
        SAME_PERSON_THRESHOLD * 100.0
    );
    let pairs = [
        (0_usize, 1_usize, "甲正面 vs 甲微变 —— 应判「同一人」"),
        (0, 2, "甲正面 vs 乙正面 —— 应判「不同人」"),
        (0, 3, "甲正面 vs 丙正面 —— 应判「不同人」"),
        (2, 3, "乙正面 vs 丙正面 —— 应判「不同人」"),
    ];
    for (left, right, description) in pairs {
        let (fused, verdict) = score(&images[left], &images[right]);
        let text = match verdict {
            Verdict::SamePerson => "同一人",
            Verdict::DifferentPerson => "不同人",
        };
        println!("  {description}：{:.1}% -> {text}", fused * 100.0);
    }
}
