//! 内置演示人脸：纯合成、完全确定性，界面无需任何外部素材即可演示。
//!
//! 生成器是**单一真相源**：界面里的样例、`examples/make_demo.rs` 落盘的 PNG、
//! 以及 `tests/face.rs` 的断言，全部调用 [`sample_face`]，因此界面显示的相似度
//! 能与 `cargo test` 的结果逐位对上。改这里等于同时改三处，请配合重跑标定。

use image::{DynamicImage, GrayImage, Luma, imageops::FilterType};

/// 合成画布边长（像素）。刻意保持小尺寸：特征提取只看归一化几何量，与分辨率无关。
pub const CANVAS: u32 = 112;

const BACKGROUND: u8 = 50;

/// 一个内置样例。同一 `identity` 配不同 `variation`，即同一人的不同姿态。
#[derive(Clone, Copy, Debug)]
pub struct SampleFace {
    /// 落盘时使用的文件名。
    pub file_name: &'static str,
    /// 界面上显示的中文标签。
    pub label: &'static str,
    /// 身份编号，决定五官布局。
    pub identity: usize,
    /// 姿态抖动编号，同一身份内变化。
    pub variation: u32,
}

/// 四个内置样例：前两个属同一身份（同一人），后两个各属不同身份。
pub const SAMPLES: [SampleFace; 4] = [
    SampleFace {
        file_name: "01_person_a_front.png",
        label: "甲 · 正面",
        identity: 0,
        variation: 0,
    },
    SampleFace {
        file_name: "02_person_a_shift.png",
        label: "甲 · 微变",
        identity: 0,
        variation: 1,
    },
    SampleFace {
        file_name: "03_person_b_front.png",
        label: "乙 · 正面",
        identity: 1,
        variation: 0,
    },
    SampleFace {
        file_name: "04_person_c_front.png",
        label: "丙 · 正面",
        identity: 2,
        variation: 0,
    },
];

fn ellipse(img: &mut GrayImage, cx: i32, cy: i32, rx: i32, ry: i32, value: u8) {
    let canvas = CANVAS.cast_signed();
    for y in (cy - ry)..=(cy + ry) {
        for x in (cx - rx)..=(cx + rx) {
            if x < 0 || y < 0 || x >= canvas || y >= canvas {
                continue;
            }
            let nx = f64::from(x - cx) / f64::from(rx.max(1));
            let ny = f64::from(y - cy) / f64::from(ry.max(1));
            if nx * nx + ny * ny <= 1.0 {
                let filled = if value > BACKGROUND {
                    value
                } else {
                    BACKGROUND
                };
                img.put_pixel(x.cast_unsigned(), y.cast_unsigned(), Luma([filled]));
            }
        }
    }
}

/// 按身份与姿态抖动生成一张合成人脸。
///
/// 布局取自一张手工编排的表：眼距、眼睛高度与半径、嘴高与嘴宽。四个身份之间
/// 这些量两两拉开，保证「不同人」的一对在几何上确实可辨——若要新增身份，请先
/// 确认与既有身份的参数间距足够，否则分类裕度会被压没。
pub fn sample_face(identity: usize, variation: u32) -> DynamicImage {
    let mut img = GrayImage::from_pixel(CANVAS, CANVAS, Luma([BACKGROUND]));
    let jitter =
        |k: u32| -> i32 { (variation.wrapping_mul(5).wrapping_add(k) % 3).cast_signed() - 1 };

    let eye_dx = [24, 7, 17, 10][identity];
    let eye_y = [30, 46, 38, 52][identity];
    let eye_r = [6, 3, 5, 4][identity];
    let mouth_y = [88, 62, 76, 56][identity];
    let mouth_w = [22, 7, 16, 10][identity];

    ellipse(&mut img, 56, 56, 38, 48, 95);
    ellipse(
        &mut img,
        56 - eye_dx + jitter(1),
        eye_y + jitter(2),
        eye_r,
        eye_r - 1,
        215,
    );
    ellipse(
        &mut img,
        56 + eye_dx + jitter(3),
        eye_y + jitter(4),
        eye_r,
        eye_r - 1,
        215,
    );
    ellipse(&mut img, 56 + jitter(5), 62, 3, 9, 175);
    ellipse(&mut img, 56 + jitter(6), mouth_y, mouth_w, 3, 195);
    DynamicImage::ImageLuma8(img)
}

/// 放大用于屏幕显示，**不参与**特征提取。
///
/// 画布只有 112px，直接贴图会被 GPU 线性采样放大成硬边方块；这里先用 Lanczos
/// 重采样，边缘过渡更接近真实照片，观感上不至于像色块拼贴。特征仍从原图算，
/// 所以放大倍数不影响任何数值。
#[must_use]
pub fn upscaled(image: &DynamicImage, factor: u32) -> DynamicImage {
    image.resize_exact(CANVAS * factor, CANVAS * factor, FilterType::Lanczos3)
}
