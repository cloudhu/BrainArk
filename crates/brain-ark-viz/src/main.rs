//! 脑舟可视化桌面界面。
//!
//! 交互流程：图片库（内置样例 + 本地导入）→ 点击缩略图指定 A 与 B →
//! 「确认比对」→ 显示仿真判定与面孔斑块激活。
//!
//! 判定数值来自 [`simulate_pair`]，与 `tests/face.rs`、`examples/make_demo.rs`
//! 共用 `samples` 里的同一批合成刺激，因此界面结果可与测试互相印证。

use std::path::{Path, PathBuf};

use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, save_to_disk};
use bevy::window::WindowPlugin;
use bevy_egui::{EguiContexts, EguiPlugin, EguiPrimaryContextPass};
use brain_ark_viz::face::{
    Comparison, FaceFeatures, FaceSignature, SAME_PERSON_THRESHOLD, Verdict, compare,
    extract_features_from_image, simulate_pair,
};
use brain_ark_viz::samples::{SAMPLES, sample_face, upscaled};
use egui::{
    Align, Button, Color32, Context, CornerRadius, FontData, FontDefinitions, FontFamily, Frame,
    Id, Label, LayerId, Layout, Margin, ProgressBar, Rect, RichText, ScrollArea, Sense, Stroke,
    StrokeKind, TextureHandle, Ui, UiBuilder, Vec2, pos2, vec2,
};

const FONT_PATH: &str = "C:/Windows/Fonts/simhei.ttf";
/// 缩略图边长（像素）。
const THUMB_EDGE: f32 = 148.0;
/// 内置样例上屏前的放大倍数，只影响观感，不影响特征与判定。
const SAMPLE_UPSCALE: u32 = 3;
/// 本地照片上屏时的最长边上限，避免 4000px 原图直接占满显存。
const TEXTURE_MAX_EDGE: u32 = 720;
/// 界面自检截图前先跑的帧数：留几帧让字体、纹理与布局都稳定下来。
const FRAMES_BEFORE_SCREENSHOT: u32 = 24;
/// 整张卡片的高度（缩略图 + 两行文字 + 内边距），导入占位卡沿用同一高度。
const CARD_EDGE: f32 = 208.0;

const PANEL_BG: Color32 = Color32::from_rgb(18, 21, 28);
const CARD_BG: Color32 = Color32::from_rgb(33, 38, 49);
const CARD_BG_ACTIVE: Color32 = Color32::from_rgb(44, 52, 68);
const ACCENT: Color32 = Color32::from_rgb(96, 178, 255);
const WARM: Color32 = Color32::from_rgb(255, 176, 88);
const TEXT_DIM: Color32 = Color32::from_rgb(148, 158, 176);
const INK: Color32 = Color32::from_rgb(16, 19, 25);
const SAME_COLOR: Color32 = Color32::from_rgb(228, 100, 100);
const DIFF_COLOR: Color32 = Color32::from_rgb(84, 194, 132);

const PATCH_NAMES: [&str; 5] = [
    "PL 后外侧",
    "ML 中外侧",
    "MF 中梭状回",
    "AL 前外侧",
    "AM 前内侧",
];

/// 图片库里一张图的来源。
enum Origin {
    /// 随程序内置的合成样例。
    BuiltIn,
    /// 用户从本地导入，保留原路径以便追溯。
    Uploaded(PathBuf),
}

/// 图片库条目：显示所需的一切与比对所需的一切。
struct GalleryItem {
    label: String,
    origin: Origin,
    features: FaceFeatures,
    texture: TextureHandle,
}

#[derive(Resource, Default)]
struct VizState {
    gallery: Vec<GalleryItem>,
    slot_a: Option<usize>,
    slot_b: Option<usize>,
    signature_a: Option<FaceSignature>,
    signature_b: Option<FaceSignature>,
    comparison: Option<Comparison>,
    status: String,
}

// ---------------------------------------------------------------- 启动与样式

fn configure_fonts(mut contexts: EguiContexts, mut initialized: Local<bool>) {
    if *initialized {
        return;
    }
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    let context = ctx.clone();
    if let Ok(bytes) = std::fs::read(FONT_PATH) {
        let mut fonts = FontDefinitions::default();
        fonts
            .font_data
            .insert("chinese".into(), FontData::from_owned(bytes).into());
        for family in [FontFamily::Proportional, FontFamily::Monospace] {
            fonts
                .families
                .entry(family)
                .or_default()
                .insert(0, "chinese".into());
        }
        context.set_fonts(fonts);
    }
    context.set_theme(egui::ThemePreference::Dark);
    context.all_styles_mut(|style| {
        style.spacing.item_spacing = vec2(8.0, 6.0);
        style.spacing.button_padding = vec2(10.0, 6.0);
        style.visuals.panel_fill = PANEL_BG;
        style.visuals.window_fill = PANEL_BG;
        style.visuals.selection.bg_fill = ACCENT.gamma_multiply(0.45);
    });
    *initialized = true;
}

fn bootstrap_gallery(mut state: ResMut<VizState>, mut contexts: EguiContexts) {
    if !state.gallery.is_empty() {
        return;
    }
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    let context = ctx.clone();
    for sample in SAMPLES {
        // 特征取自 112px 原图，纹理用放大版：两者分开，界面显示的数值才与测试一致。
        let face = sample_face(sample.identity, sample.variation);
        let features = extract_features_from_image(&face);
        let texture = upload_texture(&context, sample.label, &upscaled(&face, SAMPLE_UPSCALE));
        state.gallery.push(GalleryItem {
            label: sample.label.to_owned(),
            origin: Origin::BuiltIn,
            features,
            texture,
        });
    }
    "已载入内置样例：点击缩略图指定 A，再点一张指定 B".clone_into(&mut state.status);

    // 截图自检时预选前两张并跑一次比对：空面板的截图看不出结果区的排版是否塌陷。
    if std::env::var_os("BRAIN_ARK_SCREENSHOT").is_some() && state.gallery.len() >= 2 {
        state.slot_a = Some(0);
        state.slot_b = Some(1);
        run_comparison(&mut state);
    }
}

// ---------------------------------------------------------------- 图像与选择

fn upload_texture(ctx: &Context, name: &str, image: &image::DynamicImage) -> TextureHandle {
    let rgba = image.to_rgba8();
    let (width, height) = rgba.dimensions();
    let pixels =
        egui::ColorImage::from_rgba_unmultiplied([width as usize, height as usize], rgba.as_raw());
    ctx.load_texture(name.to_owned(), pixels, egui::TextureOptions::LINEAR)
}

/// 上屏前把长边压到 [`TEXTURE_MAX_EDGE`] 以内；特征仍从原图提取。
fn texture_source(image: &image::DynamicImage) -> image::DynamicImage {
    let longest = image.width().max(image.height());
    if longest <= TEXTURE_MAX_EDGE {
        return image.clone();
    }
    let scale = TEXTURE_MAX_EDGE as f32 / longest as f32;
    image.resize(
        (image.width() as f32 * scale).round().max(1.0) as u32,
        (image.height() as f32 * scale).round().max(1.0) as u32,
        image::imageops::FilterType::Triangle,
    )
}

/// 把本地文件导入图片库，返回新条目下标。
fn import_path(state: &mut VizState, ctx: &Context, path: &Path) -> Result<usize, String> {
    let image = image::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let features = extract_features_from_image(&image);
    let label = path.file_stem().map_or_else(
        || "未命名".to_owned(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    let texture = upload_texture(ctx, &label, &texture_source(&image));
    state.gallery.push(GalleryItem {
        label,
        origin: Origin::Uploaded(path.to_path_buf()),
        features,
        texture,
    });
    Ok(state.gallery.len() - 1)
}

/// 点击缩略图的行为：已选则取消，未选则依次占用 A、B，两槽都满时顶替 B。
fn toggle_selection(state: &mut VizState, index: usize) {
    invalidate_result(state);
    let label = state.gallery[index].label.clone();
    if state.slot_a == Some(index) {
        state.slot_a = None;
        state.status = format!("已从 A 移除：{label}");
    } else if state.slot_b == Some(index) {
        state.slot_b = None;
        state.status = format!("已从 B 移除：{label}");
    } else if state.slot_a.is_none() {
        state.slot_a = Some(index);
        state.status = format!("A = {label}");
    } else if state.slot_b.is_none() {
        state.slot_b = Some(index);
        state.status = format!("B = {label}");
    } else {
        state.slot_b = Some(index);
        state.status = format!("B 已替换为 {label}");
    }
}

fn invalidate_result(state: &mut VizState) {
    state.comparison = None;
    state.signature_a = None;
    state.signature_b = None;
}

fn run_comparison(state: &mut VizState) {
    let (Some(a), Some(b)) = (state.slot_a, state.slot_b) else {
        "请先在图片库里指定 A 与 B".clone_into(&mut state.status);
        return;
    };
    let (signature_a, signature_b) =
        simulate_pair(&state.gallery[a].features, &state.gallery[b].features, 42);
    state.comparison = Some(compare(&signature_a, &signature_b));
    state.signature_a = Some(signature_a);
    state.signature_b = Some(signature_b);
    state.status = format!(
        "比对完成：{} vs {}",
        state.gallery[a].label, state.gallery[b].label
    );
}

// ---------------------------------------------------------------- 小组件

/// 按原始宽高比居中绘制缩略图，返回可点击区域。
fn thumbnail(ui: &mut Ui, texture: &TextureHandle, edge: f32) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(edge), Sense::click());
    if ui.is_rect_visible(rect) {
        let source = texture.size_vec2();
        let scale = (edge / source.x).min(edge / source.y);
        let target = Rect::from_center_size(rect.center(), source * scale);
        ui.painter().image(
            texture.id(),
            target,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    }
    if response.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    response
}

fn chip(text: &str, color: Color32) -> RichText {
    RichText::new(text)
        .size(11.0)
        .strong()
        .color(INK)
        .background_color(color)
}

/// 截断过长标签，避免导入的长文件名把卡片撑破。按字符数而非字节数截，中文才不会被切坏。
fn shorten(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut result: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    result.push('…');
    result
}

fn origin_text(origin: &Origin) -> String {
    match origin {
        Origin::BuiltIn => "内置样例".to_owned(),
        Origin::Uploaded(path) => {
            let name = path.file_name().map_or_else(
                || "本地文件".to_owned(),
                |value| value.to_string_lossy().into_owned(),
            );
            format!("本地 · {name}")
        }
    }
}

fn section_title(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(13.0).strong().color(TEXT_DIM));
}

fn card_frame(active: bool) -> Frame {
    Frame::new()
        .fill(if active { CARD_BG_ACTIVE } else { CARD_BG })
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(8))
}

// ---------------------------------------------------------------- 各区块

fn header_ui(ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("脑舟 Brain Ark")
                .size(22.0)
                .strong()
                .color(ACCENT),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new("人脑仿真 · 面孔斑块身份判定")
                .size(13.0)
                .color(TEXT_DIM),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(format!("判定阈值 {:.0}%", SAME_PERSON_THRESHOLD * 100.0))
                    .size(12.0)
                    .color(WARM),
            );
            ui.label(
                RichText::new("合成刺激 · 非生产级人脸识别")
                    .size(12.0)
                    .color(TEXT_DIM),
            );
        });
    });
}

fn status_ui(ui: &mut Ui, state: &VizState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("●").size(9.0).color(ACCENT));
        ui.label(RichText::new(&state.status).size(12.0).color(TEXT_DIM));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let ready = state.slot_a.is_some() && state.slot_b.is_some();
            ui.label(
                RichText::new(if ready {
                    "A、B 已就绪，可确认比对"
                } else {
                    "需要两张图才能比对"
                })
                .size(12.0)
                .color(if ready { DIFF_COLOR } else { TEXT_DIM }),
            );
        });
    });
}

/// 画一张图片卡片；返回值为是否被点击。
fn gallery_card(
    ui: &mut Ui,
    index: usize,
    item: &GalleryItem,
    badge: Option<(&str, Color32)>,
) -> bool {
    let active = badge.is_some();
    let inner = card_frame(active)
        .stroke(Stroke::new(
            if active { 1.5 } else { 1.0 },
            badge.map_or(Color32::from_rgb(48, 55, 68), |(_, color)| color),
        ))
        .show(ui, |ui| {
            // 卡片必须自己定宽：`horizontal_wrapped` 里的子 Ui 会撑满整行剩余宽度，
            // 不设宽就会出现「一张卡吃掉一整行」、内容横向铺开并溢出窗口的问题。
            ui.set_width(THUMB_EDGE);
            ui.vertical(|ui| {
                let response = thumbnail(ui, &item.texture, THUMB_EDGE);
                ui.horizontal(|ui| {
                    if let Some((tag, color)) = badge {
                        ui.label(chip(tag, color));
                    }
                    ui.label(RichText::new(shorten(&item.label, 11)).size(13.0).strong());
                });
                ui.label(
                    RichText::new(origin_text(&item.origin))
                        .size(11.0)
                        .color(TEXT_DIM),
                )
                .on_hover_text(match &item.origin {
                    Origin::BuiltIn => "随程序内置的合成人脸".to_owned(),
                    Origin::Uploaded(path) => path.display().to_string(),
                });
                response
            })
            .inner
        });

    // 整张卡片都可点，含标题与来源文字，避免用户以为只有图片那一小块能点。
    let card_rect = inner.response.rect;
    let hit = ui.interact(card_rect, Id::new(("gallery-card", index)), Sense::click());
    if hit.hovered() {
        ui.painter().rect_stroke(
            card_rect,
            CornerRadius::same(10),
            Stroke::new(1.5, ACCENT.gamma_multiply(0.8)),
            StrokeKind::Inside,
        );
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    hit.clicked()
}

fn gallery_ui(state: &mut VizState, ctx: &Context, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("图片库").size(16.0).strong());
        ui.label(
            RichText::new("点击缩略图指定 A / B，再点一次取消")
                .size(11.0)
                .color(TEXT_DIM),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let button = Button::new(RichText::new("＋ 导入本地照片").size(13.0).color(INK))
                .fill(ACCENT)
                .corner_radius(CornerRadius::same(7));
            if ui.add(button).clicked() {
                import_from_dialog(state, ctx);
            }
        });
    });
    ui.add_space(2.0);
    ui.separator();

    let mut clicked: Option<usize> = None;
    let mut want_upload = false;
    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for (index, item) in state.gallery.iter().enumerate() {
                    let badge = if state.slot_a == Some(index) {
                        Some(("A", ACCENT))
                    } else if state.slot_b == Some(index) {
                        Some(("B", WARM))
                    } else {
                        None
                    };
                    if gallery_card(ui, index, item, badge) {
                        clicked = Some(index);
                    }
                }
                want_upload = upload_tile(ui);
            });
        });
    // 导入要改 `state`，所以只能等图库的不可变借用结束之后再处理。
    if want_upload {
        import_from_dialog(state, ctx);
    } else if let Some(index) = clicked {
        toggle_selection(state, index);
    }
}

/// 图库尾部的「导入」占位卡：让「从本地添加」这件事在图库里也看得见，
/// 而不是只藏在标题栏的一个按钮里。
fn upload_tile(ui: &mut Ui) -> bool {
    let size = vec2(THUMB_EDGE + 16.0, CARD_EDGE);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let hot = response.hovered();
    let color = if hot {
        ACCENT
    } else {
        Color32::from_rgb(74, 84, 102)
    };
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(10),
        Stroke::new(if hot { 1.5 } else { 1.0 }, color),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center() - vec2(0.0, 12.0),
        egui::Align2::CENTER_CENTER,
        "＋",
        egui::FontId::proportional(30.0),
        color,
    );
    ui.painter().text(
        rect.center() + vec2(0.0, 18.0),
        egui::Align2::CENTER_CENTER,
        "导入本地照片",
        egui::FontId::proportional(12.0),
        if hot { ACCENT } else { TEXT_DIM },
    );
    if hot {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    response.clicked()
}

fn import_from_dialog(state: &mut VizState, ctx: &Context) {
    let Some(paths) = rfd::FileDialog::new()
        .add_filter("图像", &["png", "jpg", "jpeg", "bmp", "webp"])
        .pick_files()
    else {
        return;
    };
    let mut imported = Vec::new();
    let mut failure = None;
    for path in paths {
        match import_path(state, ctx, &path) {
            Ok(index) => imported.push(index),
            Err(message) => failure = Some(message),
        }
    }
    if let Some(index) = imported.first().copied() {
        toggle_selection(state, index);
    }
    if let Some(message) = failure {
        state.status = format!("部分导入失败：{message}");
    } else if !imported.is_empty() {
        state.status = format!("已导入 {} 张照片", imported.len());
    }
}

fn slot_ui(ui: &mut Ui, tag: &str, color: Color32, item: Option<&GalleryItem>) {
    card_frame(false).show(ui, |ui| {
        ui.horizontal(|ui| {
            if let Some(item) = item {
                thumbnail(ui, &item.texture, 46.0);
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label(chip(tag, color));
                        ui.label(RichText::new(&item.label).size(13.0).strong());
                    });
                    ui.label(
                        RichText::new(origin_text(&item.origin))
                            .size(11.0)
                            .color(TEXT_DIM),
                    );
                });
            } else {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(46.0), Sense::hover());
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0, Color32::from_rgb(60, 68, 84)),
                    StrokeKind::Inside,
                );
                ui.vertical(|ui| {
                    ui.label(RichText::new(format!("{tag} · 未选择")).size(13.0));
                    ui.label(
                        RichText::new("在左侧图片库点一张")
                            .size(11.0)
                            .color(TEXT_DIM),
                    );
                });
            }
        });
    });
}

fn similarity_row(ui: &mut Ui, label: &str, value: f32, marker: Option<f32>) {
    ui.label(RichText::new(label).size(11.0).color(TEXT_DIM));
    let passed = value >= SAME_PERSON_THRESHOLD;
    let response = ui.add(
        ProgressBar::new(value.clamp(0.0, 1.0))
            .desired_width(ui.available_width())
            .corner_radius(CornerRadius::same(4))
            .fill(if passed { SAME_COLOR } else { ACCENT })
            .text(RichText::new(format!("{:.1}%", value * 100.0)).size(11.0)),
    );
    if let Some(marker) = marker {
        let rect = response.rect;
        let x = rect.left() + rect.width() * marker.clamp(0.0, 1.0);
        ui.painter().line_segment(
            [pos2(x, rect.top() - 2.0), pos2(x, rect.bottom() + 2.0)],
            Stroke::new(1.5, WARM),
        );
    }
    ui.add_space(2.0);
}

fn result_ui(ui: &mut Ui, state: &VizState) {
    let Some(result) = state.comparison.as_ref() else {
        ui.label(
            RichText::new("尚未比对。选定 A 与 B 后点击「确认比对」。")
                .size(12.0)
                .color(TEXT_DIM),
        );
        return;
    };
    let (text, color) = match result.verdict {
        Verdict::SamePerson => ("同一人", SAME_COLOR),
        Verdict::DifferentPerson => ("不同人", DIFF_COLOR),
    };
    Frame::new()
        .fill(color.gamma_multiply(0.16))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.label(RichText::new("判定结论").size(11.0).color(TEXT_DIM));
            ui.label(RichText::new(text).size(24.0).strong().color(color));
        });
    ui.add_space(6.0);
    similarity_row(
        ui,
        "融合相似度",
        result.fused_similarity,
        Some(SAME_PERSON_THRESHOLD),
    );
    similarity_row(ui, "仿真身份嵌入", result.simulation_similarity, None);
    similarity_row(ui, "图像特征", result.image_similarity, None);
    ui.label(
        RichText::new("橙色竖线为判定阈值；高于阈值判「同一人」。")
            .size(10.0)
            .color(TEXT_DIM),
    );
}

fn side_ui(state: &mut VizState, ui: &mut Ui) {
    section_title(ui, "比对对象");
    ui.add_space(2.0);
    slot_ui(
        ui,
        "A",
        ACCENT,
        state.slot_a.map(|index| &state.gallery[index]),
    );
    slot_ui(
        ui,
        "B",
        WARM,
        state.slot_b.map(|index| &state.gallery[index]),
    );

    ui.horizontal(|ui| {
        let can_swap = state.slot_a.is_some() || state.slot_b.is_some();
        if ui
            .add_enabled(can_swap, Button::new(RichText::new("交换 A/B").size(12.0)))
            .clicked()
        {
            std::mem::swap(&mut state.slot_a, &mut state.slot_b);
            invalidate_result(state);
            "已交换 A 与 B".clone_into(&mut state.status);
        }
        if ui
            .add_enabled(can_swap, Button::new(RichText::new("清空").size(12.0)))
            .clicked()
        {
            state.slot_a = None;
            state.slot_b = None;
            invalidate_result(state);
            "已清空比对对象".clone_into(&mut state.status);
        }
        if ui
            .add_enabled(
                state.slot_a.is_some(),
                Button::new(RichText::new("A 置为 B").size(12.0)),
            )
            .clicked()
        {
            state.slot_b = state.slot_a;
            invalidate_result(state);
            "已把 A 复制到 B（同图自比应判「同一人」）".clone_into(&mut state.status);
        }
    });

    ui.add_space(8.0);
    let ready = state.slot_a.is_some() && state.slot_b.is_some();
    let confirm = Button::new(
        RichText::new(if ready {
            "确认比对"
        } else {
            "请先选定 A 与 B"
        })
        .size(16.0)
        .strong()
        .color(if ready {
            INK
        } else {
            Color32::from_rgb(178, 186, 200)
        }),
    )
    .fill(if ready {
        ACCENT
    } else {
        Color32::from_rgb(52, 59, 72)
    })
    .corner_radius(CornerRadius::same(8))
    .min_size(vec2(ui.available_width(), 42.0));
    if ui.add_enabled(ready, confirm).clicked() {
        run_comparison(state);
    }

    ui.add_space(10.0);
    ui.separator();
    section_title(ui, "判定结果");
    ui.add_space(2.0);
    result_ui(ui, state);
}

fn trace_column(
    ui: &mut Ui,
    signature: Option<&FaceSignature>,
    tag: &str,
    color: Color32,
    peak: f32,
) {
    ui.horizontal(|ui| {
        ui.label(chip(tag, color));
        ui.label(RichText::new("面孔斑块激活").size(12.0).strong());
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if let Some(signature) = signature {
                ui.label(
                    RichText::new(format!("{} 脉冲", signature.total_spikes))
                        .size(11.0)
                        .color(TEXT_DIM),
                );
            }
        });
    });
    for (index, name) in PATCH_NAMES.iter().enumerate() {
        let raw = signature
            .and_then(|signature| signature.patch_traces.get(index).copied())
            .unwrap_or(0.0);
        // 迹是低通量，绝对值常在 0.01 量级，直接画条全是空的。这里按两张图共享的
        // 峰值换算成相对激活，读数才可比；原始值仍在悬停提示里。
        let shown = (raw / peak).clamp(0.0, 1.0);
        ui.horizontal(|ui| {
            ui.add_sized(
                vec2(80.0, 14.0),
                Label::new(RichText::new(*name).size(10.0).color(TEXT_DIM)),
            );
            ui.add(
                ProgressBar::new(shown)
                    .desired_width(ui.available_width())
                    .corner_radius(CornerRadius::same(3))
                    .fill(if signature.is_some() {
                        color.gamma_multiply(0.85)
                    } else {
                        Color32::from_rgb(60, 66, 80)
                    })
                    .text(RichText::new(format!("{:.0}%", shown * 100.0)).size(9.0)),
            )
            .on_hover_text(format!("平均激活迹 {raw:.4}"));
        });
    }
}

fn traces_ui(ui: &mut Ui, state: &VizState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("面孔斑块激活").size(14.0).strong());
        ui.label(
            RichText::new(
                "PL → ML → MF → AL → AM（颞叶面孔加工层级）· 相对激活，以两图最强斑块为 100%",
            )
            .size(11.0)
            .color(TEXT_DIM),
        );
    });
    ui.add_space(2.0);
    if state.signature_a.is_none() && state.signature_b.is_none() {
        ui.label(
            RichText::new("运行比对后，这里显示两张图各自在五个斑块上的激活强度。")
                .size(12.0)
                .color(TEXT_DIM),
        );
        return;
    }
    let peak = [state.signature_a.as_ref(), state.signature_b.as_ref()]
        .into_iter()
        .flatten()
        .flat_map(|signature| signature.patch_traces.iter().copied())
        .fold(0.0_f32, f32::max)
        .max(f32::EPSILON);
    ui.columns(2, |columns| {
        trace_column(
            &mut columns[0],
            state.signature_a.as_ref(),
            "A",
            ACCENT,
            peak,
        );
        trace_column(&mut columns[1], state.signature_b.as_ref(), "B", WARM, peak);
    });
}

// ---------------------------------------------------------------- 主循环

fn dashboard(mut contexts: EguiContexts, mut state: ResMut<VizState>) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    let context: Context = ctx.clone();
    let mut viewport = Ui::new(
        context.clone(),
        "viewport".into(),
        UiBuilder::new()
            .layer_id(LayerId::background())
            .max_rect(context.viewport_rect()),
    );

    egui::Panel::top(Id::new("header"))
        .exact_size(58.0)
        .frame(
            Frame::new()
                .fill(PANEL_BG)
                .inner_margin(Margin::symmetric(16, 10))
                .stroke(Stroke::new(1.0, Color32::from_rgb(40, 46, 58))),
        )
        .show(&mut viewport, header_ui);

    egui::Panel::bottom(Id::new("status"))
        .exact_size(30.0)
        .frame(
            Frame::new()
                .fill(PANEL_BG)
                .inner_margin(Margin::symmetric(16, 5))
                .stroke(Stroke::new(1.0, Color32::from_rgb(40, 46, 58))),
        )
        .show(&mut viewport, |ui| status_ui(ui, &state));

    egui::Panel::right(Id::new("side"))
        .exact_size(348.0)
        .frame(
            Frame::new()
                .fill(Color32::from_rgb(23, 27, 35))
                .inner_margin(Margin::same(14)),
        )
        .show(&mut viewport, |ui| side_ui(&mut state, ui));

    egui::Panel::bottom(Id::new("traces"))
        .exact_size(196.0)
        .frame(
            Frame::new()
                .fill(Color32::from_rgb(23, 27, 35))
                .inner_margin(Margin::symmetric(16, 10)),
        )
        .show(&mut viewport, |ui| traces_ui(ui, &state));

    egui::CentralPanel::default()
        .frame(
            Frame::new()
                .fill(Color32::from_rgb(26, 30, 39))
                .inner_margin(Margin::same(14)),
        )
        .show(&mut viewport, |ui| gallery_ui(&mut state, &context, ui));
}

fn main() {
    let mut app = App::new();
    app.insert_resource(ClearColor(Color::srgb(0.07, 0.08, 0.11)))
        .init_resource::<VizState>()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "脑舟 Brain Ark · 人脑仿真可视化".into(),
                resolution: (1440_u32, 900_u32).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(EguiPlugin::default())
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn(Camera2d);
        })
        .add_systems(
            EguiPrimaryContextPass,
            (configure_fonts, bootstrap_gallery, dashboard).chain(),
        );

    // 界面自检：设 `BRAIN_ARK_SCREENSHOT=<png 路径>` 时，渲染稳定后截一张窗口图。
    // 用于无人值守地确认版式没有塌陷——面板布局类问题不会 panic，只能靠看图发现。
    if let Some(target) = std::env::var_os("BRAIN_ARK_SCREENSHOT") {
        let target = PathBuf::from(target);
        app.add_systems(
            Update,
            move |mut commands: Commands, mut frame: Local<u32>| {
                *frame += 1;
                if *frame == FRAMES_BEFORE_SCREENSHOT {
                    commands
                        .spawn(Screenshot::primary_window())
                        .observe(save_to_disk(target.clone()));
                }
            },
        );
    }

    app.run();
}
