//! 脑舟可视化桌面界面：上传两张人脸照片，观察仿真并判定是否同一人。

use std::path::PathBuf;

use bevy::prelude::*;
use bevy::window::WindowPlugin;
use bevy_egui::{EguiContexts, EguiPlugin, EguiPrimaryContextPass};
use brain_ark_viz::face::{
    Comparison, FaceFeatures, FaceSignature, SAME_PERSON_THRESHOLD, Verdict, compare,
    extract_features_from_image, simulate_pair,
};
use egui::{ColorImage, FontData, FontDefinitions, FontFamily, LayerId, TextureHandle, UiBuilder};

const FONT_PATH: &str = "C:/Windows/Fonts/simhei.ttf";
const PATCH_NAMES: [&str; 5] = [
    "PL 后外侧",
    "ML 中外侧",
    "MF 中梭状回",
    "AL 前外侧",
    "AM 前内侧",
];

#[derive(Resource, Default)]
struct VizState {
    path_a: Option<PathBuf>,
    path_b: Option<PathBuf>,
    features_a: Option<FaceFeatures>,
    features_b: Option<FaceFeatures>,
    texture_a: Option<TextureHandle>,
    texture_b: Option<TextureHandle>,
    signature_a: Option<FaceSignature>,
    signature_b: Option<FaceSignature>,
    comparison: Option<Comparison>,
    status: String,
    busy: bool,
}

fn configure_fonts(mut contexts: EguiContexts, mut initialized: Local<bool>) {
    if *initialized {
        return;
    }
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    let Ok(bytes) = std::fs::read(FONT_PATH) else {
        *initialized = true;
        return;
    };
    let mut fonts = FontDefinitions::default();
    fonts
        .font_data
        .insert("chinese".into(), FontData::from_owned(bytes).into());
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "chinese".into());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "chinese".into());
    ctx.set_fonts(fonts);
    *initialized = true;
}

fn load_image(
    ctx: &egui::Context,
    path: &PathBuf,
) -> Result<(FaceFeatures, TextureHandle), String> {
    let image = image::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let features = extract_features_from_image(&image);
    let rgba = image.to_rgba8();
    let (width, height) = rgba.dimensions();
    let color_image =
        ColorImage::from_rgba_unmultiplied([width as usize, height as usize], rgba.as_raw());
    let texture = ctx.load_texture(
        path.file_name()
            .map_or_else(|| "face".into(), |name| name.to_string_lossy().into_owned()),
        color_image,
        egui::TextureOptions::LINEAR,
    );
    Ok((features, texture))
}

fn pick_image(state: &mut VizState, ctx: &egui::Context, slot: u8, ui: &mut egui::Ui) {
    let caption = if slot == 1 {
        "选择照片 A"
    } else {
        "选择照片 B"
    };
    if !ui.button(caption).clicked() {
        return;
    }
    let picked = rfd::FileDialog::new()
        .add_filter("图像", &["png", "jpg", "jpeg", "bmp", "webp"])
        .pick_file();
    let Some(path) = picked else {
        return;
    };
    let display_name = path
        .file_name()
        .map_or_else(|| "图像".into(), |name| name.to_string_lossy().into_owned());
    match load_image(ctx, &path) {
        Ok((features, texture)) => {
            if slot == 1 {
                state.path_a = Some(path);
                state.features_a = Some(features);
                state.texture_a = Some(texture);
                state.signature_a = None;
            } else {
                state.path_b = Some(path);
                state.features_b = Some(features);
                state.texture_b = Some(texture);
                state.signature_b = None;
            }
            state.comparison = None;
            state.status = format!("已载入 {display_name}");
        }
        Err(error) => state.status = error,
    }
}

fn run_comparison(state: &mut VizState) {
    let (Some(features_a), Some(features_b)) = (state.features_a.clone(), state.features_b.clone())
    else {
        state.status = "请先上传两张照片".into();
        return;
    };
    state.busy = true;
    let (signature_a, signature_b) = simulate_pair(&features_a, &features_b, 42);
    let result = compare(&signature_a, &signature_b);
    state.signature_a = Some(signature_a);
    state.signature_b = Some(signature_b);
    state.comparison = Some(result);
    state.busy = false;
    state.status = "比对完成".into();
}

fn texture_panel(
    ui: &mut egui::Ui,
    label: &str,
    texture: Option<&TextureHandle>,
    path: Option<&PathBuf>,
) {
    ui.vertical(|ui| {
        ui.heading(label);
        if let Some(texture) = texture {
            let available = ui.available_width().min(320.0);
            ui.image((texture.id(), egui::vec2(available, available * 0.75)));
        } else {
            ui.add_space(120.0);
            ui.label("尚未上传");
        }
        if let Some(path) = path {
            ui.label(path.to_string_lossy());
        }
    });
}

fn traces_panel(ui: &mut egui::Ui, signature: Option<&FaceSignature>, title: &str) {
    ui.vertical(|ui| {
        ui.heading(title);
        if let Some(signature) = signature {
            for (index, trace) in signature.patch_traces.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(PATCH_NAMES[index]);
                    ui.add(
                        egui::ProgressBar::new(trace.clamp(0.0, 1.0))
                            .show_percentage()
                            .desired_width(160.0),
                    );
                });
            }
            ui.label(format!("发放脉冲：{}", signature.total_spikes));
        } else {
            ui.label("运行比对后显示");
        }
    });
}

fn result_panel(ui: &mut egui::Ui, state: &VizState) {
    ui.heading("判定结果");
    if let Some(result) = state.comparison {
        let (text, color) = match result.verdict {
            Verdict::SamePerson => ("同一人", egui::Color32::from_rgb(210, 60, 60)),
            Verdict::DifferentPerson => ("不同人", egui::Color32::from_rgb(60, 150, 90)),
        };
        ui.horizontal(|ui| {
            ui.label("结论：");
            ui.colored_label(color, egui::RichText::new(text).size(22.0).strong());
        });
        ui.label(format!(
            "融合相似度：{:.1}%",
            result.fused_similarity * 100.0
        ));
        ui.label(format!(
            "仿真身份嵌入相似度：{:.1}%",
            result.simulation_similarity * 100.0
        ));
        ui.label(format!(
            "图像特征相似度：{:.1}%",
            result.image_similarity * 100.0
        ));
        ui.label(format!("判定阈值：{:.0}%", SAME_PERSON_THRESHOLD * 100.0));
    } else {
        ui.label("上传两张照片后点击「运行比对」");
    }
    ui.separator();
    ui.label("说明：本系统为脑科学仿真演示，身份判定来自确定性仿真响应，");
    ui.label("非经标注数据训练的生产级人脸识别模型。");
}

fn dashboard(mut contexts: EguiContexts, mut state: ResMut<VizState>) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    let mut viewport_ui = egui::Ui::new(
        ctx.clone(),
        "viewport".into(),
        UiBuilder::new()
            .layer_id(LayerId::background())
            .max_rect(ctx.viewport_rect()),
    );
    egui::CentralPanel::default().show(&mut viewport_ui, |ui| {
        ui.heading("脑舟 Brain Ark · 人脑仿真与面孔斑块身份判定");
        ui.separator();

        ui.horizontal_top(|ui| {
            let (a, b) = (&state.texture_a, &state.texture_b);
            let (pa, pb) = (state.path_a.as_ref(), state.path_b.as_ref());
            texture_panel(ui, "照片 A", a.as_ref(), pa);
            ui.separator();
            texture_panel(ui, "照片 B", b.as_ref(), pb);
        });

        ui.horizontal(|ui| {
            pick_image(&mut state, ctx, 1, ui);
            pick_image(&mut state, ctx, 2, ui);
            if ui.button("运行比对").clicked() && !state.busy {
                run_comparison(&mut state);
            }
            ui.label(state.status.clone());
        });

        ui.separator();
        ui.horizontal_top(|ui| {
            traces_panel(ui, state.signature_a.as_ref(), "照片 A · 面孔斑块激活");
            ui.separator();
            traces_panel(ui, state.signature_b.as_ref(), "照片 B · 面孔斑块激活");
            ui.separator();
            result_panel(ui, &state);
        });
    });
}

fn main() {
    App::new()
        .insert_resource(ClearColor(Color::srgb(0.08, 0.09, 0.12)))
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
        .add_systems(EguiPrimaryContextPass, (configure_fonts, dashboard).chain())
        .run();
}
