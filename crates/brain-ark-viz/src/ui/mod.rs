//! 多模态主界面：主界面 → 图像 / 音频 / 语言 → 各模块的学习与测试子界面。
//!
//! 三个模块共用同一套「选两样东西 → 确认 → 阅读判定与脑区激活」的骨架，
//! 因为这三件事在实验上是同一类问题：判断两个刺激是否属于同一个体或同一个
//! 概念。骨架统一，读数才可横向比较；若每个模块各设计一套交互，用户无法判断
//! 「78% 的图像相似度」与「78% 的声纹相似度」是不是一回事。

// 界面模块的布局常量与状态字段属于实现细节，不逐项写文档；
// 对外行为的说明放在模块级注释与各页函数的文档里。
#![allow(missing_docs)]

pub mod dataset;
pub mod inspector;
pub mod learn;
pub mod test;

use bevy::prelude::*;
use bevy::window::WindowPlugin;
use bevy_egui::{EguiContexts, EguiPrimaryContextPass};
use egui::{
    Align, Button, Color32, Context, CornerRadius, FontData, FontDefinitions, FontFamily, Frame,
    Id, Label, LayerId, Layout, Margin, RichText, ScrollArea, Sense, Stroke, StrokeKind, Ui,
    UiBuilder, vec2,
};

const FONT_PATH: &str = "C:/Windows/Fonts/simhei.ttf";

/// 面板底色。
pub const PANEL_BG: Color32 = Color32::from_rgb(18, 21, 28);
/// 卡片底色。
pub const CARD_BG: Color32 = Color32::from_rgb(33, 38, 49);
/// 选中卡片的底色。
pub const CARD_BG_ACTIVE: Color32 = Color32::from_rgb(44, 52, 68);
/// 主强调色（图像模块与整体）。
pub const ACCENT: Color32 = Color32::from_rgb(96, 178, 255);
/// 暖色强调（B 槽与阈值线）。
pub const WARM: Color32 = Color32::from_rgb(255, 176, 88);
/// 次级文字色。
pub const TEXT_DIM: Color32 = Color32::from_rgb(148, 158, 176);
/// 亮底上的深色文字。
pub const INK: Color32 = Color32::from_rgb(16, 19, 25);
/// 深色面板上的正文色。与 `INK` 语义相反，不能互相顶替。
pub const TEXT: Color32 = Color32::from_rgb(226, 232, 242);
/// 「属于同一类」的结论色。
pub const SAME_COLOR: Color32 = Color32::from_rgb(228, 100, 100);
/// 「不属于同一类」的结论色。
pub const DIFF_COLOR: Color32 = Color32::from_rgb(84, 194, 132);
/// 分隔线颜色。
pub const BORDER: Color32 = Color32::from_rgb(40, 46, 58);

/// 缩略图边长。
pub const THUMB_EDGE: f32 = 148.0;
/// 内置样例上屏前的放大倍数。
pub const SAMPLE_UPSCALE: u32 = 3;
/// 整张卡片的高度。
pub const CARD_EDGE: f32 = 208.0;

/// 当前页面。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// 主界面：三模态总览。
    Home,
    /// 图像。
    Image,
    /// 音频。
    Audio,
    /// 语言。
    Language,
    /// 模型检视器：调度、实体与组件。
    Inspector,
    /// 数据集库：训练集与测试集的增删改查。
    Dataset,
}

impl Route {
    pub const fn title(self) -> &'static str {
        match self {
            Self::Home => "主界面",
            Self::Image => "图像",
            Self::Audio => "音频",
            Self::Language => "语言",
            Self::Inspector => "模型",
            Self::Dataset => "数据",
        }
    }

    pub const fn capability(self) -> &'static str {
        match self {
            Self::Home => "",
            Self::Image => "面孔身份判定",
            Self::Audio => "声纹身份判定",
            Self::Language => "词汇近义判定",
            Self::Inspector => "模型架构检视",
            Self::Dataset => "数据资产管理",
        }
    }

    pub const fn accent(self) -> Color32 {
        match self {
            Self::Home | Self::Image => ACCENT,
            Self::Audio => Color32::from_rgb(150, 130, 255),
            Self::Language => Color32::from_rgb(120, 205, 160),
            // 橙色刻意不给任何模态：切到这一页不是换一种能力，而是换一种视角。
            Self::Inspector => Color32::from_rgb(255, 170, 100),
            // 青色同理：数据是资产，不是能力。
            Self::Dataset => Color32::from_rgb(120, 200, 214),
        }
    }

    /// 顶栏导航顺序。
    pub const ALL: [Self; 6] = [
        Self::Home,
        Self::Image,
        Self::Audio,
        Self::Language,
        Self::Inspector,
        Self::Dataset,
    ];
}

/// 子界面标签。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    /// 测试：给出判定。
    Test,
    /// 学习：观察可塑性。
    Learn,
}

/// 界面总状态。
#[derive(Resource)]
pub struct UiState {
    pub route: Route,
    pub tab: Tab,
    pub image: test::ImageState,
    pub audio: test::AudioState,
    pub language: test::LanguageState,
    pub learning: learn::LearningState,
    pub data: dataset::DatasetView,
    pub status: String,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            route: Route::Home,
            tab: Tab::Test,
            image: test::ImageState::default(),
            audio: test::AudioState::default(),
            language: test::LanguageState::default(),
            learning: learn::LearningState::default(),
            data: dataset::DatasetView::default(),
            status: "就绪".to_owned(),
        }
    }
}

/// 注册界面资源与系统。
pub fn plugin(app: &mut App) {
    app.init_resource::<UiState>();
    // 库在启动时打开一次：目录建好、索引读进内存，之后的读写都走这个实例。
    // 索引损坏时它自己会降级成空库并留一条 note，不阻塞程序启动。
    app.insert_resource(crate::dataset::Dataset::open(crate::dataset::default_root()));
    // 检视器持有独立 App，不是 Send，只能挂非发送资源。
    app.world_mut().init_non_send::<inspector::InspectorHost>();
    app.add_systems(
        EguiPrimaryContextPass,
        (configure_fonts, bootstrap, dashboard).chain(),
    );
}

/// 构建窗口插件；主程序复用它，避免标题与分辨率散落两处。
pub fn window_plugin() -> WindowPlugin {
    WindowPlugin {
        primary_window: Some(Window {
            title: "脑舟 Brain Ark · 多模态人脑仿真".into(),
            resolution: (1440_u32, 940_u32).into(),
            ..default()
        }),
        ..default()
    }
}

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

fn bootstrap(
    mut state: ResMut<UiState>,
    mut contexts: EguiContexts,
    mut host: NonSendMut<inspector::InspectorHost>,
    mut store: ResMut<crate::dataset::Dataset>,
    mut initialized: Local<bool>,
) {
    if *initialized {
        return;
    }
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    let context = ctx.clone();
    *initialized = true;

    // 首次运行把内置样例写进库；有标记就跳过，所以只发生一次。
    let seed = store.seed_demo();
    if !seed.errors.is_empty() {
        state.status = format!(
            "内置样例播种有 {} 项失败：{}",
            seed.errors.len(),
            seed.errors[0]
        );
    }

    // 三个模态的样本库都来自数据集，不再各自持有一份内置样例。
    state.image.sync(&store, &context);
    state.audio.sync(&store, &context);
    state.language.sync(&store);
    // 不写「去点两张卡片」：这条状态在数据集页也会显示，那里没有卡片可点。
    state.status = format!(
        "已载入数据集：共 {} 条（训练 {} / 测试 {} / 未分配 {}）",
        store.total(),
        store.count_split(crate::dataset::Split::Train),
        store.count_split(crate::dataset::Split::Test),
        store.count_split(crate::dataset::Split::Unassigned)
    );

    // 启动脚本用 `BRAIN_ARK_START` 指定首屏。放在截图分支之前：截图自检才是
    // 更高优先级的那条路，它要连内容一起摆好。
    if let Some(route) = start_route() {
        state.route = route;
    }

    // 截图自检：`BRAIN_ARK_ROUTE` 指定页面，并预选前两项跑一次比对，
    // 这样截出来的不是空面板。空面板看不出结果区与激活条是否塌陷。
    if std::env::var_os("BRAIN_ARK_SCREENSHOT").is_some() {
        match std::env::var("BRAIN_ARK_ROUTE")
            .unwrap_or_default()
            .as_str()
        {
            "image" => {
                state.route = Route::Image;
                state.image.a = Some(0);
                state.image.b = Some(1);
                state.image.run();
            }
            "audio" => {
                state.route = Route::Audio;
                state.audio.a = Some(0);
                state.audio.b = Some(1);
                state.audio.run();
            }
            "language" => {
                state.route = Route::Language;
                state.language.a = Some(0);
                state.language.b = Some(1);
                let _ = state.language.run();
            }
            "learn" => {
                state.route = Route::Image;
                state.tab = Tab::Learn;
                state.learning.run_blocking(Route::Image);
            }
            // 未训练的空态同样要核验：三张空图、设置卡、指标说明是否都排得下。
            "learn-idle" => {
                state.route = Route::Image;
                state.tab = Tab::Learn;
            }
            "inspector" => {
                state.route = Route::Inspector;
                // 预热：空表格看不出列宽是否对齐，也看不出耗时条有没有画出来。
                host.state.warmup(400);
            }
            "dataset" => {
                state.route = Route::Dataset;
                // 预选第一条：详情面板空着就看不出标签输入框、集合按钮排不排得下。
                state.data.selected = store
                    .filtered(crate::dataset::Kind::Image, None)
                    .first()
                    .map(|entry| entry.id);
            }
            _ => {}
        }
    }
}

/// 读取启动脚本指定的首屏：`BRAIN_ARK_START=home|image|audio|language|inspector`。
///
/// 与截图自检的 `BRAIN_ARK_ROUTE` 分成两个变量，是因为两者目的不同：后者会顺带
/// 跑一次比对把面板填满，用于核验版式；这里只是把人送到某一页，内容留空，
/// 剩下的交给用户自己点。
fn start_route() -> Option<Route> {
    let value = std::env::var("BRAIN_ARK_START").ok()?;
    let route = match value.trim().to_ascii_lowercase().as_str() {
        "home" => Route::Home,
        "image" => Route::Image,
        "audio" => Route::Audio,
        "language" => Route::Language,
        // `model` 是启动脚本用的别名：命令行里敲 `-m`，读者不必知道内部叫 inspector。
        "inspector" | "model" => Route::Inspector,
        other => {
            // 拼错就明说。静默回落到主界面，用户只会以为脚本没生效。
            eprintln!("[启动] 未知的首屏 `{other}`，可选 home/image/audio/language/inspector");
            return None;
        }
    };
    Some(route)
}

// ---------------------------------------------------------------- 通用组件

pub fn chip(text: &str, color: Color32) -> RichText {
    RichText::new(text)
        .size(11.0)
        .strong()
        .color(INK)
        .background_color(color)
}

pub fn card_frame(active: bool) -> Frame {
    Frame::new()
        .fill(if active { CARD_BG_ACTIVE } else { CARD_BG })
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(8))
}

pub fn section_title(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(13.0).strong().color(TEXT_DIM));
}

/// 截断过长标签，按字符数而非字节数，中文才不会被切坏。
pub fn shorten(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut result: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    result.push('…');
    result
}

/// 主按钮：亮底深字。`RichText` 不会自动继承对比色，必须显式指定。
pub fn primary_button(text: RichText, enabled: bool, width: f32) -> impl egui::Widget {
    Button::new(text.color(if enabled {
        INK
    } else {
        Color32::from_rgb(178, 186, 200)
    }))
    .fill(if enabled {
        ACCENT
    } else {
        Color32::from_rgb(52, 59, 72)
    })
    .corner_radius(CornerRadius::same(8))
    .min_size(vec2(width, 40.0))
}

/// 带阈值的相似度条。
pub fn similarity_row(ui: &mut Ui, label: &str, value: f32, threshold: Option<f32>) {
    ui.label(RichText::new(label).size(11.0).color(TEXT_DIM));
    let passed = threshold.is_some_and(|limit| value >= limit);
    let response = ui.add(
        egui::ProgressBar::new(value.clamp(0.0, 1.0))
            .desired_width(ui.available_width())
            .corner_radius(CornerRadius::same(4))
            .fill(if passed { SAME_COLOR } else { ACCENT })
            .text(RichText::new(format!("{:.1}%", value * 100.0)).size(11.0)),
    );
    if let Some(marker) = threshold {
        let rect = response.rect;
        let x = rect.left() + rect.width() * marker.clamp(0.0, 1.0);
        ui.painter().line_segment(
            [
                egui::pos2(x, rect.top() - 2.0),
                egui::pos2(x, rect.bottom() + 2.0),
            ],
            Stroke::new(1.5, WARM),
        );
    }
    ui.add_space(2.0);
}

/// 结论色块。
pub fn verdict_block(ui: &mut Ui, text: &str, color: Color32) {
    Frame::new()
        .fill(color.gamma_multiply(0.16))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.label(RichText::new("判定结论").size(11.0).color(TEXT_DIM));
            ui.label(RichText::new(text).size(24.0).strong().color(color));
        });
}

/// 名称 + 数值的细进度条，用于脑区激活。
pub fn activation_row(ui: &mut Ui, label: &str, value: f32, color: Color32) {
    ui.horizontal(|ui| {
        ui.add_sized(
            vec2(78.0, 14.0),
            Label::new(RichText::new(label).size(10.0).color(TEXT_DIM)),
        );
        ui.add(
            egui::ProgressBar::new(value.clamp(0.0, 1.0))
                .desired_width(ui.available_width())
                .corner_radius(CornerRadius::same(3))
                .fill(color.gamma_multiply(0.85))
                .text(RichText::new(format!("{:.0}%", value * 100.0)).size(11.0)),
        );
    });
}

// ---------------------------------------------------------------- 装配

fn dashboard(
    mut contexts: EguiContexts,
    mut state: ResMut<UiState>,
    mut host: NonSendMut<inspector::InspectorHost>,
    mut store: ResMut<crate::dataset::Dataset>,
) {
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
        .exact_size(60.0)
        .frame(
            Frame::new()
                .fill(PANEL_BG)
                .inner_margin(Margin::symmetric(16, 10))
                .stroke(Stroke::new(1.0, BORDER)),
        )
        .show(&mut viewport, |ui| header_ui(ui, &mut state));

    egui::Panel::bottom(Id::new("status"))
        .exact_size(30.0)
        .frame(
            Frame::new()
                .fill(PANEL_BG)
                .inner_margin(Margin::symmetric(16, 5))
                .stroke(Stroke::new(1.0, BORDER)),
        )
        .show(&mut viewport, |ui| status_ui(ui, &state));

    egui::CentralPanel::default()
        .frame(
            Frame::new()
                .fill(Color32::from_rgb(26, 30, 39))
                .inner_margin(Margin::same(14)),
        )
        .show(&mut viewport, |ui| match state.route {
            Route::Home => home_ui(ui, &mut state),
            Route::Image | Route::Audio | Route::Language => {
                test::module_ui(ui, &mut state, &context, &mut store);
            }
            Route::Inspector => inspector::inspector_ui(ui, &mut host.state),
            Route::Dataset => {
                dataset::dataset_ui(ui, &mut store, &mut state.data, &context);
            }
        });
}

fn header_ui(ui: &mut Ui, state: &mut UiState) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("脑舟 Brain Ark")
                .size(21.0)
                .strong()
                .color(ACCENT),
        );
        ui.add_space(6.0);
        ui.label(RichText::new("多模态人脑仿真").size(12.0).color(TEXT_DIM));
        ui.add_space(16.0);
        for route in Route::ALL {
            let active = state.route == route;
            let text =
                RichText::new(route.title())
                    .size(13.0)
                    .color(if active { INK } else { TEXT_DIM });
            let button = Button::new(text)
                .fill(if active {
                    route.accent()
                } else {
                    Color32::from_rgb(30, 35, 45)
                })
                .corner_radius(CornerRadius::same(7));
            if ui.add(button).clicked() {
                state.route = route;
                state.tab = Tab::Test;
            }
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let has_tabs = !matches!(state.route, Route::Home | Route::Inspector | Route::Dataset);
            if has_tabs {
                for tab in [Tab::Learn, Tab::Test] {
                    let active = state.tab == tab;
                    let label = match tab {
                        Tab::Test => "测试",
                        Tab::Learn => "学习",
                    };
                    let button = Button::new(RichText::new(label).size(12.0).color(if active {
                        INK
                    } else {
                        TEXT_DIM
                    }))
                    .fill(if active {
                        WARM
                    } else {
                        Color32::from_rgb(30, 35, 45)
                    })
                    .corner_radius(CornerRadius::same(6));
                    if ui.add(button).clicked() {
                        state.tab = tab;
                    }
                }
                ui.add_space(8.0);
            }
            ui.label(
                RichText::new(state.route.capability())
                    .size(12.0)
                    .color(state.route.accent()),
            );
        });
    });
}

fn status_ui(ui: &mut Ui, state: &UiState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("●").size(9.0).color(ACCENT));
        ui.label(RichText::new(&state.status).size(12.0).color(TEXT_DIM));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new("合成刺激 · 演示级模型，非生产级识别")
                    .size(11.0)
                    .color(TEXT_DIM),
            );
        });
    });
}

// ---------------------------------------------------------------- 主界面

fn home_ui(ui: &mut Ui, state: &mut UiState) {
    ui.label(RichText::new("选择一个模态").size(20.0).strong());
    ui.label(
        RichText::new(
            "人脑的能力不止于识别面孔。三个模态各自独立进入，每个模态下分「测试」与「学习」两个子界面；\
             「模型」不是第四种能力，而是把网络内部摊开来看；「数据」也不是能力，那里管的是训练集与测试集本身。",
        )
        .size(12.0)
        .color(TEXT_DIM),
    );
    ui.add_space(10.0);

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for route in [
                    Route::Image,
                    Route::Audio,
                    Route::Language,
                    Route::Inspector,
                ] {
                    let rect_size = vec2(320.0, 172.0);
                    let (rect, response) = ui.allocate_exact_size(rect_size, Sense::click());
                    let hot = response.hovered();
                    ui.painter().rect_filled(
                        rect,
                        CornerRadius::same(12),
                        if hot { CARD_BG_ACTIVE } else { CARD_BG },
                    );
                    ui.painter().rect_stroke(
                        rect,
                        CornerRadius::same(12),
                        Stroke::new(if hot { 1.6 } else { 1.0 }, route.accent()),
                        StrokeKind::Inside,
                    );
                    let mut inner = ui.new_child(
                        UiBuilder::new()
                            .max_rect(rect.shrink(16.0))
                            .layout(Layout::top_down(Align::Min)),
                    );
                    home_card(&mut inner, state, route);
                    if hot {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    if response.clicked() {
                        state.route = route;
                        state.tab = Tab::Test;
                    }
                }
            });
        });
}

fn home_card(ui: &mut Ui, state: &mut UiState, route: Route) {
    ui.label(
        RichText::new(route.title())
            .size(22.0)
            .strong()
            .color(route.accent()),
    );
    ui.label(RichText::new(route.capability()).size(13.0).strong());
    ui.add_space(4.0);

    // 第四张卡不是「再一种能力」，而是换一个视角看同一个模型，
    // 所以左下角那行不写「内置样例 N 项」，写它到底能看到什么。
    let (info, description) = match route {
        Route::Image => (
            format!("数据集 {} 项", state.image.gallery.len()),
            "颞叶面孔斑块：判断两张照片是否同一个人。",
        ),
        Route::Audio => (
            format!("数据集 {} 项", state.audio.clips.len()),
            "听觉皮层 A1/A2：判断两段语音是否同一说话人。",
        ),
        Route::Language => (
            format!("数据集 {} 项", state.language.words.len()),
            "韦尼克—布洛卡通路：判断两个词是否近义。",
        ),
        Route::Inspector => (
            "8 个仿真系统 · 逐 tick 采样".to_owned(),
            "ECS 内部：每个实体的组件、权重与膜电位，每个系统的耗时与遍历量。",
        ),
        // 数据页目前不在主界面的卡片里：它是资产管理入口，不是一种模态。
        // 分支留着是为了让新增页面时 match 不必再改一次。
        Route::Dataset => (
            "训练集 · 测试集 · 未分配".to_owned(),
            "数据资产：本地文件入库、分类归置、随时核对文件落在哪。",
        ),
        Route::Home => (String::new(), ""),
    };
    ui.label(RichText::new(description).size(11.0).color(TEXT_DIM));
    ui.add_space(6.0);
    ui.label(RichText::new(info).size(11.0).color(TEXT_DIM));
    ui.add_space(6.0);

    let last = match route {
        Route::Image => state
            .image
            .result
            .map(|result| format!("最近：{:.1}%", result.fused_similarity * 100.0)),
        Route::Audio => state
            .audio
            .result
            .map(|result| format!("最近：{:.1}%", result.fused_similarity * 100.0)),
        Route::Language => state
            .language
            .result
            .map(|result| format!("最近：{:.1}%", result.fused_similarity * 100.0)),
        Route::Inspector | Route::Home | Route::Dataset => None,
    };
    let has_last = last.is_some();
    ui.label(
        RichText::new(last.unwrap_or_else(|| {
            if route == Route::Inspector {
                "随时可进入".to_owned()
            } else {
                "尚未测试".to_owned()
            }
        }))
        .size(11.0)
        .color(if has_last { DIFF_COLOR } else { TEXT_DIM }),
    );
}
