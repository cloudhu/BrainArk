//! 数据集管理页：训练集、测试集与未分配样本的增删改查。
//!
//! 这一页的职责只有一个——让「库里到底有什么」变得可核对。因此宁可少画点
//! 装饰，也要把三件事摆在明处：每条数据属于哪个集合、它的类别标签是什么、
//! 以及文件在磁盘上的位置。
//!
//! 缩略图是**懒加载**的：只在卡片真的要画出来时才解码。一次性解码整个库，
//! 用户滚不到的那几百张图也会被算进去，切一次模态就卡一次。
#![allow(clippy::missing_errors_doc)]
#![allow(missing_docs)]

use std::collections::HashMap;

use egui::{
    Align, Button, Color32, Context, CornerRadius, Key, Layout, Rect, RichText, ScrollArea, Sense,
    Stroke, StrokeKind, TextEdit, TextureHandle, Ui, UiBuilder, pos2, vec2,
};

use crate::dataset::{self, Dataset, Entry, ImportReport, Kind, Split};
use crate::ui::{
    ACCENT, BORDER, CARD_BG, CARD_BG_ACTIVE, TEXT, TEXT_DIM, WARM, chip, section_title, shorten,
};

/// 右侧详情栏宽度。
const SIDE_WIDTH: f32 = 344.0;
/// 网格卡片尺寸。
const CARD_WIDTH: f32 = 152.0;
const CARD_HEIGHT: f32 = 148.0;
/// 预览区高度。三种模态统一，卡片才会排成整齐的行。
const THUMB_HEIGHT: f32 = 82.0;

/// 页面状态。
pub struct DatasetView {
    /// 当前模态。
    pub kind: Kind,
    /// 当前集合筛选，`None` 表示全部。
    pub split: Option<Split>,
    /// 选中条目。
    pub selected: Option<u64>,
    /// 状态栏消息。
    pub message: String,
    /// 标签输入框内容。
    label_draft: String,
    /// 输入框内容属于哪个条目。切换选中时必须重置，否则会拿上一条的草稿覆盖。
    label_for: Option<u64>,
    /// 等待二次确认的删除。
    confirm_remove: Option<u64>,
    /// 手录词条的输入框。
    word_draft: String,
    /// 缓存对应的 `(库版本, 模态)`。
    cache_key: (u64, Kind),
    textures: HashMap<u64, TextureHandle>,
    waves: HashMap<u64, Vec<f32>>,
    /// 解码失败的条目，界面上标出来而不是画个空白。
    broken: HashMap<u64, String>,
}

impl Default for DatasetView {
    fn default() -> Self {
        Self {
            kind: Kind::Image,
            split: None,
            selected: None,
            message: String::new(),
            label_draft: String::new(),
            label_for: None,
            confirm_remove: None,
            word_draft: String::new(),
            cache_key: (u64::MAX, Kind::Image),
            textures: HashMap::new(),
            waves: HashMap::new(),
            broken: HashMap::new(),
        }
    }
}

impl DatasetView {
    /// 库版本或模态变了就丢掉缓存。
    ///
    /// 不做增量比对是刻意的：上传、删除、换集合都会改动条目，增量逻辑一旦漏掉
    /// 一种情况，界面上就会出现「条目没了但图还在」这种更难查的错。
    fn refresh(&mut self, store: &Dataset) {
        if self.cache_key == (store.revision(), self.kind) {
            return;
        }
        self.cache_key = (store.revision(), self.kind);
        self.textures.clear();
        self.waves.clear();
        self.broken.clear();
        if self
            .selected
            .and_then(|id| store.find(id))
            .is_none_or(|entry| entry.kind != self.kind)
        {
            self.selected = None;
            self.label_for = None;
        }
    }
}

/// 页面动作。渲染阶段只记录，等借用结束再统一执行。
enum Action {
    Select(u64),
    SetKind(Kind),
    FilterSplit(Option<Split>),
    MoveTo(u64, Split),
    Relabel(u64, String),
    AskRemove(u64),
    Remove(u64),
    ImportFiles,
    AddWord,
    Reveal,
}

// ---------------------------------------------------------------- 入口

pub fn dataset_ui(ui: &mut Ui, store: &mut Dataset, view: &mut DatasetView, ctx: &Context) {
    view.refresh(store);

    for note in store.notes() {
        ui.label(
            RichText::new(format!("注意：{note}"))
                .size(12.0)
                .color(WARM),
        );
    }

    let mut action = toolbar_ui(ui, store, view);
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!(
                "库：{}",
                shorten(&store.root().display().to_string(), 58)
            ))
            .size(11.0)
            .color(TEXT_DIM),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(format!(
                    "共 {} 条 · 训练 {} · 测试 {} · 未分配 {}",
                    store.total(),
                    store.count_split(Split::Train),
                    store.count_split(Split::Test),
                    store.count_split(Split::Unassigned)
                ))
                .size(11.0)
                .color(TEXT_DIM),
            );
        });
    });
    ui.add_space(6.0);

    let available = ui.available_size();
    let left_width = (available.x - SIDE_WIDTH - 14.0).max(320.0);
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            vec2(left_width, available.y),
            Layout::top_down(Align::Min),
            |ui| {
                if let Some(id) = grid_ui(ui, store, view, ctx) {
                    action = Some(Action::Select(id));
                }
            },
        );
        ui.add_space(14.0);
        ui.allocate_ui_with_layout(
            vec2(SIDE_WIDTH, available.y),
            Layout::top_down(Align::Min),
            |ui| detail_ui(ui, store, view, &mut action),
        );
    });

    apply(action, store, view);
}

// ---------------------------------------------------------------- 工具栏

fn toolbar_ui(ui: &mut Ui, store: &Dataset, view: &DatasetView) -> Option<Action> {
    let mut action = None;
    ui.horizontal(|ui| {
        for kind in Kind::ALL {
            let active = view.kind == kind;
            let count = store.filtered(kind, None).len();
            let text = RichText::new(format!("{} {count}", kind.title()))
                .size(12.0)
                .color(if active {
                    Color32::from_rgb(16, 19, 25)
                } else {
                    TEXT_DIM
                });
            let button = Button::new(text)
                .fill(if active {
                    kind_accent(kind)
                } else {
                    Color32::from_rgb(30, 35, 45)
                })
                .corner_radius(CornerRadius::same(6));
            if ui.add(button).clicked() && !active {
                action = Some(Action::SetKind(kind));
            }
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // 集合筛选。数量按当前模态统计，否则「训练 0」会让人以为全仓库没有训练数据。
        for split in [
            None,
            Some(Split::Train),
            Some(Split::Test),
            Some(Split::Unassigned),
        ] {
            let active = view.split == split;
            let (label, count) = match split {
                None => ("全部".to_owned(), store.filtered(view.kind, None).len()),
                Some(split) => (split.title().to_owned(), store.count(view.kind, split)),
            };
            let text = RichText::new(format!("{label} {count}"))
                .size(12.0)
                .color(if active {
                    Color32::from_rgb(16, 19, 25)
                } else {
                    TEXT_DIM
                });
            let button = Button::new(text)
                .fill(if active {
                    split_color(split)
                } else {
                    Color32::from_rgb(30, 35, 45)
                })
                .corner_radius(CornerRadius::same(6));
            if ui.add(button).clicked() && !active {
                action = Some(Action::FilterSplit(split));
            }
        }

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.add(secondary_button("打开目录")).clicked() {
                action = Some(Action::Reveal);
            }
            ui.add_space(6.0);
            if ui.add(secondary_button("导入文件")).clicked() {
                action = Some(Action::ImportFiles);
            }
        });
    });
    action
}

fn secondary_button(text: &str) -> Button<'_> {
    Button::new(RichText::new(text).size(12.0).color(TEXT))
        .fill(Color32::from_rgb(38, 44, 56))
        .corner_radius(CornerRadius::same(6))
}

// ---------------------------------------------------------------- 网格

fn grid_ui(ui: &mut Ui, store: &Dataset, view: &mut DatasetView, ctx: &Context) -> Option<u64> {
    let entries = store.filtered(view.kind, view.split);
    if entries.is_empty() {
        empty_state(ui, store, view);
        return None;
    }

    let mut picked = None;
    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing = vec2(10.0, 10.0);
            ui.horizontal_wrapped(|ui| {
                for entry in &entries {
                    let selected = view.selected == Some(entry.id);
                    let (rect, response) =
                        ui.allocate_exact_size(vec2(CARD_WIDTH, CARD_HEIGHT), Sense::click());
                    card_frame(ui, rect, selected, response.hovered());
                    let mut inner = ui.new_child(
                        UiBuilder::new()
                            .max_rect(rect.shrink(9.0))
                            .layout(Layout::top_down(Align::Min)),
                    );
                    // 卡片里三行内容挨得紧，用全局的 6px 行距会顶出边框。
                    inner.spacing_mut().item_spacing.y = 2.0;
                    card_body(&mut inner, entry, store, view, ctx);
                    let hit = ui.interact(
                        rect,
                        egui::Id::new(("dataset-card", entry.id)),
                        Sense::click(),
                    );
                    if hit.clicked() {
                        picked = Some(entry.id);
                    }
                    if hit.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                }
            });
        });
    picked
}

fn card_frame(ui: &Ui, rect: Rect, selected: bool, hovered: bool) {
    ui.painter().rect_filled(
        rect,
        CornerRadius::same(10),
        if selected { CARD_BG_ACTIVE } else { CARD_BG },
    );
    let stroke = if selected {
        Stroke::new(1.6, ACCENT)
    } else if hovered {
        Stroke::new(1.4, ACCENT.gamma_multiply(0.7))
    } else {
        Stroke::new(1.0, BORDER)
    };
    ui.painter()
        .rect_stroke(rect, CornerRadius::same(10), stroke, StrokeKind::Inside);
}

fn card_body(ui: &mut Ui, entry: &Entry, store: &Dataset, view: &mut DatasetView, ctx: &Context) {
    let width = CARD_WIDTH - 18.0;
    thumb_ui(ui, entry, store, view, ctx, width);
    ui.add_space(4.0);
    ui.label(
        RichText::new(shorten(&entry.title, 12))
            .size(12.0)
            .strong()
            .color(TEXT),
    );
    ui.horizontal(|ui| {
        ui.label(chip(entry.split.short(), split_color(Some(entry.split))));
        let detail = if entry.label.is_empty() {
            dataset::human_bytes(entry.bytes)
        } else {
            shorten(&entry.label, 6)
        };
        ui.label(RichText::new(detail).size(10.0).color(TEXT_DIM));
    });
}

fn thumb_ui(
    ui: &mut Ui,
    entry: &Entry,
    store: &Dataset,
    view: &mut DatasetView,
    ctx: &Context,
    width: f32,
) {
    let size = vec2(width, THUMB_HEIGHT);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(20, 23, 30));

    if let Some(reason) = view.broken.get(&entry.id) {
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            shorten(reason, 12),
            egui::FontId::proportional(10.0),
            WARM,
        );
        return;
    }

    match entry.kind {
        Kind::Image => {
            if !view.textures.contains_key(&entry.id)
                && let Some(path) = store.path_of(entry)
            {
                match image::open(&path) {
                    Ok(image) => {
                        let texture = crate::ui::test::upload_texture(
                            ctx,
                            &format!("dataset-image-{}", entry.id),
                            &crate::ui::test::texture_source(&image),
                        );
                        view.textures.insert(entry.id, texture);
                    }
                    Err(error) => {
                        view.broken.insert(entry.id, format!("{error}"));
                        return;
                    }
                }
            }
            if let Some(texture) = view.textures.get(&entry.id) {
                let source = texture.size_vec2();
                let scale = (rect.width() / source.x).min(rect.height() / source.y);
                let target = Rect::from_center_size(rect.center(), source * scale);
                ui.painter().image(
                    texture.id(),
                    target,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        }
        Kind::Audio => {
            if !view.waves.contains_key(&entry.id)
                && let Some(path) = store.path_of(entry)
            {
                match crate::voice::load_wav(&path) {
                    Ok((pcm, _rate)) => {
                        let wave = crate::ui::test::downsample(&pcm, 240);
                        view.waves.insert(entry.id, wave);
                    }
                    Err(error) => {
                        view.broken.insert(entry.id, error);
                        return;
                    }
                }
            }
            if let Some(wave) = view.waves.get(&entry.id) {
                crate::ui::test::draw_wave(ui, rect, wave, Color32::from_rgb(150, 130, 255));
            }
        }
        Kind::Text => {
            ui.painter()
                .rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(24, 28, 37));
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                shorten(&entry.title, 4),
                egui::FontId::proportional(24.0),
                Color32::from_rgb(120, 205, 160),
            );
        }
    }
}

fn empty_state(ui: &mut Ui, store: &Dataset, view: &DatasetView) {
    let split_text = view
        .split
        .map_or("全部分组".to_owned(), |s| s.title().to_owned());
    ui.add_space(40.0);
    ui.vertical_centered(|ui| {
        ui.label(
            RichText::new(format!(
                "{} · {} 下还没有数据",
                view.kind.title(),
                split_text
            ))
            .size(15.0)
            .strong()
            .color(TEXT_DIM),
        );
        ui.add_space(6.0);
        ui.label(
            RichText::new("点右上角「导入文件」，或把文件直接放进库目录再切一次模态。")
                .size(12.0)
                .color(TEXT_DIM),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new(format!("当前库：{}", store.root().display()))
                .size(11.0)
                .color(TEXT_DIM),
        );
        if view.kind == Kind::Audio {
            ui.add_space(8.0);
            ui.label(
                RichText::new("音频只接受 WAV（未压缩 PCM）。项目自带解码器只认这一种。")
                    .size(11.0)
                    .color(WARM),
            );
        }
    });
}

// ---------------------------------------------------------------- 详情

fn detail_ui(ui: &mut Ui, store: &Dataset, view: &mut DatasetView, action: &mut Option<Action>) {
    distribution_ui(ui, store);
    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);

    let Some(entry) = view.selected.and_then(|id| store.find(id)) else {
        section_title(ui, "条目详情");
        ui.label(
            RichText::new("在左侧点一条数据，这里显示它的属性、标签与文件位置。")
                .size(12.0)
                .color(TEXT_DIM),
        );
        if view.kind == Kind::Text {
            ui.add_space(10.0);
            word_input(ui, view, action);
        }
        return;
    };

    // 选中换了人，输入框里的草稿必须跟着换，否则一点「应用」就把上一条的标签
    // 写到了这一条上。
    if view.label_for != Some(entry.id) {
        view.label_for = Some(entry.id);
        view.label_draft.clone_from(&entry.label);
        view.confirm_remove = None;
    }

    ui.label(RichText::new(shorten(&entry.title, 24)).size(15.0).strong());
    ui.label(
        RichText::new(format!(
            "#{} · {} · {} 入库",
            entry.id,
            entry.kind.title(),
            dataset::age_text(entry.added, dataset::now())
        ))
        .size(11.0)
        .color(TEXT_DIM),
    );
    if entry.builtin {
        ui.label(RichText::new("随程序内置").size(10.0).color(TEXT_DIM));
    }

    ui.add_space(8.0);
    ui.label(RichText::new("所属集合").size(11.0).color(TEXT_DIM));
    ui.horizontal(|ui| {
        for split in Split::ALL {
            let active = entry.split == split;
            let text = RichText::new(split.title()).size(11.0).color(if active {
                Color32::from_rgb(16, 19, 25)
            } else {
                TEXT_DIM
            });
            let button = Button::new(text)
                .fill(if active {
                    split_color(Some(split))
                } else {
                    Color32::from_rgb(30, 35, 45)
                })
                .corner_radius(CornerRadius::same(5));
            if ui.add(button).clicked() && !active {
                *action = Some(Action::MoveTo(entry.id, split));
            }
        }
    });

    ui.add_space(8.0);
    ui.label(RichText::new("类别标签").size(11.0).color(TEXT_DIM));
    let mut submitted = false;
    ui.horizontal(|ui| {
        let response = ui.add(
            TextEdit::singleline(&mut view.label_draft)
                .desired_width(190.0)
                .hint_text("训练时用来区分正类"),
        );
        submitted = response.lost_focus() && ui.input(|input| input.key_pressed(Key::Enter));
        if ui.add(secondary_button("应用")).clicked() {
            submitted = true;
        }
    });
    if submitted {
        *action = Some(Action::Relabel(entry.id, view.label_draft.clone()));
    }

    ui.add_space(10.0);
    let rows: Vec<(&str, String)> = vec![
        (
            "文件",
            entry
                .file_path()
                .map_or_else(|| "（词条内嵌在索引里）".to_owned(), str::to_owned),
        ),
        ("大小", dataset::human_bytes(entry.bytes)),
        (
            "正文",
            entry
                .text_body()
                .map_or_else(|| "—".to_owned(), str::to_owned),
        ),
    ];
    for (label, value) in rows {
        ui.horizontal(|ui| {
            ui.add_sized(
                vec2(38.0, 14.0),
                egui::Label::new(RichText::new(label).size(11.0).color(TEXT_DIM)),
            );
            ui.label(RichText::new(shorten(&value, 30)).size(11.0).color(TEXT));
        });
    }

    ui.add_space(12.0);
    if view.confirm_remove == Some(entry.id) {
        ui.label(
            RichText::new("删除会连同磁盘文件一起移除，无法撤销。")
                .size(11.0)
                .color(WARM),
        );
        ui.horizontal(|ui| {
            if ui
                .add(secondary_button_tinted(
                    "确认删除",
                    Color32::from_rgb(255, 120, 120),
                ))
                .clicked()
            {
                *action = Some(Action::Remove(entry.id));
            }
            if ui.add(secondary_button("取消")).clicked() {
                view.confirm_remove = None;
            }
        });
    } else if ui.add(secondary_button("删除这一条")).clicked() {
        *action = Some(Action::AskRemove(entry.id));
    }

    if view.kind == Kind::Text {
        ui.add_space(10.0);
        word_input(ui, view, action);
    }
}

fn word_input(ui: &mut Ui, view: &mut DatasetView, action: &mut Option<Action>) {
    ui.label(RichText::new("手动添加词条").size(11.0).color(TEXT_DIM));
    ui.horizontal(|ui| {
        let response = ui.add(
            TextEdit::singleline(&mut view.word_draft)
                .desired_width(190.0)
                .hint_text("输入一个词"),
        );
        let submitted = response.lost_focus() && ui.input(|input| input.key_pressed(Key::Enter));
        if ui.add(secondary_button("添加")).clicked() || submitted {
            *action = Some(Action::AddWord);
        }
    });
}

/// 三模态 × 三集合的分布。一行扫过去就知道训练集是不是空的。
fn distribution_ui(ui: &mut Ui, store: &Dataset) {
    section_title(ui, "分布");
    egui::Grid::new("dataset-distribution")
        .num_columns(4)
        .spacing([10.0, 5.0])
        .show(ui, |ui| {
            ui.label(RichText::new("").size(10.0));
            for split in Split::ALL {
                ui.label(RichText::new(split.short()).size(10.0).color(TEXT_DIM));
            }
            ui.end_row();
            for kind in Kind::ALL {
                ui.label(RichText::new(kind.title()).size(11.0).color(TEXT));
                for split in Split::ALL {
                    let count = store.count(kind, split);
                    let color = if count > 0 { TEXT } else { TEXT_DIM };
                    ui.label(
                        RichText::new(count.to_string())
                            .size(12.0)
                            .strong()
                            .color(color),
                    );
                }
                ui.end_row();
            }
        });
    if store.count_split(Split::Train) == 0 {
        ui.add_space(4.0);
        ui.label(
            RichText::new("训练集为空：学习页目前用的是代码内置的合成集，还没有读库。")
                .size(10.0)
                .color(TEXT_DIM),
        );
    }
}

// ---------------------------------------------------------------- 执行

fn apply(action: Option<Action>, store: &mut Dataset, view: &mut DatasetView) {
    let Some(action) = action else {
        return;
    };
    let result = match action {
        Action::Select(id) => {
            view.selected = Some(id);
            Ok(())
        }
        Action::SetKind(kind) => {
            view.kind = kind;
            view.selected = None;
            view.label_for = None;
            Ok(())
        }
        Action::FilterSplit(split) => {
            view.split = split;
            Ok(())
        }
        Action::MoveTo(id, split) => store.set_split(id, split),
        Action::Relabel(id, label) => store.set_label(id, &label),
        Action::AskRemove(id) => {
            view.confirm_remove = Some(id);
            Ok(())
        }
        Action::Remove(id) => {
            let outcome = store.remove(id);
            if outcome.is_ok() {
                view.selected = None;
                view.label_for = None;
                view.confirm_remove = None;
                "已删除".clone_into(&mut view.message);
            }
            outcome
        }
        Action::Reveal => store.reveal(),
        Action::ImportFiles => {
            import_files(store, view);
            Ok(())
        }
        Action::AddWord => {
            let word = view.word_draft.trim().to_owned();
            if word.is_empty() {
                return;
            }
            let split = view.split.unwrap_or(Split::Unassigned);
            let report = store.import_words(split, &word);
            if report.added_count() > 0 {
                view.word_draft.clear();
            }
            view.message = report.message();
            Ok(())
        }
    };
    if let Err(error) = result {
        view.message = error;
    }
}

fn import_files(store: &mut Dataset, view: &mut DatasetView) {
    let dialog = rfd::FileDialog::new().add_filter(view.kind.title(), view.kind.extensions());
    let Some(paths) = dialog.pick_files() else {
        return;
    };
    let split = view.split.unwrap_or(Split::Unassigned);

    if view.kind == Kind::Text {
        let mut merged = ImportReport::default();
        for path in paths {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let report = store.import_words(split, &text);
                    merged.added.extend(report.added);
                    merged.skipped += report.skipped;
                }
                Err(error) => merged.rejected.push(format!("{}：{error}", path.display())),
            }
        }
        view.message = merged.message();
        if let Some(first) = merged.rejected.first() {
            view.message = format!("{}；{}", view.message, first);
        }
        return;
    }

    let report = store.import_paths(view.kind, split, &paths);
    view.message = report.message();
    if let Some(first) = report.rejected.first() {
        // 只报第一条原因：状态栏放不下更多，而且通常第一批失败都是同一个原因。
        view.message = format!("{}；{}", view.message, first);
    }
}

// ---------------------------------------------------------------- 配色

const fn kind_accent(kind: Kind) -> Color32 {
    match kind {
        Kind::Image => ACCENT,
        Kind::Audio => Color32::from_rgb(150, 130, 255),
        Kind::Text => Color32::from_rgb(120, 205, 160),
    }
}

const fn split_color(split: Option<Split>) -> Color32 {
    match split {
        Some(Split::Train) => WARM,
        Some(Split::Test) => ACCENT,
        Some(Split::Unassigned) | None => Color32::from_rgb(96, 104, 120),
    }
}

fn secondary_button_tinted(text: &str, color: Color32) -> Button<'_> {
    Button::new(RichText::new(text).size(12.0).color(color))
        .fill(Color32::from_rgb(52, 30, 34))
        .corner_radius(CornerRadius::same(6))
}
