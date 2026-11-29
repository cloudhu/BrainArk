//! 三个模态的测试子界面。
//!
//! 三者结构完全相同：样本库 → 选 A/B → 确认比对 → 读判定与脑区激活。
//! 差异只在于「样本怎么预览」（图片 / 波形 / 词）与「激活哪些脑区」。
//! 因此把布局抽成 [`compare_layout`]，各模块只负责组装数据。

// 界面模块的布局常量与状态字段属于实现细节，不逐项写文档；
// 对外行为的说明放在模块级注释与各页函数的文档里。
#![allow(missing_docs)]
// 界面里的 `import`/`run` 返回的错误是给人看的一句话，直接显示在状态栏里，
// 不需要再为它们写 `# Errors` 段；面板函数参数多是因为每个参数都是一项独立的
// 显示输入（结果行、结论、配色、动作回传），拆成结构体只会把调用处变得更长。
#![allow(clippy::missing_errors_doc, clippy::too_many_arguments)]

use std::fmt::Write as _;
use std::path::Path;

use egui::{
    Align, Button, Color32, Context, CornerRadius, Id, Layout, Margin, Rect, RichText, ScrollArea,
    Sense, Stroke, StrokeKind, TextureHandle, Ui, Vec2, pos2,
};

use crate::dataset::{Dataset, ImportReport, Kind, Split};
use crate::face::{self, FaceFeatures, FaceSignature};
use crate::lexicon::{self, LanguageSignature};
use crate::ui::{
    ACCENT, CARD_BG, DIFF_COLOR, INK, Route, SAME_COLOR, TEXT_DIM, THUMB_EDGE, Tab, UiState, WARM,
    activation_row, card_frame, chip, primary_button, shorten, similarity_row, verdict_block,
};
use crate::voice::{self, VoiceFeatures, VoiceSignature};

/// 本地照片上屏时的最长边上限。
const TEXTURE_MAX_EDGE: u32 = 720;

/// 样本来源。库里只有两类：随程序内置的，和用户放进去的。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// 随程序内置。
    Builtin,
    /// 用户导入。
    Library,
}

impl Origin {
    const fn text(self) -> &'static str {
        match self {
            Self::Builtin => "内置样例",
            Self::Library => "数据集",
        }
    }
}

/// 卡片预览形态。
pub enum Preview {
    /// 图片缩略图。
    Texture(TextureHandle),
    /// 音频波形（已降采样）。
    Wave(Vec<f32>),
    /// 词条文本。
    Word(String),
}

impl Preview {
    /// 预览区是否已经写出了卡片的名字。
    ///
    /// 词卡把词本身画成大字，标签行再写一遍同一个词就是纯粹的重复——
    /// 一屏 24 张卡，重复 24 次读起来很累，还会把卡片撑高一行。
    const fn shows_label(&self) -> bool {
        !matches!(self, Self::Word(_))
    }
}

/// 一张卡片的呈现数据。
pub struct CardView<'a> {
    pub label: &'a str,
    pub origin: &'a str,
    pub preview: Preview,
    pub badge: Option<(&'static str, Color32)>,
}

/// 库里的条目在卡片上带的角标。
///
/// 训练集样本也允许拿来比对（自检时有用），但必须标出来：拿训练集评估，
/// 准确率必然虚高，而这个界面上恰恰最容易被这个数字骗到。
pub fn split_badge(split: Split) -> Option<(&'static str, Color32)> {
    match split {
        Split::Train => Some(("训练集", crate::ui::WARM)),
        Split::Test => None,
        Split::Unassigned => Some(("未分配", Color32::from_rgb(120, 128, 144))),
    }
}

// ---------------------------------------------------------------- 图像

/// 图像库条目。
pub struct GalleryItem {
    /// 对应数据集条目编号，同步时用来恢复 A/B 选择。
    pub entry_id: u64,
    pub label: String,
    pub origin: Origin,
    /// 所属集合，决定卡片角标。
    pub split: Split,
    pub features: FaceFeatures,
    pub texture: TextureHandle,
}

#[derive(Default)]
pub struct ImageState {
    pub gallery: Vec<GalleryItem>,
    pub a: Option<usize>,
    pub b: Option<usize>,
    pub result: Option<face::Comparison>,
    pub sig_a: Option<FaceSignature>,
    pub sig_b: Option<FaceSignature>,
    /// 已同步的库版本，`None` 表示还没同步过。
    pub revision: Option<u64>,
    /// 读取失败的条目，界面上用一行小字交代，不能静默跳过。
    pub failures: Vec<String>,
}

impl ImageState {
    /// 从数据集库重建样本列表。
    ///
    /// 库版本没变就直接返回——这是每帧都会调用的路径，不能每次都解码图片、
    /// 上传纹理。版本一变就整表重建，不做增量：漏掉一种增量情况会出现
    /// 「条目已删但图还在」，比多花几十毫秒糟得多。
    pub fn sync(&mut self, store: &Dataset, ctx: &Context) {
        if self.revision == Some(store.revision()) {
            return;
        }
        self.revision = Some(store.revision());
        let a_id = self
            .a
            .and_then(|index| self.gallery.get(index))
            .map(|item| item.entry_id);
        let b_id = self
            .b
            .and_then(|index| self.gallery.get(index))
            .map(|item| item.entry_id);

        self.gallery.clear();
        self.failures.clear();
        for entry in store.filtered(Kind::Image, None) {
            let Some(path) = store.path_of(entry) else {
                continue;
            };
            let Ok(image) = image::open(&path) else {
                self.failures.push(entry.title.clone());
                continue;
            };
            let features = face::extract_features_from_image(&image);
            let texture = upload_texture(ctx, &entry.title, &texture_source(&image));
            self.gallery.push(GalleryItem {
                entry_id: entry.id,
                label: entry.title.clone(),
                origin: if entry.builtin {
                    Origin::Builtin
                } else {
                    Origin::Library
                },
                split: entry.split,
                features,
                texture,
            });
        }

        self.a = a_id.and_then(|id| self.gallery.iter().position(|item| item.entry_id == id));
        self.b = b_id.and_then(|id| self.gallery.iter().position(|item| item.entry_id == id));
        self.invalidate();
    }
    pub fn toggle(&mut self, index: usize) {
        self.invalidate();
        (self.a, self.b) = toggle_slot(self.a, self.b, index);
    }

    pub fn invalidate(&mut self) {
        self.result = None;
        self.sig_a = None;
        self.sig_b = None;
    }

    pub fn run(&mut self) {
        let (Some(a), Some(b)) = (self.a, self.b) else {
            return;
        };
        let (sig_a, sig_b) =
            face::simulate_pair(&self.gallery[a].features, &self.gallery[b].features, 42);
        self.result = Some(face::compare(&sig_a, &sig_b));
        self.sig_a = Some(sig_a);
        self.sig_b = Some(sig_b);
    }
}

// ---------------------------------------------------------------- 音频

/// 音频库条目。
pub struct AudioClip {
    /// 对应数据集条目编号。
    pub entry_id: u64,
    pub label: String,
    pub origin: Origin,
    pub split: Split,
    pub features: VoiceFeatures,
    /// 降采样后的波形，仅用于绘制。
    pub wave: Vec<f32>,
}

#[derive(Default)]
pub struct AudioState {
    pub clips: Vec<AudioClip>,
    pub a: Option<usize>,
    pub b: Option<usize>,
    pub result: Option<voice::VoiceComparison>,
    pub sig_a: Option<VoiceSignature>,
    pub sig_b: Option<VoiceSignature>,
    /// 已同步的库版本。
    pub revision: Option<u64>,
    /// 读取失败的条目。
    pub failures: Vec<String>,
}

impl AudioState {
    /// 从数据集库重建音频列表。语义同 [`ImageState::sync`]。
    pub fn sync(&mut self, store: &Dataset, _ctx: &Context) {
        if self.revision == Some(store.revision()) {
            return;
        }
        self.revision = Some(store.revision());
        let a_id = self
            .a
            .and_then(|index| self.clips.get(index))
            .map(|clip| clip.entry_id);
        let b_id = self
            .b
            .and_then(|index| self.clips.get(index))
            .map(|clip| clip.entry_id);

        self.clips.clear();
        self.failures.clear();
        for entry in store.filtered(Kind::Audio, None) {
            let Some(path) = store.path_of(entry) else {
                continue;
            };
            let Ok((pcm, sample_rate)) = voice::load_wav(&path) else {
                self.failures.push(entry.title.clone());
                continue;
            };
            let features = voice::extract_features(&pcm, sample_rate);
            self.clips.push(AudioClip {
                entry_id: entry.id,
                label: entry.title.clone(),
                origin: if entry.builtin {
                    Origin::Builtin
                } else {
                    Origin::Library
                },
                split: entry.split,
                features,
                wave: downsample(&pcm, 240),
            });
        }

        self.a = a_id.and_then(|id| self.clips.iter().position(|clip| clip.entry_id == id));
        self.b = b_id.and_then(|id| self.clips.iter().position(|clip| clip.entry_id == id));
        self.invalidate();
    }

    pub fn toggle(&mut self, index: usize) {
        self.invalidate();
        (self.a, self.b) = toggle_slot(self.a, self.b, index);
    }

    pub fn invalidate(&mut self) {
        self.result = None;
        self.sig_a = None;
        self.sig_b = None;
    }

    pub fn run(&mut self) {
        let (Some(a), Some(b)) = (self.a, self.b) else {
            return;
        };
        let (sig_a, sig_b) =
            voice::simulate_pair(&self.clips[a].features, &self.clips[b].features, 42);
        self.result = Some(voice::compare(&sig_a, &sig_b));
        self.sig_a = Some(sig_a);
        self.sig_b = Some(sig_b);
    }
}

// ---------------------------------------------------------------- 语言

/// 语言库条目。
pub struct WordItem {
    /// 对应数据集条目编号。
    pub entry_id: u64,
    /// 词本身。
    pub word: String,
    /// 词类，取自内置词表；库外词条没有。
    pub class: Option<&'static str>,
    /// 语义特征。库外词条没有语义坐标，只能标成不可比对。
    pub features: Option<lexicon::WordFeatures>,
    pub split: Split,
}

#[derive(Default)]
pub struct LanguageState {
    pub words: Vec<WordItem>,
    pub a: Option<usize>,
    pub b: Option<usize>,
    pub result: Option<lexicon::LanguageComparison>,
    pub sig_a: Option<LanguageSignature>,
    pub sig_b: Option<LanguageSignature>,
    /// 已同步的库版本。
    pub revision: Option<u64>,
}

impl LanguageState {
    /// 从数据集库重建词表。
    ///
    /// 库里的词条可以随便加，但只有内置词表里的词有语义坐标——语义是手工
    /// 标定的，不是一个能从字形算出来的量。库外词条照样显示，标成「无特征」，
    /// 点了会明确说不能比对，而不是给出一个凭空捏造的相似度。
    pub fn sync(&mut self, store: &Dataset) {
        if self.revision == Some(store.revision()) {
            return;
        }
        self.revision = Some(store.revision());
        let a_id = self
            .a
            .and_then(|index| self.words.get(index))
            .map(|item| item.entry_id);
        let b_id = self
            .b
            .and_then(|index| self.words.get(index))
            .map(|item| item.entry_id);

        self.words.clear();
        for entry in store.filtered(Kind::Text, None) {
            let word = entry.title.clone();
            let found = lexicon::lookup(&word);
            self.words.push(WordItem {
                entry_id: entry.id,
                class: found.map(|item| item.class.label()),
                features: lexicon::features_by_word(&word),
                split: entry.split,
                word,
            });
        }

        self.a = a_id.and_then(|id| self.words.iter().position(|item| item.entry_id == id));
        self.b = b_id.and_then(|id| self.words.iter().position(|item| item.entry_id == id));
        self.invalidate();
    }

    pub fn toggle(&mut self, index: usize) {
        self.invalidate();
        (self.a, self.b) = toggle_slot(self.a, self.b, index);
    }

    pub fn invalidate(&mut self) {
        self.result = None;
        self.sig_a = None;
        self.sig_b = None;
    }

    pub fn run(&mut self) -> Result<(), String> {
        let (Some(a), Some(b)) = (self.a, self.b) else {
            return Err("请先选定两个词".to_owned());
        };
        let feats = |item: &WordItem| {
            item.features
                .clone()
                .ok_or_else(|| format!("「{}」不在内置词表里，没有语义坐标，无法比对", item.word))
        };
        let fa = feats(&self.words[a])?;
        let fb = feats(&self.words[b])?;
        let (sig_a, sig_b) = lexicon::simulate_pair(&fa, &fb, 42);
        self.result = Some(lexicon::compare(&sig_a, &sig_b));
        self.sig_a = Some(sig_a);
        self.sig_b = Some(sig_b);
        Ok(())
    }
}

// ---------------------------------------------------------------- 选择规则

/// 点击规则：已选中则取消；未选则占 A，再占 B，两槽都满时顶替 B。
pub fn toggle_slot(
    a: Option<usize>,
    b: Option<usize>,
    index: usize,
) -> (Option<usize>, Option<usize>) {
    if a == Some(index) {
        (None, b)
    } else if b == Some(index) {
        (a, None)
    } else if a.is_none() {
        (Some(index), b)
    } else {
        (a, Some(index))
    }
}

/// 共享的比对布局：左样本库、右比对栏。返回被点击的卡片下标。
fn compare_layout(
    ui: &mut Ui,
    cards: &[CardView<'_>],
    a: Option<usize>,
    b: Option<usize>,
    guide: &str,
    result_rows: &[(&str, f32, Option<f32>)],
    verdict: Option<(&str, Color32)>,
    traces: &[(String, f32)],
    accent: Color32,
    action: &mut Option<Action>,
) {
    egui::Panel::right(Id::new("compare-side"))
        .exact_size(348.0)
        .frame(
            egui::Frame::new()
                .fill(Color32::from_rgb(23, 27, 35))
                .inner_margin(Margin::same(14)),
        )
        .show(ui, |ui| {
            side_panel(ui, cards, a, b, result_rows, verdict, accent, action);
        });

    egui::Panel::bottom(Id::new("compare-traces"))
        .exact_size(142.0)
        .frame(
            egui::Frame::new()
                .fill(Color32::from_rgb(23, 27, 35))
                .inner_margin(Margin::symmetric(16, 10)),
        )
        .show(ui, |ui| {
            activation_panel(ui, traces, accent);
        });

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(Color32::from_rgb(26, 30, 39))
                .inner_margin(Margin::same(14)),
        )
        .show(ui, |ui| {
            gallery_panel(ui, cards, a, b, guide, action);
        });
}

/// 侧栏上触发的动作。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// 确认比对。
    Confirm,
    /// 交换 A/B。
    Swap,
    /// 清空。
    Clear,
    /// A 复制到 B。
    CopyA,
    /// 打开文件对话框导入。
    Import,
}

fn side_panel(
    ui: &mut Ui,
    cards: &[CardView<'_>],
    a: Option<usize>,
    b: Option<usize>,
    result_rows: &[(&str, f32, Option<f32>)],
    verdict: Option<(&str, Color32)>,
    accent: Color32,
    action: &mut Option<Action>,
) {
    crate::ui::section_title(ui, "比对对象");
    ui.add_space(2.0);
    slot_card(ui, "A", ACCENT, a.and_then(|index| cards.get(index)));
    slot_card(ui, "B", WARM, b.and_then(|index| cards.get(index)));

    ui.horizontal(|ui| {
        let any = a.is_some() || b.is_some();
        if ui
            .add_enabled(any, Button::new(RichText::new("交换 A/B").size(12.0)))
            .clicked()
        {
            *action = Some(Action::Swap);
        }
        if ui
            .add_enabled(any, Button::new(RichText::new("清空").size(12.0)))
            .clicked()
        {
            *action = Some(Action::Clear);
        }
        if ui
            .add_enabled(
                a.is_some(),
                Button::new(RichText::new("A 置为 B").size(12.0)),
            )
            .clicked()
        {
            *action = Some(Action::CopyA);
        }
    });

    ui.add_space(8.0);
    let ready = a.is_some() && b.is_some();
    let text = if ready {
        "确认比对"
    } else {
        "请先选定两项"
    };
    if ui
        .add(primary_button(
            RichText::new(text).size(16.0).strong(),
            ready,
            ui.available_width(),
        ))
        .clicked()
        && ready
    {
        *action = Some(Action::Confirm);
    }

    ui.add_space(10.0);
    ui.separator();
    crate::ui::section_title(ui, "判定结果");
    ui.add_space(2.0);

    let Some((verdict_text, color)) = verdict else {
        ui.label(
            RichText::new("尚未比对。选定两项后点击「确认比对」。")
                .size(12.0)
                .color(TEXT_DIM),
        );
        return;
    };
    verdict_block(ui, verdict_text, color);
    ui.add_space(6.0);
    for (label, value, threshold) in result_rows {
        similarity_row(ui, label, *value, *threshold);
    }
    ui.label(
        RichText::new("橙色竖线为判定阈值")
            .size(10.0)
            .color(TEXT_DIM),
    );
    let _ = accent;
}

fn slot_card(ui: &mut Ui, tag: &str, color: Color32, card: Option<&CardView<'_>>) {
    card_frame(false).show(ui, |ui| match card {
        Some(card) => {
            ui.horizontal(|ui| {
                preview(ui, &card.preview, 46.0);
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label(chip(tag, color));
                        ui.label(RichText::new(shorten(card.label, 14)).size(13.0).strong());
                    });
                    ui.label(RichText::new(card.origin).size(11.0).color(TEXT_DIM));
                });
            });
        }
        None => {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(46.0), Sense::hover());
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0, Color32::from_rgb(60, 68, 84)),
                    StrokeKind::Inside,
                );
                ui.vertical(|ui| {
                    ui.label(RichText::new(format!("{tag} · 未选择")).size(13.0));
                    ui.label(RichText::new("在左侧点选一项").size(11.0).color(TEXT_DIM));
                });
            });
        }
    });
}

fn gallery_panel(
    ui: &mut Ui,
    cards: &[CardView<'_>],
    a: Option<usize>,
    b: Option<usize>,
    guide: &str,
    action: &mut Option<Action>,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("样本库").size(16.0).strong());
        ui.label(RichText::new(guide).size(11.0).color(TEXT_DIM));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add(
                    Button::new(RichText::new("＋ 导入本地文件").size(13.0).color(INK))
                        .fill(ACCENT)
                        .corner_radius(CornerRadius::same(7)),
                )
                .clicked()
            {
                *action = Some(Action::Import);
            }
        });
    });
    ui.add_space(2.0);
    ui.separator();

    let mut clicked = None;
    // 手动分行而不是 `horizontal_wrapped`：后者在滚动区域内不会把超出的卡片折到
    // 下一行，第 7 张起会直接不渲染——实测音频模块 7 段语音只显示了 6 张。
    let per_row = ((ui.available_width() + 8.0) / (THUMB_EDGE + 26.0))
        .floor()
        .max(1.0) as usize;
    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for (row, chunk) in cards.chunks(per_row).enumerate() {
                ui.horizontal(|ui| {
                    for (column, card) in chunk.iter().enumerate() {
                        let index = row * per_row + column;
                        let badge = if a == Some(index) {
                            Some(("A", ACCENT))
                        } else if b == Some(index) {
                            Some(("B", WARM))
                        } else {
                            card.badge
                        };
                        if gallery_card(ui, index, card, badge) {
                            clicked = Some(index);
                        }
                    }
                });
            }
        });
    if let Some(index) = clicked {
        // 点击在库面板内部完成，选择状态由外层持有，故通过动作回传。
        *action = Some(Action::Confirm);
        // 用一个专门的通道传下标，避免把 Action 变成带状枚举。
        ui.ctx()
            .data_mut(|data| data.insert_temp(Id::new("selected-card"), index));
    }
}

fn gallery_card(
    ui: &mut Ui,
    index: usize,
    card: &CardView<'_>,
    badge: Option<(&str, Color32)>,
) -> bool {
    let active = badge.is_some();
    let inner = card_frame(active)
        .stroke(Stroke::new(
            if active { 1.5 } else { 1.0 },
            badge.map_or(Color32::from_rgb(48, 55, 68), |(_, color)| color),
        ))
        .show(ui, |ui| {
            // 卡片必须自己定宽：`horizontal_wrapped` 里的子 Ui 会撑满整行剩余宽度。
            ui.set_width(THUMB_EDGE);
            ui.vertical(|ui| {
                let response = preview(ui, &card.preview, THUMB_EDGE);
                // 词卡的名字已经在预览区画过，标签行只留 A/B 徽标与词性，
                // 且两者同排——徽标单独占一行会变成一颗看不出含义的小色块。
                let titled = card.preview.shows_label();
                if titled {
                    ui.horizontal(|ui| {
                        if let Some((tag, color)) = badge {
                            ui.label(chip(tag, color));
                        }
                        ui.label(RichText::new(shorten(card.label, 11)).size(13.0).strong());
                    });
                }
                ui.horizontal(|ui| {
                    let inline_badge = if titled { None } else { badge };
                    if let Some((tag, color)) = inline_badge {
                        ui.label(chip(tag, color));
                    }
                    ui.label(
                        RichText::new(shorten(card.origin, 16))
                            .size(11.0)
                            .color(TEXT_DIM),
                    );
                });
                response
            })
            .inner
        });

    let card_rect = inner.response.rect;
    let hit = ui.interact(card_rect, Id::new(("card", index)), Sense::click());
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

pub(crate) fn preview(ui: &mut Ui, preview: &Preview, edge: f32) -> egui::Response {
    match preview {
        Preview::Texture(texture) => {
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
            response
        }
        Preview::Wave(wave) => {
            let (rect, response) =
                ui.allocate_exact_size(Vec2::new(edge, edge * 0.5), Sense::click());
            draw_wave(ui, rect, wave, Color32::from_rgb(150, 130, 255));
            response
        }
        Preview::Word(word) => {
            let (rect, response) =
                ui.allocate_exact_size(Vec2::new(edge, edge * 0.42), Sense::click());
            ui.painter()
                .rect_filled(rect, CornerRadius::same(8), CARD_BG);
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                word,
                egui::FontId::proportional(edge * 0.24),
                Color32::from_rgb(120, 205, 160),
            );
            response
        }
    }
}

pub(crate) fn draw_wave(ui: &Ui, rect: Rect, wave: &[f32], color: Color32) {
    if wave.len() < 2 {
        return;
    }
    ui.painter()
        .rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(24, 27, 36));
    let mid = rect.center().y;
    let step = rect.width() / (wave.len() - 1) as f32;
    let amplify = rect.height() * 0.42;
    let points: Vec<egui::Pos2> = wave
        .iter()
        .enumerate()
        .map(|(index, value)| {
            pos2(
                rect.left() + index as f32 * step,
                mid - value.clamp(-1.0, 1.0) * amplify,
            )
        })
        .collect();
    ui.painter()
        .add(egui::Shape::line(points, Stroke::new(1.0, color)));
}

fn activation_panel(ui: &mut Ui, traces: &[(String, f32)], accent: Color32) {
    // 注明「相对峰值」：柱子是按最大值归一的，最强的脑区永远是 100%，
    // 不写清楚会让人以为它恒等于满激活。
    ui.label(RichText::new("脑区激活（相对峰值）").size(14.0).strong());
    if traces.is_empty() {
        ui.label(
            RichText::new("运行比对后，这里显示各脑区的相对激活强度。")
                .size(12.0)
                .color(TEXT_DIM),
        );
        return;
    }
    let peak = traces
        .iter()
        .map(|(_, value)| *value)
        .fold(0.0_f32, f32::max)
        .max(f32::EPSILON);
    ui.add_space(2.0);
    ui.columns(2, |columns| {
        let half = traces.len().div_ceil(2);
        for (slot, chunk) in traces.chunks(half.max(1)).enumerate() {
            for (label, value) in chunk {
                activation_row(&mut columns[slot], label, value / peak, accent);
            }
        }
    });
}

// ---------------------------------------------------------------- 装配

pub fn module_ui(ui: &mut Ui, state: &mut UiState, ctx: &Context, store: &mut Dataset) {
    if state.tab == Tab::Learn {
        crate::ui::learn::learning_ui(ui, state);
        return;
    }
    match state.route {
        Route::Image => image_module(ui, state, ctx, store),
        Route::Audio => audio_module(ui, state, ctx, store),
        Route::Language => language_module(ui, state, store),
        Route::Home | Route::Inspector | Route::Dataset => {}
    }
}

fn image_module(ui: &mut Ui, state: &mut UiState, ctx: &Context, store: &mut Dataset) {
    let cards: Vec<CardView<'_>> = state
        .image
        .gallery
        .iter()
        .map(|item| CardView {
            label: &item.label,
            origin: item.origin.text(),
            preview: Preview::Texture(item.texture.clone()),
            badge: split_badge(item.split),
        })
        .collect();

    let rows = state
        .image
        .result
        .map(|result| {
            vec![
                (
                    "融合相似度",
                    result.fused_similarity,
                    Some(face::SAME_PERSON_THRESHOLD),
                ),
                ("仿真身份嵌入", result.simulation_similarity, None),
                ("图像特征", result.image_similarity, None),
            ]
        })
        .unwrap_or_default();
    let verdict = state.image.result.map(|result| match result.verdict {
        face::Verdict::SamePerson => ("同一人", SAME_COLOR),
        face::Verdict::DifferentPerson => ("不同人", DIFF_COLOR),
    });
    let traces = image_traces(state);

    let (a, b) = (state.image.a, state.image.b);
    let mut action = None;
    compare_layout(
        ui,
        &cards,
        a,
        b,
        "点击卡片指定 A / B，再点一次取消",
        &rows,
        verdict,
        &traces,
        ACCENT,
        &mut action,
    );
    if let Some(index) = take_clicked(ui) {
        state.image.toggle(index);
        state.status = format!("已选择：{}", state.image.gallery[index].label);
        return;
    }
    match action {
        Some(Action::Confirm) => {
            state.image.run();
            if let Some(result) = state.image.result {
                state.status = format!(
                    "图像比对完成：融合相似度 {:.1}%",
                    result.fused_similarity * 100.0
                );
            }
        }
        Some(Action::Swap) => {
            std::mem::swap(&mut state.image.a, &mut state.image.b);
            state.image.invalidate();
            "已交换 A 与 B".clone_into(&mut state.status);
        }
        Some(Action::Clear) => {
            state.image.a = None;
            state.image.b = None;
            state.image.invalidate();
            "已清空比对对象".clone_into(&mut state.status);
        }
        Some(Action::CopyA) => {
            state.image.b = state.image.a;
            state.image.invalidate();
            "已把 A 复制到 B（自比应判「同一人」）".clone_into(&mut state.status);
        }
        Some(Action::Import) => {
            if let Some(paths) = rfd::FileDialog::new()
                .add_filter("图像", &["png", "jpg", "jpeg", "bmp", "webp"])
                .pick_files()
            {
                // 导入即入库：测试页不再有一份自己的临时列表。
                let report = store.import_paths(Kind::Image, Split::Test, &paths);
                state.image.sync(store, ctx);
                if let Some(id) = report.added.last()
                    && let Some(index) = state
                        .image
                        .gallery
                        .iter()
                        .position(|item| item.entry_id == *id)
                {
                    state.image.toggle(index);
                }
                state.status = import_status(&report);
            }
        }
        None => {}
    }
}

fn audio_module(ui: &mut Ui, state: &mut UiState, ctx: &Context, store: &mut Dataset) {
    let cards: Vec<CardView<'_>> = state
        .audio
        .clips
        .iter()
        .map(|clip| CardView {
            label: &clip.label,
            origin: clip.origin.text(),
            preview: Preview::Wave(clip.wave.clone()),
            badge: split_badge(clip.split),
        })
        .collect();

    let rows = state
        .audio
        .result
        .map(|result| {
            vec![
                (
                    "融合相似度",
                    result.fused_similarity,
                    Some(voice::SAME_SPEAKER_THRESHOLD),
                ),
                ("听觉嵌入", result.simulation_similarity, None),
                ("声纹频谱", result.spectrum_similarity, None),
            ]
        })
        .unwrap_or_default();
    let verdict = state.audio.result.map(|result| match result.verdict {
        voice::SpeakerVerdict::SameSpeaker => ("同一人", SAME_COLOR),
        voice::SpeakerVerdict::DifferentSpeaker => ("不同人", DIFF_COLOR),
    });
    let traces = audio_traces(state);

    let (a, b) = (state.audio.a, state.audio.b);
    let mut action = None;
    compare_layout(
        ui,
        &cards,
        a,
        b,
        "点击波形指定 A / B，再点一次取消",
        &rows,
        verdict,
        &traces,
        Color32::from_rgb(150, 130, 255),
        &mut action,
    );
    if let Some(index) = take_clicked(ui) {
        state.audio.toggle(index);
        state.status = format!("已选择：{}", state.audio.clips[index].label);
        return;
    }
    match action {
        Some(Action::Confirm) => {
            state.audio.run();
            if let Some(result) = state.audio.result {
                state.status = format!(
                    "声纹比对完成：融合相似度 {:.1}%",
                    result.fused_similarity * 100.0
                );
            }
        }
        Some(Action::Swap) => {
            std::mem::swap(&mut state.audio.a, &mut state.audio.b);
            state.audio.invalidate();
            "已交换 A 与 B".clone_into(&mut state.status);
        }
        Some(Action::Clear) => {
            state.audio.a = None;
            state.audio.b = None;
            state.audio.invalidate();
            "已清空比对对象".clone_into(&mut state.status);
        }
        Some(Action::CopyA) => {
            state.audio.b = state.audio.a;
            state.audio.invalidate();
            "已把 A 复制到 B".clone_into(&mut state.status);
        }
        Some(Action::Import) => {
            if let Some(paths) = rfd::FileDialog::new()
                .add_filter("WAV", &["wav"])
                .pick_files()
            {
                let report = store.import_paths(Kind::Audio, Split::Test, &paths);
                state.audio.sync(store, ctx);
                if let Some(id) = report.added.last()
                    && let Some(index) = state
                        .audio
                        .clips
                        .iter()
                        .position(|clip| clip.entry_id == *id)
                {
                    state.audio.toggle(index);
                }
                state.status = import_status(&report);
            }
        }
        None => {}
    }
    let _ = ctx;
}

fn language_module(ui: &mut Ui, state: &mut UiState, store: &mut Dataset) {
    let cards: Vec<CardView<'_>> = state
        .language
        .words
        .iter()
        .map(|item| CardView {
            label: &item.word,
            // 库外词条没有词类，也不能比对。写「无特征」比留空更诚实。
            origin: item.class.unwrap_or("无特征 · 不在词表"),
            preview: Preview::Word(item.word.clone()),
            badge: split_badge(item.split),
        })
        .collect();

    let rows = state
        .language
        .result
        .map(|result| {
            vec![
                (
                    "融合相似度",
                    result.fused_similarity,
                    Some(lexicon::SYNONYM_THRESHOLD),
                ),
                ("语言区嵌入", result.simulation_similarity, None),
                ("语义坐标", result.semantic_similarity, None),
            ]
        })
        .unwrap_or_default();
    let verdict = state.language.result.map(|result| match result.verdict {
        lexicon::SynonymVerdict::Synonyms => ("近义", SAME_COLOR),
        lexicon::SynonymVerdict::Unrelated => ("语义无关", DIFF_COLOR),
    });
    let traces = language_traces(state);

    let (a, b) = (state.language.a, state.language.b);
    let mut action = None;
    compare_layout(
        ui,
        &cards,
        a,
        b,
        "点击词卡指定 A / B，再点一次取消",
        &rows,
        verdict,
        &traces,
        Color32::from_rgb(120, 205, 160),
        &mut action,
    );
    if let Some(index) = take_clicked(ui) {
        state.language.toggle(index);
        state.status = format!("已选择：{}", state.language.words[index].word);
        return;
    }
    match action {
        Some(Action::Confirm) => match state.language.run() {
            Ok(()) => {
                if let Some(result) = state.language.result {
                    state.status = format!(
                        "近义判断完成：融合相似度 {:.1}%",
                        result.fused_similarity * 100.0
                    );
                }
            }
            Err(message) => state.status = message,
        },
        Some(Action::Swap) => {
            std::mem::swap(&mut state.language.a, &mut state.language.b);
            state.language.invalidate();
            "已交换 A 与 B".clone_into(&mut state.status);
        }
        Some(Action::Clear) => {
            state.language.a = None;
            state.language.b = None;
            state.language.invalidate();
            "已清空比对对象".clone_into(&mut state.status);
        }
        Some(Action::CopyA) => {
            state.language.b = state.language.a;
            state.language.invalidate();
            "已把 A 复制到 B".clone_into(&mut state.status);
        }
        Some(Action::Import) => {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("词表", &["txt"])
                .pick_file()
            {
                match std::fs::read_to_string(&path) {
                    Ok(text) => {
                        let report = store.import_words(Split::Test, &text);
                        state.language.sync(store);
                        state.status = import_status(&report);
                    }
                    Err(error) => state.status = format!("读取失败：{error}"),
                }
            }
        }
        None => {}
    }
}

/// 导入结果的统一说法：入库几条，失败时附上第一条原因。
///
/// 只报第一条是因为状态栏只有一行，而同一批失败通常出自同一个原因
/// （格式不对、目录没写权限）。完整清单在数据集页里能看到。
fn import_status(report: &ImportReport) -> String {
    let mut text = report.message();
    if let Some(first) = report.rejected.first() {
        let _ = write!(text, "；{first}");
    }
    text
}

/// 取出并清除本帧的卡片点击。
fn take_clicked(ui: &mut Ui) -> Option<usize> {
    let index = ui
        .ctx()
        .data(|data| data.get_temp::<usize>(Id::new("selected-card")));
    if index.is_some() {
        ui.ctx()
            .data_mut(|data| data.remove::<usize>(Id::new("selected-card")));
    }
    index
}

fn image_traces(state: &UiState) -> Vec<(String, f32)> {
    const NAMES: [&str; 5] = [
        "PL 后外侧",
        "ML 中外侧",
        "MF 中梭形",
        "AL 前外侧",
        "AM 前内侧",
    ];
    let (Some(a), Some(b)) = (state.image.sig_a.as_ref(), state.image.sig_b.as_ref()) else {
        return Vec::new();
    };
    NAMES
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let value = a.patch_traces.get(index).copied().unwrap_or(0.0)
                + b.patch_traces.get(index).copied().unwrap_or(0.0);
            ((*name).to_owned(), value)
        })
        .collect()
}

fn audio_traces(state: &UiState) -> Vec<(String, f32)> {
    let (Some(a), Some(b)) = (state.audio.sig_a.as_ref(), state.audio.sig_b.as_ref()) else {
        return Vec::new();
    };
    vec![
        (
            "A1 初级听觉".to_owned(),
            a.region_traces[0] + b.region_traces[0],
        ),
        (
            "A2 次级听觉".to_owned(),
            a.region_traces[1] + b.region_traces[1],
        ),
    ]
}

fn language_traces(state: &UiState) -> Vec<(String, f32)> {
    let (Some(a), Some(b)) = (state.language.sig_a.as_ref(), state.language.sig_b.as_ref()) else {
        return Vec::new();
    };
    vec![
        (
            "韦尼克区".to_owned(),
            a.region_traces[0] + b.region_traces[0],
        ),
        (
            "布洛卡区".to_owned(),
            a.region_traces[1] + b.region_traces[1],
        ),
    ]
}

// ---------------------------------------------------------------- 工具

pub(crate) fn upload_texture(
    ctx: &Context,
    name: &str,
    image: &image::DynamicImage,
) -> TextureHandle {
    let rgba = image.to_rgba8();
    let (width, height) = rgba.dimensions();
    let pixels =
        egui::ColorImage::from_rgba_unmultiplied([width as usize, height as usize], rgba.as_raw());
    ctx.load_texture(name.to_owned(), pixels, egui::TextureOptions::LINEAR)
}

pub(crate) fn texture_source(image: &image::DynamicImage) -> image::DynamicImage {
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

pub(crate) fn downsample(samples: &[f32], buckets: usize) -> Vec<f32> {
    if samples.is_empty() || buckets == 0 {
        return Vec::new();
    }
    let size = samples.len().div_ceil(buckets).max(1);
    samples
        .chunks(size)
        .map(|chunk| {
            // 取区间极值而非均值：均值会把波形抹平成一条直线，看不出音节结构。
            chunk.iter().copied().fold(
                0.0_f32,
                |acc, value| {
                    if value.abs() > acc.abs() { value } else { acc }
                },
            )
        })
        .collect()
}

/// 未使用的导入占位，保持 `Path` 在签名中可见以免误导。
#[allow(dead_code)]
fn _path_hint(path: &Path) -> String {
    path.display().to_string()
}
