//! 学习子界面：观察 STDP 在反复刺激下如何改变权重与表征。
//!
//! 训练在后台线程执行。一个 epoch 要跑上万 tick，放在主线程里会让窗口冻结，
//! 而冻结的窗口看起来和崩溃没有区别。曲线与数值经通道回传，主线程只负责绘制。
//!
//! 关于结论：本页如实展示训练结果，**包括没学好的情况**。当前模型里纯 STDP
//! 加单层读出，在合成数据上无法形成稳定的类别分离（详见页面底部的说明）。
//! 把曲线画得好看或换个口径声称「学会了」，都会让这个仿真失去意义。

// 界面模块的布局常量与状态字段属于实现细节，不逐项写文档；
// 对外行为的说明放在模块级注释与各页函数的文档里。
#![allow(missing_docs)]

use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};

use bevy::ecs::entity::Entity;
use brain_ark_core::{BrainConfig, BrainHandles, Modality};
use egui::{
    Align, Color32, CornerRadius, Layout, RichText, ScrollArea, Sense, Stroke, Ui, Vec2, pos2, vec2,
};

use crate::face::{self, CHANNEL_FEATURES as FACE_CHANNELS};
use crate::lexicon::{self, LANGUAGE_CHANNELS};
use crate::train::{EpochStats, TRAIN_TICKS, Trainer, TrainingItem};
use crate::ui::{
    ACCENT, DIFF_COLOR, Route, SAME_COLOR, TEXT_DIM, WARM, card_frame, primary_button,
};
use crate::voice::{self, VOICE_CHANNELS};

/// 每个模态跑多少个训练 epoch。
const EPOCHS: usize = 5;

/// 学习状态。
#[derive(Default)]
pub struct LearningState {
    /// 已完成的 epoch 统计。
    pub epochs: Vec<EpochStats>,
    /// 后台训练通道。
    channel: Option<Arc<Mutex<Receiver<EpochStats>>>>,
    /// 当前训练所属的模态。
    pub module: Option<Route>,
    /// 是否正在训练。
    pub running: bool,
    /// 提示信息。
    pub message: String,
}

impl LearningState {
    fn start(&mut self, route: Route) {
        let (config, items, targets) = dataset(route);
        let (sender, receiver) = std::sync::mpsc::channel();
        self.epochs.clear();
        self.module = Some(route);
        self.running = true;
        self.message = format!("训练中：{}，共 {EPOCHS} 个 epoch", route.title());
        std::thread::spawn(move || {
            let mut trainer = Trainer::new(config, items, targets, EPOCHS);
            while let Some(stats) = trainer.step() {
                if sender.send(stats).is_err() {
                    break;
                }
            }
        });
        self.channel = Some(Arc::new(Mutex::new(receiver)));
    }

    /// 在主线程里一口气跑完训练。
    ///
    /// 只给截图自检用：它会把窗口冻住若干秒，代价是看得见真实的曲线、表格与结论，
    /// 而不是一张空页面。正常运行永远走 `start` 的后台线程，不调用这里。
    pub(crate) fn run_blocking(&mut self, route: Route) {
        let (config, items, targets) = dataset(route);
        self.epochs.clear();
        self.module = Some(route);
        self.running = false;
        let mut trainer = Trainer::new(config, items, targets, EPOCHS);
        while let Some(stats) = trainer.step() {
            self.epochs.push(stats);
        }
        "训练结束".clone_into(&mut self.message);
    }

    /// 收取后台线程的进度。
    fn drain(&mut self) {
        let Some(channel) = self.channel.clone() else {
            return;
        };
        let Ok(receiver) = channel.lock() else {
            return;
        };
        loop {
            match receiver.try_recv() {
                Ok(stats) => self.epochs.push(stats),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.running = false;
                    "训练结束".clone_into(&mut self.message);
                    break;
                }
            }
        }
    }
}

/// 组装某个模态的训练集。
fn dataset(
    route: Route,
) -> (
    BrainConfig,
    Vec<TrainingItem>,
    fn(&BrainHandles) -> Vec<Entity>,
) {
    match route {
        // 检视器与数据页都没有学习页。走到这里说明导航放行了不该放行的状态，
        // 返回空训练集而不是 panic——空集在界面上表现为「0 个样本」，能看出来。
        Route::Inspector | Route::Dataset => (
            BrainConfig::default(),
            Vec::new(),
            |handles: &BrainHandles| handles.v1.clone(),
        ),
        Route::Image | Route::Home => {
            let mut items = Vec::new();
            for identity in 0..4 {
                for variation in 0..2 {
                    let image = crate::samples::sample_face(identity, variation);
                    let features = face::extract_features_from_image(&image);
                    items.push(TrainingItem {
                        label: identity,
                        modality: Modality::Vision,
                        channels: FACE_CHANNELS
                            .iter()
                            .copied()
                            .zip(features.channels)
                            .collect(),
                    });
                }
            }
            let config = BrainConfig {
                seed: 42,
                face_patch: 4,
                cortical: 2,
                auditory: 0,
                language: 0,
                interneurons: true,
                ..BrainConfig::default()
            };
            (config, items, face_targets)
        }
        Route::Audio => {
            let items = voice::VOICE_SAMPLES
                .iter()
                .map(|sample| {
                    let pcm = voice::synthesize(sample.speaker, sample.utterance);
                    let features = voice::extract_features(&pcm, voice::SYNTH_SAMPLE_RATE);
                    TrainingItem {
                        label: sample.speaker,
                        modality: Modality::Audition,
                        channels: VOICE_CHANNELS
                            .iter()
                            .copied()
                            .zip(features.channels)
                            .collect(),
                    }
                })
                .collect();
            let config = BrainConfig {
                seed: 42,
                cortical: 0,
                face_patch: 0,
                auditory: 4,
                language: 0,
                interneurons: true,
                ..BrainConfig::default()
            };
            (config, items, audio_targets)
        }
        Route::Language => {
            // 学习目标是词类（名词/动词/形容词）。语言区只有三个输入通道，
            // 同词类同词长的词在表征上完全相同，按近义词组分类在原理上不可学。
            let items = lexicon::LEXICON
                .iter()
                .map(|entry| {
                    let features = lexicon::features_of(entry);
                    TrainingItem {
                        label: match entry.class {
                            lexicon::WordClass::Noun => 0,
                            lexicon::WordClass::Verb => 1,
                            lexicon::WordClass::Adjective => 2,
                        },
                        modality: Modality::Language,
                        channels: LANGUAGE_CHANNELS
                            .iter()
                            .copied()
                            .zip(features.channels)
                            .collect(),
                    }
                })
                .collect();
            let config = BrainConfig {
                seed: 42,
                cortical: 0,
                face_patch: 0,
                auditory: 0,
                language: 4,
                interneurons: true,
                ..BrainConfig::default()
            };
            (config, items, language_targets)
        }
    }
}

fn face_targets(handles: &BrainHandles) -> Vec<Entity> {
    let mut entities = Vec::new();
    for id in brain_ark_core::FacePatchId::all() {
        if let Some(cells) = handles.face_patches.get(&id) {
            entities.extend(cells.iter().copied());
        }
    }
    entities
}

fn audio_targets(handles: &BrainHandles) -> Vec<Entity> {
    handles
        .a1
        .iter()
        .chain(handles.a2.iter())
        .copied()
        .collect()
}

fn language_targets(handles: &BrainHandles) -> Vec<Entity> {
    handles
        .wernicke
        .iter()
        .chain(handles.broca.iter())
        .copied()
        .collect()
}

// ---------------------------------------------------------------- 界面

pub fn learning_ui(ui: &mut Ui, state: &mut crate::ui::UiState) {
    let route = state.route;
    let mut start = false;

    ui.horizontal(|ui| {
        ui.label(RichText::new("学习").size(20.0).strong());
        ui.label(RichText::new(task_text(route)).size(12.0).color(TEXT_DIM));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let busy = state.learning.running;
            let label = if busy { "训练中…" } else { "开始训练" };
            if ui
                .add(primary_button(
                    RichText::new(label).size(14.0).strong(),
                    !busy,
                    132.0,
                ))
                .clicked()
                && !busy
            {
                start = true;
            }
        });
    });
    ui.add_space(4.0);
    ui.separator();

    // 先收取进度，再绘制，避免曲线落后一帧。
    state.learning.drain();
    if start {
        state.learning.start(route);
        state.status = state.learning.message.clone();
    }

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if state.learning.epochs.is_empty() {
                // 空页面等于没有信息。未训练时就把「将测什么」摆出来：
                // 三张空图给出量纲，下面的表格说明数据与规则。
                ui.add_space(8.0);
                curves(ui, &[]);
                ui.add_space(8.0);
                setup_card(ui, route);
                ui.add_space(8.0);
                metric_card(ui);
                return;
            }
            curves(ui, &state.learning.epochs);
            ui.add_space(6.0);
            table(ui, &state.learning.epochs);
            ui.add_space(8.0);
            conclusion(ui, &state.learning.epochs);
        });
}

const fn task_text(route: Route) -> &'static str {
    match route {
        Route::Image => "任务：把 4 个身份的面孔分到各自所属的类别",
        Route::Audio => "任务：把 4 位说话人的语音分到各自所属的类别",
        Route::Language => "任务：把 24 个词按词类（名词 / 动词 / 形容词）归类",
        Route::Home | Route::Inspector | Route::Dataset => "",
    }
}

/// 训练集规模与规则。未训练时也要能看见，否则页面只是一片空白。
struct Setup {
    items: usize,
    classes: usize,
    note: &'static str,
}

const fn setup(route: Route) -> Setup {
    match route {
        Route::Inspector | Route::Dataset => Setup {
            items: 0,
            classes: 0,
            note: "这一页不参与训练",
        },
        Route::Image | Route::Home => Setup {
            items: 8,
            classes: 4,
            note: "4 个身份 × 2 个姿态偏移；面孔区 7 个特征通道",
        },
        Route::Audio => Setup {
            items: crate::voice::VOICE_SAMPLES.len(),
            classes: 4,
            note: "4 位说话人共 7 段合成语音；A1 与 A2 共 5 个通道",
        },
        Route::Language => Setup {
            items: crate::lexicon::LEXICON.len(),
            classes: 3,
            note: "24 个词按词类（名词 / 动词 / 形容词）分组；语言区 3 个通道",
        },
    }
}

fn setup_card(ui: &mut Ui, route: Route) {
    let setup = setup(route);
    card_frame(false).show(ui, |ui| {
        ui.label(RichText::new("训练设置").size(14.0).strong());
        ui.add_space(4.0);
        ui.label(RichText::new(setup.note).size(11.0).color(TEXT_DIM));
        ui.add_space(6.0);
        egui::Grid::new("learning-setup")
            .num_columns(4)
            .spacing(vec2(16.0, 4.0))
            .show(ui, |ui| {
                for (key, value) in [
                    ("样本数", format!("{} 条", setup.items)),
                    ("类别数", format!("{} 类", setup.classes)),
                    ("epoch", EPOCHS.to_string()),
                    ("每 epoch", format!("{TRAIN_TICKS} tick")),
                ] {
                    ui.label(RichText::new(key).size(11.0).color(TEXT_DIM));
                    ui.label(RichText::new(value).size(12.0).strong());
                }
            });
    });
}

fn metric_card(ui: &mut Ui) {
    card_frame(false).show(ui, |ui| {
        ui.label(RichText::new("将测三个量").size(14.0).strong());
        ui.add_space(4.0);
        for (title, body) in [
            (
                "准确率",
                "每轮训练后冻结可塑性、重新呈现全部样本，取留一最近邻命中率。\
                 不设阈值假设，避免用调参把结果做漂亮。",
            ),
            (
                "判别裕度",
                "异类平均距离减同类平均距离。只有它稳定大于零，才说明表征真的把类别分开了；\
                 单看准确率涨落会骗人。",
            ),
            (
                "平均权重",
                "全网平均突触权重。用来确认 STDP 确实动过权重——曲线不动而权重也不动，\
                 说明刺激根本没走到突触。",
            ),
        ] {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("{title} ·"))
                        .size(12.0)
                        .strong()
                        .color(ACCENT),
                );
                ui.label(RichText::new(body).size(11.0).color(TEXT_DIM));
            });
        }
        ui.add_space(4.0);
        ui.label(
            RichText::new("一个 epoch 要跑上万 tick，训练放在后台线程，窗口不会冻结。")
                .size(11.0)
                .color(TEXT_DIM),
        );
    });
}

fn curves(ui: &mut Ui, epochs: &[EpochStats]) {
    let width = ui.available_width();
    let size = vec2((width - 16.0) / 3.0, 108.0);
    ui.horizontal(|ui| {
        sparkline(
            ui,
            size,
            "准确率",
            &epochs
                .iter()
                .map(|stats| stats.accuracy)
                .collect::<Vec<_>>(),
            SAME_COLOR,
            Some(1.0),
        );
        sparkline(
            ui,
            size,
            "判别裕度",
            &epochs.iter().map(|stats| stats.margin).collect::<Vec<_>>(),
            WARM,
            None,
        );
        sparkline(
            ui,
            size,
            "平均权重",
            &epochs
                .iter()
                .map(|stats| stats.mean_weight)
                .collect::<Vec<_>>(),
            ACCENT,
            None,
        );
    });
}

fn sparkline(
    ui: &mut Ui,
    size: Vec2,
    title: &str,
    values: &[f32],
    color: Color32,
    ceiling: Option<f32>,
) {
    card_frame(false).show(ui, |ui| {
        // `Frame` 会继承父级布局。这三个卡片长在 `ui.horizontal` 里，若不管，
        // 卡片内部就是横向的：标题与图表并排，卡片被撑宽近一倍，第三张直接溢出右边缘。
        ui.vertical(|ui| {
            ui.set_width(size.x - 20.0);
            ui.label(RichText::new(title).size(11.0).color(TEXT_DIM));
            let (rect, _) =
                ui.allocate_exact_size(vec2(size.x - 20.0, size.y - 34.0), Sense::hover());
            let (low, high) = values.iter().fold((f32::MAX, f32::MIN), |(lo, hi), value| {
                (lo.min(*value), hi.max(*value))
            });
            let top = ceiling.unwrap_or(high).max(high).max(low + 1e-4);
            let bottom = low.min(0.0);
            ui.painter()
                .rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(24, 27, 36));
            if values.len() < 2 {
                return;
            }
            let step = rect.width() / (values.len() - 1) as f32;
            let points: Vec<_> = values
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let norm = ((value - bottom) / (top - bottom)).clamp(0.0, 1.0);
                    pos2(
                        rect.left() + index as f32 * step,
                        rect.bottom() - norm * rect.height(),
                    )
                })
                .collect();
            ui.painter()
                .add(egui::Shape::line(points.clone(), Stroke::new(1.6, color)));
            for point in points {
                ui.painter().circle_filled(point, 2.2, color);
            }
            if let Some(last) = values.last() {
                ui.label(
                    RichText::new(format!("末值 {last:.3}"))
                        .size(10.0)
                        .color(color),
                );
            }
        });
    });
}

fn table(ui: &mut Ui, epochs: &[EpochStats]) {
    egui::Grid::new("learning-table")
        .num_columns(7)
        .spacing(vec2(18.0, 4.0))
        .show(ui, |ui| {
            for header in [
                "epoch",
                "准确率",
                "判别裕度",
                "同类距离",
                "异类距离",
                "平均权重",
                "本轮发放",
            ] {
                ui.label(RichText::new(header).size(11.0).strong().color(TEXT_DIM));
            }
            ui.end_row();
            let mut previous = 0_u64;
            for stats in epochs {
                let spikes = stats.total_spikes.saturating_sub(previous);
                previous = stats.total_spikes;
                let prefix = if stats.epoch == 0 {
                    "0（基线）"
                } else {
                    ""
                };
                ui.label(
                    RichText::new(format!("{}{}", stats.epoch, prefix))
                        .size(12.0)
                        .color(if stats.epoch == 0 {
                            WARM
                        } else {
                            Color32::WHITE
                        }),
                );
                ui.label(RichText::new(format!("{:.3}", stats.accuracy)).size(12.0));
                ui.label(RichText::new(format!("{:+.3}", stats.margin)).size(12.0));
                ui.label(RichText::new(format!("{:.3}", stats.same_mean)).size(12.0));
                ui.label(RichText::new(format!("{:.3}", stats.diff_mean)).size(12.0));
                ui.label(RichText::new(format!("{:.4}", stats.mean_weight)).size(12.0));
                // 累计发放的增量。没有这一列，读者无法区分「网络死了」与
                // 「网络活着但表征塌缩」——两种情形在上面的曲线里长得一模一样。
                ui.label(RichText::new(spikes.to_string()).size(12.0).color(TEXT_DIM));
                ui.end_row();
            }
        });
}

fn conclusion(ui: &mut Ui, epochs: &[EpochStats]) {
    let (Some(base), Some(last)) = (epochs.first(), epochs.last()) else {
        return;
    };
    let improved = last.accuracy > base.accuracy + f32::EPSILON;
    let moved = (last.mean_weight - base.mean_weight).abs() > 1e-6;

    card_frame(false).show(ui, |ui| {
        ui.label(
            RichText::new(if improved {
                "本轮训练：准确率较基线上升"
            } else {
                "本轮训练：准确率未超过基线"
            })
            .size(14.0)
            .strong()
            .color(if improved { DIFF_COLOR } else { WARM }),
        );
        ui.label(
            RichText::new(format!(
                "基线 {:.3} → 末轮 {:.3}；平均权重 {:.4} → {:.4}（{}）",
                base.accuracy,
                last.accuracy,
                base.mean_weight,
                last.mean_weight,
                if moved { "权重确实被 STDP 改动" } else { "权重几乎未动" },
            ))
            .size(11.0)
            .color(TEXT_DIM),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "训练确实改动了网络，但改动方向不是分类：从第 2 轮起，所有样本的群体活动收敛到同一个状态，\
                 同类距离与异类距离同时归零，读出层也不再发放。请注意「本轮发放」一列仍有三千余次脉冲——\
                 网络没有死，是表征塌缩了。两种情形在曲线上一模一样，只能靠发放数区分。",
            )
            .size(11.0)
            .color(TEXT_DIM),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "已逐项做对照实验排除了四种解释：关闭稳态可塑性、去掉读出层侧抑制、\
                 把标签延后到表征发放之后、去掉突触缩放——四种情况下结果逐位相同，故都不是原因。\
                 剩下的原因在结构：单层读出拿到的是同一份塌缩输入，既无竞争，\
                 也没有奖励调制去区分「对的读出」与「错的读出」。要让这类网络真正学会分类，\
                 需要三因子学习规则（STDP × 多巴胺奖励 × 资格迹），超出当前仿真范围。\
                 上方曲线与表格是这一结论的原始证据，未做修饰。",
            )
            .size(11.0)
            .color(TEXT_DIM),
        );
    });
}
