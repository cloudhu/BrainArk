//! 模型检视器界面：调度链耗时、实体表与单实体组件明细。
//!
//! 版面按「从整体到个体」分四块，顺序即排查顺序：
//!
//! 1. 顶部——调度链：几个系统、谁最贵、各遍历多少实体；
//! 2. 中央——实体表：谁在发放、谁死了、权重和多大；
//! 3. 右侧——选中实体的组件明细：权重、膜电位、可塑性、发射历史；
//! 4. 底部——全局计数与单 tick 耗时曲线：整体是否在退化。
//!
//! 表格与系统链都用画布直接绘制而不是 `Grid`/`horizontal`：列宽要按比例分配，
//! 行要整行可点。用布局容器做这件事会在列宽上各算各的，最后一定对不齐。

// 界面常量与列宽属实现细节，不逐项写文档。
#![allow(missing_docs)]
// 面板函数参数多是因为每一项都是独立的显示输入（行数据、选中项、筛选、
// 动作回传），拆成结构体只会把调用处变得更长。
#![allow(clippy::too_many_arguments)]

use std::time::Instant;

use bevy::ecs::entity::Entity;
use egui::{
    Align, Align2, Button, Color32, CornerRadius, FontId, Frame, Id, Label, Layout, Margin, Rect,
    RichText, ScrollArea, Sense, Stroke, Ui, pos2, vec2,
};

use super::{
    ACCENT, BORDER, CARD_BG, CARD_BG_ACTIVE, DIFF_COLOR, INK, PANEL_BG, SAME_COLOR, TEXT_DIM, WARM,
    section_title,
};
use crate::inspector::{
    EntityDetail, Filter, Inspector, NeuronRow, PROBE_SYSTEMS, RegionGroup, SIM_SYSTEMS,
    SYSTEM_ROLES, SortBy, TickSample, WORK_UNITS,
};
use crate::ui::TEXT;

/// 顶部调度链面板高度。
const SYSTEMS_HEIGHT: f32 = 252.0;
/// 右侧组件明细宽度。
const DETAIL_WIDTH: f32 = 388.0;
/// 底部全局计数高度。
const TOTALS_HEIGHT: f32 = 104.0;
/// 实体表行高。
const ROW_HEIGHT: f32 = 19.0;
/// 调度链行高。
const SYSTEM_ROW: f32 = 19.5;

/// 检视器的非发送宿主。
///
/// `Inspector` 内部持有一个独立的 `App`（受检的仿真实例），而 `App` 不是 `Send`：
/// 它装着命令队列与闭包。Bevy 只允许 `Send + Sync` 的类型做普通 `Resource`，
/// 因此这里必须挂成**非发送资源**，由主线程独占访问。
/// 界面的 `EguiContexts` 本身也是非发送的，所以这不新增任何线程约束。
#[derive(Default)]
pub struct InspectorHost {
    /// 界面状态与受检实例。
    pub state: InspectorState,
}

/// 检视器界面状态。
pub struct InspectorState {
    /// 受检的仿真实例，首次进入本页时才构建。
    pub brain: Option<Inspector>,
    /// 是否连续推进。
    pub running: bool,
    /// 每帧推进的 tick 数。
    pub speed: u32,
    /// 当前选中的实体。
    pub selected: Option<Entity>,
    /// 实体表筛选条件。
    pub filter: Filter,
    /// 实体表快照。
    pub rows: Vec<NeuronRow>,
    /// 平滑后的 tick 速率（tick/s）。
    pub rate: f32,
    last_frame: Instant,
}

impl Default for InspectorState {
    fn default() -> Self {
        Self {
            brain: None,
            running: true,
            speed: 4,
            selected: None,
            filter: Filter::default(),
            rows: Vec::new(),
            rate: 0.0,
            last_frame: Instant::now(),
        }
    }
}

impl InspectorState {
    /// 首次进入时构建受检实例。
    pub fn ensure(&mut self) {
        if self.brain.is_none() {
            self.brain = Some(Inspector::new());
        }
    }

    /// 推进并重采快照；暂停时仍然重采，否则改筛选条件不会有反应。
    pub fn advance(&mut self) {
        let now = Instant::now();
        let frame_dt = (now - self.last_frame).as_secs_f32().max(1e-4);
        self.last_frame = now;

        let Some(brain) = self.brain.as_mut() else {
            return;
        };
        if self.running {
            brain.step(self.speed);
            let instant = self.speed as f32 / frame_dt;
            self.rate = if self.rate == 0.0 {
                instant
            } else {
                self.rate * 0.9 + instant * 0.1
            };
        } else {
            self.rate = 0.0;
        }
        self.rows = brain.collect_rows(self.filter);
    }

    /// 预先推进若干 tick，供截图自检用。
    pub fn warmup(&mut self, ticks: u32) {
        self.ensure();
        if let Some(brain) = self.brain.as_mut() {
            brain.step(ticks);
            self.rows = brain.collect_rows(self.filter);
        }
        if self.selected.is_none() {
            // 默认选「出站突触最多」的神经元，而不是列表第一行。
            // 第一行常常是脑干起搏细胞这类没有出站突触的实体，明细里权重区
            // 只会显示「0 条」——面板看着像坏的，其实只是选错了观察对象。
            self.selected = self
                .rows
                .iter()
                .max_by_key(|row| row.synapses)
                .map(|row| row.entity);
        }
    }
}

// ---------------------------------------------------------------- 页面装配

/// 检视器整页。
pub fn inspector_ui(ui: &mut Ui, inspector: &mut InspectorState) {
    inspector.ensure();
    inspector.advance();

    egui::Panel::top(Id::new("insp-systems"))
        .exact_size(SYSTEMS_HEIGHT)
        .frame(
            Frame::new()
                .fill(Color32::from_rgb(23, 27, 35))
                .inner_margin(Margin::symmetric(14, 8)),
        )
        .show(ui, |ui| systems_panel(ui, inspector));

    egui::Panel::bottom(Id::new("insp-totals"))
        .exact_size(TOTALS_HEIGHT)
        .frame(
            Frame::new()
                .fill(Color32::from_rgb(23, 27, 35))
                .inner_margin(Margin::symmetric(14, 8)),
        )
        .show(ui, |ui| totals_panel(ui, inspector));

    let detail = {
        let brain = inspector.brain.as_ref();
        match (brain, inspector.selected) {
            (Some(brain), Some(entity)) => brain.detail(entity),
            _ => None,
        }
    };
    egui::Panel::right(Id::new("insp-detail"))
        .exact_size(DETAIL_WIDTH)
        .frame(
            Frame::new()
                .fill(Color32::from_rgb(23, 27, 35))
                .inner_margin(Margin::same(12)),
        )
        .show(ui, |ui| detail_panel(ui, detail.as_ref()));

    egui::CentralPanel::default()
        .frame(
            Frame::new()
                .fill(Color32::from_rgb(26, 30, 39))
                .inner_margin(Margin::same(12)),
        )
        .show(ui, |ui| {
            table_panel(
                ui,
                &inspector.rows,
                &mut inspector.selected,
                &mut inspector.filter,
            );
        });
}

// ---------------------------------------------------------------- 调度链

fn systems_panel(ui: &mut Ui, state: &mut InspectorState) {
    let Some(brain) = state.brain.as_ref() else {
        return;
    };
    // 先把需要的标量全部取出来，借用到此结束；下面还要改 state 的其它字段。
    let sample: TickSample = brain.sample;
    let nodes = brain.nodes;
    let order_ok = brain.order_ok;
    let (ema, last) = brain.system_micros();

    let mut step_once = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("调度链").size(15.0).strong().color(INK));
        ui.label(
            RichText::new(format!(
                "· {} 个仿真系统 · 调度节点 {nodes}（含 {PROBE_SYSTEMS} 个计时探针）",
                SIM_SYSTEMS.len()
            ))
            .size(11.0)
            .color(TEXT_DIM),
        );
        if !order_ok {
            ui.label(
                RichText::new("· 执行顺序与名单不符")
                    .size(11.0)
                    .strong()
                    .color(SAME_COLOR),
            )
            .on_hover_text(
                "探针按 SIM_SYSTEMS 的下标记录耗时。调度实际顺序与名单不一致时，\
                 读数会挂到错误的系统名下——这条告警出现就说明名单过期了。",
            );
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            for speed in [16_u32, 4, 1] {
                let active = state.speed == speed;
                let button = Button::new(
                    RichText::new(format!("{speed}×"))
                        .size(11.0)
                        .color(if active { INK } else { TEXT_DIM }),
                )
                .fill(if active {
                    WARM
                } else {
                    Color32::from_rgb(30, 35, 45)
                })
                .corner_radius(CornerRadius::same(6));
                if ui.add(button).clicked() {
                    state.speed = speed;
                }
            }
            ui.label(RichText::new("速度").size(10.0).color(TEXT_DIM));
            ui.add_space(4.0);

            let button = Button::new(RichText::new("单步").size(11.0).color(TEXT_DIM))
                .fill(Color32::from_rgb(30, 35, 45))
                .corner_radius(CornerRadius::same(6));
            if ui.add(button).clicked() {
                step_once = true;
            }
            let (label, fill) = if state.running {
                ("暂停", Color32::from_rgb(52, 59, 72))
            } else {
                ("运行", ACCENT)
            };
            let button = Button::new(RichText::new(label).size(11.0).strong().color(INK))
                .fill(fill)
                .corner_radius(CornerRadius::same(6));
            if ui.add(button).clicked() {
                state.running = !state.running;
            }
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!(
                    "tick {} · {:>6.1} tick/s · 整链 {:.0} µs",
                    sample.tick, state.rate, sample.total_us
                ))
                .size(11.0)
                .color(TEXT_DIM),
            );
        });
    });

    ui.add_space(4.0);
    // 表格逐行 `allocate_exact_size`，若保留默认的 6px 行间距，8 行会凭空高出
    // 48px，最后一行被面板边缘裁掉——而且不报错，只能靠看图发现。
    ui.spacing_mut().item_spacing.y = 0.0;

    let max = ema.iter().copied().fold(0.001_f32, f32::max);
    let total: f32 = ema.iter().sum::<f32>().max(0.001);

    // 列位置：按可用宽度算，不写死像素，窗口缩放时列不会错位。
    let width = ui.available_width();
    let name_w = 150.0;
    let micro_w = 74.0;
    let walk_w = 84.0;
    let work_w = 92.0;
    let unit_w = 118.0;
    let share_w = 62.0;
    let bar_w =
        (width - name_w - micro_w - walk_w - work_w - unit_w - share_w - 30.0).clamp(120.0, 420.0);

    header_row(
        ui,
        width,
        &[
            ("系统", 0.0),
            ("耗时（EMA）", name_w),
            ("µs", name_w + bar_w + 6.0),
            ("遍历实体", name_w + bar_w + micro_w + 6.0),
            ("本 tick 作用", name_w + bar_w + micro_w + walk_w + 6.0),
            ("口径", name_w + bar_w + micro_w + walk_w + work_w + 6.0),
            (
                "占链",
                name_w + bar_w + micro_w + walk_w + work_w + unit_w + 6.0,
            ),
        ],
    );

    for index in 0..SIM_SYSTEMS.len() {
        let name = SIM_SYSTEMS[index];
        let share = ema[index] / total;
        let color = if share > 0.35 {
            SAME_COLOR
        } else if share > 0.15 {
            WARM
        } else {
            ACCENT
        };

        let (rect, response) = ui.allocate_exact_size(vec2(width, SYSTEM_ROW), Sense::hover());
        if response.hovered() {
            ui.painter()
                .rect_filled(rect, CornerRadius::same(4), CARD_BG.gamma_multiply(0.7));
        }
        let painter = ui.painter();
        let font = FontId::proportional(11.0);
        let center = rect.center().y;

        painter.text(
            pos2(rect.left() + 4.0, center),
            Align2::LEFT_CENTER,
            name,
            font.clone(),
            TEXT,
        );

        // 耗时条：与最慢的系统比较，比例直观。
        let bar_left = rect.left() + name_w;
        let bar_rect = Rect::from_min_size(pos2(bar_left, center - 5.0), vec2(bar_w, 10.0));
        painter.rect_filled(
            bar_rect,
            CornerRadius::same(3),
            Color32::from_rgb(30, 35, 45),
        );
        let filled = (ema[index] / max).clamp(0.0, 1.0) * bar_w;
        if filled > 1.0 {
            painter.rect_filled(
                Rect::from_min_size(bar_rect.min, vec2(filled, 10.0)),
                CornerRadius::same(3),
                color.gamma_multiply(0.85),
            );
        }

        painter.text(
            pos2(bar_left + bar_w + 6.0, center),
            Align2::LEFT_CENTER,
            format!("{:.1}", ema[index]),
            font.clone(),
            TEXT,
        );
        painter.text(
            pos2(bar_left + bar_w + micro_w + 6.0, center),
            Align2::LEFT_CENTER,
            sample.traversed[index].to_string(),
            font.clone(),
            TEXT_DIM,
        );
        painter.text(
            pos2(bar_left + bar_w + micro_w + walk_w + 6.0, center),
            Align2::LEFT_CENTER,
            sample.work[index].to_string(),
            font.clone(),
            ACCENT,
        );
        painter.text(
            pos2(bar_left + bar_w + micro_w + walk_w + work_w + 6.0, center),
            Align2::LEFT_CENTER,
            WORK_UNITS[index],
            font.clone(),
            TEXT_DIM,
        );
        painter.text(
            pos2(
                bar_left + bar_w + micro_w + walk_w + work_w + unit_w + 6.0,
                center,
            ),
            Align2::LEFT_CENTER,
            format!("{:.0}%", share * 100.0),
            font,
            color,
        );

        let hover = format!(
            "{}：{}\n遍历实体＝该系统查询过滤后的实体数；「本 tick 作用」的口径是「{}」。\n最近一次 {:.1} µs。",
            name, SYSTEM_ROLES[index], WORK_UNITS[index], last[index]
        );
        response.on_hover_text(hover);
    }

    if step_once && let Some(brain) = state.brain.as_mut() {
        brain.step(1);
        state.rows = brain.collect_rows(state.filter);
    }
}

fn header_row(ui: &mut Ui, width: f32, columns: &[(&str, f32)]) {
    let (rect, _) = ui.allocate_exact_size(vec2(width, 16.0), Sense::hover());
    let painter = ui.painter();
    for (label, offset) in columns {
        painter.text(
            pos2(rect.left() + offset + 6.0, rect.center().y),
            Align2::LEFT_CENTER,
            *label,
            FontId::proportional(10.0),
            TEXT_DIM,
        );
    }
}

// ---------------------------------------------------------------- 实体表

/// 列定义：名称与宽度占比。占比之和为 1，窗口变化时按比例分配。
const COLUMNS: [(&str, f32); 10] = [
    ("#", 0.07),
    ("区域", 0.13),
    ("类型", 0.11),
    ("模态", 0.09),
    ("特征", 0.10),
    ("V (mV)", 0.11),
    ("本 tick", 0.09),
    ("突触", 0.08),
    ("Σw", 0.11),
    ("累计", 0.11),
];

fn table_panel(
    ui: &mut Ui,
    rows: &[NeuronRow],
    selected: &mut Option<Entity>,
    filter: &mut Filter,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("实体表").size(15.0).strong().color(INK));
        ui.label(
            RichText::new(format!("· {} 个神经元（存活）", rows.len()))
                .size(11.0)
                .color(TEXT_DIM),
        )
        .on_hover_text(
            "表里只列神经元实体。世界中的全部实体还包含胶质细胞等非神经元，\
             数量见底部「实体总数」。",
        );
        ui.add_space(8.0);
        for group in RegionGroup::ALL {
            let active = filter.group == Some(group);
            let button = Button::new(RichText::new(group.label()).size(10.5).color(if active {
                INK
            } else {
                TEXT_DIM
            }))
            .fill(if active {
                ACCENT
            } else {
                Color32::from_rgb(30, 35, 45)
            })
            .corner_radius(CornerRadius::same(6));
            if ui.add(button).clicked() {
                filter.group = if active { None } else { Some(group) };
            }
        }
        let button = Button::new(RichText::new("全部区域").size(10.5).color(
            if filter.group.is_none() {
                INK
            } else {
                TEXT_DIM
            },
        ))
        .fill(if filter.group.is_none() {
            ACCENT
        } else {
            Color32::from_rgb(30, 35, 45)
        })
        .corner_radius(CornerRadius::same(6));
        if ui.add(button).clicked() {
            filter.group = None;
        }

        ui.add_space(6.0);
        ui.checkbox(
            &mut filter.only_fired,
            RichText::new("只看本 tick 发放").size(10.5),
        );

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            for sort in SortBy::ALL.iter().rev() {
                let active = filter.sort == *sort;
                let button = Button::new(RichText::new(sort.label()).size(10.5).color(if active {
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
                    filter.sort = *sort;
                }
            }
            ui.label(RichText::new("排序").size(10.0).color(TEXT_DIM));
        });
    });

    ui.add_space(4.0);
    let width = ui.available_width();

    // 表头
    let (header, _) = ui.allocate_exact_size(vec2(width, 18.0), Sense::hover());
    let mut x = header.left();
    for (label, share) in COLUMNS {
        ui.painter().text(
            pos2(x + 5.0, header.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(10.0),
            TEXT_DIM,
        );
        x += width * share;
    }
    ui.painter().line_segment(
        [
            pos2(header.left(), header.bottom()),
            pos2(header.right(), header.bottom()),
        ],
        Stroke::new(1.0, BORDER),
    );

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show_rows(ui, ROW_HEIGHT, rows.len(), |ui, range| {
            for index in range {
                let row = &rows[index];
                let (rect, response) =
                    ui.allocate_exact_size(vec2(width, ROW_HEIGHT), Sense::click());
                let is_selected = *selected == Some(row.entity);
                if is_selected {
                    ui.painter()
                        .rect_filled(rect, CornerRadius::same(4), CARD_BG_ACTIVE);
                } else if response.hovered() {
                    ui.painter().rect_filled(
                        rect,
                        CornerRadius::same(4),
                        CARD_BG.gamma_multiply(0.6),
                    );
                }

                let painter = ui.painter();
                let font = FontId::proportional(11.0);
                let center = rect.center().y;
                let mut x = rect.left();
                let values = [
                    format!("{}", row.index),
                    row.region.to_owned(),
                    row.kind.to_owned(),
                    row.modality.to_owned(),
                    row.feature.to_owned(),
                    format!("{:.1}", row.potential),
                    if row.fired {
                        "●".to_owned()
                    } else {
                        "·".to_owned()
                    },
                    row.synapses.to_string(),
                    format!("{:.2}", row.weight_sum),
                    row.spike_count.to_string(),
                ];
                for (column, value) in values.iter().enumerate() {
                    let color = match column {
                        0 => TEXT_DIM,
                        5 => {
                            if row.potential >= row.threshold {
                                SAME_COLOR
                            } else {
                                TEXT
                            }
                        }
                        6 => {
                            if row.fired {
                                SAME_COLOR
                            } else {
                                Color32::from_rgb(70, 78, 92)
                            }
                        }
                        8 => ACCENT,
                        _ => TEXT,
                    };
                    painter.text(
                        pos2(x + 5.0, center),
                        Align2::LEFT_CENTER,
                        value,
                        font.clone(),
                        color,
                    );
                    x += width * COLUMNS[column].1;
                }

                if response.clicked() {
                    *selected = Some(row.entity);
                }
                response.on_hover_text(format!(
                    "实体 #{} · {} · {}\nΣw {:.3} · 迹 {:.3}",
                    row.index, row.region, row.kind, row.weight_sum, row.trace
                ));
            }
        });
}

// ---------------------------------------------------------------- 组件明细

fn detail_panel(ui: &mut Ui, detail: Option<&EntityDetail>) {
    let Some(detail) = detail else {
        ui.add_space(20.0);
        ui.label(
            RichText::new("点击左侧任意一行查看该实体的组件")
                .size(12.0)
                .color(TEXT_DIM),
        );
        return;
    };

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("实体 #{}", detail.index))
                .size(15.0)
                .strong()
                .color(TEXT),
        );
        ui.label(
            RichText::new(format!("代数 {}", detail.generation))
                .size(10.0)
                .color(TEXT_DIM),
        );
        if detail.destroyed {
            ui.label(
                RichText::new("已损毁")
                    .size(10.0)
                    .strong()
                    .color(SAME_COLOR),
            );
        }
    });
    ui.label(
        RichText::new(format!("{} · {}", detail.region, detail.kind))
            .size(12.0)
            .color(ACCENT),
    );
    ui.add_space(6.0);

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            section_title(ui, "功能组件");
            kv(ui, "脑区", detail.region);
            kv(ui, "细胞类型", detail.kind);
            kv_opt(ui, "模态", detail.modality);
            kv_opt(ui, "偏好特征", detail.feature);
            kv_opt(ui, "响应增益", detail.gain.map(|gain| format!("{gain:.2}")));
            kv_opt(ui, "皮层层次", detail.layer);
            kv_opt(
                ui,
                "空间坐标",
                detail.spatial.map(|(x, y, z)| {
                    // 负零（-0.0）在界面上看着像 bug，这里归一成 0.0。
                    let clean = |value: f32| if value == 0.0 { 0.0 } else { value };
                    format!("{:.1}, {:.1}, {:.1}", clean(x), clean(y), clean(z))
                }),
            );
            kv(
                ui,
                "Neuron 标记",
                if detail.is_neuron { "有" } else { "无" },
            );

            ui.add_space(8.0);
            section_title(ui, "权重组件 · Synapses");
            kv(ui, "出站突触", format!("{} 条", detail.synapse_count));
            if detail.synapse_count > 0 {
                kv(ui, "权重和", format!("{:+.3}", detail.weight_sum));
                kv(
                    ui,
                    "均值 / 极值",
                    format!(
                        "{:+.3}  [{:+.2}, {:+.2}]",
                        detail.weight_mean, detail.weight_min, detail.weight_max
                    ),
                );
                kv(
                    ui,
                    "递质分布",
                    format!(
                        "谷氨酸 {} · GABA {} · 多巴胺 {}",
                        detail.transmitters[0], detail.transmitters[1], detail.transmitters[2]
                    ),
                );
                ui.add_space(2.0);
                ui.label(RichText::new("权重最强的前几条").size(10.0).color(TEXT_DIM));
                for synapse in &detail.top_synapses {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(match synapse.remote {
                                // 跨片目标在本进程里没有实体索引，写编号比写「#0」诚实。
                                Some(id) => format!("远端·{}", id.0),
                                None => format!("#{:<4}", synapse.target_index),
                            })
                            .size(10.5)
                            .color(TEXT_DIM),
                        );
                        ui.label(
                            RichText::new(format!("{:+.3}", synapse.weight))
                                .size(10.5)
                                .strong()
                                .color(if synapse.weight >= 0.0 {
                                    DIFF_COLOR
                                } else {
                                    SAME_COLOR
                                }),
                        );
                        ui.label(
                            RichText::new(format!(
                                "Δ{:.0}ms {}",
                                synapse.delay * 1000.0,
                                synapse.transmitter
                            ))
                            .size(10.0)
                            .color(TEXT_DIM),
                        );
                    });
                }
            }

            ui.add_space(8.0);
            section_title(ui, "膜电位（接收侧）");
            kv_opt(
                ui,
                "膜电位",
                detail.potential.map(|value| format!("{value:.2} mV")),
            );
            if let (Some(potential), Some(resting), Some(threshold)) =
                (detail.potential, detail.resting, detail.threshold)
            {
                voltage_gauge(ui, potential, resting, threshold);
            }
            kv_opt(
                ui,
                "静息 / 阈值",
                match (detail.resting, detail.threshold) {
                    (Some(resting), Some(threshold)) => {
                        Some(format!("{resting:.1} / {threshold:.1} mV"))
                    }
                    _ => None,
                },
            );
            kv_opt(
                ui,
                "时间常数 τ",
                detail.tau.map(|tau| format!("{:.1} ms", tau * 1000.0)),
            );
            kv_opt(
                ui,
                "不应期",
                detail
                    .refractory
                    .map(|value| format!("{:.1} ms", value * 1000.0)),
            );
            kv_opt(
                ui,
                "剩余不应期",
                detail
                    .refractory_left
                    .map(|value| format!("{:.2} ms", value * 1000.0)),
            );
            ui.label(
                RichText::new(
                    "接收没有独立组件：脉冲到达即由 deliver_spikes 改写膜电位，\
                     突触后电位本身就是接收的载体。",
                )
                .size(9.5)
                .color(TEXT_DIM),
            );

            ui.add_space(8.0);
            section_title(ui, "脉冲发射");
            kv_opt(
                ui,
                "累计发放",
                detail.spike_count.map(|count| format!("{count} 次")),
            );
            kv_opt(
                ui,
                "首次发放",
                detail
                    .first_spike
                    .map(|time| format!("{:.0} ms", time * 1000.0)),
            );
            kv_opt(
                ui,
                "激活迹",
                detail.trace.map(|trace| format!("{trace:.3}")),
            );
            if detail.recent_spikes.is_empty() {
                kv(ui, "最近 16 次", "尚无发放");
            } else {
                let recent: Vec<String> = detail
                    .recent_spikes
                    .iter()
                    .rev()
                    .take(6)
                    .map(|time| format!("{:.0}", time * 1000.0))
                    .collect();
                kv(
                    ui,
                    "最近发放(ms)",
                    format!(
                        "{}（由近及远，共 {}）",
                        recent.join(", "),
                        detail.recent_spikes.len()
                    ),
                );
            }

            ui.add_space(8.0);
            section_title(ui, "可塑性组件");
            kv_opt(ui, "规则", detail.plasticity_rule);
            kv_opt(
                ui,
                "资格迹",
                detail.eligibility.map(|value| format!("{value:.3}")),
            );
            kv_opt(
                ui,
                "最近发放",
                detail
                    .plasticity_last_spike
                    .map(|time| format!("{:.0} ms", time * 1000.0)),
            );

            ui.add_space(8.0);
            section_title(ui, "其它组件");
            kv_opt(
                ui,
                "感受器驱动",
                detail.drive.map(|(current, until)| {
                    format!("{current:.2} mV/tick 至 {:.0} ms", until * 1000.0)
                }),
            );
            kv_opt(
                ui,
                "起搏周期",
                detail
                    .pacemaker
                    .map(|period| format!("{:.0} ms", period * 1000.0)),
            );
            kv_opt(
                ui,
                "胶质清除率",
                detail.glial.map(|value| format!("{value:.3}")),
            );
        });
}

/// 膜电位标尺：从静息到阈值的相对位置，阈值处画刻度。
fn voltage_gauge(ui: &mut Ui, potential: f32, resting: f32, threshold: f32) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(width, 12.0), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgb(30, 35, 45));

    // 以「静息 → 阈值」为量程。膜电位低于静息（抑制）时不画负向填充，
    // 因为刻度本身没有负方向的语义，画出来会让人以为量程是对称的。
    let span = (threshold - resting).max(0.1);
    let fraction = ((potential - resting) / span).clamp(0.0, 1.0);
    if fraction > 0.0 {
        painter.rect_filled(
            Rect::from_min_size(rect.min, vec2(width * fraction, 12.0)),
            CornerRadius::same(3),
            if potential >= threshold {
                SAME_COLOR
            } else {
                ACCENT
            }
            .gamma_multiply(0.8),
        );
    }
    // 阈值刻度画在最右端：量程上界就是阈值。
    painter.line_segment(
        [
            pos2(rect.right() - 1.0, rect.top()),
            pos2(rect.right() - 1.0, rect.bottom()),
        ],
        Stroke::new(2.0, WARM),
    );
    painter.text(
        pos2(rect.left() + 5.0, rect.center().y),
        Align2::LEFT_CENTER,
        format!("{potential:.1} mV"),
        FontId::proportional(9.5),
        TEXT,
    );
}

fn kv(ui: &mut Ui, key: &str, value: impl Into<String>) {
    ui.horizontal(|ui| {
        ui.add_sized(
            vec2(78.0, 15.0),
            Label::new(RichText::new(key).size(10.0).color(TEXT_DIM)),
        );
        ui.label(RichText::new(value.into()).size(11.0).color(TEXT));
    });
}

fn kv_opt(ui: &mut Ui, key: &str, value: Option<impl Into<String>>) {
    match value {
        Some(value) => kv(ui, key, value),
        None => {
            ui.horizontal(|ui| {
                ui.add_sized(
                    vec2(78.0, 15.0),
                    Label::new(RichText::new(key).size(10.0).color(TEXT_DIM)),
                );
                ui.label(
                    RichText::new("—")
                        .size(11.0)
                        .color(Color32::from_rgb(80, 88, 102)),
                );
            });
        }
    }
}

// ---------------------------------------------------------------- 全局计数

fn totals_panel(ui: &mut Ui, state: &InspectorState) {
    let Some(brain) = state.brain.as_ref() else {
        return;
    };
    let sample = brain.sample;
    let (spikes, delivered, lesions) = brain.totals();
    let (dopamine, serotonin, gaba, glutamate) = brain.neurochemicals();
    let history: Vec<f32> = brain.history.iter().copied().collect();

    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.label(RichText::new("神经元 / 实体").size(10.0).color(TEXT_DIM));
            ui.label(
                RichText::new(format!("{} / {}", sample.alive, sample.entities))
                    .size(15.0)
                    .strong()
                    .color(TEXT),
            );
        })
        .response
        .on_hover_text(
            "差值是资源实体：Bevy 0.20 里每个 Resource 占一个实体槽——\
             App 默认的、BrainPlugin 注册的仿真资源、探针的统计资源各占一个。\
             它们没有挂任何组件，也不参与仿真，所以不进实体表。\n\n\
             另一点值得注意：这个模型没有独立的胶质细胞——清除率是挂在每个\
             神经元上的 `Glial` 组件，不是一种单独的实体。",
        );
        ui.add_space(10.0);
        stat(ui, "突触", sample.synapses.to_string(), TEXT);
        stat(ui, "本 tick 发放", sample.spikes.to_string(), SAME_COLOR);
        stat(ui, "本 tick 投递", sample.delivered.to_string(), ACCENT);
        stat(ui, "累计发放", spikes.to_string(), TEXT_DIM);
        stat(ui, "累计投递", delivered.to_string(), TEXT_DIM);
        stat(
            ui,
            "损毁",
            lesions.to_string(),
            if lesions > 0 { WARM } else { TEXT_DIM },
        );
        stat(
            ui,
            "递质 DA/5-HT",
            format!("{dopamine:.2} / {serotonin:.2}"),
            TEXT_DIM,
        );
        stat(
            ui,
            "递质 GABA/Glu",
            format!("{gaba:.2} / {glutamate:.2}"),
            TEXT_DIM,
        );

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let size = vec2(300.0, 52.0);
            let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
            sparkline(ui, &history, rect);
            ui.vertical(|ui| {
                ui.label(RichText::new("单 tick 耗时").size(10.0).color(TEXT_DIM));
                ui.label(
                    RichText::new(format!("{} tick 历史", history.len()))
                        .size(9.5)
                        .color(Color32::from_rgb(90, 98, 112)),
                );
            });
        });
    });
}

fn stat(ui: &mut Ui, label: &str, value: String, color: Color32) {
    ui.vertical(|ui| {
        ui.label(RichText::new(label).size(10.0).color(TEXT_DIM));
        ui.label(RichText::new(value).size(15.0).strong().color(color));
    });
    ui.add_space(10.0);
}

/// 单 tick 耗时曲线。纵轴按序列最大值归一，横轴铺满。
fn sparkline(ui: &mut Ui, values: &[f32], rect: Rect) {
    ui.painter()
        .rect_filled(rect, CornerRadius::same(4), PANEL_BG);
    if values.len() < 2 {
        return;
    }
    let max = values.iter().copied().fold(0.001_f32, f32::max);
    let step = rect.width() / (values.len() - 1) as f32;
    let points: Vec<egui::Pos2> = values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let x = rect.left() + index as f32 * step;
            let y = rect.bottom() - (value / max).clamp(0.0, 1.0) * (rect.height() - 4.0) - 2.0;
            pos2(x, y)
        })
        .collect();
    ui.painter()
        .add(egui::Shape::line(points, Stroke::new(1.2, ACCENT)));
    ui.painter().text(
        pos2(rect.right() - 4.0, rect.top() + 2.0),
        Align2::RIGHT_TOP,
        format!("峰值 {max:.0} µs"),
        FontId::proportional(9.5),
        TEXT_DIM,
    );
}
