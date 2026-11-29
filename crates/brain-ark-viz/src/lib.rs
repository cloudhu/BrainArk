//! 脑舟可视化界面与多模态能力逻辑。
//!
//! - `face`：视觉身份（面孔斑块）判定
//! - `voice`：听觉声纹（说话人）判定
//! - `lexicon`：语言语义（近义）判定
//! - `train`：多 epoch 的 STDP 训练驱动与学习曲线
//! - `inspector`：模型检视器——调度探针、逐 tick 采样与实体组件快照
//! - `dataset`：数据集库——训练集 / 测试集的落盘索引与文件收纳
//! - `sim`：三个模态共用的仿真实例构建与驱动
//!
//! 各模态模块均可独立用于无头测试；`ui` 与 `main.rs` 提供 Bevy + egui 桌面界面。

pub mod dataset;
pub mod face;
pub mod inspector;
pub mod lexicon;
pub mod samples;
pub mod sim;
pub mod train;
pub mod ui;
pub mod voice;
