//! 脑舟多模态可视化入口。
//!
//! 界面结构见 [`brain_ark_viz::ui`]：主界面 → 图像 / 音频 / 语言 → 学习 / 测试。

use std::path::PathBuf;

use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, save_to_disk};
use brain_ark_viz::ui;

/// 截图前先跑的帧数：留几帧让字体、纹理与布局稳定下来。
const FRAMES_BEFORE_SCREENSHOT: u32 = 40;

fn main() {
    let mut app = App::new();
    app.insert_resource(ClearColor(Color::srgb(0.07, 0.08, 0.11)))
        .add_plugins(DefaultPlugins.set(ui::window_plugin()))
        .add_plugins(bevy_egui::EguiPlugin::default())
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn(Camera2d);
        });
    ui::plugin(&mut app);

    // 界面自检：设 `BRAIN_ARK_SCREENSHOT=<png 路径>` 时，渲染稳定后截一张窗口图。
    // 面板塌陷不会 panic，只能靠看图发现；这是唯一可靠的版式验证手段。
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
