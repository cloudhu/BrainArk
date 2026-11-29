//! 脑舟多模态可视化入口。
//!
//! 界面结构见 [`brain_ark_viz::ui`]：主界面 → 图像 / 音频 / 语言 → 学习 / 测试。

use std::path::PathBuf;

use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, save_to_disk};
use brain_ark_viz::ui;

/// 截图前先跑的帧数：留几帧让字体、纹理与布局稳定下来。
const FRAMES_BEFORE_SCREENSHOT: u32 = 40;

/// 文件大小连续这么多帧不变，才认为 PNG 已经写完。
///
/// 只判断「文件存在」是不够的：`save_to_disk` 先建文件再写字节，`exists()` 会在
/// 大小为 0 时就为真。实测同一批截图里，先退出的那次拿到的是空文件——哪一页失败
/// 完全取决于当时的磁盘速度，看起来像随机故障。
const SCREENSHOT_STABLE_FRAMES: u32 = 5;

/// 等待落盘的上限帧数。超过就退出，但会打印一行警示——不要静默成功。
const SCREENSHOT_WAIT_LIMIT: u32 = 900;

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
            move |mut commands: Commands,
                  mut frame: Local<u32>,
                  mut last_size: Local<u64>,
                  mut stable: Local<u32>| {
                *frame += 1;
                if *frame == FRAMES_BEFORE_SCREENSHOT {
                    commands
                        .spawn(Screenshot::primary_window())
                        .observe(save_to_disk(target.clone()));
                    return;
                }
                if *frame < FRAMES_BEFORE_SCREENSHOT {
                    return;
                }

                let size = std::fs::metadata(&target).map_or(0, |m| m.len());
                if size > 0 && size == *last_size {
                    *stable += 1;
                } else {
                    *stable = 0;
                }
                *last_size = size;

                let settled = *stable >= SCREENSHOT_STABLE_FRAMES;
                let timed_out = *frame >= FRAMES_BEFORE_SCREENSHOT + SCREENSHOT_WAIT_LIMIT;
                if settled {
                    // 走 Bevy 自己的停机流程，让渲染线程与窗口按序收尾。
                    // 比 `std::process::exit` 稳：后者会跳过析构，可能截断尚未写完的文件。
                    commands.write_message(AppExit::Success);
                } else if timed_out {
                    // 没有图就是没有验证。这里必须返回非零，否则调用方会把
                    // 「一张图都没拍出来」当成成功——那正是最坏的一种假通过。
                    eprintln!(
                        "[截图] 等待 {SCREENSHOT_WAIT_LIMIT} 帧仍未写完 {}（当前 {size} 字节），请检查渲染是否正常",
                        target.display()
                    );
                    commands.write_message(AppExit::Error(
                        std::num::NonZero::new(1).expect("1 不是零"),
                    ));
                }
            },
        );
    }

    app.run();
}
