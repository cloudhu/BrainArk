//! 测试页与数据集库的同步约定。
//!
//! 这一层最容易出的错不是「看起来不对」，而是「删掉一条之后 A/B 还指着旧位置」：
//! 卡片上写着丙，参与计算的却是乙。所以下面几条断言盯的都是编号，不是位置。

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use brain_ark_viz::dataset::{Dataset, Kind, Split};
use brain_ark_viz::ui::test::{ImageState, LanguageState, split_badge};

struct TempRoot(PathBuf);

impl TempRoot {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |value| value.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "brain-ark-sync-{}-{stamp}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("建临时目录");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sample_png(path: &Path, seed: u8) {
    let image = image::GrayImage::from_fn(16, 16, |x, y| {
        image::Luma([(x * 7 + y * 3 + u32::from(seed) * 11) as u8])
    });
    image.save(path).expect("写测试图片");
}

#[test]
fn gallery_is_rebuilt_only_when_the_library_changes() {
    let root = TempRoot::new("revision");
    let mut store = Dataset::open(root.path());
    store.seed_demo();
    let ctx = egui::Context::default();
    let mut state = ImageState::default();

    state.sync(&store, &ctx);
    assert_eq!(state.gallery.len(), 4, "内置四张面孔应全部进入样本库");

    // 版本没变时不能重建：每帧都重建等于每帧上传四张纹理进显存。
    let texture_before = state.gallery[0].texture.id();
    let revision_before = state.revision;
    state.sync(&store, &ctx);
    assert_eq!(state.gallery[0].texture.id(), texture_before);
    assert_eq!(state.revision, revision_before);

    // 库变了就必须重建。
    let source = root.path().join("新人.png");
    sample_png(&source, 9);
    store.import_paths(Kind::Image, Split::Train, &[source]);
    state.sync(&store, &ctx);
    assert_eq!(state.gallery.len(), 5);
}

#[test]
fn selection_follows_the_entry_not_the_position() {
    let root = TempRoot::new("selection");
    let mut store = Dataset::open(root.path());
    store.seed_demo();
    let ctx = egui::Context::default();
    let mut state = ImageState::default();
    state.sync(&store, &ctx);

    // 选最后一张（丙），然后删掉它前面的乙。
    state.a = Some(3);
    let kept = state.gallery[3].entry_id;
    let victim = state.gallery[2].entry_id;
    store.remove(victim).expect("删除前一张");
    state.sync(&store, &ctx);

    assert_eq!(state.gallery.len(), 3);
    let selected = state.a.expect("选择不该丢失");
    assert_eq!(
        state.gallery[selected].entry_id, kept,
        "重建后仍应指着原来那条，而不是原来那个位置"
    );
}

#[test]
fn deleting_the_selected_entry_clears_the_slot() {
    let root = TempRoot::new("dangling");
    let mut store = Dataset::open(root.path());
    store.seed_demo();
    let ctx = egui::Context::default();
    let mut state = ImageState::default();
    state.sync(&store, &ctx);

    state.b = Some(1);
    let victim = state.gallery[1].entry_id;
    store.remove(victim).expect("删除选中项");
    state.sync(&store, &ctx);

    assert!(state.a.is_none());
    assert!(state.b.is_none(), "指着已删除条目的槽位必须清空，不能越界");
}

#[test]
fn train_samples_are_badged_and_test_samples_are_not() {
    // 训练集样本允许拿来比对，但必须带角标：拿它评估会虚高。
    assert!(split_badge(Split::Train).is_some());
    assert!(split_badge(Split::Test).is_none());
    assert!(split_badge(Split::Unassigned).is_some());
}

#[test]
fn words_outside_the_lexicon_are_kept_but_marked_unusable() {
    let root = TempRoot::new("words");
    let mut store = Dataset::open(root.path());
    store.seed_demo();
    store.import_words(Split::Test, "自造词");
    let mut state = LanguageState::default();
    state.sync(&store);

    assert_eq!(state.words.len(), 25, "库里的词条都要显示出来");
    let builtin = state.words.iter().find(|item| item.word == "快乐");
    let custom = state.words.iter().find(|item| item.word == "自造词");
    assert!(builtin.is_some_and(|item| item.features.is_some()));
    let custom = custom.expect("自造词应当入库");
    assert!(
        custom.features.is_none(),
        "库外词条没有语义坐标，不能凭空给出特征"
    );
    assert!(custom.class.is_none());

    // 选中一个无特征的词，必须明确报错，而不是给出一个编出来的相似度。
    let index = state
        .words
        .iter()
        .position(|item| item.word == "自造词")
        .expect("定位自造词");
    state.a = Some(index);
    state.b = Some(0);
    let error = state.run().expect_err("无特征词不该比对成功");
    assert!(error.contains("自造词"), "错误信息要指名道姓：{error}");
}

#[test]
fn image_state_skips_undecodable_files_instead_of_dropping_them_silently() {
    let root = TempRoot::new("broken");
    let mut store = Dataset::open(root.path());
    store.seed_demo();
    let ctx = egui::Context::default();
    let mut state = ImageState::default();
    state.sync(&store, &ctx);
    assert_eq!(state.gallery.len(), 4);

    // 绕过导入校验，直接把一条条目的文件写坏——只有文件被外部改动才会这样。
    let entry = &store.filtered(Kind::Image, None)[0];
    let path = store.path_of(entry).expect("路径");
    std::fs::write(&path, b"not an image").expect("写坏文件");

    // 库版本没变，得手动推进，模拟别处改动过库。
    store.import_words(Split::Train, "触发一次版本变化");
    state.sync(&store, &ctx);

    assert_eq!(state.gallery.len(), 3, "坏掉的那张应被跳过");
    assert_eq!(state.failures.len(), 1, "跳过的要能说出是哪一张");
}
