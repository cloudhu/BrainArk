//! 数据集库的行为约定。
//!
//! 这里守的都不是「功能有没有」，而是「出事时会不会悄悄丢数据」：
//! 播种是否幂等、坏索引是否被备份而不是覆盖、文件删不掉时条目有没有放回去。

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use brain_ark_viz::dataset::{Dataset, Kind, Payload, Split};

/// 每个测试一个独立目录，跑完删掉。
struct TempRoot(PathBuf);

impl TempRoot {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |value| value.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "brain-ark-dataset-{}-{stamp}-{tag}",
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

/// 造一张 8x8 的灰度 PNG。
fn sample_png(path: &Path) {
    let image = image::GrayImage::from_fn(8, 8, |x, y| image::Luma([(x * 8 + y) as u8]));
    image.save(path).expect("写测试图片");
}

fn sample_wav(path: &Path) {
    let samples: Vec<f32> = (0..160).map(|i| ((i as f32) / 160.0 - 0.5) * 0.5).collect();
    let bytes = brain_ark_viz::voice::encode_wav(&samples, 8000);
    std::fs::write(path, bytes).expect("写测试音频");
}

#[test]
fn open_creates_layout_without_touching_anything_else() {
    let root = TempRoot::new("open");
    let dataset = Dataset::open(root.path());

    assert_eq!(dataset.total(), 0);
    for kind in Kind::ALL {
        assert!(
            root.path().join(kind.dir()).is_dir(),
            "{} 子目录应被创建",
            kind.title()
        );
    }
    assert!(dataset.notes().is_empty(), "干净的首次打开不该有告警");
}

#[test]
fn seed_writes_builtin_samples_and_is_idempotent() {
    let root = TempRoot::new("seed");
    let mut dataset = Dataset::open(root.path());
    let report = dataset.seed_demo();

    assert_eq!(report.added, 35, "4 张面孔 + 7 段语音 + 24 个词条");
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(dataset.count(Kind::Image, Split::Test), 4);
    assert_eq!(dataset.count(Kind::Audio, Split::Test), 7);
    assert_eq!(dataset.count(Kind::Text, Split::Test), 24);
    assert_eq!(dataset.count_split(Split::Train), 0, "内置样例不污染训练集");

    // 每个文件条目都必须在磁盘上真的存在，索引不能只有条目没有文件。
    for entry in dataset.entries() {
        if let Some(path) = dataset.path_of(entry) {
            assert!(path.is_file(), "{} 应存在", path.display());
        }
    }

    // 第二次播种什么都不做。
    let again = dataset.seed_demo();
    assert_eq!(again.added, 0);
    assert_eq!(dataset.total(), 35);

    // 重新打开后条数不变——索引确实落盘了。
    drop(dataset);
    let reopened = Dataset::open(root.path());
    assert_eq!(reopened.total(), 35);
    assert_eq!(reopened.count(Kind::Image, Split::Test), 4);
}

#[test]
fn deleted_builtin_does_not_come_back() {
    let root = TempRoot::new("seed-delete");
    let mut dataset = Dataset::open(root.path());
    dataset.seed_demo();
    let id = dataset.filtered(Kind::Image, None)[0].id;
    dataset.remove(id).expect("删除");
    assert_eq!(dataset.total(), 34);

    // 用户删掉内置样例后期待的是空白，不是复活。
    let again = dataset.seed_demo();
    assert_eq!(again.added, 0);
    assert_eq!(dataset.total(), 34);
}

#[test]
fn import_image_copies_file_and_stores_relative_path() {
    let root = TempRoot::new("import-image");
    let mut dataset = Dataset::open(root.path());
    let source = root.path().join("甲 的 照片.png");
    sample_png(&source);

    let report = dataset.import_paths(Kind::Image, Split::Train, &[source]);
    assert_eq!(report.added_count(), 1, "{:?}", report.rejected);

    let entry = &dataset.entries()[0];
    assert_eq!(entry.split, Split::Train);
    assert_eq!(entry.kind, Kind::Image);
    assert_eq!(entry.title, "甲 的 照片");
    let path = entry.file_path().expect("文件条目");
    assert!(!path.contains(':'), "索引里不能存绝对路径：{path}");
    assert!(path.starts_with("image/"), "{path}");
    assert!(root.path().join(path).is_file());

    // 字节数要与磁盘一致，界面上的大小才不会是个假数字。
    let on_disk = std::fs::metadata(root.path().join(path))
        .expect("元数据")
        .len();
    assert_eq!(entry.bytes, on_disk);
}

#[test]
fn import_rejects_mismatched_and_broken_files_without_failing_the_batch() {
    let root = TempRoot::new("import-bad");
    let mut dataset = Dataset::open(root.path());

    let good = root.path().join("good.png");
    sample_png(&good);
    let wrong_kind = root.path().join("notes.txt");
    std::fs::write(&wrong_kind, "这不是图片").expect("写文件");
    let broken = root.path().join("broken.png");
    std::fs::write(&broken, b"NOT A PNG AT ALL").expect("写文件");

    let report = dataset.import_paths(Kind::Image, Split::Unassigned, &[wrong_kind, broken, good]);
    assert_eq!(report.added_count(), 1, "只有真图片该入库");
    assert_eq!(report.rejected.len(), 2);
    assert_eq!(dataset.total(), 1);
    // 失败不能留下半个文件。
    assert!(!root.path().join("image/000002_broken.png").exists());
}

#[test]
fn import_words_skips_blank_comment_and_duplicate() {
    let root = TempRoot::new("words");
    let mut dataset = Dataset::open(root.path());
    let text = "# 注释行\n\n快乐\n快乐\n  桌子  \n";

    let report = dataset.import_words(Split::Train, text);
    assert_eq!(report.added_count(), 2);
    assert_eq!(report.skipped, 1, "重复词应跳过而不是再存一份");
    assert_eq!(dataset.total(), 2);

    let bodies: Vec<&str> = dataset
        .entries()
        .iter()
        .filter_map(|entry| entry.text_body())
        .collect();
    assert!(bodies.contains(&"快乐"));
    assert!(bodies.contains(&"桌子"));
    assert!(!bodies.iter().any(|body| body.starts_with('#')));
}

#[test]
fn remove_deletes_entry_and_its_file() {
    let root = TempRoot::new("remove");
    let mut dataset = Dataset::open(root.path());
    let source = root.path().join("a.png");
    sample_png(&source);
    dataset.import_paths(Kind::Image, Split::Test, &[source]);

    let entry = dataset.entries()[0].clone();
    let path = dataset.path_of(&entry).expect("文件路径");
    assert!(path.is_file());
    assert_eq!(dataset.count(Kind::Image, Split::Test), 1);

    dataset.remove(entry.id).expect("删除");
    assert_eq!(dataset.total(), 0);
    assert!(!path.exists(), "文件应当一并删除，不留孤儿");
    assert!(dataset.remove(entry.id).is_err(), "重复删除要报错");
}

#[test]
fn split_and_label_changes_survive_reopen() {
    let root = TempRoot::new("persist");
    let mut dataset = Dataset::open(root.path());
    let source = root.path().join("a.png");
    sample_png(&source);
    dataset.import_paths(Kind::Image, Split::Unassigned, &[source]);
    let id = dataset.entries()[0].id;

    dataset.set_split(id, Split::Train).expect("改集合");
    dataset.set_label(id, "甲").expect("改标签");
    drop(dataset);

    let reopened = Dataset::open(root.path());
    let entry = reopened.find(id).expect("条目应当还在");
    assert_eq!(entry.split, Split::Train);
    assert_eq!(entry.label, "甲");
}

#[test]
fn corrupt_index_is_backed_up_instead_of_silently_discarded() {
    let root = TempRoot::new("corrupt");
    let first = Dataset::open(root.path());
    drop(first);
    std::fs::write(root.path().join("index.json"), b"{ this is not json").expect("写坏索引");

    let dataset = Dataset::open(root.path());
    assert_eq!(dataset.total(), 0, "坏索引只能按空库打开");
    assert!(
        dataset.notes().iter().any(|note| note.contains("备份")),
        "必须留下告警，让用户知道数据被挪到哪了：{:?}",
        dataset.notes()
    );

    let backups: Vec<PathBuf> = std::fs::read_dir(root.path())
        .expect("读目录")
        .filter_map(Result::ok)
        .map(|item| item.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("index.corrupt."))
        })
        .collect();
    assert_eq!(backups.len(), 1, "坏索引必须还在，不能被覆盖掉");
}

#[test]
fn revision_moves_only_when_something_changed() {
    let root = TempRoot::new("revision");
    let mut dataset = Dataset::open(root.path());
    let start = dataset.revision();

    let source = root.path().join("a.png");
    sample_png(&source);
    dataset.import_paths(Kind::Image, Split::Test, &[source]);
    let after_import = dataset.revision();
    assert!(after_import > start, "入库必须让版本号变化");

    let id = dataset.entries()[0].id;
    dataset.set_split(id, Split::Test).expect("同集合");
    assert_eq!(dataset.revision(), after_import, "没变化就不该触发重建");

    dataset.set_split(id, Split::Train).expect("换集合");
    assert!(dataset.revision() > after_import);
}

#[test]
fn wav_roundtrip_keeps_signal_within_quantisation_error() {
    let samples: Vec<f32> = (0..320).map(|i| (i as f32 * 0.05).sin() * 0.8).collect();
    let encoded = brain_ark_viz::voice::encode_wav(&samples, 8000);
    let (decoded, rate) = brain_ark_viz::voice::decode_wav(&encoded).expect("解码应成功");

    assert_eq!(rate, 8000);
    assert_eq!(decoded.len(), samples.len());
    for (original, back) in samples.iter().zip(decoded.iter()) {
        assert!(
            (original - back).abs() <= 1.0 / 32_767.0,
            "16 位量化误差应在一格以内：{original} vs {back}"
        );
    }
}

#[test]
fn out_of_range_samples_are_clamped_not_wrapped() {
    // 回绕会把 +1.0 变成 -1.0，听上去是爆音；夹住只是削顶。
    let encoded = brain_ark_viz::voice::encode_wav(&[2.0, -2.0], 8000);
    let (decoded, _) = brain_ark_viz::voice::decode_wav(&encoded).expect("解码");
    assert!(decoded[0] > 0.99, "正峰被夹在正端：{}", decoded[0]);
    assert!(decoded[1] < -0.99, "负峰被夹在负端：{}", decoded[1]);
}

#[test]
fn seeded_audio_is_decodable_by_the_project_decoder() {
    let root = TempRoot::new("seed-audio");
    let mut dataset = Dataset::open(root.path());
    dataset.seed_demo();

    let audios = dataset.filtered(Kind::Audio, Some(Split::Test));
    assert_eq!(audios.len(), 7);
    for entry in audios {
        let path = dataset.path_of(entry).expect("音频路径");
        let (samples, rate) = brain_ark_viz::voice::load_wav(&path).expect("内置音频应可解码");
        assert_eq!(rate, brain_ark_viz::voice::SYNTH_SAMPLE_RATE);
        assert!(!samples.is_empty());
    }
}

#[test]
fn payload_shapes_match_their_kind() {
    let root = TempRoot::new("payload");
    let mut dataset = Dataset::open(root.path());
    dataset.seed_demo();

    for entry in dataset.entries() {
        match entry.kind {
            Kind::Text => {
                assert!(
                    matches!(entry.payload, Payload::Text { .. }),
                    "#{} 文本条目不该有文件",
                    entry.id
                );
                assert!(entry.file_path().is_none());
            }
            Kind::Image | Kind::Audio => {
                assert!(
                    matches!(entry.payload, Payload::File { .. }),
                    "#{} 文件条目不该只有正文",
                    entry.id
                );
                assert!(entry.text_body().is_none());
            }
        }
    }
}

#[test]
fn helper_text_handles_the_awkward_ranges() {
    use brain_ark_viz::dataset::{age_text, human_bytes};

    assert_eq!(age_text(100, 100), "刚刚");
    assert_eq!(age_text(100, 159), "刚刚");
    assert_eq!(age_text(100, 160), "1 分钟前");
    assert_eq!(age_text(0, 7200), "2 小时前");
    assert_eq!(age_text(0, 172_800), "2 天前");
    // 系统时钟回拨时不该出现「-3 分钟前」这种话。
    assert_eq!(age_text(1000, 100), "刚刚");

    assert_eq!(human_bytes(512), "512 B");
    assert_eq!(human_bytes(2048), "2.0 KB");
    assert_eq!(human_bytes(3 * 1_048_576), "3.0 MB");
}

#[test]
fn sample_wav_helper_is_valid_input_for_import() {
    let root = TempRoot::new("import-audio");
    let mut dataset = Dataset::open(root.path());
    let source = root.path().join("speaker.wav");
    sample_wav(&source);

    let report = dataset.import_paths(Kind::Audio, Split::Train, &[source]);
    assert_eq!(report.added_count(), 1, "{:?}", report.rejected);

    let entry = &dataset.entries()[0];
    let path = dataset.path_of(entry).expect("音频路径");
    assert!(
        brain_ark_viz::voice::load_wav(&path).is_ok(),
        "入库后仍可解码"
    );
}
