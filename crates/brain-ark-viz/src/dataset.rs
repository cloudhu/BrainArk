//! 数据集库：训练集、测试集与未分配样本的唯一真相源。
//!
//! 界面里的样本、测试页的候选、将来训练的输入，如果各自持有一份内存列表，
//! 三处迟早会不一致。这里把「有哪些数据」收敛成一份 `datasets/index.json`，
//! 文件实体放在 `datasets/<模态>/` 下，别处只读这里。
//!
//! 两条约束是刻意的：
//!
//! 1. **索引里只存相对路径**。绝对路径换台机器就全部失效，而库本来就该能
//!    连同工程一起拷走。
//! 2. **写索引先落临时文件再改名**。直接覆盖时若中途断电，留下的是一份半截
//!    JSON——下次启动整库打不开，而用户只是传了一张图。
//!
//! 还有一个反复踩到的坑写在 [`Dataset::remove`] 上：文件删不掉时条目必须放回
//! 索引，否则磁盘上的孤儿文件会越积越多。
#![allow(clippy::missing_errors_doc)]

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bevy::prelude::Resource;
use brain_ark_core::Modality;
use serde::{Deserialize, Serialize};

use crate::voice;

/// 索引文件名。
const INDEX_FILE: &str = "index.json";
/// 播种标记。删掉它并清空索引，下次启动会把内置样例重新写回来。
const SEED_MARK: &str = ".seeded";
/// 索引格式版本。字段不兼容时靠它识别，而不是靠运气。
const INDEX_VERSION: u32 = 1;
/// 文件名里保留的字符数上限。中文占三个字节，不截断会撞上路径长度限制。
const MAX_STEM_CHARS: usize = 48;
/// 从可执行文件向上找工程根的层数。`target/debug/x.exe` 到仓库根正好两层。
const ROOT_SEARCH_DEPTH: usize = 4;

// ---------------------------------------------------------------- 枚举

/// 数据所属模态。与仿真的 [`Modality`] 一一对应，但单独定义是为了能序列化：
/// 核心 crate 不依赖 serde，也不该为了界面的索引格式去依赖。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// 图像：面孔。
    Image,
    /// 音频：语音。
    Audio,
    /// 文本：词条。
    Text,
}

impl Kind {
    /// 三个模态，界面按这个顺序排列。
    pub const ALL: [Self; 3] = [Self::Image, Self::Audio, Self::Text];

    /// 中文名。
    pub const fn title(self) -> &'static str {
        match self {
            Self::Image => "图像",
            Self::Audio => "音频",
            Self::Text => "文本",
        }
    }

    /// 子目录名，同时是索引里相对路径的前缀。
    pub const fn dir(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Text => "text",
        }
    }

    /// 文件选择器接受的扩展名，小写、不含点。
    ///
    /// 音频只有 wav：项目的解码器是自己写的，只认未压缩 PCM。把 mp3 列进来
    /// 只会让用户传完才发现读不了。
    pub const fn extensions(self) -> &'static [&'static str] {
        match self {
            Self::Image => &["png", "jpg", "jpeg", "bmp", "gif", "webp"],
            Self::Audio => &["wav"],
            Self::Text => &["txt"],
        }
    }

    /// 对应仿真里的输入模态。
    pub const fn modality(self) -> Modality {
        match self {
            Self::Image => Modality::Vision,
            Self::Audio => Modality::Audition,
            Self::Text => Modality::Language,
        }
    }

    /// 源文件没有扩展名时的兜底扩展名。
    const fn fallback_extension(self) -> &'static str {
        match self {
            Self::Image => "png",
            Self::Audio => "wav",
            Self::Text => "txt",
        }
    }
}

/// 数据所属集合。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// 训练集：训练可以读它。
    Train,
    /// 测试集：只用于评估。
    ///
    /// 单独成类的意义全在隔离：拿训练集评估，准确率必然虚高，而曲线会好看得
    /// 让人以为模型变好了。
    Test,
    /// 未分配：刚入库，还没想好归哪边。
    Unassigned,
}

impl Split {
    /// 三档，界面按此顺序排列。
    pub const ALL: [Self; 3] = [Self::Train, Self::Test, Self::Unassigned];

    /// 完整名。
    pub const fn title(self) -> &'static str {
        match self {
            Self::Train => "训练集",
            Self::Test => "测试集",
            Self::Unassigned => "未分配",
        }
    }

    /// 角标用的缩略名，两个字以内才塞得进卡片。
    pub const fn short(self) -> &'static str {
        match self {
            Self::Train => "训练",
            Self::Test => "测试",
            Self::Unassigned => "未分",
        }
    }
}

/// 条目内容：磁盘文件，或直接存在索引里的文本。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Payload {
    /// 磁盘文件，`path` 相对 `datasets/`。
    File {
        /// 相对路径，正斜杠分隔。
        path: String,
    },
    /// 直接存进索引的文本，用于词条。
    Text {
        /// 词条内容。
        body: String,
    },
}

// ---------------------------------------------------------------- 条目

/// 一条数据。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    /// 稳定编号，单调递增，删除后不复用。界面用它恢复选中状态。
    pub id: u64,
    /// 所属模态。
    pub kind: Kind,
    /// 所属集合。
    pub split: Split,
    /// 类别标签，训练用来区分正类。可空。
    pub label: String,
    /// 显示名，默认取文件名。
    pub title: String,
    /// 内容。
    pub payload: Payload,
    /// 字节数，界面上排序与统计用。
    pub bytes: u64,
    /// 入库时间，Unix 秒。
    pub added: u64,
    /// 是否随程序内置。内置项被删除后不会再补回来（有播种标记兜着）。
    pub builtin: bool,
}

impl Entry {
    /// 磁盘相对路径；文本条目返回 `None`。
    pub fn file_path(&self) -> Option<&str> {
        match &self.payload {
            Payload::File { path } => Some(path),
            Payload::Text { .. } => None,
        }
    }

    /// 词条正文；文件条目返回 `None`。
    pub fn text_body(&self) -> Option<&str> {
        match &self.payload {
            Payload::Text { body } => Some(body),
            Payload::File { .. } => None,
        }
    }
}

// ---------------------------------------------------------------- 索引

#[derive(Debug, Serialize, Deserialize)]
struct Index {
    version: u32,
    next_id: u64,
    entries: Vec<Entry>,
}

impl Index {
    const fn empty() -> Self {
        Self {
            version: INDEX_VERSION,
            next_id: 1,
            entries: Vec::new(),
        }
    }

    /// 修掉手改索引或旧版本留下的不一致，避免新条目撞上已有编号。
    fn normalise(&mut self) {
        self.version = INDEX_VERSION;
        let highest = self.entries.iter().map(|entry| entry.id).max().unwrap_or(0);
        self.next_id = self.next_id.max(highest + 1);
    }
}

/// 导入结果。
#[derive(Debug, Default)]
pub struct ImportReport {
    /// 新入库的条目编号。
    pub added: Vec<u64>,
    /// 被拒绝的文件及原因，一条一行。
    pub rejected: Vec<String>,
    /// 因重复而跳过的条数（仅词条会出现）。
    pub skipped: usize,
}

impl ImportReport {
    /// 新增条数。
    pub fn added_count(&self) -> usize {
        self.added.len()
    }

    /// 给状态栏的一句话。成功与失败都写清楚，不要只报好消息。
    pub fn message(&self) -> String {
        let mut text = format!("入库 {} 条", self.added.len());
        if self.skipped > 0 {
            let _ = write!(text, "，跳过重复 {}", self.skipped);
        }
        if !self.rejected.is_empty() {
            let _ = write!(text, "，失败 {} 条", self.rejected.len());
        }
        text
    }
}

/// 内置样例的播种结果。
#[derive(Debug, Default)]
pub struct SeedReport {
    /// 写入条数。
    pub added: usize,
    /// 失败的项，一条一行。
    pub errors: Vec<String>,
}

// ---------------------------------------------------------------- 库

/// 数据集库。
///
/// 直接挂成 Bevy 资源。Bevy 0.20 的 `Resource` 不再是给所有 `Send + Sync` 类型
/// 的通用实现，必须显式派生。
#[derive(Resource)]
pub struct Dataset {
    root: PathBuf,
    index: Index,
    revision: u64,
    notes: Vec<String>,
}

impl Dataset {
    /// 打开（必要时创建）库。
    ///
    /// 打不开、索引损坏都不 panic：库空着总比程序起不来好，问题记进 [`Self::notes`]
    /// 由界面如实显示。
    pub fn open(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let mut notes = Vec::new();
        for kind in Kind::ALL {
            let dir = root.join(kind.dir());
            if let Err(error) = fs::create_dir_all(&dir) {
                notes.push(format!("无法创建 {}：{error}", dir.display()));
            }
        }
        let (index, note) = load_index(&root);
        if let Some(note) = note {
            notes.push(note);
        }
        Self {
            root,
            index,
            revision: 0,
            notes,
        }
    }

    /// 库根目录。
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 变更版本号。界面据此判断要不要重建内存里的副本。
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// 打开库时遇到的问题，界面应在显眼处显示。
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// 全部条目，按编号升序。
    pub fn entries(&self) -> &[Entry] {
        &self.index.entries
    }

    /// 某模态、某集合的条目。`split` 为 `None` 表示不筛集合。
    pub fn filtered(&self, kind: Kind, split: Option<Split>) -> Vec<&Entry> {
        self.index
            .entries
            .iter()
            .filter(|entry| entry.kind == kind && split.is_none_or(|want| entry.split == want))
            .collect()
    }

    /// 按编号查条目。
    pub fn find(&self, id: u64) -> Option<&Entry> {
        self.index.entries.iter().find(|entry| entry.id == id)
    }

    /// 某模态 × 某集合的条数。
    pub fn count(&self, kind: Kind, split: Split) -> usize {
        self.index
            .entries
            .iter()
            .filter(|entry| entry.kind == kind && entry.split == split)
            .count()
    }

    /// 总条数。
    pub fn total(&self) -> usize {
        self.index.entries.len()
    }

    /// 某集合跨模态的总条数。
    pub fn count_split(&self, split: Split) -> usize {
        self.index
            .entries
            .iter()
            .filter(|entry| entry.split == split)
            .count()
    }

    /// 条目的绝对路径。文本条目没有文件，返回 `None`。
    pub fn path_of(&self, entry: &Entry) -> Option<PathBuf> {
        entry.file_path().map(|path| self.root.join(path))
    }

    // ------------------------------------------------------------ 写入

    /// 把本地文件复制进库。
    ///
    /// 逐个处理：一个坏文件不该连坐同批的其他文件，所以失败只记进报告。
    pub fn import_paths(&mut self, kind: Kind, split: Split, paths: &[PathBuf]) -> ImportReport {
        let mut report = ImportReport::default();
        for path in paths {
            match self.import_one(kind, split, path) {
                Ok(id) => report.added.push(id),
                Err(error) => report.rejected.push(error),
            }
        }
        if report.added_count() > 0 {
            self.touch();
            if let Err(error) = self.save() {
                report.rejected.push(error);
            }
        }
        report
    }

    /// 导入文本文件或粘贴的文本，一行一个词条。
    ///
    /// 空行与 `#` 开头的行忽略；已有同名词条跳过而不是重复入库。
    pub fn import_words(&mut self, split: Split, text: &str) -> ImportReport {
        let mut report = ImportReport::default();
        let mut seen: Vec<String> = self
            .index
            .entries
            .iter()
            .filter_map(|entry| entry.text_body().map(str::to_owned))
            .collect();
        for line in text.lines() {
            let word = line.trim();
            if word.is_empty() || word.starts_with('#') {
                continue;
            }
            let word = truncate_chars(word, MAX_STEM_CHARS);
            if seen.contains(&word) {
                report.skipped += 1;
                continue;
            }
            let id = self.index.next_id;
            self.index.next_id += 1;
            self.index.entries.push(Entry {
                id,
                kind: Kind::Text,
                split,
                label: String::new(),
                title: word.clone(),
                bytes: word.len() as u64,
                added: now(),
                builtin: false,
                payload: Payload::Text { body: word.clone() },
            });
            seen.push(word);
            report.added.push(id);
        }
        if report.added_count() > 0 {
            self.touch();
            if let Err(error) = self.save() {
                report.rejected.push(error);
            }
        }
        report
    }

    /// 删除条目，连同它的文件。
    pub fn remove(&mut self, id: u64) -> Result<(), String> {
        let Some(position) = self.index.entries.iter().position(|entry| entry.id == id) else {
            return Err(format!("条目 #{id} 不存在"));
        };
        let entry = self.index.entries.remove(position);
        if let Some(path) = entry.file_path() {
            let full = self.root.join(path);
            if let Err(error) = fs::remove_file(&full)
                && error.kind() != io::ErrorKind::NotFound
            {
                // 文件删不掉就把条目放回去。否则索引里没了、磁盘上还在，
                // 这些孤儿文件永远不会再被看见，也没人知道该不该删。
                self.index.entries.insert(position, entry);
                return Err(format!("无法删除 {}：{error}", full.display()));
            }
        }
        self.touch();
        self.save()
    }

    /// 改集合归属。
    pub fn set_split(&mut self, id: u64, split: Split) -> Result<(), String> {
        let Some(entry) = self.index.entries.iter_mut().find(|entry| entry.id == id) else {
            return Err(format!("条目 #{id} 不存在"));
        };
        if entry.split == split {
            return Ok(());
        }
        entry.split = split;
        self.touch();
        self.save()
    }

    /// 改类别标签。
    pub fn set_label(&mut self, id: u64, label: &str) -> Result<(), String> {
        let label = truncate_chars(label.trim(), MAX_STEM_CHARS);
        let Some(entry) = self.index.entries.iter_mut().find(|entry| entry.id == id) else {
            return Err(format!("条目 #{id} 不存在"));
        };
        if entry.label == label {
            return Ok(());
        }
        entry.label = label;
        self.touch();
        self.save()
    }

    /// 首次运行时把内置样例写进库。
    ///
    /// 幂等：靠 `.seeded` 标记，而不是靠「表是不是空的」——用户把内置样例全删
    /// 干净后重启，期待的是空白库，不是「复活」。
    pub fn seed_demo(&mut self) -> SeedReport {
        let mark = self.root.join(SEED_MARK);
        let mut report = SeedReport::default();
        if mark.exists() {
            return report;
        }
        if self.total() > 0 {
            // 索引里有数据（用户自带或从别处拷来的），只补标记，不动内容。
            let _ = fs::write(&mark, b"existing\n");
            return report;
        }

        report = self.seed_builtin_entries();
        if report.added > 0 {
            self.touch();
            if let Err(error) = self.save() {
                report.errors.push(error);
            }
        }
        let note = format!("{}\n", report.added);
        if let Err(error) = fs::write(&mark, note) {
            report
                .errors
                .push(format!("无法写入播种标记 {}：{error}", mark.display()));
        }
        report
    }

    /// 在系统文件管理器里打开库目录。
    pub fn reveal(&self) -> Result<(), String> {
        #[cfg(target_os = "windows")]
        {
            // explorer 即使成功也可能返回非零，所以只负责拉起，不等它退出。
            std::process::Command::new("explorer")
                .arg(&self.root)
                .spawn()
                .map_err(|error| format!("无法打开资源管理器：{error}"))?;
            Ok(())
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err("当前平台未实现打开目录".to_owned())
        }
    }

    // ------------------------------------------------------------ 内部

    /// 单文件入库。先在内存里验证能解码，再落盘——坏文件不能进库。
    fn import_one(&mut self, kind: Kind, split: Split, path: &Path) -> Result<u64, String> {
        let extension = path
            .extension()
            .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let extension = if extension.is_empty() {
            kind.fallback_extension().to_owned()
        } else {
            extension
        };
        if !kind.extensions().contains(&extension.as_str()) {
            return Err(format!(
                "{}：{} 只接受 {}",
                path.display(),
                kind.title(),
                kind.extensions().join(" / ")
            ));
        }

        let bytes =
            fs::read(path).map_err(|error| format!("{}：读取失败 {error}", path.display()))?;
        match kind {
            Kind::Image => {
                image::load_from_memory(&bytes)
                    .map_err(|error| format!("{}：不是可解码的图片（{error}）", path.display()))?;
            }
            Kind::Audio => {
                voice::decode_wav(&bytes)
                    .map_err(|error| format!("{}：{error}", path.display()))?;
            }
            Kind::Text => {}
        }

        let id = self.index.next_id;
        let stem = path.file_stem().map_or_else(
            || "item".to_owned(),
            |stem| stem.to_string_lossy().into_owned(),
        );
        let file_name = format!("{id:06}_{}.{extension}", sanitise(&stem));
        let relative = format!("{}/{file_name}", kind.dir());
        let target = self.root.join(&relative);
        fs::write(&target, &bytes)
            .map_err(|error| format!("{}：写入失败 {error}", target.display()))?;

        // 写成功才提交编号，失败的文件不留空号。
        self.index.next_id = id + 1;
        self.index.entries.push(Entry {
            id,
            kind,
            split,
            label: truncate_chars(&stem, MAX_STEM_CHARS),
            title: truncate_chars(&stem, MAX_STEM_CHARS),
            bytes: bytes.len() as u64,
            added: now(),
            builtin: false,
            payload: Payload::File { path: relative },
        });
        Ok(id)
    }

    /// 写内置样例：4 张面孔、7 段语音、24 个词条。
    ///
    /// 全部进测试集。内置数据是演示用的「没见过训练」的样本，塞进训练集会自己
    /// 污染自己；训练集留给用户上传的真实数据。
    fn seed_builtin_entries(&mut self) -> SeedReport {
        let mut report = SeedReport::default();

        for sample in crate::samples::SAMPLES {
            let image = crate::samples::sample_face(sample.identity, sample.variation);
            let mut cursor = io::Cursor::new(Vec::new());
            let encoded = image.write_to(&mut cursor, image::ImageFormat::Png);
            if let Err(error) = encoded {
                report
                    .errors
                    .push(format!("{}：编码失败 {error}", sample.label));
                continue;
            }
            let bytes = cursor.into_inner();
            self.push_seeded_file(
                Kind::Image,
                sample.label,
                &identity_of(sample.label),
                sample.file_name,
                &bytes,
                &mut report,
            );
        }

        for sample in &voice::VOICE_SAMPLES {
            let pcm = voice::synthesize(sample.speaker, sample.utterance);
            let bytes = voice::encode_wav(&pcm, voice::SYNTH_SAMPLE_RATE);
            let file_name = format!(
                "speaker{}_utterance{}.wav",
                sample.speaker, sample.utterance
            );
            self.push_seeded_file(
                Kind::Audio,
                sample.label,
                &identity_of(sample.label),
                &file_name,
                &bytes,
                &mut report,
            );
        }

        for entry in crate::lexicon::LEXICON {
            let id = self.index.next_id;
            self.index.next_id = id + 1;
            self.index.entries.push(Entry {
                id,
                kind: Kind::Text,
                split: Split::Test,
                label: entry.class.label().to_owned(),
                title: entry.word.to_owned(),
                bytes: entry.word.len() as u64,
                added: now(),
                builtin: true,
                payload: Payload::Text {
                    body: entry.word.to_owned(),
                },
            });
            report.added += 1;
        }

        report
    }

    /// 播种时写一个文件条目。失败只记进报告，不中断后面几类。
    fn push_seeded_file(
        &mut self,
        kind: Kind,
        title: &str,
        label: &str,
        file_name: &str,
        bytes: &[u8],
        report: &mut SeedReport,
    ) {
        let id = self.index.next_id;
        let relative = format!("{}/{id:06}_{file_name}", kind.dir());
        let target = self.root.join(&relative);
        if let Err(error) = fs::write(&target, bytes) {
            report
                .errors
                .push(format!("{title}：写入失败 {error}（{}）", target.display()));
            return;
        }
        self.index.next_id = id + 1;
        self.index.entries.push(Entry {
            id,
            kind,
            split: Split::Test,
            label: truncate_chars(label, MAX_STEM_CHARS),
            title: title.to_owned(),
            bytes: bytes.len() as u64,
            added: now(),
            builtin: true,
            payload: Payload::File { path: relative },
        });
        report.added += 1;
    }

    fn touch(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    fn save(&mut self) -> Result<(), String> {
        let path = self.root.join(INDEX_FILE);
        let text = serde_json::to_string_pretty(&self.index)
            .map_err(|error| format!("索引序列化失败：{error}"))?;
        let temporary = self.root.join("index.json.tmp");
        fs::write(&temporary, text)
            .map_err(|error| format!("写入 {} 失败：{error}", temporary.display()))?;
        // Windows 的 rename 不接受已存在的目标，只能先删。窗口期极短，而且真在
        // 这一步断电时，磁盘上至少还留着一份完整的 tmp。
        if path.exists() {
            fs::remove_file(&path).map_err(|error| format!("移除旧索引失败：{error}"))?;
        }
        fs::rename(&temporary, &path).map_err(|error| format!("替换索引失败：{error}"))?;
        Ok(())
    }
}

// ---------------------------------------------------------------- 工具

/// 读取索引。坏文件先备份再降级，不静默丢弃。
fn load_index(root: &Path) -> (Index, Option<String>) {
    let path = root.join(INDEX_FILE);
    let Ok(bytes) = fs::read(&path) else {
        return (Index::empty(), None);
    };
    match serde_json::from_slice::<Index>(&bytes) {
        Ok(mut index) => {
            index.normalise();
            (index, None)
        }
        Err(error) => {
            let backup = root.join(format!("index.corrupt.{}.json", now()));
            let note = match fs::rename(&path, &backup) {
                Ok(()) => format!(
                    "索引无法解析（{error}），已备份为 {}。库按空库打开。",
                    backup.display()
                ),
                Err(move_error) => {
                    format!("索引无法解析（{error}），且备份失败：{move_error}")
                }
            };
            (Index::empty(), Some(note))
        }
    }
}

/// 库目录。
///
/// 从可执行文件向上找含 `Cargo.toml` 的目录：`target/debug/brain-ark-viz.exe`
/// 上溯两层就是仓库根。直接用当前目录不行——双击 exe 时当前目录是 `target/debug`，
/// 库会落到一个没人会想到去看的地方。
pub fn default_root() -> PathBuf {
    if let Some(path) = std::env::var_os("BRAIN_ARK_DATA") {
        return PathBuf::from(path);
    }
    let mut dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    for _ in 0..ROOT_SEARCH_DEPTH {
        if dir.join("Cargo.toml").is_file() {
            break;
        }
        match dir.parent() {
            Some(parent) => dir = parent.to_path_buf(),
            None => break,
        }
    }
    dir.join("datasets")
}

/// 当前 Unix 秒。取不到就返回 0，不值得为时间戳让整个界面失败。
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// 把文件名收拾成 Windows 能接受的样子。
///
/// 非法字符换成下划线；末尾的点与空格必须去掉——Windows 会静默忽略它们，
/// 于是 `a.png` 和 `a.png.` 变成同一个文件，后写的覆盖先写的。
fn sanitise(stem: &str) -> String {
    let mut clean = String::with_capacity(stem.len());
    for ch in stem.chars() {
        let illegal =
            ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*');
        clean.push(if illegal { '_' } else { ch });
    }
    let trimmed = clean.trim().trim_matches('.');
    let short = truncate_chars(trimmed, MAX_STEM_CHARS);
    if short.is_empty() {
        "item".to_owned()
    } else {
        short
    }
}

/// 按字符数截断。按字节截会把中文劈成半个字，写进文件名就是乱码。
fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_owned();
    }
    text.chars().take(limit).collect()
}

/// 从「甲 · 正面」里取出「甲」。内置样例的标签统一是这个格式。
fn identity_of(label: &str) -> String {
    label.split_whitespace().next().unwrap_or(label).to_owned()
}

/// 相对时间。绝对时间戳没人读，相对时间才看得出「这是刚传的」。
pub fn age_text(added: u64, reference: u64) -> String {
    let elapsed = reference.saturating_sub(added);
    match elapsed {
        0..=59 => "刚刚".to_owned(),
        60..=3599 => format!("{} 分钟前", elapsed / 60),
        3600..=86_399 => format!("{} 小时前", elapsed / 3600),
        _ => format!("{} 天前", elapsed / 86_400),
    }
}

/// 人类可读的字节数。
pub fn human_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1_048_576 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    }
}
