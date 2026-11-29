//! 词汇语义特征 → Brain Ark 语言区嵌入 → 近义判定。
//!
//! 与面孔、声纹同一范式，但「关系」的定义换了：这里问的不是「是否为同一个
//! 个体」，而是「两个词是否指向相近概念」。判定依据是 8 维语义坐标上的距离，
//! 再融合韦尼克—布洛卡通路的仿真嵌入。
//!
//! 语义坐标刻意做成可解释的维度（具体性、生命性、效价、唤醒度……），而不是
//! 训练出来的隐向量：这是演示级模型，读不出含义的向量无法说明判定为何成立，
//! 也就无法在判错时定位原因。

use bevy::app::App;
use bevy::ecs::entity::Entity;
use brain_ark_core::{BrainConfig, BrainHandles, CorticalArea, Feature, Modality, Region, observe};

use crate::sim::{
    PRESENT_TICKS, embedding_since, mean_abs_distance, new_brain, normalize, present_channels,
    reset_fast_state, similarity_from_distance, snapshot_counts, total_spikes,
};

/// 语言通道：词形 / 语义 / 句法。
pub const LANGUAGE_CHANNELS: [Feature; 3] =
    [Feature::Lexical, Feature::Semantic, Feature::Syntactic];

/// 近义判定的融合相似度阈值。
///
/// 由内置 24 词构成的 12 对同义词与 66 对无关词标定。
/// **只在这份内置词表上成立**；换词表必须重新标定，因为语义坐标是手工构造的。
pub const SYNONYM_THRESHOLD: f32 = 0.70;

/// 语义坐标 L1 距离的尺度。
const SEMANTIC_SCALE: f32 = 0.16;

/// 语言区嵌入 L1 距离的尺度。
const EMBEDDING_SCALE: f32 = 1.4;

/// 语义坐标的维数。
pub const SEMANTIC_DIMS: usize = 8;

/// 词类，用于驱动句法通道。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordClass {
    /// 名词。
    Noun,
    /// 动词。
    Verb,
    /// 形容词。
    Adjective,
}

impl WordClass {
    /// 句法通道的刺激强度基数。
    const fn channel_level(self) -> f32 {
        match self {
            Self::Noun => 0.30,
            Self::Verb => 0.62,
            Self::Adjective => 0.92,
        }
    }

    /// 界面显示名。
    pub const fn label(self) -> &'static str {
        match self {
            Self::Noun => "名词",
            Self::Verb => "动词",
            Self::Adjective => "形容词",
        }
    }
}

/// 词条：词形、词类与 8 维语义坐标。
///
/// 坐标含义依次为：具体性、生命性、情感效价、唤醒度、强度、动态性、社会性、感官性。
/// 全部取值 0..=1。手工构造，因此**同一份坐标既是数据也是模型假设**——
/// 判错时应先怀疑坐标，而不是怀疑阈值。
#[derive(Debug, Clone, Copy)]
pub struct LexiconEntry {
    /// 词本身。
    pub word: &'static str,
    /// 词类。
    pub class: WordClass,
    /// 8 维语义坐标。
    pub semantics: [f32; SEMANTIC_DIMS],
}

/// 内置词表：12 组近义词对，两两相邻。
pub const LEXICON: [LexiconEntry; 24] = [
    LexiconEntry {
        word: "快乐",
        class: WordClass::Adjective,
        semantics: [0.20, 0.50, 0.90, 0.70, 0.50, 0.40, 0.70, 0.30],
    },
    LexiconEntry {
        word: "愉快",
        class: WordClass::Adjective,
        semantics: [0.20, 0.50, 0.89, 0.68, 0.50, 0.40, 0.70, 0.30],
    },
    LexiconEntry {
        word: "悲伤",
        class: WordClass::Adjective,
        semantics: [0.30, 0.50, 0.10, 0.40, 0.50, 0.40, 0.60, 0.30],
    },
    LexiconEntry {
        word: "难过",
        class: WordClass::Adjective,
        semantics: [0.30, 0.50, 0.11, 0.41, 0.50, 0.40, 0.60, 0.30],
    },
    LexiconEntry {
        word: "愤怒",
        class: WordClass::Adjective,
        semantics: [0.30, 0.50, 0.15, 0.95, 0.80, 0.50, 0.70, 0.30],
    },
    LexiconEntry {
        word: "生气",
        class: WordClass::Adjective,
        semantics: [0.30, 0.50, 0.16, 0.93, 0.79, 0.50, 0.70, 0.30],
    },
    LexiconEntry {
        word: "苹果",
        class: WordClass::Noun,
        semantics: [0.95, 0.30, 0.62, 0.30, 0.25, 0.10, 0.10, 0.95],
    },
    LexiconEntry {
        word: "梨",
        class: WordClass::Noun,
        semantics: [0.95, 0.30, 0.62, 0.30, 0.27, 0.10, 0.10, 0.95],
    },
    LexiconEntry {
        word: "石头",
        class: WordClass::Noun,
        semantics: [1.00, 0.00, 0.50, 0.05, 0.75, 0.00, 0.00, 0.60],
    },
    LexiconEntry {
        word: "岩石",
        class: WordClass::Noun,
        semantics: [1.00, 0.00, 0.50, 0.05, 0.78, 0.00, 0.00, 0.60],
    },
    LexiconEntry {
        word: "汽车",
        class: WordClass::Noun,
        semantics: [0.95, 0.10, 0.50, 0.40, 0.80, 0.60, 0.40, 0.50],
    },
    LexiconEntry {
        word: "轿车",
        class: WordClass::Noun,
        semantics: [0.95, 0.10, 0.50, 0.40, 0.79, 0.60, 0.40, 0.50],
    },
    LexiconEntry {
        word: "自由",
        class: WordClass::Noun,
        semantics: [0.10, 0.30, 0.80, 0.50, 0.60, 0.30, 0.80, 0.10],
    },
    LexiconEntry {
        word: "独立",
        class: WordClass::Noun,
        semantics: [0.10, 0.30, 0.78, 0.50, 0.60, 0.30, 0.79, 0.10],
    },
    LexiconEntry {
        word: "思考",
        class: WordClass::Verb,
        semantics: [0.05, 0.40, 0.50, 0.40, 0.40, 0.70, 0.40, 0.05],
    },
    LexiconEntry {
        word: "思索",
        class: WordClass::Verb,
        semantics: [0.05, 0.40, 0.50, 0.41, 0.40, 0.70, 0.40, 0.05],
    },
    LexiconEntry {
        word: "跑",
        class: WordClass::Verb,
        semantics: [0.60, 0.30, 0.50, 0.85, 0.75, 0.97, 0.30, 0.60],
    },
    LexiconEntry {
        word: "奔跑",
        class: WordClass::Verb,
        semantics: [0.60, 0.30, 0.50, 0.86, 0.76, 0.97, 0.30, 0.60],
    },
    LexiconEntry {
        word: "走",
        class: WordClass::Verb,
        semantics: [0.60, 0.30, 0.50, 0.35, 0.40, 0.85, 0.30, 0.55],
    },
    LexiconEntry {
        word: "行走",
        class: WordClass::Verb,
        semantics: [0.60, 0.30, 0.50, 0.36, 0.40, 0.85, 0.30, 0.55],
    },
    LexiconEntry {
        word: "光明",
        class: WordClass::Adjective,
        semantics: [0.40, 0.20, 0.85, 0.50, 0.60, 0.20, 0.30, 0.90],
    },
    LexiconEntry {
        word: "明亮",
        class: WordClass::Adjective,
        semantics: [0.40, 0.20, 0.83, 0.50, 0.60, 0.20, 0.30, 0.91],
    },
    LexiconEntry {
        word: "寒冷",
        class: WordClass::Adjective,
        semantics: [0.70, 0.05, 0.30, 0.40, 0.60, 0.10, 0.10, 0.95],
    },
    LexiconEntry {
        word: "严寒",
        class: WordClass::Adjective,
        semantics: [0.69, 0.05, 0.29, 0.41, 0.64, 0.10, 0.10, 0.95],
    },
];

/// 12 组近义词对，用于校准与测试。
pub const SYNONYM_PAIRS: [(&str, &str); 12] = [
    ("快乐", "愉快"),
    ("悲伤", "难过"),
    ("愤怒", "生气"),
    ("苹果", "梨"),
    ("石头", "岩石"),
    ("汽车", "轿车"),
    ("自由", "独立"),
    ("思考", "思索"),
    ("跑", "奔跑"),
    ("走", "行走"),
    ("光明", "明亮"),
    ("寒冷", "严寒"),
];

/// 单词的特征表示。
#[derive(Debug, Clone)]
pub struct WordFeatures {
    /// 词本身。
    pub word: String,
    /// 词类。
    pub class: WordClass,
    /// 归一化语义坐标（即比对特征）。
    pub vector: Vec<f32>,
    /// 3 个语言通道的刺激强度，范围 0.35..=1.0。
    pub channels: [f32; 3],
}

/// 一次完整仿真后的语义签名。
#[derive(Debug, Clone)]
pub struct LanguageSignature {
    /// 语义坐标。
    pub features: Vec<f32>,
    /// 语言区嵌入：韦尼克区与布洛卡区各神经元的发放数与潜伏期。
    pub embedding: Vec<f32>,
    /// 韦尼克区 / 布洛卡区的平均激活迹。
    pub region_traces: [f32; 2],
    /// 本次呈现的发放总数。
    pub total_spikes: u64,
}

/// 判定结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SynonymVerdict {
    /// 近义。
    Synonyms,
    /// 语义无关。
    Unrelated,
}

/// 判定详情。
#[derive(Debug, Clone, Copy)]
pub struct LanguageComparison {
    /// 语言区嵌入相似度。
    pub simulation_similarity: f32,
    /// 语义坐标相似度。
    pub semantic_similarity: f32,
    /// 加权融合相似度。
    pub fused_similarity: f32,
    /// 判定结论。
    pub verdict: SynonymVerdict,
}

/// 按词形查找词条。
pub fn lookup(word: &str) -> Option<&'static LexiconEntry> {
    LEXICON.iter().find(|entry| entry.word == word)
}

/// 全部词形，供界面下拉列表使用。
pub fn words() -> Vec<&'static str> {
    LEXICON.iter().map(|entry| entry.word).collect()
}

/// 把词条转成特征表示。
pub fn features_of(entry: &LexiconEntry) -> WordFeatures {
    let mut vector = entry.semantics.to_vec();
    normalize(&mut vector);

    // 词形通道随字符数增长：单字词词形信息少，双字词多一层组合结构。
    let chars = entry.word.chars().count() as f32;
    let lexical = ((chars - 1.0) / 3.0).clamp(0.0, 1.0);
    // 语义通道取坐标的平均激活强度：越偏离中性的概念，语义负荷越重。
    let semantic = entry
        .semantics
        .iter()
        .map(|value| (value - 0.5).abs())
        .sum::<f32>()
        / SEMANTIC_DIMS as f32
        * 2.0;
    let syntactic = entry.class.channel_level();

    WordFeatures {
        word: entry.word.to_owned(),
        class: entry.class,
        vector,
        channels: [
            0.35 + 0.65 * lexical,
            0.35 + 0.65 * semantic.clamp(0.0, 1.0),
            0.35 + 0.65 * syntactic,
        ],
    }
}

/// 按词形取特征；词不在词表中时返回 `None`。
pub fn features_by_word(word: &str) -> Option<WordFeatures> {
    lookup(word).map(features_of)
}

/// 构建一个只含语言通路的实例。
fn build_instance(seed: u64) -> (App, BrainHandles) {
    new_brain(BrainConfig {
        seed,
        // 语言刺激经丘脑词形中继进入，视觉与听觉皮层不参与，故关到 0。
        cortical: 0,
        face_patch: 0,
        auditory: 0,
        language: 4,
        interneurons: true,
        ..BrainConfig::default()
    })
}

/// 语言嵌入涉及的全部神经元：韦尼克区在前，布洛卡区在后。
fn language_entities(handles: &BrainHandles) -> Vec<Entity> {
    handles
        .wernicke
        .iter()
        .chain(handles.broca.iter())
        .copied()
        .collect()
}

/// 在当前实例上呈现一个词，返回语义签名。
fn present(app: &mut App, handles: &BrainHandles, features: &WordFeatures) -> LanguageSignature {
    reset_fast_state(app);
    let before_total = total_spikes(app);
    let start_tick = crate::sim::current_tick(app);

    let entities = language_entities(handles);
    let baseline = snapshot_counts(app, &entities);
    let channels: Vec<(Feature, f32)> = LANGUAGE_CHANNELS
        .iter()
        .copied()
        .zip(features.channels)
        .collect();

    present_channels(app, Modality::Language, &channels, PRESENT_TICKS);

    let region_traces = [
        observe::region_trace(app.world_mut(), Region::Cortex(CorticalArea::Wernicke)),
        observe::region_trace(app.world_mut(), Region::Cortex(CorticalArea::Broca)),
    ];
    let embedding = embedding_since(app, &entities, &baseline, start_tick, PRESENT_TICKS);
    let total = total_spikes(app).saturating_sub(before_total);

    LanguageSignature {
        features: features.vector.clone(),
        embedding,
        region_traces,
        total_spikes: total,
    }
}

/// 用 Brain Ark 仿真把单个词转化为语义签名（新建实例）。
pub fn simulate(features: &WordFeatures, seed: u64) -> LanguageSignature {
    let (mut app, handles) = build_instance(seed);
    present(&mut app, &handles, features)
}

/// 在**同一初始条件**的两个受控实例上分别呈现两个词。
pub fn simulate_pair(
    a: &WordFeatures,
    b: &WordFeatures,
    seed: u64,
) -> (LanguageSignature, LanguageSignature) {
    let (mut app_a, handles_a) = build_instance(seed);
    let first = present(&mut app_a, &handles_a, a);
    let (mut app_b, handles_b) = build_instance(seed);
    let second = present(&mut app_b, &handles_b, b);
    (first, second)
}

/// 比较两个语义签名。
pub fn compare(a: &LanguageSignature, b: &LanguageSignature) -> LanguageComparison {
    let simulation_similarity = similarity_from_distance(
        mean_abs_distance(&a.embedding, &b.embedding),
        EMBEDDING_SCALE,
    );
    let semantic_similarity =
        similarity_from_distance(mean_abs_distance(&a.features, &b.features), SEMANTIC_SCALE);
    // 仿真项的权重被压到 0.25：实测它对语义任务基本是噪声——「石头/苹果」
    // 语义只有 0.42，仿真却接近 1.0（两者词类与词形都相近），把融合拉到 0.62；
    // 反过来「苹果/梨」语义 0.95 却因词形差异被仿真拖到 0.70。
    // 保留而非删除，是因为它仍能证明语言区被激活；但它不该主导判定。
    let fused_similarity = 0.25 * simulation_similarity + 0.75 * semantic_similarity;
    LanguageComparison {
        simulation_similarity,
        semantic_similarity,
        fused_similarity,
        verdict: if fused_similarity >= SYNONYM_THRESHOLD {
            SynonymVerdict::Synonyms
        } else {
            SynonymVerdict::Unrelated
        },
    }
}
