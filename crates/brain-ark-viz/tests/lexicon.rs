//! 近义判断测试：确定性、正向用例（每对近义词都判近义）、否定用例（无关词不判近义）
//! 与有裕度的分离。
//!
//! 这里额外守一条容易悄悄失效的约束：词表的语义坐标既是数据也是模型假设，
//! 阈值 0.70 只有在两群之间才有意义。若某次改坐标让无关词靠得太近，
//! 「方向仍然对」的弱断言不会失败，但界面会开始判错——所以这里钉住裕度。

use brain_ark_viz::lexicon::{
    LEXICON, SEMANTIC_DIMS, SYNONYM_PAIRS, SYNONYM_THRESHOLD, SynonymVerdict, compare,
    features_by_word, lookup, simulate_pair, words,
};

fn compare_words(a: &str, b: &str) -> brain_ark_viz::lexicon::LanguageComparison {
    let left = features_by_word(a).unwrap_or_else(|| panic!("词表缺少「{a}」"));
    let right = features_by_word(b).unwrap_or_else(|| panic!("词表缺少「{b}」"));
    let (first, second) = simulate_pair(&left, &right, 42);
    compare(&first, &second)
}

fn is_declared_pair(a: &str, b: &str) -> bool {
    SYNONYM_PAIRS
        .iter()
        .any(|(x, y)| (*x == a && *y == b) || (*x == b && *y == a))
}

#[test]
fn lookup_and_geometry_are_consistent() {
    assert_eq!(words().len(), LEXICON.len());
    assert!(lookup("快乐").is_some());
    assert!(lookup("根本不存在的词").is_none());
    for entry in &LEXICON {
        assert!(
            entry
                .semantics
                .iter()
                .all(|value| (0.0..=1.0).contains(value)),
            "「{}」的语义坐标越界",
            entry.word
        );
        assert_eq!(entry.semantics.len(), SEMANTIC_DIMS);
    }
}

#[test]
fn synonym_pairs_reference_real_words() {
    for (a, b) in SYNONYM_PAIRS {
        assert!(lookup(a).is_some(), "近义词对引用了不存在的词「{a}」");
        assert!(lookup(b).is_some(), "近义词对引用了不存在的词「{b}」");
        assert_ne!(a, b, "近义词对的两端相同");
    }
}

#[test]
fn features_are_deterministic() {
    let a = features_by_word("快乐").expect("词表应有「快乐」");
    let b = features_by_word("快乐").expect("词表应有「快乐」");
    assert_eq!(a.class, b.class);
    assert_eq!(a.vector.len(), b.vector.len());
    for (index, (x, y)) in a.vector.iter().zip(&b.vector).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "特征向量[{index}] 不一致");
    }
    for (index, (x, y)) in a.channels.iter().zip(&b.channels).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "通道强度[{index}] 不一致");
    }
}

#[test]
fn declared_pairs_are_judged_synonymous() {
    for (a, b) in SYNONYM_PAIRS {
        let comparison = compare_words(a, b);
        assert_eq!(
            comparison.verdict,
            SynonymVerdict::Synonyms,
            "「{a}」与「{b}」融合相似度 {:.3} 低于阈值 {SYNONYM_THRESHOLD}",
            comparison.fused_similarity
        );
    }
}

/// 全量两两比对：否定用例与裕度检查合成一条。
///
/// 合并纯粹是为了省时间——每对词都要新建两个仿真实例，跑一遍 276 对约 40 秒；
/// 拆成两条测试就得跑两遍。两条断言针对的是同一批数据，分开反而没有额外价值。
#[test]
fn every_pair_is_judged_correctly_and_separated() {
    let mut lowest_synonym = f32::MAX;
    let mut highest_unrelated = f32::MIN;
    let all = words();
    for i in 0..all.len() {
        for j in (i + 1)..all.len() {
            let (a, b) = (all[i], all[j]);
            let comparison = compare_words(a, b);
            if is_declared_pair(a, b) {
                lowest_synonym = lowest_synonym.min(comparison.fused_similarity);
                assert_eq!(
                    comparison.verdict,
                    SynonymVerdict::Synonyms,
                    "「{a}」与「{b}」是近义词，融合相似度只有 {:.3}",
                    comparison.fused_similarity
                );
            } else {
                highest_unrelated = highest_unrelated.max(comparison.fused_similarity);
                assert_eq!(
                    comparison.verdict,
                    SynonymVerdict::Unrelated,
                    "「{a}」与「{b}」不是近义词，融合相似度却达到 {:.3}",
                    comparison.fused_similarity
                );
            }
        }
    }
    let margin = lowest_synonym - highest_unrelated;
    assert!(
        margin > 0.08,
        "近义最低 {lowest_synonym:.3}，无关最高 {highest_unrelated:.3}，裕度只有 {margin:.3}"
    );
    // 阈值必须真的落在两群之间，否则界面上的判定与这条测试就不是同一件事。
    assert!(highest_unrelated < SYNONYM_THRESHOLD);
    assert!(SYNONYM_THRESHOLD < lowest_synonym);
}

/// 同一个词与自身比较：语义项必须是满分。
///
/// 这条同时钉住了语义度量的上界——若 `similarity_from_distance` 的缩放被改坏，
/// 满分先塌，融合值再也不会超过阈值。
#[test]
fn identical_word_scores_full_semantics() {
    let comparison = compare_words("快乐", "快乐");
    assert!(
        comparison.semantic_similarity > 0.999,
        "同词语义相似度只有 {:.4}",
        comparison.semantic_similarity
    );
    assert_eq!(comparison.verdict, SynonymVerdict::Synonyms);
}
