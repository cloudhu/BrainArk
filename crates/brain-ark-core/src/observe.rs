//! 观测接口：脑区激活迹、脉冲栅格与首次发放潜伏期。

use bevy_ecs::{entity::Entity, prelude::*, world::World};

use crate::components::{Activity, Destroyed, Region};

fn entities_in_region(world: &mut World, region: &Region) -> Vec<Entity> {
    let mut query = world.query::<(Entity, &Region)>();
    query
        .iter(world)
        .filter(|(_, actual)| *actual == region)
        .map(|(entity, _)| entity)
        .collect()
}

/// 返回给定脑区未损毁神经元的平均激活迹。
pub fn region_trace(world: &mut World, region: Region) -> f32 {
    let matching = entities_in_region(world, &region);
    let mut query = world.query_filtered::<&Activity, Without<Destroyed>>();
    let (sum, count) = matching
        .iter()
        .fold((0.0, 0_usize), |(sum, count), entity| {
            query
                .get(world, *entity)
                .map_or((sum, count), |activity| (sum + activity.trace, count + 1))
        });
    if count == 0 { 0.0 } else { sum / count as f32 }
}

/// 返回每个存活神经元的发放时间序列。
pub fn spike_raster(world: &mut World) -> Vec<(Entity, Vec<f32>)> {
    let mut query = world.query_filtered::<(Entity, &Activity), Without<Destroyed>>();
    query
        .iter(world)
        .filter(|(_, activity)| !activity.recent_spikes.is_empty())
        .map(|(entity, activity)| (entity, activity.recent_spikes.clone()))
        .collect()
}

/// 返回指定实体集合中最早的发放时间。
pub fn first_spike(world: &mut World, entities: &[Entity]) -> Option<f32> {
    let mut query = world.query::<&Activity>();
    entities
        .iter()
        .filter_map(|entity| query.get(world, *entity).ok())
        .filter_map(|activity| activity.first_spike_time)
        .fold(None, |best, time| {
            Some(best.map_or(time, |b: f32| b.min(time)))
        })
}

/// 返回指定脑区累计发放次数。
pub fn region_spike_count(world: &mut World, region: Region) -> u64 {
    let matching = entities_in_region(world, &region);
    let mut query = world.query::<&Activity>();
    matching
        .iter()
        .filter_map(|entity| query.get(world, *entity).ok())
        .map(|activity| activity.spike_count)
        .sum()
}

/// 统计一个脑区里有几种彼此不同的发放模式。
///
/// 神经元数增长不等于表征能力增长。同一特征内全连接时，放大规模只会造出更多
/// **行为完全相同**的副本：一万个细胞只有一种响应，编的仍是同一个比特。要判断
/// 容量是否真的变大，必须看有多少种互不相同的模式。
///
/// 模式取发放时间序列的位模式做键——差一 tick 也算不同，因为下游读的是时刻，
/// 不是发放次数。沉默的细胞单独计数而不并入任何一种模式：否则「全场不发放会
/// 让多样性看起来是 1」这种假象会把结论带偏。
///
/// 返回 `(模式数, 有发放的细胞数, 沉默的细胞数)`。
pub fn pattern_diversity(world: &mut World, region: &Region) -> (usize, usize, usize) {
    let matching = entities_in_region(world, region);
    let mut query = world.query_filtered::<&Activity, Without<Destroyed>>();
    let mut seen = std::collections::HashSet::new();
    let mut active = 0;
    let mut silent = 0;
    for entity in matching {
        let Ok(activity) = query.get(world, entity) else {
            continue;
        };
        if activity.recent_spikes.is_empty() {
            silent += 1;
            continue;
        }
        active += 1;
        let key: Vec<u32> = activity
            .recent_spikes
            .iter()
            .map(|time| time.to_bits())
            .collect();
        seen.insert(key);
    }
    (seen.len(), active, silent)
}

/// 本 tick 发放的全部神经元编号，按编号升序。
///
/// 「同一 tick」按**位**比较（`to_bits`）而不是 `==`：发放时刻由 `BrainClock::time`
/// 原样写回，要求逐位相同；用浮点相等会在 `-0.0` 与 `0.0` 这类情形上给出不同答案，
/// 而这两者的位模式不同、含义上却是同一时刻。分布式层判定 `Firing` 用的是同一套
/// 比较，两处若不一致，同一次运行会算出两个不同的结果哈希。
///
/// 排序是为了让调用方能把它直接喂进哈希：ECS 查询的遍历顺序由原型布局决定，
/// 不是编号序，直接使用会让同一次计算在不同进程上得到不同的哈希。
pub fn fired_now(world: &mut World) -> Vec<u64> {
    let time = world.resource::<crate::resources::BrainClock>().time;
    let mut query = world.query::<(&crate::components::NeuronId, &Activity)>();
    let mut ids: Vec<u64> = query
        .iter(world)
        .filter(|(_, activity)| {
            activity
                .last_spike()
                .is_some_and(|fired| fired.to_bits() == time.to_bits())
        })
        .map(|(id, _)| id.0)
        .collect();
    ids.sort_unstable();
    ids
}
