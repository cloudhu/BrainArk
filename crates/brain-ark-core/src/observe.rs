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
