//! 无头实验运行器：注入刺激、推进仿真、输出指标与脉冲栅格 CSV。

use std::{env, fs, path::PathBuf};

use bevy_app::App;
use bevy_ecs::prelude::*;
use brain_ark_core::{
    BrainClock, BrainConfig, BrainPlugin, BrainSchedule, FacePatchId, Feature, Metrics, Modality,
    Region, Stimulus, StimulusQueue, build_brain, lesion_region, observe,
};

#[derive(Debug, Clone)]
struct Args {
    ticks: u64,
    stimulus: StimulusKind,
    interval: u64,
    lesion: Option<FacePatchId>,
    seed: u64,
    out: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StimulusKind {
    Face,
    Object,
    None,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            ticks: 200,
            stimulus: StimulusKind::Face,
            interval: 10,
            lesion: None,
            seed: 42,
            out: PathBuf::from("output/raster.csv"),
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut iter = env::args().skip(1);
    while let Some(flag) = iter.next() {
        let value = iter.next().ok_or_else(|| format!("{flag} 缺少参数值"))?;
        match flag.as_str() {
            "--ticks" => {
                args.ticks = value
                    .parse()
                    .map_err(|_| "ticks 必须是正整数".to_string())?;
            }
            "--interval" => {
                args.interval = value
                    .parse()
                    .map_err(|_| "interval 必须是正整数".to_string())?;
            }
            "--seed" => {
                args.seed = value.parse().map_err(|_| "seed 必须是整数".to_string())?;
            }
            "--stimulus" => {
                args.stimulus = match value.as_str() {
                    "face" => StimulusKind::Face,
                    "object" => StimulusKind::Object,
                    "none" => StimulusKind::None,
                    other => return Err(format!("未知刺激类型: {other}")),
                };
            }
            "--lesion" => {
                args.lesion = Some(
                    FacePatchId::parse(&value).ok_or_else(|| format!("未知面孔斑块: {value}"))?,
                );
            }
            "--out" => args.out = PathBuf::from(value),
            other => return Err(format!("未知参数: {other}")),
        }
    }
    if args.interval == 0 {
        return Err("interval 必须大于 0".to_string());
    }
    Ok(args)
}

fn stimulus_for(kind: StimulusKind) -> Option<Stimulus> {
    match kind {
        StimulusKind::Face => Some(Stimulus::new(
            Modality::Vision,
            &[
                Feature::EyePair,
                Feature::Nose,
                Feature::Mouth,
                Feature::Contour,
            ],
        )),
        StimulusKind::Object => Some(Stimulus::new(
            Modality::Vision,
            &[Feature::Edge, Feature::Orientation],
        )),
        StimulusKind::None => None,
    }
}

fn write_raster(path: &PathBuf, rows: &[(Entity, Vec<f32>)]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let mut content = String::from("entity,spike_times\n");
    for (entity, times) in rows {
        let encoded = times
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(";");
        let line = format!("{},{encoded}\n", entity.to_bits());
        content.push_str(&line);
    }
    fs::write(path, content).map_err(|error| error.to_string())
}

fn main() -> Result<(), String> {
    let args = parse_args()?;
    let mut app = App::new();
    app.add_plugins(BrainPlugin);

    let config = BrainConfig {
        seed: args.seed,
        ..BrainConfig::default()
    };
    let _handles = build_brain(app.world_mut(), &config);

    if let Some(id) = args.lesion {
        let count = lesion_region(
            app.world_mut(),
            |region| matches!(region, Region::FacePatch(actual) if *actual == id),
        );
        println!("lesion={} destroyed={}", id.label(), count);
    }

    let stimulus = stimulus_for(args.stimulus);
    for tick in 0..args.ticks {
        if tick % args.interval == 0
            && let Some(sample) = stimulus.as_ref()
        {
            app.world_mut()
                .resource_mut::<StimulusQueue>()
                .pending
                .push(sample.clone());
        }
        app.world_mut().run_schedule(BrainSchedule);
    }

    let (tick, time, total_spikes, delivered) = {
        let clock = app.world().resource::<BrainClock>();
        let metrics = app.world().resource::<Metrics>();
        (
            clock.tick,
            clock.time,
            metrics.total_spikes,
            metrics.delivered,
        )
    };
    let raster = observe::spike_raster(app.world_mut());
    let v1 = observe::region_trace(
        app.world_mut(),
        Region::Cortex(brain_ark_core::CorticalArea::V1),
    );
    let mf = observe::region_trace(app.world_mut(), Region::FacePatch(FacePatchId::Mf));
    let am = observe::region_trace(app.world_mut(), Region::FacePatch(FacePatchId::Am));

    println!(
        "ticks={} time={:.3}s spikes={} delivered={} raster_rows={}",
        tick,
        time,
        total_spikes,
        delivered,
        raster.len()
    );
    println!("trace_v1={v1:.4} trace_mf={mf:.4} trace_am={am:.4}");

    write_raster(&args.out, &raster)?;
    println!("raster_written={}", args.out.display());
    Ok(())
}
