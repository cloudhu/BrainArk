//! 端到端行为测试：发放、不应期、STDP、面孔选择性与损伤效应。

use bevy_app::App;
use brain_ark_core::{
    Activity, BrainClock, BrainConfig, BrainHandles, BrainPlugin, BrainSchedule, CorticalArea,
    FacePatchId, Feature, Membrane, Modality, Neuron, PendingSpike, Plasticity, PlasticityRule,
    Region, SpikeQueue, Stimulus, StimulusQueue, Synapse, Synapses, Transmitter, build_brain,
    lesion_region, observe,
};

fn face_stimulus() -> Stimulus {
    Stimulus::new(
        Modality::Vision,
        &[
            Feature::EyePair,
            Feature::Nose,
            Feature::Mouth,
            Feature::Contour,
        ],
    )
}

fn object_stimulus() -> Stimulus {
    Stimulus::new(Modality::Vision, &[Feature::Edge, Feature::Orientation])
}

fn run_case(
    stimulus: Option<Stimulus>,
    lesion: Option<FacePatchId>,
    ticks: u64,
) -> (App, BrainHandles) {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    let config = BrainConfig {
        seed: 42,
        ..BrainConfig::default()
    };
    let handles = build_brain(app.world_mut(), &config);

    if let Some(id) = lesion {
        lesion_region(
            app.world_mut(),
            |region| matches!(region, Region::FacePatch(actual) if *actual == id),
        );
    }

    for tick in 0..ticks {
        if tick % 10 == 0
            && let Some(sample) = stimulus.as_ref()
        {
            app.world_mut()
                .resource_mut::<StimulusQueue>()
                .pending
                .push(sample.clone());
        }
        app.world_mut().run_schedule(BrainSchedule);
    }
    (app, handles)
}

#[test]
fn membrane_fires_when_threshold_crossed() {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    let entity = app
        .world_mut()
        .spawn((
            Neuron,
            Membrane::new(-70.0, -55.0),
            Activity::default(),
            Synapses::default(),
        ))
        .id();
    app.world_mut()
        .get_mut::<Membrane>(entity)
        .unwrap()
        .potential = -50.0;

    app.world_mut().run_schedule(BrainSchedule);

    let activity = app.world().get::<Activity>(entity).unwrap();
    assert_eq!(activity.spike_count, 1);
}

#[test]
fn refractory_period_blocks_immediate_refire() {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);
    let entity = app
        .world_mut()
        .spawn((
            Neuron,
            Membrane::new(-70.0, -55.0),
            Activity::default(),
            Synapses::default(),
        ))
        .id();

    for _ in 0..4 {
        let time = app.world().resource::<BrainClock>().time;
        app.world_mut()
            .resource_mut::<SpikeQueue>()
            .pending
            .push(PendingSpike {
                target: entity,
                charge: 30.0,
                arrive_at: time,
            });
        app.world_mut().run_schedule(BrainSchedule);
    }

    let activity = app.world().get::<Activity>(entity).unwrap();
    assert_eq!(activity.spike_count, 1);
}

#[test]
fn stdp_potentiates_pre_before_post() {
    let mut app = App::new();
    app.add_plugins(BrainPlugin);

    let post = app
        .world_mut()
        .spawn((
            Neuron,
            Activity {
                recent_spikes: vec![0.02],
                trace: 0.0,
                spike_count: 1,
                first_spike_time: Some(0.02),
            },
        ))
        .id();
    let pre = app
        .world_mut()
        .spawn((
            Neuron,
            Activity {
                recent_spikes: vec![0.01],
                trace: 0.0,
                spike_count: 1,
                first_spike_time: Some(0.01),
            },
            Synapses {
                outgoing: vec![Synapse::new(post, 0.5, 0.001, Transmitter::Glutamate)],
            },
            Plasticity {
                rule: PlasticityRule::Stdp,
                eligibility: 1.0,
                last_spike_time: 0.01,
            },
        ))
        .id();

    app.world_mut().run_schedule(BrainSchedule);

    let weight = app.world().get::<Synapses>(pre).unwrap().outgoing[0].weight;
    assert!(weight > 0.5, "expected potentiation, got {weight}");
}

#[test]
fn face_patches_are_selective_to_faces() {
    let (mut face_app, _) = run_case(Some(face_stimulus()), None, 300);
    let (mut object_app, _) = run_case(Some(object_stimulus()), None, 300);

    let face_mf = observe::region_trace(face_app.world_mut(), Region::FacePatch(FacePatchId::Mf));
    let object_mf =
        observe::region_trace(object_app.world_mut(), Region::FacePatch(FacePatchId::Mf));
    assert!(face_mf > 0.01, "face stimulus drove nothing: {face_mf}");
    assert!(
        object_mf < face_mf * 0.5,
        "face={face_mf}, object={object_mf}"
    );
}

#[test]
fn face_hierarchy_fires_back_to_front() {
    let (mut app, handles) = run_case(Some(face_stimulus()), None, 40);

    let times: Vec<f32> = [
        FacePatchId::Pl,
        FacePatchId::Ml,
        FacePatchId::Mf,
        FacePatchId::Al,
        FacePatchId::Am,
    ]
    .iter()
    .map(|id| {
        let entities = &handles.face_patches[id];
        observe::first_spike(app.world_mut(), entities).unwrap_or(f32::MAX)
    })
    .collect();

    for pair in times.windows(2) {
        assert!(pair[0] <= pair[1], "hierarchy order violated: {times:?}");
    }
    assert!(times[0] < f32::MAX, "PL never fired: {times:?}");
}

#[test]
fn lesioning_mf_reduces_am_response() {
    let (mut intact, _) = run_case(Some(face_stimulus()), None, 300);
    let (mut lesioned, _) = run_case(Some(face_stimulus()), Some(FacePatchId::Mf), 300);

    let intact_am = observe::region_trace(intact.world_mut(), Region::FacePatch(FacePatchId::Am));
    let lesioned_am =
        observe::region_trace(lesioned.world_mut(), Region::FacePatch(FacePatchId::Am));
    assert!(intact_am > 0.005, "intact AM never responded: {intact_am}");
    assert!(
        lesioned_am < intact_am * 0.5,
        "intact={intact_am}, lesioned={lesioned_am}"
    );
}

#[test]
fn brainstem_pacemaker_produces_rhythm() {
    let (mut app, _) = run_case(None, None, 150);
    let count = observe::region_spike_count(app.world_mut(), Region::Brainstem);
    assert!(count > 0, "pacemaker never fired");
}

fn face_stimulus_with(intensity: f32) -> Stimulus {
    let mut stimulus = face_stimulus();
    stimulus.intensity = intensity;
    stimulus
}

#[test]
fn firing_rate_scales_with_stimulus_intensity() {
    let counts: Vec<u64> = [0.3_f32, 0.6, 1.0]
        .iter()
        .map(|intensity| {
            let (mut app, _) = run_case(Some(face_stimulus_with(*intensity)), None, 300);
            observe::region_spike_count(app.world_mut(), Region::Cortex(CorticalArea::V1))
        })
        .collect();

    assert!(counts[0] > 0, "最低强度不应完全没有反应: {counts:?}");
    assert!(
        counts[0] < counts[1] && counts[1] < counts[2],
        "强度未转化为连续的发放率: {counts:?}"
    );
}

#[test]
fn stdp_weights_do_not_saturate() {
    let (app, handles) = run_case(Some(face_stimulus()), None, 400);
    let mut weights = Vec::new();
    for entity in &handles.face_patches[&FacePatchId::Pl] {
        if let Some(synapses) = app.world().get::<Synapses>(*entity) {
            weights.extend(synapses.outgoing.iter().map(|synapse| synapse.weight));
        }
    }

    assert!(!weights.is_empty(), "PL 没有出站突触");
    let max = weights.iter().copied().fold(f32::MIN, f32::max);
    let min = weights.iter().copied().fold(f32::MAX, f32::min);
    assert!(max < 1.99, "权重顶到硬上界: max={max}");
    assert!(
        max - min > 0.2,
        "权重塌缩为单一值: min={min}, max={max}, n={}",
        weights.len()
    );
}
