# Brain Ark

[中文](README.md) | [English](README.en.md)

A biologically grounded, observable, reproducible and scalable brain, built with Rust and Bevy ECS.

This is not another larger neural network. It is the opposite bet: first ask *which biological
structure produces this capability*, then build that structure as a model you can run, measure
and falsify.

---

## 1. Goals

### The problem

Modern machine learning scales networks to hundreds of billions of parameters while being unable
to say which physiological process any single computation corresponds to. This project starts from
the other end: **if every component maps to an identifiable anatomical structure, then its failure
modes should also be explainable.**

Concretely, it builds the pathway from thalamus → V1 → V2 → face patches → amygdala as a
fixed-step spiking network, so that "see a face and recognise who it is" can be taken apart,
observed and lesioned one step at a time.

### Three design commitments

| Commitment | What it means | What we refuse to do |
|---|---|---|
| **Mechanism over fitting** | Every component maps to an identifiable structure: PV/SST interneurons, thalamic relay cells, face patches. Parameters carry physiological units and can be argued about | Stack layers, tune learning rates, report accuracy |
| **Reproducibility over speed** | Same seed + same scale → bit-identical results. The distributed mode runs strict lockstep and accepts being slower | Async parallelism, tolerating float drift |
| **Capacity must become representation** | The only valid reason to add neurons is that they differentiate into distinct response patterns; otherwise they are just more expensive copies | Only measuring parameter count |

The third commitment is a hard constraint, and it is where this project is most likely to fail.
Measured: with 76,062 neurons and only 16 thalamic relay cells, all 3,002 V1 cells produced
**2 distinct** firing patterns — they had degenerated into copies of a single cell. Widening the
relay population to 16,000 raised that to **40 patterns** at the same total scale.
**Scale alone produces no capability. Division of labour does.**

### What this project is not

- Not a general-purpose agent, not chasing benchmark scores
- Not a product, not wrapping commercial APIs
- Not using "brain-inspired" as a narrative selling point — every claim needs a reproducible experiment

### Current capabilities

| Capability | Status |
|---|---|
| Visual identity (faces) | Thalamus → Pl → Ml → Mf → Al → Am, plus a weak V1 → Pl projection |
| Voice identity (speakers) | Thalamus → A1 → A2 → Wernicke |
| Language semantics (near-synonyms) | Thalamus → Wernicke → Broca, features are embedding dimensions |
| STDP learning, multi-epoch training | Learning curves, observable weight redistribution |
| Multi-process distribution on one host | Coordinator + N shards, strict lockstep, bit-identical |
| Capacity scaling | 138 neurons by default, up to the ~90k range |
| Model inspector | Per-tick scheduling cost, entity table, component snapshots |
| Dataset library | Local upload and indexing for train/test sets |
| Compute ledger | Account signatures, work receipts, block hash chain, optimistic sampling; **no consensus or networking** |
| Metering seam | Shards hash their own spike stream, the coordinator re-checks every shard, each signs a per-share receipt that can be aggregated |

---

## 2. Architecture

### Crates

| Crate | Responsibility | Depends on |
|---|---|---|
| `brain-ark-core` | Simulation kernel: components, systems, network construction, observation. No UI, no networking | — |
| `brain-ark-net` | Inter-process layer: coordinator, shard, protocol, spike serialisation, result hash | core, chain |
| `brain-ark-chain` | Compute ledger: accounts and signatures, work receipts, blocks and sampling-based verification | — |
| `brain-ark-cli` | Headless experiment runner: inject stimuli, advance the simulation, export raster CSVs, sign and aggregate receipts | core, net, chain |
| `brain-ark-viz` | Bevy + egui desktop UI and the decision logic for the three modalities | core |

Dependencies are strictly one-directional: the kernel knows nothing about networking, and
nothing about the ledger. `chain` deliberately does not depend on `core` — the metering layer
is the only seam, translating one simulation run into one verifiable receipt, so the ledger
stays independently testable. `net` in turn depends on `chain` for the definition of the result
hash: one concept, one implementation — two copies is the shortest path to "the signature does not
match" as a ghost failure. `viz` and `net` do not depend on each other; both are usable
standalone, which is deliberate, because they serve two different kinds of experiment.

### What happens in one tick

There is no event loop, only a fixed step (default `dt = 1 ms`). Eight systems run in order:

```
tick_clock          advance the simulation clock
  ↓
sense_stimuli       write stimuli into sensory neurons' Drive, matched by modality and tuning
  ↓
region_dynamics     brainstem pacemaking, region-level slow variables, clearance of modulators
  ↓
deliver_spikes      deliver spikes to target membranes according to axonal delay
  ↓
integrate_and_fire  leak, integrate, threshold, refractory period, emit
  ↓
apply_plasticity    STDP / Hebbian weight update with multiplicative soft bounds
  ↓
homeostasis         adjust resting potential according to deviation of the activity trace
  ↓
update_traces       update the BOLD proxy trace
```

The order is not arbitrary: `deliver_spikes` must precede `integrate_and_fire`, and
`apply_plasticity` must see the current tick's spikes. In distributed mode the barrier sits
**between** `integrate_and_fire` and `apply_plasticity` — otherwise cross-shard STDP reads the
remote side one tick late and the weight trajectory diverges from the single-process run.

### Neuron identity and partitioning

A `NeuronId` is composed from a region slot plus an index within that region, and stays stable
across processes. **The slot mapping must never be reordered** once released: the numbering is
part of the topology, and changing it desynchronises every previous experiment from its on-disk
records. New regions may only be appended.

One `Entity` is one neuron. Its physiological state lives in components:

| Component | Contents |
|---|---|
| `Membrane` | Potential, resting value, threshold, time constant, refractory period |
| `Synapses` | Outgoing synapses: target, weight, delay, transmitter |
| `FeatureTuning` | Tuned feature and individual gain |
| `Activity` | Firing history, cumulative count, BOLD trace |
| `Kind` | Excitatory / inhibitory / modulatory; inhibitory splits into PV and SST |

### What is actually wired

Only part of the circuitry is connected. This table lists the projections that genuinely exist in
the code, so that "the enum has it" is never mistaken for "the brain has it":

| Pathway | Actual wiring | Status |
|---|---|---|
| Early visual | Thalamus → V1; V1 → V2 | Wired |
| Face pathway | Thalamus → Pl → Ml → Mf → Al → Am (same-feature chain) | Wired |
| Visual to face | V1 → Pl (weak projection, weight 0.15) | Wired |
| Auditory | Thalamus → A1 → A2 → Wernicke | Wired |
| Language | Thalamus → Wernicke → Broca | Wired |
| Late visual | V2 → V4 → IT → Readout | **Not wired**, all four regions have 0 neurons |
| Motor output | Motor → effector | **Not wired**, Motor has 0 neurons |

Two things are worth noting. The thalamus projects to Pl directly rather than through V1 — the face
patches have a parallel fast pathway, and V1 → Pl is only a weak projection. And Pl → Am is a
same-feature chain throughout: each stage relays rather than combines features, which is the direct
reason the amygdala shows only 2 activity patterns under every configuration tested.

### Distribution

The goal is not to make one machine faster, but to let several machines form a **larger** brain.

- Protocol v2 compares a configuration fingerprint during the handshake (scale, seed, fan-in,
  sensory width). A mismatched shard is rejected outright — otherwise it would silently run the
  entire simulation on a different topology, and the results would differ only "a little",
  which is nearly impossible to notice.
- One barrier per tick, strict lockstep. All spikes are sequenced by the coordinator so that
  delivery order matches the single-process run.
- Locally produced spikes are not sent upstream. They stay in a local buffer and are merged with
  the coordinator's reply, sorted by `(pre_entity, index)`. This is equivalent to sending
  everything upstream and having it all delivered back — two subsets of the same key set sort
  identically — but removes a full round trip.

**This must be stated plainly: distribution does not make each tick faster.** There is at least
one round trip per tick, so with few neurons it is always slower than a single process
(measured: 2 shards at 0.60 ms/tick vs 0.41 standalone). The payoff only appears at scales a
single process cannot hold, and by then the bottleneck moves from compute to cross-shard spike
volume — which is why partitions should follow anatomical regions, keeping cross-shard
projections sparse.

### Scale and capacity

Four knobs, which constrain each other:

| Flag | Effect | Caveat |
|---|---|---|
| `--scale K` | Multiply every region by K | Fully connected, synapse count grows as K²; must be paired with fan-in |
| `--sensory K` | Relay cells per sensory channel | `1` is the ablation: widen the cortex but not the entrance |
| `--fanin K` | Incoming synapse cap per neuron | **The primary knob.** Sets how many upstream cells each cell reads; keeps drive strength independent of scale |
| `--fanout K` | Outgoing synapse cap per neuron | Ignored when fan-in is also given |

`fanin` is an inverted U, not a monotone win: too small and drive is insufficient and firing is
sparse; too large and everything saturates into synchrony. At `scale=100` the sweet spot is 6–12.

---

## 3. Contributing

### Requirements

- Rust **1.98.1** (`rust-toolchain.toml` switches automatically; no manual install needed)
- edition 2024, `unsafe_code = "forbid"` enforced across the workspace
- Primary target is Windows x86_64; `core` / `net` / `cli` are cross-platform.
  `viz` needs Bevy's system libraries (on Linux: `libasound2-dev`, `libudev-dev`)

### Build and run

```bash
cargo build --release

# Desktop UI (equivalent to double-clicking start.bat on Windows)
cargo run -p brain-ark-viz --release

# Jump straight to the model inspector. The first screen comes from an environment
# variable; this is exactly what `start.bat --model` does.
BRAIN_ARK_START=inspector cargo run -p brain-ark-viz --release

# Headless: 300 ticks of face stimulation, export the raster (parent dirs are created)
cargo run -p brain-ark-cli --release -- --ticks 300 --stimulus face --out output/raster.csv

# Capacity experiment: ~90k neurons, fan-in 8, entrance widened with scale
cargo run -p brain-ark-cli --release -- --ticks 50 --stimulus face --scale 1000 --fanin 8

# Distributed: start the coordinator, then each shard (dist.bat opens the windows on Windows)
cargo run -p brain-ark-cli --release -- coordinator --listen 127.0.0.1:7100 --shards 2 --ticks 300
cargo run -p brain-ark-cli --release -- shard --connect 127.0.0.1:7100 --index 0 --shards 2 --ticks 300
cargo run -p brain-ark-cli --release -- shard --connect 127.0.0.1:7100 --index 1 --shards 2 --ticks 300

# Sign work receipts: each shard signs with its own key under the given directory
BRAIN_ARK_ACCOUNT=output/wallets cargo run -p brain-ark-cli --release -- shard \
    --connect 127.0.0.1:7100 --index 0 --shards 2 --ticks 300

# Aggregate the per-shard receipts (verify each, then check config, interval and share index)
cargo run -p brain-ark-cli --release -- receipts output/shard-0.receipt output/shard-1.receipt
```
```

### The three gates every change must pass

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace          # 158 tests at present
```

CI is not wired up yet; all three are the contributor's responsibility locally.
"It passes on my machine" is not accepted — if the environment differs, fix the environment.

### Code conventions

1. **Comments explain *why*, not *what*.** `// increment the counter` has no value.
   `// Relay gain variation must exceed ±30%, otherwise 600 relay cells respond almost identically
   to the same stimulus and downstream "combination" degrades into "summation"` does.
2. **Every numerical change comes with a measurement.** Changing a threshold, weight or time
   constant requires a before/after comparison in the commit message. Tuning without a control
   is not accepted.
3. **Every new switch comes with an ablation.** When you add a mechanism, also provide the path
   that turns it off and the result of turning it off. `--sensory 1` exists for the control, not
   for convenience.
4. **Bit-identical results are a hard requirement.** After touching the kernel, run `end_to_end`:
   spike counts, delivery counts and rasters must match exactly between the single-process and
   sharded runs.
5. **Two implementations cross-check each other.** `region_size` and `build_brain` deliberately
   do not share code; tests keep them aligned. Shared code would propagate a single arithmetic
   mistake consistently, and consistently wrong is worse than visibly wrong.

### Commits and pull requests

Commit messages follow `type(scope): summary`, with type one of
`feat` / `fix` / `perf` / `refactor` / `docs` / `test` / `chore`.

One commit does one thing. If a change spans several features, split it into commits that each
compile independently rather than merging it into one giant commit — six months later a giant
commit is indistinguishable from no commit at all.

A pull request should answer three questions: **what changed, why this way, and how it was
verified.** The third matters most.

### Good first contributions

- Add a region: `V4`, `It` and `Motor` are defined in `CorticalArea` but have zero neurons;
  the network construction code already has patterns to follow
- Add an observation: `observe` lacks cross-region synchrony and oscillation power spectra —
  both are self-contained and do not touch the kernel
- Improve documentation: the network construction section of `crates/brain-ark-core/src/brain.rs`
  would benefit from pathway diagrams

---

## 4. Roadmap

### Up next

In dependency order; each item depends on the result of the one before.

| # | Task | Acceptance criterion |
|---|---|---|
| 1 | **Add an NMDA slow component to synapses** | After removing the stimulus at tick 20, V1 activity persists past tick 100; with `nmda=0` old trajectories stay bit-identical |
| 2 | **Cortical lamination and a thalamo-cortical loop** | With L6 feedback disabled, the response to repeated stimuli no longer adapts |
| 3 | **Add V4 / IT / Readout** | Lesioning IT sharply degrades Readout discrimination (proving the capability comes from that layer) |
| 4 | **Close the sensorimotor loop** | A measurable causal link between network output and the next frame's input |

**Why this order.** What the model lacks is not neuron count but five computational primitives:
coincidence detection, compartmental computation, predictive circuitry, credit assignment, and
active sampling. The first two each add one primitive at a small blast radius. The latter two are
large and only meaningful once there is internal state worth regulating.

Beyond that lie larger questions: turning neuromodulation from four global scalars into spatially
distributed diffuse projections, structural plasticity (spine growth and pruning), and
multi-region oscillations with phase coupling.

**A parallel track: the compute ledger.** Design in
[`docs/design/token-economy.md`](docs/design/token-economy.md). Accounts, work receipts, the
ledger and sampling-based verification are implemented and tested (59 cases), and a finished
distributed run now produces per-share signed receipts that the coordinator re-checks shard by
shard. But **consensus and networking are not** — that part only becomes meaningful once there is a real multi-party
deployment. The document also states the feasibility split of the three requirements: metering
compute is doable, "the superbrain creates wealth and buys tokens back" is an economic
assumption, and sharing one tick clock across the public internet is physically impossible.

### Known limitations

Listed honestly, so that newcomers do not treat them as bugs and hit the same wall repeatedly:

| Limitation | Current state | Consequence |
|---|---|---|
| Only 138 neurons by default | Scalable to ~90k | Non-trivial behaviour requires raising `--scale` |
| `V4` / `IT` / `Readout` / `Motor` have 0 neurons | The enums exist | The face pathway stops at the amygdala; "recognition" just reads 4 channel intensities |
| Point neurons, no dendrites | `integrate_and_fire` holds a single scalar potential | No compartmental nonlinearity, no credit assignment |
| No NMDA voltage gating | Instantaneous charge injection only | No coincidence detection, no activity that outlasts the stimulus |
| `CorticalLayer` is a label, not a structure | Every cortical cell is tagged L4 | No feedforward/feedback distinction, hence no predictive-error circuit |
| Neuromodulation is 4 global scalars | `serotonin` participates in no computation | Cannot gate "should this synapse learn right now" |
| `eligibility` is a constant 1.0 | Field present, mechanism empty | Three-factor plasticity is not in effect |
| Distribution is slower than standalone | 2 shards 0.60 vs 0.41 ms/tick | Gains only at scales a single process cannot hold |
| Ledger has no consensus or networking | Single writer, receipts submitted offline | Single-host or intranet pilots only; not ready for multi-party deployment |
| A receipt is not proof of work | It only proves the address signed a result | Under-reported shares are caught only by sampled re-execution; without it a receipt is an IOU |

### Version

Currently `0.1.0`, unreleased. APIs will change — with one exception: the `NeuronId` slot mapping,
which is fixed once published.

---

## License

Dual-licensed under `MIT OR Apache-2.0`, at your option. See [LICENSE](LICENSE) and
[LICENSE-APACHE](LICENSE-APACHE).
