# Gravity Engine

A real-time N-body simulator and renderer in Rust ([wgpu](https://wgpu.rs) + [egui](https://github.com/emilk/egui)).
It's the interactive successor to `gravity-engine-stale` (Python/numpy + Plotly). The physics runs
while you watch, and you can edit any body or parameter live.

```bash
cargo run --release                          # galaxy collision, 16k bodies, GPU
cargo run --release -- --preset pythagorean  # see `--help` for every preset name
cargo run --release -- --preset plummer -n 65536 --seed 3
cargo run --release -- --preset galaxies -n 1048576      # a million bodies, Barnes–Hut
cargo run --release -- --preset pythagorean --chaos 200  # 200 perturbed copies
cargo run --release -- --bench               # headless throughput of both backends
cargo run --release --example snapshot -- galaxies 150 out.png   # off-screen render to PNG
cargo test --release
```

## Two backends, one interface

| | CPU · f64 | GPU · f32 |
|---|---|---|
| forces | direct summation, rayon-parallel | Barnes–Hut tree, or tiled direct summation (256-body shared-memory tiles) |
| integrators | symplectic Euler, leapfrog KDK, Yoshida-4, RK4 | leapfrog KDK, Yoshida-4 (3 leapfrog sub-steps) |
| best for | few bodies and long, precise runs (Solar System, figure-eight) | clusters and galaxies (10³–10⁶ bodies) |
| state seen by the UI | exact, every frame | asynchronous read-backs (configurable rate) |

You can switch backends at any time from the UI, and the state carries over. Measured on an Apple M2:

| | N | interactions/s |
|---|---|---|
| old numpy engine | 256 – 4 096 | ~4 × 10⁷ |
| CPU f64 | 1 024 – 4 096 | 2.0 – 2.5 × 10⁹ |
| GPU f32 | 16 384 – 262 144 | 3.3 × 10¹⁰ |

## Barnes–Hut on the GPU

Many-body presets of 8 000 bodies or more use a tree code that runs entirely on the GPU; "forces"
in the Integration panel switches between it and the exact direct sum.

- Bodies are sorted along a Hilbert curve (48-bit keys, radix sort) every 8 force passes. An
  implicit binary tree over that order (leaves of 8 bodies) is refitted at every force pass.
- Each group of 64 neighbouring bodies walks the tree once and shares one interaction list:
  distant cells as monopole + quadrupole, nearby leaves body by body.
- θ sets the accuracy (smaller is more accurate and slower; default 0.6). At N = 131 072 the
  median force error is 0.04 % (Plummer) and 0.02 % (galaxies) at θ = 0.5, and 0.14 % and
  0.06 % at θ = 0.7.
- The tree conserves energy less well than the direct sum: over 4 time units of the 32k galaxy
  collision, the drift was 8 × 10⁻⁵ for the direct sum, up to 3 × 10⁻⁴ at θ = 0.5 and up to
  1.4 × 10⁻³ at θ = 0.7.

Speed on an Apple M2, galaxy collision, leapfrog:

| N | tree, in the app loop (θ = 0.6, 16 ms budget, 60 fps) | direct sum, unthrottled |
|---|---|---|
| 65 536 | – | 5.7 steps/s |
| 262 144 | 30 steps/s | 0.5 steps/s |
| 1 048 576 | 7 steps/s | – |

`cargo run --release --example tree_bench -- error|speed <preset> <sizes…>` measures both
accuracy and speed. The direct GPU solver skips massless bodies as sources, so test particles
(ring particles, asteroids) cost only N × the number of massive bodies.

## Chaos view

For systems of up to 16 bodies on the CPU backend, "run perturbed copies" runs 8–1000 copies
next to the original, each with its last body moved by a tiny amount (10⁻¹² to 10⁻¹ of the
system's size). A regular system keeps them together; a chaotic one fans them out. The
Divergence plot shows log₁₀ of the distance to the original, and its slope gives an estimate of
the largest Lyapunov exponent λ. The copies replay the original's exact sequence of time steps,
so integration errors largely cancel and the plot shows the perturbation.

## Presets

| group | presets | notes |
|---|---|---|
| Few bodies | figure-eight, figure-eight-perturbed, figure-eight-unequal, figure-eight-intruder, pythagorean | The figure-eight variants have a knob (velocity scale, mass of C, intruder mass) that pushes the orbit out of equilibrium. |
| Periodic three-body orbits | butterfly-i, moth-i, yin-yang-ia, goggles, dragonfly, bumblebee | Šuvakov & Dmitrašinović (2013). Unstable: they keep their shape for a few periods, then break up. The knob perturbs one velocity. |
| Planetary | solar | J2000 elements, AU / yr / M☉. |
| | saturn | Massless ring particles (C to F ring) and six moons. The moons are 300× too heavy by default (knob), so that their effect shows sooner. |
| | trojans | Asteroids around Jupiter's L4 and L5, in a view that turns with Jupiter (on a circular orbit here). Switch trails on (T) to see the tadpole orbits of eight of them. |
| | kozai-lidov | A planet and a tilted companion star; the Orbit plot shows e and i trading places. The knob is the tilt. |
| Many bodies | plummer, galaxies, collapse | Scalable N (GPU above 1 024 bodies). |
| | galaxy-flyby | A fast, unbound encounter that both disks survive. The knob is the closest approach. |
| | galaxies-tilted | The galaxies collision with an adjustable angle between the disks (90° by default). |
| | galaxy-trio | Three galaxies that all collide at the centre at once. The knob is their sideways speed, as a fraction of the circular speed: lower is more head-on. |
| | halo-galaxy | Disk, bulge and live dark matter halo, close to equilibrium. The knob is halo mass / disk mass; at 0 the disk is unstable. |

The few-body presets use an **adaptive time step** (CPU backend, up to 1 024 bodies). Each
step is η × the shortest pair time-scale, either free-fall √(r³/GM) or crossing r/|Δv|,
capped at dt. With η = 0.01, energy is conserved to about 10⁻⁶ through the Pythagorean close
encounters, where steps shrink to about 10⁻⁸. All few-body presets play at a
**constant simulated speed** (time units per real second). Close encounters cost many
small steps within a frame, at most about 1 ms for these systems, but never slow the
playback. Trails stay smooth even when an encounter fits in one frame: for systems of up to
16 bodies, the CPU backend also records trail points between frames, whenever a body has
turned by more than 3° and moved more than about a pixel at the current zoom. On the
Pythagorean problem this keeps the drawn trail within about 1 px of the true path, against
about 11 px when sampling once per frame.
`tests/physics.rs` checks that every periodic orbit closes after one period and that the
Pythagorean problem ejects its lightest body.

## How live updates stay cheap

- **The GPU state never leaves the GPU.** The compute shaders integrate `pos`/`vel` storage
  buffers in place, and the renderer draws straight from the same buffers (vertex pulling), so a
  frame copies nothing back to the CPU.
- **Edits are tiny GPU commands.** Changing a mass, setting a position or velocity, applying a
  kick, or removing or adding a body queues a 32-byte op. A compute pass applies the ops at the
  start of the next submission. Kicks are relative, so they act on the exact current velocity
  without a read-back. Adding bodies past capacity grows the buffers with a GPU-side copy.
- **Style edits** (colour, radius) are 16-byte partial buffer writes.
- **The UI reads the state asynchronously.** Read-backs are throttled and non-blocking, and any
  read-back requested before an edit is discarded, so the inspector never jumps back to stale values.
- **Following a body is resolved in the shader** from the live buffer, so the camera never
  jitters, even when the CPU copy lags.
- **The energy baseline resets on every deliberate change** (mass, kick, G, ε…), so the drift
  plot always measures integration error, never your edits. This matches the old engine's
  energy epochs.

## The app can't freeze

All physics runs under a per-frame time budget ("physics budget / frame", 16 ms by default).
The GPU queue is shared with the UI, so this is what keeps the window responsive:

- Each step is split into a cheap kick-drift pass and an O(N²) force pass. The force pass is
  cut into chunks sized from the throughput each backend measures. The GPU's own timestamp
  queries time each physics pass; without them, the estimate is adjusted from whether the GPU
  kept up. Steps that don't fit the budget run on later frames; a single step
  bigger than the budget (e.g. direct summation at N = 262 144, about 2 s per step) is spread over many frames.
  The CPU splits chunks by target body; the GPU splits by source body, so every chunk still
  keeps the whole GPU busy and sliced steps run at full speed.
- "max steps / frame" is only an upper bound, so 5 000 steps/frame on a large system can't stall a frame.
- No new GPU steps are queued while two submissions are still running.
- RK4 can't be split (its stages need whole force passes), so it is limited to 2 048 bodies.
- Trail buffers are capped at 4 M samples (64 MiB), whatever the length and traced-bodies settings.
- Sliced and whole steps give the same result (tested to 1e-12 on the CPU, f32 round-off on the GPU).

`cargo run --release --example budget_probe -- [preset] [bodies] [budget ms]` runs the app's
frame loop and reports steps/s and frame times. State refreshes keep arriving while a step is
spread over several frames: the copy is taken at the last complete step inside the submission.
At a million bodies each refresh still costs one frame about 20–35 ms of CPU time.

Measured in `tests/physics.rs` with 800 steps requested per frame: the worst frame was
about 17 ms for N = 8 192 on the CPU and about 6 ms for N = 131 072 on the GPU.

## UI

The interface uses the macOS system fonts (SF Pro and SF Mono, with Apple Symbols for symbols
such as ⇄ and ☉) at macOS sizes, and falls back to egui's fonts on other systems. Glyphs
missing from all of these come from eframe's system font fallback (`system_fonts` feature).
The playback icons are drawn as vectors: on macOS, ⏸ and ⏭ exist only as colour emoji.
`tests/glyphs.rs` checks that every symbol in the UI has a monochrome glyph, and
`cargo run --release --example ui_preview -- out.png` renders a strip of the UI to a PNG.



- **Left:** scenario (preset, N or knob, seed), backend, integration (dt with time reversal,
  adaptive step and η, pacing by steps/frame or simulated time/second, G,
  softening, integrator, max steps per frame, physics time budget), view (size,
  brightness, glow, exposure, colour by speed, grid, trails with length and frame).
- **Right:** body list (virtualised, filterable) and the inspector: name, mass, position,
  velocity, radius, colour, Δv kicks, ±1 %/±10 % prograde burns, follow, trails relative to the
  body, orbit around its primary (a, e, period, inclination to the XY plane), remove. "Add a body" places circular satellites around the selected body, or a body at
  the view centre.
- **Bottom:** energy, ΔE/E₀, virial ratio, momentum, angular momentum and centre of mass, with
  a plot: energy drift (linear or log), divergence of the chaos view, or the selected body's
  orbit (e and i).
- **Camera → turn with…** gives a rotating frame in which a body and its primary stand still.

Values show 3 significant digits in boxes of a fixed size, with the exponent for physical
quantities. Hover over a number box, or click into
it, for the exact value.

| input | action |
|---|---|
| drag / right-drag (or ⇧-drag) / scroll or pinch | orbit / pan / zoom |
| click / double-click | select / select and follow |
| Space, → or `.` | run/pause, single step |
| F, Esc, Delete | follow selected, release, remove selected |
| R, T, G | reset scenario, toggle trails, toggle grid |

## Layout

```
src/
  sim/        body, params, cpu (f64), gpu (f32 compute + live ops + read-back),
              gpu_bodies (shared buffers), tree (Barnes–Hut), ensemble (chaos view), stepper
              (frame budget), diagnostics, kepler, presets, mod (Simulation, Edit)
  render/     camera, mod (HDR glow sprites, GPU-recorded trails, grid, tonemap → egui texture)
  shaders/    nbody.wgsl, tree.wgsl, sort.wgsl, render.wgsl, trails.wgsl, tonemap.wgsl
  app.rs      egui application
  bench.rs    --bench
  headless.rs window-less device for tests, benchmarks and snapshots
tests/physics.rs   integrator orders, periodicity, conservation, GPU vs CPU agreement, live edits
examples/          snapshot, ui_preview, tree_bench, budget_probe
```

## Not ported yet from the Python engine

Recording runs to disk (Zarr/Parquet), the escape and close-approach event log,
unit-string TOML configs and checkpoints. Ideas for scale: adaptive or block time steps, collisions and mergers, and double-single
precision on the GPU.
