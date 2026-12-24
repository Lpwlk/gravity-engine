# Gravity Engine

A real-time N-body simulator and renderer in Rust ([wgpu](https://wgpu.rs) + [egui](https://github.com/emilk/egui)).
It's the interactive successor to `gravity-engine-stale` (Python/numpy + Plotly). The physics runs
while you watch, and you can edit any body or parameter live.

```bash
cargo run --release                          # galaxy collision, 16k bodies, GPU
cargo run --release -- --preset pythagorean  # see `--help` for every preset name
cargo run --release -- --preset plummer -n 65536 --seed 3
cargo run --release -- --bench               # headless throughput of both backends
cargo run --release --example snapshot -- galaxies 150 out.png   # off-screen render to PNG
cargo test --release
```

## Two backends, one interface

| | CPU · f64 | GPU · f32 |
|---|---|---|
| forces | direct summation, rayon-parallel | tiled direct summation in a compute shader (256-body shared-memory tiles) |
| integrators | symplectic Euler, leapfrog KDK, Yoshida-4, RK4 | leapfrog KDK, Yoshida-4 (3 leapfrog sub-steps) |
| best for | few bodies and long, precise runs (Solar System, figure-eight) | clusters and galaxies (10³–10⁵+ bodies) |
| state seen by the UI | exact, every frame | asynchronous read-backs (configurable rate) |

You can switch backends at any time from the UI, and the state carries over. Measured on an Apple M2:

| | N | interactions/s |
|---|---|---|
| old numpy engine | 256 – 4 096 | ~4 × 10⁷ |
| CPU f64 | 1 024 – 4 096 | 2.0 – 2.5 × 10⁹ |
| GPU f32 | 16 384 – 262 144 | 3.3 × 10¹⁰ |

## Presets

| group | presets | notes |
|---|---|---|
| Few bodies | figure-eight, figure-eight-perturbed, figure-eight-unequal, figure-eight-intruder, pythagorean | The figure-eight variants have a knob (velocity scale, mass of C, intruder mass) that pushes the orbit out of equilibrium. |
| Periodic three-body orbits | butterfly-i, moth-i, yin-yang-ia, goggles, dragonfly, bumblebee | Šuvakov & Dmitrašinović (2013). Unstable: they keep their shape for a few periods, then break up. The knob perturbs one velocity. |
| Planetary | solar | J2000 elements, AU / yr / M☉. |
| Many bodies | plummer, galaxies, collapse | Scalable N (GPU above 1 024 bodies). |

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
  bigger than the budget (e.g. N = 262 144 at about 2 s per step) is spread over many frames.
  The CPU splits chunks by target body; the GPU splits by source body, so every chunk still
  keeps the whole GPU busy and sliced steps run at full speed.
- "max steps / frame" is only an upper bound, so 5 000 steps/frame on a large system can't stall a frame.
- No new GPU steps are queued while two submissions are still running.
- RK4 can't be split (its stages need whole force passes), so it is limited to 2 048 bodies.
- Trail buffers are capped at 4 M samples (64 MiB), whatever the length and traced-bodies settings.
- Sliced and whole steps give the same result (tested to 1e-12 on the CPU, f32 round-off on the GPU).

On an M2 at 60 fps with N = 16 384 (`cargo run --release --example budget_probe`), a 16 ms
budget reaches 110 steps/s, about 92 % of the unbudgeted 120 steps/s. A 10 ms budget gives
only about 40 steps/s, because a GPU that is idle part of each frame runs at lower clocks.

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
  body, remove. "Add a body" places circular satellites around the selected body, or a body at
  the view centre.
- **Bottom:** energy, ΔE/E₀, virial ratio, momentum, angular momentum and centre of mass, with
  a drift plot (linear or log).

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
              gpu_bodies (shared buffers), diagnostics, kepler, presets, mod (Simulation, Edit)
  render/     camera, mod (HDR glow sprites, GPU-recorded trails, grid, tonemap → egui texture)
  shaders/    nbody.wgsl, render.wgsl, trails.wgsl, tonemap.wgsl
  app.rs      egui application
  bench.rs    --bench
  headless.rs window-less device for tests, benchmarks and snapshots
tests/physics.rs   integrator orders, periodicity, conservation, GPU vs CPU agreement, live edits
examples/snapshot.rs
```

## Not ported yet from the Python engine

Recording runs to disk (Zarr/Parquet), the escape and close-approach event log, osculating
orbital elements, unit-string TOML configs and checkpoints. Ideas for scale: Barnes–Hut or
FMM on the GPU, adaptive or block time steps, collisions and mergers, and double-single
precision on the GPU.
