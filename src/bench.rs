//! `gravity-engine --bench`: headless throughput of both backends.

use std::time::Instant;

use crate::headless;
use crate::sim::presets::Preset;
use crate::sim::{BackendKind, Integrator, SimParams, Simulation};

fn run(sim: &mut Simulation, steps: u32) -> f64 {
    sim.advance(1); // warm-up: pipelines, first force pass
    sim.sync();
    let t = Instant::now();
    sim.advance(steps);
    sim.sync(); // waits for the GPU to finish
    t.elapsed().as_secs_f64()
}

pub fn main() {
    let Some((device, queue, info)) = headless::device() else {
        eprintln!("no GPU adapter found");
        std::process::exit(1);
    };
    println!("adapter: {} ({:?})\n", info.name, info.backend);
    println!(
        "{:>8} {:>10} {:>12} {:>14} {:>16}",
        "backend", "N", "steps/s", "ms/step", "interactions/s"
    );
    let cases: &[(BackendKind, &[usize])] = &[
        (BackendKind::Cpu, &[256, 1_024, 4_096]),
        (BackendKind::Gpu, &[1_024, 4_096, 16_384, 65_536, 262_144]),
    ];
    for &(backend, sizes) in cases {
        for &n in sizes {
            let s = Preset::Plummer.build(n, 1);
            let params = SimParams {
                integrator: Integrator::Leapfrog,
                ..s.params
            };
            let mut sim = Simulation::new(&device, &queue, s.bodies, params, backend);
            // Aim for roughly a second of work per case.
            let per_step = (n * n) as f64
                / if backend == BackendKind::Gpu {
                    5e10
                } else {
                    5e8
                };
            let steps = (1.0 / per_step).clamp(3.0, 2000.0) as u32;
            let secs = run(&mut sim, steps);
            let rate = steps as f64 / secs;
            println!(
                "{:>8} {:>10} {:>12.1} {:>14.3} {:>16.3e}",
                format!("{backend:?}"),
                n,
                rate,
                1e3 / rate,
                rate * (n * n) as f64
            );
        }
    }
}
