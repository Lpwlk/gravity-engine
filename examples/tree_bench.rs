//! Accuracy and speed of the Barnes–Hut solver against direct summation.
//!
//! cargo run --release --example tree_bench -- [error|speed] [preset] [bodies...]
use gravity_engine::headless;
use gravity_engine::sim::presets::Preset;
use gravity_engine::sim::{BackendKind, Body, Integrator, SimParams, Simulation, Solver};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or("speed".into());
    let preset = args.next().unwrap_or("plummer".into());
    let preset = Preset::from_name(&preset).expect("unknown preset");
    let mut sizes: Vec<usize> = args.map(|s| s.parse().expect("bodies")).collect();
    if sizes.is_empty() {
        sizes = vec![16_384, 65_536, 262_144, 1_048_576];
    }
    let (device, queue, info) = headless::device().expect("no GPU");
    println!("{} · {}", info.name, preset.label());
    for n in sizes {
        let s = preset.build(n, 1);
        let run = |params: SimParams, bodies: Vec<Body>| {
            Simulation::new(&device, &queue, bodies, params, BackendKind::Gpu)
        };
        let base = SimParams {
            integrator: Integrator::Leapfrog,
            solver: Solver::BarnesHut,
            ..s.params
        };
        if mode == "error" {
            // From rest, the velocity after one tiny step is the acceleration.
            let mut bodies = s.bodies.clone();
            bodies.iter_mut().for_each(|b| b.vel = Default::default());
            let kick = |solver, theta| {
                let p = SimParams {
                    solver,
                    theta,
                    dt: 1e-6,
                    ..base
                };
                let mut sim = run(p, bodies.clone());
                sim.advance(1);
                sim.sync();
                let e = sim.diagnostics().latest().unwrap().potential;
                let v: Vec<_> = sim.bodies().iter().map(|b| b.vel).collect();
                (v, e, sim.tree_lists())
            };
            let (exact, u, _) = kick(Solver::Direct, 0.7);
            for theta in thetas() {
                let (v, ut, lists) = kick(Solver::BarnesHut, theta);
                let mut err: Vec<f64> = (v.iter().zip(&exact))
                    .map(|(a, b)| (*a - *b).length() / b.length().max(1e-300))
                    .collect();
                err.sort_by(f64::total_cmp);
                let at = |q: f64| err[((err.len() - 1) as f64 * q) as usize];
                println!(
                    "N={n:>8} θ={theta}: force error median {:.1e}, 99 % {:.1e}, max {:.1e}; potential {:+.1e}; {}",
                    at(0.5),
                    at(0.99),
                    at(1.0),
                    (ut - u) / u.abs(),
                    summary(&lists)
                );
            }
        } else {
            for theta in thetas() {
                let mut sim = run(SimParams { theta, ..base }, s.bodies.clone());
                sim.advance(2); // compile, sort, first forces
                sim.sync();
                let t = Instant::now();
                let mut steps = 0;
                while t.elapsed().as_secs_f64() < 1.5 {
                    steps += sim.advance(8);
                    sim.sync();
                }
                let ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
                println!(
                    "N={n:>8} θ={theta}: {ms:>7.2} ms/step, {:>6.1} steps/s; {}",
                    1e3 / ms,
                    summary(&sim.tree_lists())
                );
            }
        }
    }
}

/// Opening angles to test: `THETA=0.9,1.1` or a default set.
fn thetas() -> Vec<f64> {
    let list = std::env::var("THETA").unwrap_or("0.5,0.7,0.9".into());
    list.split(',').map(|t| t.parse().expect("THETA")).collect()
}

fn summary(lists: &[[u32; 2]]) -> String {
    let mean = |k: usize| lists.iter().map(|l| l[k] as f64).sum::<f64>() / lists.len() as f64;
    let longest = lists.iter().map(|l| l[0] + l[1]).max().unwrap_or(0);
    format!(
        "lists: {:.0} cells + {:.0} leaves, longest {longest}",
        mean(0),
        mean(1)
    )
}
