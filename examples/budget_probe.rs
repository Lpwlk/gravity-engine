//! Diagnostic: how much physics a frame budget really buys at 60 fps (GPU backend).
//!
//! cargo run --release --example budget_probe -- [bodies]
use gravity_engine::headless;
use gravity_engine::sim::Simulation;
use gravity_engine::sim::presets::Preset;
use std::time::{Duration, Instant};

fn main() {
    let (device, queue, _) = headless::device().unwrap();
    println!(
        "timestamp queries: {}",
        device
            .features()
            .contains(eframe::wgpu::Features::TIMESTAMP_QUERY)
    );
    let n: usize = std::env::args()
        .nth(1)
        .map_or(16_384, |s| s.parse().unwrap());
    for budget_ms in [10u64, 16, 20] {
        let s = Preset::GalaxyCollision.build(n, 1);
        let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, s.backend);
        sim.frame_budget = Some(Duration::from_millis(budget_ms));
        let frame = Duration::from_micros(16_667);
        let (mut steps, start) = (0u32, Instant::now());
        let mut t = Instant::now();
        while start.elapsed() < Duration::from_secs(4) {
            steps += sim.advance(5_000);
            t += frame;
            std::thread::sleep(t.saturating_duration_since(Instant::now()));
        }
        sim.sync();
        let secs = start.elapsed().as_secs_f64();
        let step_cost = (n * n) as f64;
        println!(
            "budget {budget_ms:>2} ms: {:>6.1} steps/s, measured GPU rate {:.2e} interactions/s, \
             physics {:.1} ms of GPU time per 16.7 ms frame",
            steps as f64 / secs,
            sim.throughput(),
            steps as f64 / secs * step_cost / sim.throughput() * 1e3 / 60.0
        );
    }
}
