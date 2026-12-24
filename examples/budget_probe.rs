//! Diagnostic: how the app's frame loop behaves at 60 fps (GPU backend), without a window.
//!
//! cargo run --release --example budget_probe -- [preset] [bodies] [budget in ms]
use eframe::{egui_wgpu, wgpu};
use gravity_engine::headless;
use gravity_engine::render::{Camera, Frame, SceneRenderer, ViewSettings};
use gravity_engine::sim::presets::Preset;
use gravity_engine::sim::{BackendKind, Simulation};
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let preset = args.first().map_or("galaxies", |s| s);
    let preset = Preset::from_name(preset).expect("unknown preset");
    let n: usize = args.get(1).map_or(16_384, |s| s.parse().expect("bodies"));
    let budget: f32 = args.get(2).map_or(16.0, |s| s.parse().expect("budget"));

    let (device, queue, _) = headless::device().expect("no GPU adapter");
    let t = Instant::now();
    let s = preset.build(n, 1);
    let built = t.elapsed();
    let v = &s.view;
    let camera = Camera {
        distance: v.distance,
        pitch: v.pitch,
        ..Camera::default()
    };
    let settings = ViewSettings {
        point_px: v.point_px,
        brightness: v.brightness,
        glow: v.glow,
        trails: v.trails,
        grid: v.grid,
        ..ViewSettings::default()
    };
    let mut egui_renderer =
        egui_wgpu::Renderer::new(&device, wgpu::TextureFormat::Bgra8Unorm, Default::default());
    let mut renderer = SceneRenderer::new(&device, &queue);
    let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Gpu);
    println!(
        "{} bodies: built in {built:.0?}, uploaded in {:.0?}",
        sim.len(),
        t.elapsed() - built
    );
    sim.frame_budget = Some(Duration::from_secs_f32(budget / 1e3));
    let frame = Duration::from_micros(16_667);
    let mut frames = Vec::new();
    let (start, mut next) = (Instant::now(), Instant::now());
    let warm_up = Duration::from_secs(1);
    let (mut steps0, mut t0) = (0, start);
    while start.elapsed() < warm_up + Duration::from_secs(6) {
        let t = Instant::now();
        sim.advance(5_000);
        renderer.render(
            &mut egui_renderer,
            Frame {
                bodies: sim.gpu_bodies(),
                count: sim.len() as u32,
                camera: &camera,
                settings: &settings,
                selected: None,
                record_trail: true,
                trail_points: None,
                size_px: [1720, 1400],
                sized: sim.sized(),
                version: sim.version(),
            },
        );
        if start.elapsed() > warm_up {
            if frames.is_empty() {
                (steps0, t0) = (sim.steps(), Instant::now());
            }
            frames.push(t.elapsed().as_secs_f64() * 1e3);
        }
        next = (next + frame).max(Instant::now());
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    let secs = t0.elapsed().as_secs_f64();
    frames.sort_by(f64::total_cmp);
    println!(
        "budget {budget} ms: {:.1} steps/s, {:.0} frames/s; CPU time per frame: median {:.1} ms, \
         99 % {:.1} ms, worst {:.1} ms; {} state refreshes",
        (sim.steps() - steps0) as f64 / secs,
        frames.len() as f64 / secs,
        frames[frames.len() / 2],
        frames[frames.len() * 99 / 100],
        frames[frames.len() - 1],
        sim.diagnostics().history.len(),
    );
}
