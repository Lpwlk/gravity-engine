//! Render a scenario off-screen to a PNG, without a window.
//!
//! cargo run --release --example snapshot -- <preset> <frames> <out.png> [bodies] [knob] [chaos copies]
//!
//! Runs `frames` frames at the preset's steps-per-frame (recording trails), then saves the view.

use eframe::{egui_wgpu, wgpu};
use gravity_engine::headless;
use gravity_engine::render::{Camera, Frame, SceneRenderer, ViewSettings};
use gravity_engine::sim::presets::Preset;
use gravity_engine::sim::{ChaosOptions, Simulation};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [preset, frames, out, rest @ ..] = args.as_slice() else {
        eprintln!("usage: snapshot <preset> <frames> <out.png> [bodies] [knob] [chaos copies]");
        std::process::exit(2);
    };
    let preset = Preset::from_name(preset).expect("unknown preset");
    let frames: u32 = frames.parse().expect("frames");
    let n = rest
        .first()
        .map(|s| s.parse().expect("bodies"))
        .or(preset.n_range().map(|r| r.2))
        .unwrap_or(0);

    let knob = rest
        .get(1)
        .map(|s| s.parse().expect("knob"))
        .or(preset.knob().map(|k| k.default))
        .unwrap_or(0.0);
    let chaos: Option<usize> = rest.get(2).map(|s| s.parse().expect("copies"));
    let (device, queue, _) = headless::device().expect("no GPU adapter");
    let scenario = preset.build_with(n, 1, knob);
    let v = &scenario.view;
    let camera = Camera {
        distance: v.distance,
        yaw: v.yaw,
        pitch: v.pitch,
        follow: v.follow,
        corotate: v.corotate,
        ..Camera::default()
    };
    let settings = ViewSettings {
        point_px: v.point_px,
        brightness: v.brightness,
        glow: v.glow,
        trails: v.trails,
        trail_len: v.trail_len,
        trail_alpha: v.trail_alpha,
        max_trail_bodies: v.max_trail_bodies,
        trail_ref: v.trail_ref,
        grid: v.grid,
        color_by_speed: v.color_by_speed,
        speed_scale: v.speed_scale,
        ..ViewSettings::default()
    };
    let steps = v.steps_per_frame;
    // Constant-speed presets advance by simulated time, as in the app at 60 fps.
    let time_per_frame = v.speed.map_or(f64::INFINITY, |speed| speed / 60.0);
    let trail_resolution = v.distance as f64 * 1e-3;
    let mut sim = Simulation::new(
        &device,
        &queue,
        scenario.bodies,
        scenario.params,
        scenario.backend,
    );
    sim.trail_resolution = trail_resolution;
    sim.set_chaos(chaos.map(|copies| ChaosOptions {
        copies,
        amplitude: 1e-3,
        ..Default::default()
    }));
    let mut egui_renderer =
        egui_wgpu::Renderer::new(&device, wgpu::TextureFormat::Bgra8Unorm, Default::default());
    let mut renderer = SceneRenderer::new(&device, &queue);
    let size = [1600u32, 1000u32];
    for f in 0..frames.max(1) {
        if f > 0 && time_per_frame.is_finite() {
            sim.advance_for(u32::MAX, time_per_frame);
        } else {
            sim.advance(if f == 0 { 0 } else { steps });
        }
        let trail_points = sim.take_trail_points();
        renderer.render(
            &mut egui_renderer,
            Frame {
                bodies: sim.scene().0,
                count: sim.scene().1,
                camera: &camera,
                settings: &settings,
                selected: None,
                record_trail: f > 0,
                trail_points: trail_points.as_deref().filter(|_| chaos.is_none()),
                size_px: size,
                sized: sim.sized(),
                version: sim.version(),
            },
        );
    }

    sim.sync();
    let texture = renderer.output().unwrap();
    let row = (size[0] * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * size[1]) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap();
    let mut pixels = Vec::with_capacity((size[0] * size[1] * 4) as usize);
    for y in 0..size[1] {
        let start = (y * row) as usize;
        pixels.extend_from_slice(&data[start..start + (size[0] * 4) as usize]);
    }
    let file = std::io::BufWriter::new(std::fs::File::create(out).expect("create output"));
    let mut png = png::Encoder::new(file, size[0], size[1]);
    png.set_color(png::ColorType::Rgba);
    png.write_header()
        .unwrap()
        .write_image_data(&pixels)
        .unwrap();
    println!(
        "{out}: t = {:.3}, {} steps, {} bodies, E drift {:+.2e}",
        sim.time(),
        sim.steps(),
        sim.len(),
        sim.diagnostics().latest().map_or(0.0, |s| s.de_rel)
    );
}
