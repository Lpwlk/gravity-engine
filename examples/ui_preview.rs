//! Render a strip of UI widgets off-screen to a PNG, to check fonts and icons without a window.
//!
//! cargo run --release --example ui_preview -- out.png

use std::sync::Arc;

use eframe::{egui, egui_wgpu, wgpu};
use gravity_engine::app::{Icon, icon_button, install_system_fonts};
use gravity_engine::headless;

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "ui_preview.png".into());
    let (device, queue, _) = headless::device().expect("no GPU adapter");
    let ctx = egui::Context::default();
    ctx.set_visuals(egui::Visuals::dark());
    install_system_fonts(&ctx);
    ctx.add_font_provider(Arc::new(
        egui_system_font_provider::SystemFontProvider::new(),
    ));
    let ppp = 2.0;
    let (w, h) = (720u32, 150u32);
    let input = || egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(w as f32, h as f32),
        )),
        ..Default::default()
    };
    let draw = |ui: &mut egui::Ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                icon_button(ui, Icon::Play, "Run");
                icon_button(ui, Icon::Pause, "Pause");
                icon_button(ui, Icon::Step, "Step");
                icon_button(ui, Icon::Reset, "Reset");
                ui.separator();
                let _ = ui.small_button("⇄");
                ui.label("t = 1.2345 yr · 120 steps/s");
            });
            ui.label("softening ε · ΔE/|E₀| ≈ −3.2e−7 · 2T/|U| ≥ 1 · Sun ☉ · M☉ · →");
            ui.monospace("+1.234567890e-3   ⟲ ⇄");
            ui.heading("Bodies · 9 / 9");
        });
    };
    let mut output = ctx.run_ui(input(), draw);
    for _ in 0..2 {
        // Later passes pick up fonts discovered by the first.
        let next = ctx.run_ui(input(), draw);
        output.textures_delta.append(next.textures_delta);
        output.shapes = next.shapes;
    }
    let jobs = ctx.tessellate(output.shapes, ppp);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = egui_wgpu::Renderer::new(&device, format, Default::default());
    for (id, deltas) in &output.textures_delta.set {
        for delta in deltas {
            renderer.update_texture(&device, &queue, *id, delta);
        }
    }
    let size = [w * ppp as u32, h * ppp as u32];
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: size,
        pixels_per_point: ppp,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    let extra = renderer.update_buffers(&device, &queue, &mut enc, &jobs, &screen);
    {
        let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
    }
    let row = (size[0] * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * size[1]) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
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
    queue.submit(extra.into_iter().chain([enc.finish()]));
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
    let mut pixels = Vec::new();
    for y in 0..size[1] {
        let start = (y * row) as usize;
        pixels.extend_from_slice(&data[start..start + (size[0] * 4) as usize]);
    }
    let file = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    let mut png = png::Encoder::new(file, size[0], size[1]);
    png.set_color(png::ColorType::Rgba);
    png.write_header()
        .unwrap()
        .write_image_data(&pixels)
        .unwrap();
    println!("{out}");
}
