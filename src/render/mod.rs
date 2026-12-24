//! GPU scene renderer: glow sprites, trails and a reference grid drawn into an HDR target,
//! tonemapped into a texture that egui shows in the viewport.

pub mod camera;

use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};

pub use camera::Camera;

use crate::sim::gpu_bodies::{BODY_STRIDE, GpuBodies};

#[derive(Clone, Debug)]
pub struct ViewSettings {
    /// Minimum body diameter in pixels.
    pub point_px: f32,
    pub brightness: f32,
    pub glow: f32,
    pub exposure: f32,
    pub trails: bool,
    pub trail_len: u32,
    pub trail_alpha: f32,
    /// Draw trails relative to this body (e.g. the Sun, or a planet to see its moons' loops).
    pub trail_ref: Option<usize>,
    /// Trails are kept for the first this-many bodies.
    pub max_trail_bodies: u32,
    pub color_by_speed: bool,
    pub speed_scale: f32,
    pub grid: bool,
    pub grid_alpha: f32,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            point_px: 5.0,
            brightness: 1.0,
            glow: 1.5,
            exposure: 1.5,
            trails: true,
            trail_len: 512,
            trail_alpha: 0.3,
            trail_ref: None,
            max_trail_bodies: 1024,
            color_by_speed: false,
            speed_scale: 1.0,
            grid: true,
            grid_alpha: 0.5,
        }
    }
}

/// Must match `View` in render.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewUniform {
    view_proj: [[f32; 4]; 4],
    offset: [f32; 4],
    viewport: [f32; 2],
    focal_px: f32,
    point_px: f32,
    follow: i32,
    trail_ref: i32,
    trail_len: u32,
    trail_head: u32,
    trail_bodies: u32,
    selected: i32,
    brightness: f32,
    trail_alpha: f32,
    color_mode: u32,
    speed_scale: f32,
    exposure: f32,
    grid_spacing: f32,
    grid_alpha: f32,
    count: u32,
    glow: f32,
    corotate: i32,
    corotate_about: i32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RecordUniform {
    head: u32,
    len: u32,
    bodies: u32,
    reference: i32,
    corotate: i32,
    about: i32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ToneUniform {
    exposure: f32,
    _pad: [f32; 3],
}

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const MAX_TRAIL_SAMPLES: u32 = 4 << 20;
/// Above this many bodies, those without a radius are drawn as single pixels: a million
/// sprites would take the GPU longer than a frame.
const POINTS_ABOVE: u32 = 100_000;
/// Points look right only while sprites would be about as small, and need few exceptions.
const POINTS_MAX_PX: f32 = 2.5;
const POINTS_MAX_SPRITES: usize = 256;
const GRID_VERTICES: u32 = 2 * 2 * (2 * 20 + 1);

/// Per-body ring buffers of past positions, filled on the GPU.
struct Trails {
    buffer: wgpu::Buffer,
    len: u32,
    bodies: u32,
    head: u32,
    reference: Option<usize>,
    corotate: Option<(usize, usize)>,
    id: u64,
    needs_clear: bool,
}

struct Target {
    size: [u32; 2],
    hdr_view: wgpu::TextureView,
    ldr: wgpu::Texture,
    ldr_view: wgpu::TextureView,
    texture_id: egui::TextureId,
    tone_bind_group: wgpu::BindGroup,
}

/// Everything the renderer needs for one frame.
pub struct Frame<'a> {
    pub bodies: &'a GpuBodies,
    pub count: u32,
    pub camera: &'a Camera,
    pub settings: &'a ViewSettings,
    pub selected: Option<usize>,
    /// The simulation advanced since the last frame: append a trail sample.
    pub record_trail: bool,
    /// Trail points the simulation recorded between frames (oldest first, one
    /// `(x, y, z, alive)` per body each). When set, they replace the per-frame GPU sample.
    pub trail_points: Option<&'a [Vec<[f32; 4]>]>,
    pub size_px: [u32; 2],
    /// Bodies with a drawn radius: they stay sprites when the rest are drawn as points.
    pub sized: &'a [usize],
    /// Version of `bodies`: when it and the view are unchanged, the last image is reused.
    pub version: u64,
}

pub struct SceneRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    view_buf: wgpu::Buffer,
    record_buf: wgpu::Buffer,
    tone_buf: wgpu::Buffer,
    scene_layout: wgpu::BindGroupLayout,
    record_layout: wgpu::BindGroupLayout,
    tone_layout: wgpu::BindGroupLayout,
    body_pipe: wgpu::RenderPipeline,
    trail_pipe: wgpu::RenderPipeline,
    grid_pipe: wgpu::RenderPipeline,
    point_pipe: wgpu::RenderPipeline,
    /// What the current image shows: body version, uniforms and grid visibility.
    drawn: Option<(u64, Vec<u8>, bool)>,
    record_pipe: wgpu::ComputePipeline,
    tone_pipe: wgpu::RenderPipeline,
    /// Cached bind groups, keyed on the (body buffers, trail buffer) they reference.
    scene_bg: Option<((u64, u64), wgpu::BindGroup)>,
    record_bg: Option<((u64, u64), wgpu::BindGroup)>,
    trails: Trails,
    target: Option<Target>,
    next_trail_id: u64,
}

fn uniform_buffer(device: &wgpu::Device, label: &str, size: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn layout_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn uniform_ty() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn storage_ty(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

const ADDITIVE: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

impl SceneRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        use wgpu::ShaderStages as S;
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene"),
            entries: &[
                layout_entry(0, S::VERTEX_FRAGMENT, uniform_ty()),
                layout_entry(1, S::VERTEX, storage_ty(true)),
                layout_entry(2, S::VERTEX, storage_ty(true)),
                layout_entry(3, S::VERTEX, storage_ty(true)),
                layout_entry(4, S::VERTEX, storage_ty(true)),
            ],
        });
        let record_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trail-record"),
            entries: &[
                layout_entry(0, S::COMPUTE, uniform_ty()),
                layout_entry(1, S::COMPUTE, storage_ty(true)),
                layout_entry(2, S::COMPUTE, storage_ty(true)),
                layout_entry(3, S::COMPUTE, storage_ty(false)),
            ],
        });
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[
                layout_entry(0, S::FRAGMENT, uniform_ty()),
                layout_entry(
                    1,
                    S::FRAGMENT,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        });

        let pipeline_layout = |layout: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            })
        };
        let scene_pl = pipeline_layout(&scene_layout);
        let scene_module =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/render.wgsl"));
        let scene_pipeline = |vs: &str, fs: &str, topology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&scene_pl),
                vertex: wgpu::VertexState {
                    module: &scene_module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &scene_module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(ADDITIVE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let body_pipe = scene_pipeline("vs_body", "fs_body", wgpu::PrimitiveTopology::TriangleList);
        let trail_pipe = scene_pipeline("vs_trail", "fs_line", wgpu::PrimitiveTopology::LineList);
        let grid_pipe = scene_pipeline("vs_grid", "fs_line", wgpu::PrimitiveTopology::LineList);

        let point_pipe = scene_pipeline("vs_point", "fs_line", wgpu::PrimitiveTopology::PointList);

        let record_module =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/trails.wgsl"));
        let record_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("trail-record"),
            layout: Some(&pipeline_layout(&record_layout)),
            module: &record_module,
            entry_point: Some("record"),
            compilation_options: Default::default(),
            cache: None,
        });

        let tone_module =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/tonemap.wgsl"));
        let tone_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tonemap"),
            layout: Some(&pipeline_layout(&tone_layout)),
            vertex: wgpu::VertexState {
                module: &tone_module,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &tone_module,
                entry_point: Some("fs_tonemap"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: LDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let trails = Trails {
            buffer: Self::trail_buffer(device, 0, 0),
            len: 0,
            bodies: 0,
            head: 0,
            reference: None,
            corotate: None,
            id: 0,
            needs_clear: false,
        };
        Self {
            view_buf: uniform_buffer(device, "view", size_of::<ViewUniform>()),
            record_buf: uniform_buffer(device, "trail-record", size_of::<RecordUniform>()),
            tone_buf: uniform_buffer(device, "tonemap", size_of::<ToneUniform>()),
            device: device.clone(),
            queue: queue.clone(),
            scene_layout,
            record_layout,
            tone_layout,
            body_pipe,
            trail_pipe,
            grid_pipe,
            point_pipe,
            drawn: None,
            record_pipe,
            tone_pipe,
            scene_bg: None,
            record_bg: None,
            trails,
            target: None,
            next_trail_id: 1,
        }
    }

    fn trail_buffer(device: &wgpu::Device, bodies: u32, len: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trails"),
            size: (bodies as u64 * len as u64).max(1) * BODY_STRIDE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// The last rendered frame (RGBA8, gamma-encoded), e.g. for screenshots.
    pub fn output(&self) -> Option<&wgpu::Texture> {
        self.target.as_ref().map(|t| &t.ldr)
    }

    /// Erase all trails (new scenario, teleported bodies…).
    pub fn clear_trails(&mut self) {
        self.trails.needs_clear = true;
    }

    /// Resize, re-target or clear the trail buffers to match the settings.
    fn update_trails(&mut self, count: u32, s: &ViewSettings, cam: &Camera) {
        let corotate = cam
            .corotate
            .filter(|&(a, b)| (a as u32) < count && (b as u32) < count && a != b);
        // In a turning view, only trails relative to the centre of the turn make sense.
        let reference = corotate.map(|(_, about)| about).or(s.trail_ref);
        let len = s.trail_len.max(2);
        // Cap the ring buffers (64 MiB, ~4 M samples) so no setting combination can exhaust
        // GPU memory or stall the frame drawing billions of segments.
        let bodies = if s.trails {
            count.min(s.max_trail_bodies).min(MAX_TRAIL_SAMPLES / len)
        } else {
            0
        };
        let t = &mut self.trails;
        if bodies != t.bodies || len != t.len {
            t.buffer = Self::trail_buffer(&self.device, bodies, len);
            t.bodies = bodies;
            t.len = len;
            t.id = self.next_trail_id;
            self.next_trail_id += 1;
            t.needs_clear = true;
        }
        if (reference, corotate) != (t.reference, t.corotate) {
            t.reference = reference;
            t.corotate = corotate;
            t.needs_clear = true;
        }
    }

    fn ensure_target(&mut self, egui_renderer: &mut egui_wgpu::Renderer, size: [u32; 2]) {
        if self.target.as_ref().is_none_or(|t| t.size != size) {
            let texture = |label, format| {
                self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
            };
            let hdr_view = texture("scene.hdr", HDR_FORMAT).create_view(&Default::default());
            let ldr = texture("scene.ldr", LDR_FORMAT);
            let ldr_view = ldr.create_view(&Default::default());
            let texture_id = match self.target.take() {
                Some(old) => {
                    egui_renderer.update_egui_texture_from_wgpu_texture(
                        &self.device,
                        &ldr_view,
                        wgpu::FilterMode::Linear,
                        old.texture_id,
                    );
                    old.texture_id
                }
                None => egui_renderer.register_native_texture(
                    &self.device,
                    &ldr_view,
                    wgpu::FilterMode::Linear,
                ),
            };
            let tone_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tonemap"),
                layout: &self.tone_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.tone_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&hdr_view),
                    },
                ],
            });
            self.drawn = None;
            self.target = Some(Target {
                size,
                hdr_view,
                ldr,
                ldr_view,
                texture_id,
                tone_bind_group,
            });
        }
    }

    /// Render the scene and return the egui texture holding it.
    pub fn render(
        &mut self,
        egui_renderer: &mut egui_wgpu::Renderer,
        f: Frame<'_>,
    ) -> egui::TextureId {
        let size = [f.size_px[0].max(1), f.size_px[1].max(1)];
        let s = f.settings;
        self.ensure_target(egui_renderer, size);
        self.update_trails(f.count, s, f.camera);
        let key = (f.bodies.id, self.trails.id);
        if self.scene_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene"),
                layout: &self.scene_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.view_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: f.bodies.pos.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f.bodies.vel.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: f.bodies.style.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.trails.buffer.as_entire_binding(),
                    },
                ],
            });
            self.scene_bg = Some((key, bg));
        }
        if self.record_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("trail-record"),
                layout: &self.record_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.record_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: f.bodies.pos.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f.bodies.vel.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.trails.buffer.as_entire_binding(),
                    },
                ],
            });
            self.record_bg = Some((key, bg));
        }

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene"),
            });
        let mut trails_changed = false;
        let t = &mut self.trails;
        if t.needs_clear {
            trails_changed = true;
            // Its own submission: queued buffer writes (the CPU trail points below) run before
            // the commands of the submission they precede, so a clear in `enc` would erase them.
            let mut clear = self.device.create_command_encoder(&Default::default());
            clear.clear_buffer(&t.buffer, 0, None);
            self.queue.submit([clear.finish()]);
            t.head = t.len.saturating_sub(1);
            t.needs_clear = false;
        }
        let reference = t.reference.filter(|&r| (r as u32) < f.count);
        if let Some(points) = f.trail_points {
            // Keep only what fits in the ring, then write each body's run of new points in at
            // most two contiguous pieces (the ring may wrap).
            let points = &points[points.len().saturating_sub(t.len as usize)..];
            let k = points.len() as u32;
            if k > 0 && t.bodies > 0 {
                trails_changed = true;
                let first = (t.head + 1) % t.len;
                for b in 0..t.bodies as usize {
                    let run: Vec<[f32; 4]> = points
                        .iter()
                        .map(|pt| {
                            let mut p = pt.get(b).copied().unwrap_or([0.0; 4]);
                            if let Some(r) = reference.and_then(|r| pt.get(r)) {
                                p[0] -= r[0];
                                p[1] -= r[1];
                                p[2] -= r[2];
                            }
                            if let Some((a, b)) =
                                t.corotate.and_then(|(a, b)| Some((pt.get(a)?, pt.get(b)?)))
                            {
                                let u = glam::Vec2::new(a[0] - b[0], a[1] - b[1])
                                    .normalize_or(glam::Vec2::X);
                                (p[0], p[1]) = (p[0] * u.x + p[1] * u.y, p[1] * u.x - p[0] * u.y);
                            }
                            p
                        })
                        .collect();
                    let to_end = ((t.len - first) as usize).min(run.len());
                    let base = b as u64 * t.len as u64;
                    let at = |slot: u32| (base + slot as u64) * BODY_STRIDE;
                    self.queue.write_buffer(
                        &t.buffer,
                        at(first),
                        bytemuck::cast_slice(&run[..to_end]),
                    );
                    if to_end < run.len() {
                        self.queue.write_buffer(
                            &t.buffer,
                            at(0),
                            bytemuck::cast_slice(&run[to_end..]),
                        );
                    }
                }
                t.head = (t.head + k) % t.len;
            }
        } else if f.record_trail && t.bodies > 0 {
            trails_changed = true;
            t.head = (t.head + 1) % t.len;
            let rec = RecordUniform {
                head: t.head,
                len: t.len,
                bodies: t.bodies,
                reference: reference.map_or(-1, |r| r as i32),
                corotate: t.corotate.map_or(-1, |c| c.0 as i32),
                about: t.corotate.map_or(-1, |c| c.1 as i32),
                _pad: [0; 2],
            };
            self.queue
                .write_buffer(&self.record_buf, 0, bytemuck::bytes_of(&rec));
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.record_pipe);
            pass.set_bind_group(0, &self.record_bg.as_ref().unwrap().1, &[]);
            pass.dispatch_workgroups(t.bodies.div_ceil(64), 1, 1);
        }

        let cam = f.camera;
        let index = |i: Option<usize>| i.filter(|&i| (i as u32) < f.count).map_or(-1, |i| i as i32);
        let view = ViewUniform {
            view_proj: cam
                .view_proj(size[0] as f32 / size[1] as f32)
                .to_cols_array_2d(),
            offset: cam.offset.extend(0.0).to_array(),
            viewport: [size[0] as f32, size[1] as f32],
            focal_px: cam.focal_px(size[1] as f32),
            point_px: s.point_px,
            follow: index(cam.follow),
            trail_ref: reference.map_or(-1, |r| r as i32),
            trail_len: t.len,
            trail_head: t.head,
            trail_bodies: t.bodies,
            selected: index(f.selected),
            brightness: s.brightness,
            trail_alpha: s.trail_alpha,
            color_mode: s.color_by_speed as u32,
            speed_scale: s.speed_scale.max(1e-12),
            exposure: s.exposure,
            grid_spacing: 10f32.powf((cam.distance / 8.0).log10().round()),
            grid_alpha: s.grid_alpha,
            count: f.count,
            glow: s.glow,
            corotate: t.corotate.map_or(-1, |c| c.0 as i32),
            corotate_about: t.corotate.map_or(-1, |c| c.1 as i32),
            _pad: [0; 3],
        };
        let target = self.target.as_ref().expect("created above");
        let shown = (f.version, bytemuck::bytes_of(&view).to_vec(), s.grid);
        if !trails_changed && self.drawn.as_ref() == Some(&shown) {
            return target.texture_id; // nothing moved: leave the GPU to the physics
        }
        self.drawn = Some(shown);
        self.queue
            .write_buffer(&self.view_buf, 0, bytemuck::bytes_of(&view));
        self.queue.write_buffer(
            &self.tone_buf,
            0,
            bytemuck::bytes_of(&ToneUniform {
                exposure: s.exposure,
                _pad: [0.0; 3],
            }),
        );
        let (trail_bodies, trail_len) = (t.bodies, t.len);

        let as_points = f.count > POINTS_ABOVE
            && s.point_px <= POINTS_MAX_PX
            && f.sized.len() <= POINTS_MAX_SPRITES;
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.hdr_view,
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
            pass.set_bind_group(0, &self.scene_bg.as_ref().unwrap().1, &[]);
            if s.grid {
                pass.set_pipeline(&self.grid_pipe);
                pass.draw(0..GRID_VERTICES, 0..1);
            }
            if trail_bodies > 0 && trail_len >= 2 {
                pass.set_pipeline(&self.trail_pipe);
                pass.draw(0..2 * (trail_len - 1) * trail_bodies, 0..1);
            }
            if as_points {
                pass.set_pipeline(&self.point_pipe);
                pass.draw(0..f.count, 0..1);
                pass.set_pipeline(&self.body_pipe);
                for i in f.sized.iter().copied().chain(f.selected) {
                    if (i as u32) < f.count {
                        pass.draw(0..6, i as u32..i as u32 + 1);
                    }
                }
            } else if f.count > 0 {
                pass.set_pipeline(&self.body_pipe);
                pass.draw(0..6, 0..f.count);
            }
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.ldr_view,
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
            pass.set_pipeline(&self.tone_pipe);
            pass.set_bind_group(0, &target.tone_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let texture_id = target.texture_id;
        self.queue.submit([enc.finish()]);
        texture_id
    }
}
