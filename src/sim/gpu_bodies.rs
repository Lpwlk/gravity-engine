//! Per-body GPU buffers shared by the physics backends and the renderer.

use std::sync::atomic::{AtomicU64, Ordering};

use eframe::wgpu;

use super::body::Body;

/// `pos[i] = (x, y, z, gravitating mass)`, `vel[i] = (vx, vy, vz, alive ? 1 : 0)`,
/// `style[i] = (r, g, b, display radius)`; all `array<vec4<f32>>`.
///
/// On the GPU backend these *are* the simulation state: the compute shaders integrate them in
/// place and the renderer draws straight from them, so nothing is copied per frame. The CPU
/// backend uploads its f64 state into an instance of this every frame.
pub struct GpuBodies {
    pub pos: wgpu::Buffer,
    pub vel: wgpu::Buffer,
    pub style: wgpu::Buffer,
    pub capacity: u32,
    /// Unique per allocation; bind groups that reference these buffers key on it.
    pub id: u64,
}

pub const BODY_STRIDE: u64 = 16;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub fn pack_pos(b: &Body) -> [f32; 4] {
    [
        b.pos.x as f32,
        b.pos.y as f32,
        b.pos.z as f32,
        b.active_mass() as f32,
    ]
}

pub fn pack_vel(b: &Body) -> [f32; 4] {
    [
        b.vel.x as f32,
        b.vel.y as f32,
        b.vel.z as f32,
        if b.alive { 1.0 } else { 0.0 },
    ]
}

pub fn pack_style(b: &Body) -> [f32; 4] {
    [b.color[0], b.color[1], b.color[2], b.radius]
}

fn storage(device: &wgpu::Device, label: &str, capacity: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: capacity.max(1) as u64 * BODY_STRIDE,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

impl GpuBodies {
    pub fn new(device: &wgpu::Device, capacity: u32) -> Self {
        Self {
            pos: storage(device, "bodies.pos", capacity),
            vel: storage(device, "bodies.vel", capacity),
            style: storage(device, "bodies.style", capacity),
            capacity: capacity.max(1),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Allocate and fully upload `bodies`, leaving room to grow.
    pub fn from_bodies(device: &wgpu::Device, queue: &wgpu::Queue, bodies: &[Body]) -> Self {
        let this = Self::new(device, (bodies.len() as u32).next_power_of_two().max(64));
        this.upload_state(queue, bodies);
        this.upload_styles(queue, bodies);
        this
    }

    /// Bigger buffers holding a GPU-side copy of the first `count` bodies.
    pub fn grown(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        count: u32,
        min_capacity: u32,
    ) -> Self {
        let next = Self::new(device, min_capacity.next_power_of_two());
        let bytes = count as u64 * BODY_STRIDE;
        if bytes > 0 {
            for (src, dst) in [
                (&self.pos, &next.pos),
                (&self.vel, &next.vel),
                (&self.style, &next.style),
            ] {
                encoder.copy_buffer_to_buffer(src, 0, dst, 0, bytes);
            }
        }
        next
    }

    pub fn upload_state(&self, queue: &wgpu::Queue, bodies: &[Body]) {
        let pos: Vec<[f32; 4]> = bodies.iter().map(pack_pos).collect();
        let vel: Vec<[f32; 4]> = bodies.iter().map(pack_vel).collect();
        queue.write_buffer(&self.pos, 0, bytemuck::cast_slice(&pos));
        queue.write_buffer(&self.vel, 0, bytemuck::cast_slice(&vel));
    }

    pub fn upload_styles(&self, queue: &wgpu::Queue, bodies: &[Body]) {
        let style: Vec<[f32; 4]> = bodies.iter().map(pack_style).collect();
        queue.write_buffer(&self.style, 0, bytemuck::cast_slice(&style));
    }

    /// 16-byte partial write: a style edit never re-uploads the whole buffer.
    pub fn write_style(&self, queue: &wgpu::Queue, i: usize, b: &Body) {
        queue.write_buffer(
            &self.style,
            i as u64 * BODY_STRIDE,
            bytemuck::cast_slice(&pack_style(b)),
        );
    }
}
