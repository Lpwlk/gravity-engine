//! Chaos view: many slightly perturbed copies of a small system, run next to the original.
//!
//! In every copy one body starts a tiny distance from where it really is. In a regular system
//! the copies stay together; in a chaotic one the distance grows exponentially, at the rate of
//! the largest Lyapunov exponent, until the copies have nothing in common.
//!
//! Copies replay the *same sequence of time steps* as the original, so that integration errors
//! cancel out and the difference shows the perturbation alone. A copy only subdivides a step
//! when it has a close encounter of its own that the step is too coarse for.

use std::time::Instant;

use eframe::wgpu;
use glam::DVec3;
use rayon::prelude::*;

use super::body::{Body, centre_of_mass};
use super::cpu::CpuEngine;
use super::gpu_bodies::{GpuBodies, pack_pos, pack_style, pack_vel};
use super::params::SimParams;

/// Largest system the chaos view accepts.
pub const CHAOS_MAX_BODIES: usize = 16;
/// Copies are compared individually in the plot up to this many.
pub const TRACKED: usize = 24;
/// A copy never splits one step of the original into more than this.
const MAX_SUBDIVISION: f64 = 4096.0;
const HISTORY: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChaosOptions {
    pub copies: usize,
    /// Largest initial offset, relative to the size of the system. Copies are spread evenly
    /// between minus and plus this.
    pub amplitude: f64,
    /// Colour copies by their offset (a rainbow) rather than like the original's bodies.
    pub rainbow: bool,
}

impl Default for ChaosOptions {
    fn default() -> Self {
        Self {
            copies: 200,
            amplitude: 1e-4,
            rainbow: true,
        }
    }
}

/// Distances between the copies and the original at one time, relative to the system's size.
#[derive(Clone, Copy, Debug)]
pub struct Divergence {
    pub t: f64,
    pub median: f64,
    /// 10th and 90th percentiles.
    pub low: f64,
    pub high: f64,
    pub tracked: [f32; TRACKED],
}

pub struct Ensemble {
    copies: Vec<CpuEngine>,
    options: ChaosOptions,
    start: f64,
    size: f64,
    pub history: Vec<Divergence>,
    /// Record one frame in `stride`; doubles each time the history fills up.
    stride: u32,
    skipped: u32,
    /// The original's bodies, then those of each copy.
    gpu: GpuBodies,
    /// Measured seconds per step of the original (all copies together).
    step_cost: f64,
}

impl Ensemble {
    /// `None` when the system is too large, or has nothing to perturb.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bodies: &[Body],
        options: ChaosOptions,
        t: f64,
    ) -> Option<Self> {
        let live = || bodies.iter().filter(|b| b.alive);
        if bodies.len() > CHAOS_MAX_BODIES || live().count() < 2 {
            return None;
        }
        let (com, _) = centre_of_mass(bodies);
        let size = (live().map(|b| (b.pos - com).length_squared()).sum::<f64>()
            / live().count() as f64)
            .sqrt();
        // The last live body: a planet rather than the Sun, the intruder rather than the trio.
        let target = bodies.iter().rposition(|b| b.alive)?;
        let direction = DVec3::new(1.0, 1.0, 0.0).normalize();
        let copies = (0..options.copies.max(1))
            .map(|k| {
                let mut b = bodies.to_vec();
                b[target].pos += direction * (options.amplitude * size * offset(k, options.copies));
                CpuEngine::new(&b)
            })
            .collect();
        let this = Self {
            gpu: GpuBodies::new(device, ((options.copies + 1) * bodies.len()) as u32),
            copies,
            options,
            start: t,
            size: if size > 0.0 { size } else { 1.0 },
            history: Vec::new(),
            stride: 1,
            skipped: 0,
            step_cost: 0.0,
        };
        this.restyle(queue, bodies);
        this.upload(queue, bodies);
        Some(this)
    }

    pub fn options(&self) -> &ChaosOptions {
        &self.options
    }

    pub fn gpu_bodies(&self) -> &GpuBodies {
        &self.gpu
    }

    /// Bodies in [`Self::gpu_bodies`].
    pub fn count(&self) -> usize {
        self.copies.iter().map(CpuEngine::len).sum::<usize>()
            + self.copies.first().map_or(0, CpuEngine::len)
    }

    /// How many steps of the original fit in `secs` of computing.
    pub fn affordable_steps(&self, secs: f64) -> u32 {
        if self.step_cost > 0.0 {
            (secs / self.step_cost).clamp(1.0, 1e6) as u32
        } else {
            32
        }
    }

    pub fn set_rainbow(&mut self, queue: &wgpu::Queue, bodies: &[Body], rainbow: bool) {
        self.options.rainbow = rainbow;
        self.restyle(queue, bodies);
    }

    /// Upload colours and radii.
    pub fn restyle(&self, queue: &wgpu::Queue, bodies: &[Body]) {
        let n = self.copies.len();
        // Additive blending: many copies in one place should look about as bright as one body.
        let dim = (8.0 / n as f32).clamp(0.02, 0.6);
        let mut style: Vec<[f32; 4]> = bodies.iter().map(pack_style).collect();
        for k in 0..n {
            style.extend(bodies.iter().map(|b| {
                let c = if self.options.rainbow {
                    rainbow((k as f32 + 0.5) / n as f32)
                } else {
                    b.color
                };
                [c[0] * dim, c[1] * dim, c[2] * dim, 0.5 * b.radius]
            }));
        }
        queue.write_buffer(&self.gpu.style, 0, bytemuck::cast_slice(&style));
    }

    fn upload(&self, queue: &wgpu::Queue, bodies: &[Body]) {
        let mut pos: Vec<[f32; 4]> = bodies.iter().map(pack_pos).collect();
        let mut vel: Vec<[f32; 4]> = bodies.iter().map(pack_vel).collect();
        for c in &self.copies {
            for ((x, v), b) in c.pos.iter().zip(&c.vel).zip(bodies) {
                pos.push([x.x as f32, x.y as f32, x.z as f32, b.active_mass() as f32]);
                let alive = if b.alive { 1.0 } else { 0.0 };
                vel.push([v.x as f32, v.y as f32, v.z as f32, alive]);
            }
        }
        queue.write_buffer(&self.gpu.pos, 0, bytemuck::cast_slice(&pos));
        queue.write_buffer(&self.gpu.vel, 0, bytemuck::cast_slice(&vel));
    }

    /// Advance every copy through the `steps` the original just took, arriving at `bodies` at
    /// time `t`.
    pub fn follow(
        &mut self,
        queue: &wgpu::Queue,
        p: &SimParams,
        steps: &[f64],
        bodies: &[Body],
        t: f64,
    ) {
        if steps.is_empty() {
            return;
        }
        let started = Instant::now();
        self.copies.par_iter_mut().for_each(|c| {
            for &h in steps {
                let need = c.next_dt(&SimParams { dt: h, ..*p }).abs();
                let split = if need < 0.5 * h.abs() {
                    (h.abs() / need).ceil().min(MAX_SUBDIVISION)
                } else {
                    1.0
                };
                let p = SimParams {
                    dt: h / split,
                    adaptive_eta: None,
                    ..*p
                };
                c.step(&p, split as u32);
            }
        });
        let cost = started.elapsed().as_secs_f64() / steps.len() as f64;
        self.step_cost = if self.step_cost > 0.0 {
            0.8 * self.step_cost + 0.2 * cost
        } else {
            cost
        };
        self.upload(queue, bodies);

        self.skipped += 1;
        if self.skipped < self.stride {
            return;
        }
        self.skipped = 0;
        let distances = self.distances(bodies);
        let mut tracked = [0.0; TRACKED];
        for (k, d) in tracked.iter_mut().enumerate() {
            *d = distances[k * distances.len() / TRACKED] as f32;
        }
        let mut sorted = distances;
        sorted.sort_by(f64::total_cmp);
        let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
        if self.history.len() >= HISTORY {
            let mut k = 0;
            self.history.retain(|_| {
                k += 1;
                k % 2 == 1
            });
            self.stride *= 2;
        }
        self.history.push(Divergence {
            t,
            median: at(0.5),
            low: at(0.1),
            high: at(0.9),
            tracked,
        });
    }

    /// Rms distance of each copy's bodies from the original's, relative to the system's size.
    pub fn distances(&self, bodies: &[Body]) -> Vec<f64> {
        let live = bodies.iter().filter(|b| b.alive).count().max(1) as f64;
        self.copies
            .iter()
            .map(|c| {
                let sum: f64 = bodies
                    .iter()
                    .zip(&c.pos)
                    .filter(|(b, _)| b.alive)
                    .map(|(b, x)| (b.pos - *x).length_squared())
                    .sum();
                (sum / live).sqrt() / self.size
            })
            .collect()
    }

    /// Estimate of the largest Lyapunov exponent: the slope of ln(median distance) against
    /// time, up to the moment the copies are no longer close together. `None` until the
    /// distance has grown enough to tell.
    pub fn lyapunov(&self) -> Option<f64> {
        let points: Vec<(f64, f64)> = self
            .history
            .iter()
            .take_while(|d| d.median < 0.03)
            .filter(|d| d.median > 0.0)
            .map(|d| ((d.t - self.start).abs(), d.median.ln()))
            .collect();
        if points.len() < 20 {
            return None;
        }
        // Compare whole stretches after the start: a single jump at the beginning, as phases
        // slip, isn't sustained growth.
        let quarter = points.len() / 4;
        let mean = |p: &[(f64, f64)]| p.iter().map(|p| p.1).sum::<f64>() / p.len() as f64;
        if mean(&points[3 * quarter..]) - mean(&points[quarter..2 * quarter]) < 0.7 {
            return None;
        }
        let n = points.len() as f64;
        let (mx, my) = points
            .iter()
            .fold((0.0, 0.0), |(a, b), p| (a + p.0 / n, b + p.1 / n));
        let (sxy, sxx) = points.iter().fold((0.0, 0.0), |(a, b), p| {
            (a + (p.0 - mx) * (p.1 - my), b + (p.0 - mx).powi(2))
        });
        (sxx > 0.0).then(|| sxy / sxx)
    }
}

/// Relative offset of copy `k` of `n`, evenly spread over (−1, 1) and never 0.
fn offset(k: usize, n: usize) -> f64 {
    let s = 2.0 * (k as f64 + 0.5) / n.max(1) as f64 - 1.0;
    if s == 0.0 { 1.0 } else { s }
}

/// Red to violet, linear RGB.
fn rainbow(t: f32) -> [f32; 3] {
    let h = 0.8 * t * 6.0;
    let channel = |shift: f32| {
        let k = (h + shift).rem_euclid(6.0);
        ((k - 3.0).abs() - 1.0).clamp(0.0, 1.0).powf(1.8)
    };
    [channel(0.0), channel(4.0), channel(2.0)]
}
