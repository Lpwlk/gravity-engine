//! Physics: bodies, backends, live edits and diagnostics.

pub mod body;
pub mod cpu;
pub mod diagnostics;
pub mod ensemble;
pub mod gpu;
pub mod gpu_bodies;
pub mod kepler;
pub mod params;
pub mod presets;
pub mod stepper;
pub mod tree;

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use eframe::wgpu;
use glam::DVec3;
use rayon::prelude::*;

pub use body::Body;
pub use diagnostics::{Diagnostics, Sample};
pub use ensemble::{ChaosOptions, Ensemble};
pub use params::{BackendKind, Integrator, SimParams, Solver};

use cpu::{ADAPTIVE_MAX_BODIES, CpuEngine, RK4_MAX_BODIES};

/// The CPU backend records trail points between frames for systems up to this size. With
/// more bodies, one of them is nearly always turning, and points would come every step.
const TRACE_MAX_BODIES: usize = 16;
use gpu::{GpuEngine, GpuSnapshot, ReadbackTag};
use gpu_bodies::GpuBodies;

/// A live change to the system. Apply with [`Simulation::apply`]; it takes effect before the
/// next step on either backend.
#[derive(Clone, Debug)]
pub enum Edit {
    Mass(usize, f64),
    Position(usize, DVec3),
    Velocity(usize, DVec3),
    /// Add Δv to the body's current velocity.
    Kick(usize, DVec3),
    Remove(usize),
    Add(Body),
    Name(usize, String),
    Radius(usize, f32),
    Color(usize, [f32; 3]),
}

impl Edit {
    /// Edits that change the system's energy start a new drift baseline.
    fn changes_energy(&self) -> bool {
        !matches!(self, Self::Name(..) | Self::Radius(..) | Self::Color(..))
    }
}

// One per simulation, so the size difference between variants is irrelevant.
#[allow(clippy::large_enum_variant)]
enum Engine {
    Cpu {
        engine: CpuEngine,
        /// f32 copy of the state for the renderer, refreshed when the state changes.
        mirror: GpuBodies,
        mirror_dirty: bool,
    },
    Gpu(GpuEngine),
}

/// Simulations start far apart, so versions of different ones never match.
static NEXT_VERSION: AtomicU64 = AtomicU64::new(0);

pub struct Simulation {
    device: wgpu::Device,
    queue: wgpu::Queue,
    params: SimParams,
    /// Exact on the CPU backend; the latest read-back (plus optimistic edits) on the GPU one.
    bodies: Vec<Body>,
    /// Number of live bodies.
    alive: usize,
    /// Bodies with a drawn radius (the others are points).
    sized: Vec<usize>,
    /// Changes whenever anything the renderer draws may have moved or changed.
    version: u64,
    engine: Engine,
    /// Chaos view: perturbed copies that follow the CPU engine.
    ensemble: Option<Ensemble>,
    time: f64,
    steps: u64,
    /// Bumped by every energy-changing edit; read-backs requested before it are dropped.
    edit_tag: u64,
    diagnostics: Diagnostics,
    /// Measure diagnostics at the next opportunity even if the simulation is paused.
    diag_due: bool,
    frame: u64,
    last_readback_frame: u64,
    /// GPU backend: request a read-back every this many frames.
    pub readback_every: u32,
    /// Smallest trail detail worth recording between frames, in length units (≈ 1 pixel).
    pub trail_resolution: f64,
    /// Wall-clock physics budget per [`Self::advance`] call. `None` runs every requested step
    /// at once (tests, benchmarks); the app sets it so that no frame can stall the UI.
    pub frame_budget: Option<Duration>,
}

impl Simulation {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bodies: Vec<Body>,
        mut params: SimParams,
        backend: BackendKind,
    ) -> Self {
        if backend == BackendKind::Gpu {
            params.integrator = params.integrator.for_gpu();
        }
        let engine = Self::build_engine(device, queue, &bodies, backend);
        Self {
            device: device.clone(),
            queue: queue.clone(),
            params,
            readback_every: Self::default_readback_every(bodies.len()),
            alive: bodies.iter().filter(|b| b.alive).count(),
            sized: (0..bodies.len())
                .filter(|&i| bodies[i].radius > 0.0)
                .collect(),
            version: NEXT_VERSION.fetch_add(1 << 40, Ordering::Relaxed),
            bodies,
            engine,
            ensemble: None,
            time: 0.0,
            steps: 0,
            edit_tag: 0,
            diagnostics: Diagnostics::default(),
            diag_due: true,
            frame: 0,
            last_readback_frame: 0,
            frame_budget: None,
            trail_resolution: 0.0,
        }
    }

    fn default_readback_every(n: usize) -> u32 {
        (n / 32_768).clamp(1, 30) as u32
    }

    fn build_engine(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bodies: &[Body],
        kind: BackendKind,
    ) -> Engine {
        match kind {
            BackendKind::Cpu => Engine::Cpu {
                engine: {
                    let mut engine = CpuEngine::new(bodies);
                    engine.set_tracing(bodies.len() <= TRACE_MAX_BODIES);
                    engine
                },
                mirror: GpuBodies::from_bodies(device, queue, bodies),
                mirror_dirty: false,
            },
            BackendKind::Gpu => Engine::Gpu(GpuEngine::new(device, queue, bodies)),
        }
    }

    // ------------------------------------------------------------------- queries
    pub fn bodies(&self) -> &[Body] {
        &self.bodies
    }

    pub fn params(&self) -> &SimParams {
        &self.params
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    pub fn backend(&self) -> BackendKind {
        match self.engine {
            Engine::Cpu { .. } => BackendKind::Cpu,
            Engine::Gpu(_) => BackendKind::Gpu,
        }
    }

    /// Buffers the renderer draws from.
    pub fn gpu_bodies(&self) -> &GpuBodies {
        match &self.engine {
            Engine::Cpu { mirror, .. } => mirror,
            Engine::Gpu(g) => g.bodies(),
        }
    }

    /// Bodies to draw, and how many: the system itself, followed by the copies of the chaos
    /// view when it is on.
    pub fn scene(&self) -> (&GpuBodies, u32) {
        match &self.ensemble {
            Some(e) => (e.gpu_bodies(), e.count() as u32),
            None => (self.gpu_bodies(), self.len() as u32),
        }
    }

    pub fn ensemble(&self) -> Option<&Ensemble> {
        self.ensemble.as_ref()
    }

    /// Why the chaos view can't run on this system, if so.
    pub fn chaos_blocker(&self) -> Option<&'static str> {
        if self.backend() == BackendKind::Gpu {
            Some("Needs the CPU backend (exact f64 arithmetic)")
        } else if self.len() > ensemble::CHAOS_MAX_BODIES {
            Some("Only for systems of up to 16 bodies")
        } else {
            None
        }
    }

    /// Start (or restart) the chaos view from the current state, or stop it.
    pub fn set_chaos(&mut self, options: Option<ChaosOptions>) {
        let options = options.filter(|_| self.chaos_blocker().is_none());
        let (time, bodies) = (self.time, &self.bodies);
        self.ensemble =
            options.and_then(|o| Ensemble::new(&self.device, &self.queue, bodies, o, time));
        if let Engine::Cpu { engine, .. } = &mut self.engine {
            engine.log_steps(self.ensemble.is_some());
        }
        self.version += 1;
    }

    /// Switch the copies' colouring without restarting them.
    pub fn set_chaos_rainbow(&mut self, rainbow: bool) {
        if let Some(e) = &mut self.ensemble {
            e.set_rainbow(&self.queue, &self.bodies, rainbow);
            self.version += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// Number of bodies that haven't been removed.
    pub fn alive(&self) -> usize {
        self.alive
    }

    /// Indices of the bodies with a drawn radius.
    pub fn sized(&self) -> &[usize] {
        &self.sized
    }

    /// Identifies what [`Self::gpu_bodies`] holds: same version, same picture.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Pair interactions per force pass, or `None` with Barnes–Hut, where it varies.
    pub fn pairs(&self) -> Option<f64> {
        let n = self.len() as f64;
        match &self.engine {
            Engine::Gpu(_) if self.params.solver == Solver::BarnesHut => None,
            Engine::Gpu(g) => Some(n * g.sources() as f64),
            Engine::Cpu { .. } => Some(n * n),
        }
    }

    // ------------------------------------------------------------------- control
    pub fn set_params(&mut self, mut p: SimParams) {
        if self.backend() == BackendKind::Gpu {
            p.integrator = p.integrator.for_gpu();
        }
        if p.integrator == Integrator::Rk4 && self.bodies.len() > RK4_MAX_BODIES {
            p.integrator = Integrator::Yoshida4;
        }
        if self.bodies.len() > ADAPTIVE_MAX_BODIES {
            p.adaptive_eta = None;
        }
        if p.integrator != self.params.integrator || p.solver != self.params.solver {
            // A step in progress was built from the old integrator's sub-steps and sliced for
            // the old solver: restart cleanly.
            match &mut self.engine {
                Engine::Cpu { engine, .. } => engine.reset_step(),
                Engine::Gpu(g) => g.reset_step(),
            }
            self.new_epoch();
        }
        let tree_changed = p.solver == Solver::BarnesHut && p.theta != self.params.theta;
        if p.g != self.params.g || p.softening != self.params.softening || tree_changed {
            match &mut self.engine {
                Engine::Cpu { engine, .. } => engine.invalidate(),
                Engine::Gpu(g) => g.invalidate(),
            }
            self.new_epoch();
        }
        self.params = p;
    }

    fn new_epoch(&mut self) {
        self.edit_tag += 1;
        self.diagnostics.new_epoch();
        self.diag_due = true;
    }

    /// Move the state to the other backend. GPU → CPU does a blocking read-back.
    pub fn set_backend(&mut self, kind: BackendKind) {
        if kind == self.backend() {
            return;
        }
        self.sync();
        self.set_chaos(None);
        self.engine = Self::build_engine(&self.device, &self.queue, &self.bodies, kind);
        self.version += 1;
        if kind == BackendKind::Gpu {
            self.params.integrator = self.params.integrator.for_gpu();
        }
        // f32 ↔ f64 changes the energy at round-off level: start a fresh baseline.
        self.new_epoch();
    }

    /// Make [`Self::bodies`] exact (blocking on the GPU backend).
    pub fn sync(&mut self) {
        if let Engine::Gpu(g) = &mut self.engine {
            let tag = ReadbackTag {
                edit: self.edit_tag,
                time: self.time,
            };
            let (snap, (steps, elapsed)) = g.read_blocking(&self.params, tag);
            self.time += elapsed;
            self.steps += steps as u64;
            self.ingest(snap);
        }
    }

    pub fn apply(&mut self, edit: Edit) {
        let energy = edit.changes_energy();
        self.version += 1;
        let queue = &self.queue;
        match edit {
            Edit::Mass(i, m) => {
                let b = &mut self.bodies[i];
                b.mass = m.max(0.0);
                match &mut self.engine {
                    Engine::Cpu { engine, .. } => engine.set_mass(i, b.mass),
                    Engine::Gpu(g) => g.set_mass(i, b.active_mass()),
                }
            }
            Edit::Position(i, p) => {
                self.bodies[i].pos = p;
                match &mut self.engine {
                    Engine::Cpu { engine, .. } => engine.set_pos(i, p),
                    Engine::Gpu(g) => g.set_pos(i, p),
                }
            }
            Edit::Velocity(i, v) => {
                self.bodies[i].vel = v;
                match &mut self.engine {
                    Engine::Cpu { engine, .. } => engine.set_vel(i, v),
                    Engine::Gpu(g) => g.set_vel(i, v),
                }
            }
            Edit::Kick(i, dv) => {
                self.bodies[i].vel += dv;
                match &mut self.engine {
                    Engine::Cpu { engine, .. } => engine.set_vel(i, self.bodies[i].vel),
                    // Relative on the GPU too, so it acts on the exact current velocity.
                    Engine::Gpu(g) => g.kick(i, dv),
                }
            }
            Edit::Remove(i) => {
                self.alive -= usize::from(self.bodies[i].alive);
                self.bodies[i].alive = false;
                match &mut self.engine {
                    Engine::Cpu { engine, .. } => engine.remove(i),
                    Engine::Gpu(g) => g.remove(i),
                }
            }
            Edit::Add(b) => {
                match &mut self.engine {
                    Engine::Cpu { engine, mirror, .. } => {
                        engine.push(&b);
                        if self.bodies.len() + 1 > mirror.capacity as usize {
                            let mut all = self.bodies.clone();
                            all.push(b.clone());
                            *mirror = GpuBodies::from_bodies(&self.device, queue, &all);
                        } else {
                            mirror.write_style(queue, self.bodies.len(), &b);
                        }
                    }
                    Engine::Gpu(g) => g.add(&b),
                }
                self.alive += usize::from(b.alive);
                if b.radius > 0.0 {
                    self.sized.push(self.bodies.len());
                }
                self.bodies.push(b);
                // set_params enforces the RK4 and adaptive-step size limits.
                let limited = (self.params.integrator == Integrator::Rk4
                    && self.bodies.len() > RK4_MAX_BODIES)
                    || (self.params.adaptive_eta.is_some()
                        && self.bodies.len() > ADAPTIVE_MAX_BODIES);
                if limited {
                    self.set_params(self.params);
                }
            }
            Edit::Name(i, name) => self.bodies[i].name = name,
            Edit::Radius(i, r) => {
                self.bodies[i].radius = r.max(0.0);
                self.sized.retain(|&k| k != i);
                if r > 0.0 {
                    self.sized.push(i);
                }
                self.gpu_bodies().write_style(queue, i, &self.bodies[i]);
            }
            Edit::Color(i, c) => {
                self.bodies[i].color = c;
                self.gpu_bodies().write_style(queue, i, &self.bodies[i]);
            }
        }
        if let Some(e) = &self.ensemble {
            if energy {
                // The copies no longer match the original: start over from here.
                self.set_chaos(Some(*e.options()));
            } else {
                e.restyle(&self.queue, &self.bodies);
            }
        }
        if energy {
            if let Engine::Cpu { mirror_dirty, .. } = &mut self.engine {
                *mirror_dirty = true;
            }
            self.new_epoch();
        }
    }

    /// Advance up to `max_steps` steps within [`Self::frame_budget`], apply pending edits and
    /// refresh diagnostics. Returns the number of steps completed: a step too large for one
    /// frame is spread over several calls.
    pub fn advance(&mut self, max_steps: u32) -> u32 {
        self.advance_for(max_steps, f64::INFINITY)
    }

    /// Like [`Self::advance`], but also stop once `max_time` of simulated time has elapsed
    /// (pacing by simulated time, which suits adaptive steps).
    pub fn advance_for(&mut self, max_steps: u32, max_time: f64) -> u32 {
        self.frame += 1;
        let p = self.params;
        let secs = self.frame_budget.map(|d| d.as_secs_f64());

        match &mut self.engine {
            Engine::Cpu {
                engine,
                mirror,
                mirror_dirty,
            } => {
                engine.set_trace_resolution(self.trail_resolution);
                let max_steps = match (&self.ensemble, secs) {
                    (Some(e), Some(secs)) => max_steps.min(e.affordable_steps(secs)),
                    _ => max_steps,
                };
                let was_mid_step = !engine.at_boundary();
                let budget = secs.map_or(f64::INFINITY, |s| engine.rate() * s);
                let (done, elapsed) = engine.advance(&p, max_steps, budget, max_time);
                self.time += elapsed;
                self.steps += done as u64;
                if done > 0 || was_mid_step || !engine.at_boundary() {
                    for (b, (x, v)) in self
                        .bodies
                        .iter_mut()
                        .zip(engine.pos.iter().zip(&engine.vel))
                    {
                        b.pos = *x;
                        b.vel = *v;
                    }
                    *mirror_dirty = true;
                }
                if *mirror_dirty {
                    self.version += 1;
                    mirror.upload_state(&self.queue, &self.bodies);
                    *mirror_dirty = false;
                }
                if let Some(e) = &mut self.ensemble {
                    e.follow(
                        &self.queue,
                        &p,
                        &engine.take_steps(),
                        &self.bodies,
                        self.time,
                    );
                }
                if done > 0 || self.diag_due {
                    // Only measure when the potential comes for free (or the system is tiny).
                    let potential = if p.integrator == Integrator::Rk4 && engine.at_boundary() {
                        Some(engine.potential_now(&p))
                    } else {
                        engine.potential()
                    };
                    if let Some(potential) = potential {
                        let sample = diagnostics::measure(self.time, &self.bodies, potential);
                        self.diagnostics.record(sample);
                        self.diag_due = false;
                    }
                }
                done
            }
            Engine::Gpu(g) => {
                let due = max_steps > 0 || self.diag_due;
                let readback = (due
                    && self.frame - self.last_readback_frame >= self.readback_every as u64)
                    .then_some(ReadbackTag {
                        edit: self.edit_tag,
                        time: self.time,
                    });
                let budget = secs.map(|s| g.rate() * s);
                // Fixed steps on the GPU: a time target is a step count.
                let max_steps = if max_time.is_finite() {
                    max_steps.min((max_time / p.dt.abs()).ceil().min(u32::MAX as f64) as u32)
                } else {
                    max_steps
                };
                let idle = !g.reading_back();
                let (done, elapsed) = g.advance(&p, max_steps, budget, readback);
                self.version += u64::from(g.take_moved());
                self.time += elapsed;
                self.steps += done as u64;
                // Keep asking until a copy was really taken: large steps span many frames, and
                // most frames have no step boundary to take it at.
                if idle && g.reading_back() {
                    self.last_readback_frame = self.frame;
                }
                if let Some(snap) = g.poll() {
                    self.ingest(snap);
                }
                done
            }
        }
    }

    /// Trail points recorded between frames since the last call (oldest first), one
    /// `(x, y, z, alive)` per body each. `None`: the renderer samples trails itself, once per frame.
    pub fn take_trail_points(&mut self) -> Option<Vec<Vec<[f32; 4]>>> {
        match &mut self.engine {
            Engine::Cpu { engine, .. } => {
                let tracing = self.bodies.len() <= TRACE_MAX_BODIES;
                if !tracing {
                    engine.set_tracing(false);
                }
                engine.take_trace()
            }
            Engine::Gpu(_) => None,
        }
    }

    /// Measured throughput of the active backend, in pair interactions per second.
    pub fn throughput(&self) -> f64 {
        match &self.engine {
            Engine::Cpu { engine, .. } => engine.rate(),
            Engine::Gpu(g) => g.rate(),
        }
    }

    /// Barnes–Hut interaction lists of the last batch of groups: (cells, leaves) per group.
    /// Blocking; for tuning and tests.
    pub fn tree_lists(&self) -> Vec<[u32; 2]> {
        match &self.engine {
            Engine::Gpu(g) => g.tree().map_or(vec![], |t| t.list_lengths(&self.queue)),
            Engine::Cpu { .. } => vec![],
        }
    }

    fn ingest(&mut self, s: GpuSnapshot) {
        if s.tag.edit != self.edit_tag {
            return; // an edit happened after this copy was taken; `bodies` is already newer
        }
        let to_d = |a: &[f32; 4]| DVec3::new(a[0] as f64, a[1] as f64, a[2] as f64);
        self.bodies
            .par_iter_mut()
            .zip(s.pos.par_iter().zip(&s.vel))
            .with_min_len(4096)
            .for_each(|(b, (p, v))| {
                b.pos = to_d(p);
                b.vel = to_d(v);
            });
        if let Engine::Gpu(g) = &mut self.engine {
            g.set_frame(&self.bodies);
        }
        if s.pos.len() == self.bodies.len() {
            let potential: Vec<f64> = s.acc.par_iter().map(|a| a[3] as f64).collect();
            self.diagnostics
                .record(diagnostics::measure(s.tag.time, &self.bodies, &potential));
            self.diag_due = false;
        }
    }
}
