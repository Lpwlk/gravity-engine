//! f32 compute-shader backend.
//!
//! State lives in [`GpuBodies`] and never leaves the GPU during normal stepping. Live edits are
//! queued as small [`Op`]s and applied by a compute pass at the start of the next submission,
//! so a kick or a mass change costs a 32-byte upload, not a re-upload of the system. The UI gets
//! its view of the state from throttled, asynchronous read-backs.
//!
//! Work per frame is bounded: the [`Stepper`] slices steps into force chunks sized from the
//! measured GPU throughput, and no new steps are queued while earlier ones are still running.
//! The GPU queue is shared with the UI, so this is what keeps the window responsive.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use glam::DVec3;

use super::body::Body;
use super::cpu::sub_steps;
use super::gpu_bodies::{BODY_STRIDE, GpuBodies, pack_pos, pack_vel};
use super::params::{SimParams, Solver};
use super::stepper::{Action, Phase, Stepper, Work};
use super::tree::{Dispatch, TreeSolver};

const WORKGROUP: u32 = 256;
/// Cost of one dispatch, in pair interactions (a few µs of fixed overhead).
const OVERHEAD: f64 = 1e5;
/// Submissions allowed in flight before stepping pauses for a frame.
const MAX_IN_FLIGHT: u32 = 2;
/// Assumed throughput until the first measurement.
const INITIAL_RATE: f64 = 5e9;

/// One recorded action; the numbers are parameter slots.
enum Cmd {
    KickDrift(u32),
    Force(u32),
    Tree(Vec<Dispatch>),
}

/// Centre and typical size of the bulk of the system: medians over a sample of the bodies, so
/// a few distant escapers don't matter.
fn frame_of(bodies: &[Body]) -> (DVec3, f64) {
    let stride = (bodies.len() / 2048).max(1);
    let sample: Vec<DVec3> = bodies
        .iter()
        .step_by(stride)
        .filter(|b| b.alive)
        .map(|b| b.pos)
        .collect();
    if sample.is_empty() {
        return (DVec3::ZERO, 1.0);
    }
    let median = |mut v: Vec<f64>| {
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f64::total_cmp).1
    };
    let axis = |k: usize| median(sample.iter().map(|p| p[k]).collect());
    let centre = DVec3::new(axis(0), axis(1), axis(2));
    let size = median(sample.iter().map(|p| (*p - centre).length()).collect());
    (centre, if size > 0.0 { size } else { 1.0 })
}

/// Must match `Params` in nbody.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct StepParams {
    kick1: f32,
    drift: f32,
    kick2: f32,
    g: f32,
    eps2: f32,
    n: u32,
    n_ops: u32,
    /// Force passes add the pull of source bodies `first..end`.
    first: u32,
    end: u32,
    /// Bodies `0..n_kick` get the closing kick: those that were there when the step started.
    n_kick: u32,
    /// Sources are bodies `0..n_src`; everything after them is massless.
    n_src: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Op {
    kind: u32,
    index: u32,
    _pad: [u32; 2],
    value: [f32; 4],
}

// Must match the OP_* constants in nbody.wgsl.
const OP_SET_POS: u32 = 0;
const OP_SET_VEL: u32 = 1;
const OP_KICK: u32 = 2;
const OP_SET_MASS: u32 = 3;
const OP_SET_ALIVE: u32 = 4;
const OP_WRITE_POS: u32 = 5;
const OP_WRITE_VEL: u32 = 6;

fn v4(v: DVec3, w: f32) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w]
}

/// Identifies a read-back so the simulation can drop it if an edit happened in between.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadbackTag {
    pub edit: u64,
    pub time: f64,
}

/// A copy of the GPU state as of some submission.
pub struct GpuSnapshot {
    pub pos: Vec<[f32; 4]>,
    pub vel: Vec<[f32; 4]>,
    /// `xyz` acceleration, `w` specific potential φ.
    pub acc: Vec<[f32; 4]>,
    pub tag: ReadbackTag,
}

const IDLE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

struct Readback {
    buffer: wgpu::Buffer,
    capacity: u32,
    state: Arc<AtomicU8>,
    count: u32,
    tag: ReadbackTag,
}

impl Readback {
    fn new(device: &wgpu::Device, capacity: u32) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: 3 * capacity.max(1) as u64 * BODY_STRIDE,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            capacity: capacity.max(1),
            state: Arc::new(AtomicU8::new(IDLE)),
            count: 0,
            tag: ReadbackTag { edit: 0, time: 0.0 },
        }
    }
}

/// Measures GPU throughput (cost units per second), which turns the frame budget into work.
///
/// With timestamp queries the GPU reports how long each physics pass really took. Without
/// them only completion callbacks remain, and those fire when the host polls (once per frame),
/// so every batch would look a whole frame long. Rates computed from that collapse whenever
/// the budget is shorter than a frame. The fallback therefore never computes a rate from
/// callback times: it lowers the estimate only when a batch is still running a frame later,
/// and raises it when the budget was the limit and the GPU kept up.
struct Timer {
    in_flight: Arc<AtomicU32>,
    rate: f64,
    clock: Option<GpuClock>,
    /// Fallback: whether the last batch was cut short by the budget.
    last_limited: Option<bool>,
}

struct GpuClock {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    /// Read-back ring for resolved timestamps: (buffer, state, cost of the measured pass).
    slots: Vec<(wgpu::Buffer, Arc<AtomicU8>, f64)>,
    ns_per_tick: f64,
}

impl Timer {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let clock = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuClock {
                queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("nbody.timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nbody.timestamps.resolve"),
                    size: 2 * wgpu::QUERY_SIZE as u64,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                slots: (0..4)
                    .map(|_| {
                        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("nbody.timestamps.read"),
                            size: 2 * wgpu::QUERY_SIZE as u64,
                            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        (buffer, Arc::new(AtomicU8::new(IDLE)), 0.0)
                    })
                    .collect(),
                ns_per_tick: queue.get_timestamp_period() as f64,
            });
        Self {
            in_flight: Arc::new(AtomicU32::new(0)),
            // Conservative until measured; converges within a few frames.
            rate: INITIAL_RATE,
            clock,
            last_limited: None,
        }
    }

    /// A free read-back slot for this submission's timestamps, if timing is available.
    fn free_slot(&self) -> Option<usize> {
        let clock = self.clock.as_ref()?;
        clock
            .slots
            .iter()
            .position(|(_, state, _)| state.load(Ordering::Acquire) == IDLE)
    }

    /// Timestamps for one pass of a submission: `first` starts the clock, `last` stops it.
    fn timestamp_writes(
        &self,
        first: bool,
        last: bool,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.clock
            .as_ref()
            .map(|c| wgpu::ComputePassTimestampWrites {
                query_set: &c.queries,
                beginning_of_pass_write_index: first.then_some(0),
                end_of_pass_write_index: last.then_some(1),
            })
    }

    fn resolve(&self, enc: &mut wgpu::CommandEncoder, slot: usize) {
        let c = self.clock.as_ref().expect("slot implies clock");
        enc.resolve_query_set(&c.queries, 0..2, &c.resolve, 0);
        enc.copy_buffer_to_buffer(
            &c.resolve,
            0,
            &c.slots[slot].0,
            0,
            2 * wgpu::QUERY_SIZE as u64,
        );
    }

    /// After the submission: track it, and start reading its timestamps back.
    fn submitted(&mut self, queue: &wgpu::Queue, slot: Option<usize>, cost: f64, limited: bool) {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        let in_flight = self.in_flight.clone();
        queue.on_submitted_work_done(move || {
            in_flight.fetch_sub(1, Ordering::AcqRel);
        });
        if let (Some(clock), Some(k)) = (&mut self.clock, slot) {
            let (buffer, state, slot_cost) = &mut clock.slots[k];
            *slot_cost = cost;
            state.store(PENDING, Ordering::Release);
            let state = state.clone();
            buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
            });
        } else if self.clock.is_none() {
            self.last_limited = Some(limited);
        }
    }

    /// Fold finished measurements into `rate` (call after polling the device).
    fn update(&mut self) {
        match &mut self.clock {
            Some(clock) => {
                for (buffer, state, cost) in &mut clock.slots {
                    match state.load(Ordering::Acquire) {
                        READY => {
                            let ticks = buffer.slice(..).get_mapped_range().ok().map(|view| {
                                let t: &[u64] = bytemuck::cast_slice(&view);
                                t[1].saturating_sub(t[0])
                            });
                            buffer.unmap();
                            state.store(IDLE, Ordering::Release);
                            let secs = ticks.unwrap_or(0) as f64 * clock.ns_per_tick * 1e-9;
                            if *cost > 1e5 && secs > 2e-5 {
                                self.rate = 0.7 * self.rate + 0.3 * (*cost / secs);
                            }
                        }
                        FAILED => state.store(IDLE, Ordering::Release),
                        _ => {}
                    }
                }
            }
            None => {
                if let Some(limited) = self.last_limited.take() {
                    if self.in_flight.load(Ordering::Acquire) > 0 {
                        self.rate *= 0.85; // still busy a frame later: asked too much
                    } else if limited {
                        self.rate *= 1.15; // kept up, and the budget was the limit: ask more
                    }
                }
            }
        }
    }
}

struct Pipelines {
    layout: wgpu::BindGroupLayout,
    kick_drift: wgpu::ComputePipeline,
    force_kick: wgpu::ComputePipeline,
    apply_ops: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("../shaders/nbody.wgsl"));
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nbody"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(size_of::<StepParams>() as u64),
                    },
                    count: None,
                },
                storage(1, false),
                storage(2, false),
                storage(3, false),
                storage(4, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nbody"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            kick_drift: pipeline("kick_drift"),
            force_kick: pipeline("force_kick"),
            apply_ops: pipeline("apply_ops"),
            layout,
        }
    }
}

pub struct GpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: Pipelines,
    bodies: GpuBodies,
    count: u32,
    /// One past the last body with mass. Test particles listed after it only feel forces, so
    /// direct summation costs `count × massive`.
    massive: u32,
    /// Barnes–Hut, created when first used.
    tree: Option<TreeSolver>,
    frame: (DVec3, f64),
    solver: Solver,
    /// Positions or velocities changed since the last [`Self::take_moved`].
    moved: bool,
    acc: wgpu::Buffer,
    params: wgpu::Buffer,
    param_slots: u32,
    slot_stride: u64,
    ops: wgpu::Buffer,
    ops_capacity: u32,
    pending: Vec<Op>,
    bind_group: wgpu::BindGroup,
    /// `acc` matches the current positions, masses, G and ε.
    fresh: bool,
    /// An edit invalidated `acc`: refresh it at the next step boundary.
    needs_init: bool,
    stepper: Stepper,
    /// Time step and body count of the step in progress, fixed until it completes: dt may be
    /// edited and bodies added while a step is spread over several frames.
    step_dt: f64,
    step_count: u32,
    timer: Timer,
    readback: Readback,
}

impl GpuEngine {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, bodies: &[Body]) -> Self {
        let pipes = Pipelines::new(device);
        let gpu_bodies = GpuBodies::from_bodies(device, queue, bodies);
        let slot_stride = (size_of::<StepParams>() as u64)
            .next_multiple_of(device.limits().min_uniform_buffer_offset_alignment as u64);
        let param_slots = 16;
        let params = Self::params_buffer(device, param_slots, slot_stride);
        let ops_capacity = 256;
        let ops = Self::ops_buffer(device, ops_capacity);
        let acc = Self::acc_buffer(device, gpu_bodies.capacity);
        let bind_group = Self::bind_group(device, &pipes.layout, &params, &gpu_bodies, &acc, &ops);
        Self {
            readback: Readback::new(device, gpu_bodies.capacity),
            device: device.clone(),
            queue: queue.clone(),
            pipes,
            count: bodies.len() as u32,
            massive: bodies
                .iter()
                .rposition(|b| b.active_mass() > 0.0)
                .map_or(0, |i| i as u32 + 1),
            tree: None,
            frame: frame_of(bodies),
            solver: Solver::Direct,
            moved: true,
            bodies: gpu_bodies,
            acc,
            params,
            param_slots,
            slot_stride,
            ops,
            ops_capacity,
            pending: Vec::new(),
            bind_group,
            fresh: false,
            needs_init: true,
            stepper: Stepper::default(),
            step_dt: 0.0,
            step_count: 0,
            timer: Timer::new(device, queue),
        }
    }

    fn params_buffer(device: &wgpu::Device, slots: u32, stride: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nbody.params"),
            size: slots as u64 * stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn ops_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nbody.ops"),
            size: capacity as u64 * size_of::<Op>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn acc_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nbody.acc"),
            size: capacity as u64 * BODY_STRIDE,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        bodies: &GpuBodies,
        acc: &wgpu::Buffer,
        ops: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nbody"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: params,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<StepParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bodies.pos.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bodies.vel.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: acc.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ops.as_entire_binding(),
                },
            ],
        })
    }

    fn rebind(&mut self) {
        self.bind_group = Self::bind_group(
            &self.device,
            &self.pipes.layout,
            &self.params,
            &self.bodies,
            &self.acc,
            &self.ops,
        );
    }

    pub fn bodies(&self) -> &GpuBodies {
        &self.bodies
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    /// Cost units per second the GPU sustains (measured).
    pub fn rate(&self) -> f64 {
        self.timer.rate
    }

    /// Bodies that take part as sources in direct summation (see [`SimParams::solver`]).
    pub fn sources(&self) -> u32 {
        self.massive
    }

    /// Whether anything visible changed since the last call. A force pass alone, which can
    /// take many frames, moves nothing.
    pub fn take_moved(&mut self) -> bool {
        std::mem::take(&mut self.moved)
    }

    pub fn tree(&self) -> Option<&TreeSolver> {
        self.tree.as_ref()
    }

    /// Tell the tree sort where the bodies are now.
    pub fn set_frame(&mut self, bodies: &[Body]) {
        self.frame = frame_of(bodies);
        if let Some(t) = &mut self.tree {
            t.set_frame(self.frame.0, self.frame.1);
        }
    }

    /// Forget cached forces (G or ε changed).
    pub fn invalidate(&mut self) {
        self.fresh = false;
        self.needs_init = true;
    }

    /// Abandon a step in progress (the integrator changed).
    pub fn reset_step(&mut self) {
        self.stepper.reset();
        self.invalidate();
    }

    // ---------------------------------------------------------------- live edits
    fn op(&mut self, kind: u32, index: usize, value: [f32; 4]) {
        self.pending.push(Op {
            kind,
            index: index as u32,
            _pad: [0; 2],
            value,
        });
    }

    pub fn set_pos(&mut self, i: usize, p: DVec3) {
        self.op(OP_SET_POS, i, v4(p, 0.0));
        self.invalidate();
    }

    pub fn set_vel(&mut self, i: usize, v: DVec3) {
        self.op(OP_SET_VEL, i, v4(v, 0.0));
    }

    pub fn kick(&mut self, i: usize, dv: DVec3) {
        self.op(OP_KICK, i, v4(dv, 0.0));
    }

    pub fn set_mass(&mut self, i: usize, gravitating_mass: f64) {
        self.op(OP_SET_MASS, i, [gravitating_mass as f32, 0.0, 0.0, 0.0]);
        if gravitating_mass > 0.0 {
            self.massive = self.massive.max(i as u32 + 1);
        }
        self.invalidate();
    }

    pub fn remove(&mut self, i: usize) {
        self.op(OP_SET_MASS, i, [0.0; 4]);
        self.op(OP_SET_ALIVE, i, [0.0; 4]);
        self.invalidate();
    }

    /// Append a body, growing the buffers on the GPU (no read-back) when full.
    pub fn add(&mut self, b: &Body) {
        let i = self.count;
        if i >= self.bodies.capacity {
            let mut enc = self.device.create_command_encoder(&Default::default());
            self.bodies = self.bodies.grown(&self.device, &mut enc, self.count, i + 1);
            // Mid-step, `acc` holds the partial force sums of the chunks done so far.
            let acc = Self::acc_buffer(&self.device, self.bodies.capacity);
            enc.copy_buffer_to_buffer(&self.acc, 0, &acc, 0, i as u64 * BODY_STRIDE);
            self.queue.submit([enc.finish()]);
            self.acc = acc;
            self.rebind();
        }
        self.count += 1;
        if b.active_mass() > 0.0 {
            self.massive = self.count;
        }
        self.bodies.write_style(&self.queue, i as usize, b);
        self.op(OP_WRITE_POS, i as usize, pack_pos(b));
        self.op(OP_WRITE_VEL, i as usize, pack_vel(b));
        self.invalidate();
    }

    // ------------------------------------------------------------------ stepping
    /// Apply pending edits and advance up to `max_steps` steps within `budget` cost units
    /// (`None`: unlimited, and no in-flight cap). If `readback` is set, none is in flight and
    /// this frame reaches a step boundary, the state is copied out there for [`Self::poll`],
    /// even if the frame's work goes on into the next step.
    /// Everything goes in one submission. Returns the completed steps and the simulated time
    /// they covered.
    pub fn advance(
        &mut self,
        p: &SimParams,
        max_steps: u32,
        budget: Option<f64>,
        readback: Option<ReadbackTag>,
    ) -> (u32, f64) {
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.timer.update();
        let n = self.count;
        let subs = sub_steps(p.integrator.for_gpu());
        let busy =
            budget.is_some() && self.timer.in_flight.load(Ordering::Acquire) >= MAX_IN_FLIGHT;
        let tree = p.solver == Solver::BarnesHut;
        if self.solver != p.solver {
            // The two solvers' cost units differ: measure the new one from scratch.
            self.solver = p.solver;
            self.timer.rate = INITIAL_RATE;
        }
        if tree && self.tree.is_none() {
            let mut t = TreeSolver::new(&self.device, self.bodies.capacity);
            t.set_frame(self.frame.0, self.frame.1);
            self.tree = Some(t);
        }
        let mid_step = self.stepper.mid_step();
        // Bodies added while a tree step is in progress join the tree at the next step, so this
        // frame only finishes the current one.
        let old_tree = self.tree.as_ref().map(TreeSolver::len);
        let finish_only = tree && mid_step && old_tree.is_some_and(|t| t != 0 && t != n);
        let tree_n = if finish_only {
            old_tree.unwrap_or(n)
        } else {
            n
        };
        let work = if tree {
            TreeSolver::work(tree_n, OVERHEAD)
        } else {
            Work {
                unit_cost: n as f64,
                ..Work::direct(self.massive.max(n.min(1)), WORKGROUP, OVERHEAD)
            }
        };
        let plan = if busy {
            Default::default() // the GPU is behind: let it catch up instead of queueing more
        } else {
            let budget = budget.unwrap_or(f64::INFINITY);
            self.stepper.plan(
                work,
                subs.len(),
                self.needs_init && !finish_only,
                if finish_only {
                    max_steps.min(1)
                } else {
                    max_steps
                },
                budget,
            )
        };
        if plan.init_done {
            self.needs_init = false;
        }
        let at_boundary = !self.stepper.mid_step();
        // Where in this frame's actions the state can be copied, if anywhere.
        let mut copy_at = plan.boundary.map(|(at, _)| at);
        if plan.actions.is_empty() {
            copy_at = (at_boundary && self.fresh && !self.needs_init).then_some(0);
        } else {
            self.fresh = at_boundary && !self.needs_init;
        }
        if n == 0 || finish_only || self.readback.state.load(Ordering::Acquire) != IDLE {
            copy_at = None;
        }

        // Fix each step's dt and body count when it opens, and add up the time covered.
        let (mut elapsed, mut elapsed_at_copy) = (0.0, 0.0);
        let mut steps = Vec::with_capacity(plan.actions.len()); // (dt, body count) per action
        for (k, &action) in plan.actions.iter().enumerate() {
            if copy_at == Some(k) {
                elapsed_at_copy = elapsed;
            }
            if action == Action::KickDrift(0) {
                self.step_dt = p.dt;
                self.step_count = n;
            }
            steps.push((self.step_dt, self.step_count));
            if let Action::Force {
                phase: Phase::Sub(s),
                end,
                ..
            } = action
                && s + 1 == subs.len()
                && end == work.units
            {
                elapsed += self.step_dt;
            }
        }
        if copy_at == Some(plan.actions.len()) {
            elapsed_at_copy = elapsed;
        }
        let readback = readback.zip(copy_at).map(|(t, at)| {
            let time = t.time + elapsed_at_copy;
            (at, ReadbackTag { edit: t.edit, time })
        });
        if self.pending.is_empty() && plan.actions.is_empty() && readback.is_none() {
            return (plan.steps, elapsed);
        }

        self.moved |= !self.pending.is_empty()
            || (plan.actions.iter()).any(|a| matches!(a, Action::KickDrift(_)));

        // One uniform slot per distinct dispatch parameter set.
        let base = StepParams {
            kick1: 0.0,
            drift: 0.0,
            kick2: 0.0,
            g: p.g as f32,
            eps2: (p.softening * p.softening) as f32,
            n,
            n_ops: self.pending.len() as u32,
            first: 0,
            end: work.units,
            n_kick: n,
            n_src: work.units,
            _pad: 0,
        };
        let mut slots = vec![base];
        let mut slot_of = |s: StepParams| -> u32 {
            match slots.iter().position(|x| *x == s) {
                Some(k) => k as u32,
                None => {
                    slots.push(s);
                    slots.len() as u32 - 1
                }
            }
        };
        if let Some(t) = &mut self.tree {
            t.begin();
        }
        let dispatches: Vec<Cmd> = plan
            .actions
            .iter()
            .zip(&steps)
            .map(|(&a, &(dt, n_kick))| match a {
                Action::KickDrift(k) => {
                    let (kick, drift, _) = subs[k];
                    let s = StepParams {
                        kick1: (kick * dt) as f32,
                        drift: (drift * dt) as f32,
                        ..base
                    };
                    Cmd::KickDrift(slot_of(s))
                }
                Action::Force { phase, start, end } => {
                    let kick2 = match phase {
                        Phase::Init => 0.0,
                        Phase::Sub(k) => subs[k].2 * dt,
                    };
                    if let Some(t) = self.tree.as_mut().filter(|_| tree) {
                        let mut out = Vec::new();
                        t.force(p, tree_n, start, end, kick2, &mut out);
                        return Cmd::Tree(out);
                    }
                    let s = StepParams {
                        kick2: kick2 as f32,
                        first: start,
                        end,
                        n_kick,
                        ..base
                    };
                    // Chunks are over sources: every dispatch covers all targets.
                    Cmd::Force(slot_of(s))
                }
            })
            .collect();
        if slots.len() as u32 > self.param_slots {
            self.param_slots = (slots.len() as u32).next_power_of_two();
            self.params = Self::params_buffer(&self.device, self.param_slots, self.slot_stride);
            self.rebind();
        }
        let mut bytes = vec![0u8; slots.len() * self.slot_stride as usize];
        for (k, s) in slots.iter().enumerate() {
            let at = k * self.slot_stride as usize;
            bytes[at..at + size_of::<StepParams>()].copy_from_slice(bytemuck::bytes_of(s));
        }
        self.queue.write_buffer(&self.params, 0, &bytes);

        if self.pending.len() as u32 > self.ops_capacity {
            self.ops_capacity = (self.pending.len() as u32).next_power_of_two();
            self.ops = Self::ops_buffer(&self.device, self.ops_capacity);
            self.rebind();
        }
        if !self.pending.is_empty() {
            self.queue
                .write_buffer(&self.ops, 0, bytemuck::cast_slice(&self.pending));
        }

        if let Some(t) = &mut self.tree {
            t.prepare(&self.queue, &self.bodies, &self.acc);
        }

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nbody"),
            });
        // Time the pass on the GPU when it does real work and a read-back slot is free.
        let timing_slot = self.timer.free_slot().filter(|_| plan.cost > 0.0);
        // The state copy splits the work into two passes, unless it comes after all of it.
        let copy_at = readback.map(|(at, _)| at);
        if copy_at.is_some() && self.readback.capacity < n {
            self.readback = Readback::new(&self.device, self.bodies.capacity);
        }
        let split = copy_at.unwrap_or(dispatches.len());
        let parts = [&dispatches[..split], &dispatches[split..]];
        let n_parts = if parts[1].is_empty() { 1 } else { 2 };
        for (k, part) in parts.iter().take(n_parts).enumerate() {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nbody"),
                timestamp_writes: timing_slot
                    .and_then(|_| self.timer.timestamp_writes(k == 0, k + 1 == n_parts)),
            });
            let stride = self.slot_stride as u32;
            if k == 0 && !self.pending.is_empty() {
                pass.set_pipeline(&self.pipes.apply_ops);
                pass.set_bind_group(0, &self.bind_group, &[0]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            for cmd in *part {
                let (pipe, slot) = match cmd {
                    Cmd::KickDrift(slot) => (&self.pipes.kick_drift, slot),
                    Cmd::Force(slot) => (&self.pipes.force_kick, slot),
                    Cmd::Tree(list) => {
                        let t = self.tree.as_ref().expect("recorded by the tree");
                        list.iter().for_each(|d| t.run(&mut pass, d));
                        continue;
                    }
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &self.bind_group, &[slot * stride]);
                pass.dispatch_workgroups(n.div_ceil(WORKGROUP), 1, 1);
            }
            drop(pass);
            if k == 0 && copy_at.is_some() {
                let bytes = n as u64 * BODY_STRIDE;
                let to = &self.readback.buffer;
                enc.copy_buffer_to_buffer(&self.bodies.pos, 0, to, 0, bytes);
                enc.copy_buffer_to_buffer(&self.bodies.vel, 0, to, bytes, bytes);
                enc.copy_buffer_to_buffer(&self.acc, 0, to, 2 * bytes, bytes);
            }
        }
        self.pending.clear();
        if let Some(k) = timing_slot {
            self.timer.resolve(&mut enc, k);
        }

        if let Some((_, tag)) = readback {
            self.readback.count = n;
            self.readback.tag = tag;
        }
        self.queue.submit([enc.finish()]);
        let limited = plan.steps < max_steps || self.stepper.mid_step();
        self.timer
            .submitted(&self.queue, timing_slot, plan.cost, limited);
        if readback.is_some() {
            let state = self.readback.state.clone();
            state.store(PENDING, Ordering::Release);
            let bytes = 3 * n as u64 * BODY_STRIDE;
            self.readback
                .buffer
                .slice(..bytes)
                .map_async(wgpu::MapMode::Read, move |r| {
                    state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
                });
        }
        (plan.steps, elapsed)
    }

    /// A read-back is on its way (or waiting for [`Self::poll`]).
    pub fn reading_back(&self) -> bool {
        self.readback.state.load(Ordering::Acquire) != IDLE
    }

    /// Non-blocking: returns the read-back once the GPU has finished it.
    pub fn poll(&mut self) -> Option<GpuSnapshot> {
        let rb = &self.readback;
        if rb.state.load(Ordering::Acquire) == IDLE {
            return None;
        }
        let _ = self.device.poll(wgpu::PollType::Poll);
        match rb.state.load(Ordering::Acquire) {
            READY => {
                let n = rb.count as usize;
                let bytes = 3 * n as u64 * BODY_STRIDE;
                let snap = rb
                    .buffer
                    .slice(..bytes)
                    .get_mapped_range()
                    .ok()
                    .map(|view| {
                        let all: &[[f32; 4]] = bytemuck::cast_slice(&view);
                        GpuSnapshot {
                            pos: all[..n].to_vec(),
                            vel: all[n..2 * n].to_vec(),
                            acc: all[2 * n..3 * n].to_vec(),
                            tag: rb.tag,
                        }
                    });
                rb.buffer.unmap();
                rb.state.store(IDLE, Ordering::Release);
                snap
            }
            FAILED => {
                rb.state.store(IDLE, Ordering::Release);
                None
            }
            _ => None,
        }
    }

    fn wait(&self) {
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    }

    /// Blocking read-back of the full current state (backend switches, tests). Finishes a step
    /// in progress first, so the copy is consistent; returns the snapshot and the steps that
    /// completed, with the time they covered.
    pub fn read_blocking(&mut self, p: &SimParams, tag: ReadbackTag) -> (GpuSnapshot, (u32, f64)) {
        if self.readback.state.load(Ordering::Acquire) != IDLE {
            self.wait();
            let _ = self.poll();
        }
        let steps = self.advance(p, 0, None, Some(tag));
        loop {
            self.wait();
            if let Some(s) = self.poll() {
                return (s, steps);
            }
            if self.readback.state.load(Ordering::Acquire) == IDLE {
                // Nothing to read (no bodies) or the mapping failed.
                return (
                    GpuSnapshot {
                        pos: vec![],
                        vel: vec![],
                        acc: vec![],
                        tag,
                    },
                    steps,
                );
            }
        }
    }
}
