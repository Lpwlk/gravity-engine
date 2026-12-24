//! Barnes–Hut force passes for the GPU backend, O(N log N) instead of O(N²).
//!
//! See `tree.wgsl` for the method and `sort.wgsl` for the sort. This side only decides which
//! passes run and with which parameters; everything else stays on the GPU.

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use glam::DVec3;

use super::gpu_bodies::{BODY_STRIDE, GpuBodies};
use super::params::SimParams;
use super::stepper::Work;

/// Bodies per leaf, per group, and children per node (must match tree.wgsl).
const LEAF: u32 = 8;
const GROUP: u32 = 64;
const ARITY: u32 = 2;
/// Interaction-list words per group (must match tree.wgsl).
const LIST: u32 = 4096;
/// Groups per dispatch; bounds the memory of the interaction lists (32 MiB).
const BATCH: u32 = 2048;
const MAX_LEVELS: usize = 24;
/// Sort again after this many force passes. In between, the tree is refitted to the moved
/// bodies: results stay just as accurate, cells only grow slightly.
const RESORT_EVERY: u32 = 8;

/// Rough costs in pair interactions, so that the measured rate stays comparable whatever the
/// mix of work: per group walked and evaluated, and per body sorted and built.
const GROUP_COST: f64 = 2.0e5;
const SETUP_COST: f64 = 200.0;

/// Must match `Tree` in tree.wgsl and sort.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct TreeParams {
    n: u32,
    first: u32,
    src: u32,
    dst: u32,
    count: u32,
    shift: u32,
    level: u32,
    top: u32,
    g: f32,
    eps2: f32,
    theta: f32,
    kick2: f32,
    centre: [f32; 3],
    scale: f32,
    levels: [[u32; 2]; MAX_LEVELS],
}

const STRIDE: u64 = 256;
const _: () = assert!(size_of::<TreeParams>() == STRIDE as usize);

#[derive(Clone, Copy, Debug)]
enum Pass {
    MakeKeys,
    LoadHigh,
    CountDigits,
    Reduce,
    Scan,
    Scatter,
    Gather,
    BuildLeaves,
    BuildLevel,
    Walk,
    Evaluate,
}

const SORT_PASSES: [&str; 6] = [
    "make_keys",
    "load_high",
    "count_digits",
    "reduce",
    "scan",
    "scatter",
];
const TREE_PASSES: [&str; 5] = ["gather", "build_leaves", "build_level", "walk", "evaluate"];

/// One dispatch, recorded by [`TreeSolver::force`] and replayed by [`TreeSolver::run`].
#[derive(Clone, Copy, Debug)]
pub struct Dispatch {
    pass: Pass,
    /// Sort passes read buffers A and write B, or the other way round.
    flip: bool,
    slot: u32,
    groups: u32,
}

struct Buffers {
    capacity: u32,
    keys: [wgpu::Buffer; 2],
    vals: [wgpu::Buffer; 2],
    hist: wgpu::Buffer,
    high: wgpu::Buffer,
    spos: wgpu::Buffer,
    crit: wgpu::Buffer,
    nodes: wgpu::Buffer,
}

impl Buffers {
    fn new(device: &wgpu::Device, capacity: u32) -> Self {
        let make = |label, words: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: words.max(4) * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let n = capacity as u64;
        let counts = 16 * n.div_ceil(256);
        // All levels together: leaves × (1 + 1/2 + 1/4 …), plus rounding on each level.
        let nodes = n.div_ceil(LEAF as u64) * 2 + MAX_LEVELS as u64;
        Self {
            capacity,
            keys: [make("tree.keys.a", n), make("tree.keys.b", n)],
            vals: [make("tree.vals.a", n), make("tree.vals.b", n)],
            hist: make("tree.hist", counts + counts.div_ceil(256) + 256),
            high: make("tree.high", n),
            spos: make("tree.spos", 4 * n),
            crit: make("tree.crit", 4 * nodes),
            nodes: make("tree.nodes", 16 * nodes),
        }
    }
}

pub struct TreeSolver {
    device: wgpu::Device,
    layout: wgpu::BindGroupLayout,
    sort_pipes: Vec<wgpu::ComputePipeline>,
    tree_pipes: Vec<wgpu::ComputePipeline>,
    buffers: Buffers,
    lists: wgpu::Buffer,
    params: wgpu::Buffer,
    param_slots: u32,
    slots: Vec<TreeParams>,
    /// Sort A→B, sort B→A, tree; keyed on the body buffers they reference.
    bind_groups: Option<(u64, [wgpu::BindGroup; 3])>,
    /// Bodies in the current tree (0: none yet) and force passes since the last sort.
    n: u32,
    age: u32,
    levels: [[u32; 2]; MAX_LEVELS],
    top: u32,
    centre: DVec3,
    scale: f64,
}

impl TreeSolver {
    pub fn new(device: &wgpu::Device, capacity: u32) -> Self {
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(STRIDE),
            },
            count: None,
        }];
        entries.extend((1..=8).map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tree"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tree"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = |module: wgpu::ShaderModule, names: &[&str]| {
            let make = |name: &&str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            names.iter().map(make).collect::<Vec<_>>()
        };
        let sort = device.create_shader_module(wgpu::include_wgsl!("../shaders/sort.wgsl"));
        let tree = device.create_shader_module(wgpu::include_wgsl!("../shaders/tree.wgsl"));
        let param_slots = 64;
        Self {
            sort_pipes: pipelines(sort, &SORT_PASSES),
            tree_pipes: pipelines(tree, &TREE_PASSES),
            layout,
            buffers: Buffers::new(device, capacity),
            lists: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tree.lists"),
                size: BATCH as u64 * LIST as u64 * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            params: Self::params_buffer(device, param_slots),
            param_slots,
            slots: Vec::new(),
            bind_groups: None,
            n: 0,
            age: 0,
            levels: [[0; 2]; MAX_LEVELS],
            top: 0,
            centre: DVec3::ZERO,
            scale: 1.0,
            device: device.clone(),
        }
    }

    fn params_buffer(device: &wgpu::Device, slots: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tree.params"),
            size: slots as u64 * STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Where the system is and how big its dense part is. Only affects how well the sort
    /// resolves it, so an approximate or slightly old value is fine.
    pub fn set_frame(&mut self, centre: DVec3, scale: f64) {
        self.centre = centre;
        self.scale = scale;
    }

    /// Bodies in the current tree.
    pub fn len(&self) -> u32 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// How a force pass over `n` bodies is sliced.
    pub fn work(n: u32, overhead: f64) -> Work {
        Work {
            units: n.div_ceil(GROUP),
            unit_cost: GROUP_COST,
            granule: 32,
            overhead,
            setup: n as f64 * SETUP_COST,
        }
    }

    /// Forget the parameters of the previous submission.
    pub fn begin(&mut self) {
        self.slots.clear();
    }

    fn slot(&mut self, p: TreeParams) -> u32 {
        match self.slots.iter().position(|x| *x == p) {
            Some(k) => k as u32,
            None => {
                self.slots.push(p);
                self.slots.len() as u32 - 1
            }
        }
    }

    /// Record a force pass over groups `start..end`, which also applies the closing kick
    /// `kick2`. The chunk starting at 0 first rebuilds the tree for `n` bodies.
    pub fn force(
        &mut self,
        p: &SimParams,
        n: u32,
        start: u32,
        end: u32,
        kick2: f64,
        out: &mut Vec<Dispatch>,
    ) {
        let rebuild = start == 0;
        let sort = rebuild && (n != self.n || self.age >= RESORT_EVERY);
        if rebuild {
            if n > self.buffers.capacity {
                self.buffers = Buffers::new(&self.device, n.next_power_of_two());
                self.bind_groups = None;
            }
            self.set_size(n);
            self.age = if sort { 1 } else { self.age + 1 };
        }
        let base = TreeParams {
            n: self.n,
            first: 0,
            src: 0,
            dst: 0,
            count: 0,
            shift: 0,
            level: 0,
            top: self.top,
            g: 0.0,
            eps2: 0.0,
            theta: p.theta.clamp(0.05, 1.5) as f32,
            kick2: 0.0,
            centre: [0.0; 3],
            scale: 1.0,
            levels: self.levels,
        };
        if sort {
            self.sort(base, out);
        }
        if rebuild {
            let slot = self.slot(base);
            let mut add = |pass, slot, groups| {
                out.push(Dispatch {
                    pass,
                    flip: false,
                    slot,
                    groups,
                })
            };
            add(Pass::Gather, slot, n.div_ceil(256));
            add(Pass::BuildLeaves, slot, self.levels[0][1].div_ceil(64));
            for level in 1..=self.top {
                let slot = self.slot(TreeParams { level, ..base });
                let groups = self.levels[level as usize][1].div_ceil(64);
                add(Pass::BuildLevel, slot, groups);
            }
        }
        let mut first = start;
        while first < end {
            let count = (end - first).min(BATCH);
            let slot = self.slot(TreeParams {
                first,
                count,
                g: p.g as f32,
                eps2: (p.softening * p.softening) as f32,
                kick2: kick2 as f32,
                ..base
            });
            for (pass, groups) in [(Pass::Walk, count.div_ceil(64)), (Pass::Evaluate, count)] {
                out.push(Dispatch {
                    pass,
                    flip: false,
                    slot,
                    groups,
                });
            }
            first += count;
        }
    }

    fn set_size(&mut self, n: u32) {
        self.n = n;
        self.levels = [[0; 2]; MAX_LEVELS];
        let (mut offset, mut count, mut level) = (0, n.div_ceil(LEAF), 0);
        loop {
            self.levels[level] = [offset, count];
            if count <= 1 {
                break;
            }
            offset += count;
            count = count.div_ceil(ARITY);
            level += 1;
        }
        self.top = level as u32;
    }

    fn sort(&mut self, base: TreeParams, out: &mut Vec<Dispatch>) {
        let n = base.n;
        let blocks = n.div_ceil(256);
        let keys = self.slot(TreeParams {
            centre: self.centre.as_vec3().to_array(),
            scale: (self.scale as f32).max(1e-30),
            ..base
        });
        // Prefix-sum levels in `hist`: (offset, length).
        let l0 = (0, 16 * blocks);
        let l1 = (l0.1, l0.1.div_ceil(256));
        let l2 = (l1.0 + l1.1, l1.1.div_ceil(256));
        let link = |src: (u32, u32), dst: u32| TreeParams {
            src: src.0,
            count: src.1,
            dst,
            ..base
        };
        let sums = [
            (Pass::Reduce, link(l0, l1.0), l1.1),
            (Pass::Reduce, link(l1, l2.0), l2.1),
            (Pass::Scan, link(l2, u32::MAX), l2.1.div_ceil(256)),
            (Pass::Scan, link(l1, l2.0), l2.1),
            (Pass::Scan, link(l0, l1.0), l1.1),
        ]
        .map(|(pass, p, groups)| (pass, self.slot(p), groups));
        let mut add = |pass, flip, slot, groups| {
            out.push(Dispatch {
                pass,
                flip,
                slot,
                groups,
            })
        };
        add(Pass::MakeKeys, false, keys, blocks);
        for half in 0..2 {
            if half == 1 {
                add(Pass::LoadHigh, false, keys, blocks);
            }
            // Six passes: an even number, so the result is back in the A buffers.
            for digit in 0..6 {
                let flip = digit % 2 == 1;
                let slot = self.slot(TreeParams {
                    shift: 4 * digit,
                    ..base
                });
                add(Pass::CountDigits, flip, slot, blocks);
                for (pass, slot, groups) in sums {
                    add(pass, flip, slot, groups);
                }
                add(Pass::Scatter, flip, slot, blocks);
            }
        }
    }

    /// Upload the recorded parameters. Call once, before replaying the dispatches.
    pub fn prepare(&mut self, queue: &wgpu::Queue, bodies: &GpuBodies, acc: &wgpu::Buffer) {
        if self.slots.is_empty() {
            return;
        }
        if self.slots.len() as u32 > self.param_slots {
            self.param_slots = (self.slots.len() as u32).next_power_of_two();
            self.params = Self::params_buffer(&self.device, self.param_slots);
            self.bind_groups = None;
        }
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&self.slots));
        if self
            .bind_groups
            .as_ref()
            .is_none_or(|(id, _)| *id != bodies.id)
        {
            let b = &self.buffers;
            let group = |storage: [&wgpu::Buffer; 8]| {
                let mut entries = vec![wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.params,
                        offset: 0,
                        size: wgpu::BufferSize::new(STRIDE),
                    }),
                }];
                entries.extend(storage.iter().enumerate().map(|(k, buffer)| {
                    wgpu::BindGroupEntry {
                        binding: k as u32 + 1,
                        resource: buffer.as_entire_binding(),
                    }
                }));
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tree"),
                    layout: &self.layout,
                    entries: &entries,
                })
            };
            let sort = |a: usize, z: usize| {
                group([
                    &bodies.pos,
                    &bodies.vel,
                    &b.keys[a],
                    &b.keys[z],
                    &b.vals[a],
                    &b.vals[z],
                    &b.hist,
                    &b.high,
                ])
            };
            let tree = group([
                &bodies.pos,
                &bodies.vel,
                acc,
                &b.vals[0],
                &b.spos,
                &b.crit,
                &b.nodes,
                &self.lists,
            ]);
            self.bind_groups = Some((bodies.id, [sort(0, 1), sort(1, 0), tree]));
        }
    }

    pub fn run(&self, pass: &mut wgpu::ComputePass<'_>, d: &Dispatch) {
        let (_, groups) = self.bind_groups.as_ref().expect("prepare() was called");
        let k = d.pass as usize;
        let (pipe, group) = if k < SORT_PASSES.len() {
            (&self.sort_pipes[k], &groups[usize::from(d.flip)])
        } else {
            (&self.tree_pipes[k - SORT_PASSES.len()], &groups[2])
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, group, &[d.slot * STRIDE as u32]);
        pass.dispatch_workgroups(d.groups, 1, 1);
    }

    /// Interaction lists of the last batch, for tuning: per group, the number of cells and of
    /// leaves. Blocks until the GPU is done.
    pub fn list_lengths(&self, queue: &wgpu::Queue) -> Vec<[u32; 2]> {
        let size = self.lists.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tree.lists.read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.lists, 0, &staging, 0, size);
        queue.submit([enc.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let Ok(view) = staging.slice(..).get_mapped_range() else {
            return Vec::new();
        };
        let words: &[u32] = bytemuck::cast_slice(&view);
        let last = self.n.div_ceil(GROUP) as usize;
        let batch = match last % BATCH as usize {
            0 => (BATCH as usize).min(last),
            rest => rest,
        };
        words
            .chunks(LIST as usize)
            .take(batch)
            .map(|c| [c[0], c[1]])
            .collect()
    }
}

const _: () = assert!(BODY_STRIDE == 16);
