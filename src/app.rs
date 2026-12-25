//! The interactive application: egui panels around a GPU-rendered viewport.

use std::sync::Arc;
use std::time::Duration;

use eframe::{egui, wgpu};
use egui::{Color32, RichText};
use egui_plot::{Line, Plot};
use glam::DVec3;

use crate::render::{Camera, Frame as RenderFrame, SceneRenderer, ViewSettings};
use crate::sim::cpu::{ADAPTIVE_MAX_BODIES, RK4_MAX_BODIES};
use crate::sim::kepler::{Osculating, circular_orbit, osculating};
use crate::sim::presets::{Preset, Scenario};
use crate::sim::{BackendKind, Body, ChaosOptions, Edit, Integrator, Simulation, Solver};

const MAX_STEPS_PER_FRAME: u32 = 5_000;
/// Step cap when pacing by simulated time. Adaptive steps can need a thousand or more steps
/// in the frame of a close encounter; the physics budget still bounds the work.
const TIME_PACED_MAX_STEPS: u32 = 1_000_000;
/// Default physics time per frame: about one 60 Hz frame. A GPU kept this busy runs at full
/// clocks; much less leaves it idle and down-clocked. Rendering the scene costs little.
const DEFAULT_BUDGET_MS: f32 = 16.0;
/// Name labels are drawn next to bodies in systems up to this size.
const LABEL_LIMIT: usize = 48;
const ORBIT_E: Color32 = Color32::from_rgb(255, 180, 80);
const ORBIT_I: Color32 = Color32::from_rgb(110, 200, 255);

pub struct LaunchOptions {
    pub preset: Preset,
    pub n: Option<usize>,
    pub seed: u64,
    /// Start with the chaos view on, with this many copies.
    pub chaos: Option<usize>,
}

/// Plot shown in the bottom panel.
#[derive(Clone, Copy, PartialEq)]
enum PlotTab {
    Energy,
    Divergence,
    Orbit,
}

/// Eccentricity and inclination of the selected body's orbit over time.
#[derive(Default)]
struct OrbitHistory {
    /// (body, its primary); a change starts a new history.
    pair: Option<(usize, usize)>,
    /// (time, e, i in degrees)
    points: Vec<(f64, f64, f64)>,
    stride: u32,
    skipped: u32,
}

impl OrbitHistory {
    fn record(&mut self, pair: (usize, usize), t: f64, o: &Osculating) {
        if self.pair != Some(pair) {
            *self = Self {
                pair: Some(pair),
                stride: 1,
                ..Default::default()
            };
        }
        self.skipped += 1;
        if self.skipped < self.stride {
            return;
        }
        self.skipped = 0;
        if self.points.len() >= 6_000 {
            // Full: keep every other point, and record half as often from now on.
            let mut k = 0;
            self.points.retain(|_| {
                k += 1;
                k % 2 == 1
            });
            self.stride *= 2;
        }
        self.points.push((t, o.e, o.inc.to_degrees()));
    }
}

pub struct GravityApp {
    device: wgpu::Device,
    queue: wgpu::Queue,
    sim: Simulation,
    renderer: SceneRenderer,
    camera: Camera,
    view: ViewSettings,

    preset: Preset,
    preset_n: usize,
    /// Value of the preset's knob (see [`Preset::knob`]).
    preset_knob: f64,
    seed: u64,
    /// What is running: preset, N, seed and knob. Reset reloads this, not the current selection.
    loaded: (Preset, usize, u64, f64),
    scenario_name: String,
    time_unit: &'static str,

    running: bool,
    /// Steps requested with the Step button while paused.
    pending_steps: u32,
    /// Upper bound on steps per frame; the time budget usually binds first.
    steps_per_frame: u32,
    /// Wall-clock physics budget per frame. Large steps are sliced across frames.
    budget_ms: f32,
    /// Pace by simulated time per second instead of steps per frame.
    pace_by_time: bool,
    /// Simulated time per real second, when pacing by time.
    speed: f64,
    /// Simulated time owed to the display (time pacing), so steps that don't divide a frame
    /// evenly still average out to the requested speed.
    time_debt: f64,
    frame_time: f32,
    steps_this_frame: u32,
    /// Measured simulation speed, in steps per second.
    steps_per_sec: f64,
    rate_window: (u32, f32),

    selected: Option<usize>,
    filter: String,
    /// (filter, body count) → matching rows, so a filter over 10⁵ names isn't redone per frame.
    filter_cache: (String, usize, Vec<usize>),
    kick: [f64; 3],
    satellite_distance: f64,
    satellite_mass: f64,
    plot_log: bool,
    plot_tab: PlotTab,
    chaos_on: bool,
    chaos: ChaosOptions,
    orbit: OrbitHistory,
}

impl GravityApp {
    pub fn new(cc: &eframe::CreationContext<'_>, launch: LaunchOptions) -> Self {
        let rs = cc
            .wgpu_render_state
            .as_ref()
            .expect("gravity-engine needs the wgpu renderer");
        let (device, queue) = (rs.device.clone(), rs.queue.clone());
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        install_system_fonts(&cc.egui_ctx);
        let n = launch
            .n
            .or(launch.preset.n_range().map(|r| r.2))
            .unwrap_or(0);
        let scenario = launch.preset.build(n, launch.seed);
        let sim = Simulation::new(&device, &queue, vec![], scenario.params, scenario.backend);
        let mut app = Self {
            renderer: SceneRenderer::new(&device, &queue),
            device,
            queue,
            sim,
            camera: Camera::default(),
            view: ViewSettings::default(),
            preset: launch.preset,
            preset_n: n,
            preset_knob: launch.preset.knob().map_or(0.0, |k| k.default),
            seed: launch.seed,
            loaded: (
                launch.preset,
                n,
                launch.seed,
                launch.preset.knob().map_or(0.0, |k| k.default),
            ),
            scenario_name: String::new(),
            time_unit: "",
            running: true,
            pending_steps: 0,
            steps_per_frame: 1,
            budget_ms: DEFAULT_BUDGET_MS,
            pace_by_time: false,
            speed: 1.0,
            time_debt: 0.0,
            frame_time: 1.0 / 60.0,
            steps_this_frame: 0,
            steps_per_sec: 0.0,
            rate_window: (0, 0.0),
            selected: None,
            filter: String::new(),
            filter_cache: (String::new(), 0, Vec::new()),
            kick: [0.0; 3],
            satellite_distance: 0.05,
            satellite_mass: 0.0,
            plot_log: true,
            plot_tab: PlotTab::Energy,
            chaos_on: launch.chaos.is_some(),
            chaos: ChaosOptions {
                copies: launch.chaos.unwrap_or(ChaosOptions::default().copies),
                ..Default::default()
            },
            orbit: OrbitHistory::default(),
        };
        app.load(scenario);
        app
    }

    fn load(&mut self, s: Scenario) {
        let v = &s.view;
        self.camera = Camera {
            distance: v.distance,
            yaw: v.yaw,
            pitch: v.pitch,
            follow: v.follow,
            corotate: v.corotate,
            ..Camera::default()
        };
        self.view = ViewSettings {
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
        self.steps_per_frame = v.steps_per_frame;
        self.pace_by_time = v.speed.is_some();
        self.speed = v.speed.unwrap_or(self.speed);
        self.time_debt = 0.0;
        self.sim = Simulation::new(&self.device, &self.queue, s.bodies, s.params, s.backend);
        self.scenario_name = s.name;
        self.time_unit = s.time_unit;
        self.selected = v.selected;
        self.plot_tab = match v.selected {
            _ if self.chaos_on => PlotTab::Divergence,
            Some(_) => PlotTab::Orbit,
            None => PlotTab::Energy,
        };
        self.orbit = OrbitHistory::default();
        self.restart_chaos();
        self.pending_steps = 0;
        self.steps_per_sec = 0.0;
        self.rate_window = (0, 0.0);
        self.satellite_distance = (v.distance as f64 * 0.01).max(1e-6);
        self.renderer.clear_trails();
    }

    /// Start the chaos view from the current state if it is switched on (and possible).
    fn restart_chaos(&mut self) {
        self.sim.set_chaos(self.chaos_on.then_some(self.chaos));
        self.renderer.clear_trails();
    }

    /// Body that orbits are measured around: the trails' or camera's reference if there is one,
    /// else the first body (the Sun, the planet…).
    fn primary_of(&self, i: usize) -> Option<usize> {
        let r = self
            .view
            .trail_ref
            .or(self.camera.follow)
            .filter(|&r| r != i);
        let r = r.or((i != 0).then_some(0))?;
        let (b, p) = (self.sim.bodies().get(i)?, self.sim.bodies().get(r)?);
        (b.alive && p.alive && p.mass > b.mass).then_some(r)
    }

    fn orbit_of(&self, i: usize) -> Option<(usize, Osculating)> {
        let r = self.primary_of(i)?;
        let (b, p) = (&self.sim.bodies()[i], &self.sim.bodies()[r]);
        let mu = self.sim.params().g * (b.mass + p.mass);
        Some((r, osculating(b.pos - p.pos, b.vel - p.vel, mu)?))
    }

    /// Load the scenario selected in the panel.
    fn load_selected(&mut self) {
        self.loaded = (self.preset, self.preset_n, self.seed, self.preset_knob);
        self.reload();
    }

    /// Restart the running scenario.
    fn reload(&mut self) {
        let (preset, n, seed, knob) = self.loaded;
        self.load(preset.build_with(n, seed, knob));
    }

    fn apply(&mut self, edit: Edit) {
        if let Edit::Remove(i) = edit {
            // Don't stay locked on a body that is gone.
            if self.camera.follow == Some(i) {
                self.camera.set_follow(None, self.sim.bodies());
            }
            if self.view.trail_ref == Some(i) {
                self.view.trail_ref = None;
            }
            if self.camera.corotate.is_some_and(|(a, b)| a == i || b == i) {
                self.camera.set_corotate(None, self.sim.bodies());
            }
        }
        let teleport = matches!(edit, Edit::Position(..));
        let restarts = self.sim.ensemble().is_some();
        self.sim.apply(edit);
        if teleport || (restarts && self.sim.ensemble().is_some_and(|e| e.history.is_empty())) {
            self.renderer.clear_trails();
        }
    }

    // ------------------------------------------------------------------ input
    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        use egui::Key;
        let pressed = |k| ctx.input(|i| i.key_pressed(k));
        if pressed(Key::Space) {
            self.running = !self.running;
        }
        if pressed(Key::Period) || pressed(Key::ArrowRight) {
            self.running = false;
            self.pending_steps = (self.pending_steps + 1).min(MAX_STEPS_PER_FRAME);
        }
        if pressed(Key::R) {
            self.reload();
        }
        if pressed(Key::T) {
            self.view.trails = !self.view.trails;
        }
        if pressed(Key::G) {
            self.view.grid = !self.view.grid;
        }
        if pressed(Key::F)
            && let Some(i) = self.selected
        {
            self.camera.focus(i);
        }
        if pressed(Key::Escape) {
            self.selected = None;
            self.camera.set_follow(None, self.sim.bodies());
        }
        if (pressed(Key::Delete) || pressed(Key::Backspace))
            && let Some(i) = self.selected.take()
        {
            self.apply(Edit::Remove(i));
        }
    }

    // ------------------------------------------------------------------ panels
    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let (icon, label) = if self.running {
                (Icon::Pause, "Pause")
            } else {
                (Icon::Play, "Run")
            };
            if icon_button(ui, icon, label)
                .on_hover_text("Space")
                .clicked()
            {
                self.running = !self.running;
            }
            if icon_button(ui, Icon::Step, "Step")
                .on_hover_text("→ or .")
                .clicked()
            {
                self.running = false;
                self.pending_steps = (self.pending_steps + 1).min(MAX_STEPS_PER_FRAME);
            }
            if icon_button(ui, Icon::Reset, "Reset")
                .on_hover_text("R")
                .clicked()
            {
                self.reload();
            }
            ui.separator();
            ui.label(RichText::new(&self.scenario_name).strong());
            ui.separator();
            // Live numbers use SF Mono at fixed widths, so the bar doesn't shift as they change.
            let mono = |ui: &mut egui::Ui, text: String| ui.label(RichText::new(text).monospace());
            mono(
                ui,
                format!("t = {:>12.4} {}", self.sim.time(), self.time_unit),
            );
            mono(ui, format!("{:>11} steps", self.sim.steps()));
            ui.separator();
            ui.label(self.sim.backend().label());
            let fps = 1.0 / self.frame_time.max(1e-4);
            mono(ui, format!("{fps:>3.0} fps"));
            if self.running && self.steps_per_sec > 0.0 {
                let evals = self.sim.params().integrator.force_evals() as f64;
                let per_sec = evals * self.steps_per_sec;
                let (rate, unit, hint) = match self.sim.pairs() {
                    Some(pairs) => (
                        pairs * per_sec,
                        "interactions/s",
                        "Pairwise force evaluations per second.",
                    ),
                    None => (
                        self.sim.len() as f64 * per_sec,
                        "body forces/s",
                        "Bodies whose total force is computed per second, with Barnes–Hut.",
                    ),
                };
                let speed = if self.steps_per_sec >= 1.0 {
                    format!("{} steps/s", si(self.steps_per_sec))
                } else {
                    format!("{} s/step", si(1.0 / self.steps_per_sec))
                };
                mono(ui, format!("{speed:>16} · {} {unit}", si(rate))).on_hover_text(format!(
                    "{hint} Steps that take longer than the physics budget are spread over \
                     several frames."
                ));
            }
        });
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Scenario")
            .default_open(true)
            .show(ui, |ui| {
                egui::ComboBox::from_id_salt("preset")
                    .width(240.0)
                    .selected_text(self.preset.label())
                    .height(600.0)
                    .show_ui(ui, |ui| {
                        let mut group = "";
                        for p in Preset::ALL {
                            if p.group() != group {
                                group = p.group();
                                ui.label(RichText::new(group).small().strong());
                            }
                            if ui
                                .selectable_value(&mut self.preset, p, p.label())
                                .changed()
                            {
                                if let Some((_, _, default)) = p.n_range() {
                                    self.preset_n = default;
                                }
                                if let Some(knob) = p.knob() {
                                    self.preset_knob = knob.default;
                                }
                            }
                        }
                    });
                ui.label(RichText::new(self.preset.description()).small().weak());
                if let Some((lo, hi, _)) = self.preset.n_range() {
                    slider(ui, &mut self.preset_n, lo..=hi, true, "bodies");
                    ui.horizontal(|ui| {
                        ui.label("seed");
                        num_box(ui, &mut self.seed, 0..=u64::MAX, 0.05, num);
                    });
                }
                if let Some(k) = self.preset.knob() {
                    slider(
                        ui,
                        &mut self.preset_knob,
                        k.min..=k.max,
                        k.logarithmic,
                        k.label,
                    );
                }
                if ui.button("Load scenario").clicked() {
                    self.load_selected();
                }
            });

        egui::CollapsingHeader::new("Backend").default_open(true).show(ui, |ui| {
            let mut backend = self.sim.backend();
            ui.horizontal(|ui| {
                ui.selectable_value(&mut backend, BackendKind::Cpu, BackendKind::Cpu.label());
                ui.selectable_value(&mut backend, BackendKind::Gpu, BackendKind::Gpu.label());
            });
            if backend != self.sim.backend() {
                self.sim.set_backend(backend);
                self.restart_chaos();
            }
            let hint = match backend {
                BackendKind::Cpu => "f64 direct summation (rayon). Exact state every frame; best for few bodies.",
                BackendKind::Gpu => "f32 tiled compute shaders. State stays on the GPU; the UI sees async read-backs.",
            };
            ui.label(RichText::new(hint).small().weak());
            if backend == BackendKind::Gpu {
                slider(ui, &mut self.sim.readback_every, 1..=120, false, "frames / read-back")
                    .on_hover_text("How often the inspector and diagnostics are refreshed from the GPU.");
            }
        });

        egui::CollapsingHeader::new("Integration")
            .default_open(true)
            .show(ui, |ui| {
                let mut p = *self.sim.params();
                let gpu = self.sim.backend() == BackendKind::Gpu;
                egui::Grid::new("integration")
                    .num_columns(2)
                    .show(ui, |ui| {
                        ui.label(if p.adaptive_eta.is_some() && !gpu { "max dt" } else { "dt" });
                        ui.horizontal(|ui| {
                            sci_drag(ui, &mut p.dt);
                            if ui.small_button("⇄").on_hover_text("Reverse time").clicked() {
                                p.dt = -p.dt;
                            }
                        });
                        ui.end_row();
                        ui.label("G");
                        sci_drag(ui, &mut p.g);
                        ui.end_row();
                        ui.label("softening ε");
                        sci_drag_from(ui, &mut p.softening, 0.1 * self.camera.distance as f64);
                        p.softening = p.softening.max(0.0);
                        ui.end_row();
                        ui.label("forces");
                        ui.horizontal(|ui| {
                            let shown = if gpu { p.solver } else { Solver::Direct };
                            ui.add_enabled_ui(gpu, |ui| {
                                egui::ComboBox::from_id_salt("solver")
                                    .selected_text(shown.label())
                                    .show_ui(ui, |ui| {
                                        for s in Solver::ALL {
                                            ui.selectable_value(&mut p.solver, s, s.label());
                                        }
                                    })
                                    .response
                                    .on_disabled_hover_text("The CPU backend always sums directly")
                                    .on_hover_text(
                                        "Direct: every body feels every other, O(N²). Barnes–Hut: \
                                         distant bodies are lumped together, O(N log N). Faster \
                                         from about 8 000 bodies.",
                                    );
                            });
                            if shown == Solver::BarnesHut {
                                ui.label("θ");
 num_box(ui, &mut p.theta, 0.2..=1.2, 0.005, num)
                                    .on_hover_text(
                                        "Opening angle: smaller is more accurate and slower. The \
                                         typical force error is about 0.04 % at 0.5, 0.1 % at 0.7 \
                                         and 0.3 % at 0.9.",
                                    );
                            }
                        });
                        ui.end_row();
                        ui.label("time step");
                        ui.horizontal(|ui| {
                            let can_adapt = !gpu && self.sim.len() <= ADAPTIVE_MAX_BODIES;
                            let mut adaptive = p.adaptive_eta.is_some() && !gpu;
                            let toggle = ui
                                .add_enabled(can_adapt, egui::Checkbox::new(&mut adaptive, "adaptive"))
                                .on_hover_text(
                                    "Each step is η × the shortest pair time-scale (free-fall or \
                                     crossing time), at most dt: small steps in close encounters, \
                                     large ones in calm phases. Smaller η is more accurate. \
                                     Playback speed is unaffected when pacing by time.",
                                )
                                .on_disabled_hover_text(format!(
                                    "CPU backend only, up to {ADAPTIVE_MAX_BODIES} bodies"
                                ));
                            if toggle.changed() {
                                p.adaptive_eta = adaptive.then_some(0.01);
                            }
                            if let Some(eta) = p.adaptive_eta.as_mut().filter(|_| !gpu) {
                                ui.label("η");
 num_box(ui, eta, 1e-4..=0.2, 0.0005, num);
                            }
                        });
                        ui.end_row();
                        ui.label("integrator");
                        let large = self.sim.len() > RK4_MAX_BODIES;
                        egui::ComboBox::from_id_salt("integrator")
                            .selected_text(p.integrator.label())
                            .show_ui(ui, |ui| {
                                for it in Integrator::ALL {
                                    let rk4_too_big = it == Integrator::Rk4 && large;
                                    ui.add_enabled_ui(
                                        (!gpu || it.gpu_supported()) && !rk4_too_big,
                                        |ui| {
                                            ui.selectable_value(&mut p.integrator, it, it.label());
                                        },
                                    )
                                    .response
                                    .on_disabled_hover_text(if rk4_too_big {
                                        format!("RK4 can't be split across frames; limited to {RK4_MAX_BODIES} bodies")
                                    } else {
                                        "Not available on the GPU backend".to_owned()
                                    });
                                }
                            });
                        ui.end_row();
                    });
                if p != *self.sim.params() && p.dt != 0.0 {
                    self.sim.set_params(p);
                }
                ui.horizontal(|ui| {
                    ui.label("pace");
                    ui.selectable_value(&mut self.pace_by_time, true, "time / second").on_hover_text(
                        "Constant simulated time per real second, whatever the frame rate or the \
                         number of (adaptive) steps it takes.",
                    );
                    ui.selectable_value(&mut self.pace_by_time, false, "steps / frame")
                        .on_hover_text("A fixed number of steps per frame (as fast as the budget allows).");
                });
                if self.pace_by_time {
                    ui.horizontal(|ui| {
                        sci_drag(ui, &mut self.speed);
                        self.speed = self.speed.abs().max(1e-12);
                        let unit = if self.time_unit.is_empty() { "time units" } else { self.time_unit };
                        ui.label(format!("{unit} per second"));
                    });
                }
                if !self.pace_by_time {
                    slider(ui, &mut self.steps_per_frame, 1..=MAX_STEPS_PER_FRAME, true, "steps / frame");
                }
                slider(ui, &mut self.budget_ms, 2.0..=100.0, true, "ms physics / frame")
                .on_hover_text(
                    "Wall-clock time the physics may use per frame. Fewer steps run when they \
                     don't fit, and a step bigger than the budget is split across frames, so \
                     the window stays responsive whatever N and steps/frame are.",
                );
            });

        egui::CollapsingHeader::new("Chaos view")
            .default_open(true)
            .show(ui, |ui| self.chaos_controls(ui));

        egui::CollapsingHeader::new("View")
            .default_open(true)
            .show(ui, |ui| {
                let v = &mut self.view;
                slider(ui, &mut v.point_px, 0.5..=20.0, false, "min size (px)");
                slider(ui, &mut v.brightness, 0.01..=10.0, true, "brightness");
                slider(ui, &mut v.glow, 0.0..=4.0, false, "glow");
                slider(ui, &mut v.exposure, 0.1..=10.0, true, "exposure");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut v.color_by_speed, "colour by speed");
                    if v.color_by_speed {
                        ui.label("max");
                        num_box(ui, &mut v.speed_scale, 1e-6..=1e9, 0.01, num);
                    }
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut v.grid, "grid (G)");
                    ui.add_enabled(
                        v.grid,
                        egui::Slider::new(&mut v.grid_alpha, 0.0..=2.0).show_value(false),
                    );
                });
                ui.checkbox(&mut v.trails, "trails (T)");
                if v.trails {
                    slider(ui, &mut v.trail_len, 16..=8192, true, "length");
                    slider(ui, &mut v.trail_alpha, 0.05..=3.0, true, "intensity");
                    slider(
                        ui,
                        &mut v.max_trail_bodies,
                        1..=16_384,
                        true,
                        "traced bodies",
                    );
                    let bodies = self.sim.bodies();
                    let name = |r: Option<usize>| {
                        r.and_then(|i| bodies.get(i))
                            .map_or("inertial".to_owned(), |b| b.name.clone())
                    };
                    ui.horizontal(|ui| {
                        ui.label("frame");
                        egui::ComboBox::from_id_salt("trail-frame")
                            .selected_text(name(v.trail_ref))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut v.trail_ref, None, "inertial");
                                if let Some(i) = self.selected {
                                    ui.selectable_value(
                                        &mut v.trail_ref,
                                        Some(i),
                                        format!("relative to {}", name(Some(i))),
                                    );
                                }
                                if let Some(i) = self.camera.follow {
                                    ui.selectable_value(
                                        &mut v.trail_ref,
                                        Some(i),
                                        format!("relative to {}", name(Some(i))),
                                    );
                                }
                            });
                        if ui.button("clear").clicked() {
                            self.renderer.clear_trails();
                        }
                    });
                }
            });

        egui::CollapsingHeader::new("Camera").default_open(false).show(ui, |ui| {
            let bodies = self.sim.bodies();
            let following = self.camera.follow.and_then(|i| bodies.get(i)).map_or("nothing".into(), |b| b.name.clone());
            ui.label(format!("following {following}"));
            ui.horizontal(|ui| {
                if ui.button("Stop following").clicked() {
                    self.camera.set_follow(None, bodies);
                }
                if ui.button("Reset view").clicked() {
                    let d = self.camera.distance;
                    self.camera = Camera { distance: d, ..Camera::default() };
                }
            });
            let pair = self
                .selected
                .and_then(|i| Some((i, self.primary_of(i)?)))
                .or(self.camera.corotate);
            let mut turning = self.camera.corotate.is_some();
            let label = match pair.map(|(a, b)| (bodies.get(a), bodies.get(b))) {
                Some((Some(a), Some(b))) => format!("turn with {} around {}", a.name, b.name),
                _ => "turn with the selected body".into(),
            };
            let toggle = ui
                .add_enabled(pair.is_some(), egui::Checkbox::new(&mut turning, label))
                .on_hover_text(
                    "Rotating frame: the selected body and its primary stand still, and trails show \
                     motion relative to them.",
                )
                .on_disabled_hover_text("Select a body that orbits a heavier one");
            if toggle.changed() {
                self.camera.set_corotate(pair.filter(|_| turning), bodies);
            }
            ui.label(RichText::new("Drag: orbit · right/⇧-drag: pan · scroll/pinch: zoom\nClick: select · double-click: follow · F: follow selected · Esc: release").small().weak());
        });
    }

    fn bodies_panel(&mut self, ui: &mut egui::Ui) {
        let bodies = self.sim.bodies();
        let alive = self.sim.alive();
        ui.heading(format!("Bodies · {alive} / {}", bodies.len()));
        ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("filter by name"));
        if !self.filter.is_empty()
            && (self.filter_cache.0 != self.filter || self.filter_cache.1 != bodies.len())
        {
            let f = self.filter.to_lowercase();
            let rows = bodies
                .iter()
                .enumerate()
                .filter(|(_, b)| b.name.to_lowercase().contains(&f))
                .map(|(i, _)| i)
                .collect();
            self.filter_cache = (self.filter.clone(), bodies.len(), rows);
        }
        let rows = &self.filter_cache.2;
        let total = if self.filter.is_empty() {
            bodies.len()
        } else {
            rows.len()
        };
        let row_height = ui.spacing().interact_size.y;
        let mut clicked = None;
        egui::ScrollArea::vertical()
            .id_salt("body-list")
            .max_height(220.0)
            .auto_shrink([false, true])
            .show_rows(ui, row_height, total, |ui, range| {
                for r in range {
                    let i = if self.filter.is_empty() { r } else { rows[r] };
                    let b = &bodies[i];
                    ui.horizontal(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                        ui.painter()
                            .circle_filled(rect.center(), 4.0, color32(b.color));
                        let text = if b.alive {
                            RichText::new(&b.name)
                        } else {
                            RichText::new(&b.name).strikethrough().weak()
                        };
                        if ui
                            .selectable_label(self.selected == Some(i), text)
                            .clicked()
                        {
                            clicked = Some(i);
                        }
                    });
                }
            });
        if let Some(i) = clicked {
            self.selected = Some(i);
        }
        ui.separator();
        let mut edits = Vec::new();
        if let Some(i) = self.selected.filter(|&i| i < self.sim.len()) {
            self.inspector(ui, i, &mut edits);
        } else {
            ui.label(
                RichText::new(
                    "Select a body (click it in the view or in the list) to edit it live.",
                )
                .weak(),
            );
        }
        ui.separator();
        self.add_body_ui(ui, &mut edits);
        for e in edits {
            self.apply(e);
        }
    }

    fn inspector(&mut self, ui: &mut egui::Ui, i: usize, edits: &mut Vec<Edit>) {
        let b = self.sim.bodies()[i].clone();
        let gpu = self.sim.backend() == BackendKind::Gpu;
        egui::Grid::new("inspector")
            .num_columns(2)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.label("name");
                let mut name = b.name.clone();
                if ui.text_edit_singleline(&mut name).changed() {
                    edits.push(Edit::Name(i, name));
                }
                ui.end_row();
                ui.label("mass");
                let mut m = b.mass;
                if sci_drag_from(ui, &mut m, 1.0) {
                    edits.push(Edit::Mass(i, m.max(0.0)));
                }
                ui.end_row();
                ui.label("position");
                let mut p = b.pos;
                if vec_drag(ui, &mut p) {
                    edits.push(Edit::Position(i, p));
                }
                ui.end_row();
                ui.label("velocity");
                let mut v = b.vel;
                if vec_drag(ui, &mut v) {
                    edits.push(Edit::Velocity(i, v));
                }
                ui.end_row();
                ui.label("");
                ui.label(
                    RichText::new(format!(
                        "|r| = {}   |v| = {}",
                        sci(b.pos.length()),
                        sci(b.vel.length())
                    ))
                    .monospace()
                    .weak(),
                );
                ui.end_row();
                ui.label("radius");
                let mut r = b.radius as f64;
                if sci_drag_from(ui, &mut r, 0.01 * self.camera.distance as f64) {
                    edits.push(Edit::Radius(i, r.max(0.0) as f32));
                }
                ui.end_row();
                ui.label("colour");
                let mut c = b.color;
                if ui.color_edit_button_rgb(&mut c).changed() {
                    edits.push(Edit::Color(i, c));
                }
                ui.end_row();
            });
        if gpu {
            ui.label(
                RichText::new(
                    "GPU backend: values refresh from read-backs; edits apply on the next step.",
                )
                .small()
                .weak(),
            );
        }

        if let Some((r, o)) = self.orbit_of(i) {
            ui.add_space(4.0);
            ui.label(format!("Orbit around {}", self.sim.bodies()[r].name));
            let period = o.period.map_or("  unbound".into(), sci);
            egui::Grid::new("orbit").num_columns(4).show(ui, |ui| {
                for row in [
                    [("a", sci(o.a)), ("e", fixed(o.e))],
                    [
                        ("period", period),
                        ("incl.", format!("{}°", fixed(o.inc.to_degrees()))),
                    ],
                ] {
                    for (k, v) in row {
                        ui.label(k);
                        ui.monospace(v);
                    }
                    ui.end_row();
                }
            });
        }

        ui.add_space(4.0);
        ui.label("Kick (Δv)");
        ui.horizontal(|ui| {
            for k in &mut self.kick {
                num_box(
                    ui,
                    k,
                    f64::MIN..=f64::MAX,
                    b.vel.length().max(1e-3) * 0.005,
                    sci,
                );
            }
            if ui.button("apply").clicked() {
                edits.push(Edit::Kick(i, DVec3::from_array(self.kick)));
            }
        });
        ui.horizontal(|ui| {
            // Burns along the velocity relative to the reference body (or the centre of mass).
            let reference = self
                .view
                .trail_ref
                .or(self.camera.follow)
                .filter(|&r| r != i);
            let v_ref = reference
                .and_then(|r| self.sim.bodies().get(r))
                .map_or(DVec3::ZERO, |r| r.vel);
            let rel = b.vel - v_ref;
            for (label, f) in [
                ("−10 %", 0.9),
                ("−1 %", 0.99),
                ("+1 %", 1.01),
                ("+10 %", 1.1),
            ] {
                if ui
                    .small_button(label)
                    .on_hover_text("Prograde/retrograde burn: scale the relative speed")
                    .clicked()
                {
                    edits.push(Edit::Kick(i, rel * (f - 1.0)));
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Follow").on_hover_text("F").clicked() {
                self.camera.focus(i);
            }
            if ui.button("Trails relative to it").clicked() {
                self.view.trail_ref = Some(i);
            }
            if b.alive && ui.button("Remove").on_hover_text("Delete").clicked() {
                edits.push(Edit::Remove(i));
                self.selected = None;
            }
        });
    }

    fn add_body_ui(&mut self, ui: &mut egui::Ui, edits: &mut Vec<Edit>) {
        egui::CollapsingHeader::new("Add a body")
            .default_open(false)
            .show(ui, |ui| {
                egui::Grid::new("add").num_columns(2).show(ui, |ui| {
                    ui.label("mass");
                    let parent = self.selected.and_then(|i| self.sim.bodies().get(i));
                    let scale = parent.map_or(1.0, |b| b.mass).max(1e-12);
                    sci_drag_from(ui, &mut self.satellite_mass, 1e-3 * scale);
                    self.satellite_mass = self.satellite_mass.max(0.0);
                    ui.end_row();
                    ui.label("orbit radius");
                    sci_drag(ui, &mut self.satellite_distance);
                    self.satellite_distance = self.satellite_distance.max(1e-9);
                    ui.end_row();
                });
                let n = self.sim.len();
                let g = self.sim.params().g;
                if let Some(parent) = self
                    .selected
                    .and_then(|i| self.sim.bodies().get(i))
                    .cloned()
                    && ui
                        .button(format!("Add satellite of {}", parent.name))
                        .clicked()
                {
                    let mu = g * (parent.mass + self.satellite_mass);
                    let (p, v) = circular_orbit(mu, self.satellite_distance, 0.0, DVec3::Z);
                    let body = Body::new(
                        format!("satellite {n}"),
                        self.satellite_mass,
                        parent.pos + p,
                        parent.vel + v,
                    )
                    .with_radius(parent.radius * 0.3)
                    .with_color([0.85, 0.95, 1.0]);
                    edits.push(Edit::Add(body));
                }
                if ui.button("Add body at view centre, at rest").clicked() {
                    let origin = self.camera.origin(self.sim.bodies());
                    let vel = self
                        .camera
                        .follow
                        .and_then(|i| self.sim.bodies().get(i))
                        .map_or(DVec3::ZERO, |b| b.vel);
                    edits.push(Edit::Add(
                        Body::new(format!("body {n}"), self.satellite_mass, origin, vel)
                            .with_color([1.0, 0.95, 0.8]),
                    ));
                }
            });
    }

    fn diagnostics_panel(&mut self, ui: &mut egui::Ui) {
        let (mut log, mut tab) = (self.plot_log, self.plot_tab);
        let d = self.sim.diagnostics();
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(330.0);
                ui.strong("Conservation");
                if let Some(s) = d.latest() {
                    egui::Grid::new("diag").num_columns(2).show(ui, |ui| {
                        let mut row = |k: &str, v: String| {
                            ui.label(k);
                            ui.monospace(v);
                            ui.end_row();
                        };
                        row("E", sci(s.energy()));
                        row("ΔE/|E₀|", sci(s.de_rel));
                        row(
                            "T / U",
                            format!("{} / {}", sci(s.kinetic), sci(s.potential)),
                        );
                        row("2T/|U|", fixed(s.virial));
                        row("|P|", sci(s.momentum.length()));
                        row("|L|", sci(s.angular_momentum.length()));
                        row(
                            "centre of mass",
                            format!("{} {} {}", sci(s.com.x), sci(s.com.y), sci(s.com.z)),
                        );
                    });
                    ui.label(
                        RichText::new(format!(
                            "energy epoch {} (edits reset the baseline)",
                            d.epoch
                        ))
                        .small()
                        .weak(),
                    );
                } else {
                    ui.label("waiting for the first sample…");
                }
            });
            ui.separator();
            ui.vertical(|ui| {
                let chaos = self.sim.ensemble().is_some();
                let orbit = self.orbit.pair.is_some();
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut tab, PlotTab::Energy, "Energy drift");
                    if chaos {
                        ui.selectable_value(&mut tab, PlotTab::Divergence, "Divergence");
                    }
                    if orbit {
                        ui.selectable_value(&mut tab, PlotTab::Orbit, "Orbit");
                    }
                });
                match tab {
                    PlotTab::Divergence if chaos => return self.divergence_plot(ui),
                    PlotTab::Orbit if orbit => return self.orbit_plot(ui),
                    _ => {}
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut log, "log₁₀|ΔE/E₀|");
                });
                let epoch = d.epoch;
                let samples: Vec<_> = d.history.iter().filter(|s| s.epoch == epoch).collect();
                let stride = (samples.len() / 3000).max(1);
                let points: Vec<[f64; 2]> = samples
                    .iter()
                    .step_by(stride)
                    .map(|s| {
                        [
                            s.t,
                            if log {
                                s.de_rel.abs().max(1e-17).log10()
                            } else {
                                s.de_rel
                            },
                        ]
                    })
                    .collect();
                Plot::new("drift").allow_scroll(false).show(ui, |plot| {
                    plot.line(Line::new("ΔE/E₀", points).color(Color32::from_rgb(120, 180, 255)));
                });
            });
        });
        (self.plot_log, self.plot_tab) = (log, tab);
    }

    fn chaos_controls(&mut self, ui: &mut egui::Ui) {
        let blocker = self.sim.chaos_blocker();
        let mut restart = ui
            .add_enabled(
                blocker.is_none(),
                egui::Checkbox::new(&mut self.chaos_on, "run perturbed copies"),
            )
            .on_hover_text(
                "Run many copies of the system next to it, each with one body moved by a tiny \
                 amount. If the system is chaotic they fan out and lose all resemblance.",
            )
            .on_disabled_hover_text(blocker.unwrap_or_default())
            .changed();
        if restart && self.chaos_on {
            self.plot_tab = PlotTab::Divergence;
        }
        if !self.chaos_on || blocker.is_some() {
            if restart {
                self.restart_chaos();
            }
            return;
        }
        // Restart when a slider is released, not at every value it passes.
        let done = |r: egui::Response| r.drag_stopped() || (r.changed() && !r.dragged());
        restart |= done(slider(ui, &mut self.chaos.copies, 8..=1000, true, "copies"));
        restart |= done(
            slider(ui, &mut self.chaos.amplitude, 1e-12..=0.1, true, "offset")
                .on_hover_text("Largest initial offset, relative to the size of the system."),
        );
        if ui
            .checkbox(&mut self.chaos.rainbow, "colour by offset")
            .changed()
        {
            self.sim.set_chaos_rainbow(self.chaos.rainbow);
        }
        if ui
            .button("Restart copies from here")
            .on_hover_text("Bring all copies back to the current state, plus their offsets.")
            .clicked()
        {
            restart = true;
        }
        if restart {
            self.restart_chaos();
        }
        if let Some(e) = self.sim.ensemble() {
            let unit = if self.time_unit.is_empty() {
                ""
            } else {
                self.time_unit
            };
            let growth = e.lyapunov().filter(|l| *l > 0.0);
            let value = |x: Option<f64>| x.map_or(format!("{:>9}", "–"), sci);
            let text = RichText::new(format!(
                "λ {}   ×10 every {} {unit}",
                value(growth),
                value(growth.map(|l| std::f64::consts::LN_10 / l)),
            ))
            .monospace();
            ui.label(text).on_hover_text(
                "λ: largest Lyapunov exponent, from the growth of the median distance while it is \
                 still small. A steady straight line in the Divergence plot means chaos.",
            );
        }
    }

    /// Distance of the copies from the original over time.
    fn divergence_plot(&self, ui: &mut egui::Ui) {
        let Some(e) = self.sim.ensemble() else {
            return;
        };
        ui.strong("log₁₀(distance / size)");
        let stride = (e.history.len() / 1000).max(1);
        let line = |f: &dyn Fn(&crate::sim::ensemble::Divergence) -> f64| -> Vec<[f64; 2]> {
            e.history
                .iter()
                .step_by(stride)
                .map(|d| [d.t, f(d).max(1e-17).log10()])
                .collect()
        };
        Plot::new("divergence")
            .allow_scroll(false)
            .show(ui, |plot| {
                for k in 0..crate::sim::ensemble::TRACKED {
                    plot.line(
                        Line::new("copy", line(&|d| d.tracked[k] as f64))
                            .color(Color32::from_rgba_unmultiplied(140, 160, 190, 40))
                            .width(1.0),
                    );
                }
                for (name, points) in [("10 %", line(&|d| d.low)), ("90 %", line(&|d| d.high))] {
                    plot.line(Line::new(name, points).color(Color32::from_rgb(150, 110, 60)));
                }
                plot.line(
                    Line::new("median", line(&|d| d.median))
                        .color(Color32::from_rgb(255, 180, 80))
                        .width(2.0),
                );
            });
    }

    /// Eccentricity and inclination of the selected body.
    fn orbit_plot(&self, ui: &mut egui::Ui) {
        let Some((i, r)) = self.orbit.pair else {
            return;
        };
        let name = |i: usize| self.sim.bodies().get(i).map_or("", |b| b.name.as_str());
        ui.horizontal(|ui| {
            ui.strong(format!("Orbit of {} around {}", name(i), name(r)));
            ui.colored_label(ORBIT_E, "e");
            ui.colored_label(ORBIT_I, "i / 90°");
        });
        let stride = (self.orbit.points.len() / 3000).max(1);
        let points = |f: &dyn Fn(&(f64, f64, f64)) -> f64| -> Vec<[f64; 2]> {
            let all = self.orbit.points.iter().step_by(stride);
            all.map(|p| [p.0, f(p)]).collect()
        };
        Plot::new("orbit-plot")
            .allow_scroll(false)
            .include_y(0.0)
            .include_y(1.0)
            .show(ui, |plot| {
                plot.line(Line::new("e", points(&|p| p.1)).color(ORBIT_E));
                plot.line(Line::new("i / 90°", points(&|p| p.2 / 90.0)).color(ORBIT_I));
            });
    }

    fn viewport(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let ctx = ui.ctx().clone();
        let size = [rect.width(), rect.height()];

        let shift = ctx.input(|i| i.modifiers.shift);
        let delta = response.drag_delta();
        if response.dragged_by(egui::PointerButton::Primary) && !shift {
            self.camera.orbit(delta.x, delta.y);
        } else if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
            || (response.dragged_by(egui::PointerButton::Primary) && shift)
        {
            self.camera.pan(delta.x, delta.y, size[1]);
        }
        if response.hovered() {
            let (scroll, zoom) = ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            if scroll != 0.0 || zoom != 1.0 {
                self.camera.zoom((-scroll * 0.002).exp() / zoom);
            }
        }
        let pick = |cam: &Camera, bodies: &[Body]| {
            response.interact_pointer_pos().and_then(|p| {
                let local = p - rect.min;
                cam.pick(bodies, [local.x, local.y], size, 14.0)
            })
        };
        if response.double_clicked() {
            if let Some(i) = pick(&self.camera, self.sim.bodies()) {
                self.selected = Some(i);
                self.camera.focus(i);
            }
        } else if response.clicked() {
            self.selected = pick(&self.camera, self.sim.bodies());
        }

        // Taken every frame, even when nothing is drawn, so points don't pile up.
        let trail_points = self.sim.take_trail_points();
        let ppp = ctx.pixels_per_point();
        let size_px = [
            (rect.width() * ppp).round() as u32,
            (rect.height() * ppp).round() as u32,
        ];
        if size_px[0] == 0 || size_px[1] == 0 {
            return;
        }
        let Some(rs) = frame.wgpu_render_state() else {
            return;
        };
        let scene = self.sim.scene();
        let texture = {
            let mut egui_renderer = rs.renderer.write();
            self.renderer.render(
                &mut egui_renderer,
                RenderFrame {
                    bodies: scene.0,
                    count: scene.1,
                    camera: &self.camera,
                    settings: &self.view,
                    selected: self.selected,
                    record_trail: self.steps_this_frame > 0,
                    // With copies on screen, all trails are sampled together, once per frame.
                    trail_points: trail_points
                        .as_deref()
                        .filter(|_| self.sim.ensemble().is_none()),
                    size_px,
                    sized: self.sim.sized(),
                    version: self.sim.version(),
                },
            )
        };
        let painter = ui.painter_at(rect);
        painter.image(
            texture,
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        let bodies = self.sim.bodies();
        if bodies.len() <= LABEL_LIMIT || self.selected.is_some() {
            let frame = self.camera.frame(bodies);
            let labelled: Box<dyn Iterator<Item = usize>> = if bodies.len() <= LABEL_LIMIT {
                Box::new(0..bodies.len())
            } else {
                Box::new(self.selected.into_iter())
            };
            for i in labelled {
                let b = &bodies[i];
                if !b.alive {
                    continue;
                }
                if let Some(p) = self.camera.project(b.pos, &frame, size) {
                    let at = rect.min + egui::vec2(p[0] + 8.0, p[1] - 8.0);
                    let color = if self.selected == Some(i) {
                        Color32::WHITE
                    } else {
                        Color32::from_gray(150)
                    };
                    painter.text(
                        at,
                        egui::Align2::LEFT_BOTTOM,
                        &b.name,
                        egui::FontId::proportional(12.0),
                        color,
                    );
                }
            }
        }
        // A turning view looks like an ordinary one with odd motion, so say so, and mark the
        // points that stand still in it.
        let pair = self.camera.corotate;
        if let Some((a, b)) = pair.and_then(|(a, b)| Some((bodies.get(a)?, bodies.get(b)?))) {
            let grey = Color32::from_gray(170);
            let font = egui::FontId::proportional(12.0);
            painter.text(
                rect.left_top() + egui::vec2(12.0, 10.0),
                egui::Align2::LEFT_TOP,
                format!("View turns with {} around {}", a.name, b.name),
                egui::FontId::proportional(14.0),
                grey,
            );
            let frame = self.camera.frame(bodies);
            let mark = |pos: DVec3, name: &str, cross: bool| {
                let Some(p) = self.camera.project(pos, &frame, size) else {
                    return;
                };
                let c = rect.min + egui::vec2(p[0], p[1]);
                if cross {
                    for d in [egui::vec2(5.0, 5.0), egui::vec2(5.0, -5.0)] {
                        painter.line_segment([c - d, c + d], (1.5, Color32::WHITE));
                    }
                }
                let at = c + egui::vec2(8.0, -8.0);
                // A dark copy underneath keeps the name readable over a crowd of bodies.
                for (shift, color) in [(1.0, Color32::BLACK), (0.0, Color32::WHITE)] {
                    let at = at + egui::Vec2::splat(shift);
                    painter.text(at, egui::Align2::LEFT_BOTTOM, name, font.clone(), color);
                }
            };
            if bodies.len() > LABEL_LIMIT {
                mark(a.pos, &a.name, false);
                mark(b.pos, &b.name, false);
            }
            // L4 leads and L5 trails, in the direction `a` goes round. They are only stable (and
            // worth marking) next to a much lighter body.
            if a.mass * 25.0 < b.mass {
                let (d, v) = (a.pos - b.pos, a.vel - b.vel);
                let ahead = (d.x * v.y - d.y * v.x).signum() * std::f64::consts::FRAC_PI_3;
                mark(b.pos + glam::DQuat::from_rotation_z(ahead) * d, "L4", true);
                mark(b.pos + glam::DQuat::from_rotation_z(-ahead) * d, "L5", true);
            }
        }
        if !self.running {
            painter.text(
                rect.right_top() + egui::vec2(-12.0, 10.0),
                egui::Align2::RIGHT_TOP,
                "paused",
                egui::FontId::proportional(14.0),
                Color32::from_rgb(255, 200, 120),
            );
        }
    }
}

impl GravityApp {
    /// Steps per second over windows of ≥ 0.5 s (longer when steps are sliced over frames).
    fn measure_speed(&mut self, dt: f32) {
        if !self.running {
            self.rate_window = (0, 0.0);
            return;
        }
        self.rate_window.0 += self.steps_this_frame;
        self.rate_window.1 += dt;
        let (steps, secs) = self.rate_window;
        if secs >= 0.5 && (steps > 0 || secs >= 10.0) {
            self.steps_per_sec = steps as f64 / secs as f64;
            self.rate_window = (0, 0.0);
        }
    }
}

/// Use the macOS system fonts: SF Pro and SF Mono, then Apple Symbols for the monochrome UI
/// symbols they lack (⇄ ☉ ⟲…), at macOS sizes. Anything still missing comes from eframe's
/// system font fallback; egui's bundled fonts are used on systems without these files.
pub fn install_system_fonts(ctx: &egui::Context) {
    use egui::{FontFamily, FontId, TextStyle};
    const FONTS: &str = "/System/Library/Fonts";
    let mut fonts = egui::FontDefinitions::default();
    let mut load = |name: &str, file: &str| {
        let bytes = std::fs::read(format!("{FONTS}/{file}")).ok()?;
        fonts
            .font_data
            .insert(name.to_owned(), Arc::new(egui::FontData::from_owned(bytes)));
        Some(name.to_owned())
    };
    let sf_pro = load("SF Pro", "SFNS.ttf");
    let sf_mono = load("SF Mono", "SFNSMono.ttf");
    let symbols = load("Apple Symbols", "Apple Symbols.ttf");
    for (family, primary) in [
        (FontFamily::Proportional, sf_pro),
        (FontFamily::Monospace, sf_mono),
    ] {
        let list = fonts.families.entry(family).or_default();
        // Highest priority first: the text font, then the symbol font, then egui's defaults.
        for name in [primary, symbols.clone()].into_iter().flatten().rev() {
            list.insert(0, name);
        }
    }
    ctx.set_fonts(fonts);
    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Small, FontId::proportional(11.0)),
            (TextStyle::Body, FontId::proportional(13.0)),
            (TextStyle::Button, FontId::proportional(13.0)),
            (TextStyle::Heading, FontId::proportional(15.0)),
            (TextStyle::Monospace, FontId::monospace(12.0)),
        ]
        .into();
    });
}

impl eframe::App for GravityApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let dt = ctx.input(|i| i.unstable_dt).clamp(1e-4, 0.5);
        self.frame_time = 0.9 * self.frame_time + 0.1 * dt;
        self.shortcuts(&ctx);

        egui::Panel::top("toolbar").show(ui, |ui| self.toolbar(ui));
        egui::Panel::left("controls")
            .default_size(310.0)
            .resizable(true)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
            });
        egui::Panel::right("bodies")
            .default_size(330.0)
            .resizable(true)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("bodies-panel")
                    .show(ui, |ui| self.bodies_panel(ui));
            });
        egui::Panel::bottom("diagnostics")
            .default_size(200.0)
            .resizable(true)
            .show(ui, |ui| self.diagnostics_panel(ui));

        // Edits made in the panels above are applied before this step, so they land this frame.
        self.sim.frame_budget = Some(Duration::from_secs_f32(self.budget_ms / 1e3));
        // About a pixel at the current zoom: finer trail detail would be invisible.
        self.sim.trail_resolution = self.camera.distance as f64 * 1e-3;
        let (requested, max_time) = if !self.running {
            (self.pending_steps, f64::INFINITY)
        } else if self.pace_by_time {
            // Owe at most a tenth of a second, so a slow stretch isn't followed by a rush.
            self.time_debt = (self.time_debt + self.speed * f64::from(dt)).min(0.1 * self.speed);
            let steps = if self.time_debt > 0.0 {
                TIME_PACED_MAX_STEPS
            } else {
                0
            };
            (steps, self.time_debt.max(0.0))
        } else {
            (self.steps_per_frame, f64::INFINITY)
        };
        let before = self.sim.time();
        self.steps_this_frame = self.sim.advance_for(requested, max_time);
        if self.running && self.pace_by_time {
            self.time_debt -= (self.sim.time() - before).abs();
        }
        self.pending_steps = self.pending_steps.saturating_sub(self.steps_this_frame);
        self.measure_speed(dt);
        match self.selected.and_then(|i| Some((i, self.orbit_of(i)?))) {
            Some((i, (r, o))) if self.steps_this_frame > 0 => {
                self.orbit.record((i, r), self.sim.time(), &o);
            }
            Some(_) => {}
            None => self.orbit = OrbitHistory::default(),
        }

        egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui, frame));
        if self.running || self.pending_steps > 0 || self.sim.backend() == BackendKind::Gpu {
            // The GPU backend also needs frames to collect pending read-backs.
            ctx.request_repaint();
        }
    }
}

// ---------------------------------------------------------------------- widgets
#[derive(Clone, Copy)]
pub enum Icon {
    Play,
    Pause,
    Step,
    Reset,
}

/// A button with a vector icon. On macOS, ⏸ and ⏭ exist only as colour emoji, so the
/// playback icons are drawn rather than taken from a font. They match the text colour in every state.
pub fn icon_button(ui: &mut egui::Ui, icon: Icon, label: &str) -> egui::Response {
    let font = egui::TextStyle::Button.resolve(ui.style());
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, Color32::PLACEHOLDER);
    let pad = ui.spacing().button_padding;
    let icon_size = (galley.size().y * 0.72).round();
    let gap = 5.0;
    let size = egui::vec2(
        2.0 * pad.x + icon_size + gap + galley.size().x,
        (galley.size().y + 2.0 * pad.y).max(ui.spacing().interact_size.y),
    );
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let v = ui.style().interact(&response);
        let painter = ui.painter();
        painter.rect(
            rect.expand(v.expansion),
            v.corner_radius,
            v.weak_bg_fill,
            v.bg_stroke,
            egui::StrokeKind::Inside,
        );
        let color = v.text_color();
        let icon_rect = egui::Rect::from_center_size(
            egui::pos2(rect.left() + pad.x + icon_size / 2.0, rect.center().y),
            egui::vec2(icon_size, icon_size),
        );
        paint_icon(painter, icon, icon_rect, color);
        let text_pos = egui::pos2(
            icon_rect.right() + gap,
            rect.center().y - galley.size().y / 2.0,
        );
        painter.galley(text_pos, galley, color);
    }
    response
}

fn paint_icon(painter: &egui::Painter, icon: Icon, r: egui::Rect, color: Color32) {
    use egui::{Shape, Stroke, pos2};
    let at = |x: f32, y: f32| pos2(r.left() + x * r.width(), r.top() + y * r.height());
    let triangle = |x0: f32, x1: f32| {
        Shape::convex_polygon(
            vec![at(x0, 0.08), at(x1, 0.5), at(x0, 0.92)],
            color,
            Stroke::NONE,
        )
    };
    let bar = |x0: f32, x1: f32| {
        Shape::rect_filled(
            egui::Rect::from_min_max(at(x0, 0.1), at(x1, 0.9)),
            1.0,
            color,
        )
    };
    match icon {
        Icon::Play => {
            painter.add(triangle(0.15, 0.95));
        }
        Icon::Pause => {
            painter.add(bar(0.15, 0.4));
            painter.add(bar(0.6, 0.85));
        }
        Icon::Step => {
            painter.add(triangle(0.05, 0.7));
            painter.add(bar(0.75, 0.95));
        }
        Icon::Reset => {
            // Counter-clockwise circular arrow (270° of arc), head at the end of the arc.
            use std::f32::consts::{FRAC_PI_2, PI};
            let (c, radius) = (r.center(), 0.38 * r.width());
            // Angles are counter-clockwise from +x, on screen (y points down).
            let point = |a: f32| c + radius * egui::vec2(a.cos(), -a.sin());
            let (start, sweep) = (-FRAC_PI_2 + 0.35, 1.5 * PI);
            let arc: Vec<_> = (0..=32)
                .map(|k| point(start + sweep * k as f32 / 32.0))
                .collect();
            painter.add(Shape::line(
                arc,
                Stroke::new((0.13 * r.width()).max(1.3), color),
            ));
            let end = start + sweep;
            let base = point(end);
            let tangent = egui::vec2(-end.sin(), -end.cos()); // direction of increasing angle
            let radial = (base - c).normalized();
            painter.add(Shape::convex_polygon(
                vec![
                    base + radial * 0.24 * r.width(),
                    base + tangent * 0.3 * r.width(),
                    base - radial * 0.24 * r.width(),
                ],
                color,
                Stroke::NONE,
            ));
        }
    }
}

fn color32(c: [f32; 3]) -> Color32 {
    let f = |x: f32| (x.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
    Color32::from_rgb(f(c[0]), f(c[1]), f(c[2]))
}

/// Number box of a fixed size. It shows 3 significant digits, and the exact value on hover and
/// while editing: egui writes the text back when a box loses focus, so editing the short form
/// would round the value.
fn num_box<T: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    value: &mut T,
    range: std::ops::RangeInclusive<T>,
    speed: f64,
    short: fn(f64) -> String,
) -> egui::Response {
    ui.scope(|ui| {
        ui.style_mut().drag_value_text_style = egui::TextStyle::Monospace;
        // Room for the longest text `num` gives.
        let font = egui::TextStyle::Monospace.resolve(ui.style());
        let digit = ui.fonts_mut(|f| f.glyph_width(&font, '0'));
        ui.spacing_mut().interact_size.x =
            (9.0 * digit + 2.0 * ui.spacing().button_padding.x).ceil() + 1.0;
        // The box takes this ID, both as a button and as a text field.
        let id = ui.next_auto_id();
        let editing = ui.memory(|m| m.has_focus(id));
        // egui may still store the typed text one frame after the edit ended.
        let was_editing = ui.data_mut(|d| {
            let last = d.get_temp_mut_or_default::<bool>(id.with("editing"));
            std::mem::replace(last, editing)
        });
        let before = *value;
        let shown = before.to_f64();
        let mut response = ui.add(
            egui::DragValue::new(value)
                .update_while_editing(false)
                .range(range)
                .clamp_existing_to_range(false)
                .speed(speed)
                .clip_text(true)
                .custom_formatter(move |v, _| {
                    if editing || T::INTEGRAL {
                        exact(v)
                    } else {
                        short(v)
                    }
                }),
        );
        // Typed values only count once confirmed with Enter; anything else that ends the edit
        // (clicking elsewhere, Tab, Escape) cancels it.
        if (editing || was_editing) && !ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            *value = before;
            response.flags.remove(egui::response::Flags::CHANGED);
        }
        if response.clicked() || response.gained_focus() {
            // egui selects as many characters as the short text has; select the exact one whole,
            // so that typing replaces all of it.
            let mut state = egui::TextEdit::load_state(ui.ctx(), response.id).unwrap_or_default();
            let all = egui::text::CCursorRange::two(
                egui::text::CCursor::new(0),
                egui::text::CCursor::new(64),
            );
            state.cursor.set_char_range(Some(all));
            state.store(ui.ctx(), response.id);
        }
        if T::INTEGRAL {
            response
        } else {
            response.on_hover_text(format!("{} · Enter to apply, Esc to cancel", exact(shown)))
        }
    })
    .inner
}

/// Number box for any order of magnitude.
fn sci_drag(ui: &mut egui::Ui, value: &mut f64) -> bool {
    sci_drag_from(ui, value, 0.0)
}

/// Like [`sci_drag`], for values that may be zero: `scale` is a typical size of the value, so
/// that dragging away from zero starts somewhere useful.
fn sci_drag_from(ui: &mut egui::Ui, value: &mut f64, scale: f64) -> bool {
    let speed = if *value == 0.0 {
        (scale * 1e-3).max(1e-12)
    } else {
        (value.abs() * 0.005).max(1e-12)
    };
    num_box(ui, value, f64::MIN..=f64::MAX, speed, sci).changed()
}

/// Slider with a [`num_box`] and a label.
fn slider<T: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    value: &mut T,
    range: std::ops::RangeInclusive<T>,
    logarithmic: bool,
    label: &str,
) -> egui::Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().slider_width = 80.0;
        let bar = ui.add(
            egui::Slider::new(value, range.clone())
                .logarithmic(logarithmic)
                .show_value(false),
        );
        let speed = if logarithmic {
            value.to_f64().abs() * 0.01
        } else {
            (range.end().to_f64() - range.start().to_f64()) * 0.003
        };
        let speed = speed.max(if T::INTEGRAL { 0.05 } else { 1e-14 });
        let number = num_box(ui, value, range, speed, num);
        let label = ui.label(label);
        bar.labelled_by(label.id) | number.labelled_by(label.id)
    })
    .inner
}

fn vec_drag(ui: &mut egui::Ui, v: &mut DVec3) -> bool {
    let speed = (v.length() * 0.002).max(1e-9);
    let mut changed = false;
    ui.horizontal(|ui| {
        for c in [&mut v.x, &mut v.y, &mut v.z] {
            changed |= num_box(ui, c, f64::MIN..=f64::MAX, speed, sci).changed();
        }
    });
    changed
}

/// 1234567 → "1.23 M": 3 significant digits at a fixed width.
fn si(x: f64) -> String {
    // 999.5 would round up to four digits.
    let (v, unit) = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")]
        .into_iter()
        .find(|(s, _)| x >= 0.9995 * *s)
        .map_or((x, ""), |(s, u)| (x / s, u));
    if unit.is_empty() {
        format!("{:>8}", num(v))
    } else {
        format!("{:>6} {unit}", num(v))
    }
}

/// 3 significant digits in scientific notation, always 9 characters: `+1.23e-04`.
fn sci(x: f64) -> String {
    let text = format!("{x:+.2e}");
    match text.split_once('e') {
        Some((mantissa, exp)) => format!("{mantissa}e{:+03}", exp.parse::<i32>().unwrap_or(0)),
        None => format!("{text:>9}"), // inf / NaN
    }
}

/// 3 significant digits, in at most 9 characters: `0.0123`, `-45.6`, `1.23e-07`.
fn num(x: f64) -> String {
    if x == 0.0 {
        return "0.00".into();
    }
    // Format first: the exponent must be that of the rounded value.
    let text = format!("{x:.2e}");
    let Some((mantissa, exp)) = text.split_once('e') else {
        return text; // inf / NaN
    };
    match exp.parse::<i32>().unwrap_or(0) {
        e @ -2..=2 => format!("{x:.0$}", (2 - e) as usize),
        e => format!("{mantissa}e{e:+03}"),
    }
}

/// [`num`], padded so that a changing value keeps its width in monospaced text.
fn fixed(x: f64) -> String {
    format!("{:>9}", num(x))
}

/// Shortest text that reads back as exactly `x`.
fn exact(x: f64) -> String {
    let sci = x != 0.0 && !(1e-4..1e9).contains(&x.abs());
    let single = x as f32;
    match (f64::from(single) == x, sci) {
        (true, false) => format!("{single}"),
        (true, true) => format!("{single:e}"),
        (false, false) => format!("{x}"),
        (false, true) => format!("{x:e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_have_three_digits_and_a_fixed_width() {
        for (x, text) in [
            (0.0, "0.00"),
            (1.0, "1.00"),
            (-45.64, "-45.6"),
            (0.012345, "0.0123"),
            (999.4, "999"),
            (999.9, "1.00e+03"),
            (9.999, "10.0"),
            (-1.2345e-7, "-1.23e-07"),
        ] {
            assert_eq!(num(x), text);
            assert_eq!(fixed(x).len(), 9);
        }
        for (x, text) in [
            (0.0, "+0.00e+00"),
            (1.8, "+1.80e+00"),
            (-45.64, "-4.56e+01"),
            (9.999e-5, "+1.00e-04"),
        ] {
            assert_eq!(sci(x), text);
        }
        for x in [0.0, 9.0, 999.6, 1234.0, 3.3e10, 999_999.0] {
            assert_eq!(si(x).len(), 8, "{:?}", si(x));
        }
    }

    #[test]
    fn exact_text_reads_back_unchanged() {
        for x in [
            0.1,
            1.0 / 3.0,
            1.6f32 as f64,
            -1.234567890123e-13,
            6.02e23,
            1048576.0,
        ] {
            assert_eq!(exact(x).parse::<f64>().unwrap() as f32, x as f32);
        }
        for x in [0.1, 1.0 / 3.0, -1.234567890123e-13, 1048576.0] {
            assert_eq!(exact(x).parse::<f64>().unwrap(), x);
        }
        assert_eq!(exact(1.6f32 as f64), "1.6");
    }

    /// Clicking into a number box and out again leaves the value alone, and neither the value
    /// nor editing changes the size of the box.
    #[test]
    fn number_boxes_keep_their_size_and_value() {
        let ctx = egui::Context::default();
        let mut value = 0.012_345_678_9;
        let mut rect = egui::Rect::NOTHING;
        let mut frame = |events: Vec<egui::Event>, value: &mut f64| {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut focused = false;
            let _ = ctx.run_ui(input, |ui| {
                let r = num_box(ui, value, f64::MIN..=f64::MAX, 0.01, sci);
                rect = r.rect;
                focused = r.has_focus();
            });
            (rect, focused)
        };
        let click = |pos: egui::Pos2, pressed: bool| {
            let button = egui::PointerButton::Primary;
            let modifiers = egui::Modifiers::NONE;
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button,
                    pressed,
                    modifiers,
                },
            ]
        };
        frame(vec![], &mut value);
        let (idle, _) = frame(vec![], &mut value);
        frame(click(idle.center(), true), &mut value);
        frame(click(idle.center(), false), &mut value);
        frame(vec![], &mut value);
        let (editing, focused) = frame(vec![], &mut value);
        assert!(focused, "the box didn't enter edit mode");
        let outside = idle.max + egui::vec2(50.0, 50.0);
        frame(click(outside, true), &mut value);
        frame(click(outside, false), &mut value);
        let (_, focused) = frame(vec![], &mut value);
        assert!(!focused);
        assert_eq!(value, 0.012_345_678_9);
        assert!(
            (editing.width() - idle.width()).abs() < 0.5,
            "{idle} vs {editing}"
        );
        // Typing replaces the whole value, not just the digits that were on show.
        frame(click(idle.center(), true), &mut value);
        frame(click(idle.center(), false), &mut value);
        frame(vec![], &mut value);
        // Nothing changes while typing, only on Enter.
        let key = |key: egui::Key| egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let text = |t: &str| vec![egui::Event::Text(t.into())];
        frame(vec![key(egui::Key::Backspace)], &mut value);
        frame(text("0.005"), &mut value);
        frame(vec![], &mut value);
        assert_eq!(value, 0.012_345_678_9);
        frame(vec![key(egui::Key::Enter)], &mut value);
        frame(vec![], &mut value);
        frame(vec![], &mut value);
        assert_eq!(value, 0.005);
        // Clicking elsewhere or Escape drops the edit.
        for cancel in [click(outside, true), vec![key(egui::Key::Escape)]] {
            frame(click(idle.center(), true), &mut value);
            frame(click(idle.center(), false), &mut value);
            frame(vec![], &mut value);
            frame(text("9"), &mut value);
            frame(cancel, &mut value);
            frame(click(outside, false), &mut value);
            let (_, focused) = frame(vec![], &mut value);
            assert!(!focused);
            assert_eq!(value, 0.005);
        }
        for mut other in [0.0, -1.234e-7, 123.4, -9.87e12] {
            let (r, _) = frame(vec![], &mut other);
            assert!((r.width() - idle.width()).abs() < 0.5, "{other}: {r}");
        }
    }
}
