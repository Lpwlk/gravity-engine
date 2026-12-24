//! f64 direct-summation backend (rayon-parallel over bodies).

use std::ops::Range;
use std::time::Instant;

use glam::DVec3;
use rayon::prelude::*;

use super::body::Body;
use super::params::{Integrator, SimParams};
use super::stepper::{Action, Phase, Plan, Stepper, Work};

/// Below this many target bodies the thread-pool overhead outweighs the parallel speed-up.
const PAR_THRESHOLD: usize = 96;
/// RK4 cannot be sliced across frames (its stages need whole force passes), so it is limited
/// to systems small enough for a step to always fit in a frame.
pub const RK4_MAX_BODIES: usize = 2048;
/// The adaptive time step needs an O(N²) scan of pair time-scales per step.
pub const ADAPTIVE_MAX_BODIES: usize = 1024;
/// Force chunks are multiples of this many bodies.
const GRANULE: u32 = 64;
/// Trails record a point whenever a body has turned by more than this angle (cos 3°).
const TRACE_TURN_COS: f64 = 0.998_63;
/// Upper bound on extra trail points per frame (a frame always ends with one).
const TRACE_MAX_PER_FRAME: usize = 512;
/// Cost of one action, in pair interactions (~10 µs of fixed overhead).
const OVERHEAD: f64 = 2e4;

/// Acceleration and specific potential φᵢ = -G Σⱼ mⱼ / √(rᵢⱼ² + ε²) of the bodies in `range`,
/// written to `acc[k]`, `pot[k]` for body `range.start + k`.
///
/// `mass` must hold 0 for removed bodies so that they exert no force.
pub fn forces(
    pos: &[DVec3],
    mass: &[f64],
    g: f64,
    eps2: f64,
    range: Range<usize>,
    acc: &mut [DVec3],
    pot: &mut [f64],
) {
    let one = |i: usize| -> (DVec3, f64) {
        let pi = pos[i];
        let (mut a, mut phi) = (DVec3::ZERO, 0.0);
        for (j, (&pj, &mj)) in pos.iter().zip(mass).enumerate() {
            if j == i || mj == 0.0 {
                continue;
            }
            let d = pj - pi;
            let inv = (d.length_squared() + eps2).sqrt().recip();
            let m_inv = mj * inv;
            phi -= m_inv;
            a += d * (m_inv * inv * inv);
        }
        (a * g, phi * g)
    };
    let start = range.start;
    if range.len() >= PAR_THRESHOLD {
        acc.par_iter_mut()
            .zip(pot.par_iter_mut())
            .enumerate()
            .with_min_len(8)
            .for_each(|(k, (a, p))| (*a, *p) = one(start + k));
    } else {
        for (k, (a, p)) in acc.iter_mut().zip(pot.iter_mut()).enumerate() {
            (*a, *p) = one(start + k);
        }
    }
}

/// `(kick before drift, drift, kick after forces)` per sub-step, as fractions of dt.
pub fn sub_steps(integrator: Integrator) -> &'static [(f64, f64, f64)] {
    use super::params::{YOSHIDA_W0 as W0, YOSHIDA_W1 as W1};
    match integrator {
        // Kick with the cached acceleration, then drift: symplectic Euler.
        Integrator::Euler => &[(1.0, 1.0, 0.0)],
        Integrator::Leapfrog | Integrator::Rk4 => &[(0.5, 1.0, 0.5)],
        Integrator::Yoshida4 => &[
            (0.5 * W1, W1, 0.5 * W1),
            (0.5 * W0, W0, 0.5 * W0),
            (0.5 * W1, W1, 0.5 * W1),
        ],
    }
}

pub struct CpuEngine {
    pub pos: Vec<DVec3>,
    pub vel: Vec<DVec3>,
    /// Gravitating mass (0 for removed bodies).
    mass: Vec<f64>,
    alive: Vec<bool>,
    acc: Vec<DVec3>,
    pot: Vec<f64>,
    /// `acc`/`pot` were evaluated at the current positions, masses, G and ε.
    fresh: bool,
    /// An edit invalidated the cached forces: refresh them at the next step boundary.
    needs_init: bool,
    stepper: Stepper,
    /// Time step of the step in progress (fixed for its duration, even when sliced).
    step_dt: f64,
    /// Measured throughput, in cost units per second.
    rate: f64,
    /// Trail points recorded between frames (small systems only, see [`Tracer`]).
    tracer: Option<Tracer>,
    /// Sizes of the steps taken since the last [`Self::take_steps`], when logging.
    step_log: Option<Vec<f64>>,
}

/// Records trail points between frames, so that a close encounter that happens within one
/// frame still draws as a smooth curve. A point is taken when some body has both turned by
/// more than 3° and moved further than `resolution` (about a pixel) since the last point,
/// plus one at the end of every frame. Visible swings thus get dense points, while calm
/// stretches and sub-pixel encounters don't use up the trail.
struct Tracer {
    /// One `(x, y, z, alive)` per body for each point, oldest first.
    points: Vec<Vec<[f32; 4]>>,
    /// Unit velocity and position of every body at the last point.
    last_dir: Vec<DVec3>,
    last_pos: Vec<DVec3>,
    resolution: f64,
    /// A step completed since the last point.
    moved: bool,
}

impl CpuEngine {
    pub fn new(bodies: &[Body]) -> Self {
        let n = bodies.len();
        Self {
            pos: bodies.iter().map(|b| b.pos).collect(),
            vel: bodies.iter().map(|b| b.vel).collect(),
            mass: bodies.iter().map(Body::active_mass).collect(),
            alive: bodies.iter().map(|b| b.alive).collect(),
            acc: vec![DVec3::ZERO; n],
            pot: vec![0.0; n],
            fresh: false,
            needs_init: true,
            stepper: Stepper::default(),
            step_dt: 0.0,
            rate: 5e8,
            tracer: None,
            step_log: None,
        }
    }

    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Cost units per second this machine sustains (measured).
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Positions and velocities are at a step boundary.
    pub fn at_boundary(&self) -> bool {
        !self.stepper.mid_step()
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

    /// Specific potential at the current positions, if it is known without a force pass.
    pub fn potential(&self) -> Option<&[f64]> {
        (self.fresh && self.at_boundary()).then_some(&self.pot[..])
    }

    /// Compute the potential now (O(N²)); only for small systems.
    pub fn potential_now(&mut self, p: &SimParams) -> &[f64] {
        if !self.fresh {
            self.eval(p, 0..self.len());
            self.fresh = true;
            self.needs_init = false;
        }
        &self.pot
    }

    fn eval(&mut self, p: &SimParams, range: Range<usize>) {
        let eps2 = p.softening * p.softening;
        forces(
            &self.pos,
            &self.mass,
            p.g,
            eps2,
            range.clone(),
            &mut self.acc[range.clone()],
            &mut self.pot[range],
        );
    }

    /// Advance exactly `n` steps with no time budget.
    pub fn step(&mut self, p: &SimParams, n: u32) {
        let mut done = 0;
        while done < n {
            done += self.advance(p, n - done, f64::INFINITY, f64::INFINITY).0;
        }
    }

    /// Step size for the next step: `p.dt`, or the adaptive step (see [`SimParams::adaptive_eta`]).
    pub(crate) fn next_dt(&self, p: &SimParams) -> f64 {
        let Some(eta) = p.adaptive_eta else {
            return p.dt;
        };
        let eps2 = p.softening * p.softening;
        // Smallest squared time-scale over live pairs.
        let mut tau2 = f64::INFINITY;
        for i in 0..self.len() {
            if !self.alive[i] {
                continue;
            }
            for j in i + 1..self.len() {
                if !self.alive[j] {
                    continue;
                }
                let r2 = (self.pos[j] - self.pos[i]).length_squared() + eps2;
                let mu = p.g * (self.mass[i] + self.mass[j]);
                if mu > 0.0 {
                    tau2 = tau2.min(r2 * r2.sqrt() / mu);
                }
                let v2 = (self.vel[j] - self.vel[i]).length_squared();
                if v2 > 0.0 {
                    tau2 = tau2.min(r2 / v2);
                }
            }
        }
        let max = p.dt.abs();
        // The floor keeps a collision from stalling time completely.
        (eta * tau2.sqrt()).clamp(max * 1e-9, max).copysign(p.dt)
    }

    /// Advance up to `max_steps` steps, stopping once `budget` cost units are spent or the
    /// simulated time reaches `max_time` (in |time|). Returns the completed steps and the
    /// simulated time they covered.
    pub fn advance(
        &mut self,
        p: &SimParams,
        max_steps: u32,
        budget: f64,
        max_time: f64,
    ) -> (u32, f64) {
        let started = Instant::now();
        let n = self.len();
        let (mut steps, mut elapsed, mut cost) = (0u32, 0.0f64, 0.0f64);
        if p.integrator == Integrator::Rk4 {
            // Whole steps only; RK4 is restricted to small N so one step always fits.
            let per_step = 4.0 * (n * n) as f64 + 4.0 * OVERHEAD;
            while steps < max_steps
                && elapsed.abs() < max_time
                && (steps == 0 || cost + per_step <= budget)
            {
                let h = self.next_dt(p);
                self.rk4(p, h);
                self.trace(false);
                self.step_log.iter_mut().for_each(|l| l.push(h));
                steps += 1;
                elapsed += h;
                cost += per_step;
            }
        } else {
            let subs = sub_steps(p.integrator);
            // One step per plan, so pacing by simulated time can stop between steps.
            loop {
                let want = u32::from(steps < max_steps && elapsed.abs() < max_time);
                let plan = self.stepper.plan(
                    Work::direct(n as u32, GRANULE, OVERHEAD),
                    subs.len(),
                    self.needs_init,
                    want,
                    budget - cost,
                );
                if plan.actions.is_empty() {
                    break;
                }
                let h = self.execute(p, subs, &plan);
                elapsed += h;
                if plan.steps > 0 {
                    self.step_log.iter_mut().for_each(|l| l.push(h));
                    self.trace(false);
                }
                steps += plan.steps;
                cost += plan.cost;
                if cost >= budget {
                    break;
                }
            }
        }
        let secs = started.elapsed().as_secs_f64();
        if cost > 1e6 && secs > 5e-4 {
            self.rate = 0.8 * self.rate + 0.2 * cost / secs;
        }
        if steps > 0 {
            self.trace(true);
        }
        (steps, elapsed)
    }

    /// Log the size of every step, for copies that must take the same ones.
    pub fn log_steps(&mut self, on: bool) {
        self.step_log = on.then(Vec::new);
    }

    /// Step sizes logged since the last call.
    pub fn take_steps(&mut self) -> Vec<f64> {
        self.step_log
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Record trail points between frames (see [`Tracer`]).
    pub fn set_tracing(&mut self, on: bool) {
        self.tracer = on.then(|| Tracer {
            points: Vec::new(),
            last_dir: self.vel.iter().map(|v| v.normalize_or_zero()).collect(),
            last_pos: self.pos.clone(),
            resolution: 0.0,
            moved: false,
        });
    }

    /// Smallest trail detail worth recording, in length units (about one pixel on screen).
    pub fn set_trace_resolution(&mut self, resolution: f64) {
        if let Some(t) = &mut self.tracer {
            t.resolution = resolution.max(0.0);
        }
    }

    /// Trail points recorded since the last call; `None` when tracing is off.
    pub fn take_trace(&mut self) -> Option<Vec<Vec<[f32; 4]>>> {
        self.tracer.as_mut().map(|t| std::mem::take(&mut t.points))
    }

    /// Called after each step (`end_of_frame` after the last one of a frame).
    fn trace(&mut self, end_of_frame: bool) {
        let Some(t) = &mut self.tracer else {
            return;
        };
        if !end_of_frame {
            t.moved = true;
        }
        if t.last_dir.len() != self.vel.len() {
            t.last_dir.resize(self.vel.len(), DVec3::ZERO);
            t.last_pos.resize(self.pos.len(), DVec3::ZERO);
        }
        let take = if end_of_frame {
            t.moved
        } else {
            let r2 = t.resolution * t.resolution;
            t.points.len() < TRACE_MAX_PER_FRAME
                && (0..self.pos.len()).any(|i| {
                    self.alive[i]
                        && self.vel[i].normalize_or_zero().dot(t.last_dir[i]) < TRACE_TURN_COS
                        && (self.pos[i] - t.last_pos[i]).length_squared() > r2
                })
        };
        if take {
            t.points.push(
                self.pos
                    .iter()
                    .zip(&self.alive)
                    .map(|(p, &alive)| {
                        [
                            p.x as f32,
                            p.y as f32,
                            p.z as f32,
                            if alive { 1.0 } else { 0.0 },
                        ]
                    })
                    .collect(),
            );
            for (d, v) in t.last_dir.iter_mut().zip(&self.vel) {
                *d = v.normalize_or_zero();
            }
            t.last_pos.copy_from_slice(&self.pos);
            t.moved = false;
        }
    }

    /// Run a plan; returns the simulated time of the steps it completed.
    fn execute(&mut self, p: &SimParams, subs: &[(f64, f64, f64)], plan: &Plan) -> f64 {
        let n = self.len() as u32;
        let mut elapsed = 0.0;
        for &action in &plan.actions {
            match action {
                Action::KickDrift(k) => {
                    if k == 0 {
                        self.step_dt = self.next_dt(p);
                    }
                    let (kick, drift, _) = subs[k];
                    self.kick(0..self.len(), kick * self.step_dt);
                    self.drift(drift * self.step_dt);
                    self.fresh = false;
                }
                Action::Force { phase, start, end } => {
                    let range = start as usize..end as usize;
                    self.eval(p, range.clone());
                    if let Phase::Sub(k) = phase {
                        self.kick(range, subs[k].2 * self.step_dt);
                        if k + 1 == subs.len() && end == n {
                            elapsed += self.step_dt;
                        }
                    }
                }
            }
        }
        if plan.init_done {
            self.needs_init = false;
        }
        if self.at_boundary() && (plan.steps > 0 || plan.init_done) && !self.needs_init {
            self.fresh = true;
        }
        elapsed
    }

    fn kick(&mut self, range: Range<usize>, h: f64) {
        if h == 0.0 {
            return;
        }
        for i in range {
            if self.alive[i] {
                self.vel[i] += self.acc[i] * h;
            }
        }
    }

    fn drift(&mut self, h: f64) {
        for ((x, v), &alive) in self.pos.iter_mut().zip(&self.vel).zip(&self.alive) {
            if alive {
                *x += *v * h;
            }
        }
    }

    fn rk4(&mut self, p: &SimParams, h: f64) {
        let n = self.len();
        let eps2 = p.softening * p.softening;
        let (x0, v0) = (self.pos.clone(), self.vel.clone());
        let mut x = x0.clone();
        let (mut sum_x, mut sum_v) = (vec![DVec3::ZERO; n], vec![DVec3::ZERO; n]);
        // Stage k: kx = velocity, kv = acceleration at x. Weights 1, 2, 2, 1.
        let mut kx = v0.clone();
        forces(
            &x,
            &self.mass,
            p.g,
            eps2,
            0..n,
            &mut self.acc,
            &mut self.pot,
        );
        for (stage, (c, w)) in [(0.0, 1.0), (0.5, 2.0), (0.5, 2.0), (1.0, 1.0)]
            .into_iter()
            .enumerate()
        {
            if stage > 0 {
                for i in 0..n {
                    x[i] = x0[i] + kx[i] * (c * h);
                    kx[i] = v0[i] + self.acc[i] * (c * h);
                }
                forces(
                    &x,
                    &self.mass,
                    p.g,
                    eps2,
                    0..n,
                    &mut self.acc,
                    &mut self.pot,
                );
            }
            for i in 0..n {
                sum_x[i] += kx[i] * w;
                sum_v[i] += self.acc[i] * w;
            }
        }
        for i in 0..n {
            if self.alive[i] {
                self.pos[i] = x0[i] + sum_x[i] * (h / 6.0);
                self.vel[i] = v0[i] + sum_v[i] * (h / 6.0);
            }
        }
        self.fresh = false;
    }

    // ---------------------------------------------------------------- live edits
    pub fn set_pos(&mut self, i: usize, pos: DVec3) {
        self.pos[i] = pos;
        self.invalidate();
    }

    pub fn set_vel(&mut self, i: usize, vel: DVec3) {
        self.vel[i] = vel;
    }

    pub fn set_mass(&mut self, i: usize, mass: f64) {
        self.mass[i] = if self.alive[i] { mass } else { 0.0 };
        self.invalidate();
    }

    pub fn remove(&mut self, i: usize) {
        self.alive[i] = false;
        self.mass[i] = 0.0;
        self.invalidate();
    }

    pub fn push(&mut self, b: &Body) {
        self.pos.push(b.pos);
        self.vel.push(b.vel);
        self.mass.push(b.active_mass());
        self.alive.push(b.alive);
        self.acc.push(DVec3::ZERO);
        self.pot.push(0.0);
        self.invalidate();
    }
}
