//! Splits integration work into slices that fit a per-frame time budget.
//!
//! A step of the leapfrog family (symplectic Euler, leapfrog, Yoshida-4) is a sequence of
//! sub-steps, each made of:
//!
//! 1. a *kick-drift*: cheap, O(N), applied to every body at once;
//! 2. a *force pass*: O(N²), computing each body's acceleration and applying its closing kick.
//!
//! The force pass only reads positions, so it can be split into body ranges and spread over
//! several frames (the CPU splits by target bodies, the GPU by source bodies so that every
//! chunk still fills the GPU). However large N gets, or however many steps per frame are requested, a frame
//! never does more physics than its budget allows, and the UI keeps running.

/// What a force pass is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Recompute cached forces after an edit, without kicking.
    Init,
    /// Closing force pass of sub-step `k`.
    Sub(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Open sub-step `k`: kick every body with its cached acceleration, then drift.
    KickDrift(usize),
    /// Force pass over the body range `start..end` (targets on the CPU, sources on the GPU).
    Force { phase: Phase, start: u32, end: u32 },
}

#[derive(Debug, Default)]
pub struct Plan {
    pub actions: Vec<Action>,
    /// Whole steps completed by this plan.
    pub steps: u32,
    /// The cached-force refresh finished in this plan.
    pub init_done: bool,
    /// Estimated cost, in [`Work`] cost units.
    pub cost: f64,
    /// The last point of the plan where the state is consistent (between steps, with fresh
    /// forces): the number of actions before it and the steps completed by then. The state can
    /// be copied there even when the plan goes on to start another step.
    pub boundary: Option<(usize, u32)>,
}

/// What a force pass costs and how it may be split.
#[derive(Clone, Copy, Debug)]
pub struct Work {
    /// Number of slices a force pass is made of (target bodies, source bodies or groups).
    pub units: u32,
    /// Cost of one unit, in pair interactions.
    pub unit_cost: f64,
    /// Force chunks are multiples of this many units.
    pub granule: u32,
    /// Fixed cost of any dispatched action.
    pub overhead: f64,
    /// Extra cost of the first chunk of a force pass (building the tree).
    pub setup: f64,
}

impl Work {
    /// Direct summation over `n` bodies, sliced by body.
    pub fn direct(n: u32, granule: u32, overhead: f64) -> Self {
        Self {
            units: n,
            unit_cost: n as f64,
            granule,
            overhead,
            setup: 0.0,
        }
    }
}

/// Remembers where an unfinished step stopped.
#[derive(Debug, Default)]
pub struct Stepper {
    cursor: Option<(Phase, u32)>,
}

impl Stepper {
    /// A step (or force refresh) is in progress: positions and velocities are mid-update.
    pub fn mid_step(&self) -> bool {
        self.cursor.is_some()
    }

    /// Abandon the step in progress (e.g. the integrator changed).
    pub fn reset(&mut self) {
        self.cursor = None;
    }

    /// Plan work for one frame.
    ///
    /// * `subs`: sub-steps per step (1, or 3 for Yoshida-4).
    /// * `needs_init`: cached forces are stale; they are refreshed at the next step boundary,
    ///   even when `max_steps` is 0, so that diagnostics stay available while paused.
    /// * `budget`: cost allowed this frame, where a pair interaction costs 1. At least one
    ///   chunk always runs, so work progresses.
    pub fn plan(
        &mut self,
        work: Work,
        subs: usize,
        needs_init: bool,
        max_steps: u32,
        budget: f64,
    ) -> Plan {
        let Work {
            units: n,
            unit_cost,
            granule,
            overhead,
            setup,
        } = work;
        let mut plan = Plan::default();
        if n == 0 {
            plan.steps = max_steps;
            return plan;
        }
        let mut stale = needs_init;
        let mut left = budget;
        let mut progressed = false;
        loop {
            if self.cursor.is_none() && !stale {
                plan.boundary = Some((plan.actions.len(), plan.steps));
            }
            let exhausted = progressed && left <= 0.0;
            let (phase, offset) = match self.cursor {
                Some(c) => c,
                None if exhausted => break,
                None if stale => (Phase::Init, 0),
                None if plan.steps >= max_steps => break,
                None => {
                    plan.actions.push(Action::KickDrift(0));
                    left -= overhead;
                    plan.cost += overhead;
                    (Phase::Sub(0), 0)
                }
            };
            if progressed && left <= 0.0 {
                self.cursor = Some((phase, offset));
                break;
            }
            if offset == 0 {
                left -= setup;
                plan.cost += setup;
            }
            let affordable =
                ((left.max(0.0) / unit_cost).min(u32::MAX as f64) as u32 / granule) * granule;
            let end = offset + (n - offset).min(affordable.max(granule));
            plan.actions.push(Action::Force {
                phase,
                start: offset,
                end,
            });
            let cost = (end - offset) as f64 * unit_cost + overhead;
            left -= cost;
            plan.cost += cost;
            progressed = true;
            if end < n {
                self.cursor = Some((phase, end));
                continue;
            }
            self.cursor = match phase {
                Phase::Init => {
                    stale = false;
                    plan.init_done = true;
                    None
                }
                Phase::Sub(k) if k + 1 < subs => {
                    plan.actions.push(Action::KickDrift(k + 1));
                    left -= overhead;
                    plan.cost += overhead;
                    Some((Phase::Sub(k + 1), 0))
                }
                Phase::Sub(_) => {
                    plan.steps += 1;
                    None
                }
            };
        }
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run plans until `steps` steps are done; return the frame count and all actions.
    fn drive(n: u32, subs: usize, steps: u32, budget: f64) -> (u32, Vec<Action>) {
        let mut s = Stepper::default();
        let (mut frames, mut done, mut all) = (0, 0, Vec::new());
        while done < steps {
            let p = s.plan(Work::direct(n, 64, 0.0), subs, false, steps - done, budget);
            done += p.steps;
            all.extend(p.actions);
            frames += 1;
            assert!(frames < 10_000);
        }
        (frames, all)
    }

    #[test]
    fn unlimited_budget_runs_all_steps_in_one_frame() {
        let (frames, actions) = drive(1000, 3, 5, f64::INFINITY);
        assert_eq!(frames, 1);
        assert_eq!(actions.len(), 5 * 3 * 2);
    }

    #[test]
    fn large_steps_are_sliced_and_cover_every_body_once() {
        let n = 1000;
        // Each frame affords ~1/8 of a force pass.
        let (frames, actions) = drive(n, 3, 2, (n * n) as f64 / 8.0);
        assert!(frames >= 40, "{frames} frames");
        let mut covered = vec![0u32; 6];
        let mut sub = 0;
        for a in actions {
            match a {
                Action::KickDrift(k) => sub = k,
                Action::Force {
                    phase: Phase::Sub(k),
                    start,
                    end,
                } => {
                    assert_eq!(k, sub);
                    let slot = covered.iter().position(|&c| c < n).unwrap();
                    covered[slot] += end - start;
                }
                Action::Force { .. } => unreachable!(),
            }
        }
        assert!(covered.iter().all(|&c| c == n), "{covered:?}");
    }

    #[test]
    fn init_runs_while_paused_and_steps_respect_the_cap() {
        let mut s = Stepper::default();
        let work = Work::direct(100, 64, 0.0);
        let p = s.plan(work, 1, true, 0, f64::INFINITY);
        assert!(p.init_done && p.steps == 0);
        assert_eq!(p.boundary, Some((p.actions.len(), 0)));
        let p = s.plan(work, 1, false, 7, f64::INFINITY);
        assert_eq!(p.steps, 7);
    }

    /// A plan that finishes one step and starts the next reports the boundary in between.
    #[test]
    fn boundary_is_reported_inside_a_plan() {
        let mut s = Stepper::default();
        let n = 1024;
        let work = Work::direct(n, 64, 0.0);
        let p = s.plan(work, 1, false, 9, 1.5 * (n * n) as f64);
        assert_eq!(p.steps, 1);
        assert!(s.mid_step());
        // KickDrift + whole force pass, then the next step's actions.
        assert_eq!(p.boundary, Some((2, 1)));
        assert!(p.actions.len() > 2);
        // Continuing mid-step without finishing: no boundary at all.
        let p = s.plan(work, 1, false, 9, 0.1 * (n * n) as f64);
        assert_eq!((p.steps, p.boundary), (0, None));
    }
}
