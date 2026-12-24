//! Conserved quantities, sampled while the simulation runs.

use std::collections::VecDeque;

use glam::DVec3;

use super::body::{Body, centre_of_mass};

#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub t: f64,
    pub kinetic: f64,
    pub potential: f64,
    /// (E − E₀) / |E₀|, with E₀ taken at the start of the current energy epoch.
    pub de_rel: f64,
    pub momentum: DVec3,
    /// Angular momentum about the centre of mass.
    pub angular_momentum: DVec3,
    pub com: DVec3,
    /// 2T / |U| (1 in virial equilibrium).
    pub virial: f64,
    /// Energy epoch the sample belongs to (see [`Diagnostics`]).
    pub epoch: u32,
}

impl Sample {
    pub fn energy(&self) -> f64 {
        self.kinetic + self.potential
    }
}

/// Measure a state. `potential[i]` is the specific potential φᵢ of body `i`.
pub fn measure(t: f64, bodies: &[Body], potential: &[f64]) -> Sample {
    let (com, com_vel) = centre_of_mass(bodies);
    let mut s = Sample {
        t,
        com,
        ..Default::default()
    };
    for (b, &phi) in bodies.iter().zip(potential).filter(|(b, _)| b.alive) {
        s.kinetic += 0.5 * b.mass * b.vel.length_squared();
        s.potential += 0.5 * b.mass * phi;
        s.momentum += b.vel * b.mass;
        s.angular_momentum += (b.pos - com).cross(b.vel - com_vel) * b.mass;
    }
    s.virial = if s.potential != 0.0 {
        2.0 * s.kinetic / s.potential.abs()
    } else {
        0.0
    };
    s
}

/// Rolling history of samples plus the energy baseline used for drift.
///
/// Deliberate edits (masses, kicks, G, ε…) start a new *energy epoch*, so the drift
/// always measures integration error, never your changes.
#[derive(Default)]
pub struct Diagnostics {
    pub history: VecDeque<Sample>,
    pub epoch: u32,
    baseline: Option<f64>,
}

const HISTORY: usize = 20_000;

impl Diagnostics {
    pub fn latest(&self) -> Option<&Sample> {
        self.history.back()
    }

    pub fn new_epoch(&mut self) {
        self.baseline = None;
        self.epoch += 1;
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn record(&mut self, mut s: Sample) {
        let e0 = *self.baseline.get_or_insert(s.energy());
        s.epoch = self.epoch;
        s.de_rel = if e0 != 0.0 {
            (s.energy() - e0) / e0.abs()
        } else {
            0.0
        };
        if self.history.len() == HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(s);
    }
}
