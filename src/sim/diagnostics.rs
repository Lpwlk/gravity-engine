//! Conserved quantities, sampled while the simulation runs.

use std::collections::VecDeque;

use glam::DVec3;
use rayon::prelude::*;

use super::body::Body;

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
    // One pass: the angular momentum is first taken about the origin, then moved to the centre
    // of mass.
    #[derive(Clone, Copy, Default)]
    struct Sums {
        mass: f64,
        /// Σ m x
        moment: DVec3,
        kinetic: f64,
        potential: f64,
        momentum: DVec3,
        angular: DVec3,
    }
    let origin = bodies
        .iter()
        .find(|b| b.alive)
        .map_or(DVec3::ZERO, |b| b.pos);
    let part = |(bodies, potential): (&[Body], &[f64])| {
        let mut s = Sums::default();
        for (b, &phi) in bodies.iter().zip(potential).filter(|(b, _)| b.alive) {
            let (x, p) = (b.pos - origin, b.vel * b.mass);
            s.mass += b.mass;
            s.moment += x * b.mass;
            s.kinetic += 0.5 * b.mass * b.vel.length_squared();
            s.potential += 0.5 * b.mass * phi;
            s.momentum += p;
            s.angular += x.cross(p);
        }
        s
    };
    // Fixed chunks, summed in order: the result doesn't depend on thread scheduling.
    const CHUNK: usize = 16_384;
    let parts: Vec<Sums> = if bodies.len() <= CHUNK {
        vec![part((bodies, potential))]
    } else {
        bodies
            .par_chunks(CHUNK)
            .zip(potential.par_chunks(CHUNK))
            .map(part)
            .collect()
    };
    let mut sum = Sums::default();
    for p in &parts {
        sum.mass += p.mass;
        sum.moment += p.moment;
        sum.kinetic += p.kinetic;
        sum.potential += p.potential;
        sum.momentum += p.momentum;
        sum.angular += p.angular;
    }
    let to_com = if sum.mass > 0.0 {
        sum.moment / sum.mass
    } else {
        DVec3::ZERO
    };
    let mut s = Sample {
        t,
        kinetic: sum.kinetic,
        potential: sum.potential,
        momentum: sum.momentum,
        angular_momentum: sum.angular - to_com.cross(sum.momentum),
        com: if sum.mass > 0.0 {
            origin + to_com
        } else {
            DVec3::ZERO
        },
        ..Default::default()
    };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::body::centre_of_mass;

    #[test]
    fn angular_momentum_is_about_the_centre_of_mass() {
        let s = crate::sim::presets::Preset::GalaxyCollision.build(20_000, 1);
        let mut bodies = s.bodies;
        for b in &mut bodies {
            b.pos += DVec3::new(3.0, -2.0, 1.0);
            b.vel += DVec3::new(0.3, 0.1, -0.2);
        }
        let m = measure(0.0, &bodies, &vec![-1.0; bodies.len()]);
        let (com, vel) = centre_of_mass(&bodies);
        let l: DVec3 = bodies
            .iter()
            .map(|b| (b.pos - com).cross(b.vel - vel) * b.mass)
            .sum();
        // Rounding over 20 000 terms, on positions of order 10.
        assert!((m.com - com).length() < 1e-10);
        assert!((m.angular_momentum - l).length() < 1e-10 * l.length());
    }
}
