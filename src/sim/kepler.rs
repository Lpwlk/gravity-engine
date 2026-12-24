//! Orbital elements → Cartesian state.

use glam::DVec3;

/// Solve Kepler's equation `E - e sin E = M` for the eccentric anomaly (elliptic orbits).
pub fn eccentric_anomaly(mean_anomaly: f64, e: f64) -> f64 {
    let m = mean_anomaly.rem_euclid(std::f64::consts::TAU);
    let mut ea = if e < 0.8 { m } else { std::f64::consts::PI };
    for _ in 0..50 {
        let f = ea - e * ea.sin() - m;
        let step = f / (1.0 - e * ea.cos());
        ea -= step;
        if step.abs() < 1e-15 {
            break;
        }
    }
    ea
}

/// Keplerian elements of an elliptic orbit. Angles in radians.
#[derive(Clone, Copy, Debug)]
pub struct Elements {
    pub a: f64,
    pub e: f64,
    pub inc: f64,
    /// Longitude of the ascending node Ω.
    pub raan: f64,
    /// Argument of periapsis ω.
    pub argp: f64,
    /// Mean anomaly M.
    pub mean_anomaly: f64,
}

/// Position and velocity relative to the primary, for gravitational parameter `mu = G (M + m)`.
pub fn elements_to_state(el: &Elements, mu: f64) -> (DVec3, DVec3) {
    let ea = eccentric_anomaly(el.mean_anomaly, el.e);
    let (s, c) = ea.sin_cos();
    let b = (1.0 - el.e * el.e).sqrt();
    let r = el.a * (1.0 - el.e * c);
    // Perifocal frame: x towards periapsis.
    let p = DVec3::new(el.a * (c - el.e), el.a * b * s, 0.0);
    let vf = (mu * el.a).sqrt() / r;
    let v = DVec3::new(-vf * s, vf * b * c, 0.0);
    let rot = glam::DQuat::from_rotation_z(el.raan)
        * glam::DQuat::from_rotation_x(el.inc)
        * glam::DQuat::from_rotation_z(el.argp);
    (rot * p, rot * v)
}

/// Relative state of a circular orbit of radius `r` in the plane with normal `normal`.
pub fn circular_orbit(mu: f64, r: f64, phase: f64, normal: DVec3) -> (DVec3, DVec3) {
    let n = normal.try_normalize().unwrap_or(DVec3::Z);
    let u = n.any_orthonormal_vector();
    let w = n.cross(u);
    let (s, c) = phase.sin_cos();
    let radial = u * c + w * s;
    let tangential = n.cross(radial);
    (radial * r, tangential * (mu / r).sqrt())
}

/// Size, shape and tilt of the orbit a body would follow if only its primary pulled on it.
#[derive(Clone, Copy, Debug)]
pub struct Osculating {
    /// Semi-major axis (negative when unbound).
    pub a: f64,
    pub e: f64,
    /// Inclination to the XY plane, in radians.
    pub inc: f64,
    /// `None` when unbound.
    pub period: Option<f64>,
}

/// Inverse of [`elements_to_state`]: the orbit through relative position `r` and velocity `v`.
pub fn osculating(r: DVec3, v: DVec3, mu: f64) -> Option<Osculating> {
    let dist = r.length();
    if mu <= 0.0 || dist == 0.0 {
        return None;
    }
    let h = r.cross(v);
    let a = 1.0 / (2.0 / dist - v.length_squared() / mu);
    Some(Osculating {
        a,
        e: (v.cross(h) / mu - r / dist).length(),
        inc: h.x.hypot(h.y).atan2(h.z),
        period: (a > 0.0).then(|| std::f64::consts::TAU * (a * a * a / mu).sqrt()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osculating_inverts_elements() {
        let el = Elements {
            a: 2.5,
            e: 0.37,
            inc: 0.8,
            raan: 1.1,
            argp: 2.2,
            mean_anomaly: 4.0,
        };
        let (r, v) = elements_to_state(&el, 3.0);
        let o = osculating(r, v, 3.0).unwrap();
        assert!((o.a - el.a).abs() < 1e-12);
        assert!((o.e - el.e).abs() < 1e-12);
        assert!((o.inc - el.inc).abs() < 1e-12);
    }
}
