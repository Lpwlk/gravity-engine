use glam::DVec3;

/// A body as presets, the UI and the renderer see it: physical state plus display style.
///
/// The physics backends keep their own packed copies of the state; [`crate::sim::Simulation`]
/// keeps a `Vec<Body>` mirror that is exact on the CPU backend and refreshed by asynchronous
/// read-backs on the GPU backend.
#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    pub name: String,
    pub mass: f64,
    pub pos: DVec3,
    pub vel: DVec3,
    /// Display radius in simulation length units. Bodies are never drawn smaller than the
    /// "minimum size" view setting, so 0 means point-like.
    pub radius: f32,
    /// Linear RGB.
    pub color: [f32; 3],
    /// Removed bodies stay in the arrays (indices are stable) but exert and feel no force.
    pub alive: bool,
}

impl Body {
    pub fn new(name: impl Into<String>, mass: f64, pos: DVec3, vel: DVec3) -> Self {
        Self {
            name: name.into(),
            mass,
            pos,
            vel,
            radius: 0.0,
            color: [1.0, 1.0, 1.0],
            alive: true,
        }
    }

    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    pub fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }

    /// Mass that takes part in gravity (0 once removed).
    pub fn active_mass(&self) -> f64 {
        if self.alive { self.mass } else { 0.0 }
    }
}

/// Mass-weighted mean position and velocity of the live bodies.
pub fn centre_of_mass(bodies: &[Body]) -> (DVec3, DVec3) {
    let (mut m, mut r, mut v) = (0.0, DVec3::ZERO, DVec3::ZERO);
    for b in bodies.iter().filter(|b| b.alive) {
        m += b.mass;
        r += b.pos * b.mass;
        v += b.vel * b.mass;
    }
    if m > 0.0 {
        (r / m, v / m)
    } else {
        (DVec3::ZERO, DVec3::ZERO)
    }
}

/// Shift positions and velocities so the centre of mass is at rest at the origin.
pub fn to_com_frame(bodies: &mut [Body]) {
    let (r, v) = centre_of_mass(bodies);
    for b in bodies {
        b.pos -= r;
        b.vel -= v;
    }
}
