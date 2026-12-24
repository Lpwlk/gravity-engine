//! Built-in scenarios.

use std::f64::consts::{PI, TAU};

use glam::{DQuat, DVec3};

use super::body::{Body, to_com_frame};
use super::kepler::{Elements, circular_orbit, elements_to_state};
use super::params::{BackendKind, Integrator, SimParams};

/// Suggested view and pacing for a scenario.
#[derive(Clone, Debug)]
pub struct ViewHints {
    pub distance: f32,
    /// Camera elevation above the XY plane (radians).
    pub pitch: f32,
    pub follow: Option<usize>,
    pub trails: bool,
    pub trail_len: u32,
    /// Pacing by steps: steps per frame (an upper bound under the frame budget).
    pub steps_per_frame: u32,
    /// Pacing by simulated time: time units per real second. Takes precedence over
    /// `steps_per_frame`.
    pub speed: Option<f64>,
    /// Minimum drawn body diameter in pixels.
    pub point_px: f32,
    pub brightness: f32,
    pub glow: f32,
    pub grid: bool,
    pub color_by_speed: bool,
    pub speed_scale: f32,
}

impl Default for ViewHints {
    fn default() -> Self {
        Self {
            distance: 5.0,
            pitch: 0.5,
            follow: None,
            trails: true,
            trail_len: 512,
            steps_per_frame: 4,
            speed: None,
            point_px: 5.0,
            brightness: 1.0,
            glow: 1.5,
            grid: true,
            color_by_speed: false,
            speed_scale: 1.0,
        }
    }
}

pub struct Scenario {
    pub name: String,
    pub bodies: Vec<Body>,
    pub params: SimParams,
    pub backend: BackendKind,
    /// Name of the time unit, for display.
    pub time_unit: &'static str,
    pub view: ViewHints,
}

/// Periodic three-body orbits found by Šuvakov & Dmitrašinović (PRL 110, 114301, 2013).
///
/// Equal unit masses, G = 1, bodies at (−1, 0), (1, 0), (0, 0) with velocities (p₁, p₂),
/// (p₁, p₂), (−2p₁, −2p₂). All are unstable: round-off alone eventually breaks them up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orbit {
    ButterflyI,
    MothI,
    YinYangIa,
    Goggles,
    Dragonfly,
    Bumblebee,
}

impl Orbit {
    /// (name, p₁, p₂, period T).
    fn data(self) -> (&'static str, f64, f64, f64) {
        match self {
            Self::ButterflyI => ("Butterfly I", 0.306_893, 0.125_507, 6.235_6),
            Self::MothI => ("Moth I", 0.464_445, 0.396_060, 14.893_9),
            Self::YinYangIa => ("Yin-yang Ia", 0.513_938, 0.304_736, 17.328_4),
            Self::Goggles => ("Goggles", 0.083_300, 0.127_889, 10.466_8),
            Self::Dragonfly => ("Dragonfly", 0.080_584, 0.588_836, 21.271_0),
            Self::Bumblebee => ("Bumblebee", 0.184_279, 0.587_188, 63.534_5),
        }
    }

    pub fn name(self) -> &'static str {
        self.data().0
    }

    pub fn period(self) -> f64 {
        self.data().3
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    FigureEight,
    FigureEightPerturbed,
    FigureEightUnequal,
    FigureEightIntruder,
    Periodic(Orbit),
    Pythagorean,
    SolarSystem,
    Plummer,
    GalaxyCollision,
    RotatingCollapse,
}

/// A continuous parameter a preset exposes in the UI.
#[derive(Clone, Copy, Debug)]
pub struct Knob {
    pub label: &'static str,
    pub min: f64,
    pub max: f64,
    pub default: f64,
    pub logarithmic: bool,
}

impl Preset {
    pub const ALL: [Preset; 15] = [
        Self::FigureEight,
        Self::FigureEightPerturbed,
        Self::FigureEightUnequal,
        Self::FigureEightIntruder,
        Self::Pythagorean,
        Self::Periodic(Orbit::ButterflyI),
        Self::Periodic(Orbit::MothI),
        Self::Periodic(Orbit::YinYangIa),
        Self::Periodic(Orbit::Goggles),
        Self::Periodic(Orbit::Dragonfly),
        Self::Periodic(Orbit::Bumblebee),
        Self::SolarSystem,
        Self::Plummer,
        Self::GalaxyCollision,
        Self::RotatingCollapse,
    ];

    /// Heading the preset is listed under.
    pub fn group(self) -> &'static str {
        match self {
            Self::FigureEight
            | Self::FigureEightPerturbed
            | Self::FigureEightUnequal
            | Self::FigureEightIntruder
            | Self::Pythagorean => "Few bodies",
            Self::Periodic(_) => "Periodic three-body orbits",
            Self::SolarSystem => "Planetary",
            Self::Plummer | Self::GalaxyCollision | Self::RotatingCollapse => "Many bodies",
        }
    }

    /// Command-line name.
    pub fn cli_name(self) -> String {
        match self {
            Self::FigureEight => "figure-eight".into(),
            Self::FigureEightPerturbed => "figure-eight-perturbed".into(),
            Self::FigureEightUnequal => "figure-eight-unequal".into(),
            Self::FigureEightIntruder => "figure-eight-intruder".into(),
            Self::Periodic(o) => o.name().to_lowercase().replace(' ', "-"),
            Self::Pythagorean => "pythagorean".into(),
            Self::SolarSystem => "solar".into(),
            Self::Plummer => "plummer".into(),
            Self::GalaxyCollision => "galaxies".into(),
            Self::RotatingCollapse => "collapse".into(),
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.cli_name() == name)
    }

    pub fn label(self) -> String {
        match self {
            Self::FigureEight => "Figure-eight".into(),
            Self::FigureEightPerturbed => "Figure-eight · perturbed".into(),
            Self::FigureEightUnequal => "Figure-eight · unequal masses".into(),
            Self::FigureEightIntruder => "Figure-eight · intruder".into(),
            Self::Periodic(o) => o.name().into(),
            Self::Pythagorean => "Pythagorean 3-body".into(),
            Self::SolarSystem => "Solar System (J2000)".into(),
            Self::Plummer => "Plummer cluster".into(),
            Self::GalaxyCollision => "Galaxy collision".into(),
            Self::RotatingCollapse => "Rotating cold collapse".into(),
        }
    }

    pub fn description(self) -> String {
        match self {
            Self::FigureEight => "Chenciner–Montgomery periodic orbit: three equal masses chase each other \
                 on one figure-eight. G = 1, period ≈ 6.326. It is stable: small nudges don't break it."
                .into(),
            Self::FigureEightPerturbed => "The figure-eight with every velocity scaled. Away from 1 the system \
                 has the wrong energy for the orbit: it wobbles, then dissolves into a chaotic dance \
                 that usually ends in an ejection."
                .into(),
            Self::FigureEightUnequal => "The figure-eight with a heavier (or lighter) third body. The \
                 choreography loses its symmetry and drifts into chaos."
                .into(),
            Self::FigureEightIntruder => "A fourth body flies through the figure-eight. Light intruders get \
                 slingshot away; heavy ones capture or scatter the trio."
                .into(),
            Self::Periodic(o) => format!(
                "Šuvakov–Dmitrašinović periodic orbit (2013), period ≈ {:.3}. Unstable: it holds its \
                 shape for a few periods, then breaks up. The knob perturbs the initial velocities.",
                o.period()
            ),
            Self::Pythagorean => "Burrau's problem: masses 3, 4, 5 at rest on a 3-4-5 triangle. A long \
                 chaotic dance of close encounters (resolved by the adaptive step) until, around \
                 t ≈ 60, the lightest body is ejected and the other two leave as a binary."
                .into(),
            Self::SolarSystem => "Sun and 8 planets from J2000 mean elements. Units: AU, yr, M☉ (G = 4π²), \
                 dt = 1 day."
                .into(),
            Self::Plummer => "Star cluster in virial equilibrium (Hénon units: G = M = 1, E = −1/4).".into(),
            Self::GalaxyCollision => "Two disk galaxies on a bound encounter. Watch the tidal tails form.".into(),
            Self::RotatingCollapse => "A cold, slowly rotating uniform sphere collapses and virialises.".into(),
        }
    }

    /// `(min, max, default)` body count for scalable presets.
    pub fn n_range(self) -> Option<(usize, usize, usize)> {
        match self {
            Self::Plummer => Some((16, 262_144, 4_096)),
            Self::GalaxyCollision => Some((1_024, 262_144, 16_384)),
            Self::RotatingCollapse => Some((256, 262_144, 16_384)),
            _ => None,
        }
    }

    pub fn knob(self) -> Option<Knob> {
        let knob = |label, min, max, default, logarithmic| {
            Some(Knob {
                label,
                min,
                max,
                default,
                logarithmic,
            })
        };
        match self {
            Self::FigureEightPerturbed => knob("velocity scale", 0.5, 1.5, 0.92, false),
            Self::FigureEightUnequal => knob("mass of C", 0.1, 5.0, 1.4, true),
            Self::FigureEightIntruder => knob("intruder mass", 0.001, 3.0, 0.3, true),
            Self::Periodic(_) => knob("velocity perturbation (%)", 0.0, 5.0, 0.0, false),
            _ => None,
        }
    }

    /// Build with the default knob value.
    pub fn build(self, n: usize, seed: u64) -> Scenario {
        self.build_with(n, seed, self.knob().map_or(0.0, |k| k.default))
    }

    pub fn build_with(self, n: usize, seed: u64, knob: f64) -> Scenario {
        match self {
            Self::FigureEight => figure_eight(),
            Self::FigureEightPerturbed => figure_eight_perturbed(knob),
            Self::FigureEightUnequal => figure_eight_unequal(knob),
            Self::FigureEightIntruder => figure_eight_intruder(knob),
            Self::Periodic(o) => periodic(o, knob),
            Self::Pythagorean => pythagorean(),
            Self::SolarSystem => solar_system(),
            Self::Plummer => plummer(n, seed),
            Self::GalaxyCollision => galaxy_collision(n, seed),
            Self::RotatingCollapse => rotating_collapse(n, seed),
        }
    }
}

const PALETTE: [[f32; 3]; 4] = [
    [1.0, 0.42, 0.32],
    [0.35, 0.85, 0.55],
    [0.38, 0.6, 1.0],
    [1.0, 0.85, 0.35],
];

fn styled(bodies: Vec<Body>, radius: f32) -> Vec<Body> {
    bodies
        .into_iter()
        .zip(PALETTE.iter().cycle())
        .map(|(b, &c)| b.with_radius(radius).with_color(c))
        .collect()
}

/// Few-body integration: adaptive Yoshida-4 on the CPU with steps of at most 0.005.
/// η = 0.01 keeps |ΔE/E| ≲ 2·10⁻⁶ through close encounters (10⁻⁸ on the periodic orbits).
fn few_body_params() -> SimParams {
    SimParams {
        dt: 5e-3,
        g: 1.0,
        softening: 0.0,
        integrator: Integrator::Yoshida4,
        adaptive_eta: Some(0.01),
    }
}

/// The Chenciner–Montgomery figure-eight initial conditions (G = m = 1).
fn figure_eight_bodies() -> Vec<Body> {
    let p = DVec3::new(0.970_004_36, -0.243_087_53, 0.0);
    let v3 = DVec3::new(-0.932_407_37, -0.864_731_46, 0.0);
    vec![
        Body::new("A", 1.0, p, -v3 / 2.0),
        Body::new("B", 1.0, -p, -v3 / 2.0),
        Body::new("C", 1.0, DVec3::ZERO, v3),
    ]
}

/// A CPU scenario played at a constant `speed` (simulated time per real second). With the
/// adaptive step, close encounters cost many small steps within a frame, but never slow
/// the playback.
fn few_body_scenario(
    name: String,
    bodies: Vec<Body>,
    params: SimParams,
    distance: f32,
    speed: f64,
    trail_len: u32,
) -> Scenario {
    let mut bodies = styled(bodies, 0.04);
    to_com_frame(&mut bodies);
    Scenario {
        name,
        bodies,
        params,
        backend: BackendKind::Cpu,
        time_unit: "",
        view: ViewHints {
            distance,
            pitch: 1.4,
            trail_len,
            speed: Some(speed),
            ..Default::default()
        },
    }
}

fn figure_eight() -> Scenario {
    let params = SimParams {
        dt: 2e-3,
        g: 1.0,
        softening: 0.0,
        integrator: Integrator::Yoshida4,
        adaptive_eta: None,
    };
    few_body_scenario(
        "figure-eight".into(),
        figure_eight_bodies(),
        params,
        3.2,
        1.2,
        1200,
    )
}

fn figure_eight_perturbed(scale: f64) -> Scenario {
    let mut bodies = figure_eight_bodies();
    for b in &mut bodies {
        b.vel *= scale;
    }
    let name = format!("figure-eight-perturbed-{scale:.2}");
    few_body_scenario(name, bodies, few_body_params(), 4.0, 1.2, 1500)
}

fn figure_eight_unequal(mass_c: f64) -> Scenario {
    let mut bodies = figure_eight_bodies();
    bodies[2].mass = mass_c;
    let name = format!("figure-eight-unequal-{mass_c:.2}");
    few_body_scenario(name, bodies, few_body_params(), 4.0, 1.2, 1500)
}

fn figure_eight_intruder(mass: f64) -> Scenario {
    let mut bodies = figure_eight_bodies();
    // Starts far to the left on a slightly offset, near-parabolic approach.
    let start = DVec3::new(-7.0, 0.35, 0.0);
    let speed = (2.0 * (3.0 + mass) / start.length()).sqrt() * 1.15;
    bodies.push(Body::new(
        "intruder",
        mass,
        start,
        DVec3::new(speed, 0.0, 0.0),
    ));
    let name = format!("figure-eight-intruder-{mass:.3}");
    let mut s = few_body_scenario(name, bodies, few_body_params(), 7.0, 1.2, 1500);
    s.bodies[3].radius = 0.04 * (mass.cbrt() as f32).clamp(0.3, 1.5);
    s
}

fn periodic(orbit: Orbit, perturbation_percent: f64) -> Scenario {
    let (name, p1, p2, period) = orbit.data();
    let v = DVec3::new(p1, p2, 0.0);
    let mut bodies = vec![
        Body::new("A", 1.0, DVec3::new(-1.0, 0.0, 0.0), v),
        Body::new("B", 1.0, DVec3::new(1.0, 0.0, 0.0), v),
        Body::new("C", 1.0, DVec3::ZERO, -2.0 * v),
    ];
    // Perturb one body only, so the system is knocked off the orbit (not just rescaled).
    bodies[0].vel *= 1.0 + perturbation_percent / 100.0;
    let slug = name.to_lowercase().replace(' ', "-");
    // About ten seconds per period, whatever the orbit.
    few_body_scenario(slug, bodies, few_body_params(), 3.5, period / 10.0, 2000)
}

fn pythagorean() -> Scenario {
    let bodies = vec![
        Body::new("m=3", 3.0, DVec3::new(1.0, 3.0, 0.0), DVec3::ZERO),
        Body::new("m=4", 4.0, DVec3::new(-2.0, -1.0, 0.0), DVec3::ZERO),
        Body::new("m=5", 5.0, DVec3::new(1.0, -1.0, 0.0), DVec3::ZERO),
    ];
    // The ejection comes around t ≈ 60: about 30 s at 2 time units per second.
    let mut s = few_body_scenario(
        "pythagorean".into(),
        bodies,
        few_body_params(),
        12.0,
        2.0,
        1500,
    );
    for b in &mut s.bodies {
        b.radius = 0.03 * (b.mass as f32).cbrt();
    }
    s
}

fn solar_system() -> Scenario {
    const AU_PER_KM: f32 = 1.0 / 1.495_978_7e8;
    let g = 4.0 * PI * PI;
    // name, a [AU], e, I, L, ϖ, Ω [deg] (Standish J2000), mass [M☉], radius [km], colour
    #[rustfmt::skip]
    #[allow(clippy::type_complexity)]
    let planets: [(&str, f64, f64, f64, f64, f64, f64, f64, f32, [f32; 3]); 8] = [
        ("Mercury", 0.387_099_27, 0.205_635_93, 7.004_979_02, 252.250_323_5, 77.457_796_28, 48.330_765_93, 1.660_1e-7, 2_440.0, [0.65, 0.6, 0.55]),
        ("Venus",   0.723_335_66, 0.006_776_72, 3.394_676_05, 181.979_099_5, 131.602_467_18, 76.679_842_55, 2.447_8e-6, 6_052.0, [1.0, 0.85, 0.6]),
        ("Earth",   1.000_002_61, 0.016_711_23, -0.000_015_31, 100.464_571_66, 102.937_681_93, 0.0, 3.040_4e-6, 6_371.0, [0.3, 0.55, 1.0]),
        ("Mars",    1.523_710_34, 0.093_394_10, 1.849_691_42, -4.553_432_05, -23.943_629_59, 49.559_538_91, 3.227_2e-7, 3_390.0, [1.0, 0.42, 0.25]),
        ("Jupiter", 5.202_887_00, 0.048_386_24, 1.304_396_95, 34.396_440_51, 14.728_479_83, 100.473_909_09, 9.547_9e-4, 69_911.0, [0.95, 0.75, 0.55]),
        ("Saturn",  9.536_675_94, 0.053_861_79, 2.485_991_87, 49.954_244_23, 92.598_878_31, 113.662_424_48, 2.858_9e-4, 58_232.0, [0.95, 0.85, 0.6]),
        ("Uranus", 19.189_164_64, 0.047_257_44, 0.772_637_83, 313.238_104_51, 170.954_276_3, 74.016_925_03, 4.366_2e-5, 25_362.0, [0.6, 0.9, 0.95]),
        ("Neptune",30.069_922_76, 0.008_590_48, 1.770_043_47, -55.120_029_69, 44.964_762_27, 131.784_225_74, 5.151_4e-5, 24_622.0, [0.35, 0.5, 1.0]),
    ];
    // Drawn radii are exaggerated (Sun ×5, planets ×50) so that they are visible when zoomed in.
    let mut bodies = vec![
        Body::new("Sun", 1.0, DVec3::ZERO, DVec3::ZERO)
            .with_radius(5.0 * 696_000.0 * AU_PER_KM)
            .with_color([1.0, 0.8, 0.45]),
    ];
    for (name, a, e, inc, l, varpi, node, mass, radius_km, color) in planets {
        let el = Elements {
            a,
            e,
            inc: inc.to_radians(),
            raan: node.to_radians(),
            argp: (varpi - node).to_radians(),
            mean_anomaly: (l - varpi).to_radians(),
        };
        let (pos, vel) = elements_to_state(&el, g * (1.0 + mass));
        bodies.push(
            Body::new(name, mass, pos, vel)
                .with_radius(50.0 * radius_km * AU_PER_KM)
                .with_color(color),
        );
    }
    to_com_frame(&mut bodies);
    Scenario {
        name: "solar-system".into(),
        bodies,
        params: SimParams {
            dt: 1.0 / 365.25,
            g,
            softening: 0.0,
            integrator: Integrator::Yoshida4,
            adaptive_eta: None,
        },
        backend: BackendKind::Cpu,
        time_unit: "yr",
        view: ViewHints {
            distance: 14.0,
            pitch: 0.6,
            trail_len: 8192,
            speed: Some(0.75),
            point_px: 4.0,
            ..Default::default()
        },
    }
}

/// Small, fast, deterministic PRNG (SplitMix64) so scenarios are reproducible from a seed.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1].
    pub fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    pub fn unit_vector(&mut self) -> DVec3 {
        let z = self.range(-1.0, 1.0);
        let phi = self.range(0.0, TAU);
        let s = (1.0 - z * z).max(0.0).sqrt();
        DVec3::new(s * phi.cos(), s * phi.sin(), z)
    }

    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f64 {
        (-2.0 * self.f64().ln()).sqrt() * (TAU * self.f64()).cos()
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn star_color(rng: &mut Rng) -> [f32; 3] {
    lerp3([1.0, 0.72, 0.5], [0.62, 0.75, 1.0], rng.f64() as f32)
}

fn default_backend(n: usize) -> BackendKind {
    if n <= 1024 {
        BackendKind::Cpu
    } else {
        BackendKind::Gpu
    }
}

/// Aarseth, Hénon & Wielen (1974) sampling of a Plummer sphere in Hénon units.
fn plummer(n: usize, seed: u64) -> Scenario {
    let mut rng = Rng::new(seed);
    let scale = 3.0 * PI / 16.0;
    let mass = 1.0 / n as f64;
    let mut bodies: Vec<Body> = (0..n)
        .map(|i| {
            let r = loop {
                let r = (rng.f64().powf(-2.0 / 3.0) - 1.0).powf(-0.5);
                if r < 12.0 {
                    break r;
                }
            };
            let q = loop {
                let q = rng.f64();
                if 0.1 * rng.f64() < q * q * (1.0 - q * q).powf(3.5) {
                    break q;
                }
            };
            let v = q * std::f64::consts::SQRT_2 * (1.0 + r * r).powf(-0.25);
            Body::new(
                format!("star {i}"),
                mass,
                rng.unit_vector() * r * scale,
                rng.unit_vector() * v / scale.sqrt(),
            )
            .with_color(star_color(&mut rng))
        })
        .collect();
    to_com_frame(&mut bodies);
    let softening = 0.6 * (n as f64).powf(-1.0 / 3.0) * scale;
    Scenario {
        name: format!("plummer-{n}"),
        bodies,
        params: SimParams {
            dt: 0.004,
            g: 1.0,
            softening,
            integrator: Integrator::Leapfrog,
            adaptive_eta: None,
        },
        backend: default_backend(n),
        time_unit: "",
        view: ViewHints {
            distance: 4.5,
            trails: n <= 256,
            trail_len: 256,
            steps_per_frame: 2,
            point_px: if n > 4096 { 2.0 } else { 3.0 },
            brightness: (40.0 / (n as f32).sqrt()).clamp(0.15, 1.0),
            grid: false,
            ..Default::default()
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn disk_galaxy(
    rng: &mut Rng,
    name: &str,
    stars: usize,
    core_mass: f64,
    disk_mass: f64,
    centre: DVec3,
    vel: DVec3,
    normal: DVec3,
    color: [f32; 3],
) -> Vec<Body> {
    let (r_in, r_out) = (0.15, 1.0);
    let normal = normal.normalize();
    let mut out = vec![
        Body::new(format!("{name} core"), core_mass, centre, vel)
            .with_radius(0.02)
            .with_color([1.0, 0.95, 0.85]),
    ];
    for i in 0..stars {
        // Uniform surface density between r_in and r_out.
        let u = rng.f64();
        let r = (r_in * r_in + u * (r_out * r_out - r_in * r_in)).sqrt();
        let enclosed = core_mass + disk_mass * u;
        let (p, v) = circular_orbit(enclosed, r, rng.range(0.0, TAU), normal);
        let p = p + normal * (0.01 * rng.normal());
        let tint = lerp3(color, [1.0, 1.0, 1.0], (0.35 * rng.f64()) as f32);
        out.push(
            Body::new(
                format!("{name} star {i}"),
                disk_mass / stars as f64,
                centre + p,
                vel + v,
            )
            .with_color(tint),
        );
    }
    out
}

fn galaxy_collision(n: usize, seed: u64) -> Scenario {
    let mut rng = Rng::new(seed);
    let (core, disk) = (1.0, 0.1);
    let separation = DVec3::new(4.0, 1.4, 0.0);
    // 85 % of the parabolic speed: a bound, merging encounter.
    let v_rel = DVec3::new(
        -0.85 * (2.0 * 2.0 * (core + disk) / separation.length()).sqrt(),
        0.0,
        0.0,
    );
    let half = n.saturating_sub(2) / 2;
    let tilt = DQuat::from_rotation_x(0.45);
    let mut bodies = disk_galaxy(
        &mut rng,
        "A",
        half,
        core,
        disk,
        -separation / 2.0,
        -v_rel / 2.0,
        tilt * DVec3::Z,
        [0.55, 0.7, 1.0],
    );
    bodies.extend(disk_galaxy(
        &mut rng,
        "B",
        n.saturating_sub(2) - half,
        core,
        disk,
        separation / 2.0,
        v_rel / 2.0,
        DVec3::new(0.35, -0.6, 0.72),
        [1.0, 0.68, 0.42],
    ));
    to_com_frame(&mut bodies);
    Scenario {
        name: format!("galaxy-collision-{n}"),
        bodies,
        params: SimParams {
            dt: 0.002,
            g: 1.0,
            softening: 0.025,
            integrator: Integrator::Leapfrog,
            adaptive_eta: None,
        },
        backend: default_backend(n),
        time_unit: "",
        view: ViewHints {
            distance: 7.0,
            pitch: 0.9,
            trails: false,
            steps_per_frame: 4,
            point_px: 1.6,
            brightness: (60.0 / (n as f32).sqrt()).clamp(0.12, 1.0),
            glow: 1.0,
            grid: false,
            ..Default::default()
        },
    }
}

fn rotating_collapse(n: usize, seed: u64) -> Scenario {
    let mut rng = Rng::new(seed);
    let omega = DVec3::new(0.0, 0.0, 0.35);
    let mut bodies: Vec<Body> = (0..n)
        .map(|i| {
            let p = loop {
                let p = DVec3::new(
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                );
                if p.length_squared() <= 1.0 {
                    break p;
                }
            };
            let v = omega.cross(p) + rng.unit_vector() * 0.02;
            Body::new(format!("p{i}"), 1.0 / n as f64, p, v).with_color(star_color(&mut rng))
        })
        .collect();
    to_com_frame(&mut bodies);
    Scenario {
        name: format!("rotating-collapse-{n}"),
        bodies,
        params: SimParams {
            dt: 0.0015,
            g: 1.0,
            softening: 0.02,
            integrator: Integrator::Leapfrog,
            adaptive_eta: None,
        },
        backend: default_backend(n),
        time_unit: "",
        view: ViewHints {
            distance: 4.0,
            trails: false,
            steps_per_frame: 2,
            point_px: 1.8,
            brightness: (50.0 / (n as f32).sqrt()).clamp(0.12, 1.0),
            grid: false,
            color_by_speed: true,
            speed_scale: 2.0,
            ..Default::default()
        },
    }
}
