//! Built-in scenarios.

use std::f64::consts::{PI, TAU};

use glam::{DQuat, DVec3};

use super::body::{Body, to_com_frame};
use super::kepler::{Elements, circular_orbit, elements_to_state};
use super::params::{BackendKind, Integrator, SimParams, Solver};

/// Suggested view and pacing for a scenario.
#[derive(Clone, Debug)]
pub struct ViewHints {
    pub distance: f32,
    /// Camera azimuth (radians).
    pub yaw: f32,
    /// Camera elevation above the XY plane (radians).
    pub pitch: f32,
    pub follow: Option<usize>,
    /// Turn the view with body `.0` as it orbits body `.1`.
    pub corotate: Option<(usize, usize)>,
    /// Draw trails relative to this body.
    pub trail_ref: Option<usize>,
    pub selected: Option<usize>,
    pub trails: bool,
    pub trail_len: u32,
    pub trail_alpha: f32,
    /// Only the first bodies, up to this many, leave trails.
    pub max_trail_bodies: u32,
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
            yaw: -1.2,
            pitch: 0.5,
            follow: None,
            corotate: None,
            trail_ref: None,
            selected: None,
            trails: true,
            trail_len: 512,
            trail_alpha: 0.3,
            max_trail_bodies: 1024,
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
    GalaxyFlyby,
    GalaxyTilted,
    GalaxyTrio,
    RotatingCollapse,
    HaloGalaxy,
    KozaiLidov,
    Trojans,
    SaturnRings,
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
    pub const ALL: [Preset; 22] = [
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
        Self::SaturnRings,
        Self::Trojans,
        Self::KozaiLidov,
        Self::Plummer,
        Self::GalaxyCollision,
        Self::GalaxyFlyby,
        Self::GalaxyTilted,
        Self::GalaxyTrio,
        Self::HaloGalaxy,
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
            Self::SolarSystem | Self::SaturnRings | Self::Trojans | Self::KozaiLidov => "Planetary",
            Self::Plummer
            | Self::GalaxyCollision
            | Self::GalaxyFlyby
            | Self::GalaxyTilted
            | Self::GalaxyTrio
            | Self::HaloGalaxy
            | Self::RotatingCollapse => "Many bodies",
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
            Self::GalaxyFlyby => "galaxy-flyby".into(),
            Self::GalaxyTilted => "galaxies-tilted".into(),
            Self::GalaxyTrio => "galaxy-trio".into(),
            Self::RotatingCollapse => "collapse".into(),
            Self::HaloGalaxy => "halo-galaxy".into(),
            Self::KozaiLidov => "kozai-lidov".into(),
            Self::Trojans => "trojans".into(),
            Self::SaturnRings => "saturn".into(),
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
            Self::GalaxyFlyby => "Galaxy flyby".into(),
            Self::GalaxyTilted => "Galaxy collision · tilted disks".into(),
            Self::GalaxyTrio => "Three galaxies".into(),
            Self::RotatingCollapse => "Rotating cold collapse".into(),
            Self::HaloGalaxy => "Galaxy in a dark matter halo".into(),
            Self::KozaiLidov => "Kozai–Lidov triple".into(),
            Self::Trojans => "Trojan asteroids".into(),
            Self::SaturnRings => "Saturn's rings".into(),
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
            Self::GalaxyFlyby => "Two disk galaxies pass each other too fast to be captured, spinning \
                 against their orbit, which weakens the tides. Both come out as recognisable disks. \
                 Lower the closest approach to damage them more."
                .into(),
            Self::GalaxyTilted => "The galaxy collision with one disk in the plane of the orbit and the \
                 other tilted out of it: edge-on to it at 90°, and spinning backwards at 180°."
                .into(),
            Self::GalaxyTrio => "Three disk galaxies, each tilted its own way, fall together and all collide at \
                 the centre at once. The knob is their sideways speed: lower is more head-on, and \
                 at 1 they circle each other instead (until that breaks down)."
                .into(),
            Self::HaloGalaxy => "A disk of stars with a bulge, in a live dark matter halo (violet). The \
                 halo steadies the disk: set its mass to 0 and a bar soon forms and stirs it up. \
                 Units: disk mass = disk scale length = G = 1."
                .into(),
            Self::KozaiLidov => "A planet around a star with a distant companion on a tilted orbit. \
                 Above about 39° the planet's orbit trades inclination for eccentricity and back, \
                 over hundreds of orbits. Watch e and i in the Orbit plot."
                .into(),
            Self::Trojans => "Asteroids sharing Jupiter's orbit, 60° ahead of it (Greeks) and behind \
                 (Trojans), with some main-belt asteroids inside. The view turns with Jupiter, \
                 so Jupiter stands still and only motion relative to it shows. Asteroids take \
                 about 150 years to swing around L4 or L5 in a tadpole shape: switch trails on (T) \
                 to follow eight of them. Jupiter's orbit is made circular. AU, yr."
                .into(),
            Self::SaturnRings => "Massless ring particles from the C ring to the F ring, and the moons that \
                 shape them: Pan keeps the Encke gap open, Prometheus and Pandora disturb the F ring. \
                 The moons are made heavier so that it shows within minutes. Saturn radii, hours."
                .into(),
            Self::RotatingCollapse => "A cold, slowly rotating uniform sphere collapses and virialises.".into(),
        }
    }

    /// `(min, max, default)` body count for scalable presets.
    pub fn n_range(self) -> Option<(usize, usize, usize)> {
        match self {
            Self::Plummer => Some((16, 1_048_576, 4_096)),
            Self::GalaxyCollision | Self::GalaxyFlyby | Self::GalaxyTilted => {
                Some((1_024, 1_048_576, 16_384))
            }
            Self::GalaxyTrio => Some((1_536, 1_048_576, 24_576)),
            Self::RotatingCollapse => Some((256, 1_048_576, 16_384)),
            Self::HaloGalaxy => Some((4_096, 1_048_576, 100_000)),
            Self::Trojans => Some((256, 65_536, 4_000)),
            Self::SaturnRings => Some((4_096, 1_048_576, 100_000)),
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
            Self::GalaxyFlyby => knob("closest approach", 0.3, 3.0, 1.6, false),
            Self::GalaxyTilted => knob("tilt between disks (°)", 0.0, 180.0, 90.0, false),
            Self::GalaxyTrio => knob("speed / circular speed", 0.0, 1.0, 0.5, false),
            Self::HaloGalaxy => knob("halo mass / disk mass", 0.0, 30.0, 10.0, false),
            Self::KozaiLidov => knob("inclination (°)", 0.0, 90.0, 75.0, false),
            Self::Trojans => knob("Jupiter's mass × real", 0.1, 50.0, 1.0, true),
            Self::SaturnRings => knob("moons' mass × real", 1.0, 3000.0, 300.0, true),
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
            Self::GalaxyFlyby => galaxy_flyby(n, seed, knob),
            Self::GalaxyTilted => galaxy_tilted(n, seed, knob),
            Self::GalaxyTrio => galaxy_trio(n, seed, knob),
            Self::RotatingCollapse => rotating_collapse(n, seed),
            Self::HaloGalaxy => halo_galaxy(n, seed, knob),
            Self::KozaiLidov => kozai_lidov(knob),
            Self::Trojans => trojans(n, seed, knob),
            Self::SaturnRings => saturn_rings(n, seed, knob),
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
        ..Default::default()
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
        ..Default::default()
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
            ..Default::default()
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
            solver: Solver::for_size(n),
            ..Default::default()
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

const CORE_MASS: f64 = 1.0;
const DISK_MASS: f64 = 0.1;
const BLUE: [f32; 3] = [0.55, 0.7, 1.0];
const ORANGE: [f32; 3] = [1.0, 0.68, 0.42];
const PINK: [f32; 3] = [1.0, 0.45, 0.7];

/// Position, velocity, spin axis and colour of one galaxy in an encounter.
type Galaxy = (DVec3, DVec3, DVec3, [f32; 3]);

/// `n` bodies shared between equal disk galaxies of radius 1.
fn galaxy_encounter(name: &str, n: usize, seed: u64, galaxies: &[Galaxy]) -> Scenario {
    let mut rng = Rng::new(seed);
    let mut bodies = Vec::with_capacity(n);
    let mut stars = n.saturating_sub(galaxies.len());
    for (i, &(centre, vel, normal, color)) in galaxies.iter().enumerate() {
        let share = stars / (galaxies.len() - i);
        stars -= share;
        bodies.extend(disk_galaxy(
            &mut rng,
            ["A", "B", "C"][i],
            share,
            CORE_MASS,
            DISK_MASS,
            centre,
            vel,
            normal,
            color,
        ));
    }
    to_com_frame(&mut bodies);
    Scenario {
        name: format!("{name}-{n}"),
        bodies,
        params: SimParams {
            dt: 0.002,
            g: 1.0,
            softening: 0.025,
            integrator: Integrator::Leapfrog,
            solver: Solver::for_size(n),
            ..Default::default()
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

/// Separation and relative speed of the bound, merging encounter: 85 % of the parabolic speed.
fn merging_orbit() -> (DVec3, DVec3) {
    let separation = DVec3::new(4.0, 1.4, 0.0);
    let mu = 2.0 * (CORE_MASS + DISK_MASS);
    let speed = 0.85 * (2.0 * mu / separation.length()).sqrt();
    (separation, DVec3::new(-speed, 0.0, 0.0))
}

fn galaxy_collision(n: usize, seed: u64) -> Scenario {
    let (sep, vel) = merging_orbit();
    let normal_a = DQuat::from_rotation_x(0.45) * DVec3::Z;
    let normal_b = DVec3::new(0.35, -0.6, 0.72);
    galaxy_encounter(
        "galaxy-collision",
        n,
        seed,
        &[
            (-sep / 2.0, -vel / 2.0, normal_a, BLUE),
            (sep / 2.0, vel / 2.0, normal_b, ORANGE),
        ],
    )
}

/// The same orbit as `galaxy_collision`, with one disk in the orbital plane and the other tilted.
fn galaxy_tilted(n: usize, seed: u64, tilt_deg: f64) -> Scenario {
    let (sep, vel) = merging_orbit();
    let normal_b = DQuat::from_rotation_y(tilt_deg.to_radians()) * DVec3::Z;
    let mut s = galaxy_encounter(
        "galaxies-tilted",
        n,
        seed,
        &[
            (-sep / 2.0, -vel / 2.0, DVec3::Z, BLUE),
            (sep / 2.0, vel / 2.0, normal_b, ORANGE),
        ],
    );
    s.view.pitch = 0.5; // low enough to see both disks' inclination
    s
}

/// A hyperbolic encounter with the given closest approach (for point masses). The disks spin
/// against the orbit, so stars don't keep pace with the passing galaxy and few are pulled out.
fn galaxy_flyby(n: usize, seed: u64, closest: f64) -> Scenario {
    let mu = 2.0 * (CORE_MASS + DISK_MASS);
    let (eccentricity, start) = (1.4, 6.0);
    // Conservation of energy and angular momentum between closest approach and the start.
    let v2 = mu * (2.0 / start + (eccentricity - 1.0) / closest);
    let across = (mu * closest * (1.0 + eccentricity)).sqrt() / start;
    let inward = (v2 - across * across).max(0.0).sqrt();
    // Turned so that the closest approach happens near the middle of the view.
    let turn = DQuat::from_rotation_z(0.35);
    let sep = turn * DVec3::X * start;
    let vel = turn * DVec3::new(-inward, across, 0.0);
    let mut s = galaxy_encounter(
        "galaxy-flyby",
        n,
        seed,
        &[
            (-sep / 2.0, -vel / 2.0, DVec3::new(0.3, 0.3, -1.0), BLUE),
            (sep / 2.0, vel / 2.0, DVec3::new(-0.4, 0.2, -1.0), ORANGE),
        ],
    );
    s.view.distance = 10.0;
    s
}

/// Three galaxies on an equilateral triangle, turning at `speed` × the speed that would keep it
/// rigid. Distances, speeds and tilts are all equal, so the triangle shrinks evenly and the three
/// reach the centre together: point masses would come within speed² / (2 − speed²) of their
/// starting distances.
fn galaxy_trio(n: usize, seed: u64, speed: f64) -> Scenario {
    let radius = 2.2;
    let v_circ = ((CORE_MASS + DISK_MASS) / (3f64.sqrt() * radius)).sqrt();
    let galaxy = |k: usize, color| {
        let out = DQuat::from_rotation_z(TAU * k as f64 / 3.0 + 0.5) * DVec3::X;
        let along = DVec3::Z.cross(out);
        // Each disk leans 35° its own way.
        let normal = DQuat::from_axis_angle(along, 35f64.to_radians()) * DVec3::Z;
        (out * radius, along * speed * v_circ, normal, color)
    };
    let mut s = galaxy_encounter(
        "galaxy-trio",
        n,
        seed,
        &[galaxy(0, BLUE), galaxy(1, ORANGE), galaxy(2, PINK)],
    );
    // The cores meet closely, again and again: with 0.025 the fixed step can't follow them.
    s.params.softening = 0.05;
    s.view.distance = 8.0;
    s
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
            solver: Solver::for_size(n),
            ..Default::default()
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

/// Saturn, its rings and the moons that shape them. The ring particles have no mass, so every
/// force pass costs only (bodies × moons) and is exact.
fn saturn_rings(n: usize, seed: u64, moon_mass: f64) -> Scenario {
    let mut rng = Rng::new(seed);
    // Units: Saturn's equatorial radius (60 268 km), hours, Saturn's mass.
    const KM: f64 = 1.0 / 60_268.0;
    const KG: f64 = 1.0 / 5.683_4e26;
    let g = 3.793_12e7 * KM * KM * KM * 3600.0 * 3600.0;
    let mut bodies = vec![
        Body::new("Saturn", 1.0, DVec3::ZERO, DVec3::ZERO)
            .with_radius(1.0)
            .with_color([0.8, 0.62, 0.36]),
    ];
    // name, orbit radius [km], mass [kg], drawn radius [Saturn radii]
    for (name, a, mass, radius) in [
        ("Pan", 133_584.0, 4.95e15, 0.005),
        ("Prometheus", 139_380.0, 1.595e17, 0.007),
        ("Pandora", 141_720.0, 1.371e17, 0.007),
        ("Janus", 151_460.0, 1.898e18, 0.009),
        ("Mimas", 185_539.0, 3.75e19, 0.013),
        ("Enceladus", 237_948.0, 1.080e20, 0.015),
    ] {
        let (p, v) = circular_orbit(g, a * KM, rng.range(0.0, TAU), DVec3::Z);
        bodies.push(
            Body::new(name, mass * KG * moon_mass, p, v)
                .with_radius(radius)
                .with_color([0.75, 0.9, 1.0]),
        );
    }
    // name, inner and outer edge [km], relative surface density, colour
    let rings = [
        ("C ring", 74_658.0, 92_000.0, 0.25, [0.45, 0.37, 0.3]),
        ("B ring", 92_000.0, 117_580.0, 1.0, [1.0, 0.86, 0.66]),
        (
            "Cassini Division",
            117_580.0,
            122_170.0,
            0.08,
            [0.5, 0.45, 0.4],
        ),
        ("A ring", 122_170.0, 133_420.0, 0.6, [0.8, 0.74, 0.65]),
        (
            "A ring, outer",
            133_745.0,
            136_775.0,
            0.6,
            [0.8, 0.74, 0.65],
        ),
        ("F ring", 140_130.0, 140_230.0, 1.5, [0.9, 0.95, 1.0]),
    ];
    let weight = |r: &(&str, f64, f64, f64, [f32; 3])| (r.2 * r.2 - r.1 * r.1) * r.3;
    let total: f64 = rings.iter().map(weight).sum();
    for i in bodies.len()..n {
        let mut pick = rng.f64() * total;
        let ring = rings
            .iter()
            .find(|r| {
                pick -= weight(r);
                pick <= 0.0
            })
            .unwrap_or(&rings[1]);
        let r2 = rng.range(ring.1 * ring.1, ring.2 * ring.2);
        let (p, v) = circular_orbit(g, r2.sqrt() * KM, rng.range(0.0, TAU), DVec3::Z);
        let shade = 0.75 + 0.25 * rng.f64() as f32;
        bodies.push(
            Body::new(
                format!("{} {i}", ring.0),
                0.0,
                p,
                v + DVec3::Z * (1e-5 * rng.normal()),
            )
            .with_color(ring.4.map(|c| c * shade)),
        );
    }
    Scenario {
        name: format!("saturn-rings-{n}"),
        bodies,
        params: SimParams {
            dt: 0.04,
            g,
            softening: 1e-3,
            integrator: Integrator::Leapfrog,
            ..Default::default()
        },
        backend: default_backend(n),
        time_unit: "h",
        view: ViewHints {
            distance: 6.5,
            pitch: 0.45,
            follow: Some(0),
            trails: false,
            steps_per_frame: 2,
            point_px: 1.5,
            brightness: (90.0 / (n as f32).sqrt()).clamp(0.08, 1.0),
            glow: 0.15,
            grid: false,
            ..Default::default()
        },
    }
}

/// Jupiter's Trojan asteroids, seen in the frame that turns with Jupiter.
///
/// Jupiter's orbit is made circular (really e = 0.048), so that it stands still in that frame and
/// the tadpole orbits aren't hidden under a yearly wobble. A few asteroids on near-circular orbits
/// come first and are the only ones to leave trails (once switched on): one tadpole each.
fn trojans(n: usize, seed: u64, jupiter_mass: f64) -> Scenario {
    let mut rng = Rng::new(seed);
    let g = 4.0 * PI * PI;
    let mass = 9.547_9e-4 * jupiter_mass;
    let a_jupiter = 5.202_887;
    let el = Elements {
        a: a_jupiter,
        e: 0.0,
        inc: 0.0,
        raan: 0.0,
        argp: 0.0,
        mean_anomaly: 0.0,
    };
    let (p, v) = elements_to_state(&el, g * (1.0 + mass));
    let mut bodies = vec![
        Body::new("Sun", 1.0, DVec3::ZERO, DVec3::ZERO)
            .with_radius(0.12)
            .with_color([1.0, 0.8, 0.45]),
        Body::new("Jupiter", mass, p, v)
            .with_radius(0.08)
            .with_color([0.95, 0.75, 0.55]),
    ];
    for start in [70.0, 82.0, 96.0, 112.0] {
        for (name, side, color) in [
            ("Greek", 1.0, [0.35, 0.8, 1.0]),
            ("Trojan", -1.0, [1.0, 0.5, 0.25]),
        ] {
            let el = Elements {
                mean_anomaly: f64::to_radians(side * start),
                ..el
            };
            let (p, v) = elements_to_state(&el, g * (1.0 + mass));
            bodies.push(
                Body::new(format!("{name} tracer {start}°"), 0.0, p, v)
                    .with_radius(0.04)
                    .with_color(color),
            );
        }
    }
    let traced = bodies.len() as u32;
    for i in bodies.len()..n {
        // Two camps 60° ahead of and behind Jupiter, plus some of the main belt for contrast.
        let (name, a, lead, color) = match i % 5 {
            0 | 1 => ("Greek", a_jupiter, 60.0, [0.12, 0.3, 0.4]),
            2 | 3 => ("Trojan", a_jupiter, -60.0, [0.4, 0.19, 0.09]),
            _ => (
                "belt",
                rng.range(2.2, 3.3),
                rng.range(-180.0, 180.0),
                [0.16, 0.16, 0.18],
            ),
        };
        let spread = if name == "belt" { 0.0 } else { 1.0 };
        let argp = rng.range(0.0, TAU);
        let longitude = (lead + spread * 10.0 * rng.normal()).to_radians();
        let el = Elements {
            a: a + spread * 0.035 * rng.normal(),
            e: (0.04 * rng.normal()).abs().min(0.3),
            inc: (6.0 * rng.normal()).to_radians().abs(),
            raan: 0.0,
            argp,
            mean_anomaly: longitude - argp,
        };
        let (p, v) = elements_to_state(&el, g);
        bodies.push(Body::new(format!("{name} {i}"), 0.0, p, v).with_color(color));
    }
    to_com_frame(&mut bodies);
    Scenario {
        name: format!("trojans-{n}"),
        bodies,
        params: SimParams {
            dt: 0.02,
            g,
            integrator: Integrator::Leapfrog,
            ..Default::default()
        },
        backend: default_backend(n),
        time_unit: "yr",
        view: ViewHints {
            // From straight above, with Jupiter on the right.
            distance: 17.0,
            yaw: -PI as f32 / 2.0,
            pitch: 1.55,
            follow: Some(0),
            corotate: Some((1, 0)),
            // Off at first. When switched on: about one full swing (150 years) at 60 fps.
            trails: false,
            trail_len: 2048,
            trail_alpha: 0.6,
            max_trail_bodies: traced,
            speed: Some(5.0),
            point_px: 2.5,
            glow: 0.8,
            ..Default::default()
        },
    }
}

/// A hierarchical triple whose outer orbit is steeply inclined to the inner one.
fn kozai_lidov(inclination: f64) -> Scenario {
    let (star, planet, companion) = (1.0, 1e-3, 1.0);
    let (a_in, a_out) = (1.0, 8.0);
    // The companion orbits in the XY plane, so the planet's inclination to that plane is the
    // one that matters.
    let el = Elements {
        a: a_in,
        e: 0.01,
        inc: inclination.to_radians(),
        raan: 0.0,
        argp: 0.0,
        mean_anomaly: 0.0,
    };
    let (p, v) = elements_to_state(&el, star + planet);
    let (q, w) = circular_orbit(star + planet + companion, a_out, 0.6, DVec3::Z);
    let bodies = vec![
        Body::new("star", star, DVec3::ZERO, DVec3::ZERO),
        Body::new("planet", planet, p, v),
        Body::new("companion", companion, q, w),
    ];
    let mut s = few_body_scenario(
        format!("kozai-lidov-{inclination:.0}"),
        bodies,
        few_body_params(),
        5.0,
        50.0,
        2500,
    );
    s.params.dt = 0.05;
    s.view.pitch = 0.6;
    s.view.follow = Some(0);
    s.view.trail_ref = Some(0);
    s.view.selected = Some(1);
    for (b, (radius, color)) in s.bodies.iter_mut().zip([
        (0.08, [1.0, 0.8, 0.45]),
        (0.03, [0.35, 0.7, 1.0]),
        (0.08, [1.0, 0.42, 0.32]),
    ]) {
        b.radius = radius;
        b.color = color;
    }
    s
}

/// Radial profile of a spherical mass model, tabulated on a logarithmic grid.
struct Profile {
    r: Vec<f64>,
    /// Enclosed mass (all components).
    mass: Vec<f64>,
    /// Potential.
    phi: Vec<f64>,
}

impl Profile {
    fn new(enclosed: impl Fn(f64) -> f64) -> Self {
        let r: Vec<f64> = (0..800)
            .map(|k| 1e-3 * 1e5f64.powf(k as f64 / 799.0))
            .collect();
        let mass: Vec<f64> = r.iter().map(|&r| enclosed(r)).collect();
        let mut phi = vec![0.0; r.len()];
        let last = r.len() - 1;
        phi[last] = -mass[last] / r[last];
        for k in (0..last).rev() {
            let f = |k: usize| mass[k] / (r[k] * r[k]);
            phi[k] = phi[k + 1] - 0.5 * (f(k) + f(k + 1)) * (r[k + 1] - r[k]);
        }
        Self { r, mass, phi }
    }

    fn at(&self, table: &[f64], r: f64) -> f64 {
        let x = ((r.max(1e-3) / 1e-3).ln() / 1e5f64.ln() * 799.0).min(798.999);
        let (k, f) = (x as usize, x.fract());
        table[k] * (1.0 - f) + table[k + 1] * f
    }

    /// Radial velocity dispersion of an isotropic component of density `rho` in equilibrium
    /// (Jeans equation): σ² = 1/ρ ∫ ρ GM/r² dr.
    fn dispersion(&self, rho: impl Fn(f64) -> f64) -> Vec<f64> {
        let f: Vec<f64> = (self.r.iter().zip(&self.mass))
            .map(|(&r, m)| rho(r) * m / (r * r))
            .collect();
        let mut sum = 0.0;
        let mut sigma = vec![0.0; f.len()];
        for k in (0..f.len() - 1).rev() {
            sum += 0.5 * (f[k] + f[k + 1]) * (self.r[k + 1] - self.r[k]);
            let rho = rho(self.r[k]);
            sigma[k] = if rho > 0.0 { (sum / rho).sqrt() } else { 0.0 };
        }
        sigma
    }
}

/// A disk galaxy with a bulge inside a live dark-matter halo. G = 1, disk mass = 1, disk scale
/// length = 1. The bulge and halo are Hernquist (1990) spheres.
fn halo_galaxy(n: usize, seed: u64, halo_mass: f64) -> Scenario {
    let mut rng = Rng::new(seed);
    let (bulge_mass, bulge_a, bulge_max) = (0.2, 0.2, 3.0);
    let (halo_a, halo_max) = (5.0, 30.0);
    const SOFTENING: f64 = 0.03;
    let height = 0.08;
    let cut = |r: f64, a: f64, max: f64| {
        (r.min(max) / (r.min(max) + a)).powi(2) / (max / (max + a)).powi(2)
    };
    // Mass that would give the same pull without softening.
    let softened = |r: f64| (r * r / (r * r + SOFTENING * SOFTENING)).powf(1.5);
    let profile = Profile::new(|r| {
        softened(r)
            * (bulge_mass * cut(r, bulge_a, bulge_max) + halo_mass * cut(r, halo_a, halo_max) + 1.0
                - (1.0 + r) * (-r).exp())
    });
    let halo_n = if halo_mass > 0.0 { n * 2 / 5 } else { 0 };
    let bulge_n = n / 12;
    let disk_n = n - halo_n - bulge_n;
    let mut bodies = Vec::with_capacity(n);

    let v_circ = |r: f64| (profile.at(&profile.mass, r) / r).sqrt();
    for i in 0..disk_n {
        let r = loop {
            let r = -(rng.f64() * rng.f64()).ln(); // surface density ∝ exp(−r)
            if r < 7.0 {
                break r.max(0.02);
            }
        };
        let z = height * (2.0 * rng.range(0.001, 0.999) - 1.0).atanh();
        let surface = (-r).exp() / TAU;
        let vc = v_circ(r);
        let slope = (v_circ(1.02 * r) / v_circ(0.98 * r)).ln() / (1.02f64 / 0.98).ln();
        // Epicycle frequency, in units of the orbital frequency.
        let kappa = (2.0 * (1.0 + slope)).max(0.5).sqrt();
        // Radial dispersion for Toomre Q = 1.4: stable against clumping, but cool enough for arms.
        let sigma = (1.4 * 3.36 * surface * r / (kappa * vc)).min(0.5 * vc);
        // Random motions support part of the disk, so it turns a little slower than v_circ.
        let drift = sigma * sigma * (1.0 - 0.25 * kappa * kappa - 2.0 * r);
        let mean = (vc * vc + drift).max(0.0).sqrt();
        let phase = rng.range(0.0, TAU);
        let (radial, along) = (
            DVec3::new(phase.cos(), phase.sin(), 0.0),
            DVec3::new(-phase.sin(), phase.cos(), 0.0),
        );
        let vel = radial * (sigma * rng.normal())
            + along * (mean + 0.5 * kappa * sigma * rng.normal())
            + DVec3::Z * ((PI * surface * height).sqrt() * rng.normal());
        let blue = rng.f64() as f32;
        bodies.push(
            Body::new(
                format!("star {i}"),
                1.0 / disk_n as f64,
                radial * r + DVec3::Z * z,
                vel,
            )
            .with_color(lerp3([1.0, 0.85, 0.7], [0.45, 0.65, 1.0], blue)),
        );
    }
    let mut sphere = |name: &str, count: usize, mass: f64, a: f64, max: f64, color: [f32; 3]| {
        let rho = |r: f64| {
            if r < max {
                1.0 / (r * (r + a).powi(3))
            } else {
                0.0
            }
        };
        let sigma = profile.dispersion(rho);
        let edge = (max / (max + a)).powi(2);
        for i in 0..count {
            let u = (rng.f64() * edge).sqrt();
            let r = (a * u / (1.0 - u)).max(1e-3);
            let s = profile.at(&sigma, r);
            let escape = (-2.0 * profile.at(&profile.phi, r)).sqrt();
            let vel = loop {
                let v = DVec3::new(rng.normal(), rng.normal(), rng.normal()) * s;
                if v.length() < 0.95 * escape {
                    break v;
                }
            };
            bodies.push(
                Body::new(
                    format!("{name} {i}"),
                    mass / count as f64,
                    rng.unit_vector() * r,
                    vel,
                )
                .with_color(color),
            );
        }
    };
    sphere(
        "bulge",
        bulge_n,
        bulge_mass,
        bulge_a,
        bulge_max,
        [1.0, 0.7, 0.35],
    );
    sphere(
        "dark matter",
        halo_n,
        halo_mass,
        halo_a,
        halo_max,
        [0.09, 0.03, 0.2],
    );
    to_com_frame(&mut bodies);
    Scenario {
        name: format!("halo-galaxy-{n}"),
        bodies,
        params: SimParams {
            dt: 0.02,
            softening: SOFTENING,
            integrator: Integrator::Leapfrog,
            solver: Solver::for_size(n),
            ..Default::default()
        },
        backend: default_backend(n),
        time_unit: "",
        view: ViewHints {
            distance: 14.0,
            pitch: 0.8,
            trails: false,
            steps_per_frame: 4,
            point_px: 1.6,
            brightness: (110.0 / (n as f32).sqrt()).clamp(0.1, 1.0),
            glow: 1.0,
            grid: false,
            ..Default::default()
        },
    }
}
