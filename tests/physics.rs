use glam::DVec3;
use gravity_engine::headless;
use gravity_engine::sim::cpu::CpuEngine;
use gravity_engine::sim::diagnostics::measure;
use gravity_engine::sim::presets::Preset;
use gravity_engine::sim::{BackendKind, Body, Edit, Integrator, SimParams, Simulation};

fn energy(engine: &mut CpuEngine, bodies: &[Body], p: &SimParams) -> f64 {
    let mut bodies = bodies.to_vec();
    for (b, (x, v)) in bodies.iter_mut().zip(engine.pos.iter().zip(&engine.vel)) {
        b.pos = *x;
        b.vel = *v;
    }
    measure(0.0, &bodies, engine.potential_now(p)).energy()
}

fn two_body() -> (Vec<Body>, SimParams) {
    // Unit circular orbit of a test particle around a unit mass: period 2π.
    let bodies = vec![
        Body::new("M", 1.0, DVec3::ZERO, DVec3::ZERO),
        Body::new("m", 0.0, DVec3::X, DVec3::Y),
    ];
    (
        bodies,
        SimParams {
            dt: 2.0 * std::f64::consts::PI / 2000.0,
            ..Default::default()
        },
    )
}

#[test]
fn integrators_converge_at_their_order() {
    for (integrator, order) in [
        (Integrator::Euler, 1.0),
        (Integrator::Leapfrog, 2.0),
        (Integrator::Yoshida4, 4.0),
        (Integrator::Rk4, 4.0),
    ] {
        // Eccentric orbit over a span that is not a whole period (a full circular period hides
        // first-order phase errors). Self-convergence: no analytic solution needed.
        let end = |steps: u32| {
            let bodies = vec![
                Body::new("M", 1.0, DVec3::ZERO, DVec3::ZERO),
                Body::new("m", 0.0, DVec3::X, DVec3::new(0.0, 0.8, 0.0)),
            ];
            let p = SimParams {
                dt: 2.0 / steps as f64,
                integrator,
                ..Default::default()
            };
            let mut e = CpuEngine::new(&bodies);
            e.step(&p, steps);
            e.pos[1]
        };
        let (a, b, c) = (end(200), end(400), end(800));
        let observed = ((a - b).length() / (b - c).length()).log2();
        assert!(
            (observed - order).abs() < 0.3,
            "{integrator:?}: observed order {observed:.2}, expected {order}"
        );
    }
}

#[test]
fn figure_eight_is_periodic_and_conserves_energy() {
    let s = Preset::FigureEight.build(0, 0);
    let p = SimParams {
        dt: 6.325_913_985 / 6000.0,
        ..s.params
    };
    let mut e = CpuEngine::new(&s.bodies);
    let e0 = energy(&mut e, &s.bodies, &p);
    e.step(&p, 6000);
    for (b, x) in s.bodies.iter().zip(&e.pos) {
        assert!(
            (b.pos - *x).length() < 1e-5,
            "{} did not return: {}",
            b.name,
            (b.pos - *x).length()
        );
    }
    let e1 = energy(&mut e, &s.bodies, &p);
    assert!(((e1 - e0) / e0).abs() < 1e-10);
}

#[test]
fn momentum_is_conserved() {
    let s = Preset::Plummer.build(200, 3);
    let mut e = CpuEngine::new(&s.bodies);
    e.step(&s.params, 200);
    let p: DVec3 = s.bodies.iter().zip(&e.vel).map(|(b, v)| *v * b.mass).sum();
    assert!(p.length() < 1e-14, "|P| = {}", p.length());
}

#[test]
fn solar_system_earth_year() {
    let s = Preset::SolarSystem.build(0, 0);
    let earth = s.bodies.iter().position(|b| b.name == "Earth").unwrap();
    let sun_rel = |e: &CpuEngine| e.pos[earth] - e.pos[0];
    let mut e = CpuEngine::new(&s.bodies);
    let start = sun_rel(&e);
    e.step(&s.params, 365); // ~1 sidereal year minus a quarter day
    let angle = start.angle_between(sun_rel(&e)).to_degrees();
    assert!(
        angle < 1.5,
        "Earth is {angle:.2}° away from where it started after one year"
    );
}

fn gpu() -> Option<(eframe::wgpu::Device, eframe::wgpu::Queue)> {
    let found = headless::device();
    if found.is_none() {
        eprintln!("no GPU adapter: skipping");
    }
    found.map(|(d, q, _)| (d, q))
}

#[test]
fn gpu_matches_cpu() {
    let Some((device, queue)) = gpu() else { return };
    let s = Preset::Plummer.build(1000, 11);
    let params = SimParams {
        integrator: Integrator::Yoshida4,
        ..s.params
    };
    let mut cpu = Simulation::new(&device, &queue, s.bodies.clone(), params, BackendKind::Cpu);
    let mut gpu = Simulation::new(&device, &queue, s.bodies.clone(), params, BackendKind::Gpu);
    for _ in 0..10 {
        cpu.advance(10);
        gpu.advance(10);
    }
    gpu.sync();
    let worst = cpu
        .bodies()
        .iter()
        .zip(gpu.bodies())
        .map(|(a, b)| (a.pos - b.pos).length())
        .fold(0.0, f64::max);
    assert!(worst < 1e-3, "worst position difference {worst}");
    let (ec, eg) = (
        cpu.diagnostics().latest().unwrap().energy(),
        gpu.diagnostics().latest().unwrap().energy(),
    );
    assert!(((ec - eg) / ec).abs() < 1e-4, "energy cpu {ec} gpu {eg}");
}

#[test]
fn live_edits_apply_on_both_backends() {
    let Some((device, queue)) = gpu() else { return };
    for backend in [BackendKind::Cpu, BackendKind::Gpu] {
        let (bodies, p) = two_body();
        let mut sim = Simulation::new(&device, &queue, bodies, p, backend);
        sim.advance(10);
        sim.sync();
        let v_before = sim.bodies()[1].vel;
        // A kick is relative to the exact current velocity, even without a read-back on the GPU.
        sim.apply(Edit::Kick(1, DVec3::new(0.0, 0.0, 0.5)));
        sim.apply(Edit::Mass(0, 2.0));
        sim.apply(Edit::Add(Body::new(
            "probe",
            0.0,
            DVec3::new(3.0, 0.0, 0.0),
            DVec3::ZERO,
        )));
        sim.advance(0);
        sim.sync();
        let b = sim.bodies();
        assert!(
            (b[1].vel - (v_before + DVec3::new(0.0, 0.0, 0.5))).length() < 1e-5,
            "{backend:?}: kick"
        );
        assert_eq!(b.len(), 3);
        sim.advance(1);
        sim.sync();
        // The probe falls towards the (now heavier) central mass: a = -G·2/9 along x.
        let probe = &sim.bodies()[2];
        let expected = -2.0 / 9.0 * p.dt;
        assert!(
            (probe.vel.x - expected).abs() < 1e-4 * expected.abs(),
            "{backend:?}: probe vx {} vs {expected}",
            probe.vel.x
        );
        sim.apply(Edit::Remove(0));
        sim.advance(5);
        sim.sync();
        let vx = sim.bodies()[2].vel.x;
        assert!(
            (vx - expected).abs() < 1e-4 * expected.abs(),
            "{backend:?}: removed body still pulls"
        );
    }
}

#[test]
fn gpu_grows_past_capacity() {
    let Some((device, queue)) = gpu() else { return };
    let (bodies, p) = two_body();
    let mut sim = Simulation::new(&device, &queue, bodies, p, BackendKind::Gpu);
    for k in 0..200 {
        sim.apply(Edit::Add(Body::new(
            format!("p{k}"),
            0.0,
            DVec3::new(2.0 + k as f64, 0.0, 0.0),
            DVec3::ZERO,
        )));
    }
    sim.advance(3);
    sim.sync();
    assert_eq!(sim.bodies().len(), 202);
    let last = &sim.bodies()[201];
    assert!(last.pos.x > 200.0 && last.vel.x < 0.0, "{last:?}");
}

#[test]
fn gpu_diagnostics_arrive_while_running() {
    let Some((device, queue)) = gpu() else { return };
    let s = Preset::Plummer.build(4096, 1);
    let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Gpu);
    // Frames are paced like the app's vsync; the GPU finishes read-backs between them.
    for _ in 0..60 {
        sim.advance(2);
        std::thread::sleep(std::time::Duration::from_millis(8));
    }
    sim.sync();
    let d = sim.diagnostics();
    let last = d.latest().unwrap();
    assert!(d.history.len() > 2, "only {} samples", d.history.len());
    assert!(last.t > 0.0 && last.de_rel != 0.0, "{last:?}");
}

/// The freeze reported in the app: many steps per frame on a large system. With a frame budget
/// every `advance` returns promptly and big steps are sliced across frames.
#[test]
fn frame_budget_bounds_the_work_per_frame() {
    use std::time::{Duration, Instant};
    let Some((device, queue)) = gpu() else { return };
    for (backend, n) in [(BackendKind::Cpu, 8_192), (BackendKind::Gpu, 131_072)] {
        let s = Preset::Plummer.build(n, 1);
        let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, backend);
        sim.frame_budget = Some(Duration::from_millis(10));
        let mut worst = Duration::ZERO;
        let mut steps = 0;
        let started = Instant::now();
        while steps < 2 && started.elapsed() < Duration::from_secs(60) {
            let t = Instant::now();
            steps += sim.advance(800);
            // The GPU runs asynchronously: let it drain like a vsync-paced frame would.
            std::thread::sleep(Duration::from_millis(4));
            worst = worst.max(t.elapsed());
        }
        eprintln!(
            "{backend:?} N={n}: worst frame {worst:?}, {steps} steps in {:?}, rate {:.3e}",
            started.elapsed(),
            sim.throughput()
        );
        assert!(steps >= 2, "{backend:?}: no progress");
        assert!(
            worst < Duration::from_millis(150),
            "{backend:?}: a frame took {worst:?}"
        );
    }
}

/// Slicing a step across frames must not change the physics.
#[test]
fn sliced_steps_match_whole_steps() {
    use std::time::Duration;
    let Some((device, queue)) = gpu() else { return };
    for backend in [BackendKind::Cpu, BackendKind::Gpu] {
        let s = Preset::Plummer.build(2_048, 5);
        let params = SimParams {
            integrator: Integrator::Yoshida4,
            ..s.params
        };
        let mut whole = Simulation::new(&device, &queue, s.bodies.clone(), params, backend);
        whole.advance(3);
        whole.sync();
        let mut sliced = Simulation::new(&device, &queue, s.bodies.clone(), params, backend);
        sliced.frame_budget = Some(Duration::from_micros(50)); // far less than one force pass
        let mut done = 0;
        let mut frames = 0;
        while done < 3 {
            done += sliced.advance(3 - done);
            frames += 1;
        }
        sliced.sync();
        assert!(frames > 6, "{backend:?}: not sliced ({frames} frames)");
        assert_eq!(sliced.steps(), 3);
        let worst = whole
            .bodies()
            .iter()
            .zip(sliced.bodies())
            .map(|(a, b)| (a.pos - b.pos).length())
            .fold(0.0, f64::max);
        let tol = if backend == BackendKind::Cpu {
            1e-12
        } else {
            1e-5
        };
        assert!(
            worst < tol,
            "{backend:?}: sliced and whole steps differ by {worst}"
        );
    }
}

/// Integrate a CPU engine step by step, calling `f(time, engine)` after each step.
fn run_cpu(
    engine: &mut CpuEngine,
    p: &SimParams,
    until: f64,
    mut f: impl FnMut(f64, &CpuEngine),
) -> u32 {
    let (mut t, mut steps) = (0.0, 0);
    while t < until {
        let (done, dt) = engine.advance(p, 1, f64::INFINITY, f64::INFINITY);
        t += dt;
        steps += done;
        f(t, engine);
    }
    steps
}

/// The Šuvakov–Dmitrašinović initial conditions must close after one period. They are
/// unstable orbits, so this also checks the published digits were entered correctly.
#[test]
fn periodic_orbits_close_after_one_period() {
    use gravity_engine::sim::presets::Orbit;
    for orbit in [
        Orbit::ButterflyI,
        Orbit::MothI,
        Orbit::YinYangIa,
        Orbit::Goggles,
        Orbit::Dragonfly,
        Orbit::Bumblebee,
    ] {
        let s = Preset::Periodic(orbit).build(0, 0);
        let p = SimParams {
            adaptive_eta: Some(1e-3),
            ..s.params
        };
        let start: Vec<_> = s.bodies.iter().map(|b| (b.pos, b.vel)).collect();
        let mut e = CpuEngine::new(&s.bodies);
        let t_period = orbit.period();
        let mut closest = f64::INFINITY;
        let steps = run_cpu(&mut e, &p, 1.02 * t_period, |t, e| {
            if t > 0.98 * t_period {
                let d: f64 = start
                    .iter()
                    .zip(e.pos.iter().zip(&e.vel))
                    .map(|((x0, v0), (x, v))| {
                        (*x - *x0).length_squared() + (*v - *v0).length_squared()
                    })
                    .sum::<f64>()
                    .sqrt();
                closest = closest.min(d);
            }
        });
        eprintln!(
            "{:>12}: closest return {closest:.2e} ({steps} steps)",
            orbit.name()
        );
        assert!(closest < 1e-2, "{} does not close: {closest}", orbit.name());
    }
}

/// Burrau's problem: with the adaptive step, energy is conserved through the close
/// encounters and the lightest body (m = 3) is ejected while 4 and 5 form a binary.
#[test]
fn pythagorean_ejects_the_lightest_body() {
    let s = Preset::Pythagorean.build(0, 0);
    let mut e = CpuEngine::new(&s.bodies);
    let e0 = energy(&mut e, &s.bodies, &s.params);
    let (mut min_dt, mut t_prev) = (f64::INFINITY, 0.0);
    let steps = run_cpu(&mut e, &s.params, 80.0, |t, _| {
        min_dt = min_dt.min(t - t_prev);
        t_prev = t;
    });
    let e1 = energy(&mut e, &s.bodies, &s.params);
    let r = |i: usize, j: usize| (e.pos[i] - e.pos[j]).length();
    eprintln!(
        "{steps} steps to t = 80, smallest step {min_dt:.1e}, |ΔE/E| = {:.1e}, r34 = {:.2}, r35 = {:.2}, r45 = {:.3}",
        ((e1 - e0) / e0).abs(),
        r(0, 1),
        r(0, 2),
        r(1, 2)
    );
    assert!(
        ((e1 - e0) / e0).abs() < 1e-5,
        "energy drift {}",
        (e1 - e0) / e0
    );
    assert!(min_dt < 1e-3, "the step never adapted ({min_dt})");
    assert!(
        r(1, 2) < 2.0 && r(0, 1) > 10.0 && r(0, 2) > 10.0,
        "m=3 was not ejected"
    );
}

/// At constant playback speed a close encounter fits in a frame or two. The trail points
/// recorded between frames must still follow the true path to within about the trail
/// resolution (≈ a pixel), without spending points on sub-pixel detail.
#[test]
fn trails_follow_the_path_through_close_encounters() {
    let s = Preset::Pythagorean.build(0, 0);
    let resolution = s.view.distance as f64 * 1e-3;
    let mut e = CpuEngine::new(&s.bodies);
    e.set_tracing(true);
    e.set_trace_resolution(resolution);
    // The same run, step by step, gives the true path (adaptive steps are deterministic).
    let mut truth = CpuEngine::new(&s.bodies);
    let (mut points, mut path) = (Vec::new(), Vec::new());
    let (mut t, mut frames) = (0.0, 0);
    while t < 60.0 {
        let (steps, dt) = e.advance(
            &s.params,
            u32::MAX,
            f64::INFINITY,
            s.view.speed.unwrap() / 60.0,
        );
        t += dt;
        points.extend(e.take_trace().unwrap());
        for _ in 0..steps {
            truth.step(&s.params, 1);
            path.push(truth.pos.clone());
        }
        frames += 1;
    }
    let mut worst = 0.0f64;
    for b in 0..3 {
        let poly: Vec<DVec3> = points
            .iter()
            .map(|p| DVec3::new(p[b][0] as f64, p[b][1] as f64, p[b][2] as f64))
            .collect();
        let seg_dist = |p: DVec3, j: usize| {
            let (a, c) = (poly[j], poly[j + 1]);
            let ab = c - a;
            let s = if ab.length_squared() > 0.0 {
                ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (a + ab * s - p).length()
        };
        // Walk both in time order, matching each true position to the nearest segment ahead.
        let mut j = 0;
        for x in path.iter().map(|x| x[b]) {
            while j + 2 < poly.len() && seg_dist(x, j + 1) <= seg_dist(x, j) {
                j += 1;
            }
            worst = worst.max(seg_dist(x, j));
        }
    }
    eprintln!(
        "{frames} frames, {} trail points, worst deviation {worst:.2e} (resolution {resolution:.0e})",
        points.len()
    );
    assert!(points.len() > frames, "no points recorded between frames");
    assert!(
        worst < 2.0 * resolution,
        "trail strays {worst:.2e} from the true path"
    );
}
