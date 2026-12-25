use glam::DVec3;
use gravity_engine::headless;
use gravity_engine::sim::cpu::CpuEngine;
use gravity_engine::sim::diagnostics::measure;
use gravity_engine::sim::presets::{Preset, Rng};
use gravity_engine::sim::{BackendKind, Body, Edit, Integrator, SimParams, Simulation, Solver};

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

/// Start a step on the GPU backend with a budget too small to finish it in one frame.
fn gpu_mid_step(
    device: &eframe::wgpu::Device,
    queue: &eframe::wgpu::Queue,
    s: &gravity_engine::sim::presets::Scenario,
) -> Simulation {
    let mut sim = Simulation::new(device, queue, s.bodies.clone(), s.params, BackendKind::Gpu);
    sim.advance(0);
    sim.sync();
    sim.frame_budget = Some(std::time::Duration::from_micros(1));
    assert_eq!(sim.advance(1), 0, "the step was not split");
    sim.frame_budget = None;
    sim
}

/// Adding a body while a step is spread over frames must not lose the forces summed so far,
/// even when the buffers have to grow.
#[test]
fn adding_a_body_mid_step_keeps_partial_forces() {
    let Some((device, queue)) = gpu() else { return };
    // 4096 fills the buffers exactly (adding grows them); 4000 leaves room.
    for n in [4_000, 4_096] {
        let s = Preset::Plummer.build(n, 1);
        let ghost = Body::new("ghost", 0.0, DVec3::splat(5.0), DVec3::ZERO);
        let mut a = gpu_mid_step(&device, &queue, &s);
        a.apply(Edit::Add(ghost));
        a.advance(1);
        a.sync();
        let mut b = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Gpu);
        b.advance(1);
        b.sync();
        assert_eq!((a.steps(), b.steps()), (1, 1));
        let worst = (0..n)
            .map(|i| (a.bodies()[i].vel - b.bodies()[i].vel).length())
            .fold(0.0, f64::max);
        assert!(worst < 1e-5, "N={n}: velocities off by {worst}");
        // The newcomer joined after the step opened: it only starts moving with the next one.
        assert_eq!(a.bodies()[n].vel, DVec3::ZERO);
    }
}

/// Changing dt while a step is spread over frames only affects the next step.
#[test]
fn changing_dt_mid_step_keeps_the_clock_right() {
    let Some((device, queue)) = gpu() else { return };
    let s = Preset::Plummer.build(4_096, 1);
    let dt = s.params.dt;
    let mut a = gpu_mid_step(&device, &queue, &s);
    a.set_params(SimParams {
        dt: -dt,
        ..s.params
    });
    assert_eq!(a.advance(1), 1);
    assert_eq!(a.time(), dt, "the step in progress keeps its own dt");
    a.advance(1);
    a.sync();
    assert_eq!(a.time(), 0.0);
    let worst = (a.bodies().iter().zip(&s.bodies))
        .map(|(x, y)| (x.pos - y.pos).length())
        .fold(0.0, f64::max);
    assert!(worst < 1e-5, "stepping back missed the start by {worst}");
}

/// The UI's copy of the state must keep refreshing when steps span many frames and the app
/// asks for several per frame (so frames almost never end between two steps).
#[test]
fn state_refreshes_while_steps_are_sliced() {
    use std::time::Duration;
    let Some((device, queue)) = gpu() else { return };
    let s = Preset::Plummer.build(8_192, 1);
    let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Gpu);
    sim.frame_budget = Some(Duration::from_micros(700)); // about a quarter of a step
    for _ in 0..200 {
        sim.advance(4);
        std::thread::sleep(Duration::from_millis(4));
    }
    let (steps, samples) = (sim.steps(), sim.diagnostics().history.len());
    assert!(steps > 5, "only {steps} steps");
    assert!(
        samples as u64 * 2 > steps,
        "{samples} refreshes in {steps} steps"
    );
}

/// Accelerations of `bodies`, read off the velocities after one tiny step from rest.
fn gpu_forces(
    device: &eframe::wgpu::Device,
    queue: &eframe::wgpu::Queue,
    s: &gravity_engine::sim::presets::Scenario,
    solver: Solver,
    theta: f64,
) -> (Vec<DVec3>, f64) {
    let mut bodies = s.bodies.clone();
    bodies.iter_mut().for_each(|b| b.vel = DVec3::ZERO);
    let p = SimParams {
        dt: 1e-6,
        integrator: Integrator::Leapfrog,
        solver,
        theta,
        ..s.params
    };
    let mut sim = Simulation::new(device, queue, bodies, p, BackendKind::Gpu);
    sim.advance(1);
    sim.sync();
    (
        sim.bodies().iter().map(|b| b.vel * 1e6).collect(),
        sim.diagnostics().latest().unwrap().potential,
    )
}

#[test]
fn barnes_hut_matches_direct_summation() {
    let Some((device, queue)) = gpu() else { return };
    // Sizes around the leaf (8), group (64), sort block (256) and prefix-sum boundaries, plus a
    // clustered system large enough for real cells.
    for (preset, sizes) in [
        (Preset::Plummer, &[16usize, 63, 65, 257, 1_000, 20_000][..]),
        (Preset::GalaxyCollision, &[20_000][..]),
    ] {
        for &n in sizes {
            let s = preset.build(n, 3);
            let (exact, u) = gpu_forces(&device, &queue, &s, Solver::Direct, 0.7);
            for (theta, median, p99) in [(0.5, 1e-3, 4e-3), (0.7, 3e-3, 1.5e-2)] {
                let (tree, ut) = gpu_forces(&device, &queue, &s, Solver::BarnesHut, theta);
                let mut err: Vec<f64> = (tree.iter().zip(&exact))
                    .map(|(a, b)| (*a - *b).length() / b.length())
                    .collect();
                err.sort_by(f64::total_cmp);
                let (m, p) = (err[n / 2], err[n * 99 / 100]);
                assert!(
                    m < median && p < p99,
                    "{preset:?} N={n} θ={theta}: median {m:.1e}, 99 % {p:.1e}"
                );
                assert!(((ut - u) / u).abs() < 1e-3, "potential {ut} vs {u}");
            }
        }
    }
}

/// A long tree run stays physical, across many re-sorts.
#[test]
fn barnes_hut_conserves_energy_and_momentum() {
    let Some((device, queue)) = gpu() else { return };
    let s = Preset::Plummer.build(10_000, 1);
    assert_eq!(s.params.solver, Solver::BarnesHut);
    let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Gpu);
    sim.advance(0);
    sim.sync();
    for _ in 0..50 {
        sim.advance(10);
    }
    sim.sync();
    let d = sim.diagnostics().latest().unwrap();
    eprintln!(
        "tree, 500 steps: ΔE/E = {:.1e}, |P| = {:.1e}",
        d.de_rel,
        d.momentum.length()
    );
    assert!(d.de_rel.abs() < 1e-3, "energy drift {}", d.de_rel);
    assert!(
        d.momentum.length() < 1e-3,
        "momentum {}",
        d.momentum.length()
    );
}

/// Slicing and live edits (including growth in the middle of a step) work with the tree too.
#[test]
fn barnes_hut_survives_slicing_and_edits() {
    let Some((device, queue)) = gpu() else { return };
    let mut s = Preset::Plummer.build(4_096, 2);
    s.params.solver = Solver::BarnesHut;
    s.params.integrator = Integrator::Yoshida4;
    let mut whole = Simulation::new(
        &device,
        &queue,
        s.bodies.clone(),
        s.params,
        BackendKind::Gpu,
    );
    whole.advance(3);
    whole.sync();
    let mut sliced = gpu_mid_step(&device, &queue, &s);
    sliced.frame_budget = Some(std::time::Duration::from_micros(100));
    let mut frames = 0;
    while sliced.steps() < 3 {
        sliced.advance(3 - sliced.steps() as u32);
        frames += 1;
        if frames == 2 {
            // Massless, so nobody else notices; fills the buffers past capacity mid-step.
            sliced.apply(Edit::Add(Body::new(
                "ghost",
                0.0,
                DVec3::splat(3.0),
                DVec3::ZERO,
            )));
        }
    }
    sliced.sync();
    assert!(frames > 9, "not sliced ({frames} frames)");
    let worst = (whole.bodies().iter().zip(sliced.bodies()))
        .map(|(a, b)| (a.pos - b.pos).length())
        .fold(0.0, f64::max);
    assert!(worst < 1e-4, "sliced and whole steps differ by {worst}");
    let ghost = &sliced.bodies()[4_096];
    assert!(ghost.vel.dot(ghost.pos) < 0.0, "the newcomer falls inwards");

    // A heavy newcomer pulls; once removed, it no longer does.
    let probe = sliced.bodies()[4_096].clone();
    let heavy = probe.pos + DVec3::X;
    sliced.frame_budget = None;
    sliced.apply(Edit::Add(Body::new("heavy", 50.0, heavy, DVec3::ZERO)));
    sliced.advance(5);
    sliced.sync();
    let pulled = sliced.bodies()[4_096].vel - probe.vel;
    let expected = 50.0 * 5.0 * s.params.dt;
    assert!(
        (pulled.x / expected - 1.0).abs() < 0.1,
        "{pulled} vs {expected}"
    );
    sliced.apply(Edit::Remove(4_097));
    sliced.sync();
    let before = sliced.bodies()[4_096].vel;
    sliced.advance(5);
    sliced.sync();
    let after = sliced.bodies()[4_096].vel;
    assert!(
        (after - before).length() < 0.02 * expected,
        "removed body still pulls"
    );
}

/// The chaos view: copies of a stable orbit stay close, copies of a chaotic one diverge
/// exponentially, and restarting from an edit works.
#[test]
fn chaos_view_tells_chaotic_from_regular() {
    use gravity_engine::sim::ChaosOptions;
    let Some((device, queue)) = gpu() else { return };
    let options = ChaosOptions {
        copies: 32,
        amplitude: 1e-9,
        ..Default::default()
    };
    let run = |preset: Preset, until: f64| {
        let s = preset.build(0, 0);
        let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Cpu);
        sim.set_chaos(Some(options));
        while sim.time() < until {
            sim.advance_for(u32::MAX, 0.05);
        }
        sim
    };
    let regular = run(Preset::FigureEight, 40.0);
    let chaotic = run(Preset::Pythagorean, 40.0);
    let growth = |sim: &Simulation| {
        let h = &sim.ensemble().unwrap().history;
        (h[0].median, h.last().unwrap().median)
    };
    let ((r0, r1), (c0, c1)) = (growth(&regular), growth(&chaotic));
    eprintln!(
        "figure-eight {r0:.1e} → {r1:.1e}; pythagorean {c0:.1e} → {c1:.1e}, λ = {:?}",
        chaotic.ensemble().unwrap().lyapunov()
    );
    // Same steps, so only the perturbation shows: the first distance is the one put in.
    assert!((1e-10..1e-9).contains(&r0) && (1e-10..1e-9).contains(&c0));
    assert!(r1 < 1e-6, "copies of a stable orbit drifted to {r1}");
    assert!(c1 > 1e3 * r1, "copies of a chaotic system stayed at {c1}");
    assert!(chaotic.ensemble().unwrap().lyapunov().unwrap() > 0.1);
    assert!(regular.ensemble().unwrap().lyapunov().is_none());

    let mut sim = chaotic;
    sim.apply(Edit::Kick(0, DVec3::X));
    assert!(sim.ensemble().unwrap().history.is_empty(), "not restarted");
    assert_eq!(sim.scene().1, 33 * 3);
    sim.set_backend(BackendKind::Gpu);
    assert!(sim.ensemble().is_none());
}

/// A steeply inclined companion trades the planet's inclination for eccentricity
/// (quadrupole theory for a massless planet: e_max = sqrt(1 − 5/3 cos² i)).
#[test]
fn kozai_lidov_cycle_reaches_the_predicted_eccentricity() {
    use gravity_engine::sim::kepler::osculating;
    let peak = |inclination: f64| {
        let s = Preset::KozaiLidov.build_with(0, 0, inclination);
        let mut e = CpuEngine::new(&s.bodies);
        let mu = s.bodies[0].mass + s.bodies[1].mass;
        let (mut t, mut best, mut when) = (0.0, 0.0f64, 0.0);
        while t < 6000.0 {
            t += e.advance(&s.params, 200, f64::INFINITY, f64::INFINITY).1;
            let o = osculating(e.pos[1] - e.pos[0], e.vel[1] - e.vel[0], mu).unwrap();
            if o.e > best {
                (best, when) = (o.e, t);
            }
        }
        eprintln!("i = {inclination}°: highest e at t = {when:.0}");
        best
    };
    let (steep, shallow) = (peak(75.0), peak(20.0));
    let theory = (1.0 - 5.0 / 3.0 * 75f64.to_radians().cos().powi(2)).sqrt();
    eprintln!("e_max: 75° {steep:.3} (theory {theory:.3}), 20° {shallow:.3}");
    assert!((steep - theory).abs() < 0.05);
    assert!(shallow < 0.15);
}

/// Most asteroids that start near L4 and L5 are still there after 500 years.
#[test]
fn trojans_stay_near_the_lagrange_points() {
    let s = Preset::Trojans.build(500, 3);
    let mut e = CpuEngine::new(&s.bodies);
    let steps = (500.0 / s.params.dt) as u32;
    e.step(&s.params, steps);
    let angle = |i: usize| {
        let d = e.pos[i] - e.pos[0];
        d.y.atan2(d.x)
    };
    let (mut kept, mut total) = (0, 0);
    for (i, b) in s.bodies.iter().enumerate() {
        let side = match b.name.split(' ').next() {
            Some("Greek") => 1.0,
            Some("Trojan") => -1.0,
            _ => continue,
        };
        let lead = side * (angle(i) - angle(1));
        let lead = lead.rem_euclid(std::f64::consts::TAU).to_degrees();
        total += 1;
        kept += usize::from((15.0..175.0).contains(&lead));
    }
    eprintln!("{kept} of {total} still in their camp");
    assert!(kept * 10 > total * 9);
}

/// The galaxy starts close to equilibrium: neither the disk nor the halo collapses or flies apart.
/// Sizes are taken about each component's own centre, which wanders a little. With far fewer
/// bodies, the heavy halo particles visibly heat the bulge.
#[test]
fn halo_galaxy_starts_in_equilibrium() {
    let Some((device, queue)) = gpu() else { return };
    let s = Preset::HaloGalaxy.build(60_000, 1);
    let median = |bodies: &[Body], kind: &str| {
        let of_kind = || bodies.iter().filter(|b| b.name.starts_with(kind));
        let centre = of_kind().map(|b| b.pos).sum::<DVec3>() / of_kind().count() as f64;
        let mut r: Vec<f64> = of_kind().map(|b| (b.pos - centre).length()).collect();
        r.sort_by(f64::total_cmp);
        r[r.len() / 2]
    };
    let before = ["star", "bulge", "dark"].map(|k| median(&s.bodies, k));
    let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Gpu);
    while sim.time() < 5.0 {
        sim.advance_for(8, f64::INFINITY);
        device
            .poll(eframe::wgpu::PollType::wait_indefinitely())
            .unwrap();
    }
    sim.sync();
    let after = ["star", "bulge", "dark"].map(|k| median(sim.bodies(), k));
    eprintln!("median radii (disk, bulge, halo): {before:.3?} → {after:.3?}");
    for (a, b) in before.iter().zip(after) {
        assert!((b / a - 1.0).abs() < 0.15, "{a} → {b}");
    }
}

/// Share of each galaxy's stars within 1.2 (the disks start with radius 1) of their own core.
fn stars_kept(bodies: &[Body]) -> Vec<f64> {
    (bodies.iter().filter(|b| b.name.ends_with("core")))
        .map(|core| {
            let stars = format!("{} star", &core.name[..1]);
            let mine = || bodies.iter().filter(|b| b.name.starts_with(&stars));
            let near = mine().filter(|b| (b.pos - core.pos).length() < 1.2);
            near.count() as f64 / mine().count() as f64
        })
        .collect()
}

fn run_galaxies(preset: Preset, until: f64) -> Option<(Vec<f64>, f64)> {
    let (device, queue) = gpu()?;
    let s = preset.build(3_000, 1);
    let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Gpu);
    sim.advance(0);
    sim.sync();
    while sim.time() < until {
        sim.advance(100);
        sim.sync();
    }
    let kept = stars_kept(sim.bodies());
    let drift = sim.diagnostics().latest().unwrap().de_rel;
    eprintln!("{preset:?}: kept {kept:.2?}, ΔE/E = {drift:.1e}");
    Some((kept, drift))
}

/// Both galaxies survive the flyby; the bound collision strips them.
#[test]
fn galaxy_flyby_keeps_the_disks_together() {
    let Some((flyby, _)) = run_galaxies(Preset::GalaxyFlyby, 10.0) else {
        return;
    };
    let (collision, _) = run_galaxies(Preset::GalaxyCollision, 10.0).unwrap();
    assert!(flyby.iter().all(|&k| k > 0.75), "{flyby:?}");
    assert!(collision.iter().all(|&k| k < 0.6), "{collision:?}");
}

/// The three heavy cores pass each other closely without the step losing track of them.
#[test]
fn galaxy_trio_conserves_energy() {
    if let Some((_, drift)) = run_galaxies(Preset::GalaxyTrio, 16.0) {
        assert!(drift.abs() < 1e-3, "energy drift {drift}");
    }
}

/// All three galaxies collide, at the same time: none is left out to be stripped from afar.
#[test]
fn galaxy_trio_meets_at_the_centre() {
    let Some((device, queue)) = gpu() else { return };
    let s = Preset::GalaxyTrio.build(3_000, 1);
    let mut sim = Simulation::new(&device, &queue, s.bodies, s.params, BackendKind::Gpu);
    sim.advance(0);
    sim.sync();
    let mut widest = f64::MAX;
    while sim.time() < 7.0 {
        sim.advance(25);
        sim.sync();
        let cores: Vec<DVec3> = (sim.bodies().iter())
            .filter(|b| b.name.ends_with("core"))
            .map(|b| b.pos)
            .collect();
        let side = |i: usize, j: usize| (cores[i] - cores[j]).length();
        widest = widest.min(side(0, 1).max(side(1, 2)).max(side(2, 0)));
    }
    eprintln!("all three cores within {widest:.2} of each other");
    assert!(widest < 0.8, "{widest}");
}

/// Sparse stars around a dense crowd: groups of neighbours span the whole crowd, and would need
/// far longer interaction lists than there is room for. Their forces must stay right even so.
#[test]
fn barnes_hut_handles_spread_out_groups() {
    let Some((device, queue)) = gpu() else { return };
    let mut s = Preset::GalaxyTrio.build(120_000, 1);
    let mut rng = Rng::new(5);
    // The three disks on top of each other, heavy cores included, with a few stars far out.
    for (i, b) in s.bodies.iter_mut().enumerate() {
        let centre = b.pos.normalize_or_zero() * 2.2;
        b.pos = (b.pos - centre) * 0.5 + rng.unit_vector() * 0.3;
        if i % 1_500 == 7 {
            b.pos = rng.unit_vector() * rng.range(0.9, 1.5);
        }
    }
    let (exact, _) = gpu_forces(&device, &queue, &s, Solver::Direct, 0.6);
    let (tree, _) = gpu_forces(&device, &queue, &s, Solver::BarnesHut, 0.6);
    let mut err: Vec<f64> = (tree.iter().zip(&exact))
        .map(|(a, b)| (*a - *b).length() / b.length())
        .collect();
    err.sort_by(f64::total_cmp);
    let (p99, worst) = (err[err.len() * 99 / 100], err[err.len() - 1]);
    eprintln!("spread-out groups: 99 % {p99:.1e}, worst {worst:.1e}");
    assert!(
        p99 < 1.5e-2 && worst < 1e-2,
        "99 % {p99:.1e}, worst {worst:.1e}"
    );
}
