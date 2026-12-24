/// Time integrator.
///
/// | name       | order | symplectic | force evals / step | backends  |
/// |------------|-------|------------|--------------------|-----------|
/// | `Euler`    | 1     | yes        | 1                  | CPU       |
/// | `Leapfrog` | 2     | yes        | 1 (cached)         | CPU, GPU  |
/// | `Yoshida4` | 4     | yes        | 3                  | CPU, GPU  |
/// | `Rk4`      | 4     | no         | 4                  | CPU       |
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Integrator {
    Euler,
    Leapfrog,
    Yoshida4,
    Rk4,
}

impl Integrator {
    pub const ALL: [Integrator; 4] = [Self::Euler, Self::Leapfrog, Self::Yoshida4, Self::Rk4];

    pub fn label(self) -> &'static str {
        match self {
            Self::Euler => "Symplectic Euler (1st)",
            Self::Leapfrog => "Leapfrog KDK (2nd)",
            Self::Yoshida4 => "Yoshida (4th)",
            Self::Rk4 => "Runge–Kutta (4th)",
        }
    }

    pub fn gpu_supported(self) -> bool {
        matches!(self, Self::Leapfrog | Self::Yoshida4)
    }

    /// Force evaluations per step (each one is N² pair interactions).
    pub fn force_evals(self) -> u32 {
        match self {
            Self::Euler | Self::Leapfrog => 1,
            Self::Yoshida4 => 3,
            Self::Rk4 => 4,
        }
    }

    /// Closest integrator the GPU backend supports.
    pub fn for_gpu(self) -> Self {
        match self {
            Self::Euler | Self::Leapfrog => Self::Leapfrog,
            Self::Yoshida4 | Self::Rk4 => Self::Yoshida4,
        }
    }
}

const CBRT2: f64 = 1.259_921_049_894_873_2;
/// Yoshida (1990) 4th-order composition weights: w1, w0, w1 leapfrog sub-steps.
pub const YOSHIDA_W1: f64 = 1.0 / (2.0 - CBRT2);
pub const YOSHIDA_W0: f64 = -CBRT2 / (2.0 - CBRT2);

/// Live-tunable simulation parameters, in the scenario's own units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimParams {
    /// Time step (negative integrates backwards). With an adaptive step, the largest step.
    pub dt: f64,
    /// Gravitational constant.
    pub g: f64,
    /// Plummer softening length ε.
    pub softening: f64,
    pub integrator: Integrator,
    /// Adaptive time step (CPU backend): each step is `η · min τᵢⱼ`, where τᵢⱼ is the shorter
    /// of a pair's free-fall time √(r³ / G(mᵢ+mⱼ)) and crossing time r / |vᵢ−vⱼ|, capped
    /// at `dt`. Close encounters are resolved with small steps and calm phases move with large
    /// ones. `None`: fixed step.
    pub adaptive_eta: Option<f64>,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            dt: 1e-3,
            g: 1.0,
            softening: 0.0,
            integrator: Integrator::Leapfrog,
            adaptive_eta: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    /// f64 direct summation on the CPU (rayon). Precise; best for small N.
    Cpu,
    /// f32 tiled direct summation in compute shaders. Best for large N.
    Gpu,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU · f64",
            Self::Gpu => "GPU · f32",
        }
    }
}
