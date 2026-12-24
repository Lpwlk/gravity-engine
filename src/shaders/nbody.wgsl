// Direct-summation N-body integration (f32), kick-drift-kick leapfrog.
//
// One leapfrog sub-step is:
//   kick_drift : v += a·kick1 ; x += v·drift          (a = cached acceleration)
//   force_kick : a = F(x)     ; v += a·kick2          (tiled O(N²) force pass)
// Yoshida-4 is three sub-steps with weights w1, w0, w1. The acceleration from the closing
// force pass is reused by the next opening kick, so a step costs one force evaluation.
// The force pass only reads positions, so the host can split it into ranges of source bodies
// [first, end) spread over several frames to bound the work per frame.

struct Params {
    kick1: f32,
    drift: f32,
    kick2: f32,
    g: f32,
    eps2: f32,
    n: u32,
    n_ops: u32,
    first: u32,
    end: u32,
    n_kick: u32,    // bodies [0, n_kick) get the closing kick (the others joined mid-step)
    n_src: u32,     // sources are bodies [0, n_src); the rest are massless
    _pad2: u32,
}

// Live edit, applied in order by `apply_ops` before the next step.
struct Op {
    kind: u32,
    index: u32,
    _a: u32,
    _b: u32,
    value: vec4<f32>,
}

const OP_SET_POS: u32 = 0u;       // xyz
const OP_SET_VEL: u32 = 1u;       // xyz
const OP_KICK: u32 = 2u;          // Δv = xyz
const OP_SET_MASS: u32 = 3u;      // x
const OP_SET_ALIVE: u32 = 4u;     // x (1 or 0)
const OP_WRITE_POS: u32 = 5u;     // whole pos vec4 (xyz, mass)
const OP_WRITE_VEL: u32 = 6u;     // whole vel vec4 (xyz, alive)

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;  // xyz, mass
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;  // xyz, alive
@group(0) @binding(3) var<storage, read_write> acc: array<vec4<f32>>;  // xyz, potential φ
@group(0) @binding(4) var<storage, read> ops: array<Op>;

const WG: u32 = 256u;
var<workgroup> tile: array<vec4<f32>, WG>;

@compute @workgroup_size(256)
fn kick_drift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= P.n {
        return;
    }
    let v = vel[i];
    if v.w == 0.0 {
        return;
    }
    let vn = v.xyz + acc[i].xyz * P.kick1;
    vel[i] = vec4<f32>(vn, v.w);
    let p = pos[i];
    pos[i] = vec4<f32>(p.xyz + vn * P.drift, p.w);
}

// Accumulates the pull of source bodies [first, end) on every body. Partial sums (without
// the factor G) are kept in `acc` between chunks; the chunk that reaches the last source
// applies G and the closing kick. Every chunk covers all target bodies, so even a small chunk
// keeps the whole GPU busy.
@compute @workgroup_size(256)
fn force_kick(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = gid.x;
    let in_range = i < P.n;
    var pi = vec3<f32>(0.0);
    var a = vec3<f32>(0.0);
    var phi = 0.0;
    if in_range {
        pi = pos[i].xyz;
        if P.first > 0u {
            let partial = acc[i];
            a = partial.xyz;
            phi = partial.w;
        }
    }
    // `first` is a multiple of WG, so chunks start on tile boundaries.
    let t_end = (P.end + WG - 1u) / WG;
    for (var t = P.first / WG; t < t_end; t++) {
        // Each invocation stages one source; padding entries have zero mass.
        let j = t * WG + lid.x;
        var pj = vec4<f32>(0.0);
        if j < P.end {
            pj = pos[j];
        }
        tile[lid.x] = pj;
        workgroupBarrier();
        let base = t * WG;
        for (var k = 0u; k < WG; k++) {
            let q = tile[k];
            let d = q.xyz - pi;
            let r2 = dot(d, d) + P.eps2;
            let inv = select(0.0, inverseSqrt(r2), r2 > 0.0 && base + k != i);
            let m_inv = q.w * inv;
            phi -= m_inv;
            a += d * (m_inv * inv * inv);
        }
        workgroupBarrier();
    }
    if !in_range {
        return;
    }
    if P.end < P.n_src {
        acc[i] = vec4<f32>(a, phi);
        return;
    }
    a *= P.g;
    acc[i] = vec4<f32>(a, phi * P.g);
    let v = vel[i];
    if v.w != 0.0 && i < P.n_kick {
        vel[i] = vec4<f32>(v.xyz + a * P.kick2, v.w);
    }
}

// Ops touch few bodies and may target the same body twice, so one invocation applies them
// sequentially. This lets live edits (e.g. a kick) act on the exact current GPU state with no
// read-back.
@compute @workgroup_size(1)
fn apply_ops() {
    for (var k = 0u; k < P.n_ops; k++) {
        let op = ops[k];
        let i = op.index;
        switch op.kind {
            case OP_SET_POS: { pos[i] = vec4<f32>(op.value.xyz, pos[i].w); }
            case OP_SET_VEL: { vel[i] = vec4<f32>(op.value.xyz, vel[i].w); }
            case OP_KICK: { vel[i] = vec4<f32>(vel[i].xyz + op.value.xyz, vel[i].w); }
            case OP_SET_MASS: { pos[i].w = op.value.x; }
            case OP_SET_ALIVE: { vel[i].w = op.value.x; }
            case OP_WRITE_POS: { pos[i] = op.value; }
            case OP_WRITE_VEL: { vel[i] = op.value; }
            default: {}
        }
    }
}
