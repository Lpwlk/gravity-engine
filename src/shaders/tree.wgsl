// Barnes–Hut forces on an implicit tree.
//
// The bodies are sorted along a Hilbert curve (sort.wgsl). Every 8 consecutive bodies form a
// leaf and every 2 consecutive nodes a parent, so the tree needs no pointers: node i of
// a level has children 2i and 2i+1 one level down. Refitting it to moved bodies takes one small
// pass per level.
//
// Forces are computed per group of 64 consecutive bodies. `walk` traverses the tree once per
// group and lists the cells far enough to act as a whole (monopole + quadrupole) and the leaves
// that must be summed body by body; `evaluate` applies the list to all 64 bodies.

// Must match `TreeParams` in tree.rs.
struct Tree {
    n: u32,             // bodies in the tree
    first: u32,         // first body group of this batch
    src: u32,           // prefix sum: input offset in `hist`
    dst: u32,           // prefix sum: offset of the level above
    count: u32,         // prefix sum: input length
    shift: u32,         // radix digit position
    level: u32,         // tree level being built
    top: u32,           // level of the root
    g: f32,
    eps2: f32,
    theta: f32,
    kick2: f32,
    centre: vec3<f32>,  // sorting frame: centre and typical size of the system
    scale: f32,
    levels: array<vec4<u32>, 12>, // two per entry: (offset of the first node, node count)
}

struct Node {
    lo: vec4<f32>,  // bounding box of the massive bodies; w = mass
    hi: vec4<f32>,
    s0: vec4<f32>,  // second moments Σ m x xᵀ about the centre of mass: xx, yy, zz, xy
    s1: vec4<f32>,  // xz, yz
}

@group(0) @binding(0) var<uniform> T: Tree;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;    // xyz, mass
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;    // xyz, alive
@group(0) @binding(3) var<storage, read_write> acc: array<vec4<f32>>;    // xyz, potential
@group(0) @binding(4) var<storage, read_write> order: array<u32>;        // sorted slot → body
@group(0) @binding(5) var<storage, read_write> spos: array<vec4<f32>>;   // sorted; w = mass, or -1 if removed
@group(0) @binding(6) var<storage, read_write> crit: array<vec4<f32>>;   // node centre of mass, opening distance (-1: massless)
@group(0) @binding(7) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(8) var<storage, read_write> lists: array<u32>;        // per group: cell count, leaf count, cells →, … ← leaves

/// (offset of the first node, node count) of a level.
fn level_at(level: u32) -> vec2<u32> {
    let pair = T.levels[level >> 1u];
    return select(pair.zw, pair.xy, (level & 1u) == 0u);
}

const LEAF: u32 = 8u;
const GROUP: u32 = 64u;
const LIST: u32 = 4096u;        // words per group; must match tree.rs
const HUGE: f32 = 3e38;

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= T.n {
        return;
    }
    let b = order[gid.x];
    let p = pos[b];
    spos[gid.x] = vec4<f32>(p.xyz, select(p.w, -1.0, vel[b].w == 0.0));
}

fn store_node(at: u32, com: vec3<f32>, node: Node) {
    nodes[at] = node;
    if node.lo.w <= 0.0 {
        crit[at] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        return;
    }
    // Open a cell closer than its extent/θ. The extent is twice the rms radius of its mass: the
    // side of a uniform cube, but smaller for elongated or centrally concentrated cells, whose
    // expansion converges faster. The limit from the
    // farthest corner matters when one heavy body hides a wide spread of light ones.
    let corner = max(node.hi.xyz - com, com - node.lo.xyz);
    let rms = sqrt((node.s0.x + node.s0.y + node.s0.z) / node.lo.w);
    let limit = length(corner) * max(1.0, 0.8 / T.theta);
    crit[at] = vec4<f32>(com, max(limit, 2.0 * rms / T.theta));
}

@compute @workgroup_size(64)
fn build_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let leaf = gid.x;
    if leaf >= level_at(0u).y {
        return;
    }
    let first = leaf * LEAF;
    let end = min(first + LEAF, T.n);
    let origin = spos[first].xyz; // sums relative to a nearby point keep f32 precision
    var node = Node(vec4(HUGE, HUGE, HUGE, 0.0), vec4(-HUGE, -HUGE, -HUGE, 0.0), vec4(0.0), vec4(0.0));
    var sum = vec3<f32>(0.0);
    for (var k = first; k < end; k++) {
        let p = spos[k];
        if p.w > 0.0 {
            node.lo = vec4<f32>(min(node.lo.xyz, p.xyz), node.lo.w + p.w);
            node.hi = vec4<f32>(max(node.hi.xyz, p.xyz), 0.0);
            sum += p.w * (p.xyz - origin);
        }
    }
    let com = origin + sum / max(node.lo.w, 1e-37);
    for (var k = first; k < end; k++) {
        let p = spos[k];
        if p.w > 0.0 {
            let d = p.xyz - com;
            node.s0 += p.w * vec4<f32>(d * d, d.x * d.y);
            node.s1 += p.w * vec4<f32>(d.x * d.z, d.y * d.z, 0.0, 0.0);
        }
    }
    store_node(leaf, com, node);
}

@compute @workgroup_size(64)
fn build_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    let here = level_at(T.level);
    let below = level_at(T.level - 1u);
    if gid.x >= here.y {
        return;
    }
    let first = below.x + 2u * gid.x;
    let end = min(first + 2u, below.x + below.y);
    var node = Node(vec4(HUGE, HUGE, HUGE, 0.0), vec4(-HUGE, -HUGE, -HUGE, 0.0), vec4(0.0), vec4(0.0));
    var origin = vec3<f32>(0.0);
    var sum = vec3<f32>(0.0);
    for (var k = first; k < end; k++) {
        let m = nodes[k].lo.w;
        if m > 0.0 {
            if node.lo.w == 0.0 {
                origin = crit[k].xyz;
            }
            node.lo = vec4<f32>(min(node.lo.xyz, nodes[k].lo.xyz), node.lo.w + m);
            node.hi = vec4<f32>(max(node.hi.xyz, nodes[k].hi.xyz), 0.0);
            sum += m * (crit[k].xyz - origin);
        }
    }
    let com = origin + sum / max(node.lo.w, 1e-37);
    for (var k = first; k < end; k++) {
        let m = nodes[k].lo.w;
        if m > 0.0 {
            let d = crit[k].xyz - com;
            node.s0 += nodes[k].s0 + m * vec4<f32>(d * d, d.x * d.y);
            node.s1 += nodes[k].s1 + m * vec4<f32>(d.x * d.z, d.y * d.z, 0.0, 0.0);
        }
    }
    store_node(here.x + gid.x, com, node);
}

@compute @workgroup_size(64)
fn walk(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= T.count {
        return;
    }
    let first = (T.first + gid.x) * GROUP;
    let end = min(first + GROUP, T.n);
    var lo = vec3<f32>(HUGE);
    var hi = vec3<f32>(-HUGE);
    for (var k = first; k < end; k++) {
        let p = spos[k];
        if p.w >= 0.0 {
            lo = min(lo, p.xyz);
            hi = max(hi, p.xyz);
        }
    }
    let list = gid.x * LIST;
    var cells = 0u;
    var leaves = 0u;
    if lo.x <= hi.x {
        var level = T.top;
        var i = 0u;
        while i < level_at(level).y {
            let c = crit[level_at(level).x + i];
            var open = false;
            if c.w >= 0.0 {
                let d = max(max(lo - c.xyz, c.xyz - hi), vec3<f32>(0.0));
                // Nearly full list: settle for coarse cells rather than drop anything. The
                // nodes left to visit then number at most a few per level.
                let full = cells + leaves > LIST - 128u;
                if dot(d, d) > c.w * c.w || full {
                    lists[list + 2u + cells] = level_at(level).x + i;
                    cells += 1u;
                } else if level == 0u {
                    lists[list + LIST - 1u - leaves] = i;
                    leaves += 1u;
                } else {
                    open = true;
                }
            }
            if open {
                level -= 1u;
                i *= 2u;
            } else {
                // Next sibling, or the next node after the finished ancestors.
                i += 1u;
                while level < T.top && (i & 1u) == 0u {
                    i >>= 1u;
                    level += 1u;
                }
            }
        }
    }
    lists[list] = cells;
    lists[list + 1u] = leaves;
}

var<workgroup> counts: vec2<u32>;
var<workgroup> tile: array<vec4<f32>, 64>;
var<workgroup> tile_s0: array<vec4<f32>, 64>;
var<workgroup> tile_s1: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn evaluate(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let list = wid.x * LIST;
    if li == 0u {
        counts = vec2<u32>(lists[list], lists[list + 1u]);
    }
    let count = workgroupUniformLoad(&counts);
    let slot = (T.first + wid.x) * GROUP + li;
    var p = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    if slot < T.n {
        p = spos[slot];
    }
    var a = vec3<f32>(0.0);
    var phi = 0.0;

    // Far cells: exact expansion of the softened potential to second order.
    for (var t = 0u; t < count.x; t += 64u) {
        if t + li < count.x {
            let c = lists[list + 2u + t + li];
            tile[li] = vec4<f32>(crit[c].xyz, nodes[c].lo.w);
            tile_s0[li] = nodes[c].s0;
            tile_s1[li] = nodes[c].s1.xy;
        }
        workgroupBarrier();
        let m = min(64u, count.x - t);
        for (var k = 0u; k < m; k++) {
            let q = tile[k];
            let s0 = tile_s0[k];
            let s1 = tile_s1[k];
            let d = q.xyz - p.xyz;
            let inv = inverseSqrt(dot(d, d) + T.eps2);
            let inv2 = inv * inv;
            let inv3 = inv * inv2;
            let sd = vec3<f32>(
                s0.x * d.x + s0.w * d.y + s1.x * d.z,
                s0.w * d.x + s0.y * d.y + s1.y * d.z,
                s1.x * d.x + s1.y * d.y + s0.z * d.z,
            );
            let trace = s0.x + s0.y + s0.z;
            let dsd = dot(d, sd) * inv2;
            phi -= q.w * inv + inv3 * (1.5 * dsd - 0.5 * trace);
            a += inv3 * (d * (q.w + inv2 * (7.5 * dsd - 1.5 * trace)) - 3.0 * inv2 * sd);
        }
        workgroupBarrier();
    }

    // Near leaves: eight at a time, body by body.
    for (var t = 0u; t < count.y; t += 8u) {
        var q = vec4<f32>(0.0);
        let entry = t + li / LEAF;
        if entry < count.y {
            let k = lists[list + LIST - 1u - entry] * LEAF + li % LEAF;
            if k < T.n {
                q = spos[k];
                q.w = max(q.w, 0.0);
            }
        }
        tile[li] = q;
        workgroupBarrier();
        for (var k = 0u; k < 64u; k++) {
            let s = tile[k];
            let d = s.xyz - p.xyz;
            let d2 = dot(d, d);
            let inv = select(0.0, inverseSqrt(d2 + T.eps2), d2 > 0.0); // skips the body itself
            let m_inv = s.w * inv;
            phi -= m_inv;
            a += d * (m_inv * inv * inv);
        }
        workgroupBarrier();
    }

    if p.w < 0.0 {
        return;
    }
    let b = order[slot];
    a *= T.g;
    acc[b] = vec4<f32>(a, phi * T.g);
    let v = vel[b];
    if v.w != 0.0 {
        vel[b] = vec4<f32>(v.xyz + a * T.kick2, v.w);
    }
}
