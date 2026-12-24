// Sorts the bodies along a Hilbert curve, so that consecutive bodies are close in space.
//
// 48-bit keys (16 bits per axis) are sorted with a stable radix sort, 4 bits at a time: six
// passes on the low 24 bits, then six on the high 24 bits. Each pass counts the digits of
// every 256-key block (`count_digits`), turns the counts into output offsets with a
// three-level prefix sum (`reduce`, `scan`), then moves the keys (`scatter`).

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

@group(0) @binding(0) var<uniform> T: Tree;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> keys_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> vals_in: array<u32>;
@group(0) @binding(6) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(7) var<storage, read_write> hist: array<u32>;
@group(0) @binding(8) var<storage, read_write> high: array<u32>; // high key bits, by body

const WG: u32 = 256u;

/// Spread the low 8 bits so that two zero bits separate each of them.
fn spread(v: u32) -> u32 {
    var x = v & 0xffu;
    x = (x | (x << 8u)) & 0x0000f00fu;
    x = (x | (x << 4u)) & 0x000c30c3u;
    x = (x | (x << 2u)) & 0x00249249u;
    return x;
}

/// Hilbert index of a 16-bit-per-axis cell, still split by axis (Skilling 2004).
fn hilbert(cell: vec3<u32>) -> vec3<u32> {
    var x = array<u32, 3>(cell.x, cell.y, cell.z);
    for (var q = 0x8000u; q > 1u; q >>= 1u) {
        let p = q - 1u;
        for (var i = 0u; i < 3u; i++) {
            if (x[i] & q) != 0u {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
    }
    x[1] ^= x[0];
    x[2] ^= x[1];
    var t = 0u;
    for (var q = 0x8000u; q > 1u; q >>= 1u) {
        if (x[2] & q) != 0u {
            t ^= q - 1u;
        }
    }
    return vec3<u32>(x[0] ^ t, x[1] ^ t, x[2] ^ t);
}

@compute @workgroup_size(256)
fn make_keys(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= T.n {
        return;
    }
    vals_in[i] = i;
    if vel[i].w == 0.0 { // removed bodies go last
        keys_in[i] = 0xffffffu;
        high[i] = 0xffffffu;
        return;
    }
    // Undistorted out to 8× the typical size, which keeps the tree's cells compact. Beyond,
    // the rest of space is squashed into the margin, so that escapers don't cost resolution.
    let d = (pos[i].xyz - T.centre) / (8.0 * T.scale);
    let far = sign(d) * (1.0 - 0.1 / max(abs(d), vec3<f32>(1.0)));
    let u = 0.5 + 0.5 * select(far, 0.9 * d, abs(d) < vec3<f32>(1.0));
    let h = hilbert(vec3<u32>(clamp(u, vec3(0.0), vec3(1.0)) * 65535.0));
    keys_in[i] = (spread(h.x) << 2u) | (spread(h.y) << 1u) | spread(h.z);
    high[i] = (spread(h.x >> 8u) << 2u) | (spread(h.y >> 8u) << 1u) | spread(h.z >> 8u);
}

/// Between the two halves of the sort: switch to the high bits, in the current order.
@compute @workgroup_size(256)
fn load_high(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x < T.n {
        keys_in[gid.x] = high[vals_in[gid.x]];
    }
}

// The block's digits, eight per word.
var<workgroup> digits: array<atomic<u32>, 32>;

/// How many digits equal `d` among the first `count` (0..8) of a word.
fn matches(word: u32, d: u32, count: u32) -> u32 {
    let x = word ^ (d * 0x11111111u);
    let differs = x | (x >> 1u) | (x >> 2u) | (x >> 3u);
    let within = select((1u << (4u * count)) - 1u, 0xffffffffu, count >= 8u);
    return countOneBits(~differs & 0x11111111u & within);
}

/// How many digits equal `d` among the first `count` of the block.
fn rank(d: u32, count: u32) -> u32 {
    var c = 0u;
    let words = count >> 3u;
    for (var w = 0u; w < words; w++) {
        c += matches(atomicLoad(&digits[w]), d, 8u);
    }
    if (count & 7u) != 0u {
        c += matches(atomicLoad(&digits[words]), d, count & 7u);
    }
    return c;
}

@compute @workgroup_size(256)
fn count_digits(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let base = wid.x * WG;
    let i = base + li;
    if i < T.n {
        let d = (keys_in[i] >> T.shift) & 15u;
        atomicOr(&digits[li >> 3u], d << (4u * (li & 7u)));
    }
    workgroupBarrier();
    if li < 16u {
        let blocks = (T.n + WG - 1u) / WG;
        hist[li * blocks + wid.x] = rank(li, min(WG, T.n - base));
    }
}

@compute @workgroup_size(256)
fn scatter(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let i = wid.x * WG + li;
    var key = 0u;
    var d = 0u;
    if i < T.n {
        key = keys_in[i];
        d = (key >> T.shift) & 15u;
        atomicOr(&digits[li >> 3u], d << (4u * (li & 7u)));
    }
    workgroupBarrier();
    if i < T.n {
        let blocks = (T.n + WG - 1u) / WG;
        let at = hist[d * blocks + wid.x] + rank(d, li);
        keys_out[at] = key;
        vals_out[at] = vals_in[i];
    }
}

var<workgroup> total: atomic<u32>;
var<workgroup> items: array<u32, 256>;

/// Sum each run of 256 counts into the level above.
@compute @workgroup_size(256)
fn reduce(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let i = wid.x * WG + li;
    if i < T.count {
        atomicAdd(&total, hist[T.src + i]);
    }
    workgroupBarrier();
    if li == 0u {
        hist[T.dst + wid.x] = atomicLoad(&total);
    }
}

/// Exclusive prefix sum of each run of 256 counts, starting from the level above (`dst`,
/// already summed; 0xffffffff at the top level).
@compute @workgroup_size(256)
fn scan(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let i = wid.x * WG + li;
    if i < T.count {
        items[li] = hist[T.src + i];
    }
    workgroupBarrier();
    if i < T.count {
        var sum = 0u;
        if T.dst != 0xffffffffu {
            sum = hist[T.dst + wid.x];
        }
        for (var j = 0u; j < li; j++) {
            sum += items[j];
        }
        hist[T.src + i] = sum;
    }
}
