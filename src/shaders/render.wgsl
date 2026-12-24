// Scene rendering into an HDR target with additive blending (order independent, no depth).
// Body data is pulled straight from the simulation's storage buffers.

struct View {
    view_proj: mat4x4<f32>,
    offset: vec4<f32>,      // camera target relative to the followed body (or world origin)
    viewport: vec2<f32>,    // pixels
    focal_px: f32,          // pixels per unit length at unit distance
    point_px: f32,          // minimum body diameter in pixels
    follow: i32,            // followed body, or -1
    trail_ref: i32,         // body trails are relative to, or -1 (inertial)
    trail_len: u32,
    trail_head: u32,        // ring slot of the newest sample
    trail_bodies: u32,
    selected: i32,
    brightness: f32,
    trail_alpha: f32,
    color_mode: u32,        // 0 = body colour, 1 = speed
    speed_scale: f32,
    exposure: f32,
    grid_spacing: f32,
    grid_alpha: f32,
    count: u32,
    glow: f32,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;    // xyz, mass
@group(0) @binding(2) var<storage, read> vel: array<vec4<f32>>;    // xyz, alive
@group(0) @binding(3) var<storage, read> style: array<vec4<f32>>;  // rgb, radius
@group(0) @binding(4) var<storage, read> trails: array<vec4<f32>>; // xyz, valid

fn camera_origin() -> vec3<f32> {
    var o = V.offset.xyz;
    if V.follow >= 0 {
        o += pos[u32(V.follow)].xyz;
    }
    return o;
}

// Clip-space position that is always discarded (beyond the far plane).
const CULLED = vec4<f32>(0.0, 0.0, 2.0, 1.0);

fn speed_color(speed: f32) -> vec3<f32> {
    let t = clamp(speed / V.speed_scale, 0.0, 1.0);
    let cold = vec3<f32>(0.25, 0.4, 1.0);
    let mid = vec3<f32>(0.9, 0.9, 1.0);
    let hot = vec3<f32>(1.0, 0.45, 0.15);
    return select(mix(mid, hot, t * 2.0 - 1.0), mix(cold, mid, t * 2.0), t < 0.5);
}

// ---------------------------------------------------------------- bodies
struct BodyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) core: f32,             // disk radius as a fraction of the quad half-size
    @location(3) @interpolate(flat) selected: u32,
}

@vertex
fn vs_body(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BodyOut {
    var out: BodyOut;
    out.clip = CULLED;
    let v = vel[ii];
    if v.w == 0.0 {
        return out;
    }
    let c = V.view_proj * vec4<f32>(pos[ii].xyz - camera_origin(), 1.0);
    if c.w <= 0.0 {
        return out;
    }
    let s = style[ii];
    let selected = i32(ii) == V.selected;
    let core_px = max(s.w * V.focal_px / c.w, 0.5 * V.point_px);
    // Halo around the disk; the selected body gets room for its ring.
    var half_px = core_px * (1.0 + 2.0 * V.glow) + 1.0;
    if selected {
        half_px = max(half_px, core_px * 2.2 + 8.0);
    }
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let corner = quad[vi];
    out.clip = vec4<f32>(c.xy + corner * half_px * 2.0 / V.viewport * c.w, c.z, c.w);
    out.uv = corner;
    out.core = core_px / half_px;
    var color = s.rgb;
    if V.color_mode == 1u {
        color = speed_color(length(v.xyz));
    }
    // Sub-pixel bodies get dimmer instead of vanishing, so dense systems keep their structure.
    out.color = color * V.brightness * min(1.0, core_px);
    out.selected = select(0u, 1u, selected);
    return out;
}

@fragment
fn fs_body(in: BodyOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    let x = r / in.core; // 1 at the disk edge
    let disk = 1.0 - smoothstep(0.8, 1.0, x);
    let d = max(x - 1.0, 0.0);
    let halo = V.glow * 0.3 / (1.0 + 6.0 * d * d) * max(1.0 - r, 0.0);
    var rgb = in.color * (disk + halo);
    if in.selected == 1u {
        let ring_r = in.core * 2.2;
        let ring = 1.0 - smoothstep(0.0, 0.035, abs(r - ring_r));
        rgb += vec3<f32>(0.6, 0.85, 1.0) * ring * 1.5;
    }
    if r > 1.0 {
        discard;
    }
    return vec4<f32>(rgb, 0.0);
}

// ---------------------------------------------------------------- trails
struct LineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
}

@vertex
fn vs_trail(@builtin(vertex_index) vi: u32) -> LineOut {
    var out: LineOut;
    out.clip = CULLED;
    let segs = V.trail_len - 1u;
    let seg = vi / 2u;
    let body = seg / segs;
    let k0 = seg % segs;          // age of the segment's newer end (0 = newest)
    let k = k0 + (vi % 2u);
    let base = body * V.trail_len;
    let newer = trails[base + (V.trail_head + V.trail_len - k0) % V.trail_len];
    let older = trails[base + (V.trail_head + V.trail_len - k0 - 1u) % V.trail_len];
    if newer.w == 0.0 || older.w == 0.0 || vel[body].w == 0.0 {
        return out; // both ends culled: the whole segment disappears
    }
    var p = trails[base + (V.trail_head + V.trail_len - k) % V.trail_len].xyz;
    if V.trail_ref >= 0 {
        p += pos[u32(V.trail_ref)].xyz;
    }
    out.clip = V.view_proj * vec4<f32>(p - camera_origin(), 1.0);
    let fade = 1.0 - f32(k) / f32(V.trail_len);
    out.color = style[body].rgb * V.trail_alpha * fade * fade;
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 0.0);
}

// ---------------------------------------------------------------- grid (z = 0 plane)
const GRID_HALF: u32 = 20u;

@vertex
fn vs_grid(@builtin(vertex_index) vi: u32) -> LineOut {
    let lines = 2u * GRID_HALF + 1u;
    let line = vi / 2u;
    let along = f32(vi % 2u) * 2.0 - 1.0;
    let index = i32(line % lines) - i32(GRID_HALF);
    let o = camera_origin();
    let s = V.grid_spacing;
    let centre = floor(o.xy / s + 0.5) * s;
    let across = f32(index) * s;
    let extent = along * f32(GRID_HALF) * s;
    var w = vec2<f32>(across, extent);
    if line >= lines {
        w = vec2<f32>(extent, across);
    }
    var out: LineOut;
    out.clip = V.view_proj * vec4<f32>(vec3<f32>(centre + w, 0.0) - o, 1.0);
    let major = select(1.0, 2.5, index % 5 == 0);
    out.color = vec3<f32>(0.035, 0.05, 0.1) * V.grid_alpha * major;
    return out;
}
