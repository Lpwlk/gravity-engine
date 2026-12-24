// Trail recording: appends every traced body's position to its ring buffer.

struct Record {
    head: u32,
    len: u32,
    bodies: u32,
    reference: i32, // body the trail is stored relative to, or -1
    corotate: i32,  // trails are stored in axes turning with this body, or -1 …
    about: i32,     // … as it orbits this one
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> R: Record;
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> trails: array<vec4<f32>>;

@compute @workgroup_size(64)
fn record(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if b >= R.bodies {
        return;
    }
    var p = pos[b].xyz;
    if R.reference >= 0 {
        p -= pos[u32(R.reference)].xyz;
    }
    if R.corotate >= 0 {
        let d = pos[u32(R.corotate)].xy - pos[u32(R.about)].xy;
        let u = select(vec2<f32>(1.0, 0.0), normalize(d), dot(d, d) > 0.0);
        p = vec3<f32>(p.x * u.x + p.y * u.y, p.y * u.x - p.x * u.y, p.z);
    }
    trails[b * R.len + R.head] = vec4<f32>(p, select(0.0, 1.0, vel[b].w != 0.0));
}

