// Trail recording: appends every traced body's position to its ring buffer.

struct Record {
    head: u32,
    len: u32,
    bodies: u32,
    reference: i32, // body the trail is stored relative to, or -1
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
    trails[b * R.len + R.head] = vec4<f32>(p, select(0.0, 1.0, vel[b].w != 0.0));
}

