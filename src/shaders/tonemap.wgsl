// Tonemapping: HDR scene → gamma-encoded RGBA8 texture that egui displays.

struct Tone {
    exposure: f32,
    _a: f32,
    _b: f32,
    _c: f32,
}

@group(0) @binding(0) var<uniform> T: Tone;
@group(0) @binding(1) var hdr: texture_2d<f32>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_tonemap(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(hdr, vec2<i32>(frag.xy), 0).rgb * T.exposure;
    // Exponential tone curve: linear for faint light, soft roll-off for dense cores.
    let mapped = vec3<f32>(1.0) - exp(-c);
    let background = vec3<f32>(0.0035, 0.0045, 0.011);
    // egui samples user textures as gamma-encoded.
    return vec4<f32>(srgb_encode(clamp(mapped + background, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0);
}
