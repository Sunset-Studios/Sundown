#include "common.wgsl"

@group(1) @binding(0) var diffuse_texture: texture_2d<f32>;
@group(1) @binding(1) var sharp_texture: texture_2d<f32>;
@group(1) @binding(2) var<storage, read> tiles: array<u32>;
@group(1) @binding(3) var result: texture_storage_2d<rgba16float, write>;

// Symmetric separable diffusion profile. Dense central samples preserve pore detail;
// a longer red tail carries warmth into shadow. The center has unit weight.
const profile = array<vec4<f32>, 6>(
    vec4<f32>(0.80, 0.66, 0.55, 0.050),
    vec4<f32>(0.59, 0.32, 0.20, 0.120),
    vec4<f32>(0.46, 0.13, 0.06, 0.235),
    vec4<f32>(0.32, 0.05, 0.02, 0.415),
    vec4<f32>(0.18, 0.015, 0.005, 0.670),
    vec4<f32>(0.07, 0.004, 0.001, 1.000)
);

// Four strips per 32x32 tile. Each strip fits the entire kernel, including
// both 32-pixel halos, in 12 KiB of full-precision workgroup memory.
var<workgroup> samples: array<vec4<f32>, 768>;

#if VERTICAL
const stride = 8;
#else
const stride = 1;
#endif

struct Diffusion {
    sum: vec3<f32>,
    weights: vec3<f32>,
    offset: i32,
    pair: vec4<f32>,
};

fn load_pixel(pixel: vec2<i32>, size: vec2<u32>) -> vec4<f32> {
    let pos = clamp(pixel, vec2<i32>(0), vec2<i32>(size) - 1);
#if VERTICAL
    let counts = (size + 31u) / 32u;
    let neighbor = vec2<u32>(pos) / 32u;
    let valid = tiles[1u + counts.x * counts.y + neighbor.y * counts.x + neighbor.x];
    return select(vec4<f32>(0.0, 0.0, 0.0, 1.0), textureLoad(diffuse_texture, pos, 0), valid != 0u);
#else
    return textureLoad(diffuse_texture, pos, 0);
#endif
}

// Non-scattering pixels have alpha +1. Their distance is always at least
// one radius (maximum world radius is 1), so smoothstep rejects them too.
fn pair_sum(a: vec4<f32>, b: vec4<f32>, depth: f32, inv_radius: f32) -> vec4<f32> {
    let depths = -vec2<f32>(a.a, b.a);
    let distance = abs(depths - depth) * inv_radius;
    let mask = 1.0 - smoothstep(vec2<f32>(0.15), vec2<f32>(1.0), distance);
    return vec4<f32>(a.rgb * mask.x + b.rgb * mask.y, mask.x + mask.y);
}

// Offsets increase monotonically. Reuse duplicate pairs (including the
// center) without merging weights or changing accumulation order.
fn accumulate(state: ptr<function, Diffusion>, index: i32, offset: i32, tap: vec3<f32>, depth: f32, inv_radius: f32) {
    if offset != state.offset {
        state.pair = pair_sum(samples[index - offset * stride], samples[index + offset * stride], depth, inv_radius);
        state.offset = offset;
    }
    state.sum = state.sum + tap * state.pair.rgb;
    state.weights = state.weights + tap * state.pair.w;
}

fn diffuse(index: i32, center: vec4<f32>, inv_radius: f32, pixels: f32) -> vec3<f32> {
    var state = Diffusion(center.rgb, vec3<f32>(1.0), 0, vec4<f32>(center.rgb + center.rgb, 2.0));
    accumulate(&state, index, i32(round(pixels * profile[0].w)), profile[0].rgb, -center.a, inv_radius);
    accumulate(&state, index, i32(round(pixels * profile[1].w)), profile[1].rgb, -center.a, inv_radius);
    accumulate(&state, index, i32(round(pixels * profile[2].w)), profile[2].rgb, -center.a, inv_radius);
    accumulate(&state, index, i32(round(pixels * profile[3].w)), profile[3].rgb, -center.a, inv_radius);
    accumulate(&state, index, i32(round(pixels * profile[4].w)), profile[4].rgb, -center.a, inv_radius);
    accumulate(&state, index, i32(round(pixels * profile[5].w)), profile[5].rgb, -center.a, inv_radius);
    return state.sum / state.weights;
}

// Specialize the common capped profile so all six offsets fold to constants.
fn filter_pixel(index: i32, center: vec4<f32>, inv_radius: f32, height: u32) -> vec3<f32> {
    let projection = view_buffer[u32(frame_info.view_index)].projection_matrix;
    let clip_w = select(-center.a, 1.0, abs(projection[3].w) > 0.5);
    let pixels = (0.5 / inv_radius) * f32(height) * abs(projection[1].y) / clip_w;
    if pixels >= 32.0 { return diffuse(index, center, inv_radius, 32.0); }
    if pixels <= 0.5 { return center.rgb; }
    return diffuse(index, center, inv_radius, pixels);
}

#if VERTICAL
@compute @workgroup_size(8, 32)
#else
@compute @workgroup_size(32, 8)
#endif
fn cs(@builtin(local_invocation_id) lane: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let slot = group.x * grid.y + group.y;
    let tile = tiles[1u + slot];
    let origin = vec2<u32>(tile & 65535u, tile >> 16u) * 32u;
    let size = textureDimensions(diffuse_texture);
#if VERTICAL
    let pixel = origin + lane.xy + vec2<u32>(group.z * 8u, 0u);
    let axis = vec2<i32>(0, 1);
    let index = i32(lane.y * 8u + lane.x) + 256;
#else
    let pixel = origin + lane.xy + vec2<u32>(0u, group.z * 8u);
    let axis = vec2<i32>(1, 0);
    let index = i32(lane.y * 96u + lane.x) + 32;
#endif
    let pos = vec2<i32>(pixel);
    let center = textureLoad(diffuse_texture, min(pixel, size - 1u), 0);
    samples[index] = center;
    samples[index - 32 * stride] = load_pixel(pos - axis * 32, size);
    samples[index + 32 * stride] = load_pixel(pos + axis * 32, size);
    workgroupBarrier();
    if any(pixel >= size) || slot >= tiles[0] { return; }
    if center.a >= 0.0 {
#if VERTICAL
        return;
#else
        textureStore(result, pixel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
#endif
    }
    let sharp = textureLoad(sharp_texture, pixel, 0);
    let value = filter_pixel(index, center, sharp.a, size.y);
#if VERTICAL
    textureStore(result, pixel, vec4<f32>(sharp.rgb + value, 1.0));
#else
    textureStore(result, pixel, vec4<f32>(value, center.a));
#endif
}
