#include "common.wgsl"
#include "gi/gi_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var depth_texture: texture_2d<f32>;
@group(1) @binding(1) var normal_texture: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var smra_texture: texture_2d<f32>;
@group(1) @binding(4) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(5) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(6) var irradiance_atlas: texture_2d<f32>;
@group(1) @binding(7) var diffuse_output: texture_storage_2d<rgba16float, write>;
@group(1) @binding(8) var history_texture: texture_2d<f32>;
@group(1) @binding(9) var prev_depth_texture: texture_2d<f32>;
@group(1) @binding(10) var prev_normal_texture: texture_2d<f32>;

// Share the already reconstructed receivers instead of rereading the G-buffer in a full-screen pass.
var<workgroup> tile_diffuse: array<vec4<f32>, 64>;
var<workgroup> tile_surface: array<vec4<f32>, 64>;
var<workgroup> tile_normal: array<vec3<f32>, 64>;

// Validate the four history taps independently so a bilinear footprint cannot cross a silhouette.
fn src_stabilize(
    uv: vec2<f32>,
    size: vec2<u32>,
    motion_pixels: vec2<f32>,
    position: vec3<f32>,
    normal: vec3<f32>,
    geom_normal: vec3<f32>,
    current: vec3<f32>,
    valid: bool,
) -> vec4<f32> {
    let fresh = vec4<f32>(current, f32(valid));
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return fresh;
    }
    let texel = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(texel));
    let f = fract(texel);
    let view = u32(frame_info.view_index);
    let relative = position - view_buffer[view].view_position.xyz;
    let tolerance = max(0.01, 0.002 * length(relative));
    var tangent_limit = 4.0 * tolerance;
    if abs(view_buffer[view].projection_matrix[3][3]) < 0.5 {
        let footprint = src_pixel_footprint(relative, geom_normal);
        tangent_limit = max(tangent_limit, 1.5 * footprint.x / footprint.y);
    }
    var sum = vec4<f32>(0.0);
    var weight = 0.0;
    for (var i = 0; i < 4; i++) {
        let offset = vec2<i32>(i & 1, i >> 1);
        let weights = select(vec2<f32>(1.0) - f, f, offset != vec2<i32>(0));
        let tap_weight = weights.x * weights.y;
        let coord = base + offset;
        if tap_weight <= 0.0 || any(vec2<u32>(coord) >= size) {
            continue;
        }
        let depth = textureLoad(prev_depth_texture, coord, 0).r;
        let prev_normal = textureLoad(prev_normal_texture, coord, 0);
        if depth >= 1.0 || prev_normal.w <= 0.0 || dot(prev_normal.xyz, normal) < 0.94 {
            continue;
        }
        let delta = reconstruct_prev_world_position(coord_to_uv(coord, size), depth, view) - position;
        if abs(dot(delta, geom_normal)) > tolerance || dot(delta, delta) > tangent_limit * tangent_limit {
            continue;
        }
        let history = textureLoad(history_texture, coord, 0);
        let w = select(0.0, tap_weight, history.w > 0.0);
        sum = sum + history * w;
        weight = weight + w;
    }
    if weight < 0.6 {
        return fresh;
    }
    let history = sum / weight;
    if !valid {
        return vec4<f32>(history.rgb, 0.0);
    }
    let speed = smoothstep(1.5, 8.0, length(motion_pixels));
    let difference = length(current - history.rgb) / (0.05 + length(current + history.rgb));
    let disagreement = smoothstep(0.45, 0.95, difference);
    let coverage = smoothstep(0.6, 0.98, weight);
    let agreement = 1.0 - smoothstep(0.22, 0.45, difference);
    let motion_penalty = speed * (1.0 - 0.85 * agreement * coverage);
    let budget = mix(15.0, 4.0, motion_penalty) * (1.0 - disagreement * mix(0.8, 1.0, speed));
    let count = 1.0 + min(history.w, budget) * coverage;
    return vec4<f32>(mix(history.rgb, current, 1.0 / count), count);
}

fn src_lookup_c0(grid: vec3<i32>, lod: u32) -> u32 {
    let kh = src_probe_key_hash(grid, lod);
    let mask = SRC_HASH_SIZE_0 - 1u;
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let entry = hashmaps[SRC_HASH_OFFSET_0 + ((kh.x + probe) & mask)];
        if entry.tag == 0u {
            return INVALID_IDX;
        }
        if entry.tag == kh.y && entry.probe_index != 0u {
            let local_idx = entry.probe_index - 1u;
            let p = SRC_PROBE_OFFSET_0 + local_idx;
            if all(probes[p].grid == grid) && probes[p].lod == lod {
                return local_idx;
            }
        }
    }
    return INVALID_IDX;
}

fn src_sample_lod(position: vec3<f32>, normal: vec3<f32>, oct_local: vec2<f32>, lod: u32) -> vec4<f32> {
    let ds0 = src_spacing(0u, lod);
    let u = position / ds0 - 0.5;
    let base = vec3<i32>(floor(u));
    let f = u - vec3<f32>(base);

    var sum = vec3<f32>(0.0);
    var total_w = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let corner = base + vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
        let pid = src_lookup_c0(corner, lod);
        if pid != INVALID_IDX {
            let tile_x = f32(pid % SRC_ATLAS_COLS);
            let tile_y = f32(pid / SRC_ATLAS_COLS);
            let uv = vec2<f32>(tile_x * 8.0 + oct_local.x, tile_y * 8.0 + oct_local.y) / vec2<f32>(SRC_ATLAS_WIDTH, SRC_ATLAS_HEIGHT);
            let s = textureSampleLevel(irradiance_atlas, clamped_sampler, uv, 0.0);
            if s.w > 1e-4 {
                let wx = select(1.0 - f.x, f.x, (k & 1u) != 0u);
                let wy = select(1.0 - f.y, f.y, (k & 2u) != 0u);
                let wz = select(1.0 - f.z, f.z, (k & 4u) != 0u);
                let trilinear = wx * wy * wz;
                let probe_pos = ds0 * (vec3<f32>(corner) + 0.5);
                let plane_distance = abs(dot(probe_pos - position, normal)) / ds0;
                let w = trilinear * (1.0 - smoothstep(0.35, 0.9, plane_distance));
                sum = sum + s.rgb * w;
                total_w = total_w + w * s.w;
            }
        }
    }
    if total_w > 1e-6 {
        return vec4<f32>(sum / total_w, 1.0);
    }
    return vec4<f32>(0.0);
}

fn src_resolve(pixel: vec2<i32>, size: vec2<u32>, lane: u32) -> vec4<f32> {
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal_data = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
        return vec4<f32>(0.0);
    }

    let normal = safe_normalize(normal_data.xyz);
    let uv = coord_to_uv(pixel, size);
    let motion = textureLoad(motion_texture, pixel, 0);
    let position = visibility_reconstruct_corrected_position(uv, depth, motion.z, u32(frame_info.view_index));
    let receiver = src_receiver(pixel, size, normal, depth, position, depth_texture, motion_texture);
    let geom_normal = receiver.normal;
    let oct_local = vec2<f32>(1.0) + encode_octahedral_normalized(normal) * 6.0;
    let lod = src_select_lod(position, receiver);
    let lo = src_sample_lod(position, geom_normal, oct_local, lod.base);
    var irr = lo.rgb;
    var valid = lo.w > 0.0;
    if lod.blend > 0.0 && lod.base < SRC_MAX_LOD {
        let hi = src_sample_lod(position, geom_normal, oct_local, lod.base + 1u);
        if hi.w > 0.0 && lo.w > 0.0 {
            irr = mix(lo.rgb, hi.rgb, lod.blend);
        } else if hi.w > 0.0 {
            irr = hi.rgb;
            valid = true;
        }
    }
    let metallic = saturate(textureLoad(smra_texture, pixel, 0).b);
    let diffuse = min(irr * (1.0 - metallic), vec3<f32>(65504.0));
    let prev_uv = uv + motion.xy * vec2<f32>(-0.5, 0.5);
    let motion_pixels = (prev_uv - uv) * vec2<f32>(size);
    tile_surface[lane] = vec4<f32>(position, metallic);
    tile_normal[lane] = normal;
    return src_stabilize(prev_uv, size, motion_pixels, position, normal, geom_normal, diffuse, valid);
}

// Keep supported extrema and thin surfaces. Only bound isolated, low-history estimates.
fn src_repair(lane: u32, center: vec4<f32>) -> vec4<f32> {
    let surface = tile_surface[lane];
    let normal = tile_normal[lane];
    let tolerance = max(0.005, 0.002 * distance(surface.xyz, view_buffer[u32(frame_info.view_index)].view_position.xyz));
    let xy = vec2<i32>(i32(lane & 7u), i32(lane >> 3u));
    var lo = vec3<f32>(65504.0);
    var hi = vec3<f32>(0.0);
    var count = 0u;
    for (var i = 0; i < 9; i++) {
        let coord = xy + vec2<i32>(i % 3, i / 3) - 1;
        if i == 4 || any(vec2<u32>(coord) >= vec2<u32>(8u)) {
            continue;
        }
        let index = u32(coord.y * 8 + coord.x);
        let other = tile_diffuse[index];
        let delta = tile_surface[index] - surface;
        if other.w <= 0.0 || abs(delta.w) > 0.01 || dot(normal, tile_normal[index]) < 0.85 {
            continue;
        }
        if abs(dot(normal, delta.xyz)) > tolerance || dot(delta.xyz, delta.xyz) > 64.0 * tolerance * tolerance {
            continue;
        }
        lo = min(lo, other.rgb);
        hi = max(hi, other.rgb);
        count++;
    }
    if count < 2u {
        return center;
    }
    let lower = select(lo * 0.9, vec3<f32>(0.0), center.w > 0.0);
    return vec4<f32>(clamp(center.rgb, lower, hi * 1.1), center.w);
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(depth_texture);
    let inside = all(gid.xy < size);
    let pixel = vec2<i32>(gid.xy);
    var value = vec4<f32>(0.0);
    if inside {
        value = src_resolve(pixel, size, lane);
    }
    tile_diffuse[lane] = value;
    workgroupBarrier();
    if inside {
        if value.w < 4.0 && tile_surface[lane].w < 1.0 {
            value = src_repair(lane, value);
        }
        textureStore(diffuse_output, pixel, value);
    }
}
