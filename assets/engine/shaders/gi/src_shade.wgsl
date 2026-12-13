#include "common.wgsl"
#include "gi/gi_common.wgsl"
#include "visibility/visibility_position_correction.wgsl"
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

// Validate the four history taps independently so a bilinear footprint cannot cross a silhouette.
fn src_stabilize(uv: vec2<f32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>, current: vec3<f32>, valid: bool) -> vec3<f32> {
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return current;
    }
    let texel = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(texel));
    let f = fract(texel);
    let view = u32(frame_info.view_index);
    let tolerance = max(0.01, 0.002 * distance(position, view_buffer[view].view_position.xyz));
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    for (var i = 0; i < 4; i++) {
        let offset = vec2<i32>(i & 1, i >> 1);
        let coord = base + offset;
        if any(vec2<u32>(coord) >= size) {
            continue;
        }
        let depth = textureLoad(prev_depth_texture, coord, 0).r;
        let prev_normal = textureLoad(prev_normal_texture, coord, 0);
        if depth >= 1.0 || prev_normal.w <= 0.0 || dot(prev_normal.xyz, normal) < 0.94 {
            continue;
        }
        let delta = reconstruct_prev_world_position(coord_to_uv(coord, size), depth, view) - position;
        if abs(dot(delta, normal)) > tolerance || length(delta) > 12.0 * tolerance {
            continue;
        }
        let history = textureLoad(history_texture, coord, 0);
        let weights = select(vec2<f32>(1.0) - f, f, offset != vec2<i32>(0));
        let w = weights.x * weights.y * history.w;
        sum   += history.rgb * w;
        weight   += w;
    }
    if weight < 0.25 {
        return current;
    }
    let history = sum / weight;
    if !valid {
        return history;
    }
    let difference = length(current - history) / (0.02 + length(current + history));
    return mix(history, current, mix(0.10, 1.0, smoothstep(0.55, 0.98, difference)));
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
                let front = max(0.05, saturate(dot(probe_pos - position, normal) / (ds0 * 1.2) + 0.6));
                let w = trilinear * front * front;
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

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    if any(gid.xy >= size) {
        return;
    }
    let pixel = vec2<i32>(gid.xy);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal_data = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
        textureStore(diffuse_output, pixel, vec4<f32>(0.0));
        return;
    }

    let normal = safe_normalize(normal_data.xyz);
    let geom_normal = src_geometric_normal(pixel, size, normal, depth, depth_texture);
    let uv = coord_to_uv(pixel, size);
    let motion = textureLoad(motion_texture, pixel, 0);
    let position = visibility_reconstruct_corrected_position(uv, depth, motion.z, u32(frame_info.view_index));
    let oct_local = vec2<f32>(1.0) + encode_octahedral_normalized(normal) * 6.0;
    let lod = src_select_lod(position);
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
    let stabilized = src_stabilize(prev_uv, size, position, normal, diffuse, valid);
    textureStore(diffuse_output, pixel, vec4<f32>(stabilized, f32(valid)));
}
