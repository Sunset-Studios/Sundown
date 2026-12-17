#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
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
@group(1) @binding(11) var<storage, read_write> edge_history: array<vec4<u32>>;
@group(1) @binding(12) var<storage, read> receiver_samples: array<u32>;
@group(1) @binding(13) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(14) var<storage, read> cells: array<SurfaceCacheCell>;

#include "gi/surface_cache_lookup.wgsl"

// Share the already reconstructed receivers instead of rereading the G-buffer in a full-screen pass.
var<workgroup> tile_diffuse: array<vec4<f32>, 64>;
var<workgroup> tile_surface: array<vec4<f32>, 64>;
var<workgroup> tile_normal: array<vec3<f32>, 64>;
var<workgroup> edge_owner: array<atomic<u32>, 4>;

// A noisy ray is not evidence of disocclusion on a stationary, validated surface.
fn src_history_count(previous: f32, speed: f32, coverage: f32, difference: f32) -> f32 {
    let disagreement = smoothstep(0.45, 0.95, difference);
    let agreement = 1.0 - smoothstep(0.22, 0.45, difference);
    let motion_penalty = speed * (1.0 - 0.85 * agreement * coverage);
    let budget = mix(7.0, 3.0, motion_penalty) * (1.0 - disagreement * speed);
    return 1.0 + min(previous, budget) * coverage;
}

// Near the entering viewport edge, cap retention over the distance a surface
// can travel while history catches up, including the extra mature-history
// damping. This does not seed offscreen history or relax surface validation.
fn src_viewport_history_count(count: f32, uv: vec2<f32>, size: vec2<u32>, motion_pixels: vec2<f32>) -> f32 {
    let motion_axis = abs(motion_pixels);
    let entry_distance = select(vec2<f32>(1.0) - uv, uv, motion_pixels < vec2<f32>(0.0)) * vec2<f32>(size);
    let entered = smoothstep(vec2<f32>(0.0), max(vec2<f32>(1.0), 18.0 * motion_axis), entry_distance);
    let edge_confidence = mix(vec2<f32>(1.0), entered, smoothstep(vec2<f32>(0.25), vec2<f32>(1.0), motion_axis));
    return mix(1.0, count, min(edge_confidence.x, edge_confidence.y));
}

// Mature history uses [7,8] for a signed trend. Decode before bilinear blending.
fn src_history_trend(confidence: f32) -> f32 {
    return select(0.0, 2.0 * confidence - 15.0, confidence >= 7.0);
}

// Dampen small, inconsistent changes on mature reprojected surfaces, including
// reliable moving ones. A persistent trend releases the extra damping.
fn src_accumulate(history: vec3<f32>, current: vec3<f32>, count: f32, speed: f32, trend: f32) -> vec4<f32> {
    let signal = 0.05 + length(history);
    let delta = (current - history) / signal;
    let ratio = length(delta);
    let excess = max(0.0, ratio - 0.04) * 10.0;
    let positive = max(delta.x, max(delta.y, delta.z));
    let negative = min(delta.x, min(delta.y, delta.z));
    let change = select(-1.0, 1.0, positive >= -negative) * min(1.0, ratio * 6.0);
    let agreement = smoothstep(0.45, 0.75, trend * change);
    let stationary = 1.0 - speed;
    let trust = smoothstep(4.0, 7.0, count) * stationary * smoothstep(0.0, 0.2, length(current) / signal);
    let gain = mix(1.0, inverseSqrt(1.0 + excess * excess), trust);
    let settled = smoothstep(5.0, 7.0, count) * (1.0 - smoothstep(0.12, 0.32, ratio));
    let damping = 1.0 - 0.8 * settled * (1.0 - smoothstep(0.08, 0.45, trend * change));
    let response = mix(damping * gain / count, 0.25, agreement * trust * (1.0 - smoothstep(1.0, 2.0, ratio)));
    let next_trend = mix(trend, change, 0.3) * stationary;
    let retained = mix(count, min(4.0, count), smoothstep(1.0, 1.5, ratio) * trust);
    let confidence = select(min(retained, 6.99), 7.5 + 0.5 * next_trend, retained >= 7.0);
    return vec4<f32>(mix(history, current, response), confidence);
}

// A fast turn can drop history to one sample on an isolated HDR hit. Bound
// only the first bright excursion on a well-supported reprojected surface.
fn src_motion_sample(current: vec3<f32>, history: vec4<f32>, speed: f32, coverage: f32) -> vec3<f32> {
    if speed > 0.0 && history.w >= 3.0 && coverage >= 0.9 {
        let peak = max(current.r, max(current.g, current.b));
        let limit = 0.1 + 3.0 * max(history.r, max(history.g, history.b));
        if peak > limit {
            return current * (limit / peak);
        }
    }
    return current;
}

// Use raw support before the stationary coverage ramp hides a missing foreground tap.
// Fully supported, stationary receivers need a repeated drop to distinguish ray noise.
fn src_stale_highlight(history: vec3<f32>, current: vec3<f32>, support: f32, moving: bool, trend: f32) -> bool {
    let previous_peak = max(history.r, max(history.g, history.b));
    let current_peak = max(current.r, max(current.g, current.b));
    return previous_peak > 0.05 + 4.0 * current_peak && (support < 0.99 || moving || trend < -0.45);
}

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
    var trend = 0.0;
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
        trend                   += src_history_trend(history.w) * w;
        sum                   += vec4<f32>(history.rgb, select(history.w, 8.0, history.w >= 7.0)) * w;
        weight = weight + w;
    }
    if weight < 0.24 {
        return fresh;
    }
    let history = sum / weight;
    if !valid {
        return select(fresh, vec4<f32>(history.rgb, 0.0), weight >= 0.99);
    }
    let previous_trend = trend / weight;
    let motion_length = length(motion_pixels);
    if src_stale_highlight(history.rgb, current, weight, motion_length > 1.0, previous_trend) {
        return fresh;
    }
    let speed = smoothstep(1.5, 8.0, motion_length);
    let difference = length(current - history.rgb) / (0.05 + length(current + history.rgb));
    let coverage = mix(smoothstep(0.0, 0.25, weight), smoothstep(0.2, 0.55, weight), speed);
    let count = src_viewport_history_count(
        src_history_count(history.w, speed, coverage, difference), uv, size, motion_pixels
    );
    let sample = src_motion_sample(current, history, speed, coverage);
    return src_accumulate(history.rgb, sample, count, speed, previous_trend);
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

// Continuous first derivatives keep the sampling footprint from snapping
// between probe centers during a strafe. Only spread across a shared layer.
fn src_plane_kernel(delta: vec3<f32>) -> f32 {
    let d = abs(delta);
    let tail = vec3<f32>(1.5) - d;
    let weights = select(0.5 * tail * tail, vec3<f32>(0.75) - d * d, d < vec3<f32>(0.5));
    return weights.x * weights.y * weights.z / 0.75;
}

fn src_sample_lod(position: vec3<f32>, normal: vec3<f32>, oct_local: vec2<f32>, lod: u32) -> vec4<f32> {
    let ds0 = src_spacing(0u, lod);
    let receiver_key = src_layer_key(lod, normal, position);
    let u = src_grid_position(position, ds0, receiver_key) - 0.5;
    let layered = (receiver_key & SRC_LAYER_BIT) != 0u;
    let axis = (receiver_key & SRC_FACE_LOD_MASK) >> 5u;
    let base = vec3<i32>(floor(u + select(0.0, 0.5, layered)));
    let f = u - vec3<f32>(base);

    var sum = vec3<f32>(0.0);
    var total_w = 0.0;
    for (var k = 0u; k < select(8u, 9u, layered); k++) {
        var offset = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
        if layered {
            let plane = vec3<i32>(i32(k % 3u) - 1, i32(k / 3u) - 1, 0);
            offset = select(select(plane, plane.xzy, axis == 1u), plane.zxy, axis == 0u);
        }
        let delta = vec3<f32>(offset) - f;
        let weights = vec3<f32>(1.0) - abs(delta);
        let spatial = select(weights.x * weights.y * weights.z, src_plane_kernel(delta), layered);
        let plane_distance = abs(dot(delta, normal));
        if spatial <= 0.0 || plane_distance >= 0.9 {
            continue;
        }
        let corner = base + offset;
        let pid = src_lookup_c0(corner, receiver_key);
        if pid != INVALID_IDX {
            let tile_x = f32(pid % SRC_ATLAS_COLS);
            let tile_y = f32(pid / SRC_ATLAS_COLS);
            let uv = vec2<f32>(tile_x * 8.0 + oct_local.x, tile_y * 8.0 + oct_local.y) / vec2<f32>(SRC_ATLAS_WIDTH, SRC_ATLAS_HEIGHT);
            let s = textureSampleLevel(irradiance_atlas, clamped_sampler, uv, 0.0);
            if s.w > 1e-4 {
                let w = spatial * (1.0 - smoothstep(0.35, 0.9, plane_distance));
                sum = sum + s.rgb * w;
                total_w = total_w + w * s.w;
            }
        }
    }
    if total_w > 1e-6 {
        return vec4<f32>(sum / total_w, total_w);
    }
    return vec4<f32>(0.0);
}

// Recover the actual checkerboard measurements when the sparse atlas has no
// support. RGBE zero denotes absence, distinct from a measured black sample.
fn src_recover_receiver(pixel: vec2<i32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>, geometric: vec3<f32>, spacing: f32) -> vec4<f32> {
    let stride = (size.x + 1u) >> 1u;
    let view = u32(frame_info.view_index);
    let tolerance = max(0.003, spacing * 0.06);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0; i < 15; i++) {
        let pair = vec2<i32>(pixel.x >> 1, pixel.y) + vec2<i32>(i % 3 - 1, i / 3 - 2);
        if any(vec2<u32>(pair) >= vec2<u32>(stride, size.y)) {
            continue;
        }
        let packed = receiver_samples[u32(pair.y) * stride + u32(pair.x)];
        if packed == 0u {
            continue;
        }
        let coord = src_sample_pixel(u32(pair.x), u32(pair.y), u32(frame_info.frame_index));
        let other = textureLoad(normal_texture, coord, 0).xyz;
        if dot(normal, other) < 0.94 {
            continue;
        }
        let depth = textureLoad(depth_texture, coord, 0).r;
        let correction = textureLoad(motion_texture, coord, 0).z;
        let delta = visibility_reconstruct_corrected_position(coord_to_uv(coord, size), depth, correction, view) - position;
        if abs(dot(delta, geometric)) > tolerance || dot(delta, delta) > spacing * spacing {
            continue;
        }
        let offset = vec2<f32>(coord - pixel);
        let weight = 1.0 / (1.0 + dot(offset, offset));
        sum           += surface_cache_decode(packed) * weight;
        total           += weight;
    }
    return vec4<f32>(sum / max(total, 1e-6), total);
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
    var support_weight = lo.w;
    var valid = lo.w > 0.0;
    if lod.base < SRC_MAX_LOD && (lod.blend > 0.0 || !valid) {
        let hi = src_sample_lod(position, geom_normal, oct_local, lod.base + 1u);
        if hi.w > 0.0 && lo.w > 0.0 {
            irr = mix(lo.rgb, hi.rgb, lod.blend);
            support_weight = mix(lo.w, hi.w, lod.blend);
        } else if hi.w > 0.0 {
            irr = hi.rgb;
            support_weight = hi.w;
            valid = true;
        }
    }
    if !receiver.planar && support_weight < 0.15 {
        let interior = src_select_lod(position, SrcReceiver(geom_normal, true));
        if interior.base > lod.base {
            let support = src_sample_lod(position, geom_normal, oct_local, interior.base);
            if support.w > support_weight {
                irr = support.rgb;
                support_weight = support.w;
                valid = true;
            }
        }
    }
    if !valid {
        let local = src_recover_receiver(pixel, size, position, normal, geom_normal, src_spacing(0u, lod.base));
        irr = local.rgb;
        valid = local.w > 0.0;
    }
    if !receiver.planar && support_weight < 0.15 {
        let cached = surface_cache_lookup(position, surface_cache_pack_normal(geom_normal), params.max_ray_length, params.frame + 1u);
        let reliability = smoothstep(0.5, 1.0, abs(cached.w));
        if reliability > 0.0 {
            let peak = max(irr.r, max(irr.g, irr.b));
            let cached_peak = max(cached.r, max(cached.g, cached.b));
            let agreement = 1.0 - smoothstep(1.5, 3.0, cached_peak / (peak + 0.02));
            let blend = select(1.0, agreement * reliability * (1.0 - smoothstep(0.0, 0.15, support_weight)), valid);
            irr = mix(irr, cached.rgb, blend);
            valid = true;
        }
    }
    let smra = textureLoad(smra_texture, pixel, 0);
    let weight = src_indirect_weight(smra.b, smra.g);
    let indirect = min(irr * weight, vec3<f32>(65504.0));
    let prev_uv = uv + motion.xy * vec2<f32>(-0.5, 0.5);
    let motion_pixels = (prev_uv - uv) * vec2<f32>(size);
    tile_surface[lane] = vec4<f32>(position, weight);
    tile_normal[lane] = normal;
    let result = src_stabilize(prev_uv, size, motion_pixels, position, normal, geom_normal, indirect, valid);
    if result.w == 1.0 && dot(motion_pixels, motion_pixels) < 1.0 {
        atomicMax(&edge_owner[(lane ^ (lane >> 3u)) & 3u], lane + 1u);
    }
    return result;
}

// Subpixel surfaces may be completely absent on alternate jitter phases.
// Only the winning lane reads and replaces its slot, after the tile barrier.
fn src_edge_history(pixel: vec2<u32>, size: vec2<u32>, lane: u32, slot: u32, current: vec4<f32>) -> vec4<f32> {
    let frame = u32(frame_info.frame_index);
    let tile = (pixel.y >> 3u) * ((size.x + 7u) >> 3u) + (pixel.x >> 3u);
    let index = tile * 8u + (frame & 1u) * 4u + slot;
    let position = bitcast<vec3<u32>>(tile_surface[lane].xyz);
    let normal = pack2x16unorm(encode_octahedral_normalized(tile_normal[lane]));
    let key = hash(position.x ^ hash(position.y ^ hash(position.z ^ hash(normal ^ hash(lane)))));
    let entry = edge_history[index];
    var result = current;
    if frame - entry.x == 2u && entry.y == key {
        let previous = vec4<f32>(unpack2x16float(entry.z), unpack2x16float(entry.w));
        if !src_stale_highlight(previous.rgb, current.rgb, 0.0, false, 0.0) {
            let count = min(previous.w + 1.0, 4.0);
            result = vec4<f32>(mix(previous.rgb, current.rgb, 1.0 / count), count);
        }
    }
    edge_history[index] = vec4<u32>(frame, key, pack2x16float(result.xy), pack2x16float(result.zw));
    return result;
}

// Keep supported extrema and thin surfaces. Only bound isolated, low-history estimates.
fn src_repair(lane: u32, center: vec4<f32>) -> vec4<f32> {
    let surface = tile_surface[lane];
    let normal = tile_normal[lane];
    let tolerance = max(0.005, 0.002 * distance(surface.xyz, view_buffer[u32(frame_info.view_index)].view_position.xyz));
    let xy = vec2<i32>(i32(lane & 7u), i32(lane >> 3u));
    var sum = vec3<f32>(0.0);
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
        let gap = max(abs(dot(normal, delta.xyz)), abs(dot(tile_normal[index], delta.xyz)));
        if gap > tolerance || dot(delta.xyz, delta.xyz) > 64.0 * tolerance * tolerance {
            continue;
        }
        sum                     += other.rgb;
        hi = max(hi, other.rgb);
        count++;
    }
    if count < 2u {
        return center;
    }
    if center.w == 0.0 {
        return vec4<f32>(sum / f32(count), 1.0);
    }
    return vec4<f32>(min(center.rgb, hi * 1.1), center.w);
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
        if value.w < 4.0 && tile_surface[lane].w > 0.0 {
            value = src_repair(lane, value);
        }
        let slot = (lane ^ (lane >> 3u)) & 3u;
        if atomicLoad(&edge_owner[slot]) == lane + 1u {
            value = src_edge_history(gid.xy, size, lane, slot, value);
        }
        textureStore(diffuse_output, pixel, value);
    }
}
