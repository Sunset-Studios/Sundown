#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read> cells: array<SurfaceCacheCell>;
@group(1) @binding(3) var<storage, read_write> ray_work: array<RTGITraceWork>;
@group(1) @binding(4) var depth_texture: texture_2d<f32>;
@group(1) @binding(5) var normal_texture: texture_2d<f32>;
@group(1) @binding(6) var motion_texture: texture_2d<f32>;
@group(1) @binding(7) var albedo_texture: texture_2d<f32>;
@group(1) @binding(8) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(9) var<storage, read_write> ray_indices: array<u32>;

// Overlap pixels trace one ray from the base shell and deposit it into both.
fn src_reserve_ray(pixel_index: u32) -> u32 {
    var slot = ray_indices[pixel_index];
    if slot == INVALID_IDX { return hash(pixel_index); }
    var index = atomicAdd(&ranges.cursor[slot], 1u);
    for (var level = 1u; level <= 3u; level++) {
        slot = ranges.parent[slot];
        if slot == INVALID_IDX { return index; }
        if slot < src_hash_offset(level) || slot >= src_hash_offset(level) + src_hash_size(level) {
            return hash(pixel_index);
        }
        index = index + atomicLoad(&ranges.cursor[slot]);
    }
    return index;
}

const INACTIVE_BIN = 64u;
var<workgroup> counts: array<atomic<u32>, 65>;
var<workgroup> offsets: array<u32, 65>;

fn prepare_ray(local_index: u32) -> u32 {
    if local_index >= batch.size {
        return INACTIVE_BIN;
    }
    var cell_level = 0u;
    var source_index = batch.start + local_index;
    var emitter_sequence: u32;
    var position: vec3<f32>;
    var receiver: SrcReceiver;
    var correction = 0.0;
    var lod_error = 0.0;
    var pixel: vec2<i32>;
    if batch.cache_mode != 0u {
        source_index = surface_cache_update_index(local_index, params);
        let lease = cells[source_index].lease & SURFACE_CACHE_FRAME_MASK;
        if !surface_cache_is_live(lease, params) {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return INACTIVE_BIN;
        }
        position = cells[source_index].position;
        receiver.normal = surface_cache_normal(cells[source_index].packed_normal);
        cell_level = u32(cells[source_index].key.w) >> 3u;
    } else {
        pixel = src_ray_pixel(source_index, params.resolution.x);
        if any(vec2<u32>(pixel) >= params.resolution) {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return INACTIVE_BIN;
        }
        let pixel_depth = textureLoad(depth_texture, pixel, 0).r;
        let normal_data = textureLoad(normal_texture, pixel, 0);
        if pixel_depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return INACTIVE_BIN;
        }
        lod_error = max(-textureLoad(albedo_texture, pixel, 0).a, 0.0);
        correction = textureLoad(motion_texture, pixel, 0).z;
        position = visibility_reconstruct_corrected_position(
            coord_to_uv(pixel, params.resolution),
            pixel_depth,
            correction,
            u32(frame_info.view_index)
        );
        receiver = src_receiver(
            pixel,
            params.resolution,
            safe_normalize(normal_data.xyz),
            pixel_depth,
            position,
            depth_texture,
            motion_texture
        );
    }

    let normal = receiver.normal;
    var light_sample: f32;
    var direction: vec3<f32>;
    if batch.cache_mode == 0u {
        let primary_index = src_reserve_ray(source_index);
        ray_indices[source_index] = primary_index;
        direction = src_primary_direction(primary_index, normal);
        let ray_index = primary_index + u32(frame_info.frame_index) * SRC_FRAME_STRIDE;
        emitter_sequence = ray_index;
        light_sample = uint_to_normalized_float(hash(ray_index ^ 0x2c1b3c6du));
    } else {
        let visit = params.frame / SURFACE_CACHE_UPDATE_SLICES;
        let sequence = hash(source_index) + visit;
        emitter_sequence = sequence;
        let sample_uv = src_r2(sequence);
        light_sample = uint_to_normalized_float(surface_cache_light_bits(source_index, visit));
        direction = sample_cosine_hemisphere(sample_uv.x, sample_uv.y, normal);
    }
    let origin = rtgi_origin(position, normal, correction) + normal * lod_error;
    let source = batch.size + local_index;
    ray_work[source].a = vec4<u32>(bitcast<vec3<u32>>(origin), surface_cache_pack_normal(normal));
    ray_work[source].direction_or_level = surface_cache_pack_normal(direction);
    ray_work[source].light_scale = 0u;
    ray_work[source].sequence = emitter_sequence;
    ray_work[local_index].a = vec4<u32>(bitcast<vec3<u32>>(direction), bitcast<u32>(light_sample));
    ray_work[local_index].direction_or_level = cell_level;
    let cell = min(vec2<u32>(encode_octahedral_normalized(direction) * 8.0), vec2<u32>(7u));
    return src_morton_expand(cell.x) | (src_morton_expand(cell.y) << 1u);
}

// Transpose complete 32-row bands to keep origins nearby within each sort.
// Leave partial bands linear so even a short final batch is a permutation.
fn trace_sample_index(index: u32) -> u32 {
    let stride = params.resolution.x;
    let band_size = stride * 32u;
    let base = index / band_size * band_size;
    if batch.cache_mode != 0u || base + band_size > batch.size {
        return index;
    }
    let offset = index - base;
    return base + (offset % 32u) * stride + offset / 32u;
}

// Count-sort nearby rays by octahedral direction to reduce divergent BVH walks.
// Inactive samples sort last. Only execution order changes, not wavefront slots.
@compute @workgroup_size(256)
fn cs(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let start = group.x * 1024u;
    var indices: array<u32, 4>;
    var bins: array<u32, 4>;
    var ranks: array<u32, 4>;
    for (var i = 0u; i < 4u; i++) {
        let index = start + i * 256u + lane;
        indices[i] = trace_sample_index(index);
        let bin = prepare_ray(indices[i]);
        bins[i] = bin;
        ranks[i] = atomicAdd(&counts[bin], 1u);
    }
    workgroupBarrier();
    if lane <= INACTIVE_BIN {
        var sum = start;
        for (var k = 0u; k < lane; k++) {
            sum = sum + atomicLoad(&counts[k]);
        }
        offsets[lane] = sum;
        if lane == INACTIVE_BIN && ranges.collect_stats != 0u {
            atomicAdd(&ranges.traced_rays[batch.cache_mode], sum - start);
        }
    }
    workgroupBarrier();
    for (var i = 0u; i < 4u; i++) {
        let dst = offsets[bins[i]] + ranks[i];
        if dst < batch.size {
            ray_work[batch.size + dst].trace_index = select(indices[i], INVALID_IDX, bins[i] == INACTIVE_BIN);
        }
    }
}
