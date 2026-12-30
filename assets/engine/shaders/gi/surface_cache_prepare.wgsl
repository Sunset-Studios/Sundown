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
#if PTGI_MODE
@group(1) @binding(8) var<storage, read_write> tickets: array<atomic<u32>>;
@group(1) @binding(9) var<storage, read> cache_guides: array<vec4<f32>>;
#include "gi/ptgi_guiding.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(10) var<storage, read_write> emissive_dispatch: array<u32>;
#if PTGI_SPATIAL_PRIMARY
@group(1) @binding(11) var reuse_receivers: texture_storage_2d<rgba32uint, write>;
@group(1) @binding(12) var reuse_guides: texture_storage_2d<r32uint, write>;
#endif
#else
@group(1) @binding(8) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(9) var<storage, read_write> ray_indices: array<u32>;
@group(1) @binding(10) var<storage, read_write> tickets: array<atomic<u32>>;
@group(1) @binding(11) var<uniform> baseline_counter: SrcCounter;
@group(1) @binding(12) var<storage,read> world_hashmaps: array<SrcHashEntry>;
@group(1) @binding(13) var<storage,read> world_anchors: array<vec4<f32>>;
@group(1) @binding(14) var emitter_influence: texture_2d<u32>;
#include "gi/src_emitter_refinement.wgsl"

// Generic and very distant probes collect contiguous directions from a world-key seed.
// Near/mid planar probes and both light samplers retain their projected lattice.
// Under primary capacity overflow, uninitialized tickets are never consumed.
fn src_ray_sequence(pixel_index: u32, pixel: vec2<i32>) -> vec3<u32> {
    let packed_slot = ray_indices[pixel_index];
    let stratified = (packed_slot & SRC_STRATIFIED_TICKET_FLAG) != 0u && packed_slot != INVALID_IDX && baseline_counter.probe_count <= SRC_MAX_PROBES_0;
    if packed_slot == INVALID_IDX || packed_slot == SRC_STRATIFIED_NO_SLOT {
        return vec3<u32>(vec2<u32>(hash(pixel_index)), u32(stratified));
    }
    let slot = packed_slot & ~(SRC_ANGULAR_TICKET_FLAG | SRC_STRATIFIED_TICKET_FLAG);
    if world_hashmaps[slot].probe_index == 0u {return vec3<u32>(vec2<u32>(hash(pixel_index)),u32(stratified));}
    let legacy = atomicLoad(&ranges.cursor[slot]) + src_lattice_index(pixel);
    let use_ticket = (packed_slot & SRC_ANGULAR_TICKET_FLAG) != 0u;
    if use_ticket && baseline_counter.probe_count <= SRC_MAX_PROBES_0 {
        return vec3<u32>(atomicAdd(&tickets[slot],1u),legacy,u32(stratified));
    }
    return vec3<u32>(legacy,legacy,0u);
}

#endif

#if PTGI_MODE
// Reuse the exact same receiver cell, not a speculative remote cache hit.
fn ptgi_receiver_guide(position: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
    let packed_normal = surface_cache_pack_normal(normal);
    let level = u32(surface_cache_receiver_lod(position, params.world_mode));
    let width = surface_cache_width(params.cell_size, level);
    let key = surface_cache_key(position, packed_normal, width, level);
    let key_hash = surface_cache_hash(key);
    for (var probe = 0u; probe < SURFACE_CACHE_PROBES; probe++) {
        let index = surface_cache_probe(key_hash.hash_value, probe, params.cell_count);
        let cell = cells[index];
        if cell.checksum == 0u { break; }
        if cell.checksum != key_hash.checksum || !surface_cache_is_live(cell.lease, params) || any(cell.key != key) { continue; }
        let delta = cell.position - position;
        if !surface_cache_matches(delta, packed_normal, cell.packed_normal, width) || surface_cache_blocked(delta, cell.blocker, width) { continue; }
        if surface_cache_visit(cell.sample_state) < 8u { continue; }
        return max(cache_guides[index], vec4<f32>(0.0));
    }
    return vec4<f32>(0.0);
}
#endif

const INACTIVE_BIN = 64u;
// Stripe inactive work across counters instead of serializing a sparse tile.
const SORT_BINS = INACTIVE_BIN + 16u;
var<workgroup> counts: array<atomic<u32>, SORT_BINS>;
var<workgroup> offsets: array<u32, SORT_BINS>;

fn prepare_ray(local_index: u32) -> u32 {
    src_world_mode = params.world_mode;
#if PTGI_MODE
#else
    src_refinement_disabled = params._pad0 != 0u;
#endif
    if local_index >= batch.size {
        return INACTIVE_BIN;
    }
    var cell_level = 0u;
    var world_deferred = false;
    var world_overlap = false;
    var source_index = batch.start + local_index;
    var emitter_sequence: u32;
    var position: vec3<f32>;
    var receiver: SrcReceiver;
    var correction = 0.0;
    var lod_error = 0.0;
    var pixel: vec2<i32>;
    if batch.cache_mode != 0u {
        let offset = surface_cache_queue_offset(local_index, atomicLoad(&tickets[0]), atomicLoad(&tickets[1]), params.cell_count);
        if offset == INVALID_IDX {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return INACTIVE_BIN;
        }
        source_index = atomicLoad(&tickets[offset]);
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
#if PTGI_SPATIAL_PRIMARY
        textureStore(reuse_guides, pixel, vec4<u32>(0u));
#endif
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
        position = src_probe_position(pixel, params.resolution, position, receiver);
#if PTGI_MODE
#else
        let address_normal = src_address_normal(normal_data.xyz,receiver.normal,receiver.planar);
        world_overlap = params.world_mode != 0u && src_refined_lod(src_select_lod(position,address_normal,params.resolution.y,true),position,address_normal).blend > 0.0;
#endif
    }

    let normal = receiver.normal;
    var light_sample: f32;
    var direction: vec3<f32>;
    if batch.cache_mode == 0u {
#if PTGI_MODE
        emitter_sequence = hash(source_index) + params.frame;
        let sample_uv = min(src_r2(emitter_sequence), vec2<f32>(0.9999999));
        let packed_guide = pack4x8unorm(ptgi_guide_probabilities(ptgi_receiver_guide(position, normal)));
        let probability = ptgi_guide_decode(packed_guide);
        let proposal_normal = surface_cache_normal(surface_cache_pack_normal(normal));
        direction = sample_cosine_hemisphere(ptgi_guide_sample(sample_uv.x, probability), sample_uv.y, proposal_normal);
        ray_work[2u * batch.size + local_index].a.x = packed_guide;
        ray_work[2u * batch.size + local_index].a.y = bitcast<u32>(ptgi_guide_ratio(proposal_normal, direction, probability));
        light_sample = uint_to_normalized_float(hash(emitter_sequence ^ 0x2c1b3c6du));
#else
        let packed_slot = ray_indices[source_index];
        if !world_overlap && packed_slot != INVALID_IDX && packed_slot != SRC_STRATIFIED_NO_SLOT {
            let slot = packed_slot & ~(SRC_ANGULAR_TICKET_FLAG | SRC_STRATIFIED_TICKET_FLAG);
            let dense = world_hashmaps[slot].probe_index;
            if dense > 0u && dense <= SRC_MAX_PROBES_0 {world_deferred = world_anchors[dense - 1u].w > 0.0;}
        }
        // Owned planar receivers have no native angular observation. The
        // projected near-light quadrature is deterministic and needs only
        // its receiver position and normal, never a primary direction.
        if world_deferred {
            let origin = rtgi_origin(position,normal,correction) + normal * lod_error;
            let source = batch.size + local_index;
            ray_work[source].a = vec4<u32>(bitcast<vec3<u32>>(origin),surface_cache_pack_normal(normal));
            ray_work[source].direction_or_level = surface_cache_pack_normal(normal);
            ray_work[source].light_scale = 0u;
            ray_work[source].sequence = 0u;
            ray_work[local_index] = RTGITraceWork(vec4<u32>(RTGI_WORLD_DEFERRED,0u,0u,0u),0u,0u,0u,bitcast<u32>(MAX_HIT_DISTANCE));
            ray_indices[source_index] = 0u;
            return INACTIVE_BIN;
        }
        let indices = src_ray_sequence(source_index, pixel);
        let primary_index = indices.x;
        ray_indices[source_index] = primary_index;
        if indices.z != 0u {
            direction = src_stratified_direction(primary_index, normal);
        } else {
            direction = src_primary_direction(primary_index, normal);
        }
        emitter_sequence = indices.y;
        light_sample = uint_to_normalized_float(hash(emitter_sequence ^ 0x2c1b3c6du));
#endif
    } else {
        let visit = surface_cache_visit(cells[source_index].sample_state);
        let sequence_key = source_index ^ cells[source_index].checksum;
        let seed = hash(sequence_key);
        emitter_sequence = seed + visit;
        let key = cells[source_index].key;
        let axis = (u32(key.w) & 7u) >> 1u;
        var bits: vec2<u32>;
        if abs(normal[axis]) >= 0.995 {
            bits = surface_cache_interleaved_direction_bits(key, visit);
        } else {
            bits = surface_cache_direction_bits(seed, visit);
        }
        let sample_uv = vec2<f32>(uint_to_normalized_float(bits.x), uint_to_normalized_float(bits.y));
        light_sample = uint_to_normalized_float(surface_cache_light_bits(sequence_key, visit));
        direction = sample_cosine_hemisphere(sample_uv.x, sample_uv.y, normal);
#if PTGI_MODE
        ray_work[2u * batch.size + local_index].a.x = min(u32(sample_uv.x * 4.0), 3u);
#endif
    }
    let origin = rtgi_origin(position, normal, correction) + normal * lod_error;
#if PTGI_SPATIAL_PRIMARY
    textureStore(reuse_receivers, pixel, vec4<u32>(bitcast<vec3<u32>>(origin), surface_cache_pack_normal(normal)));
    textureStore(reuse_guides, pixel, vec4<u32>(ray_work[2u * batch.size + local_index].a.x, 0u, 0u, 0u));
#endif
    let source = batch.size + local_index;
    ray_work[source].a = vec4<u32>(bitcast<vec3<u32>>(origin), surface_cache_pack_normal(normal));
    ray_work[source].direction_or_level = surface_cache_pack_normal(direction);
    ray_work[source].light_scale = 0u;
    ray_work[source].sequence = emitter_sequence;
    ray_work[local_index].a = vec4<u32>(bitcast<vec3<u32>>(direction), bitcast<u32>(light_sample));
    ray_work[local_index].direction_or_level = select(cell_level,RTGI_WORLD_DEFERRED,world_deferred);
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
#if PTGI_MODE
    if group.x == 0u && lane == 0u {
        let has_emitters = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x != 0u;
        let groups = select(0u, (batch.size + 63u) / 64u, has_emitters);
        emissive_dispatch[0] = groups;
        emissive_dispatch[1] = 1u;
        emissive_dispatch[2] = 1u;
        if arrayLength(&emissive_dispatch) >= 9u {
            let count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
            let broad = ray_work[arrayLength(&ray_work) - RTGI_EMITTER_RECORDS - 1u].sequence;
            let fine = ray_work[arrayLength(&ray_work) - RTGI_EMITTER_RECORDS - RTGI_EMITTER_GRIDS];
            let lower = bitcast<vec3<i32>>(~fine.a.xyz ^ vec3<u32>(RTGI_CELL_SIGN));
            let upper = bitcast<vec3<i32>>(vec3<u32>(fine.direction_or_level, fine.light_scale, fine.trace_index) ^ vec3<u32>(RTGI_CELL_SIGN));
            let use_clusters = ptgi_use_clustered_emitters(params._pad1, count, broad, upper - lower + 1);
            emissive_dispatch[0] = select(groups, 0u, use_clusters);
            emissive_dispatch[3] = select(0u, groups, use_clusters);
            emissive_dispatch[4] = 1u;
            emissive_dispatch[5] = 1u;
            emissive_dispatch[6] = select(0u, 128u, use_clusters);
            emissive_dispatch[7] = 1u;
            emissive_dispatch[8] = 1u;
        }
    }
#endif
    let start = group.x * 1024u;
    var indices: array<u32, 4>;
    var bins: array<u32, 4>;
    var ranks: array<u32, 4>;
    for (var i = 0u; i < 4u; i++) {
        let index = start + i * 256u + lane;
        indices[i] = trace_sample_index(index);
        let direction_bin = prepare_ray(indices[i]);
        let bin = select(direction_bin, INACTIVE_BIN + (lane & 15u), direction_bin == INACTIVE_BIN);
        bins[i] = bin;
        ranks[i] = atomicAdd(&counts[bin], 1u);
    }
    workgroupBarrier();
    if lane < SORT_BINS {
        var sum = start;
        for (var k = 0u; k < lane; k++) {
            sum = sum + atomicLoad(&counts[k]);
        }
        offsets[lane] = sum;
#if PTGI_MODE
#else
        if lane == INACTIVE_BIN && ranges.collect_stats != 0u {
            atomicAdd(&ranges.traced_rays[batch.cache_mode], sum - start);
        }
#endif
    }
    workgroupBarrier();
    for (var i = 0u; i < 4u; i++) {
        let dst = offsets[bins[i]] + ranks[i];
        if dst < batch.size {
            ray_work[batch.size + dst].trace_index = select(indices[i], INVALID_IDX, bins[i] >= INACTIVE_BIN);
        }
    }
}
