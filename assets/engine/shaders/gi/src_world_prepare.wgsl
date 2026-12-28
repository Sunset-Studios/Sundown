#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
@group(1) @binding(0) var<uniform> batch: RTGIBatch;
@group(1) @binding(1) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read> packets: array<u32>;
@group(1) @binding(3) var<storage, read> anchors: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> ray_work: array<RTGITraceWork>;
@group(1) @binding(5) var<uniform> stage: SrcStageParams;
@group(1) @binding(6) var<storage,read> requests: array<u32>;
@group(1) @binding(7) var<storage,read_write> compact: array<atomic<u32>>;
var<workgroup> active_count: atomic<u32>;
var<workgroup> active_base: u32;
fn world_order_to_ray(index: u32, rays: u32, probe_count: u32) -> u32 {
    let digits = stage.level + 2u;
    let probe_local = index / rays;
    let group_base = (probe_local / 16u) * 16u;
    let group_full = batch.start / rays + group_base + 16u <= probe_count;
    var probe = probe_local;
    var angular = index % rays;
    if stage.level == 0u && group_full {
        let within = index - group_base * rays;
        probe = group_base + (within & 15u);
        angular = within >> 4u;
    }
    var ordinal = 0u;
    for (var k = 0u; k < digits; k++) {
        ordinal |= ((angular >> (2u * k)) & 3u) << (2u * (digits - 1u - k));
    }
    return probe * rays + ordinal;
}
@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let rays = src_world_packet_rays(stage.level);
    let probe_count = min(packets[0],src_max_probes(stage.level));
    let index = world_order_to_ray(id.x,rays,probe_count);
    let global_index = batch.start + index;
    let probe_slot = global_index / rays;

    let sample_index = global_index % rays;
    let source = batch.size + index;
    var ray_enabled = false;
    var rank = 0u;
    // Initialize every original observation slot. Downstream wavefront
    // stages now execute only compact ray_enabled indices.
    if index < batch.size {
        ray_work[index].a = vec4<u32>(RTGI_INACTIVE,0u,0u,0u);
        ray_work[index].sequence = 0u;
        ray_work[source].a = vec4<u32>(0u);
        if probe_slot < probe_count {
            let local = packets[probe_slot + 1u];
            let probe_index = src_probe_offset(stage.level) + local;
            let anchor = anchors[probe_index];
            if anchor.w > 0.0 {
                let probe = probes[probe_index];
                let normal = src_world_normal(probe.lod);
                let seed = src_world_direction_index(probe.lod,sample_index,stage.level);
                let direction = src_stratified_direction(seed,normal);
                var requested = true;
                if stage.level > 0u {
                    let cone = src_world_bin(probe.lod,sample_index,stage.level) >> 2u;
                    requested = (requests[src_world_request_word(stage.level,local,cone)] & (1u << (cone & 31u))) != 0u;
                }
                if requested {
                    let origin = rtgi_origin(anchor.xyz,normal,0.0);
                    ray_work[index].a = vec4<u32>(bitcast<vec3<u32>>(direction),bitcast<u32>(uint_to_normalized_float(hash(seed ^ 0x2c1b3c6du))));
                    ray_work[index].direction_or_level = stage.level | (src_parent_lod(probe.lod) << 4u);
                    ray_work[source].a = vec4<u32>(bitcast<vec3<u32>>(origin),surface_cache_pack_normal(normal));
                    ray_work[source].direction_or_level = surface_cache_pack_normal(direction);
                    ray_work[source].light_scale = 0u;
                    ray_work[source].sequence = seed;
                    ray_enabled = true;
                    rank = atomicAdd(&active_count,1u);
                }
            }
        }
    }
    workgroupBarrier();
    if lane == 0u {active_base = atomicAdd(&compact[0],atomicLoad(&active_count));}
    workgroupBarrier();
    if ray_enabled {
        // World packets never write near-emitter CV records. Reuse their
        // third wavefront segment as a disjoint immutable compact queue.
        ray_work[2u * batch.size + active_base + rank].trace_index = index;
    }
}
