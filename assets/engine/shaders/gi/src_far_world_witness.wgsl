#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
#include "gi/src_far_probe_common.wgsl"

@group(1) @binding(0) var<uniform> batch: RTGIBatch;
@group(1) @binding(1) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read> packets: array<u32>;
@group(1) @binding(3) var<storage, read> anchors: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> ray_work: array<RTGIRayWork>;
@group(1) @binding(5) var<uniform> stage: SrcStageParams;
@group(1) @binding(6) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(7) var<storage, read> emitters: EmissiveLightsBuffer;
@group(1) @binding(8) var<storage, read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(9) var<storage, read> index_buffer: array<u32>;
@group(1) @binding(10) var witnesses: texture_storage_2d<rgba32uint, write>;

#include "gi/src_far_opaque_geometry.wgsl"

var<workgroup> group_enabled: u32;
var<workgroup> source_bounds: array<vec4<f32>, RTGI_FAR_LIST_CAP>;
var<workgroup> observations: array<vec4<u32>, 1024>;
var<workgroup> priorities: array<f32, 1024>;

fn source_word(word: u32) -> u32 {
    let record = ray_work[rtgi_far_list_base(arrayLength(&ray_work)) + (word >> 3u)];
    return select(record.a[word & 3u], record.b[word & 3u], (word & 4u) != 0u);
}

@compute @workgroup_size(64)
fn cs(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if stage.level == 0u { return; }
    let rays = src_world_packet_rays(stage.level);
    let packet = batch.start / rays + group.x;
    let total = min(packets[0], src_max_probes(stage.level));
    let count = source_word(0u);
    if lane == 0u { group_enabled = u32(group.x * rays < batch.size && packet < total && count > 0u && count <= RTGI_FAR_LIST_CAP); }
    if workgroupUniformLoad(&group_enabled) == 0u { return; }
    let slot = packets[packet + 1u];
    let probe_index = src_probe_offset(stage.level) + slot;
    let probe = probes[probe_index];
    let anchor = anchors[probe_index];
    let index = src_far_upper_index(stage.level, slot);
    if lane == 0u { group_enabled = u32(anchor.w > 0.0); }
    if workgroupUniformLoad(&group_enabled) == 0u { return; }
    let normal = src_world_normal(probe.lod);
    let origin = rtgi_origin(anchor.xyz, normal, 0.0);
    let angular_pad = 2.4 * inverseSqrt(f32(rays));
    for (var j = lane; j < count; j     += 64u) {
        let light = emitters.lights[source_word(j + 1u)];
        let delta = light.position_radius.xyz - origin;
        let radius = light.position_radius.w;
        let valid = rtgi_far_support(delta, params.max_ray_length) > 0.0 && dot(light.normal_area.xyz, delta) < 0.0 && dot(normal, delta) + radius > 0.0;
        source_bounds[j] = vec4<f32>(delta, select(-1.0, radius + length(delta) * angular_pad, valid));
    }
    workgroupBarrier();
    let first = group.x * rays;
    for (var j = lane; j < rays; j     += 64u) {
        let ray_index = first + j;
        let traced = ray_work[ray_index];
        var priority = 2.0;
        var witness = vec4<u32>(INVALID_IDX);
        if traced.a.x < RTGI_WORLD_INTERVAL_SKIP || traced.a.x == RTGI_BACKFACE {
            witness = ray_work[2u * batch.size + ray_index].a;
            let distance = bitcast<f32>(traced.b.w);
            let direction = surface_cache_normal(ray_work[batch.size + ray_index].b.x);
            for (var source = 0u; source < count; source++) {
                let bounds = source_bounds[source];
                if bounds.w <= 0.0 { continue; }
                let along = dot(direction, bounds.xyz);
                if along <= 0.0 || distance > along + bounds.w { continue; }
                let across = length(cross(direction, bounds.xyz));
                priority = min(priority, across / max(bounds.w, 1e-5));
            }
        }
        observations[j] = witness;
        priorities[j] = priority;
    }
    workgroupBarrier();
    if lane != 0u { return; }
    var pool: array<vec4<u32>, SRC_FAR_PROBE_WITNESSES>;
    var scores: array<f32, SRC_FAR_PROBE_WITNESSES>;
    var found = 0u;
    var tested = 0u;
    var overflow = false;
    for (var j = 0u; j < rays; j++) {
        let priority = priorities[j];
        if priority > 1.0 { continue; }
        tested++;
        let observation = observations[j];
        let vertices = src_far_triangle_vertices(observation.y, observation.z);
        let neighbor = src_far_neighbor(observation.x, observation.y, observation.z, vertices);
        let observed = array<vec4<u32>,2>(vec4<u32>(observation.x,vertices),neighbor);
        for (var side = 0u; side < 2u; side++) {
            let witness = observed[side];
            if witness.x == INVALID_IDX {continue;}
            var selected_slot = found;
            var worst = 0u;
            for (var k = 0u; k < found; k++) {
                if scores[k] > scores[worst] { worst = k; }
                if all(pool[k] == witness) { selected_slot = k; break; }
            }
            if selected_slot < found {
                scores[selected_slot] = min(scores[selected_slot], priority);
                continue;
            }
            if found == SRC_FAR_PROBE_WITNESSES {
                overflow = true;
                if priority >= scores[worst] { continue; }
                selected_slot = worst;
            } else {
                found++;
            }
            pool[selected_slot] = witness;
            scores[selected_slot] = priority;
        }
    }
    for (var j = 0u; j < found; j++) {
        textureStore(witnesses, src_far_witness_coord(index, j + 1u), pool[j]);
    }
    textureStore(witnesses, src_far_witness_coord(index, 0u), vec4<u32>(found, INVALID_IDX, INVALID_IDX, INVALID_IDX));
}
