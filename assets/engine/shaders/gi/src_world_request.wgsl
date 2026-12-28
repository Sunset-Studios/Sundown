#include "common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage,read> counter: SrcCounter;
@group(1) @binding(2) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage,read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(4) var<storage,read> cascade: array<vec4<u32>>;
@group(1) @binding(5) var<storage,read_write> requests: array<atomic<u32>>;
@group(1) @binding(6) var<storage,read> target_packets: array<u32>;
#include "gi/src_lookup.wgsl"
var<workgroup> neighbors: array<u32,8>;
@compute @workgroup_size(64)
fn cs(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if target_packets[0] == 0u {return;}
    let index = select(id.x,id.x * 2u + id.y,stage.level == 0u);
    if index >= min(counter.probe_count,src_max_probes(stage.level)) {return;}
    let p = probes[src_probe_offset(stage.level) + index];
    if lane < 8u {
        neighbors[lane] = src_lookup_local(stage.level + 1u,(p.grid >> vec3<u32>(1u)) + src_parent_offset(p.grid,lane),p.lod);
    }
    workgroupBarrier();
    for (var d = lane; d < stage.dirs; d += 64u) {
        if cascade[index * stage.dirs + d].w < 65536u {continue;}
        for (var k = 0u; k < 8u; k++) {
            let neighbor = neighbors[k];
            if neighbor != INVALID_IDX {atomicOr(&requests[src_world_request_word(stage.level + 1u,neighbor,d)],1u << (d & 31u));}
        }
    }
}
