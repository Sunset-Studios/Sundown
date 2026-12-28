#include "common.wgsl"
#include "gi/src_common.wgsl"
@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(2) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read> packets: array<u32>;
@group(1) @binding(4) var<storage, read_write> dst_counter: SrcCounterAtomic;
@group(1) @binding(5) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(6) var<storage, read> anchors: array<vec4<f32>>;
@group(1) @binding(7) var<storage, read> cascade: array<vec4<u32>>;
@group(1) @binding(8) var<storage,read_write> halo_budget: array<atomic<u32>>;
#include "gi/src_insert_parent.wgsl"
var<workgroup> transmits: atomic<u32>;
fn allocate(group: vec3<u32>, lane: u32, phase: u32) {
    let level = stage.level;
    let packet = select(group.x, group.x * 2u + group.y, level == 0u);
    if packet >= min(packets[0],src_max_probes(level)) {return;}
    let local = packets[packet + 1u];
    let index = src_probe_offset(level) + local;
    let p = probes[index];
    if anchors[index].w <= 0.0 {return;}
    if lane == 0u {atomicStore(&transmits,0u);}
    workgroupBarrier();
    for (var d = lane; d < stage.dirs; d += 64u) {
        if cascade[local * stage.dirs + d].w >= 65536u {atomicOr(&transmits,1u);}
    }
    workgroupBarrier();
    if atomicLoad(&transmits) == 0u || lane != 0u {return;}
    if phase == 0u {
        let unused = src_insert_parent(level + 1u,p.grid >> vec3<u32>(1u),p.lod);
    } else {
        let plane = (p.lod >> 4u) & 3u;
        if plane == 0u {return;}
        let x = plane % 3u;let y = (plane + 1u) % 3u;
        let side = (p.grid & vec3<i32>(1)) * 2 - vec3<i32>(1);
        for (var k = 1u; k < 4u; k++) {
            var offset = vec3<i32>(0);
            offset[x] = side[x] * i32(k & 1u);offset[y] = side[y] * i32(k >> 1u);
            let grid = (p.grid >> vec3<u32>(1u)) + offset;
            let bucket = src_parent_halo_bucket(grid,p.lod);
            if phase == 1u {
                let r = src_reserve_parent(level + 1u,grid,p.lod);
                if r.claimed {atomicAdd(&halo_budget[bucket],1u);}
            } else if bucket < atomicLoad(&halo_budget[16]) {
                // Reservations exist only from the immutable count pass; claim
                // publication once, and never assign random dense indices beyond budget.
                let r = src_reserve_parent(level + 1u,grid,p.lod);
                if r.slot != INVALID_IDX && !r.claimed {
                    for (var retry = 0u; retry < 4u; retry++) {
                        let claim = atomicCompareExchangeWeak(&hashmaps[r.slot].probe_index,0u,INVALID_IDX);
                        if claim.exchanged {let ok = src_publish_parent(level + 1u,r.slot,grid,p.lod);break;}
                        if claim.old_value != 0u {break;}
                    }
                }
            }
        }
    }
}
@compute @workgroup_size(64)fn cs(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {allocate(group,lane,0u);}
@compute @workgroup_size(64)fn cs_halo_count(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {allocate(group,lane,1u);}

@compute @workgroup_size(64)fn cs_halo_publish(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {allocate(group,lane,2u);}
