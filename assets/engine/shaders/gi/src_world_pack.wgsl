#include "common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
@group(1) @binding(0) var<uniform> counter: SrcCounter;
@group(1) @binding(1) var<uniform> stage: SrcStageParams;
@group(1) @binding(2) var<storage,read_write> anchors: array<vec4<f32>>;
@group(1) @binding(3) var<storage,read_write> packets: array<atomic<u32>>;
@group(1) @binding(4) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(5) var<storage,read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(6) var<uniform> capacity: SrcCapacityControl;
@group(1) @binding(7) var emitter_influence: texture_2d<u32>;
#include "gi/src_emitter_refinement.wgsl"
#include "gi/src_lookup.wgsl"
// A coarse tangent cell center need not lie on a thin receiver at all.
// Its children may nevertheless contain verified points on that exact plane.
// Reuse the nearest child witness within the parent footprint, never another
// surface layer, and break ties by a fixed tangential child order.
fn src_world_child_anchor(probe: SrcProbe, point: vec3<f32>, level: u32) -> vec4<f32> {
    if level == 0u { return vec4<f32>(0.0); }
    let plane = (probe.lod >> 4u) & 3u;
    let x = plane % 3u;
    let y = (plane + 1u) % 3u;
    let child_level = level - 1u;
    var best = vec4<f32>(0.0);
    var best_d2 = 3.402823e38;
    for (var k = 0u; k < 4u; k++) {
        var grid = probe.grid * 2;
        grid[x]   += i32(k & 1u);
        grid[y]   += i32(k >> 1u);
        grid[plane - 1u] = bitcast<i32>(probe.lod) >> (7u + child_level + src_parent_lod(probe.lod));
        let idx = src_lookup_local(child_level, grid, probe.lod);
        if idx == INVALID_IDX { continue; }
        let a = anchors[src_probe_offset(child_level) + idx];
        if a.w <= 0.0 { continue; }
        let delta = a.xyz - point;
        let d2 = dot(delta,delta);
        if d2 < best_d2 - (src_spacing(level, src_parent_lod(probe.lod)) * src_spacing(level, src_parent_lod(probe.lod)) * 1e-5) {
            best = a;
            best_d2 = d2;
        }
    }
    return best;
}


var<workgroup> count: atomic<u32>;
var<workgroup> base: u32;
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = src_probe_offset(stage.level) + id.x;
    let allocated = id.x < min(counter.probe_count,src_max_probes(stage.level));
    var eligible = false;
    if allocated {
        var anchor = anchors[index];
        if stage.level > 0u && anchor.w <= 0.0 && capacity.mode < 2u {
            let probe = probes[index];
            let plane = (probe.lod >> 4u) & 3u;
            src_refinement_disabled = capacity._pad1 != 0u;
            if plane != 0u && (capacity.mode == 0u || src_parent_lod(probe.lod) == 1u || src_refinement_probe(probe,stage.level)) {
                anchor = src_world_child_anchor(probe,src_world_point(probe,stage.level),stage.level);
                anchors[index] = anchor;
            }
        }
        eligible = anchor.w > 0.0;
    }
    var rank = 0u;
    if eligible {rank = atomicAdd(&count,1u);}
    workgroupBarrier();
    if lane == 0u {base = atomicAdd(&packets[0],atomicLoad(&count));}
    workgroupBarrier();
    if eligible {atomicStore(&packets[1u + base + rank],id.x);}
}
