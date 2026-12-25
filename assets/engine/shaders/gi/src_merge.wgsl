#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(2) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read> counter: SrcCounter;
@group(1) @binding(4) var<storage, read> cascade_upper: array<vec4<u32>>;
@group(1) @binding(5) var<storage, read_write> cascade_curr: array<vec4<u32>>;

var<workgroup> shared_neighbor: array<u32, SRC_PARENT_TAPS>;
var<workgroup> shared_weight: array<f32, SRC_PARENT_TAPS>;
var<workgroup> shared_chunk: array<vec4<f32>, 64>;

#include "gi/src_lookup.wgsl"

@compute @workgroup_size(64, 1, 1)
fn cs(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let level = stage.level;
    let probe_idx = wg_id.x;
    if probe_idx >= min(counter.probe_count, src_max_probes(level)) {
        return;
    }

    let dirs = stage.dirs;
    if level < 3u && lane < SRC_PARENT_TAPS {
        let p = probes[src_probe_offset(level) + probe_idx];
        let offset = src_parent_offset(p.grid, lane);
        shared_weight[lane] = src_parent_weight(offset);
        let corner = (p.grid >> vec3<u32>(1u)) + offset;
        shared_neighbor[lane] = src_lookup_local(level + 1u, corner, p.lod);
    }
    workgroupBarrier();

    let probe_base = probe_idx * dirs;
    for (var base_d = 0u; base_d < dirs; base_d = base_d + 64u) {
        let d = base_d + lane;
        let raw = cascade_curr[probe_base + d];
        var upper = vec4<f32>(0.0);
        if level < 3u && raw.w >= 65536u {
            for (var k = 0u; k < SRC_PARENT_TAPS; k++) {
                let nidx = shared_neighbor[k];
                if nidx != INVALID_IDX {
                    upper             += bitcast<vec4<f32>>(cascade_upper[nidx * (dirs * 4u) + d]) * shared_weight[k];
                }
            }
        }
        shared_chunk[lane] = src_merge_interval(raw, upper);
        storageBarrier();
        workgroupBarrier();

        if lane < 16u {
            var sum = vec4<f32>(0.0);
            let cbase = lane * 4u;
            for (var s = 0u; s < 4u; s++) {
                sum = sum + shared_chunk[cbase + s];
            }
            var avg = vec4<f32>(0.0);
            if sum.w > 0.0 {
                avg = vec4<f32>(sum.rgb / sum.w, 1.0);
            }
            cascade_curr[probe_base + (base_d >> 2u) + lane] = bitcast<vec4<u32>>(avg);
        }
        workgroupBarrier();
    }
}
