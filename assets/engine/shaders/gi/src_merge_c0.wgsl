#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(1) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read> counter_0: SrcCounter;
@group(1) @binding(3) var<storage, read> cascade_1: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> cascade_0: array<vec4<u32>>;


var<workgroup> shared_neighbor: array<u32, SRC_PARENT_TAPS>;
var<workgroup> shared_weight: array<f32, SRC_PARENT_TAPS>;

#include "gi/src_lookup.wgsl"

@compute @workgroup_size(64, 1, 1)
fn cs(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let probe_idx = wg_id.x * 2u + wg_id.y;
    if probe_idx >= min(counter_0.probe_count, SRC_MAX_PROBES_0) {
        return;
    }

    if lane < SRC_PARENT_TAPS {
        let p = probes[SRC_PROBE_OFFSET_0 + probe_idx];
        let offset = src_parent_offset(p.grid, lane);
        shared_neighbor[lane] = src_lookup_local(1u, (p.grid >> vec3<u32>(1u)) + offset, p.lod);
        shared_weight[lane] = src_parent_weight(offset);
    }
    workgroupBarrier();

    if lane < 32u {
        let raw = cascade_0[probe_idx * 32u + lane];
        var upper = vec4<f32>(0.0);
        if raw.w >= 65536u {
            for (var k = 0u; k < SRC_PARENT_TAPS; k++) {
                let nidx = shared_neighbor[k];
                if nidx != INVALID_IDX {
                    upper                   += cascade_1[nidx * 128u + lane] * shared_weight[k];
                }
            }
        }
        // Deposition/replay have finished. Each lane owns its directional
        // slot, so the existing C0 storage safely changes interpretation
        // from fixed-point interval counts to premultiplied float estimates.
        cascade_0[probe_idx * 32u + lane] = bitcast<vec4<u32>>(src_merge_c0_interval(raw, upper));
    }
}
