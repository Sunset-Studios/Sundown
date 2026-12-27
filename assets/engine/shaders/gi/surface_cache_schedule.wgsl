#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage, read> cells: array<SurfaceCacheCell>;
@group(1) @binding(2) var<storage, read_write> queue: array<atomic<u32>>;

var<workgroup> counts: array<atomic<u32>, 2>;
var<workgroup> bases: array<u32, 2>;

// Reuse the C0 allocation scratch after the last pixel batch. Compact every
// cold cell, then only the regular slice of mature cells, into disjoint ranges.
@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = gid.x;
    var category = 2u;
    var rank = 0u;
    if index < params.cell_count {
        category = surface_cache_queue_class(index, cells[index].lease, cells[index].sample_state, params);
        if category < 2u {
            rank = atomicAdd(&counts[category], 1u);
        }
    }
    workgroupBarrier();
    if lane < 2u {
        bases[lane] = atomicAdd(&queue[lane], atomicLoad(&counts[lane]));
    }
    workgroupBarrier();
    if category < 2u {
        let base = select(2u, 2u + params.cell_count, category == 1u);
        atomicStore(&queue[base + bases[category] + rank], index);
    }
}
