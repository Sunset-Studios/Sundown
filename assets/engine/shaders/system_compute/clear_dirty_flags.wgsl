#include "common.wgsl"

@group(1) @binding(0) var<storage, read_write> flags_meta: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read> row_bases: array<u32>;

@compute @workgroup_size(128)
fn cs(@builtin(workgroup_id) group_id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let entity_index = row_bases[group_id.x] + lane;

    if entity_index >= arrayLength(&flags_meta) {
        return;
    }

    atomicAnd(&flags_meta[entity_index], (~EF_DIRTY & ~EF_MOVED));
} 