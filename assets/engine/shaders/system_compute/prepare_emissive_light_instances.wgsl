#include "common.wgsl"

@group(1) @binding(0) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(1) var<storage, read> material_table_offset: array<u32>;
@group(1) @binding(2) var<storage, read_write> emissive_light_instances: array<vec2<u32>>;
@group(1) @binding(3) var<storage, read> row_bases: array<u32>;
@group(1) @binding(4) var<storage, read> emissive_header: array<u32>;

// TLAS leaves store sparse ECS rows, not offsets in the dense transform dispatch.
@compute @workgroup_size(128)
fn cs(@builtin(workgroup_id) group_id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if emissive_header[3] == 0u { return; }
    let prim_store = row_bases[group_id.x] + lane;
    if prim_store >= arrayLength(&entity_index_lookup) {
        return;
    }

    let entity_row = entity_index_lookup[prim_store];
    // Unoccupied ECS slots have no material offset and cannot appear as TLAS leaves.
    if entity_row == INVALID_IDX || entity_row >= arrayLength(&material_table_offset) {
        emissive_light_instances[prim_store] = vec2<u32>(INVALID_IDX, 0u);
        return;
    }
    emissive_light_instances[prim_store] = vec2<u32>(entity_row, material_table_offset[entity_row]);
}
