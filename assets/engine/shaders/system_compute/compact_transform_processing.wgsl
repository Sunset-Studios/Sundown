#include "common.wgsl"

@group(1) @binding(0) var<storage, read> entity_transforms: array<EntityTransform>;
@group(1) @binding(1) var<storage, read_write> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(2) var<storage, read> row_bases: array<u32>;

@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(workgroup_id) group_id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let entity_index = row_bases[group_id.x] + lane;
    if entity_index >= arrayLength(&compact_transforms) || entity_index >= arrayLength(&entity_transforms) {
        return;
    }

    let model = entity_transforms[entity_index].transform;
    let basis = entity_transforms[entity_index].transpose_inverse_model_matrix;
    compact_transforms[entity_index] = RayInstanceTransform(
        vec4<f32>(basis[0].xyz, model[3].x),
        vec4<f32>(basis[1].xyz, model[3].y),
        vec4<f32>(basis[2].xyz, model[3].z),
        model[0], model[1], model[2]
    );
}
