#include "common.wgsl"

// ------------------------------------------------------------------------------------
// Constants
// ------------------------------------------------------------------------------------ 

// ------------------------------------------------------------------------------------
// Data Structures
// ------------------------------------------------------------------------------------ 

struct SceneGraphLayerData {
    count: u32,
    offset: u32,
    layer_index: u32
};

// ------------------------------------------------------------------------------------
// Buffers
// ------------------------------------------------------------------------------------ 

@group(1) @binding(0) var<storage, read> entity_positions: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> entity_rotations: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> entity_scales: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> entity_transforms: array<EntityTransform>;
@group(1) @binding(4) var<storage, read_write> entity_flags: array<u32>;
@group(1) @binding(5) var<storage, read> scene_graph: array<vec2<i32>>;
@group(1) @binding(6) var<uniform> scene_graph_layer_data: SceneGraphLayerData;
@group(1) @binding(7) var<storage, read> entity_index_lookup: array<u32>;

// ------------------------------------------------------------------------------------
// Compute Shader
// ------------------------------------------------------------------------------------ 

@compute @workgroup_size(256)
fn cs(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if global_id.x >= scene_graph_layer_data.count {
        return;
    }

    let entity_id_offset = scene_graph_layer_data.offset + global_id.x;

    let entity_resolved = select(
        MAX_UINT,
        entity_index_lookup[get_entity_row(u32(scene_graph[entity_id_offset].x))],
        scene_graph[entity_id_offset].x != -1
    );
    let parent_resolved = select(
        MAX_UINT,
        entity_index_lookup[get_entity_row(u32(scene_graph[entity_id_offset].y))],
        scene_graph[entity_id_offset].y != -1
    );

    if entity_resolved >= arrayLength(&entity_flags) {
        return;
    }

    let flag = entity_flags[entity_resolved];
    if 0u != (flag & EF_INTERACTIVE) {
        return;
    }

    let position = entity_positions[entity_resolved];
    let rotation = entity_rotations[entity_resolved];
    let scale = entity_scales[entity_resolved];
    var parent_transform = identity_matrix;

    if parent_resolved < MAX_UINT {
        parent_transform = entity_transforms[parent_resolved].transform;

        if 0u != (flag & EF_IGNORE_PARENT_ROTATION) {
            // Extract translation from parent transform
            let parent_translation = vec3<f32>(parent_transform[3].xyz);
            let parent_scale = vec3<f32>(parent_transform[0].x, parent_transform[1].y, parent_transform[2].z);
            // Create a new parent transform that only has translation and scale
            parent_transform = mat4x4<f32>(
                parent_scale.x, 0.0, 0.0, 0.0,
                0.0, parent_scale.y, 0.0, 0.0,
                0.0, 0.0, parent_scale.z, 0.0,
                parent_translation.x, parent_translation.y, parent_translation.z, 1.0
            );
        }
        if 0u != (flag & EF_IGNORE_PARENT_SCALE) {
            // Create a new parent transform that only has translation and rotation
            parent_transform[0] = parent_transform[0] / max(length(vec3<f32>(parent_transform[0].xyz)), 1e-6);
            parent_transform[1] = parent_transform[1] / max(length(vec3<f32>(parent_transform[1].xyz)), 1e-6);
            parent_transform[2] = parent_transform[2] / max(length(vec3<f32>(parent_transform[2].xyz)), 1e-6);
        }
    }

    let max_scale = max(
        max(scale.x, scale.y),
        scale.z
    );

    // Calculate world transform matrix
    let transform = parent_transform * mat4x4<f32>(
        (1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z)) * scale.x,
        (2.0 * (rotation.x * rotation.y + rotation.w * rotation.z)) * scale.x,
        (2.0 * (rotation.x * rotation.z - rotation.w * rotation.y)) * scale.x,
        0.0,
        
        (2.0 * (rotation.x * rotation.y - rotation.w * rotation.z)) * scale.y,
        (1.0 - 2.0 * (rotation.x * rotation.x + rotation.z * rotation.z)) * scale.y,
        (2.0 * (rotation.y * rotation.z + rotation.w * rotation.x)) * scale.y,
        0.0,
        
        (2.0 * (rotation.x * rotation.z + rotation.w * rotation.y)) * scale.z,
        (2.0 * (rotation.y * rotation.z - rotation.w * rotation.x)) * scale.z,
        (1.0 - 2.0 * (rotation.x * rotation.x + rotation.y * rotation.y)) * scale.z,
        0.0,
        
        position.x,
        position.y,
        position.z,
        1.0
    );

    let parent_dirty = select(0u, entity_flags[parent_resolved] & EF_DIRTY, parent_resolved < MAX_UINT);
    let new_flag = (entity_flags[entity_resolved] | parent_dirty) & ~EF_TRANSFORM_DIRTY;

    let previous = entity_transforms[entity_resolved].transform;
    let world_changed = any(previous[0] != transform[0]) || any(previous[1] != transform[1]) || any(previous[2] != transform[2]) || any(previous[3] != transform[3]);
    if world_changed || (flag & EF_TRANSFORM_DIRTY) != 0u {
        entity_transforms[entity_resolved].prev_transform = previous;
        entity_transforms[entity_resolved].transform = transform;
        entity_transforms[entity_resolved].transpose_inverse_model_matrix = transpose(inverse4x4(transform));
    } else {
        // Motion history must still advance once when a moving entity stops.
        let history = entity_transforms[entity_resolved].prev_transform;
        if any(history[0] != previous[0]) || any(history[1] != previous[1]) || any(history[2] != previous[2]) || any(history[3] != previous[3]) {
            entity_transforms[entity_resolved].prev_transform = previous;
        }
    }
    entity_flags[entity_resolved] = new_flag | select(0u, EF_MOVED, world_changed);
}
