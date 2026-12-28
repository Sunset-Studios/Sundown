#include "common.wgsl"
#include "visibility/visibility_common.wgsl"

#if SHADOWS_ENABLED
struct FrustumDrawResult {
    command: MeshletDrawCommand,
    selection: array<ShadowMeshletSelection>,
};
#else
struct FrustumDrawResult {
    command: MeshletDrawCommand,
};
#endif

struct MeshletCullParams {
    view_index: u32,
    meshlet_count: u32,
    lod_pixels: f32,
    collect_pages: u32,
};

// Keep the same vec4 storage layout for occlusion. A suffix after the visible
// capacity holds feedback without consuming a ninth storage binding.
struct VisibleEntry {
    draw: vec3<u32>,
    requests: atomic<u32>,
};

@group(1) @binding(0) var<storage, read> entity_transforms: array<EntityTransform>;
@group(1) @binding(1) var<storage, read> object_instances: array<ObjectInstance>;
@group(1) @binding(2) var<storage, read> meshlet_instances: array<MeshletInstance>;
@group(1) @binding(3) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(4) var<storage, read> entity_flags: array<u32>;
@group(1) @binding(5) var<storage, read> meshlets: array<MeshletRecord>;
@group(1) @binding(6) var<uniform> params: MeshletCullParams;
@group(1) @binding(7) var<storage, read_write> out_visible_meshlets: array<VisibleEntry>;
@group(1) @binding(8) var<storage, read_write> frustum_result: FrustumDrawResult;

// Transition-only records follow each mesh, reusing the radius slot for error to
// stay within the existing storage binding budget.
// Project against the nearest clip W of the entire nested transition box, not the
// candidate meshlet. Sibling lanes must agree before any visibility rejection.
fn select_cluster(leaf: u32, transform: mat4x4<f32>, scale: f32, view: ptr<function,View>) -> u32 {
    var index = leaf;
    var link = meshlets[index].transition;
    if link == 0u || params.lod_pixels <= 0.0 {
        return leaf;
    }
    let projection = view.projection_matrix;
    let focal = abs(vec2<f32>(projection[0].x, projection[1].y)) * frame_info.resolution * 0.5;
    let pixel_scale = max(focal.x, focal.y) * scale;
    let clip_w = transpose(view.view_projection_matrix * transform)[3];
    while link != 0u {
        let node = meshlets[link - 1u];
        let nearest = select(node.bounds_min.xyz, node.bounds_max.xyz, clip_w.xyz < vec3<f32>(0.0));
        let depth = dot(clip_w, vec4<f32>(nearest, 1.0));
        if depth <= 0.0 || node.center_radius.w * pixel_scale > params.lod_pixels * depth {
            break;
        }
        let replacement = meshlets[index].replacement;
        if params.collect_pages != 0u && replacement == node.triangle_offset + 1u && node.vertex_offset != 0u {
            let page_id = (node.vertex_offset & 0x7fffffffu) - 1u;
            atomicOr(&out_visible_meshlets[params.meshlet_count + (page_id >> 5u)].requests, 1u << (page_id & 31u));
        }
        if node.vertex_offset >= 0x80000000u {
            break;
        }
        if replacement == 0u {
            return INVALID_IDX;
        }
        index = replacement - 1u;
        link = meshlets[index].transition;
    }
    return index;
}

fn is_in_frustum(center: vec4<f32>, radius: f32, view: ptr<function, View>) -> u32 {
    var visible = 1u;

    // Check all frustum planes
    visible = visible * u32(dot(view.frustum[0], center) > -radius);
    visible = visible * u32(dot(view.frustum[1], center) > -radius);
    visible = visible * u32(dot(view.frustum[2], center) > -radius);
    visible = visible * u32(dot(view.frustum[3], center) > -radius);
    visible = visible * u32(dot(view.frustum[4], center) > -radius);
    visible = visible * u32(dot(view.frustum[5], center) > -radius);

    return visible * u32(view.culling_enabled) + u32(1u - u32(view.culling_enabled));
}

fn is_meshlet_backfacing(
    meshlet: MeshletRecord,
    object_instance: ObjectInstance,
    entity_resolved: u32,
    center_world: vec3<f32>,
    radius_world: f32,
    view: ptr<function, View>
) -> bool {
    if view.culling_enabled == 0.0 || (object_instance.flags & OIF_DOUBLE_SIDED) != 0u || (entity_flags[entity_resolved] & EF_BILLBOARD) != 0u {
        return false;
    }

    // A disabled normal cone cannot establish a conservative backface reject.
    if meshlet.normal_cone.w >= 1.0 {return false;}
    let transform = entity_transforms[entity_resolved].transform;
    let scale_x = length(transform[0].xyz);
    let scale_y = length(transform[1].xyz);
    let scale_z = length(transform[2].xyz);
    let max_scale = max(max(scale_x, scale_y), scale_z);
    let min_scale = min(min(scale_x, scale_y), scale_z);
    if max_scale <= MESHLET_EPSILON || max_scale - min_scale > max_scale * 0.001 {
        return false;
    }

    let orientation = determinant(mat3x3<f32>(
        transform[0].xyz,
        transform[1].xyz,
        transform[2].xyz
    ));
    if orientation <= 0.0 {
        return false;
    }

    let camera_to_center = center_world - (*view).view_position.xyz;
    let camera_distance = length(camera_to_center);
    if camera_distance <= radius_world + MESHLET_EPSILON {
        return false;
    }

    let cone_axis_world = safe_normalize(
        (entity_transforms[entity_resolved].transpose_inverse_model_matrix * vec4<f32>(meshlet.normal_cone.xyz, 0.0)).xyz
    );
    // meshoptimizer's sphere form avoids storing a separate cone apex. The radius
    // term makes the rejection conservative while still removing the entire draw.
    let conservative_cutoff = meshlet.normal_cone.w + radius_world / camera_distance;
    return dot(camera_to_center / camera_distance, cone_axis_world) >= conservative_cutoff;
}

fn evaluate_frustum_meshlet(meshlet_instance_index: u32) -> vec4<u32> {
    if meshlet_instance_index >= params.meshlet_count || meshlet_instance_index >= arrayLength(&meshlet_instances) {
        return vec4<u32>(0u);
    }

#if SHADOWS_ENABLED
    let previous = frustum_result.selection[meshlet_instance_index];
    frustum_result.selection[meshlet_instance_index] = ShadowMeshletSelection(INVALID_IDX, 0u, 0u);
#endif
    let meshlet_instance = meshlet_instances[meshlet_instance_index];
    let object_instance_index = meshlet_instance.object_instance_index;
    var global_meshlet_index = meshlet_instance.meshlet_index;
    if object_instance_index >= arrayLength(&object_instances) || global_meshlet_index >= arrayLength(&meshlets) {
        return vec4<u32>(0u);
    }

    let row = object_instances[object_instance_index].row;
    let entity_row = get_entity_row(row);
    if entity_row >= arrayLength(&entity_index_lookup) {
        return vec4<u32>(0u);
    }

    let entity_resolved = entity_index_lookup[entity_row];
    if entity_resolved == INVALID_IDX || entity_resolved >= arrayLength(&entity_transforms) || entity_resolved >= arrayLength(&entity_flags) {
        return vec4<u32>(0u);
    }

    let object_instance = object_instances[object_instance_index];
    let transform = entity_transforms[entity_resolved].transform;
    let scale = transform_max_scale(transform);
    var view = view_buffer[params.view_index];
    if 0u == (entity_flags[entity_resolved] & EF_BILLBOARD) {
        global_meshlet_index = select_cluster(global_meshlet_index, transform, scale, &view);
    }
#if SHADOWS_ENABLED
    let previous_id = select(0u, previous.current_id, previous.object_instance_index == object_instance_index);
    frustum_result.selection[meshlet_instance_index] = ShadowMeshletSelection(object_instance_index, global_meshlet_index + 1u, previous_id);
#endif
    if global_meshlet_index == INVALID_IDX {
        return vec4<u32>(0u);
    }
    let meshlet = meshlets[global_meshlet_index];
    let center_world = transform * vec4<f32>(meshlet.center_radius.xyz, 1.0);
    let radius_world = meshlet.center_radius.w * scale * 1.2;

    if is_in_frustum(center_world, radius_world, &view) == 0u {
        return vec4<u32>(0u);
    }

    if is_meshlet_backfacing(
        meshlet,
        object_instance,
        entity_resolved,
        center_world.xyz,
        radius_world,
        &view
    ) {
        return vec4<u32>(0u);
    }

    return vec4<u32>(object_instance_index, global_meshlet_index, meshlet.triangle_count, 1u);
}

@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let entry = evaluate_frustum_meshlet(gid.x);
    let offset = subgroupExclusiveAdd(entry.w);
    let total = subgroupAdd(entry.w);
    var base = 0u;
    if subgroupElect() && total != 0u {
        base = atomicAdd(&frustum_result.command.instance_count, total);
    }
    base = subgroupBroadcastFirst(base);
    if entry.w != 0u {
        out_visible_meshlets[base + offset].draw = entry.xyz;
    }
}
