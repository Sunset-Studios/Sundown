#if BVH_TINY_GROUP
const BVH_TRAVERSAL_WORKGROUP_SIZE = 32u;
#else
#if BVH_SMALL_GROUP
const BVH_TRAVERSAL_WORKGROUP_SIZE = 64u;
#else
const BVH_TRAVERSAL_WORKGROUP_SIZE = 128u;
#endif
#endif

const TLAS_NODE_STACK_SIZE = 32;

// BLAS traversal is nested inside TLAS traversal, so only the deeper BLAS stack moves to
// workgroup memory. Lane-interleaving keeps each wave's stack accesses bank-friendly while
// avoiding the dynamically indexed private array that commonly spills to thread-local memory.
var<workgroup> bvh_blas_node_stack: array<u32, NODE_STACK_SIZE * BVH_TRAVERSAL_WORKGROUP_SIZE>;
var<private> bvh_stack_lane: u32;

// Keep traversal state smaller than the public hit payload. Vertex indices are
// reconstructed once after traversal instead of occupying registers while a
// ray continues through the TLAS and additional BLAS candidates.
struct BVHBLASHitState {
    t_hit: f32,
    tri_id_local: u32,
    barycentrics: vec2<f32>,
    front_face: u32,
    has_hit: u32,
};

struct BVHClosestHitState {
    t_hit: f32,
    prim_store: u32,
    mesh_id: u32,
    tri_id_local: u32,
    barycentrics: vec2<f32>,
    front_face: u32,
    has_hit: u32,
};

fn make_miss_blas_hit_state(t_max: f32) -> BVHBLASHitState {
    return BVHBLASHitState(
        t_max,
        INVALID_IDX,
        vec2<f32>(0.0),
        0u,
        0u
    );
}

fn make_miss_closest_hit_state(t_max: f32) -> BVHClosestHitState {
    return BVHClosestHitState(
        t_max,
        INVALID_IDX,
        INVALID_IDX,
        INVALID_IDX,
        vec2<f32>(0.0),
        0u,
        0u
    );
}

fn finalize_closest_hit(
    hit: BVHClosestHitState,
    tlas_only: bool
) -> RayHitCompact {
    var result = make_miss_ray_hit_compact(hit.t_hit);
    result.t_hit = hit.t_hit;
    result.prim_store = hit.prim_store;
    result.mesh_id = hit.mesh_id;
    result.tri_id_local = hit.tri_id_local;
    result.barycentrics = hit.barycentrics;
    result.has_hit = hit.has_hit;

    if hit.has_hit != 0u && !tlas_only {
        let mesh_directory_entry = blas_directory[hit.mesh_id];
        let tri_base = mesh_directory_entry.first_index + hit.tri_id_local * 3u;
        result.tri_indices = vec4<u32>(
            mesh_directory_entry.first_vertex + index_buffer[tri_base + 0u],
            mesh_directory_entry.first_vertex + index_buffer[tri_base + 1u],
            mesh_directory_entry.first_vertex + index_buffer[tri_base + 2u],
            hit.front_face
        );
    }
    return result;
}

#if BVH_TRAVERSAL_COLLECT_STATS
struct BVHTraversalStats {
    tlas_aabb_tests: u32,
    blas_aabb_tests: u32,
    triangle_tests: u32,
};

var<private> bvh_traversal_stats: BVHTraversalStats;

fn bvh_reset_traversal_stats() {
    bvh_traversal_stats = BVHTraversalStats(0u, 0u, 0u);
}
#endif

fn bvh_build_local_ray(ray_world: ptr<function, Ray>, entity_resolved: u32) -> Ray {
    return build_local_ray_from_instance(
        ray_world,
        compact_transforms[entity_resolved]
    );
}

// A miss sorts last and never passes the exclusive distance limit. This lets
// both children share one near/far decision, including single-child hits.
fn bvh_entry_distance(ray: ptr<function, Ray>, node: AABB) -> f32 {
    let interval = intersect_aabb(ray, node.min.xyz, node.max.xyz);
    return select((*ray).direction_and_tmax.w, interval.x, interval.x <= interval.y);
}

// Only the two payload words survive direct descent. Keep the far child's
// index and distance together so a closer hit can prune it before a reload.
struct BVHChildPair {
    payload: vec2<f32>,
    near_t: f32,
    far_t: f32,
    far_idx: u32,
};

fn bvh_order_children(ray: ptr<function, Ray>, parent: AABB, left: AABB, right: AABB) -> BVHChildPair {
    let left_t = bvh_entry_distance(ray, left);
    let right_t = bvh_entry_distance(ray, right);
    let right_first = right_t < left_t;
    let payload = select(vec2<f32>(left.min.w, left.max.w), vec2<f32>(right.min.w, right.max.w), right_first);
    let far_idx = u32(select(parent.max.w, parent.min.w, right_first));
    return BVHChildPair(payload, min(left_t, right_t), max(left_t, right_t), far_idx);
}

// Only entries below stale_depth predate the last triangle hit. Retest those
// subtrees before descending, without adding a second workgroup stack.
fn bvh_trace_blas_closest(
    ray_local: ptr<function, Ray>,
    mesh_asset_id: u32,
    cull_backfaces: bool
) -> BVHBLASHitState {
    var result = make_miss_blas_hit_state((*ray_local).direction_and_tmax.w);

    let mesh_directory_entry = blas_directory[mesh_asset_id];
    let leaf_count = mesh_directory_entry.leaf_count;
    if leaf_count == 0u {
        return result;
    }
    let bvh2_node_count = 2u * leaf_count - 1u;
    let root_node_idx = mesh_directory_entry.bvh2_base + bvh2_node_count - 1u;

    var stack_size = 0u;
    var stale_depth = 0u;
    var current_ray = *ray_local;
    var node = blas_bvh2_nodes[root_node_idx];
    if leaf_count == 1u {
#if BVH_TRAVERSAL_COLLECT_STATS
        bvh_traversal_stats.blas_aabb_tests += 1u;
#endif
        let node_tmin = bvh_entry_distance(&current_ray, node);
        if node_tmin >= current_ray.direction_and_tmax.w { return result; }
    }

    for (;;) {
        if is_leaf(node) {
            let tri_id = u32(node.min.w);
            let tri_base = mesh_directory_entry.first_index + tri_id * 3u;
            let v0i = mesh_directory_entry.first_vertex + index_buffer[tri_base + 0u];
            let v1i = mesh_directory_entry.first_vertex + index_buffer[tri_base + 1u];
            let v2i = mesh_directory_entry.first_vertex + index_buffer[tri_base + 2u];
            let v0 = vertex_position(vertex_buffer[v0i]);
            let v1 = vertex_position(vertex_buffer[v1i]);
            let v2 = vertex_position(vertex_buffer[v2i]);
#if BVH_TRAVERSAL_COLLECT_STATS
            bvh_traversal_stats.triangle_tests += 1u;
#endif
            var triangle_hit: vec4<f32>;
            if cull_backfaces {
                triangle_hit = intersect_triangle_front_face(&current_ray, v0, v1, v2);
            } else {
                triangle_hit = intersect_triangle(&current_ray, v0, v1, v2);
            }
            let t_tri = triangle_hit.x;
            let is_better_hit = t_tri >= current_ray.origin_and_tmin.w && t_tri < current_ray.direction_and_tmax.w;
            if is_better_hit {
                result.t_hit = t_tri;
                result.barycentrics = triangle_hit.yz;
                result.tri_id_local = tri_id;
                result.front_face = u32(triangle_hit.w);
                result.has_hit = 1u;
                current_ray.direction_and_tmax.w = t_tri;
                stale_depth = stack_size;
            }
        } else {
#if BVH_TRAVERSAL_COLLECT_STATS
            bvh_traversal_stats.blas_aabb_tests += 2u;
#endif
            let children = bvh_order_children(
                &current_ray,
                node,
                blas_bvh2_nodes[u32(node.min.w)],
                blas_bvh2_nodes[u32(node.max.w)]
            );
            if children.near_t < current_ray.direction_and_tmax.w {
                if children.far_t < current_ray.direction_and_tmax.w {
                    let slot = stack_size * BVH_TRAVERSAL_WORKGROUP_SIZE + bvh_stack_lane;
                    bvh_blas_node_stack[slot] = children.far_idx;
                    stack_size++;
                }
                node.min.w = children.payload.x;
                node.max.w = children.payload.y;
                continue;
            }
        }

        for (;;) {
            if stack_size == 0u { return result; }
            stack_size--;
            let slot = stack_size * BVH_TRAVERSAL_WORKGROUP_SIZE + bvh_stack_lane;
            node = blas_bvh2_nodes[bvh_blas_node_stack[slot]];
            if stack_size >= stale_depth { break; }
            stale_depth = stack_size;
#if BVH_TRAVERSAL_COLLECT_STATS
            bvh_traversal_stats.blas_aabb_tests += 1u;
#endif
            if bvh_entry_distance(&current_ray, node) < result.t_hit { break; }
        }
    }
}

// The TLAS also needs the exact entry distance for bounds-only raycasts.
struct BVHDeferredNode {
    index: u32,
    entry: f32,
};

fn bvh_trace_closest(
    ray: ptr<function, Ray>,
    tlas_only: bool,
    cull_backfaces: bool
) -> RayHitCompact {
    var result = make_miss_closest_hit_state((*ray).direction_and_tmax.w);

    if tlas_bvh_info.bvh2_count == 0u {
        return finalize_closest_hit(result, tlas_only);
    }

    var node_stack: array<BVHDeferredNode, TLAS_NODE_STACK_SIZE>;
    var stack_size = 0u;
    var current_ray = *ray;
    var node = tlas_bvh2_bounds[tlas_bvh_info.bvh2_count - 1u];
#if BVH_TRAVERSAL_COLLECT_STATS
    bvh_traversal_stats.tlas_aabb_tests += 1u;
#endif
    var node_tmin = bvh_entry_distance(&current_ray, node);
    if node_tmin >= current_ray.direction_and_tmax.w { return finalize_closest_hit(result, tlas_only); }

    for (;;) {
        if is_leaf(node) {
            let mesh_id = u32(node.min.w);
            if mesh_id != INVALID_IDX {
                let prim_store = u32(-node.max.w - 1.0);

                if tlas_only {
                    result.t_hit = node_tmin;
                    result.prim_store = prim_store;
                    result.mesh_id = mesh_id;
                    result.has_hit = 1u;
                    current_ray.direction_and_tmax.w = result.t_hit;
                } else {
                    let entity_resolved = entity_index_lookup[prim_store];
                    var ray_local = bvh_build_local_ray(&current_ray, entity_resolved);
                    let blas_hit = bvh_trace_blas_closest(&ray_local, mesh_id, cull_backfaces);

                    if blas_hit.has_hit != 0u {
                        result.t_hit = blas_hit.t_hit;
                        result.prim_store = prim_store;
                        result.mesh_id = mesh_id;
                        result.tri_id_local = blas_hit.tri_id_local;
                        result.barycentrics = blas_hit.barycentrics;
                        result.front_face = blas_hit.front_face;
                        result.has_hit = 1u;
                        current_ray.direction_and_tmax.w = result.t_hit;
                    }
                }
            }
        } else {
#if BVH_TRAVERSAL_COLLECT_STATS
            bvh_traversal_stats.tlas_aabb_tests += 2u;
#endif
            let children = bvh_order_children(
                &current_ray,
                node,
                tlas_bvh2_bounds[u32(node.min.w)],
                tlas_bvh2_bounds[u32(node.max.w)]
            );
            if children.near_t < current_ray.direction_and_tmax.w {
                if children.far_t < current_ray.direction_and_tmax.w {
                    node_stack[stack_size] = BVHDeferredNode(children.far_idx, children.far_t);
                    stack_size++;
                }
                node_tmin = children.near_t;
                node.min.w = children.payload.x;
                node.max.w = children.payload.y;
                continue;
            }
        }

        for (;;) {
            if stack_size == 0u { return finalize_closest_hit(result, tlas_only); }
            stack_size--;
            let deferred = node_stack[stack_size];
            node_tmin = deferred.entry;
            if node_tmin < result.t_hit {
                node = tlas_bvh2_bounds[deferred.index];
                break;
            }
        }
    }
}

#if BVH_ANY_WITNESS
// Private to the far projected-light variant. An actual tested triangle
// is a conservative occlusion witness for subsequent coherent shadow rays.
var<private> bvh_any_witness_vertices: vec3<u32>;
var<private> bvh_any_witness_entity: u32;
var<private> bvh_any_witness_mesh: u32;
var<private> bvh_any_witness_triangle: u32;
#endif

fn bvh_trace_blas_any(
    ray_local: ptr<function, Ray>,
    mesh_asset_id: u32,
) -> bool {
    let mesh_directory_entry = blas_directory[mesh_asset_id];
    let leaf_count = mesh_directory_entry.leaf_count;
    if leaf_count == 0u {
        return false;
    }
    let bvh2_node_count = 2u * leaf_count - 1u;
    let root_node_idx = mesh_directory_entry.bvh2_base + bvh2_node_count - 1u;

    var stack_size = 0u;
    var node = blas_bvh2_nodes[root_node_idx];

    for (;;) {
        if is_leaf(node) {
            let tri_id = u32(node.min.w);
            let tri_base = mesh_directory_entry.first_index + tri_id * 3u;
            let v0i = mesh_directory_entry.first_vertex + index_buffer[tri_base + 0u];
            let v1i = mesh_directory_entry.first_vertex + index_buffer[tri_base + 1u];
            let v2i = mesh_directory_entry.first_vertex + index_buffer[tri_base + 2u];
            let v0 = vertex_position(vertex_buffer[v0i]);
            let v1 = vertex_position(vertex_buffer[v1i]);
            let v2 = vertex_position(vertex_buffer[v2i]);
#if BVH_TRAVERSAL_COLLECT_STATS
            bvh_traversal_stats.triangle_tests += 1u;
#endif
            if intersect_triangle_any(ray_local, v0, v1, v2) {
#if BVH_ANY_WITNESS
                bvh_any_witness_vertices = vec3<u32>(v0i,v1i,v2i);
                bvh_any_witness_mesh = mesh_asset_id;
                bvh_any_witness_triangle = tri_id;
#endif
                return true;
            }
        } else {
#if BVH_TRAVERSAL_COLLECT_STATS
            bvh_traversal_stats.blas_aabb_tests += 2u;
#endif
            let children = bvh_order_children(
                ray_local,
                node,
                blas_bvh2_nodes[u32(node.min.w)],
                blas_bvh2_nodes[u32(node.max.w)]
            );
            if children.near_t < (*ray_local).direction_and_tmax.w {
                if children.far_t < (*ray_local).direction_and_tmax.w {
                    let slot = stack_size * BVH_TRAVERSAL_WORKGROUP_SIZE + bvh_stack_lane;
                    bvh_blas_node_stack[slot] = children.far_idx;
                    stack_size++;
                }
                node.min.w = children.payload.x;
                node.max.w = children.payload.y;
                continue;
            }
        }

        if stack_size == 0u { return false; }
        stack_size--;
        let slot = stack_size * BVH_TRAVERSAL_WORKGROUP_SIZE + bvh_stack_lane;
        node = blas_bvh2_nodes[bvh_blas_node_stack[slot]];
    }
}

fn bvh_trace_any(ray: ptr<function, Ray>) -> bool {
    if tlas_bvh_info.bvh2_count == 0u {
        return false;
    }

    var node_stack: array<u32, TLAS_NODE_STACK_SIZE>;
    var stack_size = 0u;
    var node = tlas_bvh2_bounds[tlas_bvh_info.bvh2_count - 1u];
#if BVH_TRAVERSAL_COLLECT_STATS
    bvh_traversal_stats.tlas_aabb_tests += 1u;
#endif
    let node_tmin = bvh_entry_distance(ray, node);
    if node_tmin >= (*ray).direction_and_tmax.w { return false; }

    for (;;) {
        if is_leaf(node) {
            let mesh_id = u32(node.min.w);
            if mesh_id != INVALID_IDX {
                let prim_store = u32(-node.max.w - 1.0);
                let entity_resolved = entity_index_lookup[prim_store];
                var ray_local = bvh_build_local_ray(ray, entity_resolved);

                if bvh_trace_blas_any(&ray_local, mesh_id) {
#if BVH_ANY_WITNESS
                    bvh_any_witness_entity = entity_resolved;
#endif
                    return true;
                }
            }
        } else {
#if BVH_TRAVERSAL_COLLECT_STATS
            bvh_traversal_stats.tlas_aabb_tests += 2u;
#endif
            let children = bvh_order_children(
                ray,
                node,
                tlas_bvh2_bounds[u32(node.min.w)],
                tlas_bvh2_bounds[u32(node.max.w)]
            );
            if children.near_t < (*ray).direction_and_tmax.w {
                if children.far_t < (*ray).direction_and_tmax.w {
                    node_stack[stack_size] = children.far_idx;
                    stack_size++;
                }
                node.min.w = children.payload.x;
                node.max.w = children.payload.y;
                continue;
            }
        }

        if stack_size == 0u { return false; }
        stack_size--;
        node = tlas_bvh2_bounds[node_stack[stack_size]];
    }
}

fn trace_ray_closest(ray: ptr<function, Ray>) -> RayHitCompact {
    return bvh_trace_closest(ray, false, false);
}

fn trace_ray_closest_front_faces(ray: ptr<function, Ray>) -> RayHitCompact {
    return bvh_trace_closest(ray, false, true);
}

fn trace_ray_closest_tlas(ray: ptr<function, Ray>, tlas_only: bool) -> RayHitCompact {
    return bvh_trace_closest(ray, tlas_only, false);
}

fn trace_ray_any(ray: ptr<function, Ray>) -> bool {
    return bvh_trace_any(ray);
}
