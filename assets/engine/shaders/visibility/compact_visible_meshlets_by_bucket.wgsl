#include "common.wgsl"
#include "visibility/visibility_common.wgsl"

struct VisibilityBucketInfo {
    current_visibility_bucket: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(1) @binding(0) var<storage, read> object_instances: array<ObjectInstance>;
@group(1) @binding(1) var<storage, read> in_visible_meshlets: array<vec4<u32>>;
@group(1) @binding(2) var<storage, read> in_draw_command: array<MeshletDrawCommandNoAtomics>;
@group(1) @binding(3) var<uniform> visibility_bucket_info: VisibilityBucketInfo;
@group(1) @binding(4) var<storage, read_write> out_visible_meshlets: array<vec4<u32>>;
@group(1) @binding(5) var<storage, read_write> out_draw_command: array<MeshletDrawCommand>;

// Frustum culling carries the triangle count in z through occlusion. One
// reservation per subgroup trims padded vertices without a second meshlet fetch.
@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let visible_count = min(in_draw_command[0].instance_count, arrayLength(&in_visible_meshlets));

    var entry = vec4<u32>(0u);
    var selected = false;
    if gid.x < visible_count {
        entry = in_visible_meshlets[gid.x];
        selected = object_instances[meshlet_object_index(entry)].visibility_bucket == visibility_bucket_info.current_visibility_bucket;
    }

    let count = select(0u, 1u, selected);
    let offset = subgroupExclusiveAdd(count);
    let total = subgroupAdd(count);
    let triangles = subgroupMax(select(0u, entry.z, selected));
    var base = 0u;
    if subgroupElect() && total != 0u {
        base = atomicAdd(&out_draw_command[0].instance_count, total);
        atomicMax(&out_draw_command[0].vertex_count, triangles * 3u);
    }
    base = subgroupBroadcastFirst(base);
    if selected {
        out_visible_meshlets[base + offset] = entry;
    }
}
