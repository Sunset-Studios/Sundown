#define BVH_TINY_GROUP
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage,read> ray_work: array<RTGIRayWork>;
@group(1) @binding(2) var<storage,read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(3) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(4) var<storage,read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(5) var<storage,read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(6) var<storage,read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(7) var<storage,read> index_buffer: array<u32>;
@group(1) @binding(8) var<storage,read> entity_index_lookup: array<u32>;
@group(1) @binding(9) var<storage,read> emitters: EmissiveLightsBuffer;
@group(1) @binding(10) var anchors: texture_2d<u32>;
@group(1) @binding(11) var output_field: texture_storage_2d<r32uint,write>;
#include "gi/src_source_common.wgsl"
var<workgroup> values: array<u32,32>;

fn source_visible(origin: vec3<f32>, delta: vec3<f32>) -> bool {
    let distance = length(delta);
    if distance <= 0.0001 || distance > params.max_ray_length {return false;}
    var ray = rtgi_ray(origin,delta / distance,distance * 0.9999);
    return !trace_ray_any(&ray);
}

// At a native C0 chart the visibility segment must originate at that chart.
// A translated parent ray, even a clear one, cannot prove this segment clear.
// Two source masks share one word. A valid chart supplies all 16 samples.
@compute @workgroup_size(32)
fn cs(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = group.x * 2u + group.y;
    let count = src_source_owner_count();
    if index >= SRC_MAX_PROBES_0 || count == 0u {return;}
    let packed = textureLoad(anchors,src_source_anchor_coord(index),0);
    let pos = bitcast<vec3<f32>>(packed.xyz);
    let normal = src_source_anchor_normal(packed.w);
    let origin = rtgi_origin(pos,normal,0.0);
    bvh_stack_lane = lane;
    let sample = lane & 15u;
    for (var base = 0u; base < count; base     += 2u) {
        let slot = base + (lane >> 4u);
        var clear = false;
        if packed.w != 0u && slot < count {
            let source = src_source_geometry(src_source_owner_slot(slot),origin);
            if source.owner {
                let delta = src_source_point(source,sample).xyz;
                if dot(normal,delta) > 0.0 && dot(source.light.normal_area.xyz,delta) < 0.0 {
                    clear = source_visible(origin,delta);
                }
            }
        }
        values[lane] = select(0u,1u << lane,clear);
        workgroupBarrier();
        if lane == 0u {
            var field = 0u;
            for (var i = 0u; i < 32u; i++) {field     |= values[i];}
            textureStore(output_field,src_source_coord(index,base),vec4<u32>(field));
        }
        workgroupBarrier();
    }
}
