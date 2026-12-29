#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage,read> ray_work: array<RTGIRayWork>;
@group(1) @binding(2) var<storage,read_write> args: array<u32>;
@group(1) @binding(3) var<storage,read_write> fallback_args: array<u32>;
@compute @workgroup_size(1)
fn cs() {
    fallback_args[0] = 0u;fallback_args[1] = 0u;fallback_args[2] = 1u;fallback_args[3] = 1u;
    let count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
    let valid = count > 0u && count <= RTGI_FAR_LIST_CAP;
    let coarse = (params.resolution + vec2<u32>(31u,15u)) / vec2<u32>(32u,16u);
    let fine = (params.resolution + vec2<u32>(7u)) / 8u;
    args[0] = select(0u,coarse.x,valid);args[1] = coarse.y;args[2] = 1u;
    args[3] = select(0u,fine.x,valid);args[4] = fine.y;args[5] = 1u;
    args[6] = select(0u,32u,valid);args[7] = 11u;args[8] = 1u;
    args[9] = select(0u,32u,valid);args[10] = 64u;args[11] = 1u;
}
