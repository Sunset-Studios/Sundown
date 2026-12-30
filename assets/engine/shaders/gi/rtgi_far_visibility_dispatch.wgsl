#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage,read_write> ray_work: array<RTGIRayWork>;
@group(1) @binding(2) var<storage,read_write> args: array<u32>;
@group(1) @binding(3) var<storage,read_write> fallback_args: array<u32>;
#include "gi/src_common.wgsl"
@group(1) @binding(4) var<uniform> counter0: SrcCounter;
@group(1) @binding(5) var<storage,read_write> chart_words: array<u32>;
@compute @workgroup_size(1)
fn cs() {
    fallback_args[0] = 0u;fallback_args[1] = 0u;fallback_args[2] = 1u;fallback_args[3] = 1u;
    let count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
    let valid = count > 0u && count <= RTGI_FAR_LIST_CAP;
    let native = valid && count <= 32u;
    let legacy = valid && !native;
    if native {
        let pair_base = rtgi_far_pair_base(arrayLength(&ray_work));
        var owners = 0u;
        for (var slot = 0u; slot < count; slot++) {
            let link = ray_work[pair_base + slot].a.x;
            var owner = true;
            if link > 0u && link <= count && ray_work[pair_base + link - 1u].a.x == slot + 1u {
                owner = rtgi_far_identity_before(ray_work[pair_base + slot].b,ray_work[pair_base + link - 1u].b);
            }
            if owner {
                ray_work[pair_base + owners].a.w = slot + 1u;
                owners++;
            }
        }
        ray_work[pair_base + RTGI_FAR_PAIR_RECORDS - 1u].a.w = owners;
    }
    let coarse = (params.resolution + vec2<u32>(31u,15u)) / vec2<u32>(32u,16u);
    let fine = (params.resolution + vec2<u32>(7u)) / 8u;
    args[0] = select(0u,coarse.x,legacy);args[1] = coarse.y;args[2] = 1u;
    args[3] = select(0u,fine.x,legacy);args[4] = fine.y;args[5] = 1u;
    args[6] = select(0u,32u,legacy);args[7] = 11u;args[8] = 1u;
    args[9] = select(0u,32u,legacy);args[10] = 64u;args[11] = 1u;
    args[12] = select(0u,coarse.x,legacy);args[13] = coarse.y;args[14] = 1u;
    args[15] = select(0u,fine.x,native);args[16] = fine.y;args[17] = 1u;
    args[18] = select(0u,counter0.thread_dispatch_x,native);args[19] = 1u;args[20] = 1u;
    chart_words[0] = counter0.probe_count;
    chart_words[8] = select(0u,counter0.probe_dispatch_x,native);
    chart_words[9] = counter0.probe_dispatch_y;
    chart_words[10] = counter0.probe_dispatch_z;
}
