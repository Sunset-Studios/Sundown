#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_world_packet_common.wgsl"
#include "visibility/visibility_common.wgsl"
@group(1) @binding(0) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(1) var<storage,read> world_anchors: array<vec4<f32>>;
@group(1) @binding(2) var<storage,read_write> chart_words: array<atomic<u32>>;
@group(1) @binding(3) var<uniform> count0: SrcCounter;
@group(1) @binding(4) var depth_texture: texture_2d<f32>;
@group(1) @binding(5) var normal_texture: texture_2d<f32>;
@group(1) @binding(6) var motion_texture: texture_2d<f32>;
@group(1) @binding(7) var albedo_texture: texture_2d<f32>;
@group(1) @binding(8) var entities: texture_2d<u32>;
@group(1) @binding(9) var surfaces: texture_2d<u32>;
@group(1) @binding(10) var<storage,read> transforms: array<EntityTransform>;
@group(1) @binding(11) var<storage,read> meshlets: array<MeshletRecord>;
@group(1) @binding(12) var<storage,read> meshlet_vertices: array<u32>;
@group(1) @binding(13) var<storage,read> meshlet_triangles: array<u32>;
@group(1) @binding(14) var output_texture: texture_storage_2d<rgba32uint,write>;
#include "gi/src_source_geometry.wgsl"
#include "gi/src_source_chart_common.wgsl"
fn source_write_anchor(index: u32, result: vec4<u32>) {
    textureStore(output_texture,vec2<i32>(i32(index % 256u),i32(index / 256u)),result);
}
fn source_anchor_from_rank(rank: u32, probe: SrcProbe) -> vec4<u32> {
    let address = (0xffffffffu - rank) & 0xffffffu;
    let size = textureDimensions(depth_texture);
    let pixel = vec2<i32>(i32(address % size.x),i32(address / size.x));
    let depth = textureLoad(depth_texture,pixel,0).r;
    let shading = safe_normalize(textureLoad(normal_texture,pixel,0).xyz);
    let p = visibility_reconstruct_corrected_position(coord_to_uv(pixel,size),depth,textureLoad(motion_texture,pixel,0).z,u32(frame_info.view_index));
    let lod_error = max(0.0,-textureLoad(albedo_texture,pixel,0).w);
    let surf = source_visible_surface(pixel,shading,p,src_world_point(probe,0u));
    if dot(surf.normal,surf.normal) > 0.5 {return vec4<u32>(bitcast<vec3<u32>>(surf.point + surf.normal * lod_error),source_anchor_encode(surf.normal));}
    return vec4<u32>(0u);
}
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    let local = index;
    if local >= min(count0.probe_count,SRC_MAX_PROBES_0) {return;}
    let probe = probes[index];
    let anchor = world_anchors[index];
    let n = src_world_normal(probe.lod);
    var result = vec4<u32>(0u);
    var rank = 0u;
    if anchor.w > 0.0 {result = vec4<u32>(bitcast<vec3<u32>>(anchor.xyz),source_anchor_encode(n));} else {
        rank = atomicLoad(&chart_words[src_chart_primary(local)]);
        if rank != 0u {result = source_anchor_from_rank(rank,probe);}
    }
    source_write_anchor(index,result);
    let plane = (probe.lod >> 4u) & 3u;
    if plane != 0u {return;}
    for (var k = 0u; k < SRC_CHART_SLOTS; k++) {
        let record = src_chart_record(local,k);
        let rep = atomicLoad(&chart_words[record + 1u]);
        if rep == 0u {continue;}
        if rep == rank && result.w != 0u {atomicStore(&chart_words[record + 2u],local + 1u);continue;}
        let packed = source_anchor_from_rank(rep,probe);
        if packed.w == 0u {continue;}
        if result.w != 0u {
            let primary_n = src_chart_normal(result.w);
            let chart_n = src_chart_normal(packed.w);
            let delta = bitcast<vec3<f32>>(packed.xyz) - bitcast<vec3<f32>>(result.xyz);
            if dot(primary_n,chart_n) > 0.98 && abs(dot(delta,primary_n)) < 0.01 && abs(dot(delta,chart_n)) < 0.01 {
                atomicStore(&chart_words[record + 2u],local + 1u);continue;
            }
        }
        let extra = atomicAdd(&chart_words[0],1u);
        if extra >= SRC_MAX_PROBES_0 {continue;}
        source_write_anchor(extra,packed);
        atomicMax(&chart_words[8],(extra + 2u) / 2u);
        if packed.w != 0u {atomicStore(&chart_words[record + 2u],extra + 1u);}
    }
}
