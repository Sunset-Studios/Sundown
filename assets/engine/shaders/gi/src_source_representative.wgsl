#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "visibility/visibility_common.wgsl"
@group(1) @binding(0) var depth_texture: texture_2d<f32>;
@group(1) @binding(1) var normal_texture: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var<storage,read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(4) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(5) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(6) var emitter_influence: texture_2d<u32>;
@group(1) @binding(7) var<storage,read_write> chart_words: array<atomic<u32>>;
@group(1) @binding(8) var entities: texture_2d<u32>;
@group(1) @binding(9) var surfaces: texture_2d<u32>;
@group(1) @binding(10) var<storage,read> transforms: array<EntityTransform>;
@group(1) @binding(11) var<storage,read> meshlets: array<MeshletRecord>;
@group(1) @binding(12) var<storage,read> meshlet_vertices: array<u32>;
@group(1) @binding(13) var<storage,read> meshlet_triangles: array<u32>;
@group(1) @binding(14) var receiver_geometry: texture_storage_2d<r32uint,write>;
#include "gi/src_source_geometry.wgsl"
#include "gi/src_source_chart_common.wgsl"
#include "gi/src_lookup.wgsl"
#include "gi/src_emitter_refinement.wgsl"
fn source_representative(position: vec3<f32>, key: u32, address: u32, chart_key: u32) {
    let coords = src_probe_coords(position,0u,key);
    let grid = vec3<i32>(floor(coords));
    let slot = src_lookup_local(0u,grid,key);
    if slot == INVALID_IDX {return;}
    let delta = fract(coords) - 0.5;
    let rank = min(254u,u32(round(dot(delta,delta) * 338.0)));
    let packed = (rank << 24u) | address;
    let rank_key = 0xffffffffu - packed;
    atomicMax(&chart_words[src_chart_primary(slot)],rank_key);
    let plane = (key >> 4u) & 3u;
    if plane != 0u {return;}
    let first = hash(chart_key) & (SRC_CHART_SLOTS - 1u);
    for (var k = 0u; k < SRC_CHART_SLOTS; k++) {
        let record = src_chart_record(slot,(first + k) & (SRC_CHART_SLOTS - 1u));
        var observed = atomicLoad(&chart_words[record]);
        if observed == 0u {
            for (var retry = 0u; retry < 4u; retry++) {
                let claim = atomicCompareExchangeWeak(&chart_words[record],0u,chart_key);
                observed = select(claim.old_value,chart_key,claim.exchanged);
                if observed != 0u {break;}
            }
        }
        if observed == chart_key {atomicMax(&chart_words[record + 1u],rank_key);return;}
        if observed == 0u {return;}
    }
}
@compute @workgroup_size(8,8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    if any(id.xy >= size) {return;}
    let pixel = vec2<i32>(id.xy);
    let depth = textureLoad(depth_texture,pixel,0).r;
    let normal = textureLoad(normal_texture,pixel,0);
    let address = id.y * size.x + id.x;
    if depth >= 1.0 || normal.w <= 0.0 || address >= 0xffffffu {textureStore(receiver_geometry,pixel,vec4<u32>(0u));return;}
    src_world_mode = params.world_mode;
    src_refinement_disabled = params._pad0 != 0u;
    let raster = visibility_reconstruct_corrected_position(coord_to_uv(pixel,size),depth,textureLoad(motion_texture,pixel,0).z,u32(frame_info.view_index));
    let shading = safe_normalize(normal.xyz);
    let exact = source_visible_surface(pixel,shading,raster,raster).normal;
    let packed_geometry = source_anchor_encode(exact);
    let chart_key = src_chart_key(raster,packed_geometry);
    textureStore(receiver_geometry,pixel,vec4<u32>(packed_geometry));
    let receiver = src_receiver(pixel,size,shading,depth,raster,depth_texture,motion_texture);
    let n = src_address_normal(normal.xyz,receiver.normal,receiver.planar);
    let position = src_probe_position(pixel,size,raster,receiver);
    let lod = src_refined_lod(src_select_lod(position,n,size.y,false),position,n);
    source_representative(position,src_leaf_key(lod.base,n,position),address,chart_key);
    if src_plane_axis(exact) < 3u {
        source_representative(raster,src_leaf_key(lod.base,exact,raster),address,chart_key);
        if lod.base < SRC_MAX_LOD && lod.blend > 0.0 {source_representative(raster,src_leaf_key(lod.base + 1u,exact,raster),address,chart_key);}
    }
    if lod.base < SRC_MAX_LOD && lod.blend > 0.0 {source_representative(position,src_leaf_key(lod.base + 1u,n,position),address,chart_key);}
    let allocated = src_refined_lod(src_select_lod(position,n,size.y,true),position,n);
    if allocated.base != lod.base {source_representative(position,src_leaf_key(allocated.base,n,position),address,chart_key);}
    if allocated.base < SRC_MAX_LOD && allocated.blend > 0.0 && (allocated.base != lod.base || lod.blend <= 0.0) {source_representative(position,src_leaf_key(allocated.base + 1u,n,position),address,chart_key);}
}
