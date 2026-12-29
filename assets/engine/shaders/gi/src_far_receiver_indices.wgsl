#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_far_probe_common.wgsl"
@group(1) @binding(0) var depth_texture: texture_2d<f32>;
@group(1) @binding(1) var normal_texture: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var<storage,read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(4) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(5) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(6) var emitter_influence: texture_2d<u32>;
@group(1) @binding(7) var probe_indices: texture_storage_2d<rgba32uint,write>;
@group(1) @binding(8) var c0_indices: texture_storage_2d<rgba32uint,write>;
@group(1) @binding(9) var<storage,read_write> c0_demand: array<atomic<u32>>;
#include "gi/src_lookup.wgsl"
#include "gi/src_emitter_refinement.wgsl"
@compute @workgroup_size(8,8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(depth_texture);let coarse = (size + vec2<u32>(3u)) / 4u;
    if any(id.xy >= coarse) {return;}
    let pixel = min(vec2<i32>(id.xy) * 4 + 2,vec2<i32>(size) - 1);
    let depth = textureLoad(depth_texture,pixel,0).r;let n = textureLoad(normal_texture,pixel,0);
    var key = INVALID_IDX;var position = vec3<f32>(0.0);var eligible = false;
    src_world_mode = params.world_mode;src_refinement_disabled = params._pad0 != 0u;
    if depth < 1.0 && n.w > 0.0 && dot(n.xyz,n.xyz) > 1e-8 {
        let correction = textureLoad(motion_texture,pixel,0).z;
        let raster = visibility_reconstruct_corrected_position(coord_to_uv(pixel,size),depth,correction,u32(frame_info.view_index));
        let receiver = src_receiver(pixel,size,safe_normalize(n.xyz),depth,raster,depth_texture,motion_texture);
        let address = src_address_normal(n.xyz,receiver.normal,receiver.planar);eligible = receiver.planar && dot(receiver.normal,safe_normalize(n.xyz)) > 0.999;
        position = src_probe_position(pixel,size,raster,receiver);
        let lod = src_refined_lod(src_select_lod(position,address,size.y,true),position,address);
        if src_plane_axis(address) < 3u {key = src_leaf_key(lod.base,address,position);}
    }
    var c0 = vec4<u32>(INVALID_IDX);var weights = vec4<f32>(0.0);
    if key != INVALID_IDX {
        let plane = (key >> 4u) & 3u;let x = plane % 3u;let y = (plane + 1u) % 3u;
        let coords = src_probe_coords(position,0u,key);var base = vec3<i32>(floor(coords));base[x] = i32(floor(coords[x] - 0.5));base[y] = i32(floor(coords[y] - 0.5));
        let f = vec2<f32>(fract(coords[x] - 0.5),fract(coords[y] - 0.5));
        for (var k = 0u; k < 4u; k++) {
            var grid = base;grid[x] += i32(k & 1u);grid[y] += i32(k >> 1u);
            c0[k] = src_lookup_local(0u,grid,key);
            if eligible && c0[k] != INVALID_IDX {atomicOr(&c0_demand[c0[k] >> 5u],1u << (c0[k] & 31u));}
            let w = vec2<f32>(1.0) - abs(vec2<f32>(f32(k & 1u),f32(k >> 1u)) - f);weights[k] = w.x * w.y;
        }
    }
    textureStore(c0_indices,vec2<i32>(i32(id.x * 2u),i32(id.y)),c0);
    textureStore(c0_indices,vec2<i32>(i32(id.x * 2u + 1u),i32(id.y)),bitcast<vec4<u32>>(weights));
    for (var level = 1u; level <= 3u; level++) {
        var result = vec4<u32>(INVALID_IDX);
        if key != INVALID_IDX {
            let plane = (key >> 4u) & 3u;
            let x = plane % 3u;let y = (plane + 1u) % 3u;
            let coords = src_probe_coords(position,level,key);
            var base = vec3<i32>(floor(coords));base[x] = i32(floor(coords[x] - 0.5));base[y] = i32(floor(coords[y] - 0.5));
            for (var k = 0u; k < 4u; k++) {
                var grid = base;grid[x] += i32(k & 1u);grid[y] += i32(k >> 1u);
                let slot = src_lookup_local(level,grid,key);
                if slot != INVALID_IDX {result[k] = src_far_upper_index(level,slot);}
            }
        }
        textureStore(probe_indices,vec2<i32>(i32(id.x * 3u + level - 1u),i32(id.y)),result);
    }
}
