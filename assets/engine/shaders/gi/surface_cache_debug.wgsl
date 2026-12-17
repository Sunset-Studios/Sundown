#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage, read> cells: array<SurfaceCacheCell>;
@group(1) @binding(2) var depth_texture: texture_2d<f32>;
@group(1) @binding(3) var normal_texture: texture_2d<f32>;
@group(1) @binding(4) var motion_texture: texture_2d<f32>;
@group(1) @binding(5) var scene_color: texture_2d<f32>;
@group(1) @binding(6) var debug_output: texture_storage_2d<rgba16float, write>;

#include "gi/surface_cache_lookup.wgsl"

@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= params.resolution) {
        return;
    }
    let pixel = vec2<i32>(gid.xy);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal.w <= 0.0 || dot(normal.xyz, normal.xyz) <= 1e-8 {
        textureStore(debug_output, pixel, textureLoad(scene_color, pixel, 0));
        return;
    }
    let position = visibility_reconstruct_corrected_position(
        coord_to_uv(pixel, params.resolution),
        depth,
        textureLoad(motion_texture, pixel, 0).z,
        u32(frame_info.view_index)
    );
    let geometric = src_receiver(pixel, params.resolution, safe_normalize(normal.xyz), depth, position, depth_texture, motion_texture).normal;
    let width = surface_cache_width(params.cell_size, u32(surface_cache_receiver_lod(position)));
    let stable = src_unjittered_position(pixel, params.resolution, position, geometric, width);
    let radiance = surface_cache_lookup(stable, surface_cache_pack_normal(geometric), MAX_HIT_DISTANCE, params.frame + 1u);
    textureStore(debug_output, pixel, vec4<f32>(radiance.rgb, 1.0));
}
