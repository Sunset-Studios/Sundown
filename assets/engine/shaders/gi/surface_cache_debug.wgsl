#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "visibility/visibility_position_correction.wgsl"

@group(1) @binding(0) var<uniform> surface_cache_params: SurfaceCacheParams;
@group(1) @binding(1) var<storage, read> surface_cache: array<SurfacePatchReadOnly>;
@group(1) @binding(2) var<storage, read> surface_cache_sh: array<u32>;
@group(1) @binding(3) var depth_texture: texture_2d<f32>;
@group(1) @binding(4) var gbuffer_normal: texture_2d<f32>;
@group(1) @binding(5) var scene_color: texture_2d<f32>;
@group(1) @binding(6) var output_debug: texture_storage_2d<rgba16float, write>;
@group(1) @binding(7) var<storage, read> surface_cache_hashmap: array<HashMapEntry>;
@group(1) @binding(8) var motion_texture: texture_2d<f32>;

#include "gi/surface_cache_lookup.wgsl"

// Displays the single cache patch addressed by the current surface. Unlike
// surface_cache_resolve, this deliberately performs no neighboring-cell lookup or
// geometry or LOD weighting, exposing the raw spatial cache population.
@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = textureDimensions(output_debug);
    if gid.x >= resolution.x || gid.y >= resolution.y {
        return;
    }

    let pixel_coord = vec2<i32>(gid.xy);
    let normal_data = textureLoad(gbuffer_normal, pixel_coord, 0);
    let depth = textureLoad(depth_texture, pixel_coord, 0).r;
    if depth >= 1.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
        textureStore(output_debug, pixel_coord, textureLoad(scene_color, pixel_coord, 0));
        return;
    }

    let view_index = u32(frame_info.view_index);
    let normal = safe_normalize(normal_data.xyz);
    let position = visibility_reconstruct_corrected_position(
        coord_to_uv(pixel_coord, resolution),
        depth,
        textureLoad(motion_texture, pixel_coord, 0).z,
        view_index
    );
    let lookup_context = surface_cache_lookup_context(position, normal);
    let cell_exponent = surface_cache_cell_exponent(
        position,
        surface_cache_params
    );
    let descriptor_position = surface_cache_quantize_position(
        position,
        lookup_context.receiver_normal,
        cell_exponent,
        surface_cache_params
    );
    let directional_bin = surface_cache_directional_bin(normal);
    let patch_index = surface_cache_find_patch(
        descriptor_position,
        directional_bin,
        cell_exponent,
        lookup_context.hash_capacity,
        lookup_context.hash_search_count
    );

    var cached_radiance = vec3<f32>(0.0);
    if patch_index >= 0 {
        cached_radiance = max(
            sh_l1_rgb_calculate_irradiance(
                surface_cache_sh_patch_read_only(
                    &surface_cache_sh,
                    u32(patch_index)
                ),
                normal
            ),
            vec3<f32>(0.0)
        ) * (surface_cache_params.indirect_boost / PI);
    }

    textureStore(
        output_debug,
        pixel_coord,
        vec4<f32>(safe_clamp_vec3_max(cached_radiance, SURFACE_CACHE_MAX_RADIANCE), 1.0)
    );
}
