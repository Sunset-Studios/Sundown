#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var sparse_samples: texture_2d<f32>;
@group(1) @binding(2) var output_texture: texture_storage_2d<rgba16float, write>;

// Expose actual primary observations at their sampled G-buffer pixels.
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= params.resolution) { return; }
    let tile = id.xy / 2u;
    let phase = ptgi_sample_phase(tile, params);
    let anchor = min(tile * 2u + vec2<u32>(phase & 1u, phase >> 1u), params.resolution - 1u);
    let sample = select(vec4<f32>(0.0), textureLoad(sparse_samples, vec2<i32>(tile), 0), all(id.xy == anchor));
    textureStore(output_texture, vec2<i32>(id.xy), sample);
}
