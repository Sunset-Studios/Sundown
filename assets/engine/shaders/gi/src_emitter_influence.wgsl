#include "common.wgsl"
#include "lighting_common.wgsl"
#include "gi/src_emitter_influence_common.wgsl"
@group(1) @binding(0) var<storage, read> emitters: EmissiveLightsBuffer;
@group(1) @binding(1) var<storage, read_write> influence: array<atomic<u32>>;
@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= min(emitters.header.light_count, min(65536u, arrayLength(&emitters.lights))) { return; }
    let light = emitters.lights[id.x];
    if light.normal_area.w >= 3.0 || light.radiance_weight.w <= 0.7 { return; }
    let cell = vec3<i32>(floor(light.position_radius.xyz / SRC_EMITTER_INFLUENCE_WIDTH));
    for (var i = 0u; i < 27u; i++) {
        let offset = vec3<i32>(i32(i % 3u) - 1,i32((i / 3u) % 3u) - 1,i32(i / 9u) - 1);
        let bits = src_emitter_influence_bits(cell + offset);
        atomicOr(&influence[bits.x >> 5u],1u << (bits.x & 31u));
        atomicOr(&influence[bits.y >> 5u],1u << (bits.y & 31u));
    }
}
