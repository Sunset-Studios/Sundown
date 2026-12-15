#include "common.wgsl"
#include "lighting_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"

@group(1) @binding(0) var<storage, read> emitters: EmissiveLightsBuffer;
@group(1) @binding(1) var<storage, read_write> reservoirs: array<atomic<u32>>;

// Each slot retains the winner of a power-weighted exponential race. The high
// half is a sortable positive float key, the low half a frame-local light index.
@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index >= min(emitters.header.light_count, arrayLength(&emitters.lights)) {
        return;
    }
    let light = emitters.lights[index];
    let cell = vec3<i32>(floor(light.position_radius.xyz / RTGI_EMITTER_CELL_SIZE));
    let bucket = rtgi_emitter_bucket(cell, RTGI_EMITTER_BUCKETS);
    let seed = hash(light.triangle.x ^ hash(light.triangle.y ^ hash(light.triangle.z ^ hash(light.triangle.w))));
    let slot = seed % RTGI_EMITTER_SLOTS;
    let random = max(uint_to_normalized_float(hash(seed ^ hash(u32(frame_info.frame_index)))), 1e-7);
    let priority = light.radiance_weight.w / -log(random);
    let key = bitcast<u32>(priority) & 0xffff0000u;
    let start = arrayLength(&reservoirs) - RTGI_EMITTER_BUCKETS * RTGI_EMITTER_SLOTS;
    atomicMax(&reservoirs[start + bucket * RTGI_EMITTER_SLOTS + slot], key | index);
}
