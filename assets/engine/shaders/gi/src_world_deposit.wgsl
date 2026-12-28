#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
@group(1) @binding(0) var<uniform> batch: RTGIBatch;
@group(1) @binding(1) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage,read> packets: array<u32>;
@group(1) @binding(3) var<storage,read> anchors: array<vec4<f32>>;
@group(1) @binding(4) var<storage,read> ray_work: array<RTGIRayWork>;
@group(1) @binding(5) var<storage,read_write> cascade: array<vec4<u32>>;
@group(1) @binding(6) var<uniform> stage: SrcStageParams;
@group(1) @binding(7) var<uniform> params: SurfaceCacheParams;
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let rays = src_world_packet_rays(stage.level);
    let dirs = stage.dirs;
    // Every packet owns a disjoint set of angular slots. Dispatch twice
    // as many lanes as rays to clear opposite-facing bins.
    let first_slot = batch.start / rays;
    let packet = first_slot + id.x / dirs;
    let bin = id.x % dirs;
    let first = (id.x / dirs) * rays;
    if first >= batch.size || packet >= min(packets[0],src_max_probes(stage.level)) {return;}
    let packet_slot = packets[packet + 1u];
    let probe_index = src_probe_offset(stage.level) + packet_slot;
    if anchors[probe_index].w == 0.0 {return;}
    let probe = probes[probe_index];
    let half = dirs / 2u;
    let opposite = bin >= half;
    let canonical = (bin & (half - 1u)) ^ select(0u,(half - 1u) & 0xaaaaaaaau,opposite);
    let found = src_world_fold(probe.lod,canonical,stage.level) == opposite;
    let selected = first + src_world_reverse_digits(canonical,stage.level);
    if stage.level == 0u && bin == 0u {
        var guide = vec3<f32>(0.0);
        for (var j = 0u; j < rays; j++) {guide   += bitcast<vec3<f32>>(ray_work[batch.size + first + j].a.xyz);}
        cascade[SRC_GUIDED_OFFSET + packet_slot] = vec4<u32>(vec3<u32>(clamp(guide,vec3<f32>(0.0),vec3<f32>(f32(rays) * SRC_MAX_RADIANCE)) * SRC_RADIANCE_SCALE),rays);
    }
    let out_index = packet_slot * dirs + bin;
    if !found {cascade[out_index] = vec4<u32>(0u);return;}
    let sample = ray_work[selected];
    let sample_lease = sample.b.w & SURFACE_CACHE_FRAME_MASK;
    if sample_lease == 0u {return;}
    let hit_distance = bitcast<f32>(ray_work[batch.size + selected].a.w);
    // A continuation is evidence only when this same world ray actually
    // reached the interval. A closer opaque hit cannot observe its far cone.
    let t0 = src_interval_limit(src_parent_lod(probe.lod));
    let near = t0 * exp2(f32(2u * (max(stage.level,1u) - 1u)));
    let far = min(t0 * exp2(f32(2u * stage.level)),params.max_ray_length);
    if stage.level > 0u && hit_distance <= near {cascade[out_index] = vec4<u32>(0u);return;}
    let terminal = stage.level == 3u || far >= params.max_ray_length;
    let passed = !terminal && hit_distance > far;
    let rgb = select(vec3<f32>(0.0),bitcast<vec3<f32>>(sample.b.xyz),!passed);
    cascade[out_index] = vec4<u32>(vec3<u32>(clamp(rgb,vec3<f32>(0.0),vec3<f32>(SRC_MAX_RADIANCE)) * SRC_RADIANCE_SCALE),select(1u,0x10001u,passed));
}
