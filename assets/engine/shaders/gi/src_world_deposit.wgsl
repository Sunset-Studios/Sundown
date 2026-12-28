#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
@group(1) @binding(0) var<uniform> batch: RTGIBatch;
@group(1) @binding(1) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage,read> counter: SrcCounter;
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
    let packet_slot = first_slot + id.x / dirs;
    let bin = id.x % dirs;
    let first = (id.x / dirs) * rays;
    if first >= batch.size || packet_slot >= min(counter.probe_count,src_max_probes(stage.level)) {return;}
    let probe_index = src_probe_offset(stage.level)+packet_slot;
    if anchors[probe_index].w == 0.0 {return;}
    let probe = probes[probe_index];
    let normal = src_world_normal(probe.lod);
    // Map this direction bin back to its undirected ordinal. Opposite
    // directions share the folded domain; a normal-facing bin has one ray.
    // The direct index mapping below uses the exact Morton bits of the
    // canonical nested hemisphere stratum instead of searching all rays.
    let half = dirs / 2u;
    let canonical = bin % half;
    var ordinal = 0u;
    // Convert bin Morton azimuth/polar into the bit-reversed ticket rank.
    let n = 2u + stage.level;
    var azimuth = 0u;
    var polar = 0u;
    for (var k=0u;k<n;k++) {
        azimuth |= ((canonical >> (2u*k)) & 1u) << k;
        polar |= ((canonical >> (2u*k+1u)) & 1u) << k;
    }
    for (var k=0u;k<n;k++) {
        ordinal |= ((azimuth >> (n-1u-k)) & 1u) << (2u*k);
        ordinal |= ((polar >> (n-1u-k)) & 1u) << (2u*k+1u);
    }
    let direction = src_stratified_direction(src_world_direction_index(probe.lod,ordinal,stage.level),normal);
    let mapped = src_dir_index(src_encode_sphere(direction),stage.level);
    // The antipodal counterpart flips polar bins; try the reversed polar
    // ordinal when the folded sample arrived from the opposite half.
    let local_index = first + ordinal;
    var selected = local_index;
    var found = mapped == bin;
    if !found {
        var flip = 0u;
        for (var k=0u;k<n;k++) {flip |= 1u << (2u*k+1u);}
        let other = ordinal ^ flip;
        let other_dir = src_stratified_direction(src_world_direction_index(probe.lod,other,stage.level),normal);
        if src_dir_index(src_encode_sphere(other_dir),stage.level) == bin {
            selected = first + other; found = true;
        }
    }
    if stage.level == 0u && bin == 0u {
        var guide=vec3<f32>(0.0);
        for(var j=0u;j<rays;j++) {guide+=bitcast<vec3<f32>>(ray_work[batch.size+first+j].a.xyz);}
        cascade[SRC_GUIDED_OFFSET+packet_slot]=vec4<u32>(vec3<u32>(clamp(guide,vec3<f32>(0.0),vec3<f32>(f32(rays)*SRC_MAX_RADIANCE))*SRC_RADIANCE_SCALE),rays);
    }
    let out_index = packet_slot * dirs + bin;
    if !found {cascade[out_index]=vec4<u32>(0u);return;}
    let sample = ray_work[selected];
    if ((sample.b.w & SURFACE_CACHE_FRAME_MASK) == 0u) {return;}
    let hit_distance = bitcast<f32>(ray_work[batch.size+selected].a.w);
    // A continuation is evidence only when this same world ray actually
    // reached the interval. A closer opaque hit cannot observe its far cone.
    let t0 = src_interval_limit(src_parent_lod(probe.lod));
    let near = t0 * exp2(f32(2u*(max(stage.level,1u)-1u)));
    let far = min(t0 * exp2(f32(2u*stage.level)),params.max_ray_length);
    if stage.level > 0u && hit_distance <= near {cascade[out_index]=vec4<u32>(0u);return;}
    let terminal = stage.level == 3u || far >= params.max_ray_length;
    let passed = !terminal && hit_distance > far;
    let rgb = select(vec3<f32>(0.0),bitcast<vec3<f32>>(sample.b.xyz),!passed);
    cascade[out_index] = vec4<u32>(vec3<u32>(clamp(rgb,vec3<f32>(0.0),vec3<f32>(SRC_MAX_RADIANCE))*SRC_RADIANCE_SCALE),select(1u,0x10001u,passed));

}
