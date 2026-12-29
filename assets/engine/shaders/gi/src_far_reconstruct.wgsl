#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var depth_texture: texture_2d<f32>;
@group(1) @binding(2) var normal_texture: texture_2d<f32>;
@group(1) @binding(3) var motion_texture: texture_2d<f32>;
@group(1) @binding(4) var albedo_texture: texture_2d<f32>;
@group(1) @binding(5) var coarse_texture: texture_2d<f32>;
@group(1) @binding(6) var output_texture: texture_storage_2d<rgba16float,write>;
@group(1) @binding(7) var fallback_queue: texture_storage_2d<r32uint,write>;
@group(1) @binding(8) var<storage,read_write> fallback_args: array<atomic<u32>>;
@group(1) @binding(9) var<storage,read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(10) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(11) var c0_direct: texture_2d<f32>;
@group(1) @binding(12) var emitter_influence: texture_2d<u32>;
#include "gi/src_lookup.wgsl"
#include "gi/src_emitter_refinement.wgsl"

#include "gi/rtgi_far_receiver_common.wgsl"
// The native receiver gathers the same C0 transport field used by the
// signed-plane cascade. Irregular and insufficiently sampled geometry
// continues through the existing sparse reconstruction and exact fallback.
fn src_far_native(pixel: vec2<i32>, size: vec2<u32>, receiver: FarReceiver) -> vec4<f32> {
    if !receiver.planar || dot(receiver.normal,receiver.geometric) <= 0.999 || receiver.lod_error > 0.001 {return vec4<f32>(0.0);}
    let address = src_address_normal(textureLoad(normal_texture,pixel,0).xyz,receiver.geometric,receiver.planar);
    if src_plane_axis(address) >= 3u {return vec4<f32>(0.0);}
    let position = src_probe_position(pixel,size,receiver.position,SrcReceiver(receiver.geometric,receiver.planar));
    let lod = src_refined_lod(src_select_lod(position,address,size.y,true),position,address);
    let key = src_leaf_key(lod.base,address,position);let plane = (key >> 4u) & 3u;let x = plane % 3u;let y = (plane + 1u) % 3u;
    let coords = src_probe_coords(position,0u,key);var base = vec3<i32>(floor(coords));base[x] = i32(floor(coords[x] - 0.5));base[y] = i32(floor(coords[y] - 0.5));
    let f = vec2<f32>(fract(coords[x] - 0.5),fract(coords[y] - 0.5));var sum = vec3<f32>(0.0);var support = 0.0;
    for (var k = 0u; k < 4u; k++) {
        var grid = base;grid[x]   += i32(k & 1u);grid[y]   += i32(k >> 1u);let slot = src_lookup_local(0u,grid,key);
        if slot == INVALID_IDX {continue;}
        let value = textureLoad(c0_direct,vec2<i32>(i32(slot % 256u),i32(slot / 256u)),0);
        if value.w <= 0.0 {continue;}
        let w = vec2<f32>(1.0) - abs(vec2<f32>(f32(k & 1u),f32(k >> 1u)) - f);
        sum   += value.rgb * w.x * w.y;support   += w.x * w.y;
    }
    if support >= 0.75 {return vec4<f32>(sum / support,2.0);}
    return vec4<f32>(0.0);
}
// A sample is accepted only when its reconstructed world point and normal
// agree with the receiver's surface. No cross-surface interpolation.
fn compatible_far_sample(index: vec2<i32>, size: vec2<u32>, receiver: FarReceiver, tolerance: f32) -> vec4<f32> {
    let sample = textureLoad(coarse_texture,index,0);
    if sample.w <= 0.0 {return vec4<f32>(0.0);}
    let p = far_sample_pixel(index,size);
    let n = textureLoad(normal_texture,p,0);
    if dot(safe_normalize(n.xyz),receiver.normal) < 0.98 {return vec4<f32>(0.0);}
    let depth = textureLoad(depth_texture,p,0).r;
    let other = visibility_reconstruct_corrected_position(coord_to_uv(p,size),depth,textureLoad(motion_texture,p,0).z,u32(frame_info.view_index));
    let delta = other - receiver.position;
    if abs(dot(delta,receiver.geometric)) > tolerance {return vec4<f32>(0.0);}
    return sample;
}
fn far_reconstruct(pixel: vec2<i32>, size: vec2<u32>, receiver: FarReceiver) -> vec4<f32> {
    let coords = (vec2<f32>(pixel) - f32(FAR_RATE / 2u)) / f32(FAR_RATE);
    let base = vec2<i32>(floor(coords));let f = fract(coords);
    let dimensions = vec2<i32>(textureDimensions(coarse_texture));
    var energy = vec3<f32>(0.0);var total = 0.0;var count = 0u;
    var lo = vec3<f32>(1e10);var hi = vec3<f32>(0.0);
    let camera = view_buffer[u32(frame_info.view_index)].view_position.xyz;
    let tolerance = max(0.005,0.002 * length(receiver.position - camera));
    for (var i = 0u; i < 4u; i++) {
        let offset = vec2<i32>(i32(i & 1u),i32(i >> 1u));
        let index = clamp(base + offset,vec2<i32>(0),dimensions - 1);
        let sample = compatible_far_sample(index,size,receiver,tolerance);
        if sample.w <= 0.0 {continue;}
        let w = vec2<f32>(1.0) - abs(vec2<f32>(offset) - f);
        let weight = w.x * w.y;
        energy += sample.rgb * weight;total += weight;
        if weight > 0.0 {count++;lo = min(lo,sample.rgb);hi = max(hi,sample.rgb);}
    }
    let components = abs(receiver.normal);
    let slope = min(components.x,min(components.y,components.z)) <= 0.0001 && max(components.x,max(components.y,components.z)) < 0.999;
    if total >= 0.5 && (receiver.planar || slope || total >= 0.95) {return vec4<f32>(energy / total,1.0);}
    // If a partial same-surface stencil independently agrees on irradiance,
    // use its normalized support instead of issuing identical visibility
    // queries on nearby curved or thin receivers.
    let agree = all(hi - lo <= vec3<f32>(0.015) + hi * 0.075);
    if count >= 2u && total >= 0.25 && agree {return vec4<f32>(energy / total,1.0);}
    // A neighboring sample can corroborate a sparse initial stencil. Keep
    // the search one coarse texel wider and reject discontinuous illumination.
    if count > 0u {
        for (var y = -1; y <= 2; y++) {
            for (var x = -1; x <= 2; x++) {
                if x >= 0 && x <= 1 && y >= 0 && y <= 1 {continue;}
                let index = base + vec2<i32>(x,y);
                if any(index < vec2<i32>(0)) || any(index >= dimensions) {continue;}
                let dist = length(vec2<f32>(index) - coords);
                if dist > 1.35 {continue;}
                let value = compatible_far_sample(index,size,receiver,tolerance);
                if value.w <= 0.0 {continue;}
                lo = min(lo,value.rgb);hi = max(hi,value.rgb);
                let w = max(0.0,1.0 - dist / 1.35) * 0.25;
                if w <= 0.0 {continue;}
                energy += value.rgb * w;total += w;count++;
            }
        }
        if count >= 2u && total >= 0.25 && all(hi - lo <= vec3<f32>(0.015) + hi * 0.075) {return vec4<f32>(energy / total,1.0);}
    }
    return vec4<f32>(0.0);
}

var<workgroup> fallback_count: atomic<u32>;
var<workgroup> fallback_base: u32;
@compute @workgroup_size(8,8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if lane == 0u {atomicStore(&fallback_count,0u);}
    workgroupBarrier();
    src_world_mode = params.world_mode;src_refinement_disabled = params._pad0 != 0u;
    let size = params.resolution;
    var rank = INVALID_IDX;
    if all(id.xy < size) {
        let pixel = vec2<i32>(id.xy);
        let receiver = far_receiver(pixel,size);
        var result = vec4<f32>(0.0);
        if receiver.valid {
            result = src_far_native(pixel,size,receiver);
            if result.w == 0.0 {result = far_reconstruct(pixel,size,receiver);if result.w > 0.0 {result.w = 3.0;}}
            if result.w == 0.0 {rank = atomicAdd(&fallback_count,1u);}
        }
        textureStore(output_texture,pixel,result);
    }
    workgroupBarrier();
    if lane == 0u {
        let n = atomicLoad(&fallback_count);
        if n > 0u {
            let start = atomicAdd(&fallback_args[0],n);
            fallback_base = start;
            let groups = (start + n + 31u) / 32u;
            atomicMax(&fallback_args[1],min(groups,32768u));
            atomicMax(&fallback_args[2],(groups + 32767u) / 32768u);
        }
    }
    workgroupBarrier();
    if rank != INVALID_IDX {
        let slot = fallback_base + rank;
        textureStore(fallback_queue,vec2<i32>(i32(slot % size.x),i32(slot / size.x)),vec4<u32>(id.y * size.x + id.x));
    }
}
