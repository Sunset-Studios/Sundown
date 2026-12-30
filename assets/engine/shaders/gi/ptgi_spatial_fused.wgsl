#define BVH_SMALL_GROUP
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/ptgi_spatial_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var receivers: texture_2d<u32>;
@group(1) @binding(2) var guides: texture_2d<u32>;
@group(1) @binding(3) var endpoints: texture_2d<u32>;
@group(1) @binding(4) var secondary: texture_2d<f32>;
@group(1) @binding(5) var<storage, read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(6) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(7) var<storage, read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(8) var<storage, read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(9) var<storage, read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(10) var<storage, read> index_buffer: array<u32>;
@group(1) @binding(11) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(12) var base_texture: texture_2d<f32>;
@group(1) @binding(13) var output_texture: texture_storage_2d<rgba16float, write>;
@group(1) @binding(14) var prior_moments: texture_2d<f32>;
@group(1) @binding(15) var prior_history: texture_2d<f32>;
@group(1) @binding(16) var motion_texture: texture_2d<f32>;

var<workgroup> group_receivers: array<vec4<u32>, 64>;
var<workgroup> group_guides: array<u32, 64>;
var<workgroup> group_noise: array<u32, 64>;
var<workgroup> group_endpoints: array<vec4<u32>, 64>;
var<workgroup> group_secondary: array<vec4<f32>, 64>;
var<workgroup> group_eligible: array<u32, 64>;
var<workgroup> group_densities: array<vec2<f32>, 256>;

// Allocate reconnection work using only information from before the current
// ray draw. Pair/group membership cannot depend on the sampled endpoint.
fn ptgi_prior_noise_level(pixel: vec2<i32>) -> u32 {
    if any(textureDimensions(prior_moments) != params.resolution) { return 2u; }
    let motion = textureLoad(motion_texture, pixel, 0).xy;
    let previous_uv = coord_to_uv(pixel, params.resolution) + motion * vec2<f32>(-0.5, 0.5);
    if any(previous_uv < vec2<f32>(0.0)) || any(previous_uv >= vec2<f32>(1.0)) { return 2u; }
    let p = vec2<i32>(previous_uv * vec2<f32>(params.resolution));
    let history = textureLoad(prior_history, p, 0);
    if history.w < 4.0 { return 2u; }
    let moments = textureLoad(prior_moments, p, 0).xy;
    let noise = sqrt(max(moments.y, 0.0)) / max(moments.x, 0.025);
    return select(select(1u, 2u, noise > 0.25), 4u, noise > 0.65);
}

fn group_lane(lane: u32, sample: u32, count: u32, vertical: bool) -> u32 {
    if count == 2u { return lane ^ select(0u, select(4u, 32u, vertical), sample != 0u); }
    return lane ^ ((sample & 1u) * 4u) ^ ((sample >> 1u) * 32u);
}

fn group_count(lane: u32, vertical: bool) -> u32 {
    let anchor = lane & ~36u;
    let a = group_receivers[anchor];
    var four = group_guides[anchor] != 0u;
    var high = u32(group_noise[anchor] == 4u);
    for (var j = 1u; j < 4u; j++) {
        let other = group_lane(anchor, j, 4u, vertical);
        four = four && group_guides[other] != 0u && ptgi_spatial_pair_valid(a, group_receivers[other]);
        high   += u32(group_noise[other] == 4u);
    }
    if four && high >= 2u { return 4u; }
    let other = group_lane(lane, 1u, 2u, vertical);
    return select(1u, 2u, group_guides[lane] != 0u && group_guides[other] != 0u && max(group_noise[lane], group_noise[other]) >= 2u && ptgi_spatial_pair_valid(group_receivers[lane], group_receivers[other]));
}

fn group_endpoint_eligible(lane: u32, count: u32, vertical: bool) -> bool {
    let sample = group_secondary[lane];
    if count < 2u || sample.w == 0.0 || all(sample.rgb <= vec3<f32>(0.0)) { return false; }
    if sample.w < 0.0 { return true; }
    let a = group_receivers[lane];
    let endpoint = group_endpoints[lane];
    for (var j = 1u; j < count; j++) {
        let other = group_lane(lane, j, count, vertical);
        if !ptgi_spatial_surface_reusable(a, group_receivers[other], endpoint, params) { return false; }
    }
    return true;
}

fn group_reconnect(lane: u32, source: u32) -> vec2<f32> {
    let a = group_receivers[lane];
    let endpoint = group_endpoints[source];
    let sky = group_secondary[source].w < 0.0;
    let geometry = ptgi_spatial_geometry(a, endpoint, sky);
    if geometry.x <= 0.0 { return vec2<f32>(0.0); }
    let origin = bitcast<vec3<f32>>(a.xyz);
    let delta = select(bitcast<vec3<f32>>(endpoint.xyz) - origin, bitcast<vec3<f32>>(endpoint.xyz), sky);
    let direction = safe_normalize(delta);
    let distance = select(geometry.y - max(0.0001, geometry.y * 0.000002), params.max_ray_length, sky);
    if distance <= RTGI_RAY_BIAS { return vec2<f32>(0.0); }
    var ray = rtgi_ray(origin, direction, distance);
    if trace_ray_any(&ray) { return vec2<f32>(0.0); }
    let normal = surface_cache_normal(a.w);
    let ratio = ptgi_guide_ratio(normal, direction, ptgi_guide_decode(group_guides[lane]));
    return vec2<f32>(geometry.x * ratio, geometry.x);
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    bvh_stack_lane = lane;
    let vertical = (params.frame & 1u) != 0u;
    let mapped = ptgi_spatial_dispatch_pixel(gid.xy, params.frame);
    let valid = all(mapped < params.resolution);
    let pixel = vec2<i32>(mapped);
    group_guides[lane] = 0u;
    group_noise[lane] = 1u;
    group_receivers[lane] = vec4<u32>(0u);
    group_endpoints[lane] = vec4<u32>(0u);
    group_secondary[lane] = vec4<f32>(0.0);
    if valid {
        group_guides[lane] = textureLoad(guides, pixel, 0).r;
        if group_guides[lane] != 0u { group_noise[lane] = ptgi_prior_noise_level(pixel); }
        group_receivers[lane] = textureLoad(receivers, pixel, 0);
        group_endpoints[lane] = textureLoad(endpoints, pixel, 0);
        group_secondary[lane] = textureLoad(secondary, pixel, 0);
    }
    workgroupBarrier();
    let count = group_count(lane, vertical);
    group_eligible[lane] = u32(group_endpoint_eligible(lane, count, vertical));
    workgroupBarrier();
    let own = group_secondary[lane];
    for (var j = 0u; j < 4u; j++) {
        var density = vec2<f32>(0.0);
        if j < count {
            let source = group_lane(lane, j, count, vertical);
            if group_eligible[source] != 0u {
                if j == 0u {
                    let geometry = ptgi_spatial_geometry(group_receivers[lane], group_endpoints[lane], own.w < 0.0).x;
                    density = vec2<f32>(geometry / max(abs(own.w), 1e-8), geometry);
                } else {
                    density = group_reconnect(lane, source);
                }
            }
        }
        group_densities[lane * 4u + j] = density;
    }
    workgroupBarrier();
    if !valid { return; }
    let base = textureLoad(base_texture, pixel, 0);
    if base.w <= 0.0 {
        textureStore(output_texture, pixel, vec4<f32>(0.0));
        return;
    }
    var estimate = own.rgb * abs(own.w);
    for (var j = 0u; j < count; j++) {
        let local = group_densities[lane * 4u + j];
        if local.x <= 0.0 { continue; }
        var total_pdf = 0.0;
        for (var k = 0u; k < count; k++) {
            let receiver = group_lane(lane, k, count, vertical);
            total_pdf   += group_densities[receiver * 4u + (j ^ k)].x;
        }
        if j == 0u {
            estimate   *= ptgi_spatial_balance_weight(local.x, max(total_pdf - local.x, 0.0));
        } else {
            let source = group_lane(lane, j, count, vertical);
            estimate   += group_secondary[source].rgb * (local.y / max(total_pdf, 1e-20));
        }
    }
    textureStore(output_texture, pixel, vec4<f32>(safe_clamp_vec3_max(base.rgb + estimate, 65504.0), 1.0));
}
