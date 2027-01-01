#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var sparse_texture: texture_2d<f32>;
@group(1) @binding(2) var depth_texture: texture_2d<f32>;
@group(1) @binding(3) var normal_texture: texture_2d<f32>;
@group(1) @binding(4) var motion_texture: texture_2d<f32>;
@group(1) @binding(5) var albedo_texture: texture_2d<f32>;
@group(1) @binding(6) var previous_color: texture_2d<f32>;
@group(1) @binding(7) var previous_state: texture_2d<f32>;
@group(1) @binding(8) var previous_depth: texture_2d<f32>;
@group(1) @binding(9) var previous_tail: texture_2d<u32>;
@group(1) @binding(10) var<uniform> update_params: vec4<u32>;
@group(1) @binding(11) var skip_texture: texture_storage_2d<rgba16float, write>;
@group(1) @binding(12) var reconstructed: texture_storage_2d<rgba16float, write>;

#include "gi/ptgi_tokens.wgsl"
#include "gi/ptgi_reprojection.wgsl"
#include "gi/ptgi_contact.wgsl"
#include "gi/ptgi_receiver_history.wgsl"

// The four-by-four primary grid and its two-tile border fit in one shared load per lane.
var<workgroup> anchors: array<ReceiverToken, 64>;

// Estimate relative standard error from weighted spatial moments and the reprojected log variance.
fn variance_risk(mean: f32, second: f32, weight: f32, squared_weight: f32, temporal: f32) -> f32 {
    let inverse_count = squared_weight / max(weight * weight, 1e-8);
    let scatter = max(0.0, second - mean * mean);
    let error = sqrt(scatter * inverse_count) / (0.2 + mean);
    return max(smoothstep(0.04, 0.32, error), smoothstep(0.001, 0.045, temporal));
}

// Split out the irradiance deficit associated with short, dark paths.
// Compare the local mean to the mean of the unblocked part of the footprint.
fn contact_loss(total: f32, energy: f32, near: vec2<f32>, effective_count: f32) -> f32 {
    let support = smoothstep(2.0, 7.0, effective_count);
    let fraction = near.x / max(total, 1e-6);
    let dark = (fraction * energy - near.y) / max(energy - near.y + 0.06 * total, 1e-6);
    return support * clamp(dark, 0.0, 0.5);
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let origin = vec2<i32>(group.xy * 4u) - 2;
    let tile = origin + vec2<i32>(i32(lane % 8u), i32(lane / 8u));
    var token: ReceiverToken;
    if all(vec2<u32>(tile) < ptgi_sample_resolution(params)) {
        let anchor = anchor_pixel(tile);
        token = load_receiver(anchor, true);
        token.feature = vec4<f32>(vec2<f32>(anchor), token.feature.zw);
    }
    anchors[lane] = token;
    workgroupBarrier();
    if any(id.xy >= params.resolution) {return;}
    let pixel = vec2<i32>(id.xy);
    let query = load_receiver(pixel, false);
    if query.color.w <= 0.0 {
        textureStore(reconstructed, pixel, vec4<f32>(0.0));
        textureStore(skip_texture, pixel, vec4<f32>(0.0));
        return;
    }
    let distance = length(query.position - view_buffer[u32(frame_info.view_index)].view_position.xyz);
    let prior = online_prior(query, pixel, distance);
    let tolerance = max(0.006, distance * 0.0008);
    let speed = length(textureLoad(motion_texture, pixel, 0).xy * vec2<f32>(params.resolution) * 0.5);
    let moving = smoothstep(1.5, 5.0, speed);
    let guided = params.primary_sampling == PTGI_HIT_DISTANCE;
    let reach = clamp(0.035 * distance, 0.08, 0.6);
    let falloff = select(mix(0.16, 0.07, moving), mix(0.1, 0.05, moving), guided);
    var nearby = vec2<f32>(0.0);
    let base = pixel / 2 - origin - 2;
    var sum = vec4<f32>(0.0);
    var moments = vec3<f32>(0.0);
    for (var y = 0; y < 5; y++) {
        for (var x = 0; x < 5; x++) {
            let key = anchors[(base.y + y) * 8 + base.x + x];
            if key.color.w <= 0.0 {continue;}
            let delta = key.position - query.position;
            let alignment = dot(key.normal, query.normal);
            let gap = max(abs(dot(delta, query.normal)), abs(dot(delta, key.normal)));
            if alignment < 0.9 || gap > tolerance + 0.035 * length(delta) {continue;}
            let offset = key.feature.xy - vec2<f32>(pixel);
            let spatial = 1.0 / (1.0 + falloff * dot(offset, offset));
            let weight = spatial * spatial / (1.0 + gap / tolerance + 16.0 * (1.0 - alignment));
            let color = max(key.color.rgb, vec3<f32>(0.0));
            let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
            if guided {
                let proximity = 1.0 - smoothstep(0.1 * reach, reach, key.color.w);
                nearby = nearby + vec2<f32>(1.0, luma) * (weight * proximity);
            }
            sum = sum + vec4<f32>(color, 1.0) * weight;
            moments = moments + vec3<f32>(luma, luma * luma, weight) * weight;
        }
    }
    let norm = 1.0 / max(sum.w, 1e-6);
    let risk = variance_risk(moments.x * norm, moments.y * norm, sum.w, moments.z, prior.variance);
    let boundary = 1.0 - smoothstep(0.1, 0.39, sum.w * falloff);
    let width = mix(0.58, 1.0, risk) * (1.0 - 0.75 * max(boundary, smoothstep(0.02, 0.16, prior.shadow)));
    let odds = prior.count * mix(4.0, 10.0, risk);
    let persistence = min(0.965, odds / (1.0 + odds));
    var metadata = 1.0 + round(width * 31.0) + 32.0 * round(clamp(prior.shadow * 128.0, 0.0, 63.0));
    var light = sum.rgb * norm;
    if guided {
        let effective_count = sum.w * sum.w / max(moments.z, 1e-8);
        let loss = contact_loss(sum.w, moments.x, nearby, effective_count);
        let fraction = min(0.6, nearby.x * norm);
        let evidence = smoothstep(0.045, 0.20, loss) * saturate(loss / max(fraction, 0.04));
        let contact = ptgi_contact_update(vec2<f32>(fraction, evidence), prior.contact, prior.count);
        let blocked = min(0.5, contact.x * contact.y);
        light = min(light / (1.0 - 0.52 * blocked * (1.0 - 0.7 * smoothstep(4.0, 20.0, speed))), vec3<f32>(65504.0));
        metadata = ptgi_contact_pack(contact.x, contact.y, prior.shadow);
    }
    textureStore(skip_texture, pixel, vec4<f32>(prior.rgb, persistence));
    textureStore(reconstructed, pixel, select(vec4<f32>(0.0), vec4<f32>(light, metadata), sum.w > 0.0));
}
