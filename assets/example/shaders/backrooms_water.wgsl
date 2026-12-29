#define CUSTOM_RESOLVE_FRAGMENT
#include "visibility/visibility_draw_base.wgsl"

#if MESHLET_RESOLVE_PASS
// Mirror the two banks of light panels in create_pool_room. Clip rays that
// would hit a wall first, so the lights don't repeat beyond the room.
fn pool_lights(p: vec3<f32>, ray: vec3<f32>) -> f32 {
    let hit = p.xz + ray.xz * ((8.9 - p.y) / max(ray.y, 0.01));
    let dx = abs(abs(hit.x + 3.0) - 6.0);
    let dz = abs(fract((hit.y - 18.0) / 6.0) - 0.5) * 6.0;
    let edge = max(max(dx - 2.8, dz - 0.55), abs(hit.y - 42.0) - 24.0);
    return 1.0 - smoothstep(-0.24, 0.24, edge);
}

fn resolve_fragment(
    v_out: ResolveFragmentInput,
    f_out: ptr<function, ResolveFragmentOutput>
) -> ResolveFragmentOutput {
    let p = v_out.world_position.xyz;
    let eye = view_buffer[u32(frame_info.view_index)].view_position.xyz;
    let view = normalize(eye - p);
    let t = frame_info.time;
    // Slopes of four crossing waves in room space, not stretched mesh UVs.
    let kx = vec4<f32>(2.4, -4.7, 8.3, 16.2);
    let kz = vec4<f32>(3.1, 1.2, -6.4, 9.8);
    let phase = kx * p.x + kz * p.z + t * vec4<f32>(1.1, -1.5, 2.3, -3.1);
    let slope = cos(phase) * vec4<f32>(0.007, 0.004, 0.0015, 0.0006);
    let n = normalize(vec3<f32>(-dot(kx, slope), 1.0, -dot(kz, slope)));
    let fresnel = 0.02 + 0.98 * pow(1.0 - saturate(dot(n, view)), 5.0);
    let light = pool_lights(p, reflect(-view, n));

    // Approximate the submerged tile bed by intersecting the refracted ray
    // with a plane 1.6 m below the surface. Longer paths absorb more red.
    let ray = refract(-view, n, 0.75);
    let depth = 1.6 / max(-ray.y, 0.6);
    let bed = p.xz + ray.xz * depth;
    let cell = abs(fract(bed * 2.0) - 0.5);
    let grout = smoothstep(0.46, 0.5, max(cell.x, cell.y)) * smoothstep(0.12, 0.45, view.y);
    let focus = sin(phase);
    let caustic = pow(abs(focus.x + focus.y + focus.z) / 3.0, 4.0);
    let water = exp(-vec3<f32>(1.85, 0.64, 0.56) * depth) * (0.85 - 0.26 * grout + 0.45 * caustic);
    let reflected = vec3<f32>(0.72, 0.88, 0.94) * (0.5 + 12.0 * light);
    let color = mix(water, reflected, fresnel);
    (*f_out).albedo = vec4<f32>(color, 1.0);
    (*f_out).normal = vec4<f32>(n, 1.0);
    (*f_out).smra = vec4<f32>(0.5, 0.075, 0.0, 1.0);
    (*f_out).motion_emissive.w = 0.32 + light * 0.65;
    return *f_out;
}
#endif
