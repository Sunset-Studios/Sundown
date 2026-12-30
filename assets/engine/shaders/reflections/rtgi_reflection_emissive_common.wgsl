// The deterministic proposal only replaces distant untextured triangles that
// cannot be reached by SSR. Mirrors and narrow lobes retain the original rays.
fn reflection_far_vertices(slot: u32, origin: vec3<f32>) -> mat3x3<f32> {
    let base = rtgi_far_vertex_base(arrayLength(&ray_work)) + 2u * slot;
    return mat3x3<f32>(
        bitcast<vec3<f32>>(ray_work[base].a.xyz) - origin,
        bitcast<vec3<f32>>(ray_work[base].b.xyz) - origin,
        bitcast<vec3<f32>>(ray_work[base + 1u].a.xyz) - origin
    );
}

fn reflection_segment_distance(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let edge = b - a;
    let t = clamp(-dot(a,edge) / max(dot(edge,edge),1e-12),0.0,1.0);
    return length(a + t * edge);
}

fn reflection_triangle_distance(v: mat3x3<f32>) -> f32 {
    let normal = safe_normalize(cross(v[1] - v[0],v[2] - v[0]));
    let projected = normal * dot(normal,v[0]);
    let d0 = dot(cross(v[1] - v[0],projected - v[0]),normal);
    let d1 = dot(cross(v[2] - v[1],projected - v[1]),normal);
    let d2 = dot(cross(v[0] - v[2],projected - v[2]),normal);
    if min(d0,min(d1,d2)) >= 0.0 {return length(projected);}
    return min(reflection_segment_distance(v[0],v[1]),min(reflection_segment_distance(v[1],v[2]),reflection_segment_distance(v[2],v[0])));
}

fn reflection_far_weight_range(vertices: mat3x3<f32>, roughness: f32, max_distance: f32, low: f32, high: f32) -> f32 {
    if roughness <= low {return 0.0;}
    let screen_reach = mix(50.0,16.0,roughness);
    let normal = safe_normalize(cross(vertices[1] - vertices[0],vertices[2] - vertices[0]));
    let plane_distance = abs(dot(normal,vertices[0]));
    var distance_weight = 1.0;
    if plane_distance < screen_reach + 2.0 {
        distance_weight = smoothstep(screen_reach,screen_reach + 2.0,reflection_triangle_distance(vertices));
    }
    return distance_weight * smoothstep(low,high,roughness) * rtgi_far_reach(vertices[0],vertices[1],vertices[2],max_distance);
}

fn reflection_far_weight(vertices: mat3x3<f32>, roughness: f32, max_distance: f32) -> f32 {
    return reflection_far_weight_range(vertices,roughness,max_distance,0.2,0.32);
}

fn reflection_far_partner(slot: u32) -> u32 {
    let base = rtgi_far_pair_base(arrayLength(&ray_work));
    let partner = ray_work[base + slot].a.x;
    if partner == 0u || partner > REFLECTION_SOURCE_CAP {return INVALID_IDX;}
    return select(INVALID_IDX,partner - 1u,ray_work[base + partner - 1u].a.x == slot + 1u);
}

fn reflection_far_slot_weight(slot: u32, origin: vec3<f32>, roughness: f32, max_distance: f32) -> f32 {
    let partner = reflection_far_partner(slot);
    let ranked_sources = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.y > 65535u;
    let low = select(REFLECTION_SOURCE_MIN_ROUGHNESS, PTGI_REFLECTION_MIN_ROUGHNESS, ranked_sources);
    let high = select(0.16, 0.34, ranked_sources);
    if partner == INVALID_IDX {
        if ranked_sources { return reflection_far_weight_range(reflection_far_vertices(slot,origin),roughness,max_distance,low,high); }
        return reflection_far_weight(reflection_far_vertices(slot,origin),roughness,max_distance);
    }
    let weight = reflection_far_weight_range(reflection_far_vertices(slot,origin),roughness,max_distance,low,high);
    return min(weight,reflection_far_weight_range(reflection_far_vertices(partner,origin),roughness,max_distance,low,high));
}

fn reflection_far_count() -> u32 {
    let count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
    return select(0u,count,count <= REFLECTION_SOURCE_CAP);
}

fn reflection_far_hit_weight(identity: vec4<u32>, origin: vec3<f32>, roughness: f32, max_distance: f32) -> f32 {
    if roughness <= REFLECTION_SOURCE_MIN_ROUGHNESS {return 0.0;}
    let count = reflection_far_count();
    for (var i = 0u; i < count; i++) {
        if any(ray_work[rtgi_far_pair_base(arrayLength(&ray_work)) + i].b != identity) {continue;}
        return reflection_far_slot_weight(i,origin,roughness,max_distance);
    }
    return 0.0;
}
