fn source_resolve_radiance(receiver: FarReceiver) -> vec3<f32> {
    var result = vec3<f32>(0.0);
    for (var rank = 0u; rank < src_source_owner_count(); rank++) {
        let i = src_source_owner_slot(rank);
        let source = src_source_geometry(i,receiver.position);
        if !source.owner {continue;}
        let c = source.corners;
        var support0 = rtgi_far_support(source.light.position_radius.xyz - receiver.position,params.max_ray_length);
        support0     *= rtgi_far_reach(c[0],c[1],select(c[2],c[3],source.partner != INVALID_IDX),params.max_ray_length);
        var support1 = support0;
        if source.partner != INVALID_IDX {
            let other = emitters.lights[src_source_word(source.partner + 1u)];
            support1 = rtgi_far_support(other.position_radius.xyz - receiver.position,params.max_ray_length) * rtgi_far_reach(c[1],c[2],c[3],params.max_ray_length);
        }
        if max(support0,support1) <= 0.0 || dot(source.light.normal_area.xyz,source.light.position_radius.xyz - receiver.position) >= 0.0 {continue;}
        let diagonal = c[3] - c[1];
        let side = dot(cross(diagonal,c[0] - c[1]),source.light.normal_area.xyz);
        let visible = source_resolve_visibility(rank);
        var integral = 0.0;
        for (var j = 0u; j < 16u; j++) {
            if visible[j] <= 0.0 {continue;}
            let point = src_source_point(source,j);
            var sample_support = support0;
            if support0 != support1 {
                let own = dot(cross(diagonal,point.xyz - c[1]),source.light.normal_area.xyz) * side >= 0.0;
                sample_support = select(support1,support0,own);
            }
            let d2 = max(dot(point.xyz,point.xyz),1e-8);
            let dir = point.xyz * inverseSqrt(d2);
            integral     += visible[j] * sample_support * max(dot(receiver.normal,dir),0.0) * max(-dot(source.light.normal_area.xyz,dir),0.0) * point.w / d2;
        }
        result     += source.light.radiance_weight.rgb * (integral / (16.0 * PI));
    }
    return result;
}
