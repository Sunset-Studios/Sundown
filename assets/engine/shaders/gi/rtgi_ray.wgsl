fn rtgi_ray(origin: vec3<f32>, direction: vec3<f32>, distance: f32) -> Ray {
    let inverse = select(vec3<f32>(1.0), vec3<f32>(-1.0), direction < vec3<f32>(0.0)) / max(abs(direction), vec3<f32>(1e-8));
    return Ray(vec4<f32>(origin, 0.0001), vec4<f32>(direction, distance), vec4<f32>(inverse, 0.0));
}
