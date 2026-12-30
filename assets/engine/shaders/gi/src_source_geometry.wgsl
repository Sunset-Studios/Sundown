fn source_anchor_encode(n: vec3<f32>) -> u32 {
    let p = vec2<u32>(round(clamp(encode_octahedral_normalized(n),vec2<f32>(0.0),vec2<f32>(1.0)) * 32767.0));
    return 0x40000000u | p.x | (p.y << 15u);
}
struct SourceSurface {
    point: vec3<f32>,
    normal: vec3<f32>
};
fn source_closest_edge(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let edge = b - a;return a + edge * clamp(dot(p - a,edge) / max(dot(edge,edge),1e-12),0.0,1.0);
}
fn source_closest_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let q = p - n * dot(p - a,n);
    let signed = dot(cross(b - a,c - a),n);
    if dot(cross(b - a,q - a),n) * signed >= 0.0 && dot(cross(c - b,q - b),n) * signed >= 0.0 && dot(cross(a - c,q - c),n) * signed >= 0.0 {return q;}
    let x = source_closest_edge(p,a,b);let y = source_closest_edge(p,b,c);let z = source_closest_edge(p,c,a);
    let dx = dot(x - p,x - p);let dy = dot(y - p,y - p);let dz = dot(z - p,z - p);
    return select(select(y,x,dx <= dy),z,dz < min(dx,dy));
}
fn source_visible_surface(pixel: vec2<i32>, normal: vec3<f32>, raster: vec3<f32>, center: vec3<f32>) -> SourceSurface {
    let entity = textureLoad(entities,pixel,0).x;
    if entity == INVALID_IDX || entity >= arrayLength(&transforms) {return SourceSurface(raster,normal);}
    let surface = textureLoad(surfaces,pixel,0).x;
    let index = unpack_surface_meshlet(surface);
    if index >= arrayLength(&meshlets) {return SourceSurface(raster,normal);}
    let mesh = meshlets[index];
    let offset = mesh.triangle_offset + unpack_surface_triangle(surface) * 3u;
    let matrix = transforms[entity].transform;
    let a = (matrix * vec4<f32>(vertex_position(vertex_buffer[meshlet_vertices[mesh.vertex_offset + meshlet_triangles[offset]]]),1.0)).xyz;
    let b = (matrix * vec4<f32>(vertex_position(vertex_buffer[meshlet_vertices[mesh.vertex_offset + meshlet_triangles[offset + 1u]]]),1.0)).xyz;
    let c = (matrix * vec4<f32>(vertex_position(vertex_buffer[meshlet_vertices[mesh.vertex_offset + meshlet_triangles[offset + 2u]]]),1.0)).xyz;
    let face = safe_normalize(cross(b - a,c - a));
    if dot(face,face) < 0.5 {return SourceSurface(raster,normal);}
    let n = select(-face,face,dot(face,normal) >= 0.0);
    return SourceSurface(source_closest_triangle(center,a,b,c,n),n);
}
