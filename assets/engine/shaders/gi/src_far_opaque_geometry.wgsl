fn src_far_triangle_vertices(mesh: u32, triangle: u32) -> vec3<u32> {
    let entry = blas_directory[mesh];
    let base = entry.first_index + triangle * 3u;
    return vec3<u32>(entry.first_vertex) + vec3<u32>(index_buffer[base], index_buffer[base + 1u], index_buffer[base + 2u]);
}

fn src_far_neighbor(entity: u32, mesh: u32, triangle: u32, primary: vec3<u32>) -> vec4<u32> {
    let entry = blas_directory[mesh];
    let count = entry.primitive_count;
    let a = vertex_position(vertex_buffer[primary.x]);
    let b = vertex_position(vertex_buffer[primary.y]);
    let c = vertex_position(vertex_buffer[primary.z]);
    let n = safe_normalize(cross(b - a, c - a));
    for (var side = 0u; side < 2u; side++) {
        let adjacent = select(triangle - 1u, triangle + 1u, side == 1u);
        if adjacent >= count { continue; }
        let indices = src_far_triangle_vertices(mesh, adjacent);
        let p = vertex_position(vertex_buffer[indices.x]);
        let q = vertex_position(vertex_buffer[indices.y]);
        let r = vertex_position(vertex_buffer[indices.z]);
        let other = safe_normalize(cross(q - p, r - p));
        if abs(dot(n, other)) < 0.99999 { continue; }
        var shared_count = 0u;
        for (var j = 0u; j < 3u; j++) {
            let v = vertex_position(vertex_buffer[indices[j]]);
            shared_count   += u32(all(v == a) || all(v == b) || all(v == c));
        }
        if shared_count == 2u { return vec4<u32>(entity, indices); }
    }
    return vec4<u32>(INVALID_IDX);
}
