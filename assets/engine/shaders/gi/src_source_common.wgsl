// Each native chart has stable emitter-space angular samples. Two complete
// 16-bit visibility masks share one field word; invalid charts are not sampled.
const SRC_SOURCE_CAP = 32u;
const SRC_SOURCE_SAMPLES = 16u;
const SRC_SOURCE_COLS = 256u;
struct SrcSource {
    corners: array<vec3<f32>,4>,
    light: EmissiveLight,
    partner: u32,
    owner: bool,
};
fn src_source_word(word: u32) -> u32 {
    let record = ray_work[rtgi_far_list_base(arrayLength(&ray_work)) + (word >> 3u)];
    return select(record.a[word & 3u],record.b[word & 3u],(word & 4u) != 0u);
}
fn src_source_count() -> u32 {
    let n = src_source_word(0u);
    return select(0u,n,n <= SRC_SOURCE_CAP);
}
fn src_source_vertices(slot: u32, origin: vec3<f32>) -> mat3x3<f32> {
    let base = rtgi_far_vertex_base(arrayLength(&ray_work)) + 2u * slot;
    return mat3x3<f32>(bitcast<vec3<f32>>(ray_work[base].a.xyz) - origin,bitcast<vec3<f32>>(ray_work[base].b.xyz) - origin,bitcast<vec3<f32>>(ray_work[base + 1u].a.xyz) - origin);
}
fn src_source_geometry(slot: u32, origin: vec3<f32>) -> SrcSource {
    let light = emitters.lights[src_source_word(slot + 1u)];
    let v = src_source_vertices(slot,origin);
    let base = rtgi_far_pair_base(arrayLength(&ray_work));
    let link = ray_work[base + slot].a.x;
    var result = SrcSource(array<vec3<f32>,4>(v[0],v[1],v[2],vec3<f32>(0.0)),light,INVALID_IDX,true);
    if link == 0u || link > src_source_count() || ray_work[base + link - 1u].a.x != slot + 1u {return result;}
    let partner = link - 1u;
    let other = src_source_vertices(partner,origin);
    let map = ray_work[base + slot].a.y;
    result.corners = array<vec3<f32>,4>(v[map & 3u],v[(map >> 2u) & 3u],other[(map >> 6u) & 3u],v[(map >> 4u) & 3u]);
    result.partner = partner;
    result.owner = rtgi_far_identity_before(light.triangle,ray_work[base + partner].b);
    return result;
}
fn src_source_uv(sample: u32) -> vec2<f32> {
    let x = sample & 3u;
    let y = sample >> 2u;
    let rows = array<u32,4>(0xa50eu,0x0f78u,0xbc27u,0x1e59u);
    let code = (rows[y] >> (x * 4u)) & 15u;
    return (vec2<f32>(f32(x),f32(y)) + (vec2<f32>(vec2<u32>(code & 3u,code >> 2u)) + 0.5) * 0.25) * 0.25;
}
fn src_source_uv_point(source: SrcSource, uv: vec2<f32>) -> vec4<f32> {
    let c = source.corners;
    if source.partner != INVALID_IDX {
        let point = mix(mix(c[0],c[1],uv.x),mix(c[3],c[2],uv.x),uv.y);
        let area = length(cross(mix(c[1] - c[0],c[2] - c[3],uv.y),mix(c[3] - c[0],c[2] - c[1],uv.x)));
        return vec4<f32>(point,area);
    }
    let su = sqrt(uv.x);
    return vec4<f32>(c[0] * (1.0 - su) + c[1] * (su * (1.0 - uv.y)) + c[2] * (su * uv.y),source.light.normal_area.w);
}
fn src_source_point(source: SrcSource, sample: u32) -> vec4<f32> {
    return src_source_uv_point(source,src_source_uv(sample));
}
fn src_source_coord(probe: u32, source: u32) -> vec2<i32> {
    return vec2<i32>(i32((probe % SRC_SOURCE_COLS) * (SRC_SOURCE_CAP / 2u) + source / 2u),i32(probe / SRC_SOURCE_COLS));
}
fn src_source_anchor_coord(probe: u32) -> vec2<i32> {
    return vec2<i32>(i32(probe % SRC_SOURCE_COLS),i32(probe / SRC_SOURCE_COLS));
}
fn src_source_mask(packed: u32, source: u32) -> u32 {
    return (packed >> ((source & 1u) * 16u)) & 65535u;
}
fn src_source_anchor_normal(packed: u32) -> vec3<f32> {
    return decode_octahedral(vec2<f32>(f32(packed & 32767u),f32((packed >> 15u) & 32767u)) / 32767.0);
}

fn src_source_owner_count() -> u32 {
    if src_source_count() == 0u {return 0u;}
    return min(src_source_count(),ray_work[rtgi_far_pair_base(arrayLength(&ray_work)) + RTGI_FAR_PAIR_RECORDS - 1u].a.w);
}
fn src_source_owner_slot(rank: u32) -> u32 {
    return ray_work[rtgi_far_pair_base(arrayLength(&ray_work)) + rank].a.w - 1u;
}
