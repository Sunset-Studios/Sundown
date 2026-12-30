// A dense Morton hierarchy of 16^3 centroid cells. Every compact emitter
// is linked into exactly one leaf, with no per-cell admission limit.
const PTGI_TREE_LEAVES = 4096u;
const PTGI_TREE_NODES = 4681u;
const PTGI_TREE_HASH = 16384u;
const PTGI_TREE_CAP = 65536u;
const PTGI_TREE_LEAF_SAMPLING_WORDS = 2u * PTGI_TREE_LEAVES + 8u + 3u * PTGI_TREE_CAP;
const PTGI_TREE_RECORDS = 2u * PTGI_TREE_NODES + (PTGI_TREE_LEAVES + PTGI_TREE_HASH + 2u * PTGI_TREE_CAP + PTGI_TREE_LEAF_SAMPLING_WORDS) / 8u;

struct PtgiLightNode {
    lo_power: vec4<f32>,
    hi_radius: vec4<f32>,
    normal_sum: vec4<f32>,
    center_sum: vec4<f32>,
};

fn ptgi_tree_base(records: u32) -> u32 {
    return rtgi_far_pair_base(records) - PTGI_TREE_RECORDS;
}

fn ptgi_tree_link_base(records: u32) -> u32 {
    return (ptgi_tree_base(records) + 2u * PTGI_TREE_NODES) * 8u;
}

// Each occupied source cell owns a contiguous power CDF and every source
// has a reverse index, so even a dense leaf has logarithmic sample cost.
fn ptgi_tree_leaf_meta_base(records: u32) -> u32 {
    return ptgi_tree_link_base(records) + PTGI_TREE_LEAVES + PTGI_TREE_HASH + 2u * PTGI_TREE_CAP;
}
fn ptgi_tree_leaf_cdf_base(records: u32) -> u32 {
    return ptgi_tree_leaf_meta_base(records) + 2u * PTGI_TREE_LEAVES + 8u;
}
fn ptgi_tree_leaf_offset_base(records: u32) -> u32 {
    return ptgi_tree_leaf_cdf_base(records) + 2u * PTGI_TREE_CAP;
}

fn ptgi_tree_level_base(level: u32) -> u32 {
    switch level {
        case 0u: { return 0u; }
        case 1u: { return 4096u; }
        case 2u: { return 4608u; }
        case 3u: { return 4672u; }
        default: { return 4680u; }
    }
}

fn ptgi_tree_morton(p: vec3<u32>) -> u32 {
    var code = 0u;
    for (var bit = 0u; bit < 4u; bit++) {
        code |= ((p.x >> bit) & 1u) << (3u * bit);
        code |= ((p.y >> bit) & 1u) << (3u * bit + 1u);
        code |= ((p.z >> bit) & 1u) << (3u * bit + 2u);
    }
    return code;
}

fn ptgi_tree_leaf(position: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> u32 {
    let index = vec3<u32>(clamp((position - lo) / max(hi - lo, vec3<f32>(0.001)) * 16.0, vec3<f32>(0.0), vec3<f32>(15.999)));
    return ptgi_tree_morton(index);
}

fn ptgi_tree_empty_node() -> PtgiLightNode {
    return PtgiLightNode(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
}

fn ptgi_tree_merge(a: PtgiLightNode, b: PtgiLightNode) -> PtgiLightNode {
    if a.lo_power.w <= 0.0 { return b; }
    if b.lo_power.w <= 0.0 { return a; }
    return PtgiLightNode(
        vec4<f32>(min(a.lo_power.xyz,b.lo_power.xyz),a.lo_power.w+b.lo_power.w),
        vec4<f32>(max(a.hi_radius.xyz,b.hi_radius.xyz),max(a.hi_radius.w,b.hi_radius.w)),
        vec4<f32>(a.normal_sum.xyz+b.normal_sum.xyz,f32(u32(a.normal_sum.w)|u32(b.normal_sum.w))), a.center_sum+b.center_sum
    );
}

// Exact axial classification, same convention as the original grid slot.
fn ptgi_tree_normal_mask(n: vec3<f32>) -> u32 {
    for (var axis=0u; axis<3u; axis++) {
        if n[axis]!=0.0 && n[(axis+1u)%3u]==0.0 && n[(axis+2u)%3u]==0.0 {
            return 1u << (axis*2u+u32(n[axis]<0.0));
        }
    }
    return 64u;
}
