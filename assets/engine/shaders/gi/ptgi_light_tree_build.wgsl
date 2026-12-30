#include "common.wgsl"
#include "lighting_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#include "gi/ptgi_light_tree_common.wgsl"

@group(1) @binding(0) var<storage, read> emitters: EmissiveLightsBuffer;
@group(1) @binding(1) var<storage, read_write> reservoirs: array<atomic<u32>>;

fn tree_word(i: u32) -> u32 { return atomicLoad(&reservoirs[i]); }
fn tree_vec(i: u32) -> vec4<u32> { return vec4<u32>(tree_word(i),tree_word(i+1u),tree_word(i+2u),tree_word(i+3u)); }

fn tree_node(index: u32) -> PtgiLightNode {
    let offset = (ptgi_tree_base(arrayLength(&reservoirs)/8u) + 2u*index)*8u;
    return PtgiLightNode(bitcast<vec4<f32>>(tree_vec(offset)),bitcast<vec4<f32>>(tree_vec(offset+4u)),bitcast<vec4<f32>>(tree_vec(offset+8u)),bitcast<vec4<f32>>(tree_vec(offset+12u)));
}

fn tree_store(index: u32, node: PtgiLightNode) {
    let offset = (ptgi_tree_base(arrayLength(&reservoirs)/8u) + 2u*index)*8u;
    let words = array<vec4<u32>,4>(bitcast<vec4<u32>>(node.lo_power),bitcast<vec4<u32>>(node.hi_radius),bitcast<vec4<u32>>(node.normal_sum),bitcast<vec4<u32>>(node.center_sum));
    for (var j = 0u; j < 4u; j++) {
        for (var k = 0u; k < 4u; k++) {
            atomicStore(&reservoirs[offset+4u*j+k], words[j][k]);
        }
    }
}

#if PTGI_TREE_ASSIGN
@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= min(PTGI_TREE_CAP,min(emitters.header.light_count,arrayLength(&emitters.lights))) { return; }
    let records = arrayLength(&reservoirs)/8u;
    let bounds = records - RTGI_EMITTER_RECORDS - RTGI_EMITTER_GRIDS;
    var lo = vec3<f32>(1e30);
    var hi = vec3<f32>(-1e30);
    for (var layer = 0u; layer < 2u; layer++) {
        let a = bitcast<vec3<i32>>(~tree_vec((bounds+layer)*8u).xyz ^ vec3<u32>(RTGI_CELL_SIGN));
        let b = bitcast<vec3<i32>>(tree_vec((bounds+layer)*8u+4u).xyz ^ vec3<u32>(RTGI_CELL_SIGN));
        if all(a<=b) {
            let width = select(RTGI_EMITTER_CELL_SIZE,RTGI_LARGE_EMITTER_CELL_SIZE,layer!=0u);
            lo = min(lo,vec3<f32>(a)*width);
            hi = max(hi,(vec3<f32>(b)+1.0)*width);
        }
    }
    let light = emitters.lights[i];
    let leaf = ptgi_tree_leaf(light.position_radius.xyz,lo,hi);
    let link_base = ptgi_tree_link_base(records);
    let h = rtgi_emitter_triangle_hash(light.triangle) & (PTGI_TREE_HASH-1u);
    let previous = atomicExchange(&reservoirs[link_base+leaf],i+1u);
    atomicStore(&reservoirs[link_base+PTGI_TREE_LEAVES+PTGI_TREE_HASH+i],previous);
    let hit_previous = atomicExchange(&reservoirs[link_base+PTGI_TREE_LEAVES+h],i+1u);
    atomicStore(&reservoirs[link_base+PTGI_TREE_LEAVES+PTGI_TREE_HASH+PTGI_TREE_CAP+i],hit_previous);
}
#else
var<workgroup> nodes: array<PtgiLightNode,64>;
var<workgroup> source_count: u32;
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3<u32>) {
    // Empty lists need no tree contents. Primary and cache preparation are
    // both skipped by the same-frame dispatch argument.
    if lane==0u { source_count=emitters.header.light_count; }
    if workgroupUniformLoad(&source_count)==0u { return; }
    let link_base = ptgi_tree_link_base(arrayLength(&reservoirs)/8u);
#if PTGI_TREE_LEAVES_PASS
    var node = ptgi_tree_empty_node();
    var count = 0u;
    var link = tree_word(link_base+id.x);
    while link != 0u {
        let index = link-1u;
        let light = emitters.lights[index];
        let p = light.radiance_weight.w;
        count++;
        node = ptgi_tree_merge(node,PtgiLightNode(vec4<f32>(light.position_radius.xyz,p),vec4<f32>(light.position_radius.xyz,light.position_radius.w),vec4<f32>(p*light.normal_area.xyz,f32(ptgi_tree_normal_mask(light.normal_area.xyz))),vec4<f32>(p*light.position_radius.xyz,p*light.position_radius.w*light.position_radius.w)));
        link = tree_word(link_base+PTGI_TREE_LEAVES+PTGI_TREE_HASH+index);
    }
    let records = arrayLength(&reservoirs) / 8u;
    let meta_base = ptgi_tree_leaf_meta_base(records);
    if count > 0u {
        let offset = atomicAdd(&reservoirs[meta_base + 2u * PTGI_TREE_LEAVES], count);
        atomicStore(&reservoirs[meta_base + 2u * id.x], offset);
        atomicStore(&reservoirs[meta_base + 2u * id.x + 1u], count);
        let cdf = ptgi_tree_leaf_cdf_base(records);
        let reverse = ptgi_tree_leaf_offset_base(records);
        var prefix = 0.0;
        var cursor = offset;
        link = tree_word(link_base + id.x);
        while link != 0u {
            let emitter = link - 1u;
            prefix += max(emitters.lights[emitter].radiance_weight.w, 0.0);
            atomicStore(&reservoirs[cdf + 2u * cursor], emitter);
            atomicStore(&reservoirs[cdf + 2u * cursor + 1u], bitcast<u32>(prefix));
            atomicStore(&reservoirs[reverse + emitter], cursor);
            cursor++;
            link = tree_word(link_base + PTGI_TREE_LEAVES + PTGI_TREE_HASH + emitter);
        }
    }
    tree_store(id.x,node);
    nodes[lane] = node;
    workgroupBarrier();
    if lane < 8u {
        node = ptgi_tree_empty_node();
        for (var child = 0u; child < 8u; child++) { node = ptgi_tree_merge(node,nodes[lane*8u+child]); }
        tree_store(ptgi_tree_level_base(1u)+group.x*8u+lane,node);
    }
    // The same lanes reuse their local result only after all readers finish.
    workgroupBarrier();
    if lane < 8u { nodes[lane] = node; }
    workgroupBarrier();
    if lane == 0u {
        node = ptgi_tree_empty_node();
        for (var child = 0u; child < 8u; child++) { node = ptgi_tree_merge(node,nodes[child]); }
        tree_store(ptgi_tree_level_base(2u)+group.x,node);
    }
#else
    var node = tree_node(ptgi_tree_level_base(2u)+lane);
    nodes[lane] = node;
    workgroupBarrier();
    if lane < 8u {
        node = ptgi_tree_empty_node();
        for (var child = 0u; child < 8u; child++) { node = ptgi_tree_merge(node,nodes[lane*8u+child]); }
        tree_store(ptgi_tree_level_base(3u)+lane,node);
    }
    workgroupBarrier();
    if lane < 8u { nodes[lane] = node; }
    workgroupBarrier();
    if lane == 0u {
        node = ptgi_tree_empty_node();
        for (var child = 0u; child < 8u; child++) { node = ptgi_tree_merge(node,nodes[child]); }
        tree_store(ptgi_tree_level_base(4u),node);
    }
#endif
}
#endif
