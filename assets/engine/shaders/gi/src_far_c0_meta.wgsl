#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
#include "gi/src_far_probe_common.wgsl"
@group(1) @binding(0) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(1) var<storage,read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(2) var<uniform> counter: SrcCounter;
@group(1) @binding(3) var probe_metadata: texture_storage_2d<rgba32uint,write>;
@group(1) @binding(4) var parent_indices: texture_storage_2d<rgba32uint,write>;
@group(1) @binding(5) var<storage,read> c0_demand: array<u32>;
@group(1) @binding(6) var<storage,read> world_anchors: array<vec4<f32>>;
@group(1) @binding(7) var c0_direct: texture_storage_2d<rgba16float,write>;
@group(1) @binding(8) var anchor_queue: texture_storage_2d<r32uint,write>;
@group(1) @binding(9) var<storage,read_write> anchor_args: array<atomic<u32>>;
#include "gi/src_lookup.wgsl"
var<workgroup> anchor_count: atomic<u32>;
var<workgroup> anchor_base: u32;
@compute @workgroup_size(8,8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if lane == 0u {atomicStore(&anchor_count,0u);}
    workgroupBarrier();
    let index = id.y * 256u + id.x;
    var key = INVALID_IDX;var position = vec3<f32>(0.0);var packed = vec4<u32>(0u,0u,0u,INVALID_IDX);
    let demanded = (c0_demand[index >> 5u] & (1u << (index & 31u))) != 0u;
    if demanded && index < min(counter.probe_count,SRC_MAX_PROBES_0) {
        let p = probes[index];let planar = ((p.lod >> 4u) & 3u) != 0u;
        if planar {
            key = p.lod;position = src_world_point(p,0u);
            let anchor = world_anchors[index];
            if anchor.w > 0.0 {position = anchor.xyz;}
            packed = vec4<u32>(bitcast<vec3<u32>>(position),(key & 0x70u) | select(0u,0x80000000u,anchor.w > 0.0));
        }
    }
    textureStore(probe_metadata,vec2<i32>(id.xy),packed);
    textureStore(c0_direct,vec2<i32>(id.xy),vec4<f32>(0.0));
    var rank = INVALID_IDX;
    if packed.w != INVALID_IDX {rank = atomicAdd(&anchor_count,1u);}
    for (var level = 1u; level <= 3u; level++) {
        var result = vec4<u32>(INVALID_IDX);
        if key != INVALID_IDX {
            let plane = (key >> 4u) & 3u;let x = plane % 3u;let y = (plane + 1u) % 3u;
            let coords = src_probe_coords(position,level,key);
            var base = vec3<i32>(floor(coords));base[x] = i32(floor(coords[x] - 0.5));base[y] = i32(floor(coords[y] - 0.5));
            for (var k = 0u; k < 4u; k++) {
                var grid = base;grid[x]   += i32(k & 1u);grid[y]   += i32(k >> 1u);let slot = src_lookup_local(level,grid,key);
                if slot != INVALID_IDX {result[k] = src_far_upper_index(level,slot);}
            }
        }
        textureStore(parent_indices,vec2<i32>(i32(id.x * 3u + level - 1u),i32(id.y)),result);
    }
    workgroupBarrier();
    if lane == 0u {
        let count = atomicLoad(&anchor_count);
        if count > 0u {
            let start = atomicAdd(&anchor_args[0],count);
            anchor_base = start;
            atomicMax(&anchor_args[1],(start + count + 31u) / 32u);
            atomicStore(&anchor_args[2],1u);
            atomicStore(&anchor_args[3],1u);
        }
    }
    workgroupBarrier();
    if rank != INVALID_IDX {
        let slot = anchor_base + rank;
        textureStore(anchor_queue,vec2<i32>(i32(slot % 256u),i32(slot / 256u)),vec4<u32>(index));
    }
}
