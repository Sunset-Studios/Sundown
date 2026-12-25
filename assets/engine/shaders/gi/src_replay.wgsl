#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var depth: texture_2d<f32>;
@group(1) @binding(1) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(2) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read_write> cascade_0: array<SrcSlotAtomic>;
@group(1) @binding(4) var<storage, read_write> cascade_1: array<SrcSlotAtomic>;
@group(1) @binding(5) var<storage, read_write> cascade_2: array<SrcSlotAtomic>;
@group(1) @binding(6) var<storage, read_write> cascade_3: array<SrcSlotAtomic>;
@group(1) @binding(7) var<storage, read> history: SrcHistory;

#include "gi/src_interval.wgsl"

// Each interval is matched independently: a parent can remain allocated
// even when the original surface point and its leaf are no longer visible.
fn src_replay(record: SrcObservation, key: SrcProbe) {
    if record.radiance == 0u { return; }
    let bin = (record.path >> 16u) & 2047u;
    let rgb = src_quantize_radiance(surface_cache_decode(record.radiance));
    let guided = src_quantize_radiance(surface_cache_decode(record.guided));
    src_deposit_lod(key.grid, bin, rgb, (record.path >> 27u) & 3u, key.lod, guided, true);
    if record.path >= 0x80000000u {
        src_deposit_lod(key.grid >> vec3<u32>(1u), bin, rgb, (record.path >> 29u) & 3u, key.lod + 1u, guided, true);
    }
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(depth);
    if any(gid.xy >= size) { return; }
    let index = gid.y * size.x + gid.x;
    let a = history.observations[index];
    if !SRC_UNIT_RADIANCE {
        src_replay(a, history.keys[a.path & 65535u]);
    }
}
