#include "common.wgsl"
#include "gi/src_common.wgsl"
@group(1) @binding(0) var<storage,read_write> capacity: SrcCapacityControl;
@group(1) @binding(1) var<storage,read> counter: SrcCounter;
@group(1) @binding(2) var<uniform> halo_counter: SrcCounter;
@compute @workgroup_size(1)fn cs() {
    if capacity.enabled == 0u {return;}
    // Classify topology only on the first nonempty receiver set. Asset-loading
    // frames and later camera motion cannot change the initial choice.
    var complex = false;
    if capacity._pad0 == 0u && counter._pad2 >= 32u {
        complex = counter._pad1 * 10u < counter._pad2 * 9u;
        capacity._pad0 = 1u;
    }
    // Keep full receiver resolution. Native parent admission now budgets
    // each upper cascade independently, so C0 need not reserve arbitrary headroom.
    let target_count = SRC_MAX_PROBES_0;
    let pressure = counter._pad3 > target_count;
    let refinement_pressure = capacity.mode == 1u && capacity._pad1 == 0u && (pressure || halo_counter.probe_count > SRC_MAX_PROBES_0 / 4u);
    let retry = refinement_pressure || (capacity.mode < SRC_CAPACITY_MAX_MODE && (pressure || (capacity.mode == 0u && complex)));
    capacity.enabled = u32(retry);
    if retry {
        if refinement_pressure {
            capacity._pad1 = 1u;
        } else if capacity.mode >= 2u && pressure {
            let ratio = f32(counter._pad3) / f32(target_count);
            capacity.mode = min(SRC_CAPACITY_MAX_MODE,capacity.mode + max(1u,u32(ceil(log2(ratio) * 0.5))));
        } else {capacity.mode   += 1u;}
    }
    capacity.screen_x = select(0u,u32(ceil(frame_info.resolution.x / 8.0)),retry);
    capacity.screen_y = u32(ceil(frame_info.resolution.y / 8.0));capacity.screen_z = 1u;
    capacity.clear_x = select(0u,4096u,retry);capacity.clear_y = 1u;capacity.clear_z = 1u;
}
