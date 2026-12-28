#include "common.wgsl"

@group(1) @binding(0) var<storage, read> material_params: array<StandardMaterialParams>;
@group(1) @binding(1) var<storage, read_write> emissive_header: array<atomic<u32>>;

// A material with a nonpositive emission scalar is rejected before triangle
// sampling. Check the whole uploaded material table conservatively, including
// unused entries, to prove that no triangle could contribute this frame.
@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    var possible = false;
    if id.x < arrayLength(&material_params) {
        // Match the compact shader's rejection predicate, including NaN.
        possible = !(material_params[id.x].emission_roughness_metallic_tiling.x <= 0.0);
    }
    let any_possible = subgroupAny(possible);
    if subgroupElect() && any_possible {
        atomicOr(&emissive_header[3], 1u);
    }
}
