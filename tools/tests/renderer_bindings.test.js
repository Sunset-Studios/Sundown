import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import test from "node:test";
import { WgslExec, WgslParser, WgslReflect } from "wgsl_reflect/wgsl_reflect.module.js";
import {
  shared_uv_transform,
  normal_uv_transform,
  transform_uvs,
} from "../../engine/src/renderer/gltf_uv.js";
import { reflect_shader } from "../shader_preprocessor.js";
import { MaterialPassType, ShaderResourceType } from "../../engine/src/renderer/renderer_types.js";

test("cooked bindings preserve actual entry-point visibility, including unused declarations", () => {
  const reflection = reflect_shader(`
    @group(0) @binding(0) var<storage, read> positions: array<vec4f>;
    @group(0) @binding(1) var<storage, read> colors: array<vec4f>;
    @group(0) @binding(2) var<storage, read> unused_data: array<vec4f>;
    fn read_color() -> vec4f { return colors[0]; }
    @vertex fn vs() -> @builtin(position) vec4f { return positions[0]; }
    @fragment fn fs() -> @location(0) vec4f { return read_color(); }
  `);
  assert.deepEqual(
    reflection.bind_groups[0].map((binding) => binding.visibility),
    [1, 2, 0]
  );
});

test("material pipeline layouts use each reflected binding's stage mask", () => {
  // Isolate the class from browser-only imports (including Vite's WASM loader).
  // Execute its real pipeline method with CPU-only WebGPU collaborators.
  const source = readFileSync(
    new URL("../../engine/src/renderer/material.js", import.meta.url),
    "utf8"
  );
  const class_source = source.slice(
    source.indexOf("export class MaterialTemplate"),
    source.indexOf("export class Material {")
  );
  const MaterialTemplate = runInNewContext(
    class_source.replace("export class", "class") + "\nMaterialTemplate;",
    {
      MaterialPassType,
      ShaderResourceType,
      GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
      Shader: { resource_type_from_reflection_type: (type) => type },
      BindGroup: { create_layout: (name, bindings) => bindings },
      PipelineState: { create_render: (name, descriptor) => descriptor },
    }
  );
  const template = Object.create(MaterialTemplate.prototype);
  const bindings = [1, 2, 0, undefined].map((visibility, binding) => ({
    binding,
    visibility,
    access: "read",
    resourceType: ShaderResourceType.Storage,
  }));
  Object.assign(template, {
    name: "stage_visibility_test",
    shader: {
      module: {},
      reflection: { get_bind_groups: () => [bindings], entry: { fragment: [] } },
    },
    pipeline_state_config: {},
  });
  const pipeline = template.create_pipeline_state([]);
  assert.deepEqual(
    Array.from(pipeline.bind_layouts[0], (binding) => binding.visibility),
    [1, 2, 0, 3]
  );
});

test("visibility reconstructs distant triangle planes through the half-float motion channel", () => {
  const helper = readFileSync(
    new URL(
      "../../assets/engine/shaders/visibility/visibility_position_correction.wgsl",
      import.meta.url
    ),
    "utf8"
  );
  const source = `
    struct TestView {
        projection_matrix: mat4x4<f32>,
        view_position: vec4<f32>,
        view_direction: vec4<f32>,
        view_matrix: mat4x4<f32>,
    };
    @group(0) @binding(0) var<storage, read_write> results: array<vec4<f32>>;
    @group(0) @binding(1) var<storage, read> view_buffer: array<TestView>;

    fn safe_normalize(value: vec3<f32>) -> vec3<f32> {
        return normalize(value);
    }

    // Orthographic depth reconstruction below the floor.
    fn reconstruct_world_position(uv: vec2<f32>, depth: f32, view_index: u32) -> vec3<f32> {
        return vec3<f32>(600.0, -0.05, 800.0);
    }

    ${helper}

    @compute @workgroup_size(1) fn cs() {
        // Both triangle positions are on y=0, toward the camera from the depth sample.
        let perspective_position = vec3<f32>(599.25094, 0.0, 799.00125);
        let orthographic_position = vec3<f32>(600.0, 0.0, 800.0);
        for (var i = 0u; i < 2u; i = i + 1u) {
            let position = select(perspective_position, orthographic_position, i == 1u);
            let uv = vec2<f32>(0.1245, 0.52478125);
            let vertex = vec3<f32>(-500.0, 0.0, 1200.0);
            let face = vec3<f32>(0.0, 10000.0, 0.0);
            let residual = visibility_encode_position_correction(vertex, face, uv, 1.0 - 1.0 / 4096.0, i);
            let stored = unpack2x16float(pack2x16float(vec2<f32>(residual, 0.0))).x;
            let corrected = visibility_reconstruct_corrected_position(uv, 1.0 - 1.0 / 4096.0, stored, i);
            results[i] = vec4<f32>(corrected - position, stored);
        }
    }
  `;
  const results = new Float32Array(8);
  const view_stride = 40;
  const views = new Float32Array(view_stride * 2);
  views[0] = views[5] = 1;
  views.set([0.001, -0.0005, -1, -1], 8);
  views[14] = -800 / 4096; // Depth sample at 800 units, before plane correction.
  views.set([-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, -40, 0, 1], 24);
  views.set([0, 40, 0, 1], 16); // Perspective camera position.
  views[view_stride + 15] = 1; // Orthographic projection's bottom-right element.
  views.set([0, -1, 0, 0], view_stride + 20);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, {
    0: { 0: results, 1: views },
  });
  for (const offset of [0, 4]) {
    assert.ok(results[offset + 3] < 0, "the correction moves back toward the camera");
    for (const error of results.subarray(offset, offset + 3)) {
      assert.ok(Math.abs(error) < 0.001, `reconstruction error: ${error}`);
    }
  }
});

const surface_cache_source = readFileSync(
  new URL("../../assets/engine/shaders/gi/surface_cache_common.wgsl", import.meta.url),
  "utf8"
).replace(/^#include.*$/gm, "");

test("RTGI read and feedback views agree on the persistent cell layout", () => {
  const reflect = new WgslReflect(`const INVALID_IDX = 0xffffffffu;\n${surface_cache_source}`);
  const read_cell = reflect.structs.find(({ name }) => name === "SurfaceCacheCell");
  const write_cell = reflect.structs.find(({ name }) => name === "SurfaceCacheWritableCell");
  const layout = (cell) => cell.members.map(({ name, offset, size }) => [name, offset, size]);

  assert.equal(read_cell.size, 64);
  assert.equal(write_cell.size, read_cell.size);
  assert.deepEqual(layout(write_cell), layout(read_cell));
  const work = reflect.structs.find(({ name }) => name === "RTGIRayWork");
  const trace = reflect.structs.find(({ name }) => name === "RTGITraceWork");
  assert.equal(work.size, 32);
  assert.equal(trace.size, work.size);
  assert.deepEqual(layout(trace), [
    ["a", 0, 16],
    ["direction_or_level", 16, 4],
    ["light_scale", 20, 4],
    ["trace_index", 24, 4],
    ["sequence", 28, 4],
  ]);
});

test("RTGI publication releases claims without changing inherited leases or payloads", () => {
  const publish = readFileSync(
    new URL("../../assets/engine/shaders/gi/surface_cache_publish.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `const INVALID_IDX = 0xffffffffu;\n${surface_cache_source}\n${publish}`;
  const cells = new Uint32Array(128 * 16);
  cells[16] = 42;
  cells[32] = 0x80000015;
  cells[33] = 0xffffffff;
  cells[127 * 16] = 0xffffffff;
  const expected = cells.slice();
  expected[32] = 21;
  expected[127 * 16] = 0x7fffffff;
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 1: { 0: cells } });
  assert.ok(cells.every((word, i) => word === expected[i]));
});

test("RTGI cache slices visit every slot once and ignore expired observations", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;

    @compute @workgroup_size(1) fn cs() {
        var params = SurfaceCacheParams(vec2<u32>(1), 0u, 16u, 0.5, 128.0, 48u, 16.0);
        for (var frame = 10u; frame < 14u; frame++) {
            params.frame = frame;
            for (var slot = 0u; slot < 4u; slot++) {
                let index = surface_cache_update_index(slot, params);
                result[index] = result[index] + 1u;
            }
        }
        params.frame = 80u;
        result[16] = u32(surface_cache_is_live(0u, params));
        result[17] = u32(surface_cache_is_live(31u, params));
        result[18] = u32(surface_cache_is_live(32u, params));
        result[19] = u32(surface_cache_is_live(80u, params));
    }
  `;
  const result = new Uint32Array(20);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result.subarray(0, 16)], Array(16).fill(1));
  assert.deepEqual([...result.subarray(16)], [0, 0, 1, 1]);
});

test("RTGI rejects separated surfaces even when just one plane detects the gap", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    fn decode_octahedral(uv: vec2<f32>) -> vec3<f32> {
        return normalize(vec3<f32>(uv.x, 0.0, 1.0));
    }
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn cs() {
        let tangent = vec3<f32>(0.3, 0.0, 0.0);
        let gap = vec3<f32>(0.0, 0.0, 0.01);
        let tilted = 0x4000u;
        result[0] = u32(surface_cache_matches(tangent, 0u, 0u, 0.5));
        result[1] = u32(surface_cache_matches(gap, 0u, 0u, 0.5));
        result[2] = u32(surface_cache_matches(tangent, tilted, 0u, 0.5));
        result[3] = u32(surface_cache_matches(tangent, 0u, tilted, 0.5));
        result[4] = u32(surface_cache_matches(vec3<f32>(0.0), 0u, 0xffffu, 0.5));
        result[5] = u32(surface_cache_matches(vec3<f32>(0.34, 0.34, 0.0), 0u, 0u, 0.375));
        result[6] = u32(surface_cache_matches(vec3<f32>(0.0, 0.0, 0.018), 0u, 0u, 0.625));
    }
  `;
  const result = new Uint32Array(7);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [1, 0, 0, 0, 0, 1, 0]);
});

test("RTGI short rays reject distant cache anchors and full cells have no radial cutoff", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn cs() {
        let corner = vec3<f32>(0.34, 0.34, 0.0);
        result[0] = surface_cache_support(corner, 0.05, 0.375);
        result[1] = surface_cache_support(corner, 0.375, 0.375);
        result[2] = surface_cache_support(vec3<f32>(0.01), 0.05, 0.375);
        result[3] = surface_cache_support(corner, 0.3749, 0.375);
        let color = surface_cache_decode(surface_cache_encode(vec3<f32>(38.0, 12.0, 1.0)));
        result[4] = color.x;
        result[5] = color.y;
        result[6] = color.z;
    }
  `;
  const result = new Float32Array(7);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result.subarray(0, 3)], [0, 1, 1]);
  assert.ok(result[3] > 0.999);
  for (const [i, value] of [38, 12, 1].entries()) assert.ok(Math.abs(result[i + 4] - value) < 0.13);
});

test("RTGI confidence does not attenuate a young cell's irradiance", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn cs() {
        let estimate = vec4<f32>(4.0, 2.0, 1.0, 1.0);
        result[0] = surface_cache_resolve(0u, estimate, 4u).x;
        let base = surface_cache_encode(estimate.xyz);
        result[1] = surface_cache_resolve(base, estimate, 4u).x;
    }
  `;
  const result = new Float32Array(2);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.equal(result[0], 1);
  assert.ok(Math.abs(result[1] - 4) < 0.02);
});

test("RTGI spreads a bright hit over four frames without a jump at slice rollover", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn cs() {
        let estimate = vec4<f32>(4.0, 2.0, 1.0, 16.0);
        var base = 0u;
        for (var frame = 10u; frame <= 14u; frame++) {
            let elapsed = surface_cache_elapsed(frame, 5u);
            let value = surface_cache_resolve(base, estimate, elapsed);
            result[frame - 10u] = value.x;
            if elapsed == 4u {
                base = surface_cache_encode(value);
            }
        }
    }
  `;
  const result = new Float32Array(5);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result.subarray(0, 4)], [0.25, 0.5, 0.75, 1]);
  assert.ok(Math.abs(result[4] - 1.1875) < 0.005);
});

test("RTGI cache separates wall contacts, expires blockers and ignores parallel hits", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    fn decode_octahedral(uv: vec2<f32>) -> vec3<f32> {
        return normalize(vec3<f32>(uv.x - 0.5, uv.y - 0.5, 0.0));
    }
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn cs() {
        let wall = 0x8000ffffu;
        let floor_normal = 0xffff8000u;
        let delta = vec3<f32>(0.3, 0.0, 0.0);
        var plane = surface_cache_blocker(0u, delta, wall, floor_normal, 0.625, true);
        result[0] = u32(surface_cache_blocked(delta * 1.2, plane, 0.625));
        result[1] = u32(surface_cache_blocked(delta * 0.9, plane, 0.625));
        result[2] = u32(surface_cache_blocked(-delta, plane, 0.625));
        result[3] = u32(surface_cache_blocked(vec3<f32>(0.0, 0.0, 0.3), plane, 0.625));
        result[4] = surface_cache_blocker(0u, delta, wall, wall, 0.625, true);
        for (var i = 0; i < 15; i++) {
            plane = surface_cache_blocker(plane, delta, wall, floor_normal, 0.625, false);
        }
        result[5] = u32(surface_cache_blocked(delta * 1.2, plane, 0.625));
        result[6] = surface_cache_blocker(plane, delta, wall, floor_normal, 0.625, false);
    }
  `;
  const result = new Uint32Array(7);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [1, 1, 0, 0, 0, 1, 0]);
});

test("RTGI secondary light choices cover the full list in each 16-visit block", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    fn hash(x: u32) -> u32 { return x; }
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        result[id.x] = surface_cache_light_bits(37u, id.x) >> 28u;
    }
  `;
  const result = new Uint32Array(32);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 32, { 0: { 0: result } });
  assert.equal(new Set(result.subarray(0, 16)).size, 16);
  assert.equal(new Set(result.subarray(16)).size, 16);
});

const src_common = readFileSync(
  new URL("../../assets/engine/shaders/gi/src_common.wgsl", import.meta.url),
  "utf8"
);

test("glTF shared UVs rotate after scale without changing the source or doubling normal tiling", () => {
  const map = {
    extensions: {
      KHR_texture_transform: { scale: [2, 3], rotation: Math.PI / 2, offset: [-2, 1] },
    },
  };
  const material = {
    pbrMetallicRoughness: { baseColorTexture: map },
    normalTexture: structuredClone(map),
  };
  const source = new Float32Array([0.25, 0.5]);
  assert.deepEqual([...transform_uvs(source, shared_uv_transform(material))], [-3.5, 1.5]);
  assert.deepEqual([...source], [0.25, 0.5]);
  assert.equal(normal_uv_transform(material), null);
  material.pbrMetallicRoughness.baseColorTexture = {};
  material.normalTexture.extensions.KHR_texture_transform = { scale: [80, 80], offset: [0, -79] };
  assert.equal(shared_uv_transform(material), null);
  assert.deepEqual(normal_uv_transform(material), [80, 80, 0, -79]);
});

test("RTGI preserves cool-white panel radiance and bounds full slots below u32 overflow", () => {
  const deposit = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_deposit.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${src_common}
    ${deposit.slice(deposit.indexOf("fn src_quantize_radiance"), deposit.indexOf("fn src_deposit_lod"))}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check() {
      let q = src_quantize_radiance(vec3<f32>(1800.0,1900.0,2000.0));
      result[0] = q.x;
      result[1] = q.y;
      result[2] = q.z;
      result[3] = src_quantize_radiance(vec3<f32>(65504.0)).x;
      result[4] = SRC_MAX_SLOT_SAMPLES;
    }`;
  const result = new Uint32Array(5);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result.slice(0, 3)], [1800 * 1024, 1900 * 1024, 2000 * 1024]);
  assert.ok(result[3] >= result[2] && result[3] * result[4] < 2 ** 32);
});

test("RTGI deposits distant light exactly once when any parent pool is full", () => {
  const deposit = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_deposit.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${src_common.replace("SRC_MAX_PROBES_0 * 16u", "1u")}
    ${deposit.slice(deposit.indexOf("@group(1) @binding(6)"), deposit.indexOf("@group(1) @binding(10)"))}
    var<private> last_level: u32;
    fn src_lookup_local(level: u32, grid: vec3<i32>, key: u32) -> u32 {
      return select(INVALID_IDX, 0u, level <= last_level);
    }
    ${deposit.slice(deposit.indexOf("fn src_deposit_lod"), deposit.indexOf("@compute"))}
    @compute @workgroup_size(1) fn check_deposit() {
      for (var level = 0u; level < 4u; level++) {
        last_level = level;
        src_deposit_lod(vec3<f32>(0.0), 0u, vec3<u32>(7u, 11u, 13u),
          65504.0, 0u, vec3<u32>(0u), vec3<f32>(0.0, 1.0, 0.0));
      }
    }
  `;
  const slots = Array.from({ length: 4 }, () => new Uint32Array(8));
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_deposit", 1, {
    1: { 6: slots[0], 7: slots[1], 8: slots[2], 9: slots[3] },
  });
  for (let level = 0; level < 4; level++) {
    assert.deepEqual([...slots[level].slice(0, 4)], [7, 11, 13, (3 - level) * 65537 + 1]);
  }
  slots[0][3] = 2048;
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_deposit", 1, {
    1: { 6: slots[0], 7: slots[1], 8: slots[2], 9: slots[3] },
  });
  assert.deepEqual([...slots[0].slice(0, 4)], [7, 11, 13, 2048]);
  assert.deepEqual([...slots[3].slice(0, 4)], [14, 22, 26, 2]);

  const black = source.replace("7u, 11u, 13u", "0u");
  new WgslExec(new WgslParser().parse(black)).dispatchWorkgroups("check_deposit", 1, {
    1: { 6: slots[0], 7: slots[1], 8: slots[2], 9: slots[3] },
  });
  assert.deepEqual([...slots[3].slice(0, 4)], [14, 22, 26, 3]);
});

test("RTGI cache spacing blends continuously and saturates at the last shell", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_shells(@builtin(global_invocation_id) id: vec3<u32>) {
      let radius = 6.0 * f32(1u << id.x);
      result[id.x * 3u] = surface_cache_lod(radius * 0.875);
      result[id.x * 3u + 1u] = surface_cache_lod(radius * 0.99999);
      result[id.x * 3u + 2u] = surface_cache_lod(radius * 1.00001);
    }
  `;
  const result = new Float32Array(24);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_shells", 8, {
    0: { 0: result },
  });
  for (let i = 0; i < 8; i++) {
    assert.equal(result[i * 3], Math.min(6, i + 0.5));
    assert.ok(Math.abs(result[i * 3 + 1] - result[i * 3 + 2]) < 1e-5);
  }
});

test("RTGI rough metal receives broad reflected light without adding a diffuse floor", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn cs() {
        result[0] = src_indirect_weight(0.0, 1.0);
        result[1] = src_indirect_weight(1.0, 0.1);
        result[2] = src_indirect_weight(1.0, 0.7);
        result[3] = src_indirect_weight(1.0, 1.0);
        result[4] = src_indirect_weight(0.5, 1.0);
    }
  `;
  const result = new Float32Array(5);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.equal(result[0], 1);
  assert.equal(result[1], 0);
  assert.ok(result[2] > 0 && result[2] < 1);
  assert.ok(Math.abs(result[3] - (1 - Math.LN2)) < 1e-6);
  assert.ok(Math.abs(result[4] - (result[0] + result[3]) / 2) < 1e-6);
});

test("RTGI covers the azimuth on checkerboard revisits within one history window", () => {
  const source = `
    struct Frame { frame_index: f32, };
    var<private> frame_info: Frame;
    fn hash(x: u32) -> u32 { return x; }
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> samples: array<vec2<f32>>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        frame_info.frame_index = f32(id.x * 2u);
        let index = src_world_ray_index(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.075);
        samples[id.x] = src_r2(index);
    }
  `;
  const samples = new Float32Array(32);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 16, { 0: { 0: samples } });
  assert.equal(new Set(samples.filter((_, i) => i % 2 === 0)).size, 16);
  const quadrants = new Set();
  for (let i = 0; i < 8; i += 2) quadrants.add(Math.floor(samples[i] * 4));
  assert.ok(quadrants.size >= 3);
});

test("RTGI holds a world-seeded quarter of primary directions without changing the animated sequence", () => {
  const source = `
    fn hash(x: u32) -> u32 { return x; }
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check_primary() {
        for (var i = 0u; i < 16u; i++) {
            let world = 0xfffffff0u + i;
            let frame = 1234u;
            let animated = world + frame * SRC_FRAME_STRIDE;
            result[3u * i] = src_primary_ray_index(animated, frame);
            result[3u * i + 1u] = src_primary_ray_index(animated + SRC_FRAME_STRIDE, frame + 1u);
            result[3u * i + 2u] = animated;
        }
    }
  `;
  const result = new Uint32Array(48);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_primary", 1, {
    0: { 0: result },
  });
  const stride = 7685310;
  let heldCount = 0;
  for (let i = 0; i < 16; i++) {
    const world = (0xfffffff0 + i) >>> 0;
    const animated = (world + 1234 * stride) >>> 0;
    const expectedHeld = ((world ^ 0xc2b2ae35) & 3) === 0;
    assert.equal(result[3 * i + 2], animated);
    assert.equal(result[3 * i], expectedHeld ? world : animated);
    assert.equal(result[3 * i + 1], expectedHeld ? world : (animated + stride) >>> 0);
    heldCount += Number(expectedHeld);
  }
  assert.equal(heldCount, 4);
});

test("RTGI separates six receiving faces while preserving the spacing LOD", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check_faces() {
      for (var i = 0u; i < 6u; i++) {
        var normal = vec3<f32>(0.001);
        normal[i / 2u] = select(1.0, -1.0, i % 2u == 1u);
        result[i] = src_receiver_key(11u, normal);
        result[i+6u] = result[i] & SRC_LOD_MASK;
      }
    }
  `;
  const result = new Uint32Array(12);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_faces", 1, {
    0: { 0: result },
  });
  assert.equal(new Set(result.subarray(0, 6)).size, 6);
  assert.deepEqual([...result.subarray(6)], Array(6).fill(11));
});

test("RTGI isolates parallel trim inside a probe while retaining directional parent support", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check_layers() {
      let normal = vec3<f32>(0.0, 0.0, -1.0);
      let wall = vec3<f32>(0.0, 0.0, -0.12);
      let trim = vec3<f32>(0.0, 0.0, -0.145);
      result[0] = src_layer_key(0u, normal, wall);
      result[1] = src_layer_key(0u, normal, trim);
      result[2] = src_layer_key(0u, normal, wall + vec3<f32>(0.1, 0.3, 0.00001));
      result[3] = result[0] & SRC_FACE_LOD_MASK;
      result[4] = result[1] & SRC_FACE_LOD_MASK;
      result[5] = src_layer_key(0u, -normal, wall) & SRC_FACE_LOD_MASK;
    }
  `;
  const result = new Uint32Array(6);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_layers", 1, {
    0: { 0: result },
  });
  assert.notEqual(result[0], result[1]);
  assert.equal(result[0], result[2]);
  assert.equal(result[3], result[4]);
  assert.notEqual(result[3], result[5]);
});

test("RTGI keeps a ceiling on one grid slice and reproduces a linear field through a strafe", () => {
  const shade = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_shade.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    ${src_common}
    ${shade.slice(shade.indexOf("fn src_plane_kernel"), shade.indexOf("fn src_sample_lod"))}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_plane(@builtin(global_invocation_id) id: vec3<u32>) {
      let n = vec3<f32>(0.0, -1.0, 0.0);
      let pos = vec3<f32>(f32(id.x) / 16.0 - 1.0, select(-0.00001, 0.00001, id.x % 2u == 0u), -0.17);
      let grid = src_grid_position(pos, 1.0, src_layer_key(0u, n, pos));
      let base = floor(grid);
      var sum = vec2<f32>(0.0);
      for (var i = 0; i < 9; i++) {
        let center = base + vec3<f32>(f32(i % 3) - 0.5, 0.5, f32(i / 3) - 0.5);
        sum += vec2<f32>(1.0, center.x) * src_plane_kernel(center - grid);
      }
      result[3u * id.x] = grid.y;
      result[3u * id.x + 1u] = sum.x;
      result[3u * id.x + 2u] = sum.y;
    }
  `;
  const result = new Float32Array(33 * 3);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_plane", 33, {
    0: { 0: result },
  });
  for (let i = 0; i < 33; i++) {
    assert.equal(result[3 * i], 0.5);
    assert.ok(Math.abs(result[3 * i + 1] - 1) < 1e-6);
    assert.ok(Math.abs(result[3 * i + 2] - (i / 16 - 1)) < 1e-6);
  }
});

test("RTGI analytic resampling preserves unequal light energy across candidate rotations", () => {
  const trace = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_trace.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    const INVALID_IDX = 0xffffffffu;
    struct Light { position: vec4<f32>, color: vec4<f32>, intensity: f32, light_type: f32 }
    struct Header { light_count: u32 }
    struct Lights { header: Header, lights: array<Light, 8> }
    var<private> dense_lights_buffer: Lights;
    struct Params { max_ray_length: f32 }
    var<private> params: Params;
    fn hash(n: u32) -> u32 { return n; }
    fn uint_to_normalized_float(n: u32) -> f32 { return 0.0; }
    fn luminance(c: vec3<f32>) -> f32 { return c.x; }
    fn get_light_dir(l: Light, p: vec3<f32>) -> vec3<f32> { return l.position.xyz; }
    fn get_light_attenuation(l: Light, p: vec3<f32>) -> f32 { return 1.0; }
    fn rtgi_origin(p: vec3<f32>, n: vec3<f32>, c: f32) -> vec3<f32> { return p; }
    fn rtgi_ray(p: vec3<f32>, d: vec3<f32>, t: f32) -> f32 { return t; }
    fn trace_ray_any(ray: ptr<function, f32>) -> bool { return false; }
    ${trace.slice(trace.indexOf("fn rtgi_visible_light"), trace.indexOf("@compute"))}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_lights() {
      let up = vec3<f32>(0.0, 1.0, 0.0);
      dense_lights_buffer.header.light_count = 8u;
      for (var i = 0u; i < 8u; i++) {
        dense_lights_buffer.lights[i] = Light(vec4<f32>(up, 0.0), vec4<f32>(1.0), f32(i), 0.0);
      }
      for (var i = 0u; i < 8u; i++) {
        let pick = rtgi_visible_light(vec3<f32>(0.0), up, f32(i) / 8.0, 0u);
        result[i] = f32(pick.x) * bitcast<f32>(pick.y);
      }
    }
  `;
  const result = new Float32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_lights", 1, {
    0: { 0: result },
  });
  for (let i = 0; i < result.length; i++) {
    const expected = i % 2 === 0 ? 2 * (0 + 2 + 4 + 6) : 2 * (1 + 3 + 5 + 7);
    assert.ok(Math.abs(result[i] - expected) < 0.001);
  }
});

test("RTGI balances emitter and hemisphere energy across projected solid angles", () => {
  const common = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_emissive_common.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    fn uniform_hemisphere_pdf() -> f32 { return 0.159154943; }
    ${common}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_pdf() {
      let h = uniform_hemisphere_pdf();
      let p = rtgi_triangle_pdf(9.0, 0.5, 2.0);
      result[0] = p;
      result[1] = rtgi_primary_weight(0.0, h, 1u);
      result[2] = rtgi_primary_weight(h, h, 1u);
      result[3] = rtgi_primary_weight(p, h, 2u) + 2.0 * p * rtgi_guided_weight(p, h, 0.25, 2u) / 0.25;
      let cosine = 0.025;
      result[4] = rtgi_primary_weight(p, cosine, 1u) + p * rtgi_guided_weight(p, cosine, cosine, 1u) / cosine;
      result[5] = rtgi_primary_weight(p, h, 2u);
      var center = vec2<f32>(0.0);
      for (var i = 0u; i < 4u; i++) {
        center += rtgi_triangle_stratum(vec2<f32>(1.0 / 3.0), i) * 0.25;
      }
      result[6] = center.x;
      result[7] = center.y;
    }
  `;
  const result = new Float32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_pdf", 1, {
    0: { 0: result },
  });
  assert.deepEqual([...result.subarray(0, 3)], [9, 1, 0.5]);
  assert.ok(Math.abs(result[3] - 1) < 1e-6);
  assert.ok(Math.abs(result[4] - 1) < 1e-6);
  assert.ok(result[5] > 0 && result[5] < 0.0001);
  assert.ok(Math.abs(result[6] - 1 / 3) < 1e-6);
  assert.ok(Math.abs(result[7] - 1 / 3) < 1e-6);
});

test("RTGI primary emission uses the full candidate distribution even when another light wins", () => {
  const prepare = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_emissive_prepare.wgsl", import.meta.url),
    "utf8"
  );
  const common = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_emissive_common.wgsl", import.meta.url),
    "utf8"
  );
  const cache = readFileSync(
    new URL(
      "../../engine/src/renderer/global_illumination/radiance_caches/surface_cache.js",
      import.meta.url
    ),
    "utf8"
  );
  const buckets = Number(cache.match(/const EMITTER_BUCKETS = (\d+)/)[1]);
  const words = Number(cache.match(/const RAY_WORDS = (\d+)/)[1]);
  const source = `
    const INVALID_IDX = 0xffffffffu;
    const PI = 3.14159265;
    fn hash(x: u32) -> u32 { return 0u; }
    fn uint_to_normalized_float(x: u32) -> f32 { return 0.0; }
    fn luminance(rgb: vec3<f32>) -> f32 { return rgb.x; }
    struct RTGIRayWork { a: vec4<u32>, b: vec4<u32> }
    struct Light { triangle: vec4<u32>, position_radius: vec4<f32>, normal_area: vec4<f32>, radiance_weight: vec4<f32> }
    struct Lights { lights: array<Light, 3> }
    var<private> emitters: Lights;
    fn emissive_projected_area(l: Light, dir: vec3<f32>, d: f32) -> f32 { return 1.0; }
    ${common}
    ${prepare.slice(prepare.indexOf("struct EmitterChoice"), prepare.indexOf("fn rtgi_extra_sample"))}
    ${prepare.slice(prepare.indexOf("fn rtgi_select_emitter"), prepare.indexOf("@compute"))}
    @group(0) @binding(0) var<storage, read> ray_work: array<RTGIRayWork>;
    @group(0) @binding(1) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_candidates() {
      let up = vec3<f32>(0.0, 1.0, 0.0);
      let hit = RTGIRayWork(vec4<u32>(1u), vec4<u32>(bitcast<u32>(2.0)));
      emitters.lights[1] = Light(hit.a, vec4<f32>(up * 2.0, 0.0), vec4<f32>(-up, 2.0), vec4<f32>(1.0));
      emitters.lights[2] = Light(vec4<u32>(2u), vec4<f32>(up * 3.0, 0.0), vec4<f32>(-up, 2.0), vec4<f32>(3.0));
      let choice = rtgi_select_emitter(vec3<f32>(0.0), up, 0u, hit, up);
      result[0] = f32(choice.index);
      result[1] = choice.weight / choice.total;
      result[2] = choice.hit_density / choice.total;
      emitters.lights[1] = Light(hit.a, vec4<f32>(up * 14.0, 0.0), vec4<f32>(-up, 19.2), vec4<f32>(1.0));
      let before = rtgi_select_emitter(vec3<f32>(-0.001, 0.0, 0.0), up, 0u, hit, up);
      let after = rtgi_select_emitter(vec3<f32>(0.001, 0.0, 0.0), up, 0u, hit, up);
      result[3] = before.hit_support;
      result[4] = after.hit_support;
      result[5] = rtgi_emitter_support(28.0 * 28.0, rtgi_emitter_width(19.2));
      result[6] = rtgi_emitter_support(32.0 * 32.0, rtgi_emitter_width(19.2));
    }
  `;
  const work = new Uint32Array((buckets + 2) * words);
  // Both grids contain only cell (0, 0, 0), with inverted sign-biased minima.
  work.fill(0x7fffffff, 0, 3);
  work.fill(0x80000000, 4, 7);
  work.copyWithin(words, 0, words);
  work[2 * words] = 1;
  work[3 * words - 1] = 2;
  const result = new Float32Array(7);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_candidates", 1, {
    0: { 0: work, 1: result },
  });
  assert.deepEqual([...result.subarray(0, 5)], [2, 0.75, 0.5, 1, 1]);
  assert.ok(result[5] > 0 && result[5] < 1);
  assert.equal(result[6], 0);
});

test("TAA limits isolated spikes without clipping axial or diagonal highlights", () => {
  const taa = readFileSync(
    new URL("../../assets/engine/shaders/effects/taa_resolve.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${taa}
    fn luminance(rgb: vec3<f32>) -> f32 { return rgb.x; }
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_highlights() {
      let dark = vec4<f32>(0.0);
      let spike = vec3<f32>(100.0, 50.0, 0.0);
      let isolated = highlight_limit(vec4<f32>(20.0, 20.0, 0.0, 0.0), dark);
      let filtered = limit_highlight(spike, isolated);
      result[0] = filtered.x;
      result[1] = filtered.y;
      let axial = highlight_limit(vec4<f32>(100.0, 0.0, 100.0, 0.0), dark);
      let diagonal = highlight_limit(dark, vec4<f32>(0.0, 100.0, 0.0, 100.0));
      result[2] = limit_highlight(spike, axial).x;
      result[3] = limit_highlight(spike, diagonal).x;
    }
  `;
  const result = new Float32Array(4);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_highlights", 1, {
    0: { 0: result },
  });
  assert.ok(result[0] > 0 && result[0] < 0.1);
  assert.equal(result[1], result[0] / 2);
  assert.equal(result[2], 100);
  assert.equal(result[3], 100);
});

test("TAA preserves stationary edge history through brightness changes", () => {
  const taa = readFileSync(
    new URL("../../assets/engine/shaders/effects/taa_resolve.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${taa}
    fn luminance(rgb: vec3<f32>) -> f32 { return rgb.x; }
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_feedback() {
      let lit = vec3<f32>(1.0);
      let dark = vec3<f32>(0.0);
      result[0] = taa_feedback(0.1, true, 0.0, lit, dark, lit);
      result[1] = taa_feedback(0.1, false, 2.0, lit, dark, lit);
      result[2] = taa_feedback(0.5, true, 0.0, dark, lit, lit);
    }
  `;
  const result = new Float32Array(3);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_feedback", 1, {
    0: { 0: result },
  });
  assert.equal(result[0], Math.fround(0.1));
  assert.ok(result[1] > result[0]);
  assert.equal(result[2], 0.5);
});

test("TAA removes unequal jitter from resolved history but not previous G-buffer coordinates", () => {
  const taa = readFileSync(
    new URL("../../assets/engine/shaders/effects/taa_resolve.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${taa}
    @group(0) @binding(0) var<storage, read_write> result: array<vec2<f32>>;
    @compute @workgroup_size(1) fn check_uv() {
      let jitter = vec2<f32>(0.001, -0.002);
      let delta = jitter - vec2<f32>(0.003, 0.004);
      let motion = delta + vec2<f32>(0.1, 0.2);
      let uv = vec2<f32>(0.5);
      result[0] = taa_history_uv(uv, delta, delta);
      result[1] = taa_history_uv(uv, motion, delta);
      result[2] = taa_previous_sample_uv(uv + ndc_jitter_to_uv(jitter), motion);
    }
  `;
  const result = new Float32Array(6);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_uv", 1, {
    0: { 0: result },
  });
  assert.deepEqual(
    Array.from(result, (v) => Math.round(v * 10000)),
    [5000, 5000, 4500, 6000, 4515, 5980]
  );
});

test("RTGI keeps stationary history through a noisy sample but rejects unreliable history", () => {
  const shade = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_shade.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${src_common}
    ${shade}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_history() {
        result[0] = src_history_count(16.0, 0.0, 1.0, 1.0);
        result[1] = src_history_count(16.0, 1.0, 1.0, 1.0);
        result[2] = src_history_count(16.0, 0.0, 0.0, 0.0);
        result[3] = src_history_count(1.0, 0.0, 1.0, 0.0);
        let base = vec3<f32>(0.25);
        let neon = vec3<f32>(0.0, 100.0, 100.0);
        let flash = src_accumulate(base, neon, 8.0, 0.0, 0.0);
        let next_count = src_history_count(flash.w, 0.0, 1.0, 1.0);
        result[4] = flash.y;
        result[5] = src_accumulate(flash.xyz, neon, next_count, 0.0, src_history_trend(flash.w)).y;
        result[6] = src_accumulate(base, neon, 1.0, 1.0, 0.0).y;
        result[7] = src_accumulate(base, vec3<f32>(0.0), 8.0, 0.0, 0.0).y;
        var steady = vec4<f32>(base, 7.5);
        var alternating = steady;
        for (var i = 0u; i < 8u; i++) {
            steady = src_accumulate(steady.xyz, vec3<f32>(0.375), 8.0, 0.0, src_history_trend(steady.w));
            let sample = select(0.375, 0.125, i % 2u == 1u);
            alternating = src_accumulate(alternating.xyz, vec3<f32>(sample), 8.0, 0.0, src_history_trend(alternating.w));
            result[8] = max(result[8], abs(alternating.x - base.x));
        }
        result[9] = steady.x;
        result[10] = src_motion_sample(neon, vec4<f32>(base, 4.0), 1.0, 1.0).y;
        result[11] = src_motion_sample(neon, vec4<f32>(base, 1.0), 1.0, 1.0).y;
        result[12] = src_motion_sample(neon, vec4<f32>(base, 4.0), 1.0, 0.25).y;
        let dark = vec3<f32>(0.002);
        result[13] = f32(src_stale_highlight(neon, dark, 0.25, false, 0.0));
        result[14] = f32(src_stale_highlight(neon, dark, 1.0, true, 0.0));
        result[15] = f32(src_stale_highlight(neon, dark, 1.0, false, 0.0));
        result[16] = f32(src_stale_highlight(neon, dark, 1.0, false, -0.51));
        result[17] = f32(src_stale_highlight(dark, neon, 0.25, true, 0.0));
        result[18] = f32(src_stale_highlight(base, base * 0.5, 0.0, false, 0.0));
        let moving_count = src_history_count(8.0, 1.0, 1.0, 0.28);
        result[19] = moving_count;
        var moving = vec4<f32>(base, 7.5);
        for (var i = 0u; i < 8u; i++) {
            moving = src_accumulate(moving.rgb, vec3<f32>(0.375), moving_count, 1.0, src_history_trend(moving.w));
            if i == 0u {
                result[20] = moving.x;
            }
        }
        result[21] = moving.x;
    }
  `;
  const result = new Float32Array(22);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_history", 1, {
    0: { 0: result },
  });
  assert.deepEqual([...result.subarray(0, 4)], [8, 1, 1, 2]);
  assert.ok(result[4] > 0.25 && result[4] < 0.5);
  assert.ok(result[5] > 10);
  assert.equal(result[6], 100);
  assert.equal(result[7], 0.21875);
  assert.ok(result[8] < 0.01, `alternating sample drift: ${result[8]}`);
  assert.ok(result[9] > 0.33 && result[9] <= 0.375, `eight-frame response: ${result[9]}`);
  assert.ok(result[10] > 0.25 && result[10] < 1);
  assert.deepEqual([...result.subarray(11, 13)], [100, 100]);
  assert.deepEqual([...result.subarray(13, 19)], [1, 1, 0, 1, 0, 0]);
  assert.equal(result[19], 8);
  assert.ok(result[20] > 0.25 && result[20] < 0.26, `moving spike: ${result[20]}`);
  assert.ok(result[21] > 0.33 && result[21] <= 0.375, `moving response: ${result[21]}`);
});

test("RTGI limits isolated neon hits without desaturating them or clipping supported light", () => {
  const merge = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_merge_c0.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${src_common}
    ${merge}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check_limit() {
        let neon = vec3<f32>(100.0, 25.0, 0.0);
        result[0] = vec4<f32>(src_limit_direction(neon, 1.0, 5.0), 0.0);
        result[1] = vec4<f32>(src_limit_direction(neon, 16.0, 5.0), 0.0);
        result[2] = vec4<f32>(src_limit_direction(neon, 1.0, 120.0), 0.0);
    }
  `;
  const result = new Float32Array(12);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_limit", 1, {
    0: { 0: result },
  });
  assert.deepEqual([...result], [5, 1.25, 0, 0, 100, 25, 0, 0, 100, 25, 0, 0]);
});

test("RTGI fades viewport entry history without changing static or interior retention", () => {
  const shade = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_shade.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${src_common}
    ${shade}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_viewport_history() {
        let size = vec2<u32>(1024u, 512u);
        let half_left = vec2<f32>(14.0 / 1024.0, 0.5);
        let half_right = vec2<f32>(1.0 - half_left.x, 0.5);
        let half_top = vec2<f32>(0.5, 14.0 / 512.0);
        let half_bottom = vec2<f32>(0.5, 1.0 - half_top.y);
        result[0] = src_viewport_history_count(7.0, vec2<f32>(0.0, 0.5), size, vec2<f32>(-4.0, 0.0));
        result[1] = src_viewport_history_count(7.0, half_left, size, vec2<f32>(-4.0, 0.0));
        result[2] = src_viewport_history_count(7.0, half_right, size, vec2<f32>(4.0, 0.0));
        result[3] = src_viewport_history_count(7.0, half_top, size, vec2<f32>(0.0, -4.0));
        result[4] = src_viewport_history_count(7.0, half_bottom, size, vec2<f32>(0.0, 4.0));
        result[5] = src_viewport_history_count(7.0, half_left, size, vec2<f32>(4.0, 0.0));
        result[6] = src_viewport_history_count(7.0, vec2<f32>(0.0, 0.5), size, vec2<f32>(-0.25, 0.0));
        result[7] = src_viewport_history_count(7.0, vec2<f32>(0.0, 0.5), size, vec2<f32>(0.0));
        result[8] = src_viewport_history_count(7.0, vec2<f32>(0.5), size, vec2<f32>(4.0, 4.0));
        result[9] = src_viewport_history_count(1.0, half_left, size, vec2<f32>(-4.0, 0.0));
        result[10] = src_viewport_history_count(3.0, vec2<f32>(0.0, 0.0), size, vec2<f32>(-8.0, -8.0));
        result[11] = src_viewport_history_count(3.0, half_left, size, vec2<f32>(-4.0, 0.0));
    }
  `;
  const result = new Float32Array(12);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_viewport_history", 1, {
    0: { 0: result },
  });
  assert.deepEqual([...result], [1, 4.5, 4.5, 4.5, 4.5, 7, 7, 7, 7, 1, 1, 3]);
});

test("RTGI octahedral atlas gutters mirror the same edge without cross-seam light", () => {
  const merge = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_merge_c0.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${merge}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(8, 8) fn check_gutter(@builtin(local_invocation_id) id: vec3<u32>) {
        let texel = src_oct_atlas_source(id.x, id.y);
        result[id.y * 8u + id.x] = f32(texel.y * 6 + texel.x);
    }
  `;
  const result = new Float32Array(64);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_gutter", 1, {
    0: { 0: result },
  });
  const rows = Array.from({ length: 8 }, (_, y) => [...result.subarray(y * 8, y * 8 + 8)]);
  assert.deepEqual(rows[0], [35, 5, 4, 3, 2, 1, 0, 30]);
  for (let y = 0; y < 6; y++) {
    assert.deepEqual(rows[y + 1], [
      30 - 6 * y,
      ...Array.from({ length: 6 }, (_, x) => y * 6 + x),
      35 - 6 * y,
    ]);
  }
  assert.deepEqual(rows[7], [5, 35, 34, 33, 32, 31, 30, 0]);
});

test("RTGI weights Morton children by octahedral solid angle at every merge level", () => {
  const merge = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_merge.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    ${src_common}
    ${merge.slice(merge.indexOf("fn src_weight_direction"), merge.indexOf("fn src_far_complete"))}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        let level = id.z + 1u;
        let dim = 4u << level;
        if id.x >= dim || id.y >= dim { return; }
        let uv = (vec2<f32>(id.xy) + 0.5) / f32(dim);
        let d = src_dir_index(uv, level);
        let light = src_weight_direction(d, level, vec4<f32>(2.0, 0.0, 0.0, 1.0));
        let black = src_weight_direction(d, level, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        let missing = src_weight_direction(d, level, vec4<f32>(0.0));
        result[id.z * 1024u + id.y * dim + id.x] = vec4<f32>(light.r, light.w, black.w, missing.w);
    }
  `;
  const result = new Float32Array(3 * 1024 * 4);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", [32, 32, 3], {
    0: { 0: result },
  });
  for (let level = 1; level <= 3; level++) {
    const dim = 4 << level;
    for (let i = 0; i < dim * dim; i++) {
      const x = Math.abs((2 * (i % dim) + 1) / dim - 1);
      const y = Math.abs((2 * Math.floor(i / dim) + 1) / dim - 1);
      const z = 1 - x - y;
      const length = z < 0 ? Math.hypot(1 - y, 1 - x, z) : Math.hypot(x, y, z);
      const offset = ((level - 1) * 1024 + i) * 4;
      const weight = result[offset + 1];
      assert.ok(Math.abs(weight - length ** -3) < 1e-5, `C${level} bin ${i}: ${weight}`);
      assert.equal(result[offset], 2 * weight);
      assert.equal(result[offset + 2], weight);
      assert.equal(result[offset + 3], 0);
    }
  }
});

test("RTGI near-field interpolation reproduces child centers across negative grid coordinates", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> centers: array<vec4<f32>>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        let grid = vec3<i32>(i32(id.x) - 4, 1, -2);
        var sum = vec4<f32>(0.0);
        for (var i = 0u; i < SRC_PARENT_TAPS; i++) {
            let offset = src_parent_offset(grid, i);
            let parent = floor(vec3<f32>(grid) * 0.5) + vec3<f32>(offset) + 0.5;
            sum = sum + vec4<f32>(parent, 1.0) * src_parent_weight(offset);
        }
        centers[id.x] = sum / sum.w;
    }
  `;
  const centers = new Float32Array(32);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 8, { 0: { 0: centers } });
  for (let i = 0; i < 8; i++) {
    assert.deepEqual([...centers.subarray(i * 4, i * 4 + 3)], [(i - 3.5) / 2, 0.75, -0.75]);
  }
});

test("RTGI visits each pixel exactly once per cycle, including partial edge tiles", () => {
  const source = `
    fn hash(x: u32) -> u32 { return x; }
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> visits: array<u32>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        let pixel = src_sample_pixel(id.x, id.y, id.z);
        if pixel.x < 7 && pixel.y < 5 {
            let index = pixel.y * 7 + pixel.x;
            visits[index] = visits[index] + 1u;
        }
    }
  `;
  const visits = new Uint32Array(35);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", [4, 5, 2], {
    0: { 0: visits },
  });
  assert.deepEqual([...visits], Array(35).fill(1));
});

test("RTGI receiver curvature is zero on a sloped plane at the viewport edge", () => {
  const receiver = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_receiver.wgsl", import.meta.url),
    "utf8"
  )
    .split("// Near a depth break")[0]
    .replace(/^#include.*$/gm, "");
  const source = `
    ${receiver}
    @group(0) @binding(0) var depth_texture: texture_2d<f32>;
    @group(0) @binding(1) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_receiver(@builtin(global_invocation_id) id: vec3<u32>) {
      let size = vec2<i32>(textureDimensions(depth_texture));
      let pixel = vec2<i32>(id.xy);
      let x = vec2<i32>(1, 0);
      let y = vec2<i32>(0, 1);
      let last = size - 1;
      let center = textureLoad(depth_texture, pixel, 0).r;
      let lower = vec2<f32>(textureLoad(depth_texture, max(pixel - x, vec2<i32>(0)), 0).r,
                            textureLoad(depth_texture, max(pixel - y, vec2<i32>(0)), 0).r);
      let upper = vec2<f32>(textureLoad(depth_texture, min(pixel + x, last), 0).r,
                            textureLoad(depth_texture, min(pixel + y, last), 0).r);
      let curvature = src_receiver_depth_curvature(pixel, size, center, lower, upper, depth_texture);
      let index = 2 * (pixel.y * size.x + pixel.x);
      result[index] = curvature.x;
      result[index + 1] = curvature.y;
    }
  `;
  const ast = new WgslParser().parse(source);
  const measure = (width, height, sample) => {
    const texture = Float32Array.from({ length: width * height }, (_, i) =>
      sample(i % width, Math.floor(i / width))
    );
    const result = new Float32Array(width * height * 2).fill(NaN);
    new WgslExec(ast).dispatchWorkgroups("check_receiver", [width, height, 1], {
      0: {
        0: {
          texture: [texture.buffer],
          descriptor: { size: [width, height, 1], format: "r32float" },
        },
        1: result,
      },
    });
    return result;
  };

  const slope = (x, y) => (2 + 2 * x + y) / 32;
  assert.deepEqual([...measure(5, 5, slope)], new Array(50).fill(0));
  assert.deepEqual([...measure(2, 2, slope)], new Array(8).fill(0));

  const vertical_break = measure(5, 5, (x, y) => slope(x, y) + (x === 1 ? 0.25 : 0));
  assert.equal(vertical_break[0], 0.5);
  assert.equal(vertical_break[1], 0);
  const horizontal_break = measure(5, 5, (x, y) => slope(x, y) + (y === 3 ? 0.25 : 0));
  assert.equal(horizontal_break[40], 0);
  assert.equal(horizontal_break[41], 0.5);
});

// Run the production WGSL control flow under a deliberately weak CAS. Native
// drivers needn't expose a deterministic spurious failure on demand.
function probe_cas_writer(shader) {
  const start = shader.indexOf("    for (var probe =");
  const end = shader.indexOf("\n}\n", start);
  let body = shader.slice(start, end);
  const a = body.indexOf("if res.exchanged {");
  let cursor = body.indexOf("{", a) + 1,
    depth = 1;
  while (depth) {
    if (body[cursor] === "{") depth++;
    if (body[cursor] === "}") depth--;
    cursor++;
  }
  body = body.slice(0, a) + "if res.exchanged { publish(slot); return; }" + body.slice(cursor);
  body = body
    .replace(/let slot = .*?;/, "let slot = probe;")
    .replace(/atomicCompareExchangeWeak\(&hashmaps\[slot\]\.tag, 0u, kh.y\)/g, "cas(slot,kh.y)")
    .replace(/(\d)u\b/g, "$1")
    .replace(/if ([^\n{]+) \{/g, "if ($1) {");
  return runInNewContext(`(function (cas, publish, kh, SRC_HASH_PROBES) {
${body}
})`);
}
function probe_cas_fixture(source, spurious) {
  const tags = [71, 0, 0, 0],
    indices = [5, 0, 0, 0],
    attempts = [];
  probe_cas_writer(source)(
    (slot, tag) => {
      attempts.push(slot);
      const old_value = tags[slot];
      if (old_value !== 0 || spurious(slot, attempts)) return { old_value, exchanged: false };
      tags[slot] = tag;
      return { old_value, exchanged: true };
    },
    (slot) => {
      indices[slot] = 6;
    },
    { y: 83 },
    tags.length
  );
  const firstEmpty = tags.indexOf(0);
  const found = tags.slice(0, firstEmpty < 0 ? tags.length : firstEmpty).indexOf(83);
  return { tags, attempts, index: found < 0 ? 0 : indices[found] };
}
for (const n of ["src_init_c0", "src_init_parent"]) {
  const shader = readFileSync(
    new URL(`../../assets/engine/shaders/gi/${n}.wgsl`, import.meta.url),
    "utf8"
  );
  test(n + " retries a weak failure before publishing", () => {
    const inject = (slot, trials) => slot === 1 && trials.filter((i) => i === 1).length === 1;
    const actual = probe_cas_fixture(shader, inject);
    assert.deepEqual(actual.tags, [71, 83, 0, 0]);
    assert.deepEqual(actual.attempts, [0, 1, 1]);
    assert.equal(actual.index, 6);
  });
  test(n + " aborts if the empty slot never accepts CAS", () => {
    const actual = probe_cas_fixture(shader, (slot) => slot === 1);
    assert.deepEqual(actual.tags, [71, 0, 0, 0]);
    assert.equal(actual.index, 0);
  });
}

test("GPU timestamps follow submitted pass labels and measure overlapping intervals once", async () => {
  const { GPUTimeQuery } = await import("../../engine/src/renderer/query.js");
  const timestamps = new BigInt64Array([2000000n, 6000000n, 1000000n, 4000000n]);
  const slot = {
    names: ["lighting", "trace"],
    count: 2,
    serial: 1,
    buffer: {
      mapAsync() {},
      getMappedRange() {
        return timestamps.buffer;
      },
      unmap() {},
    },
  };
  class Queries extends GPUTimeQuery {
    static current = slot;
    static latest_results = new BigInt64Array(4);
    static latest_names = [];
  }
  const { GPUMapMode } = globalThis;
  try {
    globalThis.GPUMapMode = { READ: 1 };
    const pending = Queries.read();
    Queries.current = { names: ["next scene"] };
    await pending;
    assert.equal(Queries.span_ms, 5);
    assert.deepEqual(Queries.latest_names, slot.names);
    assert.deepEqual(Queries.latest_results, timestamps);
  } finally {
    if (GPUMapMode === undefined) delete globalThis.GPUMapMode;
    else globalThis.GPUMapMode = GPUMapMode;
  }
});

test("sparse GPU workgroups retain row addresses across empty chunks and scene reuse", async () => {
  const { Chunk } = await import("../../engine/src/core/ecs/solar/chunk.js");
  const { DEFAULT_CHUNK_CAPACITY } = await import("../../engine/src/core/ecs/solar/types.js");
  const source = readFileSync(
    new URL("../../engine/src/core/ecs/solar/chunk_dispatch.js", import.meta.url),
    "utf8"
  );
  const ChunkDispatch = runInNewContext(
    source.replace(/^import .*$/gm, "").replace("export class", "class") + "\nChunkDispatch",
    { Chunk, DEFAULT_CHUNK_CAPACITY }
  );
  const occupied = ChunkDispatch.occupied;
  const lights = ChunkDispatch.lights;
  const light = { id: 1 };
  const first = new Chunk([]);
  const second = new Chunk([]);
  second.fragment_views[light.id] = {};
  const uploads = [];
  occupied.buffer = lights.buffer = {
    resize() {},
    write_raw(data, offset, count) {
      uploads.push(Array.from(data.slice(0, count)));
    },
  };
  try {
    first.claim_rows();
    second.claim_rows();
    assert.equal(occupied.update().count, 4);
    assert.equal(lights.update(light).count, 2);
    first.free_rows(0, 1);
    assert.equal(occupied.update().count, 2);
    occupied.update();
    second.free_rows(0, 1);
    assert.equal(occupied.update().count, 0);
    first.claim_rows();
    assert.equal(occupied.update().count, 2);
    assert.deepEqual(uploads, [
      [0, 128, 256, 384],
      [256, 384],
      [256, 384],
      [0, 128],
    ]);
  } finally {
    first.destroy();
    second.destroy();
  }
});
