import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import test from "node:test";
import { mat4, vec2, vec3, vec4 } from "gl-matrix";

import { WgslExec, WgslParser, WgslReflect } from "wgsl_reflect/wgsl_reflect.module.js";
import {
  shared_uv_transform,
  normal_uv_transform,
  transform_uvs,
} from "../../engine/src/renderer/gltf_uv.js";
import { reflect_shader } from "../shader_preprocessor.js";
import { MaterialPassType, ShaderResourceType, GIStrategyType } from "../../engine/src/renderer/renderer_types.js";
import { CVarSystem } from "../../engine/src/core/cvar_system.js";
import { EngineCVars } from "../../engine/config/cvars.js";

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

test("RTGI schedules cold and seeded-but-untraced cells ahead of the mature slice", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn cs() {
        var params = SurfaceCacheParams(vec2<u32>(1), 80u, 16u, 0.5, 128.0, 48u, 16.0, 0u, 0u, 0u, 0u);
        for (var index = 0u; index < 4u; index++) {
            result[index] = surface_cache_queue_class(index, 80u, 0u, params);
            result[4u+index] = surface_cache_queue_class(index, 80u, surface_cache_state(4u,0u,80u), params);
            result[8u+index] = surface_cache_queue_class(index, 80u, surface_cache_state(4u,4u,76u), params);
        }
        result[12] = surface_cache_queue_class(0u, 31u, 0u, params);
        result[13] = surface_cache_queue_class(0u, 0u, 0u, params);
        result[14] = surface_cache_queue_class(3u, 80u | SURFACE_CACHE_LOCK, 0u, params);
        for (var index = 0u; index < 5u; index++) {
            result[15u+index] = surface_cache_queue_offset(index,2u,2u,params.cell_count);
        }
        result[20] = surface_cache_queue_class(3u,80u,surface_cache_state(8u,8u,70u),params);
    }`;
  const result = new Uint32Array(21);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual(
    [...result],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 0, 2, 3, 18, 19, 0xffffffff, 0]
  );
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
        result[7] = surface_cache_support(vec3<f32>(0.14375), 0.05, 0.375);
        let color = surface_cache_decode(surface_cache_encode(vec3<f32>(38.0, 12.0, 1.0)));
        result[4] = color.x;
        result[5] = color.y;
        result[6] = color.z;
    }
  `;
  const result = new Float32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.equal(result[0], 0);
  assert.deepEqual([...result.subarray(1, 3)], [1, 1]);
  assert.ok(result[3] > 0.999);
  assert.ok(Math.abs(result[7] - 0.5) < 1e-6);
  for (const [i, value] of [38, 12, 1].entries()) assert.ok(Math.abs(result[i + 4] - value) < 0.13);
});

test("RTGI publishes first samples and an RC prior immediately, including known black", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn cs() {
      let sample = vec3<f32>(4.0,2.0,1.0);
      let first = surface_cache_accumulate(vec3<f32>(0.0),0u,sample,16.0);
      let seeded = surface_cache_seed_estimate(sample,1u,vec3<f32>(2.0));
      let state = surface_cache_state(u32(seeded.w),1u,255u);
      result[0] = first.x;
      result[1] = first.w;
      result[2] = surface_cache_resolve(0u,first.rgb,surface_cache_state(1u,1u,255u),255u).x;
      result[3] = seeded.x;
      result[4] = seeded.w;
      result[5] = f32(surface_cache_visit(state));
      result[6] = f32(surface_cache_can_seed(state));
      result[7] = f32(surface_cache_can_seed(surface_cache_state(3u,3u,254u)));
      result[8] = f32(surface_cache_can_seed(surface_cache_state(5u,5u,254u)));
      result[9] = surface_cache_resolve(surface_cache_encode(seeded.rgb),seeded.rgb,state,256u).x;
      result[10] = surface_cache_resolve(0u,vec3<f32>(0.0),surface_cache_state(1u,1u,255u),256u).x;
    }`;
  const result = new Float32Array(11);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result.slice(0, 3)], [4, 1, 4]);
  assert.ok(Math.abs(result[3] - 2.4) < 1e-5);
  assert.deepEqual([...result.slice(4, 9)], [5, 1, 0, 1, 0]);
  assert.ok(Math.abs(result[9] - 2.4) < 0.02);
  assert.equal(result[10], 0);
});

test("RTGI mature cache interpolation uses actual update time including skipped slices and wrap", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn cs() {
      let mean = vec3<f32>(4.0,2.0,1.0);
      let state = surface_cache_state(16u,37u,254u);
      for(var i=0u;i<10u;i++){
        result[i]=surface_cache_resolve(0u,mean,state,254u+i).x;
      }
      let endpoint=surface_cache_encode(vec3<f32>(1.0,0.5,0.25));
      result[10]=surface_cache_resolve(endpoint,mean,surface_cache_state(16u,38u,263u),263u).x;
      result[11]=f32(surface_cache_visit(surface_cache_state(16u,0x7ffffu+1u,600u)));
    }`;
  const result = new Float32Array(12);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result.slice(0, 10)], [0, 0.25, 0.5, 0.75, 1, 1, 1, 1, 1, 1]);
  assert.ok(Math.abs(result[10] - 1) < 0.005);
  assert.equal(result[11], 0);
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

test("RTGI cache directions and lights cover all pairwise 4x4 strata in each 16-visit block", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    fn hash(x: u32) -> u32 { return x; }
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        let uv = surface_cache_direction_bits(37u, id.x);
        let light = surface_cache_light_bits(37u, id.x);
        result[id.x] = ((uv.x >> 28u) & 15u) | (((uv.y >> 28u) & 15u) << 4u) | ((light >> 28u) << 8u);
    }
  `;
  const result = new Uint32Array(32);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 32, { 0: { 0: result } });
  for (const block of [result.slice(0, 16), result.slice(16)]) {
    for (const shift of [0, 4, 8]) {
      assert.equal(new Set(block.map((v) => (v >> shift) & 15)).size, 16, `shift ${shift}: ${block}`);
    }
    for (const [a, b] of [[2, 6], [2, 10], [6, 10]]) {
      assert.equal(new Set(block.map((v) => ((v >> a) & 3) | (((v >> b) & 3) << 2))).size, 16);
    }
  }
});

test("Planar cache parity tiles cover complementary 8x8 angular strata every 16 visits", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    fn hash(x: u32) -> u32 { return x; }
    ${surface_cache_source}
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id:vec3<u32>) {
      let parity=id.x&3u;
      let visit=id.x>>2u;
      let key=vec4<i32>(-2+i32(parity&1u),-2+i32(parity>>1u),-7,13);
      let uv=surface_cache_interleaved_direction_bits(key,visit);
      let light=surface_cache_light_bits(37u,visit);
      result[id.x]=((uv.x>>29u)&7u)|(((uv.y>>29u)&7u)<<3u)|(((light>>30u)&3u)<<6u);
    }
  `;
  const result = new Uint32Array(64 * 4);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", result.length, {
    0: { 0: result },
  });
  for (let block = 0; block < 4; block++) {
    const all = result.slice(block * 64, (block + 1) * 64);
    assert.equal(new Set(all.map((v) => v & 63)).size, 64);
    for (let parity = 0; parity < 4; parity++) {
      const cell = Array.from({ length: 16 }, (_, i) => all[i * 4 + parity]);
      const coarse = cell.map((v) => ((v & 7) >> 1) | ((((v >> 3) & 7) >> 1) << 2));
      assert.equal(new Set(coarse).size, 16);
      for (const shift of [0, 3]) {
        assert.equal(
          new Set(cell.map((v) => (((v >> shift) & 7) >> 1) | ((v >> 6) << 2))).size,
          16
        );
      }
    }
  }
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
    new URL("../../assets/engine/shaders/gi/src_interval.wgsl", import.meta.url),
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
  const interval = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_interval.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${src_common.replace("SRC_MAX_PROBES_0 * 32u", "1u")}
    ${deposit.slice(deposit.indexOf("@group(1) @binding(6)"), deposit.indexOf("@group(1) @binding(10)"))}
    var<private> last_level: u32;
    fn src_lookup_local(level: u32, grid: vec3<i32>, key: u32) -> u32 {
      return select(INVALID_IDX, 0u, level <= last_level);
    }
    ${interval.slice(interval.indexOf("fn src_deposit_lod"))}
    @compute @workgroup_size(1) fn check_deposit() {
      for (var level = 0u; level < 4u; level++) {
        last_level = level;
        src_deposit_lod(vec3<i32>(0), 0u, vec3<u32>(7u, 11u, 13u),
          src_terminal(65504.0,0u), 0u, vec3<u32>(0u),false);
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

test("RTGI shells double both spacing and intervals without changing the parent LOD", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<vec2<f32>>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
      result[id.x] = vec2<f32>(src_spacing(1u, id.x), src_interval_limit(id.x));
    }`;
  const result = new Float32Array(32);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 16, {
    0: { 0: result },
  });
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(result[2 * i] / 2 ** i - 0.15) < 1e-6);
    assert.ok(Math.abs(result[2 * i + 1] / 2 ** i - 0.12) < 1e-6);
  }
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

test("RTGI repeats the same hemisphere directions across frames for a leaf range", () => {
  const source = `
    const PI = 3.14159265;
    struct Frame { frame_index: f32, };
    var<private> frame_info: Frame;
    fn hash(x: u32) -> u32 { return x; }
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> samples: array<vec2<f32>>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        frame_info.frame_index = f32(id.x);
        let direction = src_primary_direction(id.x % 8u, vec3<f32>(0.0, 1.0, 0.0));
        samples[id.x] = direction.xy;
    }
  `;
  const samples = new Float32Array(32);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 16, { 0: { 0: samples } });
  assert.deepEqual(samples.slice(0, 16), samples.slice(16));
  assert.equal(new Set(samples.filter((_, i) => i % 2 === 0)).size, 8);
});

test("RTGI separates signed planes at base spacing independently of camera shell", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check_layers() {
      let up = vec3<f32>(0.0, 1.0, 0.0);
      let roof = vec3<f32>(0.0, 0.1, 0.0);
      result[0] = src_leaf_key(14u, up, roof);
      result[1] = src_leaf_key(14u, -up, roof);
      result[2] = src_leaf_key(14u, up, roof - up);
      result[3] = src_leaf_key(15u, up, roof - up);
      result[4] = src_parent_lod(result[2]);
      result[5] = src_parent_lod(result[3]);
      let right = vec3<f32>(1.0, 0.0, 0.0);
      let front = vec3<f32>(0.0, 0.0, 1.0);
      result[6] = src_leaf_key(14u, up, roof);
      result[7] = src_leaf_key(14u, -up, roof);
      result[8] = src_leaf_key(14u, right, roof);
      result[9] = src_leaf_key(14u, -right, roof);
      result[10] = src_leaf_key(14u, front, roof);
      result[11] = src_leaf_key(14u, -front, roof);
      result[12] = src_leaf_key(14u, right, roof + right * 0.1);
      result[13] = src_leaf_key(14u, front, roof - front * 0.1);
      result[14] = src_leaf_key(14u, vec3<f32>(0.6, 0.8, 0.0), roof);
    }
  `;
  const result = new Uint32Array(15);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_layers", 1, {
    0: { 0: result },
  });
  assert.equal(new Set(result.slice(0, 3)).size, 3);
  assert.equal(result[2] + 1, result[3]);
  assert.deepEqual([...result.slice(4, 6)], [14, 15]);
  assert.equal(new Set(result.slice(6, 12)).size, 6);
  assert.notEqual(result[12], result[8]);
  assert.notEqual(result[13], result[10]);
  assert.equal(result[14], 14);
});

test("RTGI plane coordinates stay centered across depth roundoff and negative parent grids", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let up = vec3<f32>(0.0, 1.0, 0.0);
      let position = vec3<f32>(0.0, -0.3, 0.0);
      let key = src_leaf_key(0u, up, position);
      result[0] = src_probe_coords(position + up * 0.00001, 0u, key).y;
      result[1] = src_probe_coords(position - up * 0.00001, 0u, key).y;
      result[2] = src_probe_coords(position, 1u, key).y;
      result[3] = src_probe_coords(position, 0u, key + 1u).y;
      result[4] = src_probe_coords(position, 0u, 0u).y;
    }`;
  const result = new Float32Array(5);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, {
    0: { 0: result },
  });
  assert.deepEqual([...result], [-3.5, -3.5, -1.5, -1.5, -4]);
});

test("RTGI distant direct transport partitions near support and fades at the exact trace limit", () => {
  const common = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_emissive_common.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    const INVALID_IDX = 0xffffffffu;
    fn hash(x: u32) -> u32 { return x; }
    ${common}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let delta = vec3<f32>(30.0,0.0,0.0);
      result[0] = rtgi_far_support(vec3<f32>(20.0,0.0,0.0),128.0);
      result[1] = rtgi_far_support(delta,128.0) + rtgi_emitter_support(delta,32.0);
      result[2] = rtgi_far_support(vec3<f32>(50.0,0.0,0.0),128.0);
      result[3] = rtgi_far_reach(vec3<f32>(127.0,0.0,0.0),vec3<f32>(50.0,0.0,0.0),vec3<f32>(60.0,0.0,0.0),128.0);
      result[4] = rtgi_far_reach(vec3<f32>(130.0,0.0,0.0),vec3<f32>(50.0,0.0,0.0),vec3<f32>(60.0,0.0,0.0),128.0);
      result[5] = f32(rtgi_far_vertex_base(200000u)-rtgi_far_pair_base(200000u));
      result[6] = f32(rtgi_far_list_base(200000u)-rtgi_far_vertex_base(200000u));
    }`;
  const result = new Float32Array(7);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [0, 1, 1, 0.5, 0, 128, 256]);
});

test("RTGI far residual angular strata cover 2D cells and all fine-axis intervals", () => {
  const shader = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_far_receiver.wgsl", import.meta.url),
    "utf8"
  );
  const rule = shader.slice(
    shader.indexOf("const FAR_SOURCE_STRATA"),
    shader.indexOf("fn far_residual_visibility")
  );
  const source = `
    ${rule}
    @group(0) @binding(0) var<storage,read_write> result:array<f32>;
    @compute @workgroup_size(1) fn check(){
      let weight=1.0/f32(FAR_SOURCE_STRATA*FAR_SOURCE_STRATA);
      for(var y=0u;y<FAR_SOURCE_STRATA;y++){
        for(var x=0u;x<FAR_SOURCE_STRATA;x++){
          let q=far_source_stratum(x,y);
          let p=far_triangle_stratum(q);
          result[0]+=weight;
          result[1]+=weight*q.x;result[2]+=weight*q.y;
          result[3]+=weight*q.x*q.x;result[4]+=weight*q.y*q.y;
          result[5]+=weight*q.x*q.y;
          result[6]+=weight*p.x;result[7]+=weight*p.y;
          result[8]+=f32(p.x>0.0 && p.y>0.0 && p.x+p.y<1.0);
          result[9]+=f32(u32(floor(q.x*f32(FAR_SOURCE_STRATA)))==x && u32(floor(q.y*f32(FAR_SOURCE_STRATA)))==y);
          let i=y*FAR_SOURCE_STRATA+x;
          result[10u+i*2u]=q.x;result[11u+i*2u]=q.y;
        }
      }
    }`;
  const result = new Float32Array(42);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  [1, 0.5, 0.5, 341 / 1024, 341 / 1024].forEach((expected, i) => {
    assert.ok(Math.abs(result[i] - expected) < 1e-6, `square moment ${i}: ${result[i]}`);
  });
  assert.ok(Math.abs(result[6] - 1 / 3) < 0.01);
  assert.ok(Math.abs(result[7] - 1 / 3) < 0.01);
  assert.ok(Math.abs(result[5] - 0.25) < 0.005);
  assert.ok(Math.abs(result[6] - result[7]) < 0.002);
  assert.equal(result[8], 16);
  assert.equal(result[9], 16);
  const points = Array.from({length:16}, (_,i)=>[result[10+i*2],result[11+i*2]]);
  for(const axis of [0,1]) {
    assert.equal(new Set(points.map(p=>Math.floor(p[axis]*16))).size,16);
  }
  // Compare half-plane (straight shadow edge) integration with the exact
  // projected square and triangular uniform-area CDFs, independent of scenes.
  const square = (z,a,b) => {
    z -= Math.min(a,0)+Math.min(b,0);
    [a,b]=[Math.abs(a),Math.abs(b)].sort((x,y)=>x-y);
    if(a<1e-9)return z/b;
    if(z<=a)return z*z/(2*a*b);
    if(z<=b)return (z-a*0.5)/b;
    return 1-(a+b-z)**2/(2*a*b);
  };
  const triangle = (z,a,b) => {
    const [lo,mid,hi]=[0,a,b].sort((x,y)=>x-y);
    return z<=mid?(z-lo)**2/((hi-lo)*(mid-lo)||1):1-(hi-z)**2/((hi-lo)*(hi-mid)||1);
  };
  const bary = points.map(([x,y])=>[Math.sqrt(x)*(1-y),Math.sqrt(x)*y]);
  for(let i=0;i<48;i++){
    const angle=Math.PI*i/48,a=Math.cos(angle),b=Math.sin(angle);
    for(const [samples,cdf] of [[points,square],[bary,triangle]]){
      const quantiles=samples.map(([x,y])=>cdf(a*x+b*y,a,b)).sort((x,y)=>x-y);
      quantiles.forEach((q,j)=>assert.ok(Math.abs(q-(j+0.5)/16)<0.09,`angular quantile ${i}/${j}: ${q}`));
    }
  }
});

test("RTGI far batch dispatch selects exactly one shader and preserves overflow fallback", () => {
  const shader_dir = new URL("../../assets/engine/shaders/gi/", import.meta.url);
  const common = readFileSync(new URL("rtgi_emissive_common.wgsl", shader_dir), "utf8");
  const dispatch = readFileSync(new URL("rtgi_far_batch_dispatch.wgsl", shader_dir), "utf8");
  const source = `
    const INVALID_IDX = 0xffffffffu;
    fn hash(x: u32) -> u32 { return x; }
    struct RTGIBatch { start: u32, size: u32, cache_mode: u32, reflection_mode: u32 }
    struct RTGIRayWork { a: vec4<u32>, b: vec4<u32> }
    ${common}
    ${dispatch.replace(/^#include.*$/gm, "")}`;
  const records = 200000;
  const work = new Uint32Array(records * 8);
  const bucketRecords = Number(common.match(/const RTGI_EMITTER_RECORDS = (\d+)u/)[1]);
  const list = records - bucketRecords - 2 - 4096 - 2048 - 17;
  const executor = new WgslExec(new WgslParser().parse(source));
  for (const count of [0, 1, 128, 129]) {
    work[list * 8] = count;
    const args = new Uint32Array(12);
    executor.dispatchWorkgroups("cs", 1, {
      1: { 0: new Uint32Array([0, 1030, 0, 0]), 1: work, 2: args },
    });
    const far = count > 0 && count <= 128;
    assert.deepEqual(
      [...args],
      [far ? 0 : 2, 1, 1, far ? 2 : 0, 1, 1, far ? 0 : 17, 1, 1, far ? 17 : 0, 1, 1]
    );
  }
});

test("RTGI native source routing preserves overflow and compacts reciprocal pairs", () => {
  const dir = new URL("../../assets/engine/shaders/gi/", import.meta.url);
  const common = readFileSync(new URL("rtgi_emissive_common.wgsl", dir), "utf8");
  const shader = readFileSync(new URL("rtgi_far_visibility_dispatch.wgsl", dir), "utf8");
  const source = `
    const INVALID_IDX=0xffffffffu;
    fn hash(x:u32)->u32{return x;}
    struct SurfaceCacheParams { resolution:vec2<u32> };
    struct RTGIRayWork { a:vec4<u32>,b:vec4<u32> };
    struct SrcCounter { probe_count:u32, thread_dispatch_x:u32, probe_dispatch_x:u32, probe_dispatch_y:u32, probe_dispatch_z:u32 };
    ${common}
    ${shader.replace(/^#include.*$/gm, "")}
  `;
  const bucketRecords = Number(common.match(/const RTGI_EMITTER_RECORDS = (\d+)u/)[1]);
  const records = bucketRecords + 20000,
    work = new Uint32Array(records * 8);
  const list = records - bucketRecords - 2 - 4096 - 2048 - 17,
    pair = list - 256 - 128;
  const executor = new WgslExec(new WgslParser().parse(source));
  for (const count of [0, 1, 24, 32, 33, 128, 129]) {
    work.fill(0);
    work[list * 8] = count;
    if (count === 24) {
      work[pair * 8] = 2;
      work[(pair + 1) * 8] = 1;
      work[pair * 8 + 4] = 11;
      work[(pair + 1) * 8 + 4] = 10;
    }
    const args = new Uint32Array(21),
      fallback = new Uint32Array(4).fill(0xffffffff),
      charts = new Uint32Array(12);
    const c0 = new Uint32Array([123, 2, 62, 2, 1]);
    executor.dispatchWorkgroups("cs", 1, {
      1: {
        0: new Uint32Array([855, 460]),
        1: work,
        2: args,
        3: fallback,
        4: c0,
        5: charts,
      },
    });
    const native = count > 0 && count <= 32,
      legacy = count > 32 && count <= 128;
    assert.deepEqual(
      [...args],
      [
        legacy ? 27 : 0,
        29,
        1,
        legacy ? 107 : 0,
        58,
        1,
        legacy ? 32 : 0,
        11,
        1,
        legacy ? 32 : 0,
        64,
        1,
        legacy ? 27 : 0,
        29,
        1,
        native ? 107 : 0,
        58,
        1,
        native ? 2 : 0,
        1,
        1,
      ]
    );
    assert.deepEqual([...fallback], [0, 0, 1, 1]);
    assert.equal(charts[0], 123);
    assert.deepEqual([...charts.slice(8, 11)], [native ? 62 : 0, 2, 1]);
    if (native) {
      assert.equal(work[(pair + 127) * 8 + 3], count === 24 ? 23 : count);
      assert.equal(work[pair * 8 + 3], count === 24 ? 2 : 1);
    }
  }
});

test("SRC source field packs independent sixteen-stratum masks", () => {
  const src = readFileSync("assets/engine/shaders/gi/src_source_common.wgsl", "utf8");
  const mask = src.slice(
    src.indexOf("fn src_source_mask"),
    src.indexOf("fn src_source_anchor_normal")
  );
  const source = `${mask}
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    @compute @workgroup_size(1) fn check(){
      let packed=0x8001005au;
      result[0]=src_source_mask(packed,0u);
      result[1]=src_source_mask(packed,1u);
      result[2]=src_source_mask(packed,30u);
      result[3]=src_source_mask(packed,31u);
      result[4]=src_source_mask(0xffffffffu,3u);
      result[5]=src_source_mask(0u,4u);
    }`;
  const result = new Uint32Array(6);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [90, 32769, 90, 32769, 65535, 0]);
});

test("SRC source chart records and atlas slots are disjoint at full capacity", () => {
  const chart = readFileSync("assets/engine/shaders/gi/src_source_chart_common.wgsl", "utf8");
  const common = readFileSync("assets/engine/shaders/gi/src_source_common.wgsl", "utf8");
  const layout = chart.slice(0, chart.indexOf("fn src_chart_normal"));
  const coord = common.slice(
    common.indexOf("fn src_source_coord"),
    common.indexOf("fn src_source_mask")
  );
  const source = `const SRC_SOURCE_CAP=32u; const SRC_SOURCE_COLS=256u;
    ${layout}
${coord}
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    @compute @workgroup_size(1) fn check(){
      result[0]=src_chart_primary(0u);
      result[1]=src_chart_record(0u,15u);
      result[2]=src_chart_primary(1u);
      result[3]=src_chart_record(65535u,15u);
      let c=src_source_coord(65535u,31u);
      result[4]=u32(c.x); result[5]=u32(c.y);
    }`;
  const result = new Uint32Array(6);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [12, 58, 61, 12 + 65536 * 49 - 3, 4095, 255]);
});

test("SRC far witness atlas maps all upper cascade slots without aliasing", () => {
  const helper=readFileSync("assets/engine/shaders/gi/src_far_probe_common.wgsl","utf8");
  const source=`${src_common}
${helper}
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    @compute @workgroup_size(1) fn check(){
      for(var level=1u;level<=3u;level++){
        let start=src_far_upper_index(level,0u);
        let end=src_far_upper_index(level,src_max_probes(level)-1u);
        result[(level-1u)*4u]=start;result[(level-1u)*4u+1u]=end;
        result[(level-1u)*4u+2u]=src_far_upper_level(start);result[(level-1u)*4u+3u]=src_far_upper_level(end);
      }
      let coord=src_far_witness_coord(22527u,SRC_FAR_PROBE_WITNESSES);
      result[12]=u32(coord.x);result[13]=u32(coord.y);
    }`;
  const result=new Uint32Array(14);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check",1,{0:{0:result}});
  assert.deepEqual([...result],[0,16383,1,1,16384,20479,2,2,20480,22527,3,3,3327,87]);
});

test("RTGI planar shells respond to foreshortening and bound horizon coarsening", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_projection() {
      let span = SRC_BASE_SPACING * 0.125;
      result[0] = src_plane_radius(1.0, vec2<f32>(span, 1.0));
      result[1] = src_plane_radius(1.0, vec2<f32>(span, 0.125));
      result[2] = src_plane_radius(1.0, vec2<f32>(span, 0.025));
      result[3] = src_plane_radius(1.0, vec2<f32>(span * 0.5, 0.125));
      let forward = vec3<f32>(0.6, 0.0, 0.8);
      result[4] = src_plane_slope(forward * 6.0, 1u, 12.0);
      result[5] = src_plane_slope(forward * 6.0, 2u, 6.0);
    }
  `;
  const result = new Float32Array(6);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_projection", 1, {
    0: { 0: result },
  });
  assert.deepEqual([...result.slice(0, 4)], [1, 2, 2.5, 1]);
  assert.ok(Math.abs(result[4] - 4.2) < 1e-5);
  assert.equal(result[5], 1);
});

test("RTGI preserves LOD0 blend and uses a smooth higher-shell transition", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_shells(@builtin(global_invocation_id) id: vec3<u32>) {
      let upper = exp2(f32(id.x));
      for (var i = 0u; i <= 4u; i++) {
        let blend_start = select(0.9, 0.8, id.x > 0u);
        let lod = src_shell_lod(upper * (blend_start + (1.0 - blend_start) * f32(i) / 4.0));
        result[id.x * 5u + i] = f32(lod.base) + lod.blend;
      }
    }
  `;
  const result = new Float32Array(16 * 5);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_shells", 16, {
    0: { 0: result },
  });
  for (let shell = 0; shell < 16; shell++) {
    const expected = (shell === 0 ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.15625, 0.5, 0.84375, 1]).map((blend) => Math.min(15, shell + blend));
    for (let i = 0; i < 5; i++) assert.ok(Math.abs(result[shell * 5 + i] - expected[i]) < 1e-5);
  }
});

test("RTGI guarded ownership covers the full transition footprint under pressure", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check_guard(@builtin(global_invocation_id) id: vec3<u32>) {
      let upper = exp2(f32(id.x));
      let cell = SRC_BASE_SPACING / SRC_LOD0_DIST_1080P;
      for (var i = 0u; i < 4u; i++) {
        let reach = select(1.99, 2.01, i == 0u || i == 3u);
        let blend_start = select(0.9, 0.8, id.x > 0u);
        let radius = select(blend_start - 2.0 * cell * reach, 1.0 + cell * reach, i >= 2u);
        let lod = src_observation_lod(radius * upper, cell);
        result[4u * id.x + i] = 2u * lod.base + u32(lod.blend);
      }
    }
  `;
  const result = new Uint32Array(16 * 4);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_guard", 16, {
    0: { 0: result },
  });
  for (let shell = 0; shell < 16; shell++) {
    assert.deepEqual(
      [...result.subarray(shell * 4, shell * 4 + 4)],
      [0, 1, 1, 2].map((offset) => Math.min(30, shell * 2 + offset))
    );
  }
});

test("RTGI broad shell population is bounded by frozen baseline C0 capacity", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check_budget() {
      result[0] = u32(src_allow_broad_shells(32767u));
      result[1] = u32(src_allow_broad_shells(32768u));
      result[2] = u32(src_allow_broad_shells(32769u));
      result[3] = u32(src_allow_broad_shells(65535u));
      result[4] = u32(src_allow_broad_shells(76550u));
    }`;
  const result = new Uint32Array(5);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_budget", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [1, 1, 0, 0, 0]);
});

test("RTGI allocates primary probes before either kind of secondary shell support", () => {
  const read = (name) =>
    readFileSync(new URL(`../../assets/engine/shaders/gi/${name}.wgsl`, import.meta.url), "utf8");
  const init = read("src_init_c0");
  const expand = read("src_expand_c0");
  assert.equal((init.match(/src_insert_c0\(/g) || []).length, 1);
  assert.match(init, /extra_counts\[slot\], 1u/);
  assert.match(init, /extra_counts\[SRC_HASH_SIZE_0 \+ slot\], 1u/);
  assert.match(expand, /let guarded = extra_counts\[SRC_HASH_SIZE_0 \+ slot\]/);
  assert.match(expand, /src_overlap_observations\(count, extra_counts\[slot\], guarded, low_support\)/);
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check_overlap() {
      result[0] = src_overlap_observations(32768u, 43u, 7u, false);
      result[1] = src_overlap_observations(32768u, 43u, 7u, true);
      result[2] = src_overlap_observations(32769u, 43u, 7u, false);
      result[3] = src_overlap_observations(32769u, 43u, 7u, true);
      result[4] = src_overlap_observations(50100u, 43u, 3u, false);
      result[5] = src_overlap_observations(50100u, 43u, 3u, true);
      result[6] = src_overlap_observations(65536u, 1024u, 4u, false);
      result[7] = src_overlap_observations(65536u, 1024u, 4u, true);
    }`;
  const result = new Uint32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_overlap", 1, {
    0: { 0: result },
  });
  assert.deepEqual([...result], [43, 0, 7, 0, 0, 3, 4, 0]);
});

test("RTGI shell selection is independent of camera orientation at a fixed receiver", () => {
  const source = `
    struct TestView { view_position: vec4<f32>, view_direction: vec4<f32>, projection_matrix: mat4x4<f32> };
    struct TestFrame { view_index: u32, resolution: vec2<f32> };
    var<private> view_buffer: array<TestView,1>;
    var<private> frame_info: TestFrame;
    ${src_common}
    @group(0) @binding(0) var<storage,read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check() {
      frame_info.resolution = vec2<f32>(640,360);
      view_buffer[0].projection_matrix = mat4x4<f32>(vec4<f32>(1,0,0,0),vec4<f32>(0,1,0,0),vec4<f32>(0,0,1,-1),vec4<f32>(0,0,1,0));
      let position = vec3<f32>(3,1,-7);
      let n=vec3<f32>(0,1,0);
      view_buffer[0].view_direction=vec4<f32>(0,0,-1,0);
      let a=src_select_lod(position,n,360u,false);
      let ac=src_select_lod(position,n,360u,true);
      view_buffer[0].view_direction=vec4<f32>(0.6,0,-0.8,0);
      let b=src_select_lod(position,n,360u,false);
      let bc=src_select_lod(position,n,360u,true);
      result[0]=f32(a.base); result[1]=a.blend; result[2]=f32(ac.base); result[3]=ac.blend;
      result[4]=f32(b.base); result[5]=b.blend; result[6]=f32(bc.base); result[7]=bc.blend;
    }`;
  const result=new Float32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check",1,{0:{0:result}});
  assert.deepEqual([...result.slice(0,4)],[...result.slice(4)]);
  assert.ok(result[0]>0);
});

test("RTGI distant nested tickets cover every canonical angular stratum at all four cascade levels", () => {
  const source = `
    const PI=3.141592653589793;
    ${src_common}
    @group(0) @binding(0) var<storage,read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
      let n=vec3<f32>(0,1,0);
      let d=src_stratified_direction(313u+id.x,n);
      for(var level=0u;level<4u;level++){
        result[id.x*4u+level]=src_dir_index(src_encode_sphere(d),level);
      }
    }`;
  const result=new Uint32Array(4096);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check",1024,{0:{0:result}});
  for(let level=0;level<4;level++){
    const count=16*(4**level);
    const unique=new Set(Array.from({length:count},(_,i)=>result[i*4+level]));
    assert.equal(unique.size,count,`cascade ${level}`);
  }
});

test("RTGI planar lattice tracks camera pans and generic tickets keep light sequences separate", () => {
  const prepare = readFileSync(
    new URL("../../assets/engine/shaders/gi/surface_cache_prepare.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${src_common}
    fn hash(x: u32) -> u32 {return x;}
    ${prepare.slice(prepare.indexOf("@group(1) @binding(8) var<storage, read_write> ranges"), prepare.indexOf("const INACTIVE_BIN")).replace(/#if PTGI_MODE[\s\S]*?#endif/g, "").replace(/^#(?:include|endif).*$/gm, "").replace(/^@group\(1\) @binding\(14\).*$/gm, "")}
    @group(0) @binding(0) var<storage, read_write> result: array<vec2<u32>>;
    @compute @workgroup_size(1) fn check(){
      let pixel = vec2<i32>(7, 4);
      let pan = vec2<i32>(-9, 3);
      result[0] = src_ray_sequence(0u, pixel).xy;
      result[1] = src_ray_sequence(1u, pixel + vec2<i32>(1, 0)).xy;
      result[2] = src_ray_sequence(2u, pixel).xy;
      result[3] = src_ray_sequence(3u, pixel + pan).xy - vec2<u32>(src_lattice_index(pan));
      result[4] = src_ray_sequence(4u, pixel).xy;
      result[5] = src_ray_sequence(5u, pixel).xy;
      result[6] = src_ray_sequence(6u, pixel).xy;
      result[7] = src_ray_sequence(7u, pixel + vec2<i32>(2, 0)).xy;
      result[8] = src_ray_sequence(8u, pixel + vec2<i32>(0, 1)).xy;
    }`;
  const ranges = new Uint32Array(352256 + 88064 + 3);
  const pixels = new Uint32Array([0, 0, 0, 0, 1, 0xffffffff, 0x80000002, 0x80000002, 0x80000002]);
  const tickets = new Uint32Array([0, 0, 777]);
  const counter = new Uint32Array(12);
  const result = new Uint32Array(18);
  ranges.set([113, 217, 42]);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, {
    0: { 0: result },
    1: { 8: ranges, 9: pixels, 10: tickets, 11: counter, 12: new Uint32Array([1,1,2,2,3,3]), 13: new Float32Array(12) },
  });
  const first = result[0];
  assert.deepEqual(
    [...result.slice(0, 12)],
    [first, first, first + 1, first + 1, first, first, first, first, first + 104, first + 104, 5, 5]
  );
  const legacy = first - 113 + 42;
  assert.deepEqual([...result.slice(12)], [777, legacy, 778, legacy + 2, 779, legacy + 34364]);
  assert.equal(tickets[2], 780);
  counter[0] = 65537;
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, {
    0: { 0: result },
    1: { 8: ranges, 9: pixels, 10: tickets, 11: counter, 12: new Uint32Array([1,1,2,2,3,3]), 13: new Float32Array(12) },
  });
  assert.deepEqual(
    [...result.slice(12)],
    [legacy, legacy, legacy + 2, legacy + 2, legacy + 34364, legacy + 34364]
  );
  assert.equal(tickets[2], 780);
  assert.equal(ranges[0], 113);
});

test("RTGI distant direction mode agrees in prepare and deposit even on overflow or missing slots", () => {
  const prepare = readFileSync(new URL("../../assets/engine/shaders/gi/surface_cache_prepare.wgsl", import.meta.url), "utf8");
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${src_common}
    fn hash(x: u32) -> u32 {return x;}
    ${prepare.slice(prepare.indexOf("@group(1) @binding(8) var<storage, read_write> ranges"), prepare.indexOf("const INACTIVE_BIN")).replace(/#if PTGI_MODE[\s\S]*?#endif/g, "").replace(/^#(?:include|endif).*$/gm, "").replace(/^@group\(1\) @binding\(14\).*$/gm, "")}
    @group(0) @binding(0) var<storage,read_write> result: array<vec4<u32>>;
    @compute @workgroup_size(1) fn check() {
      result[0]=vec4<u32>(src_ray_sequence(0u, vec2<i32>(0)),u32(src_use_stratified(8u,baseline_counter.probe_count)));
      result[1]=vec4<u32>(src_ray_sequence(1u, vec2<i32>(0)),u32(src_use_stratified(8u,baseline_counter.probe_count)));
      result[2]=vec4<u32>(src_ray_sequence(2u, vec2<i32>(0)),u32(src_use_stratified(7u,baseline_counter.probe_count)));
    }`;
  const ranges=new Uint32Array(352256+88064+3);
  ranges[2]=42;
  const pixels=new Uint32Array([0xc0000002,0xfffffffe,0x80000002]);
  const tickets=new Uint32Array([0,0,777]);
  const counter=new Uint32Array(12);
  const result=new Uint32Array(12);
  const run=()=>new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check",1,{0:{0:result},1:{8:ranges,9:pixels,10:tickets,11:counter,12:new Uint32Array([1,1,2,2,3,3]),13:new Float32Array(12)}});
  run();
  assert.deepEqual([...result],[777,42,1,1,1,1,1,1,778,42,0,0]);
  counter[0]=65537;
  run();
  assert.deepEqual([...result],[42,42,0,0,1,1,0,0,42,42,0,0]);
  assert.equal(tickets[2],779);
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

test("PTGI receiver packets cover partial tiles and batch boundaries without a hash or fallback", () => {
  const common = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_emissive_common.wgsl", import.meta.url),
    "utf8"
  );
  const cut = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_primary_proposal_common.wgsl", import.meta.url),
    "utf8"
  );
  const tile_routines = common.slice(
    common.indexOf("fn ptgi_packet_columns"),
    common.indexOf("// A cache proposal")
  );
  const index_routine = cut.slice(cut.indexOf("fn ptgi_packet_index"));
  const cache = readFileSync(
    new URL("../../assets/engine/shaders/gi/surface_cache_common.wgsl", import.meta.url),
    "utf8"
  );
  const sample_resolution = cache
    .slice(cache.indexOf("fn ptgi_sample_resolution"), cache.indexOf("fn ptgi_sample_phase"))
    .replaceAll("SurfaceCacheParams", "Params");
  const fixtures = [
    [13, 0, 31],
    [13, 31, 47],
    [828, 262144, 190772],
    [1, 7, 18],
    [4096, 262143, 262144],
  ];
  for (const [width, start, size] of fixtures) {
    const shader = `
      struct Params { resolution: vec2<u32>, primary_sampling: u32 }
      struct Batch { start: u32, size: u32 }
      var<private> params: Params;
      var<private> batch: Batch;
      ${tile_routines}
      ${sample_resolution}
      ${index_routine}
      @group(0) @binding(0) var<storage, read_write> output: array<u32>;
      @compute @workgroup_size(1) fn check() {
        params.resolution = vec2<u32>(${width}u, 16384u);
        batch = Batch(${start}u, ${size}u);
        output[0] = ptgi_packet_count(params.resolution.x, batch.start, batch.size);
        output[1] = ptgi_packet_index(0u);
        output[2] = ptgi_packet_index(batch.size - 1u);
        output[3] = ptgi_packet_index(batch.size / 2u);
      }
    `;
    const output = new Uint32Array(4);
    new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
      0: { 0: output },
    });
    const columns = Math.ceil(width / 4);
    const first = Math.floor(Math.floor(start / width) / 4);
    const count = (Math.floor(Math.floor((start + size - 1) / width) / 4) - first + 1) * columns;
    const index = (i) =>
      (Math.floor(Math.floor((start + i) / width) / 4) - first) * columns +
      Math.floor(((start + i) % width) / 4);
    assert.deepEqual(Array.from(output), [
      count,
      index(0),
      index(size - 1),
      index(Math.floor(size / 2)),
    ]);
    assert.ok(Math.max(...output.subarray(1)) < count);
    const allocated = columns * (Math.ceil(Math.min(16384, Math.ceil(262144 / width) + 1) / 4) + 1);
    assert.ok(count <= allocated);
  }
});

test("quarter PTGI compacts odd receiver extents and cycles one actual ray per tile", () => {
  const cache = readFileSync(
    new URL("../../assets/engine/shaders/gi/surface_cache_common.wgsl", import.meta.url),
    "utf8"
  );
  const common = readFileSync(
    new URL("../../assets/engine/shaders/common.wgsl", import.meta.url),
    "utf8"
  );
  const hash = common.slice(common.indexOf("fn hash("), common.indexOf("// Convert uint to float"));
  const helpers = cache.slice(
    cache.indexOf("struct SurfaceCacheParams"),
    cache.indexOf("// The read and write views")
  );
  const shader = `
    ${hash}
    ${helpers}
    @group(0) @binding(0) var<storage, read_write> output: array<u32>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
        var p: SurfaceCacheParams;
        p.resolution = vec2<u32>(13, 9);
        p.primary_sampling = 2u;
        p.frame = id.x / 35u;
        var b: RTGIBatch;
        let index = id.x % 35u;
        let pixel = ptgi_sample_pixel(index,p,b);
        output[id.x] = u32(pixel.x + pixel.y * 13);
    }
  `;
  const output = new Uint32Array(4 * 35);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", output.length, {
    0: { 0: output },
  });
  for (let f = 0; f < 4; f++) {
    const pixels = output.subarray(f * 35, (f + 1) * 35);
    assert.equal(new Set(pixels).size, 35);
    for (let i = 0; i < 35; i++) {
      const p = pixels[i],
        x = p % 13,
        y = Math.floor(p / 13);
      assert.equal(Math.floor(x / 2), i % 7);
      assert.equal(Math.floor(y / 2), Math.floor(i / 7));
      assert.ok(p < 13 * 9);
    }
  }
  assert.equal(new Set(output).size, 13 * 9);
});

test("PTGI clustered proposal CDF uses consistent discrete masses for sampling and hit PDFs", () => {
  const sample = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_primary_proposal_sample.wgsl", import.meta.url),
    "utf8"
  );
  const routines = sample.slice(
    sample.indexOf("fn ptgi_packet_prefix"),
    sample.indexOf("fn ptgi_cut_draw")
  );
  const shader = `
    @group(0) @binding(0) var<storage, read_write> scratch: array<u32>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;
    fn ptgi_proposal_read(i: u32) -> u32 { return scratch[i]; }
    fn ptgi_proposal_cdf(slot: u32, i: u32) -> u32 { return 2u + i * 2u; }
    fn ptgi_proposal_header(slot: u32) -> u32 { return 0u; }
    fn ptgi_packet_count_get(slot: u32) -> u32 { return scratch[0]; }
    ${routines}
    @compute @workgroup_size(1) fn check() {
      scratch[0] = 3u;
      scratch[1] = bitcast<u32>(8.0);
      scratch[2] = 11u; scratch[3] = bitcast<u32>(1.0);
      scratch[4] = 22u; scratch[5] = bitcast<u32>(3.0);
      scratch[6] = 33u; scratch[7] = bitcast<u32>(8.0);
      let a = ptgi_packet_sample(0u, 0.0);
      let b = ptgi_packet_sample(0u, 0.2);
      let c = ptgi_packet_sample(0u, 0.9);
      output[0] = f32(a.x); output[1] = bitcast<f32>(a.y) / 8.0;
      output[2] = f32(b.x); output[3] = bitcast<f32>(b.y) / 8.0;
      output[4] = f32(c.x); output[5] = bitcast<f32>(c.y) / 8.0;
      output[6] = (ptgi_packet_mass(0u, 0u) + ptgi_packet_mass(0u, 1u) + ptgi_packet_mass(0u, 2u)) / 8.0;
    }
  `;
  const output = new Float32Array(7);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: new Uint32Array(8), 1: output },
  });
  assert.deepEqual(Array.from(output), [11, 0.125, 22, 0.25, 33, 0.625, 1]);
});

test("PTGI compact source-leaf CDF has matching binary draws and reverse PDFs", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_light_tree_sample.wgsl", import.meta.url),
    "utf8"
  );
  const routines = source.slice(
    source.indexOf("fn ptgi_tree_leaf_prefix"),
    source.indexOf("// Mix receiver-dependent target")
  );
  const shader = `
    @group(0) @binding(0) var<storage, read_write> ray_work: array<u32>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;
    struct PtgiTreeDraw { index: u32, probability: f32 }
    const INVALID_IDX = 0xffffffffu;
    fn ptgi_tree_word(i: u32) -> u32 { return ray_work[i]; }
    fn ptgi_tree_leaf_meta_base(records: u32) -> u32 { return 0u; }
    fn ptgi_tree_leaf_cdf_base(records: u32) -> u32 { return 8u; }
    fn ptgi_tree_leaf_offset_base(records: u32) -> u32 { return 32u; }
    ${routines}
    @compute @workgroup_size(1) fn check() {
      ray_work[0] = 1u; ray_work[1] = 3u;
      ray_work[10] = 2u; ray_work[11] = bitcast<u32>(2.0);
      ray_work[12] = 0u; ray_work[13] = bitcast<u32>(3.0);
      ray_work[14] = 1u; ray_work[15] = bitcast<u32>(8.0);
      ray_work[32] = 2u; ray_work[33] = 3u; ray_work[34] = 1u;
      let a = ptgi_tree_fast_leaf_draw(0u, 0.1);
      let b = ptgi_tree_fast_leaf_draw(0u, 0.3);
      let c = ptgi_tree_fast_leaf_draw(0u, 0.9);
      output[0] = f32(a.index); output[1] = a.probability;
      output[2] = f32(b.index); output[3] = b.probability;
      output[4] = f32(c.index); output[5] = c.probability;
      output[6] = ptgi_tree_fast_leaf_pdf(0u, a.index);
      output[7] = ptgi_tree_fast_leaf_pdf(0u, b.index);
      output[8] = ptgi_tree_fast_leaf_pdf(0u, c.index);
    }
  `;
  const output = new Float32Array(9);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: new Uint32Array(64), 1: output },
  });
  assert.deepEqual(Array.from(output), [2, 0.25, 0, 0.125, 1, 0.625, 0.25, 0.125, 0.625]);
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
  const records = Number(cache.match(/const EMITTER_BUCKET_RECORDS = (\d+)/)[1]);
  const words = Number(cache.match(/const RAY_WORDS = (\d+)/)[1]);
  const source = `
    const INVALID_IDX = 0xffffffffu;
    const PTGI_COSINE_PRIMARY = false;
    const PI = 3.14159265;
    fn hash(x: u32) -> u32 { return 0u; }
    fn test_trailing_bit(x:u32)->u32 {var i=0u;var y=x;loop {if ((y&1u)!=0u) {break;} y=y>>1u;i+=1u;}return i;}
    fn uint_to_normalized_float(x: u32) -> f32 { return 0.0; }
    fn luminance(rgb: vec3<f32>) -> f32 { return rgb.x; }
    struct RTGIRayWork { a: vec4<u32>, b: vec4<u32> }
    struct Light { triangle: vec4<u32>, position_radius: vec4<f32>, normal_area: vec4<f32>, radiance_weight: vec4<f32> }
    alias EmissiveLight = Light;
    var<private> vertex_buffer: array<vec3<f32>, 3>;
    var<private> compact_transforms: array<u32, 3>;
    fn vertex_position(p: vec3<f32>) -> vec3<f32> { return p; }
    fn transform_local_point_from_instance(t: u32, p: vec3<f32>) -> vec3<f32> { return p; }
    fn safe_normalize(v: vec3<f32>) -> vec3<f32> { return v / max(length(v), 1e-12); }
    struct Lights { lights: array<Light, 4> }
    var<private> emitters: Lights;
    fn emissive_projected_area(l: Light, dir: vec3<f32>, d: f32) -> f32 { return 1.0; }
    ${common}
    ${prepare
      .slice(prepare.indexOf("struct EmitterChoice"), prepare.indexOf("fn rtgi_extra_sample"))
      .replace(/#if RTGI_WORLD_SHARED_EMITTERS[\s\S]*?#endif/g, "")
      .replace(/#if RTGI_FAR_DIRECT[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_PRIMARY[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_LIGHT_TREE[\s\S]*?#endif/g, "")}
    ${prepare
      .slice(prepare.indexOf("fn rtgi_emitter_row"), prepare.indexOf("#if PTGI_PROPOSAL_BUILD\n@compute"))
      .replace(/#if RTGI_WORLD_SHARED_EMITTERS[\s\S]*?#endif/g, "")
      .replace(/#if RTGI_FAR_DIRECT[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_PRIMARY[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_LIGHT_TREE[\s\S]*?#endif/g, "")
      .replaceAll("firstTrailingBit(remaining)", "test_trailing_bit(remaining)")}
    @group(0) @binding(0) var<storage, read> ray_work: array<RTGIRayWork>;
    @group(0) @binding(1) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_candidates() {
      let up = vec3<f32>(0.0, 1.0, 0.0);
      let hit = RTGIRayWork(vec4<u32>(1u), vec4<u32>(bitcast<u32>(2.0)));
      emitters.lights[1] = Light(hit.a, vec4<f32>(up * 2.0, 0.0), vec4<f32>(-up, 2.0), vec4<f32>(1.0));
      emitters.lights[2] = Light(vec4<u32>(2u), vec4<f32>(up * 3.0, 0.0), vec4<f32>(-up, 2.0), vec4<f32>(3.0));
      let choice = rtgi_select_emitter(vec3<f32>(0.0), up, 0u, hit, up, true, false, false, false);
      result[0] = f32(choice.index);
      result[1] = choice.weight / choice.total;
      result[2] = choice.hit_density / choice.total;
      emitters.lights[1].triangle = vec4<u32>(4u);
      emitters.lights[3] = Light(hit.a, vec4<f32>(up * 14.0, 0.0), vec4<f32>(-up, 19.2), vec4<f32>(1.0));
      let before = rtgi_select_emitter(vec3<f32>(-0.001, 0.0, 0.0), up, 0u, hit, up, true, false, false, false);
      let after = rtgi_select_emitter(vec3<f32>(0.001, 0.0, 0.0), up, 0u, hit, up, true, false, false, false);
      result[3] = before.hit_support;
      result[4] = after.hit_support;
      result[5] = rtgi_emitter_support(vec3<f32>(-30.0, 0.0, 0.0), rtgi_emitter_width(19.2));
      result[6] = rtgi_emitter_support(vec3<f32>(0.0, 0.0, 32.0), rtgi_emitter_width(19.2));
      result[7] = rtgi_emitter_support(vec3<f32>(5.0, -5.0, 5.0), rtgi_emitter_width(1.0));
    }
  `;
  const row_words = 4096 * words;
  const membership_words = 2048 * words;
  const work = new Uint32Array(row_words + membership_words + (records + 2) * words);
  work[0] = 1; // Hashed row (stub hash 0), occupied X=0.
  const tail = work.subarray(row_words + membership_words);
  // Both grids contain only cell (0, 0, 0), with inverted sign-biased minima.
  tail.fill(0x7fffffff, 0, 3);
  tail.fill(0x80000000, 4, 7);
  tail.copyWithin(words, 0, words);
  work[work.length - 2048 * words] = 1; // home 0 -> descriptor 0
  tail[2 * words] = 0x000d0001;
  tail[2 * words + 1] = 0x000d0002;
  tail[3 * words + 4] = 0xa0080200; // reversible cell (0,0,0), fine grid // Cell tag with the deterministic hash stub.
  // A separate large-grid descriptor in the same home. The shader test
  // sets the distinct large-grid emitter for its next query.
  tail[3 * words + 7] = 2;
  tail[4 * words] = 0x000d0003;
  tail[5 * words + 4] = 0xe0080200;

  const result = new Float32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_candidates", 1, {
    0: { 0: work, 1: result },
  });
  assert.deepEqual([...result.subarray(0, 5)], [2, 0.75, 0.5, 1, 1]);
  assert.ok(result[5] > 0 && result[5] < 1);
  assert.equal(result[6], 0);
  assert.equal(result[7], 1);

  // Exercise the actual shared WGSL builder and independent per-ray replay.
  // Keep the same fixture and candidate order, including a hit which loses
  // the reservoir draw. Also force overflow and require the exact fallback.
  const nativeStructs = prepare
    .slice(prepare.indexOf("struct EmitterChoice"), prepare.indexOf("fn rtgi_extra_sample"))
    .replace(/#if RTGI_WORLD_SHARED_EMITTERS[\s\S]*?#endif/g, "")
    .replace(/#if RTGI_FAR_DIRECT[\s\S]*?#endif/g, "")
    .replace(/#if PTGI_PRIMARY[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_LIGHT_TREE[\s\S]*?#endif/g, "");
  const nativeSelector = prepare
    .slice(prepare.indexOf("fn rtgi_emitter_row"), prepare.indexOf("#if PTGI_PROPOSAL_BUILD\n@compute"))
    .replace(/#if RTGI_WORLD_SHARED_EMITTERS[\s\S]*?#endif/g, "")
    .replace(/#if RTGI_FAR_DIRECT[\s\S]*?#endif/g, "")
    .replace(/#if PTGI_PRIMARY[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_LIGHT_TREE[\s\S]*?#endif/g, "")
    .replaceAll("firstTrailingBit(remaining)", "test_trailing_bit(remaining)");
  const enabled = (wgsl) =>
    wgsl
      .replace(/#if RTGI_FAR_DIRECT[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_PRIMARY[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_LIGHT_TREE[\s\S]*?#endif/g, "")
      .replace(/^#(?:if RTGI_WORLD_SHARED_EMITTERS|endif).*$/gm, "");
  const sharedSource = source
    .replace(
      "const INVALID_IDX = 0xffffffffu;",
      "const INVALID_IDX = 0xffffffffu; const RTGI_WORLD_INTERVAL_SKIP = 0xfffffffbu;"
    )
    .replace(
      nativeStructs,
      enabled(
        prepare.slice(
          prepare.indexOf("struct EmitterChoice"),
          prepare.indexOf("fn rtgi_extra_sample")
        )
      )
    )
    .replace(
      nativeSelector,
      enabled(
        prepare.slice(prepare.indexOf("fn rtgi_emitter_row"), prepare.indexOf("#if PTGI_PROPOSAL_BUILD\n@compute"))
      ).replaceAll("firstTrailingBit(remaining)", "test_trailing_bit(remaining)")
    )
    .replace(
      "let choice = rtgi_select_emitter(vec3<f32>(0.0), up, 0u, hit, up, true, false, false, false);",
      `
      shared_count[0] = 0u;
      let distribution = rtgi_select_emitter_impl(vec3<f32>(0.0), up, 0u, hit, up, true, false, false, true, 0u);
      shared_total[0] = distribution.total;
      let choice = rtgi_select_shared_or_fallback(0u, vec3<f32>(0.0), up, 0u, hit, up);
      let other = RTGIRayWork(vec4<u32>(2u), vec4<u32>(bitcast<u32>(3.0)));
      let replay = rtgi_select_shared_or_fallback(0u, vec3<f32>(0.0), up, 17u, other, up);
      let independent = rtgi_select_emitter(vec3<f32>(0.0), up, 17u, other, up, true, false, false, false);
      result[8] = f32(shared_count[0]);
      result[9] = f32(replay.index == independent.index && replay.second_index == independent.second_index && replay.weight == independent.weight && replay.second_weight == independent.second_weight);
      result[10] = f32(replay.hit_density == independent.hit_density && replay.hit_support == independent.hit_support && replay.total == independent.total);
    `
    );
  work[row_words] = 1; // Both membership bits hash to bit zero in this fixture.
  for (const capacity of [64, 1]) {
    const sharedResult = new Float32Array(11);
    const variant = sharedSource.replace(
      "const SHARED_EMITTER_CAP = 64u;",
      `const SHARED_EMITTER_CAP = ${capacity}u;`
    );
    new WgslExec(new WgslParser().parse(variant)).dispatchWorkgroups("check_candidates", 1, {
      0: { 0: work, 1: sharedResult },
    });
    assert.deepEqual([...sharedResult.subarray(0, 8)], [...result]);
    assert.deepEqual([...sharedResult.subarray(8)], [2, 1, 1]);
  }

  // Vary the random draw independently of the fixture's spatial hash.
  // Include a real nearby non-degenerate triangle, whose solid-angle
  // conditional PDF and local transfer fraction must survive sharing.
  const variedSource = sharedSource
    .replace(
      "fn hash(x: u32) -> u32 { return 0u; }",
      `
      fn hash(x: u32) -> u32 { return 0u; }
      fn rng(x: u32) -> u32 { return ((x * 1664525u + 1013904223u) >> 8u) & 65535u; }
      struct TestParams { max_ray_length: f32 }
      var<private> params: TestParams;
    `
    )
    .replace(
      "fn uint_to_normalized_float(x: u32) -> f32 { return 0.0; }",
      "fn uint_to_normalized_float(x: u32) -> f32 { return f32(x) / 65536.0; }"
    )
    .replace("hash(seed + i * RTGI_EMITTER_SLOTS + j)", "rng(seed + i * RTGI_EMITTER_SLOTS + j)")
    .replace("hash(seed + candidate.ordinal)", "rng(seed + candidate.ordinal)")
    .replace(
      /@compute @workgroup_size\(1\) fn check_candidates\(\) \{[\s\S]*$/,
      `
      @compute @workgroup_size(1) fn check_varied() {
        let up = vec3<f32>(0.0, 1.0, 0.0);
        params.max_ray_length = 128.0;
        vertex_buffer[0] = vec3<f32>(-1.0, 0.5, -1.0);
        vertex_buffer[1] = vec3<f32>(1.0, 0.5, -1.0);
        vertex_buffer[2] = vec3<f32>(0.0, 0.5, 1.0);
        let near_hit = RTGIRayWork(vec4<u32>(1u, 0u, 1u, 2u), vec4<u32>(bitcast<u32>(0.5)));
        let far_hit = RTGIRayWork(vec4<u32>(2u), vec4<u32>(bitcast<u32>(3.0)));
        emitters.lights[1] = Light(near_hit.a, vec4<f32>(up * 0.5, 1.5), vec4<f32>(-up, 2.0), vec4<f32>(1.0));
        emitters.lights[2] = Light(far_hit.a, vec4<f32>(up * 3.0, 0.0), vec4<f32>(-up, 2.0), vec4<f32>(3.0));
        shared_count[0] = 0u;
        let distribution = rtgi_select_emitter_impl(vec3<f32>(0.0), up, 0u, near_hit, up, true, false, false, true, 0u);
        shared_total[0] = distribution.total;
        var failures = 0u;
        var selected_mask = 0u;
        for (var seed = 0u; seed < 64u; seed++) {
          var hit = near_hit;
          if seed % 2u == 1u { hit = far_hit; }
          let reference = rtgi_select_emitter(vec3<f32>(0.0), up, seed * 997u, hit, up, true, false, false, false);
          let replay = rtgi_select_shared_or_fallback(0u, vec3<f32>(0.0), up, seed * 997u, hit, up);
          if reference.index < 32u { selected_mask |= 1u << reference.index; }
          if reference.index != replay.index || reference.second_index != replay.second_index || reference.weight != replay.weight ||
             reference.second_weight != replay.second_weight || reference.total != replay.total || reference.hit_density != replay.hit_density ||
             reference.hit_support != replay.hit_support || reference.hit_local != replay.hit_local { failures += 1u; }
        }
        result[0] = f32(failures);
        result[1] = f32(selected_mask);
        result[2] = shared_candidates[0].solid_angle;
        result[3] = shared_candidates[0].local_fraction;
      }`
    );
  const variedResult = new Float32Array(4);
  new WgslExec(new WgslParser().parse(variedSource)).dispatchWorkgroups("check_varied", 1, {
    0: { 0: work, 1: variedResult },
  });
  assert.equal(variedResult[0], 0);
  assert.equal(variedResult[1], 6); // Both lights win independent draws.
  assert.ok(variedResult[2] > 0 && variedResult[3] > 0);
});

test("RTGI cache emitter PDF covers distant fine-grid lights without changing pixel support", () => {
  const shader_dir = new URL("../../assets/engine/shaders/gi/", import.meta.url);
  const common = readFileSync(new URL("rtgi_emissive_common.wgsl", shader_dir), "utf8");
  const prepare = readFileSync(new URL("rtgi_emissive_prepare.wgsl", shader_dir), "utf8");
  const source = `
    const INVALID_IDX = 0xffffffffu;
    const PTGI_COSINE_PRIMARY = false;
    const PI = 3.14159265;
    fn hash(x: u32) -> u32 { return 0u; }
    fn test_trailing_bit(x:u32)->u32 {var i=0u;var y=x;loop {if ((y&1u)!=0u) {break;} y=y>>1u;i+=1u;}return i;}
    fn uint_to_normalized_float(x: u32) -> f32 { return 0.0; }
    fn luminance(rgb: vec3<f32>) -> f32 { return rgb.x; }
    struct RTGIRayWork { a: vec4<u32>, b: vec4<u32> }
    struct Light { triangle: vec4<u32>, position_radius: vec4<f32>, normal_area: vec4<f32>, radiance_weight: vec4<f32> }
    alias EmissiveLight = Light;
    var<private> vertex_buffer: array<vec3<f32>, 3>;
    var<private> compact_transforms: array<u32, 3>;
    fn vertex_position(p: vec3<f32>) -> vec3<f32> { return p; }
    fn transform_local_point_from_instance(t: u32, p: vec3<f32>) -> vec3<f32> { return p; }
    fn safe_normalize(v: vec3<f32>) -> vec3<f32> { return v / max(length(v), 1e-12); }
    struct Lights { lights: array<Light, 3> }
    var<private> emitters: Lights;
    fn emissive_projected_area(l: Light, dir: vec3<f32>, d: f32) -> f32 { return 1.0; }
    ${common}
    ${prepare
      .slice(prepare.indexOf("struct EmitterChoice"), prepare.indexOf("fn rtgi_extra_sample"))
      .replace(/#if RTGI_WORLD_SHARED_EMITTERS[\s\S]*?#endif/g, "")
      .replace(/#if RTGI_FAR_DIRECT[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_PRIMARY[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_LIGHT_TREE[\s\S]*?#endif/g, "")}
    ${prepare
      .slice(prepare.indexOf("fn rtgi_emitter_row"), prepare.indexOf("#if PTGI_PROPOSAL_BUILD\n@compute"))
      .replace(/#if RTGI_WORLD_SHARED_EMITTERS[\s\S]*?#endif/g, "")
      .replace(/#if RTGI_FAR_DIRECT[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_PRIMARY[\s\S]*?#endif/g, "")
      .replace(/#if PTGI_LIGHT_TREE[\s\S]*?#endif/g, "")
      .replaceAll("firstTrailingBit(remaining)", "test_trailing_bit(remaining)")}
    @group(0) @binding(0) var<storage, read> ray_work: array<RTGIRayWork>;
    @group(0) @binding(1) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check_far() {
      let up = vec3<f32>(0.0, 1.0, 0.0);
      let hit = RTGIRayWork(vec4<u32>(1u), vec4<u32>(bitcast<u32>(14.5)));
      emitters.lights[1] = Light(hit.a, vec4<f32>(up * 5.5, 0.0), vec4<f32>(-up, 2.0), vec4<f32>(1.0));
      let cache = rtgi_select_emitter(vec3<f32>(0.0,-9.0,0.0), up, 0u, hit, up, false, false, false, false);
      let pixel = rtgi_select_emitter(vec3<f32>(0.0,-9.0,0.0), up, 0u, hit, up, true, false, false, false);
      result[0] = f32(cache.index);
      result[1] = cache.hit_density / cache.total;
      result[2] = cache.hit_support;
      result[3] = f32(pixel.index == INVALID_IDX);
      result[4] = rtgi_primary_weight(result[1], 0.25, 1u) + result[1] * rtgi_guided_weight(result[1], 0.25, 0.25, 1u) / 0.25;
      result[5] = rtgi_emitter_support_width(6.0, true);
      result[6] = rtgi_emitter_support_width(6.0, false);
      result[7] = rtgi_emitter_support_width(32.0, true);
      result[8] = f32(rtgi_emitter_cell_in_hemisphere(vec3<i32>(0,-2,0),6.0,vec3<f32>(0.0),up));
      result[9] = f32(rtgi_emitter_cell_in_hemisphere(vec3<i32>(0,-1,0),6.0,vec3<f32>(0.0),up));
      result[10] = f32(rtgi_emitter_cell_sequence(0u,vec3<i32>(0),3));
      result[11] = f32(rtgi_emitter_cell_sequence(1u,vec3<i32>(0),1));
      result[12] = f32(rtgi_emitter_cell_sequence(0u,vec3<i32>(0,2,0),3));
      result[13] = rtgi_emitter_support(vec3<f32>(0.0,18.1,0.0),rtgi_emitter_support_width(6.0,true));
      result[14] = rtgi_emitter_support(vec3<f32>(0.0,17.1,0.0),rtgi_emitter_support_width(6.0,true));
    }`;
  const records = Number(common.match(/const RTGI_EMITTER_RECORDS = (\d+)u/)[1]),
    words = 8;
  const row_words = 4096 * words;
  const membership_words = 2048 * words;
  const work = new Uint32Array(row_words + membership_words + (records + 2) * words);
  work[0] = 1;
  const tail = work.subarray(row_words + membership_words);
  // The small grid contains only cell (0,0,0); the large grid is empty.
  tail[0] = tail[2] = 0x7fffffff;
  tail[1] = 0x7fffffff;
  tail[4] = tail[6] = 0x80000000;
  tail[5] = 0x80000000;
  work[work.length - 2048 * words] = 1; // home 0 -> descriptor 0
  tail[2 * words] = 0x000d0001;
  tail[3 * words + 4] = 0xa0080200; // reversible cell (0,0,0), fine grid
  const result = new Float32Array(15);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_far", 1, {
    0: { 0: work, 1: result },
  });
  assert.deepEqual([...result.slice(0, 4)], [1, (14.5 * 14.5) / 2, 1, 1]);
  assert.ok(Math.abs(result[4] - 1) < 1e-6);
  assert.deepEqual([...result.slice(5, 12)], [18, 6, 32, 0, 1, 13, 40]);
  assert.ok(result[12] >= 54);
  assert.equal(result[13], 0);
  assert.ok(result[14] > 0 && result[14] < 1);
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

// Execute the production view class with CPU-side collaborators; the actual
// projection math and dirty/update paths are not mocked.
function create_jitter_test_views() {
  const source = readFileSync(new URL("../../engine/src/core/shared_data.js", import.meta.url), "utf8");
  const clock = { index: 0, frame: 0, resolution: [640, 360] };
  class Bits {
    values = new Map();
    get(i) { return this.values.get(i) ?? 0; }
    set(i, value) { this.values.set(i, value); }
  }
  const SharedViewBuffer = runInNewContext(
    source.slice(source.indexOf("const view_buffer_name"), source.indexOf("export class SharedEnvironmentData"))
      .replace("export class SharedViewBuffer", "class SharedViewBuffer") + "\nSharedViewBuffer;",
    {
      mat4, vec2, vec3, vec4, Float32Array, Uint32Array, Math,
      WORLD_FORWARD: [0, 0, 1, 0], WORLD_UP: [0, 1, 0, 0],
      radians: (x) => x * Math.PI / 180,
      ResizableBitArray: Bits,
      TypedStack: class { is_empty() { return true; } },
      RingBufferAllocator: class {
        constructor(n, Type) { this.Type = Type; }
        allocate() { return new this.Type(); }
      },
      SharedFrameInfoBuffer: {
        get_view_index: () => clock.index,
        get_frame_index: () => clock.frame,
        frame_info: { get resolution() { return clock.resolution; } },
      },
      Buffer: { create: () => ({ write() {} }) },
      Renderer: { get: () => ({ refresh_global_shader_bindings() {} }) },
      GPUBufferUsage: { STORAGE: 1, COPY_DST: 2 },
    }
  );
  return { SharedViewBuffer, clock };
}

test("view buffer stores actual current and previous NDC jitter across phase, resolution, lens and view changes", () => {
  const { SharedViewBuffer: views, clock } = create_jitter_test_views();
  const first = views.add_view_data();
  const second = views.add_view_data();
  views.set_temporal_jitter_enabled(true);
  views.update_transforms();
  const initial = Array.from(first.projection_matrix);
  const initial_jitter = Array.from(first.projection_jitter).slice(0, 2);
  assert.deepEqual(initial.slice(8, 10), initial_jitter.map((x) => -x));
  clock.frame = 5;
  clock.resolution = [800, 450];
  views.update_transforms();
  assert.deepEqual(Array.from(first.prev_projection_matrix), initial);
  assert.deepEqual(Array.from(first.projection_jitter).slice(2), initial_jitter);

  first.fov = 0;
  clock.frame = 7;
  views.update_transforms();
  assert.deepEqual(Array.from(first.projection_matrix).slice(12, 14), Array.from(first.projection_jitter).slice(0, 2));
  const old_projection = Array.from(first.projection_matrix);
  const old_jitter = Array.from(first.projection_jitter).slice(0, 2);
  const custom = mat4.perspective(mat4.create(), 1.0, 1.5, 0.1, 100.0);
  custom[8] = 0.04;
  custom[9] = -0.025;
  first.custom_projection_enabled = 1;
  first.projection_matrix = custom;
  views.update_transforms();
  assert.deepEqual(Array.from(first.projection_matrix), Array.from(custom));
  assert.deepEqual(Array.from(first.prev_projection_matrix), old_projection);
  assert.deepEqual(Array.from(first.projection_jitter), [0, 0, ...old_jitter]);
  views.update_transforms();
  assert.deepEqual(Array.from(first.projection_jitter), [0, 0, 0, 0]);

  first.custom_projection_enabled = 0;
  first.fov = 1.0;
  clock.frame = 1;
  views.update_transforms();
  clock.index = second.get_index();
  views.update_transforms();
  assert.deepEqual(Array.from(first.projection_jitter).slice(0, 2), [0, 0]);
  assert.notDeepEqual(Array.from(second.projection_jitter).slice(0, 2), [0, 0]);
  views.update_transforms();
  assert.deepEqual(Array.from(first.projection_jitter), [0, 0, 0, 0]);
  views.set_temporal_jitter_enabled(false);
  views.update_transforms();
  assert.deepEqual(Array.from(second.projection_jitter).slice(0, 2), [0, 0]);

  const view_source = readFileSync(new URL("../../assets/engine/shaders/common_types.wgsl", import.meta.url), "utf8");
  const reflected = new WgslReflect(view_source.match(/struct View \{[\s\S]*?\};/)[0]).structs[0];
  assert.equal(reflected.size, views.type_size_bytes);
  assert.equal(reflected.members.find((m) => m.name === "projection_jitter").offset, views.offsets.projection_jitter * 4);
});

test("logical screen picking and world overlays ignore both perspective and orthographic jitter", () => {
  const camera_source = readFileSync(new URL("../../engine/src/utility/camera.js", import.meta.url), "utf8");
  const { screen_pos_to_world_pos, world_pos_to_screen_pos } = runInNewContext(
    camera_source.replace(/^import .*$/gm, "").replace(/export function/g, "function") + "\n({ screen_pos_to_world_pos, world_pos_to_screen_pos });",
    { vec3, vec4, warn: () => {} }
  );
  const { SharedViewBuffer: views, clock } = create_jitter_test_views();
  const view = views.add_view_data();
  views.set_temporal_jitter_enabled(true);
  for (const fov of [1.0, 0]) {
    view.fov = fov;
    view.zoom = 0.001;
    const samples = [];
    for (const phase of [0, 3, 6]) {
      clock.frame = phase;
      views.update_transforms();
      const point = screen_pos_to_world_pos(view, 230, 90, 640, 360, 4);
      const screen = world_pos_to_screen_pos(view, point, 640, 360);
      assert.ok(Math.abs(screen.x - 230) < 0.001);
      assert.ok(Math.abs(screen.y - 90) < 0.001);
      samples.push(point);
    }
    assert.ok(vec3.distance(samples[0], samples[1]) < 1e-4);
    assert.ok(vec3.distance(samples[0], samples[2]) < 1e-4);
  }
});

test("WGSL unjittering preserves authored lens offsets for perspective and orthographic projections", () => {
  const common = readFileSync(new URL("../../assets/engine/shaders/common.wgsl", import.meta.url), "utf8");
  const helper = common.slice(common.indexOf("fn projection_without_jitter"), common.indexOf("fn reconstruct_world_position"));
  const source = `
    ${helper}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      let j = vec2<f32>(0.125, -0.0625);
      let p = mat4x4<f32>(vec4<f32>(1,0,0,0),vec4<f32>(0,1,0,0),vec4<f32>(0.25-j.x,-0.125-j.y,-1,-1),vec4<f32>(0,0,-1,0));
      let o = mat4x4<f32>(vec4<f32>(1,0,0,0),vec4<f32>(0,1,0,0),vec4<f32>(0,0,-1,0),vec4<f32>(0.25+j.x,-0.125+j.y,0,1));
      result[0] = projection_without_jitter(p, j)[2];
      result[1] = projection_without_jitter(o, j)[3];
    }`;
  const output = new Float32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: output } });
  assert.deepEqual(Array.from(output), [0.25, -0.125, -1, -1, 0.25, -0.125, 0, 1]);
});

test("TAA rejects same-sized histories from a different active view", () => {
  const source = readFileSync(new URL("../../engine/src/renderer/post_process/taa.js", import.meta.url), "utf8");
  let view_index = 0;
  const jitter = [0.001, -0.002, 0.003, 0.004];
  const writes = [];
  const TAA = runInNewContext(source.replace(/^import .*$/gm, "").replace("export class", "class") + "\nTemporalAntiAliasing;", {
    SharedFrameInfoBuffer: { get_view_index: () => view_index },
    SharedViewBuffer: { get_view_data: () => ({ projection_jitter: jitter }) },
    Renderer: { get: () => ({ get_taa_feedback: () => 0.1 }) },
    RenderPassFlags: { Compute: 1, GraphLocal: 2 },
    rgba16float_format: "rgba16float",
    GPUTextureUsage: { STORAGE_BINDING: 1, TEXTURE_BINDING: 2, COPY_SRC: 4, COPY_DST: 8 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 },
  });
  const graph = {
    create_image: () => 1, create_buffer: () => 2,
    get_physical_pass: () => ({ dispatch() {} }),
    get_physical_buffer: () => ({ write: (values) => writes.push(Array.from(values)) }),
    add_pass(name, flags, options, execute) {
      if (name === "taa_resolve") execute(this, {});
    },
  };
  const taa = new TAA();
  for (const next of [0, 0, 1, 1, 0]) {
    view_index = next;
    taa.add_passes(graph, 640, 360, 1, 2, 3, 4, 5, 6);
  }
  assert.deepEqual(writes.map((p) => p[5]), [0, 1, 0, 1, 0]);
  assert.ok(writes.every((p) => p.slice(0, 4).every((v, i) => v === jitter[i])));
});

test("baked GI streaming matches logical projections rather than dropping authored lens offsets", () => {
  const source = readFileSync(new URL("../../engine/src/renderer/global_illumination/svlm.js", import.meta.url), "utf8");
  const { svlm_streaming_view_matches: matches, copy_svlm_streaming_view_state: copy } = runInNewContext(
    source.slice(source.indexOf("function svlm_unjittered_projection_component"), source.indexOf("function parse_boolean_option")) +
    "\n({ svlm_streaming_view_matches, copy_svlm_streaming_view_state });"
  );
  const { SharedViewBuffer: views, clock } = create_jitter_test_views();
  const view = views.add_view_data();
  views.set_temporal_jitter_enabled(true);
  for (const fov of [1.0, 0]) {
    view.fov = fov;
    clock.frame = 0;
    views.update_transforms();
    const state = new Float32Array(32);
    copy(view, state);
    clock.frame = 5;
    views.update_transforms();
    assert.ok(matches(view, state));
  }
  view.custom_projection_enabled = 1;
  const p = mat4.perspective(mat4.create(), 1.0, 1.5, 0.1, 100);
  view.projection_matrix = p;
  views.update_transforms();
  const state = new Float32Array(32);
  copy(view, state);
  p[8] = 0.03;
  view.projection_matrix = p;
  views.update_transforms();
  assert.equal(matches(view, state), false);
});

test("HZB using previous depth selects the previous raster only when the logical camera matches", () => {
  const source = readFileSync(new URL("../../engine/src/renderer/pipelines/culling_pipeline.js", import.meta.url), "utf8");
  const hzb_camera_mode = runInNewContext(source.slice(source.indexOf("function hzb_camera_mode"), source.indexOf("const hzb_image_config")) + "\nhzb_camera_mode;");
  const { SharedViewBuffer: views, clock } = create_jitter_test_views();
  const view = views.add_view_data();
  views.set_temporal_jitter_enabled(true);
  for (const fov of [1, 0]) {
    view.fov = fov;
    clock.frame = 1;
    views.update_transforms();
    clock.frame = 4;
    views.update_transforms();
    assert.equal(hzb_camera_mode(false, true, view), 1);
    assert.equal(hzb_camera_mode(false, false, view), 2);
    assert.equal(hzb_camera_mode(true, false, view), 0);
    view.view_position = [1, 0, 0, 1];
    views.update_transforms();
    assert.equal(hzb_camera_mode(false, true, view), 2);
    view.view_position = [0, 0, 0, 1];
    views.update_transforms();
  }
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

const src_resolve_source = readFileSync(
  new URL("../../assets/engine/shaders/gi/src_resolve.wgsl", import.meta.url),
  "utf8"
);

function create_rtgi() {
  const source = readFileSync(
    new URL("../../engine/src/renderer/global_illumination/rtgi.js", import.meta.url),
    "utf8"
  );
  const RTGI = runInNewContext(
    source.slice(source.indexOf("const INTERVAL_KEY_WORDS")).replace("export class", "class") +
      "\nRTGI;",
    {
      queueMicrotask,
      RTGI_PIXEL_BATCH_SIZE: 262144,
      WorldProbeTraceBatch: class { add_passes() {} },
      SurfaceRadianceCache: class {
        publish_pass = {};
        add_seed_pass(graph) {
          graph.add_pass("surface_cache_seed", 1, {});
        }
      },
      GPUTextureUsage: {},
      GPUBufferUsage: {},
      RenderPassFlags: { Compute: 1 },
      CVarSystem: { get: () => 0 },
      EngineCVars: { Renderer: { DebugDraw: "debug_draw" } },
      DebugDrawType: { RTGI_Probes: -1 },
    }
  );
  return new RTGI();
}

test("SRC clears only the allocated angular slots, including the C0 guided slot", () => {
  const clear_shader = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_clear_active.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    struct SrcStageParams { level: u32, dirs: u32, debug_metric: u32, debug_next: u32 };
    struct SrcCounter { probe_count: u32 };
    const SRC_GUIDED_OFFSET = 160u;
    fn src_max_probes(level: u32) -> u32 { return 5u; }
    ${clear_shader}
  `;
  for (const [level, dirs] of [
    [0, 32],
    [1, 128],
    [2, 512],
    [3, 2048],
  ]) {
    for (const count of [0, 3, 6]) {
      const stage = new Uint32Array([level, dirs, 0, 0]);
      const counter = new Uint32Array([count]);
      const storage = new Uint32Array((level === 0 ? 165 : dirs * 6) * 4).fill(0xdeadbeef);
      const groups =
        level === 0
          ? [Math.max(1, Math.ceil(Math.min(count, 5) / 2)), 2, 1]
          : [Math.max(1, Math.min(count, 5)), 1, 1];
      new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
        level === 0 ? "cs_c0" : "cs",
        level === 0 ? [1, 1, 1] : groups,
        {
          1: { 0: stage, 1: counter, 2: storage },
        }
      );
      for (let slot = 0; slot < storage.length / 4; slot++) {
        const active =
          slot < Math.min(count, 5) * dirs ||
          (level === 0 && slot >= 160 && slot < 160 + Math.min(count, 5));
        for (let lane = 0; lane < 4; lane++)
          assert.equal(storage[slot * 4 + lane], active ? 0 : 0xdeadbeef);
      }
    }
  }
});

test("Packed C0 clear covers partial 64-probe blocks and leaves inactive capacity untouched", () => {
  const shader = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_clear_active.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    struct SrcStageParams { level: u32, dirs: u32, debug_metric: u32, debug_next: u32 };
    struct SrcCounter { probe_count: u32 };
    const SRC_GUIDED_OFFSET = 96u * 32u;
    fn src_max_probes(level: u32) -> u32 { return 96u; }
    ${shader}
  `;
  for (const count of [1, 63, 64, 65, 95, 99]) {
    const active = Math.min(count, 96);
    const storage = new Uint32Array(96 * 33 * 4).fill(0xdeadbeef);
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
      "cs_c0",
      [Math.ceil(active / 64), 1, 1],
      {
        1: { 0: new Uint32Array([0, 32, 0, 0]), 1: new Uint32Array([count]), 2: storage },
      }
    );
    for (let slot = 0; slot < 96 * 33; slot++) {
      const clear = slot < active * 32 || (slot >= 96 * 32 && slot < 96 * 32 + active);
      for (let lane = 0; lane < 4; lane++)
        assert.equal(storage[slot * 4 + lane], clear ? 0 : 0xdeadbeef);
    }
  }
});

test("VBAO workgroup cache covers every clamped reconstruction tap at odd and even sizes", () => {
  for (const [width, height, trace_width, trace_height] of [[853, 480, 427, 240], [17, 15, 9, 8], [1, 1, 1, 1], [17, 15, 17, 15]]) {
    const center = (pixel, size, trace_size) => Math.floor(Math.fround(Math.fround(Math.fround(pixel + 0.5) / size) * trace_size));
    for (let y = 0; y < height; y += 8) {
      for (let x = 0; x < width; x += 8) {
        const x1 = Math.min(x + 7, width - 1), y1 = Math.min(y + 7, height - 1);
        const lo_x = Math.max(0, center(x, width, trace_width) - 1);
        const lo_y = Math.max(0, center(y, height, trace_height) - 1);
        const hi_x = Math.min(trace_width - 1, center(x1, width, trace_width) + 1);
        const hi_y = Math.min(trace_height - 1, center(y1, height, trace_height) + 1);
        assert.ok((hi_x - lo_x + 1) * (hi_y - lo_y + 1) <= 100);
        for (let py = y; py <= y1; py++) for (let px = x; px <= x1; px++) {
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
            const tx = Math.max(0, Math.min(trace_width - 1, center(px, width, trace_width) + dx));
            const ty = Math.max(0, Math.min(trace_height - 1, center(py, height, trace_height) + dy));
            assert.ok(tx >= lo_x && tx <= hi_x && ty >= lo_y && ty <= hi_y);
          }
        }
      }
    }
  }
});

test("RTGI samples ray and probe counters once at their shader offsets", async () => {
  const gi = create_rtgi();
  const layout = new WgslReflect(src_common).structs.find((s) => s.name === "SrcRayRanges");
  assert.equal(gi.ranges_config.size * 4, layout.size);
  const rays = layout.members.find((field) => field.name === "traced_rays");
  const flag = layout.members.find((field) => field.name === "collect_stats");
  const ranges = { size: layout.size };
  gi.frame.ray_ranges = ranges;
  gi.counters = [0, 1, 2, 3];
  const graph = { get_physical_buffer: (buffer) => ({ buffer, write_raw() {} }) };
  const copies = [];
  let clear_size;
  const encoder = {
    clearBuffer(buffer, offset, size) {
      if (buffer === ranges) clear_size = size;
    },
    copyBufferToBuffer(...args) {
      copies.push(args);
    },
  };
  let reads = 0;
  const buffer = new Uint32Array(6);
  const limits = gi.request_stats({ buffer, read: () => reads++ });
  assert.deepEqual(Array.from(limits), [65536, 16384, 4096, 2048]);
  gi.clear_state(graph, null, encoder);
  assert.equal(clear_size, flag.offset);
  gi.capture_stats(graph, null, encoder);
  assert.equal(reads, 0);
  assert.deepEqual(copies, [
    [ranges, rays.offset, buffer, 0, 8],
    ...gi.counters.map((level) => [level, 0, buffer, 8 + level * 4, 4]),
  ]);
  await Promise.resolve();
  assert.equal(reads, 1);
  assert.equal(gi.stats_request, null);
  gi.clear_state(graph, null, encoder);
  assert.equal(clear_size, layout.size);
});

test("RTGI replay matches signed world grids and deposits the original overlapping shells independently", () => {
  const shader = (file) =>
    readFileSync(new URL(`../../assets/engine/shaders/gi/${file}.wgsl`, import.meta.url), "utf8");
  const interval = shader("src_interval");
  const replay = shader("src_replay");
  const code = `
    const INVALID_IDX = 0xffffffffu;
    ${src_common}
    ${surface_cache_source}
    ${interval.slice(0, interval.indexOf("struct SrcHistory"))}
    ${interval.slice(interval.indexOf("fn src_quantize_radiance"), interval.indexOf("fn src_deposit_lod"))}
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    fn src_deposit_lod(grid:vec3<i32>,bin:u32,rgb:vec3<u32>,level:u32,lod:u32,guided:vec3<u32>,history:bool)->u32{
      let base = (lod-5u)*5u;
      result[base] += 1u;
      result[base+1u] = u32(-grid.x);
      result[base+2u] = bin;
      result[base+3u] = level;
      result[base+4u] = rgb.x;
      return 0u;
    }
    ${replay.slice(replay.indexOf("fn src_replay"), replay.indexOf("@compute"))}
    @compute @workgroup_size(1) fn check(){
      let key = SrcProbe(vec3<i32>(-7,0,0),5u);
      let path = 65535u | (2047u << 16u) | (3u << 27u) | (2u << 29u) | 0x80000000u;
      src_replay(SrcObservation(path,0u,0u),key);
      src_replay(SrcObservation(path,surface_cache_encode(vec3<f32>(0.0)),0u),key);
    }`;
  const result = new Uint32Array(10);
  new WgslExec(new WgslParser().parse(code)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [1, 7, 2047, 3, 0, 1, 4, 2047, 2, 0]);
});

test("RTGI rotates three independent world-space streams and discards expired observations", () => {
  const gi = create_rtgi();
  const ages = new Map();
  const bindings = new Map();
  const replayed = [];
  const order = [];
  let frame = 0;
  const graph = {
    create_buffer: (config) => config.name,
    create_image: (config) => config.name,
    add_pass(name, flags, pass) {
      order.push(name);
      if (name.endsWith("_replay")) replayed.push(ages.get(pass.inputs[7]));
      if (name === "rtgi_src_deposit") {
        const key = pass.bind_group_cache_key;
        if (!bindings.has(key)) bindings.set(key, pass.inputs[12]);
        assert.equal(bindings.get(key), pass.outputs[5]);
        ages.set(bindings.get(key), frame);
      }
    },
  };
  for (; frame < 12; frame++) {
    gi.output_config.force = frame === 8;
    replayed.length = 0;
    order.length = 0;
    gi.bind_interval_history(graph, 13 * 11);
    gi.add_deposit_merge_and_shade(graph, {
      world_parent_budgets: [0, 1, 2],
      world_dispatches: [0, 1, 2, 3],
      world_packets: [0, 1, 2, 3],
      native_counters: [0, 1, 2, 3],
      source_geometry: {
        visibility_entity_image: "entity",
        visibility_surface_image: "surface",
        meshlet_buffer: "meshlets",
        meshlet_vertex_buffer: "meshlet_vertices",
        meshlet_triangle_buffer: "meshlet_triangles",
      },
    });
    assert.ok(order.indexOf("surface_cache_seed") > order.indexOf("rtgi_src_shade"));
    const start = Math.max(frame >= 8 ? 8 : 0, frame - 3);
    assert.deepEqual(
      replayed.sort((a, b) => a - b),
      Array.from({ length: frame - start }, (_, i) => start + i)
    );
  }
  assert.equal(bindings.size, 3);
  gi.set_accumulation("off");
  gi.bind_interval_history(graph, 13 * 11);
  assert.equal(gi.interval_count, 0);
});

test("RTGI cached resolve bindings alternate read and write buffers every frame", () => {
  const gi = create_rtgi();
  gi.raw_config.width = 13;
  gi.raw_config.height = 11;
  const groups = new Map();
  let last_write;
  const graph = {
    create_buffer: (config) => config.name,
    add_pass(name, flags, pass) {
      assert.equal(name, "rtgi_src_resolve");
      const key = pass.bind_group_cache_key ?? name;
      if (!groups.has(key)) groups.set(key, pass.inputs.slice(6, 8));
      const [read, write] = groups.get(key);
      assert.notEqual(read, write);
      if (last_write) assert.equal(read, last_write);
      assert.equal(write, pass.outputs[0]);
      last_write = write;
    },
  };
  for (let frame = 0; frame < 12; ++frame) gi.add_resolve_passes(graph, {});
  assert.equal(groups.size, 2);
});

test("RTGI reprojects exactly three independent ages and never queues its temporal average", () => {
  const source = `
    const INVALID_IDX = 0xffffffffu;
    ${surface_cache_source}
    @group(0) @binding(0) var<storage, read_write> next_history: array<u32>;
    @group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>>;
    ${src_resolve_source.slice(src_resolve_source.indexOf("const SRC_MIN_HISTORY_WEIGHT"), src_resolve_source.indexOf("@compute"))}
    @compute @workgroup_size(1) fn check_window() {
      var samples: array<vec4<f32>, 3>;
      let black = vec4<f32>(0.0,0.0,0.0,1.0);
      let unit = vec4<f32>(1.0);
      result[0] = src_window(black,samples,0u);
      samples[0] = unit * 0.124;
      result[1] = src_window(unit,samples,3u);
      samples[0] = unit * 0.125;
      samples[1] = vec4<f32>(2.0,2.0,2.0,1.0);
      samples[2] = vec4<f32>(3.0,3.0,3.0,1.0);
      result[2] = src_window(black,samples,6u);
      result[3] = vec4<f32>(surface_cache_decode(next_history[6]).x, surface_cache_decode(next_history[7]).x, surface_cache_decode(next_history[8]).x, 0.0);
      samples[1] = unit;
      samples[2] = unit;
      let neon = vec4<f32>(0.0,100.0,0.0,1.0);
      result[4] = src_window(neon,samples,9u);
      samples[0] = neon;
      result[5] = src_window(neon,samples,12u);
      result[6] = src_window(vec4<f32>(0.0),samples,15u);
      samples[0] = black;
      samples[1] = black;
      samples[2] = black;
      result[7] = src_window(neon,samples,18u);
    }
  `;
  const next = new Uint32Array(21);
  const result = new Float32Array(32);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_window", 1, {
    0: { 0: next, 1: result },
  });
  assert.deepEqual([...result.slice(0, 12)], [0, 0, 0, 1, 1, 1, 1, 1, 1.5, 1.5, 1.5, 4]);
  assert.notEqual(next[0], 0);
  assert.equal(next[4], 0);
  assert.equal(result[12], 0);
  assert.ok(Math.abs(result[13] - 1) < 0.01 && Math.abs(result[14] - 2) < 0.02);
  assert.ok(result[17] < 2 && result[17] > 1);
  assert.equal(result[21], 50.5);
  assert.equal(next[15], 0);
  assert.equal(result[27], 3);
  assert.ok(Math.abs(result[29] - 0.015 / 4) < 1e-6);
});

test("RTGI preserves constant radiance and ignores zero-count directions even with a bright parent", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check(){
      let light = vec3<u32>(1024u, 2048u, 102400u);
      for(var i=0u; i<6u;i++) {
        let count = 1u << i;
        let passes = count / 2u;
        let raw = vec4<u32>(light * (count-passes), count + (passes << 16u));
        result[i] = src_merge_interval(raw, vec4<f32>(0.25, 0.5, 25.0, 0.25));
      }
      let parent = vec4<f32>(0.25, 0.5, 25.0, 0.25);
      result[6] = src_merge_interval(vec4<u32>(0u), parent);
      result[8] = src_merge_interval(vec4<u32>(0u), vec4<f32>(0.0));
      result[9] = src_merge_interval(vec4<u32>(0u,0u,0u,65537u), parent);
      result[7] = src_merge_interval(vec4<u32>(0u,0u,0u,1u),vec4<f32>(0.0));
    }`;
  const result = new Float32Array(40);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  for (let i = 0; i < 6; i++) assert.deepEqual([...result.slice(i * 4, i * 4 + 4)], [1, 2, 100, 1]);
  assert.deepEqual([...result.slice(24, 28)], [0, 0, 0, 0]);
  assert.deepEqual([...result.slice(28)], [0, 0, 0, 1, 0, 0, 0, 0, 1, 2, 100, 1]);
});

test("RTGI upper cascades propagate measured opaque mass even with missing continuation", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check_partial(){
      let empty = vec4<f32>(0.0);
      let black = src_merge_interval(vec4<u32>(0u, 0u, 0u, 4u | (2u << 16u)), empty);
      let emissive = src_merge_interval(vec4<u32>(2048u, 0u, 0u, 4u | (2u << 16u)), empty);
      let unresolved = src_merge_interval(vec4<u32>(0u, 0u, 0u, 4u | (4u << 16u)), empty);
      result[0] = black;
      result[1] = emissive;
      result[2] = unresolved;
      let parent = src_reduce_cone(black + emissive + unresolved + empty);
      result[3] = parent;
      result[4] = src_merge_interval(vec4<u32>(0u, 0u, 0u, 65537u), parent);
    }`;
  const result = new Float32Array(20);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_partial", 1, {
    0: { 0: result },
  });
  assert.deepEqual(
    [...result],
    [0, 0, 0, 0.5, 0.5, 0, 0, 0.5, 0, 0, 0, 0, 0.125, 0, 0, 0.25, 0.5, 0, 0, 1]
  );
  const merge = readFileSync("assets/engine/shaders/gi/src_merge.wgsl", "utf8");
  const mergeC0 = readFileSync("assets/engine/shaders/gi/src_merge_c0.wgsl", "utf8");
  assert.match(merge, /src_merge_interval\(raw, upper\)/);
  assert.match(mergeC0, /src_merge_interval\(raw, upper\)/);
});

test("RTGI same-plane coarse reconstruction fills only unresolved cone mass", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check_coarse() {
      let empty = vec4<f32>(0.0);
      let parent = vec4<f32>(2.0, 1.0, 0.5, 1.0);
      let black = src_merge_interval(vec4<u32>(0u, 0u, 0u, 1u), empty);
      result[0] = src_reconstruct_c0(black, parent);
      let partial = src_merge_interval(vec4<u32>(1024u, 2048u, 4096u, 4u | (2u << 16u)), empty);
      result[1] = partial;
      result[2] = src_reconstruct_c0(partial, vec4<f32>(0.2, 0.4, 0.8, 0.4));
      result[3] = src_reconstruct_c0(partial, empty);
      result[4] = src_reconstruct_c0(empty, empty);
      result[5] = src_reconstruct_c0(empty, vec4<f32>(0.0, 0.0, 0.0, 1.0));
      result[6] = src_reconstruct_c0(vec4<f32>(1.0, 2.0, 3.0, 1.0), parent);
      result[7] = src_merge_interval(vec4<u32>(0u, 0u, 0u, 4u | (4u << 16u)), empty);
      let blocked = src_merge_interval(vec4<u32>(0u, 0u, 0u, 0x00010004u), empty);
      result[8] = src_reconstruct_c0(blocked, vec4<f32>(1.0));
      let emissive = src_merge_interval(vec4<u32>(3072u, 3072u, 3072u, 0x00010004u), empty);
      result[9] = src_reconstruct_c0(emissive, vec4<f32>(0.0,0.0,0.0,1.0));
    }`;
  const result = new Float32Array(40);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check_coarse", 1, {
    0: { 0: result },
  });
  const near = (actual, expected) =>
    expected.forEach((value, i) => assert.ok(Math.abs(actual[i] - value) < 1e-5));
  near(result.subarray(0, 4), [0, 0, 0, 1]);
  near(result.subarray(4, 8), [0.25, 0.5, 1, 0.5]);
  near(result.subarray(8, 12), [0.5, 1, 2, 0.66]);
  near(result.subarray(12, 16), [0.5, 1, 2, 0.5]);
  near(result.subarray(16, 20), [0, 0, 0, 0]);
  near(result.subarray(20, 24), [0, 0, 0, 0.8]);
  near(result.subarray(24, 28), [1, 2, 3, 1]);
  near(result.subarray(28, 32), [0, 0, 0, 0]);
  near(result.subarray(32, 36), [0.2/0.95, 0.2/0.95, 0.2/0.95, 0.95]);
  near(result.subarray(36, 40), [0.75/0.95, 0.75/0.95, 0.75/0.95, 0.95]);
});

test("RTGI atlas preserves cosine support through interpolation including opaque black", () => {
  const merge = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_resolve_c0_atlas.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${merge}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
        let a = src_atlas_integral(vec3<f32>(2.0), 1.0, vec3<f32>(1.0));
        let b = src_atlas_integral(vec3<f32>(14.0), 7.0, vec3<f32>(1.0));
        result[0] = a + b;
        result[1] = a + src_atlas_integral(vec3<f32>(0.0), 7.0, vec3<f32>(0.0));
        result[2] = src_atlas_integral(vec3<f32>(0.0), 0.0, vec3<f32>(1.0));
    }
  `;
  const result = new Float32Array(12);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [3, 3, 3, 1, 0.375, 0.375, 0.375, 1, 0, 0, 0, 0]);
});

test("RTGI planar reconstruction preserves constants and joins across cell faces", () => {
  const shade = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_shade.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${shade}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
      let w = src_plane_weights(f32(id.x) * 0.5);
      result[id.x] = vec4<f32>(w, w.x + w.y + w.z);
    }
  `;
  const result = new Float32Array(12);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 3, { 0: { 0: result } });
  assert.deepEqual([...result], [0.5, 0.5, 0, 1, 0.125, 0.75, 0.125, 1, 0, 0.5, 0.5, 1]);
});

test("RTGI shell overlap distinguishes sparse bright probes, measured black and missing data", () => {
  const shade = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_shade.wgsl", import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
  const source = `
    ${shade}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
        let bright = vec4<f32>(8.0, 4.0, 2.0, 0.125);
        let black = vec4<f32>(0.0, 0.0, 0.0, 0.875);
        result[0] = src_blend_lod(black, bright, 0.5);
        result[1] = src_blend_lod(vec4<f32>(0.0), bright, 0.25);
        result[2] = src_blend_lod(black, vec4<f32>(0.0), 0.75);
    }
  `;
  const result = new Float32Array(12);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [1, 0.5, 0.25, 0.5, 8, 4, 2, 0.125, 0, 0, 0, 0.875]);
});

test("RTGI octahedral atlas gutters mirror the same edge without cross-seam light", () => {
  const merge = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_resolve_c0_atlas.wgsl", import.meta.url),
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

test("RTGI equal-area centers round trip and all 2048 Morton bins inherit the right C0 cone", () => {
  const source = `
    const PI = 3.14159265;
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>){
      let uv = (vec2<f32>(id.xy)+0.5)/vec2<f32>(64.0,32.0);
      let d = src_dir_index(src_encode_sphere(src_decode_sphere(uv)),3u);
      let p = src_dir_index(uv,0u);
      let valid = (d >> 6u) == p && src_dir_index(src_c0_uv(p),0u) == p;
      result[id.y*64u+id.x] = select(2048u,d,valid);
    }`;
  const result = new Uint32Array(2048);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", [64, 32, 1], {
    0: { 0: result },
  });
  assert.equal(new Set(result).size, 2048);
  assert.ok(Math.max(...result) < 2048);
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

test("RTGI visits each pixel exactly once per frame at odd resolutions", () => {
  const source = `
    fn hash(x: u32) -> u32 { return x; }
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> visits: array<u32>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        let pixel = src_ray_pixel(id.x, 7u);
        if pixel.x < 7 && pixel.y < 5 {
            let index = pixel.y * 7 + pixel.x;
            visits[index] = visits[index] + 1u;
        }
    }
  `;
  const visits = new Uint32Array(35);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 35, {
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
  const start = shader.search(/    for\s*\(var probe\s*=/);
  assert.ok(start >= 0, "probe insertion loop must exist");
  const end = shader.indexOf("\n}\n", start);
  assert.ok(end > start, "probe insertion loop must terminate");
  let body = shader.slice(start, end);
  const a = body.indexOf("if res.exchanged {");
  assert.ok(a >= 0, "weak CAS result branch must exist");
  let cursor = body.indexOf("{", a) + 1,
    depth = 1;
  while (depth) {
    assert.ok(cursor < body.length, "weak CAS branch must terminate");
    if (body[cursor] === "{") depth++;
    if (body[cursor] === "}") depth--;
    cursor++;
  }
  body = body.slice(0, a) + "if res.exchanged { publish(slot); return; }" + body.slice(cursor);
  body = body
    .replace("return INVALID_IDX;", "return;")
    .replace(/return SrcParentReservation\([^;]+\);/g, "return;")
    .replace(/let slot\s*=.*?;/, "let slot = probe;")
    .replace(/atomicCompareExchangeWeak\(&hashmaps\[slot\]\.tag,\s*0u,\s*kh.y\)/g, "cas(slot,kh.y)")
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
    new URL(`../../assets/engine/shaders/gi/${n === "src_init_c0" ? "src_insert_c0" : "src_insert_parent"}.wgsl`, import.meta.url),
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

test("RTGI classifies at full precision before the half-float round trip", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
      let lod = id.x;
      let t = src_interval_limit(lod);
      for (var i = 0u; i < 3u; i++) {
        let boundary = t * exp2(f32(i * 2u));
        let bits = bitcast<u32>(boundary);
        for (var j = 0u; j < 3u; j++) {
          let x = bitcast<f32>(bits + j - 1u);
          let rank = src_distance_rank(x);
          result[lod * 9u + i * 3u + j] = src_rank_terminal(rank, lod);
        }
      }
    }`;
  const result = new Uint32Array(16 * 9);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 16, {
    0: { 0: result },
  });
  for (let lod = 0; lod < 16; lod++) {
    assert.deepEqual([...result.slice(lod * 9, lod * 9 + 9)], [0, 0, 1, 1, 1, 2, 2, 2, 3]);
  }
});

test("RTGI retains cone coverage instead of assigning one valid child full confidence", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      result[0] = src_reduce_cone(vec4<f32>(8.0,4.0,2.0,1.0));
      result[1] = src_reduce_cone(vec4<f32>(0.0,0.0,0.0,4.0));
      result[2] = src_reduce_cone(vec4<f32>(0.0));
      result[3] = result[0] + result[1];
    }`;
  const result = new Float32Array(16);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [2, 1, 0.5, 0.25, 0, 0, 0, 1, 0, 0, 0, 0, 2, 1, 0.5, 1.25]);
  assert.equal(result[12] / result[15], 1.6);
});

test("RTGI canonical line sampler covers both sides of the world azimuth after hemisphere folding", () => {
  const source = `
    const PI = 3.14159265;
    ${src_common.replace("u32(frame_info.frame_index)", "0u")}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
      let n = vec3<f32>(0.0,1.0,0.0);
      let direction = src_primary_direction(id.x, n);
      result[id.x] = select(0xffffffffu, src_dir_index(src_encode_sphere(direction),1u), dot(direction,n) >= 0.0);
    }`;
  const result = new Uint32Array(128);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 128, {
    0: { 0: result },
  });
  assert.ok([...result].every((i) => i < 128));
  assert.ok(
    new Set(result).size >= 50,
    "canonical line sampling should cover most of an equal-area hemisphere"
  );
});

test("path tracer multi-sample parameters remain distinct through one GPU submission", () => {
  const source = readFileSync(
    new URL("../../engine/src/renderer/raytracing/path_tracer.js", import.meta.url),
    "utf8"
  );
  const named = (name) => ({ config: { name } });
  const PathTracer = runInNewContext(
    source.slice(source.indexOf("const material_offsets_name")).replace("export class", "class") +
      "\nPathTracer;",
    {
      Name: { from: (x) => x },
      RayTracer: class {
        setup() {
          this.output_texture = "output";
        }
      },
      SharedFrameInfoBuffer: { get_view_index: () => 0 },
      SharedViewBuffer: { was_moved: () => true },
      SharedEnvironmentData: {
        get_skydome_data: () => named("sky"),
        get_skybox: () => named("skybox"),
      },
      MaterialAllocationTable: {
        params_buffer: named("materials"),
        palette_buffer: named("palette"),
      },
      EntityManager: { get_fragment_gpu_buffer: () => ({ buffer: named("offsets") }) },
      StaticMeshFragment: {},
      Texture: { default_array: () => named("default") },
      ResourceCache: { get: () => ({ fetch: () => null }) },
      CacheTypes: { IMAGE: 0 },
      RenderPassFlags: { GraphLocal: 1, Compute: 2 },
      GPUBufferUsage: { UNIFORM: 1, STORAGE: 2, COPY_DST: 4 },
    }
  );
  const tracer = new PathTracer();
  const passes = [],
    buffers = new Map();
  const graph = {
    create_buffer: (config) => {
      const id = config.name;
      buffers.set(id, { write_raw: (values) => (buffers.get(id).values = Array.from(values)) });
      return id;
    },
    register_buffer: (x) => x,
    register_image: (x) => x,
    add_pass: (name, flags, config, execute) => passes.push({ name, flags, config, execute }),
    get_physical_buffer: (id) => buffers.get(id),
  };
  tracer.add_passes(graph, 8, 8, 2, 1, 4, true);
  // Simulate queue.writeBuffer calls before submission; all dispatches read after the writes.
  for (const pass of passes.filter((p) => p.name.startsWith("path_trace_params_")))
    pass.execute(graph, {});
  const init = passes.filter((p) => p.name.startsWith("path_trace_init_"));
  assert.equal(new Set(init.map((p) => p.config.inputs[0])).size, 4);
  assert.deepEqual(
    init.map((p) => buffers.get(p.config.inputs[0]).values[6]),
    [0, 1, 2, 3]
  );
  assert.ok(init.every((p) => buffers.get(p.config.inputs[0]).values[1] === 1));
  assert.equal(
    passes.find((p) => p.name === "path_trace_output").config.inputs[0],
    init.at(-1).config.inputs[0]
  );
});

test("sky gain scales only the diffuse share of a mixed BSDF", () => {
  const sky = readFileSync(
    new URL("../../assets/engine/shaders/sky_common.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    const SKY_DIFFUSE_INTENSITY: f32 = 1.5;
    ${sky.match(/fn diffuse_sky_gain[^}]+}/)[0]}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      let diffuse = vec3<f32>(1.0, 0.0, 0.25);
      let response = diffuse + vec3<f32>(0.0, 0.5, 0.75);
      let gain = diffuse_sky_gain(diffuse, response);
      result[0] = vec4<f32>(response * (1.0 + gain), 0.0);
      result[1] = vec4<f32>(diffuse_sky_gain(vec3<f32>(0.0), vec3<f32>(0.0)), 0.0);
    }`;
  const result = new Float32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [1.5, 0.5, 1.125, 0, 0, 0, 0, 0]);
});

test("terminal BSDF rays resolve sky only on escape, after the last shadow query", () => {
  const hit = readFileSync(
    new URL("../../assets/engine/shaders/raytracing/path_trace_hit.wgsl", import.meta.url),
    "utf8"
  );
  const shade = readFileSync(
    new URL("../../assets/engine/shaders/raytracing/path_trace_shade.wgsl", import.meta.url),
    "utf8"
  );
  const start = hit.indexOf("if path_state[pixel_index].state_u32.x > pt_params.max_bounces");
  assert.ok(start > hit.indexOf("let has_hit = trace_ray_any"));
  const terminal = hit.slice(start, hit.indexOf("let hit_result = trace_ray_closest"));
  const source = `
    struct Path { state_u32: vec4<u32> };
    struct Params { max_bounces: u32 };
    @group(0) @binding(0) var<storage, read_write> path_state: array<Path>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
      let pixel_index = id.x;
      let pt_params = Params(2u);
      let blocked = id.x == 2u;
      ${terminal.replace("trace_ray_any(&ray)", "blocked")}
      path_state[pixel_index].state_u32.y = 2u;
    }
  `;
  const result = new Uint32Array([2, 1, 0, 0, 3, 1, 0, 0, 3, 1, 0, 0]);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 3, { 0: { 0: result } });
  assert.deepEqual([result[1], result[5], result[9]], [2, 1, 0]);
  assert.match(shade, /state_u32.x = current_bounce \+ 1u/);
  assert.match(shade, /sky_radiance \* path_state\[pixel_index\].path_weight.xyz/);
});

test("path tracer preserves traversal barycentrics at an asymmetric triangle hit", () => {
  const hit = readFileSync(
    new URL("../../assets/engine/shaders/raytracing/path_trace_hit.wgsl", import.meta.url),
    "utf8"
  );
  const fragment = hit.slice(
    hit.indexOf("let u_bc = hit_result.barycentrics.x;"),
    hit.indexOf("// Interpolate and transform normals")
  );
  const source = `
    struct Hit { barycentrics:vec2<f32> };
    struct Vertex { uv:vec2<f32> };
    @group(0) @binding(0) var<storage,read_write> result:array<vec2<f32>>;
    @compute @workgroup_size(1) fn cs() {
      let hit_result=Hit(vec2<f32>(0.2,0.7));
      let vertex0=Vertex(vec2<f32>(0.0,0.0));
      let vertex1=Vertex(vec2<f32>(1.0,0.0));
      let vertex2=Vertex(vec2<f32>(0.0,1.0));
      ${fragment}
      result[0]=uv_hit;
    }`;
  const result = new Float32Array(2);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.ok(Math.abs(result[0] - 0.2) < 1e-6 && Math.abs(result[1] - 0.7) < 1e-6);
});

test("RTGI spherical emitter proposals preserve projected energy and horizon support", () => {
  const prepare = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_emissive_prepare.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    fn safe_normalize(v: vec3<f32>) -> vec3<f32> { return v / max(length(v), 1e-12); }
    ${prepare.slice(prepare.indexOf("struct EmitterTriangle"), prepare.indexOf("// Compute the spherical excess"))}
    ${prepare.slice(prepare.indexOf("struct SphericalEmitterSampler"), prepare.indexOf("fn rtgi_near_emitter"))}
    ${prepare.slice(prepare.indexOf("fn rtgi_projected_solid_angle"), prepare.indexOf("// Spend a second visibility ray"))}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let normal = vec3<f32>(0.0, 1.0, 0.0);
      let triangles = array<EmitterTriangle, 4>(
        EmitterTriangle(vec3<f32>(-1.0,1.0,-1.0), vec3<f32>(1.0,1.0,-1.0), vec3<f32>(0.0,1.0,1.0), 1.2309594),
        EmitterTriangle(vec3<f32>(-0.1,0.1,-0.1), vec3<f32>(1.0,0.1,-0.1), vec3<f32>(-0.1,0.1,1.0), 3.4342278),
        EmitterTriangle(vec3<f32>(-1.0,-0.4,1.0), vec3<f32>(1.0,0.3,1.0), vec3<f32>(0.0,-0.2,2.0), 0.0404498),
        EmitterTriangle(vec3<f32>(-1.0,-0.4,1.0), vec3<f32>(1.0,-1.0,1.0), vec3<f32>(0.0,-0.2,2.0), 0.3719298)
      );
      for (var k = 0u; k < 4u; k++) {
        let triangle = triangles[k];
        let angular = rtgi_prepare_spherical_sampler(triangle);
        result[k * 3u] = rtgi_projected_solid_angle(triangle, normal);
        var sum = 0.0;
        var invalid = 0.0;
        for (var x = 0u; x < 16u; x++) {
          for (var y = 0u; y < 16u; y++) {
            let u = (vec2<f32>(f32(x), f32(y)) + 0.5) / 16.0;
            let bary = rtgi_spherical_bary(triangle, angular, u);
            let direction = safe_normalize(triangle.v0 + bary.x * (triangle.v1 - triangle.v0) + bary.y * (triangle.v2 - triangle.v0));
            sum += max(dot(normal, direction), 0.0);
            if any(bary < vec2<f32>(0.0)) || bary.x + bary.y > 1.00001 { invalid += 1.0; }
          }
        }
        result[k * 3u + 1u] = sum * triangle.solid_angle / 256.0;
        result[k * 3u + 2u] = invalid;
      }
    }
  `;
  const result = new Float32Array(12);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, {
    0: { 0: result },
  });
  const expected = [1.0764848, 2.3150161, 0.000866795, 0];
  for (let k = 0; k < 4; k++) {
    assert.ok(Math.abs(result[k * 3] - expected[k]) < 0.00001);
    assert.ok(Math.abs(result[k * 3 + 1] - expected[k]) < 0.012);
    assert.equal(result[k * 3 + 2], 0);
  }
  assert.ok(result[6] > 0, "part of a triangle with a below-horizon centroid remains visible");
});

test("hybrid path tracing offsets primary rays beyond visibility mesh error", () => {
  const init = readFileSync(
    new URL("../../assets/engine/shaders/raytracing/path_trace_init.wgsl", import.meta.url),
    "utf8"
  );
  const shade = readFileSync(
    new URL(
      "../../assets/engine/shaders/raytracing/path_trace_gbuffer_shade.wgsl",
      import.meta.url
    ),
    "utf8"
  );
  const start = init.indexOf("fn pt_gbuffer_spawn_bias");
  const end = init.indexOf(
    "// =============================================================================",
    start
  );
  const source = `
    ${init.slice(start, end)}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check() {
      result[0] = pt_gbuffer_spawn_bias(vec3<f32>(0.0),vec3<f32>(0,1,0),0.0,0.0);
      result[1] = pt_gbuffer_spawn_bias(vec3<f32>(0.0),vec3<f32>(0,1,0),-2.0,0.08);
      result[2] = pt_gbuffer_spawn_bias(vec3<f32>(0,100000,0),vec3<f32>(0,1,0),0.0,0.0);
      result[3] = pt_gbuffer_spawn_bias(vec3<f32>(0.0),vec3<f32>(0,1,0),0.0,-0.5);
    }`;
  const result = new Float32Array(4);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.ok(Math.abs(result[0] - 0.001) < 1e-6);
  assert.ok(Math.abs(result[1] - (0.081 + 2 / 2048)) < 1e-6);
  assert.ok(Math.abs(result[2] - (100000 * 4) / 8388608) < 1e-6);
  assert.equal(result[0], result[3]);
  assert.match(init, /shadow_origin = vec4<f32>\(spawn_normal, spawn_bias\)/);
  assert.match(shade, /origin_tmin = vec4<f32>\(spawn_origin, 0.0001\)/);
  assert.match(shade, /shadow_origin = vec4<f32>\(spawn_origin, 0.0001\)/);
  assert.match(shade, /dot\(spawn_normal, next_dir\) > 0.0/);
});

test("RTGI probe position uses only a reliable physical receiver plane", () => {
  const receiver_source = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_receiver.wgsl", import.meta.url),
    "utf8"
  );
  const helper = receiver_source.slice(
    receiver_source.indexOf("fn src_probe_position"),
    receiver_source.indexOf("// Probe identity")
  );
  const source = `
    struct SrcReceiver { normal: vec3<f32>, planar: bool }
    struct SrcLod { base: u32, blend: f32 }
    struct TestView { projection_jitter: vec4<f32> }
    struct TestFrame { view_index: u32 }
    var<private> view_buffer: array<TestView,1>;
    var<private> frame_info: TestFrame;
    fn src_select_lod(p:vec3<f32>,n:vec3<f32>,h:u32,c:bool)->SrcLod { return SrcLod(0u,0.0); }
    fn src_spacing(level:u32,lod:u32)->f32 { return 1.0; }
    fn src_unjittered_position(p:vec2<i32>,size:vec2<u32>,pos:vec3<f32>,n:vec3<f32>,spacing:f32)->vec3<f32> { return pos+n*0.25; }
    ${helper}
    @group(0) @binding(0) var<storage,read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      view_buffer[0].projection_jitter=vec4<f32>(0.1,0.0,0.0,0.0);
      let pos=vec3<f32>(2,3,4);
      result[0]=vec4<f32>(src_probe_position(vec2<i32>(0),vec2<u32>(8),pos,SrcReceiver(vec3<f32>(1,0,0),false)),1);
      result[1]=vec4<f32>(src_probe_position(vec2<i32>(0),vec2<u32>(8),pos,SrcReceiver(vec3<f32>(0,1,0),true)),1);
    }`;
  const result = new Float32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [2, 3, 4, 1, 2, 3.25, 4, 1]);
  for (const name of [
    "src_init_c0",
    "src_deposit",
    "src_shade",
    "src_debug",
    "surface_cache_prepare",
  ]) {
    const shader = readFileSync(
      new URL(`../../assets/engine/shaders/gi/${name}.wgsl`, import.meta.url),
      "utf8"
    );
    assert.match(shader, /src_probe_position\([^;]*, receiver\)/);
  }
});

test("RTGI local emitter control variate preserves signed visibility and material residuals", () => {
  const helpers = readFileSync(
    new URL("../../assets/engine/shaders/gi/surface_cache_common.wgsl", import.meta.url),
    "utf8"
  );
  const functions = helpers.slice(
    helpers.indexOf("fn rtgi_local_unoccluded"),
    helpers.indexOf("// Reach the first estimate")
  );
  const source = `
    const PI=3.141592653589793;
    ${functions}
    @group(0) @binding(0) var<storage,read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      let proxy=vec3<f32>(100.0,20.0,0.0);
      let base=rtgi_local_unoccluded(proxy,PI*0.4,1.0,1.0);
      result[0]=vec4<f32>(base+rtgi_local_visible_residual(proxy*0.4,proxy,0.4,1.0),1.0);
      result[1]=vec4<f32>(base-rtgi_local_blocked(proxy,0.4,1.0),1.0);
      result[2]=vec4<f32>(base+rtgi_local_visible_residual(vec3<f32>(32.0,4.0,0.0),proxy,0.4,1.0),1.0);
      result[3]=vec4<f32>(src_decode_signed_radiance(src_encode_signed_radiance(vec3<f32>(-8.0,4.0,-2.0))),1.0);
    }`;
  const result = new Float32Array(16);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  for (let i = 0; i < 12; i++)
    assert.ok(Math.abs(result[i] - [40, 8, 0, 1, 0, 0, 0, 1, 32, 4, 0, 1][i]) < 1e-4);
  assert.ok(
    Math.abs(result[12] + 8) < 0.15 &&
      Math.abs(result[13] - 4) < 0.15 &&
      Math.abs(result[14] + 2) < 0.15,
    JSON.stringify([...result])
  );
});

test("RTGI probe addresses are invariant to shading-normal details on a known plane", () => {
  const receiver_source = readFileSync(
    new URL("../../assets/engine/shaders/gi/src_receiver.wgsl", import.meta.url),
    "utf8"
  );
  const address = receiver_source.slice(receiver_source.indexOf("fn src_address_normal"));
  const source = `
    ${src_common}
    ${address}
    @group(0) @binding(0) var<storage, read_write> result: array<u32>;
    @compute @workgroup_size(1) fn check() {
      let position=vec3<f32>(-7.425,2.45898,2.097);
      let flat=vec3<f32>(0,1,0);
      let bump=normalize(vec3<f32>(0.15,0.97,-0.08));
      result[0]=src_leaf_key(3u,src_address_normal(flat,flat,true),position);
      result[1]=src_leaf_key(3u,src_address_normal(bump,flat,true),position);
      result[2]=src_leaf_key(3u,src_address_normal(bump,flat,false),position);
      result[3]=src_leaf_key(3u,src_address_normal(bump,normalize(vec3<f32>(0.1,1,0)),true),position);
      result[4]=src_leaf_key(3u,src_address_normal(-flat,-flat,true),position);
    }`;
  const result = new Uint32Array(5);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.equal(result[0], result[1]);
  assert.notEqual(result[0], result[2]);
  assert.equal(result[2], 3);
  assert.equal(result[3], 3);
  assert.notEqual(result[0], result[4]);
});

test("RTGI planar phase addresses stay identical across nested camera shells", () => {
  const source = `
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<i32>>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
      let lod = id.x;
      let pos = vec3<f32>(-7.425,2.45898,2.097);
      let key = src_leaf_key(lod,vec3<f32>(0,1,0),pos);
      let grids = array<vec3<i32>,6>(vec3<i32>(-99,33,27),vec3<i32>(-50,16,13),vec3<i32>(-25,8,6),vec3<i32>(-13,4,3),vec3<i32>(-7,2,1),vec3<i32>(-4,1,0));
      let grid = grids[lod];
      let level = src_plane_phase_level(key);
      result[lod] = vec4<i32>(src_phase_grid(grid,level), i32((key & ~15u) | (lod + level)));
      result[6u+lod] = vec4<i32>(i32(src_plane_phase_level(lod)),0,0,0);
    }`;
  const result = new Int32Array(48);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 6, { 0: { 0: result } });
  for (const start of [0, 3]) {
    for (let i = start + 1; i < start + 3; i++) {
      assert.deepEqual([...result.slice(i * 4, i * 4 + 4)], [...result.slice(start * 4, start * 4 + 4)]);
    }
  }
  assert.notDeepEqual([...result.slice(0, 4)], [...result.slice(12, 16)]);
  assert.deepEqual([...result.slice(24)], new Array(24).fill(0));
});

test("RTGI emissive cells with structured signed-coordinate aliases get different keys", () => {
  const shader_dir = new URL("../../assets/engine/shaders/", import.meta.url);
  const emissive = readFileSync(new URL("gi/rtgi_emissive_common.wgsl", shader_dir), "utf8");
  // Execute the production expressions using exact integer multiplication.
  // The CPU WGSL interpreter rounds large u32 products through JS doubles.
  const hash = (x) => {
    x ^= x >>> 16;
    x = Math.imul(x, 0x85ebca6b);
    x ^= x >>> 13;
    x = Math.imul(x, 0xc2b2ae35);
    return (x ^ (x >>> 16)) >>> 0;
  };
  const key_body = emissive
    .slice(emissive.indexOf("fn rtgi_emitter_key("), emissive.indexOf("fn rtgi_emitter_exact_tag("))
    .replace(/^fn rtgi_emitter_key[^\{]+/, "function key(cell, width)")
    .replace("bitcast<vec3<u32>>(cell)", "cell")
    .replace(/(0x[0-9a-f]+|\d+)u\b/g, "$1");
  const key = runInNewContext(
    `(function(hash,select,RTGI_LARGE_EMITTER_CELL_SIZE){${key_body};return key;})`
  )(hash, (a, b, c) => (c ? b : a), 32);
  const cells = [
    [0, 0, -1],
    [-2, 0, 1],
    [0, 0, -2],
    [-4, 0, 2],
    [0, 0, 0],
  ].map(([x, y, z]) => ({ x, y, z }));
  const old_bucket = ({ x, y, z }) =>
    hash(x ^ Math.imul(y, 0x9e3779b9) ^ Math.imul(z, 0x85ebca6b)) % 4096;
  assert.equal(old_bucket(cells[0]), old_bucket(cells[1]));
  assert.equal(old_bucket(cells[2]), old_bucket(cells[3]));
  const keys = cells.map((cell) => key(cell, 6) >>> 0);
  assert.equal(new Set(keys).size, 5);
  assert.ok(keys.every((k) => k !== 0));
  assert.notEqual(keys[4], key(cells[4], 32) >>> 0);
  const prepare = readFileSync(new URL("gi/rtgi_emissive_prepare.wgsl", shader_dir), "utf8");
  assert.match(prepare, /rtgi_emitter_home\(key\)/);
  assert.match(
    prepare,
    /rtgi_emitter_same_cell\(first.position_radius.xyz,\s*first.normal_area.w,\s*cell,\s*width\)/
  );
  assert.match(prepare, /link\s*=\s*cell_meta.w/);
});

test("RTGI exact emitter-cell chains preserve collisions and rank ties", () => {
  const dir = new URL("../../assets/engine/shaders/gi/", import.meta.url);
  const bin = readFileSync(new URL("rtgi_emissive_bin.wgsl", dir), "utf8");
  const common = readFileSync(new URL("rtgi_emissive_common.wgsl", dir), "utf8");
  const finalize = readFileSync(new URL("rtgi_emissive_bin_finalize.wgsl", dir), "utf8");
  assert.match(bin, /emitter_next\[index\]\s*=\s*atomicExchange/);
  assert.match(finalize, /start\s*=\s*base\s*\+\s*allocated\s*\*\s*CELL_WORDS/);
  assert.match(finalize, /rtgi_emitter_same_cell/);
  assert.match(finalize, /rtgi_far_identity_before/);
  assert.equal(Number(common.match(/const RTGI_EMITTER_CELL_CAP = (\d+)u/)[1]), 65536);
  assert.equal(Number(common.match(/const RTGI_EMITTER_RECORDS = (\d+)u/)[1]), 2 * 65536 + 2048);
  // Exact integer reference: same home and even identical hash keys are
  // harmless, and 11/12/13 candidates have a stable physical cutoff.
  const hash = (x) => {
    x ^= x >>> 16;
    x = Math.imul(x, 0x85ebca6b);
    x ^= x >>> 13;
    x = Math.imul(x, 0xc2b2ae35);
    return (x ^ (x >>> 16)) >>> 0;
  };
  const seed = (t) => {
    const h = hash(t[0] ^ hash(t[1] ^ hash(t[2] ^ hash(t[3]))));
    return (((h & 0xff0000) << 8) | ((h & 0xff000000) >>> 8) | (h & 65535)) >>> 0;
  };
  const lex = (a, b) => {
    for (let i = 0; i < 4; i++) if (a[i] !== b[i]) return a[i] - b[i];
    return 0;
  };
  const source = [];
  let next = 0;
  for (let cell = 0; cell < 20; cell++)
    for (let i = 0; i < 11 + (cell % 3); i++) {
      let id;
      do {
        const j = ++next;
        id = [cell, j * 3, j * 3 + 1, j * 3 + 2];
      } while (seed(id) >>> 24 !== 0x91);
      source.push({ cell, home: 0, tag: 1, id });
    }
  const collect = (order) => {
    const cells = new Map();
    for (const e of order) {
      if (!cells.has(e.cell)) cells.set(e.cell, []);
      cells.get(e.cell).push(e.id);
    }
    return [...cells.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([c, ids]) => [c, ids.sort((a, b) => seed(b) - seed(a) || lex(a, b)).slice(0, 12)]);
  };
  const expected = collect(source);
  assert.equal(expected.length, 20);
  for (let i = 0; i < 8; i++)
    assert.deepEqual(
      collect(
        source
          .slice(i * 17)
          .concat(source.slice(0, i * 17))
          .reverse()
      ),
      expected
    );
});

test("Hybrid reflection prepare and trace share the exact indirect dispatch buffer", () => {
  const source = readFileSync(
    new URL("../../engine/src/renderer/reflections/ssr.js", import.meta.url), "utf8"
  );
  const calls = [];
  class RayTraceBatch {
    constructor() {
      this.data = new Uint32Array([0, 65, 0, 1]);
      this.uniform = "batch";
      this.trace_pass = {};
      this.execute = (graph, frame) => graph.get_physical_pass(frame.current_pass).dispatch(1, 1, 1);
    }
    begin() {}
    add_trace() { calls.push(["trace", this.trace_pass.inputs[11]]); }
    add_shade() {}
  }
  const batch_class = runInNewContext(
    source.slice(source.indexOf("class ReflectionBatch"), source.indexOf("export class SSR")) + "\nReflectionBatch;",
    {
      RayTraceBatch,
      hybrid_shader: {},
      compact_reflection_trace_shader: {},
      reflection_shade_shader: {},
      empty_reflection_dispatch: new Uint32Array([0, 0, 1, 1]),
      GPUBufferUsage: { STORAGE: 1, UNIFORM: 2, INDIRECT: 4, COPY_DST: 8 },
      RenderPassFlags: { Compute: 1 },
    }
  );
  const batch = new batch_class(0, 0);
  const dispatch = { write_raw: (values) => calls.push(["reset", Array.from(values)]) };
  const graph = {
    create_buffer: (config) => {
      assert.equal(config.size, 4);
      assert.equal(config.usage, 15);
      return "reflection_args";
    },
    get_physical_buffer: (handle) => {
      assert.equal(handle, "reflection_args");
      return dispatch;
    },
    get_physical_pass: () => ({
      dispatch: (...args) => calls.push(["prepare", ...args]),
      dispatch_indirect: (...args) => calls.push(["indirect", ...args]),
    }),
    add_pass: (_name, _type, _pass, execute) => execute(graph, { current_pass: 1 }),
  };
  batch.add_passes(graph, {
    radiance_cache: { ray_work: "wavefront" },
    frame: { normal: "normal", depth: "depth", motion: "motion", albedo: "albedo" },
  }, "smra", "nearest_depth", "output");
  assert.equal(batch.prepare_pass.inputs[2], "nearest_depth");
  assert.equal(batch.prepare_pass.inputs[6], "depth");
  assert.equal(batch.prepare_pass.inputs[9], "reflection_args");
  assert.equal(batch.prepare_pass.outputs[2], "reflection_args");
  batch.execute_trace(graph, { current_pass: 2 });
  assert.deepEqual(calls, [
    ["reset", [0, 0, 1, 1]], ["prepare", 1, 1, 1],
    ["trace", "reflection_args"], ["indirect", dispatch, 4],
  ]);
});

test("RTGI cache updates dispatch emissive work without far-ray buffers", () => {
  const source = readFileSync(
    new URL(
      "../../engine/src/renderer/global_illumination/radiance_caches/surface_cache.js",
      import.meta.url
    ),
    "utf8"
  );
  const Batch = runInNewContext(
    source.slice(source.indexOf("const CELL_COUNT")).replaceAll("export ", "") +
      "\nSurfaceCacheTraceBatch;",
    { GPUBufferUsage: {}, RenderPassFlags: {} }
  );
  const batch = new Batch("surface_cache_update", 0, true);
  const passes = new Map();
  const graph = {
    create_buffer: (config) => config.name,
    add_pass: (name, flags, desc, execute) => passes.set(name, { desc, execute }),
  };
  batch.add_passes(graph, { lighting: {}, materials: {}, textures: {} }, {});
  const emissive = passes.get(batch.emissive_name);
  assert.equal(emissive.execute, batch.execute_trace);
  assert.equal(emissive.desc.inputs.length, 14);
  assert.ok(!passes.has(batch.prepare_name + "_select"));
  assert.ok(!passes.has(batch.emissive_name + "_far"));
});

test("Reflection shade consumes compact misses and current irradiance without writing GI state", () => {
  const source = readFileSync(
    new URL(
      "../../engine/src/renderer/global_illumination/radiance_caches/surface_cache.js",
      import.meta.url
    ),
    "utf8"
  );
  const begin = source.indexOf("export class RayTraceBatch");
  const end = source.indexOf("export class WorldProbeTraceBatch", begin);
  const RayTraceBatch = runInNewContext(
    source.slice(begin, end).replace("export class", "class") + "\nRayTraceBatch;",
    {
      trace_shader: {},
      shade_shader: {},
      GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 },
      RenderPassFlags: { Compute: 1 },
      WORKGROUP_SIZE: 128,
      TRACE_WORKGROUP_SIZE: 64,
    }
  );
  const batch = new RayTraceBatch("reflection", 0, false, true);
  batch.shade_pass = { shader_setup: {}, inputs: Array(23), outputs: Array(1) };
  batch.uniform = "batch";
  batch.reflection_irradiance = "current-irradiance";
  batch.dispatch_args = "compact";
  const indirect = () => {};
  batch.execute_trace = indirect;
  let pass;
  const graph = { add_pass: (_name, _flags, desc, execute) => (pass = { desc, execute }) };
  const cache = {
    params: "params",
    cells: "cells",
    ray_work: "work",
    lighting: { scene_lighting_buffer: "lighting", skybox_image: "sky" },
    materials: {
      params_gpu_buffer: "materials",
      material_offsets_buffer: "offsets",
      material_palette_buffer: "palette",
    },
    textures: {
      albedo: "albedo",
      metallic: "metallic",
      emission: "emission",
      roughness: "roughness",
      specular: "specular",
      ao: "ao",
    },
  };
  const frame = {
    dense_lights: "lights",
    compact_transforms: "transforms",
    history: "gi-history",
    extra_c0_counts: "cache-queue",
    normal: "normal",
    depth: "depth",
    motion: "motion",
  };
  batch.add_shade(graph, cache, frame, "reflections");
  assert.deepEqual(Array.from(pass.desc.inputs).slice(14), [
    "reflections",
    "roughness",
    "specular",
    "ao",
    "current-irradiance",
    "normal",
    "depth",
    "motion",
    "compact",
  ]);
  assert.deepEqual(Array.from(pass.desc.outputs), ["reflections"]);
  assert.equal(pass.execute, indirect);
  const diffuse = new RayTraceBatch("diffuse", 0, true);
  diffuse.uniform = "batch";
  diffuse.add_shade(graph, cache, frame, "diffuse");
  assert.deepEqual(Array.from(pass.desc.inputs).slice(14), [
    "diffuse",
    "roughness",
    "gi-history",
    "cache-queue",
  ]);
  assert.deepEqual(Array.from(pass.desc.outputs), ["work", "diffuse", "gi-history"]);
  assert.equal(pass.execute, diffuse.execute);
});

test("Reflection cache's redistributed plane footprint preserves affine fields and continuity", () => {
  const lookup = readFileSync(
    new URL("../../assets/engine/shaders/gi/surface_cache_lookup.wgsl", import.meta.url),
    "utf8"
  );
  const helper = lookup.slice(
    lookup.indexOf("fn surface_cache_wide_weights"),
    lookup.indexOf("// Filtered footprint")
  );
  const testShader =
    helper +
    `
    @group(0) @binding(0) var<storage,read_write> result:array<vec4<f32>>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id:vec3<u32>){
      let f=f32(id.x)/128.0;
      let w=surface_cache_wide_weights(f);
      result[id.x]=vec4<f32>(w,dot(w,vec3<f32>(-0.5,0.5,1.5)));
    }
  `;
  const values = new Float32Array(129 * 4);
  new WgslExec(new WgslParser().parse(testShader)).dispatchWorkgroups("cs", 129, {
    0: { 0: values },
  });
  for (let i = 0; i <= 128; i++) {
    const w = values.slice(i * 4, i * 4 + 3);
    assert.ok(w.every((v) => v >= 0));
    assert.ok(Math.abs(w.reduce((s, v) => s + v, 0) - 1) < 1e-6);
    assert.ok(Math.abs(values[i * 4 + 3] - i / 128) < 1e-6);
  }
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(values[64 * 4 + i] - 1 / 3) < 1e-6);
  assert.deepEqual(Array.from(values.slice(0, 3)), [0.5, 0.5, 0]);
  assert.deepEqual(Array.from(values.slice(128 * 4, 128 * 4 + 3)), [0, 0.5, 0.5]);
  const shader = readFileSync(
    new URL("../../assets/engine/shaders/reflections/rtgi_reflection_shade.wgsl", import.meta.url),
    "utf8"
  );
  assert.match(shader, /prepare_surface\(/);
  assert.match(shader, /evaluate_surface\(/);
  assert.doesNotMatch(shader, /src_indirect_weight\(/);
  assert.match(shader, /reflection_dispatch\.x/);
});

test("SSR builds a current-depth nearest hierarchy with per-mip view dependencies", () => {
  const source = readFileSync(
    new URL("../../engine/src/renderer/reflections/ssr.js", import.meta.url),
    "utf8"
  );
  const shader_begin = source.indexOf("const ssr_depth_base_shader_setup");
  const shader_end = source.indexOf("const ssr_output_image_config", shader_begin);
  const class_begin = source.indexOf("export class SSR");
  const method_end = source.indexOf("\n  add_passes(", class_begin);
  const SSR = runInNewContext(
    source.slice(shader_begin, shader_end) +
      source.slice(class_begin, method_end).replace("export class", "class") +
      "\n}\nSSR;",
    {
      GPUTextureUsage: { STORAGE_BINDING: 1, TEXTURE_BINDING: 2 },
      RenderPassFlags: { Compute: 1 },
      ssr_source_field_shader: {},
    }
  );
  const passes = [];
  let config;
  const graph = {
    create_image: (image) => {
      config = { ...image };
      return "nearest";
    },
    get_physical_image: (handle) => {
      assert.equal(handle, "nearest");
      return { config };
    },
    get_physical_pass: () => ({
      dispatch: (x, y, z) => (passes.at(-1).dispatch = [x, y, z]),
    }),
    add_pass: (name, type, pass, execute) => {
      passes.push({ name, type, ...pass });
      execute(graph, { current_pass: passes.length });
    },
  };
  assert.equal(new SSR().add_depth_pyramid(graph, 853, 480, "current_depth", true), "nearest");
  assert.equal(config.width, 426);
  assert.equal(config.height, 240);
  assert.equal(config.mip_levels, 6);
  assert.equal(config.format, "r32float");
  assert.equal(config.force, true);
  for (let mip = 0; mip < passes.length; mip++) {
    const pass = passes[mip];
    assert.deepEqual(Array.from(pass.inputs), [mip === 0 ? "current_depth" : "nearest", "nearest"]);
    assert.deepEqual(Array.from(pass.outputs), ["nearest"]);
    assert.deepEqual(Array.from(pass.input_views), [mip === 0 ? 0 : mip, mip + 1]);
    assert.deepEqual(pass.dispatch, [
      Math.ceil(Math.max(1, 426 >> mip) / 8),
      Math.ceil(Math.max(1, 240 >> mip) / 8),
      1,
    ]);
    assert.equal(!!pass.shader_setup.pipeline_shaders.compute.defines?.SSR_DEPTH_BASE, mip === 0);
  }
});

test("Emissive scan proves absence only for nonpositive scalars", () => {
  // Interpret the production predicate with a one-lane subgroup fixture.
  const shader = readFileSync(
    new URL("../../assets/engine/shaders/system_compute/scan_emissive_materials.wgsl", import.meta.url), "utf8"
  ).replace(/^#include.*$/gm, "")
    .replace("@workgroup_size(128)", "@workgroup_size(1)")
    .replace("subgroupAny(possible)", "possible")
    .replace("subgroupElect()", "true")
    .replace("atomicOr(&emissive_header[3], 1u)", "atomicStore(&emissive_header[3], 1u)");
  const source = `struct StandardMaterialParams { emission_roughness_metallic_tiling: vec4<f32> };\n${shader}`;
  for (const [emissions, expected] of [
    [[0, -1, -0], 0],
    [[0, -1, 0.001], 1],
    [[0, NaN, -1], 1],
    [[0, Infinity, -1], 1],
  ]) {
    const materials = new Float32Array(emissions.length * 4);
    emissions.forEach((value, i) => materials[i * 4] = value);
    const header = new Uint32Array([0, 0, 0, 0]);
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", emissions.length, {
      1: { 0: materials, 1: header },
    });
    assert.deepEqual([...header], [0, 0, 0, expected], String(emissions));
  }
});

test("monotone HZB depth maximum preserves the existing occlusion threshold", () => {
  const f = Math.fround;
  function linearize(raw, near, far, ortho) {
    const depth = f(f(raw * 0.5) + 0.5);
    const span = f(far - near);
    return ortho ? f(near + f(depth * span)) : f(f(near * far) / f(far - f(depth * span)));
  }
  let seed = 31;
  const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) | 0) >>> 0) / 4294967296;
  for (const near of [0.01, 0.1, 1, 10]) {
    for (const far of [100, 1000, 100000, 1e8]) {
      for (const ortho of [false, true]) {
        for (let i = 0; i < 200; i++) {
          const taps = Array.from({ length: 9 }, () => f(rand()));
          if (i % 5 === 0) taps[i % 9] = 1;
          const before = Math.max(0, ...taps.map((d) => linearize(d, near, far, ortho)));
          const after = Math.max(0, linearize(Math.max(0, ...taps), near, far, ortho));
          assert.equal(after, before);
        }
      }
    }
  }
});

test("indirect compute tasks retain argument-buffer graph dependencies in either stage", () => {
  const source = readFileSync(
    new URL("../../engine/src/renderer/task_queues/compute_task_queue.js", import.meta.url),
    "utf8"
  );
  class Buffer {
    constructor(name) {
      this.config = { name };
    }
  }
  class RandomAccessAllocator {
    storage = [{}];
    cursor = 0;
    allocate() {
      return ((this.storage[this.cursor] ??= {}), this.storage[this.cursor++]);
    }
    reset() {
      this.cursor = 0;
    }
  }
  const Queue = runInNewContext(
    source.slice(source.indexOf("class ComputeTask")).replace("export class", "class") +
      "\nComputeTaskQueue;",
    {
      Buffer,
      Texture: class {},
      RandomAccessAllocator,
      profile_scope: (_, run) => run(),
      RenderPassFlags: { Compute: 1 },
    }
  );
  const calls = [];
  const pass = {
    dispatch: (...args) => calls.push(["direct", ...args]),
    dispatch_indirect: (...args) => calls.push(["indirect", ...args]),
  };
  const graph = {
    register_buffer: (name) => name,
    add_pass(name, _flags, params, execute) {
      calls.push([name, Array.from(params.inputs)]);
      execute(this, { current_pass: 1 });
    },
    get_physical_pass: () => pass,
    get_physical_buffer: (name) => "physical:" + name,
  };

  for (const [stage, compile] of [
    ["pre", "compile_pre_rg_passes"],
    ["post", "compile_post_rg_passes"],
  ]) {
    const task = Queue.new_task(
      "indirect",
      "example.wgsl",
      [new Buffer("data")],
      [],
      1,
      1,
      1,
      "cs",
      stage
    );
    task.indirect = { buffer: new Buffer("args"), offset: 12 };
    Queue[compile](graph);
    Queue.reset();
    const direct = Queue.new_task("direct", "example.wgsl", [], [], 2, 3, 4, "cs", stage);
    assert.equal(direct.indirect, null);
    Queue[compile](graph);
    Queue.reset();
  }
  assert.deepEqual(calls, [
    ["indirect", ["data", "args"]],
    ["indirect", "physical:args", 12],
    ["direct", []],
    ["direct", 2, 3, 4],
    ["indirect", ["data", "args"]],
    ["indirect", "physical:args", 12],
    ["direct", []],
    ["direct", 2, 3, 4],
  ]);
});


test("PTGI specular source admission retains the bounded highest ranks independently of arrival order", () => {
  const source = readFileSync(
    "assets/engine/shaders/gi/rtgi_emissive_bin.wgsl",
    "utf8"
  );
  const begin = source.indexOf("for (var slot = 0u; slot < PTGI_REFLECTION_SOURCE_CAP;");
  const end = source.indexOf("#else", begin);
  const loop = source.slice(begin, end);
  const code = `
    const PTGI_REFLECTION_SOURCE_CAP = 32u;
    @group(0) @binding(0) var<storage,read> ranks:array<u32>;
    @group(0) @binding(1) var<storage,read_write> reservoirs:array<atomic<u32>>;
    @compute @workgroup_size(1) fn insert(@builtin(global_invocation_id) id:vec3<u32>) {
      let list_base = 0u;
      var rank = ranks[id.x];
      ${loop}
    }
  `;
  const ranks = Array.from({ length: 97 }, (_, i) => ((0x80000000 + ((i * 31) % 97) * 65536 + i) >>> 0));
  const expected = [...ranks].sort((a, b) => b - a).slice(0, 32);
  for (const order of [ranks, [...ranks].reverse(), [...ranks.slice(50), ...ranks.slice(0, 50)]]) {
    const result = new Uint32Array(33);
    new WgslExec(new WgslParser().parse(code)).dispatchWorkgroups("insert", order.length, {
      0: { 0: new Uint32Array(order), 1: result },
    });
    assert.deepEqual([...result.slice(1)], expected);
  }
});

test("PTGI specular cutoff excludes partial priority groups", () => {
  const source = readFileSync("assets/engine/shaders/gi/rtgi_far_pair.wgsl", "utf8");
  const helper = source.match(/fn ptgi_reflection_selected_count[\s\S]*?\n}/)[0];
  const code = `
    const PTGI_REFLECTION_SOURCE_CAP = 32u;
    @group(0) @binding(0) var<storage,read> ranks:array<u32>;
    @group(0) @binding(1) var<storage,read_write> result:array<u32>;
    fn far_list_word(word:u32)->u32 { return ranks[word - 1u]; }
    ${helper}
    @compute @workgroup_size(1) fn check() {
      result[0] = ptgi_reflection_selected_count(30u);
      result[1] = ptgi_reflection_selected_count(65u);
    }
  `;
  const ranks = new Uint32Array(Array.from({length:32}, (_, i) =>
    i < 28 ? ((0x9000 - i) << 16) >>> 0 : ((0x7000 << 16) | (32 - i)) >>> 0
  ));
  const result = new Uint32Array(2);
  new WgslExec(new WgslParser().parse(code)).dispatchWorkgroups("check", 1, { 0: { 0: ranks, 1: result } });
  assert.deepEqual([...result], [30, 28]);
});

test("PTGI specular candidate count does not alias diffuse emitter dispatch count", () => {
  const common = readFileSync("assets/engine/shaders/gi/rtgi_emissive_common.wgsl", "utf8");
  const count = common.match(/fn ptgi_emitter_count_record[\s\S]*?\n}/)[0];
  const code = `
    const RTGI_FAR_LIST_RECORDS = 17u;
    fn rtgi_far_list_base(records:u32)->u32 { return records - 100u; }
    ${count}
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    @compute @workgroup_size(1) fn check() {
      result[0] = (ptgi_emitter_count_record(200u) - rtgi_far_list_base(200u)) * 8u + 7u;
    }
  `;
  const result = new Uint32Array(1);
  new WgslExec(new WgslParser().parse(code)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.equal(result[0], 135);
  assert.ok(result[0] > 128);
  const prep = readFileSync("assets/engine/shaders/gi/surface_cache_prepare.wgsl", "utf8");
  const shade = readFileSync("assets/engine/shaders/gi/rtgi_shade.wgsl", "utf8");
  assert.match(prep, /ptgi_emitter_count_record\(arrayLength\(&ray_work\)\)\]\.sequence/);
  assert.match(shade, /ptgi_emitter_count_record\(arrayLength\(&ray_work\)\)\]\.b\.w/);
});

test("RTGI axial emitter slab rejects only proven backfaces", () => {
  const common = readFileSync(
    new URL("../../assets/engine/shaders/gi/rtgi_emissive_common.wgsl", import.meta.url),
    "utf8"
  );
  const functions = common.slice(
    common.indexOf("fn rtgi_emitter_slot_metadata("),
    common.indexOf("// Convert the conditional area density")
  );
  const source = `
    ${functions}
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    @compute @workgroup_size(1) fn cs(){
      let pos=vec3<f32>(-1.1, 2.0, 3.0);
      let cell=vec3<i32>(-1,0,0);
      let plus=rtgi_emitter_slot_metadata(17u,pos,vec3<f32>(1.0,0,0),6.0);
      let minus=rtgi_emitter_slot_metadata(17u,pos,vec3<f32>(-1.0,0,0),6.0);
      let general=rtgi_emitter_slot_metadata(17u,pos,vec3<f32>(0.7,0.7,0),6.0);
      result[0]=plus&65535u;
      result[1]=u32(rtgi_emitter_slot_may_face(plus,vec3<f32>(-2.0,2,3),cell,6.0));
      result[2]=u32(rtgi_emitter_slot_may_face(plus,vec3<f32>(-0.5,2,3),cell,6.0));
      result[3]=u32(rtgi_emitter_slot_may_face(minus,vec3<f32>(-2.0,2,3),cell,6.0));
      result[4]=u32(rtgi_emitter_slot_may_face(minus,vec3<f32>(-0.5,2,3),cell,6.0));
      result[5]=u32(rtgi_emitter_slot_may_face(general,vec3<f32>(-2.0,2,3),cell,6.0));
      result[6]=u32(rtgi_emitter_slot_may_face(plus,pos,cell,6.0));
      result[7]=u32(rtgi_emitter_slot_may_face(minus,pos,cell,6.0));
    }`;
  const result = new Uint32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [17, 0, 1, 1, 0, 1, 1, 1]);
});

test("PTGI constructs an independent trace and reconstruction pipeline with correct ping-pong bindings", () => {
  const source = readFileSync(
    new URL("../../engine/src/renderer/global_illumination/ptgi.js", import.meta.url),
    "utf8"
  );
  class Cache {
    params_data = [0, 0, 0, 64];
    seed_pass = {};
    invalidate() {}
    begin_frame() {}
    add_passes() {}
    add_seed_pass(graph, frame, diffuse) {
      graph.add_pass("seed", 0, { inputs: [diffuse] });
    }
  }
  class Batch {
    set_size() {}
    add_passes() {}
  }
  let spatial_enabled = true;
  let transformer_mode = 0;
  const PTGI = runInNewContext(
    source.slice(source.indexOf("const online_mode")).replace("export class", "class") + "\nPTGI;",
    {
      SurfaceRadianceCache: Cache,
      PTGITraceBatch: Batch,
      CVarSystem: {
        get: (name) =>
          name === "renderer.gi.ptgi.transformer" ? transformer_mode : spatial_enabled,
      },
      EngineCVars: {
        Renderer: {
          PTGISpatialReuse: "renderer.gi.ptgi.spatial_reuse",
          PTGITransformer: "renderer.gi.ptgi.transformer",
        },
      },
      RTGI_PIXEL_BATCH_SIZE: 128,
      GPUTextureUsage: { STORAGE_BINDING: 1, TEXTURE_BINDING: 2, COPY_SRC: 4 },
      GPUBufferUsage: { STORAGE: 1, COPY_DST: 2, UNIFORM: 4 },
      RenderPassFlags: { Compute: 1, GraphLocal: 2 },
    }
  );
  const strategy = new PTGI();
  assert.equal(strategy.transformer, 9);
  assert.equal(strategy.radiance_cache.params_data[3], 64);
  const passes = [];
  const resources = [];
  const graph = {
    create_image: (config) => {
      resources.push(config.name);
      return config.name;
    },
    create_buffer: (config) => config.name,
    add_pass: (name, flags, pass) =>
      passes.push({
        name,
        key: pass.bind_group_cache_key,
        inputs: [...(pass.inputs ?? [])],
        outputs: [...(pass.outputs ?? [])],
      }),
    mark_pass_cache_bind_groups_dirty() {},
  };
  const add = () => {
    passes.length = 0;
    strategy.add_passes(
      graph,
      16,
      8,
      "depth",
      "prev_depth",
      "normal",
      "prev_normal",
      "albedo",
      "smra",
      "motion",
      "tlas",
      "info",
      "blas",
      "directory",
      "transforms",
      "compact",
      "indices",
      "lights",
      "emitters",
      1,
      "hzb"
    );
    return passes.find((pass) => pass.name === "ptgi_temporal");
  };
  const first = add();
  const second = add();
  assert.equal(first.inputs[2], second.outputs[0]);
  assert.equal(first.outputs[0], second.inputs[2]);
  assert.notEqual(first.key, second.key);
  assert.equal(first.inputs[11], second.outputs[2]);
  assert.equal(first.outputs[2], second.inputs[11]);
  assert.equal(strategy.history_params[1], 8);
  const reconnect = passes.find((pass) => pass.name === "ptgi_spatial_reuse");
  assert.equal(reconnect.outputs[0], second.inputs[1]);
  assert.equal(reconnect.inputs[12], "ptgi_raw");
  assert.equal(first.inputs[13], second.outputs[3]);
  assert.equal(first.outputs[3], second.inputs[13]);
  assert.equal(strategy.history_params[2], 0);
  assert.equal(passes.filter((pass) => pass.name.startsWith("ptgi_atrous_")).length, 0);
  assert.equal(strategy.final_gi_texture_indirect_diffuse, second.outputs[0]);
  assert.equal(passes.find((pass) => pass.name === "seed").inputs[0], second.outputs[0]);
  assert.ok(resources.every((name) => name.startsWith("ptgi_")));
  strategy.set_accumulation("off");
  assert.equal(add(), undefined);
  assert.equal(strategy.final_gi_texture_indirect_diffuse, "ptgi_reused");
  assert.equal(strategy.history_valid, false);
  spatial_enabled = false;
  assert.equal(add(), undefined);
  assert.equal(strategy.final_gi_texture_indirect_diffuse, "ptgi_raw");
  assert.ok(!passes.some((pass) => pass.name === "ptgi_spatial_reuse"));
  strategy.set_accumulation("denoised");
  transformer_mode = 4;
  assert.equal(add().inputs[1], "ptgi_transformer_output");
  assert.equal(strategy.primary_sample_count, 32);
  assert.equal(strategy.radiance_cache.params_data[11], 2);
  assert.equal(strategy.history_params[1], 8);
  assert.ok(passes.some((pass) => pass.name === "ptgi_transformer_update"));
  assert.ok(!passes.some((pass) => pass.name === "ptgi_neural"));
  transformer_mode = 5;
  const cold = add();
  assert.equal(strategy.history_params[0], 0);
  assert.equal(strategy.primary_sample_count, 32);
  const resolve = passes.find((pass) => pass.name === "ptgi_neural");
  assert.equal(resolve.inputs[1], cold.outputs[0]);
  assert.notEqual(resolve.outputs[0], cold.outputs[0]);
  assert.equal(resolve.outputs[1], "ptgi_resolved");
  assert.equal(passes.find((pass) => pass.name === "seed").inputs[0], resolve.outputs[1]);
  add();
  const warm = passes.find((pass) => pass.name === "ptgi_neural");
  assert.equal(strategy.history_params[0], 1);
  assert.equal(warm.inputs[2], resolve.outputs[0]);
  assert.notEqual(warm.key, resolve.key);
  strategy.set_accumulation("temporal");
  const isolated = add();
  assert.notEqual(isolated.key, cold.key);
  assert.notEqual(isolated.outputs[0], cold.outputs[0]);
  assert.ok(!passes.some((pass) => pass.name === "ptgi_neural"));
  strategy.set_accumulation("denoised");
  transformer_mode = 6;
  const temporal = add();
  const online = passes.find((pass) => pass.name === "ptgi_online");
  const decoder = passes.find((pass) => pass.name === "ptgi_online_resolve");
  assert.ok(!passes.some((pass) => pass.name.startsWith("ptgi_atrous_")));
  const context = passes.find((pass) => pass.name === "ptgi_online_context");
  assert.equal(context.inputs[0], temporal.outputs[0]);
  assert.equal(context.inputs[1], temporal.outputs[1]);
  assert.equal(context.inputs[4], online.outputs[0]);
  assert.equal(context.inputs[5], online.outputs[2]);
  assert.equal(decoder.inputs[0], context.outputs[0]);
  assert.notEqual(decoder.inputs[0], decoder.outputs[0]);
  assert.equal(decoder.outputs[1], "ptgi_resolved");
  assert.equal(strategy.history_params[1], 4);
  assert.equal(online.inputs[1], "ptgi_sparse_primary");
  assert.equal(strategy.primary_sample_count, 32);
  assert.equal(strategy.transformer_update_data[2], 0);
  assert.equal(online.outputs[2], decoder.inputs[1]);
  assert.equal(online.outputs[0], temporal.inputs[1]);
  assert.equal(decoder.outputs[0], temporal.outputs[0]);
  assert.equal(strategy.final_gi_texture_indirect_diffuse, decoder.outputs[1]);
  assert.ok(!passes.some((pass) => pass.name === "ptgi_neural"));
  assert.equal(passes.filter((pass) => pass.name === "ptgi_transformer_update").length, 1);
  add();
  const recurrent = passes.find((pass) => pass.name === "ptgi_online");
  assert.equal(recurrent.inputs[9], decoder.outputs[0]);
  assert.equal(recurrent.inputs[10], temporal.outputs[1]);
  assert.equal(recurrent.inputs[12], temporal.outputs[3]);
  assert.notEqual(recurrent.key, online.key);
  assert.equal(strategy.transformer_update_data[2], 1);
  assert.ok(!passes.some((pass) => pass.name === "ptgi_transformer_initialize"));
  strategy.set_accumulation("temporal");
  add();
  assert.ok(!passes.some((pass) => pass.name === "ptgi_online_resolve"));
  assert.ok(!passes.some((pass) => pass.name === "ptgi_online_context"));
  assert.equal(strategy.transformer_update_data[2], 0);
  strategy.set_accumulation("denoised");
  transformer_mode = 8;
  const variance_history = add();
  const variance = passes.find((pass) => pass.name === "ptgi_variance");
  const variance_context = passes.find((pass) => pass.name === "ptgi_online_context");
  assert.equal(strategy.primary_sample_count, 32);
  assert.equal(strategy.history_params[1], 4);
  assert.equal(strategy.history_params[3], 2);
  assert.equal(strategy.transformer_model, null);
  assert.equal(variance.inputs[1], "ptgi_sparse_primary");
  assert.equal(variance.outputs[1], variance_history.inputs[1]);
  assert.equal(variance.outputs[0], variance_context.inputs[5]);
  assert.equal(variance.outputs[1], variance_context.inputs[4]);
  assert.equal(strategy.transformer_update_data[2], 0);
  assert.ok(!passes.some((pass) => pass.name === "ptgi_transformer_update"));
  assert.ok(!passes.some((pass) => pass.name === "ptgi_transformer_initialize"));
  assert.equal(strategy.final_gi_texture_indirect_diffuse, "ptgi_resolved");
  add();
  const next_variance = passes.find((pass) => pass.name === "ptgi_variance");
  assert.notEqual(next_variance.key, variance.key);
  assert.equal(next_variance.inputs[6], variance_history.outputs[0]);
  assert.equal(strategy.transformer_update_data[2], 1);
  transformer_mode = 9;
  const guided_history = add();
  const guided = passes.find((pass) => pass.name === "ptgi_variance");
  assert.equal(strategy.primary_sample_count, 32);
  assert.equal(strategy.radiance_cache.params_data[11], 4);
  assert.equal(strategy.transformer_update_data[2], 0);
  assert.equal(strategy.history_params[1], 4);
  assert.equal(strategy.history_params[3], 3);
  assert.equal(guided.outputs[1], guided_history.inputs[1]);
  assert.equal(strategy.final_gi_texture_indirect_diffuse, "ptgi_resolved");
  assert.ok(!passes.some((pass) => pass.name === "ptgi_transformer_update"));
  add();
  assert.equal(strategy.transformer_update_data[2], 1);
  transformer_mode = 8;
  add();
  assert.equal(strategy.radiance_cache.params_data[11], 2);
  assert.equal(strategy.transformer_update_data[2], 0);
  transformer_mode = 7;
  assert.equal(add().inputs[1], "ptgi_transformer_output");
  assert.equal(strategy.primary_sample_count, 128);
  assert.equal(strategy.radiance_cache.params_data[11], 0);
  assert.equal(strategy.transformer_update_data[2], 0);
  const full = passes.find((pass) => pass.name === "ptgi_online");
  const full_context = passes.find((pass) => pass.name === "ptgi_online_context");
  assert.equal(strategy.history_params[3], 1);
  assert.equal(full_context.inputs[7], strategy.history_buffer);
  assert.equal(strategy.history_params[1], 4);
  assert.equal(full.inputs[1], full_context.outputs[0]);
  assert.ok(!full.outputs.includes(full.inputs[1]));
  assert.equal(full_context.inputs[5], full.outputs[2]);
  assert.ok(passes.some((pass) => pass.name === "ptgi_transformer_update"));
  assert.equal(strategy.final_gi_texture_indirect_diffuse, "ptgi_resolved");
  strategy.set_accumulation("off");
  assert.equal(add(), undefined);
  assert.equal(strategy.final_gi_texture_indirect_diffuse, "ptgi_raw");
  assert.ok(!passes.some((pass) => pass.name === "ptgi_online"));
  strategy.set_accumulation("denoised");
  transformer_mode = 0;
  assert.equal(add().inputs[1], "ptgi_raw");
  assert.ok(!passes.some((pass) => pass.name === "ptgi_online_context"));
  assert.equal(strategy.history_params[0], 0);
  assert.equal(strategy.primary_sample_count, 128);
  assert.equal(strategy.history_configs[0].width, 16);
  transformer_mode = 4;
  strategy.set_accumulation("off");
  assert.equal(add(), undefined);
  assert.equal(strategy.final_gi_texture_indirect_diffuse, "ptgi_sparse_debug");
  assert.ok(!passes.some((pass) => pass.name === "ptgi_transformer_update"));
});

test("RTGI is the default and PTGI remains selectable with hit-distance reconstruction", () => {
  const name = EngineCVars.Renderer.GIStrategy;
  const reconstruction = EngineCVars.Renderer.PTGITransformer;
  assert.equal(CVarSystem.get_definition(reconstruction).default_value, 9);
  assert.equal(CVarSystem.get(reconstruction), 9);
  assert.equal(CVarSystem.get_definition(reconstruction).values.variance, 8);
  assert.equal(CVarSystem.get_definition(reconstruction).values.hit_distance, 9);
  assert.equal(CVarSystem.get_definition(name).default_value, GIStrategyType.RTGI);
  assert.equal(CVarSystem.get(name), GIStrategyType.RTGI);
  try {
    assert.equal(CVarSystem.set(reconstruction, "online_full"), 7);
    assert.equal(CVarSystem.set(name, "rtgi"), GIStrategyType.RTGI);
    assert.equal(CVarSystem.set(name, "ptgi"), GIStrategyType.PTGI);
  } finally {
    CVarSystem.set(reconstruction, "hit_distance");
    CVarSystem.set(name, GIStrategyType.RTGI);
  }
});

test("PTGI learned cosine sectors preserve support and integrate constant radiance", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_guiding.wgsl", import.meta.url),
    "utf8"
  );
  const shader = source + `
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let p = ptgi_guide_decode(pack4x8unorm(ptgi_guide_probabilities(vec4<f32>(1.0, 4.0, 2.0, 0.0))));
      result[0] = dot(p, vec4<f32>(1.0));
      var mass = vec4<f32>(0.0);
      var integral = 0.0;
      for (var i = 0u; i < 4096u; i++) {
        let u = (f32(i) + 0.5) / 4096.0;
        let sample = ptgi_guide_sample(u, p);
        let sector = min(u32(sample * 4.0), 3u);
        mass[sector] += 1.0;
        integral += 1.0 / (4.0 * p[sector]);
      }
      result[1] = integral / 4096.0;
      for (var i = 0u; i < 4u; i++) {
        result[2u + i] = mass[i] / 4096.0 - p[i];
        result[6u + i] = p[i];
      }
    }
  `;
  const result = new Float32Array(10);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.ok(Math.abs(result[0] - 1) < 1e-5);
  assert.ok(Math.abs(result[1] - 1) < 0.001);
  for (let i = 0; i < 4; i++) {
    assert.ok(Math.abs(result[2 + i]) < 1 / 4096);
    assert.ok(result[6 + i] >= 0.12);
  }
});

test("PTGI history packs each frame independently and keeps a valid black sample distinct from missing history", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_temporal.wgsl", import.meta.url),
    "utf8"
  );
  const functions = source.slice(
    source.indexOf("fn ptgi_pack_sample"),
    source.indexOf("fn ptgi_log_luminance")
  );
  const shader =
    functions +
    `
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      result[0] = ptgi_unpack_sample(ptgi_pack_sample(vec4<f32>(0.0, 0.0, 0.0, 0.0)));
      result[1] = ptgi_unpack_sample(ptgi_pack_sample(vec4<f32>(0.0, 0.0, 0.0, 1.0)));
      result[2] = ptgi_unpack_sample(ptgi_pack_sample(vec4<f32>(0.25, 1.0, 4.0, 1.0)));
      result[3] = ptgi_unpack_sample(ptgi_pack_sample(vec4<f32>(0.025, 0.1, 0.4, 1.0)));
    }
  `;
  const result = new Float32Array(16);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual(Array.from(result.slice(0, 8)), [0, 0, 0, 0, 0, 0, 0, 1]);
  assert.equal(result[11], 1);
  assert.equal(result[15], 1);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(result[8 + i] - [0.25, 1, 4][i]) < 8 / 255);
    assert.ok(Math.abs(result[12 + i] - [0.025, 0.1, 0.4][i]) < 0.5 / 255);
  }
});

test("PTGI online window expires the oldest sample and keeps three previous frames", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_temporal.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${source.slice(source.indexOf("fn ptgi_pack_sample"), source.indexOf("fn ptgi_reproject"))}
    struct Params { history_limit: u32, };
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      let params = Params(4u);
      var samples: array<vec4<f32>,7>;
      for (var i = 0u; i < 7u; i++) {
        samples[i] = vec4<f32>(f32(i + 1u), 0, 0, 1);
      }
      let fresh = true;
      let color = vec3<f32>(4,0,0);
      ${source.slice(source.indexOf("let luma = ptgi_log_luminance(color)"), source.indexOf("    textureStore(output_history, pixel, vec4<f32>(sum"))}
      result[0] = sum;
      result[1] = vec4<f32>(ptgi_unpack_sample(words.x).x, ptgi_unpack_sample(words.y).x,
          ptgi_unpack_sample(words.z).x, ptgi_unpack_sample(words.w).w);
    }
  `;
  const result = new Float32Array(8);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual(Array.from(result.slice(0, 4)), [10, 0, 0, 4]);
  for (const [i, value] of [4, 1, 2, 0].entries()) {
    assert.ok(Math.abs(result[i + 4] - value) < 0.02);
  }
});

test("PTGI stores small luminance variances without half-float cancellation", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_temporal.wgsl", import.meta.url),
    "utf8"
  );
  const update = source.slice(source.indexOf("        let delta = sample_luma - mean_luma;"), source.indexOf("        if j + 1u >= limit"));
  const shader = `
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let values = array<f32, 8>(1.99, 2.01, 1.99, 2.01, 1.99, 2.01, 1.99, 2.01);
      var mean_luma = values[0];
      var deviation = 0.0;
      var sum = vec4<f32>(0.0, 0.0, 0.0, 1.0);
      var second = values[0] * values[0];
      for (var j = 1u; j < 8u; j++) {
        let sample_luma = values[j];
        let sample = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        sum.w += sample.w;
        second += sample_luma * sample_luma;
        ${update}
      }
      let legacy = unpack2x16float(pack2x16float(vec2<f32>(mean_luma, second / sum.w)));
      result[0] = mean_luma;
      result[1] = max(legacy.y - legacy.x * legacy.x, 0.0);
      result[2] = unpack2x16float(pack2x16float(vec2<f32>(deviation / sum.w, 0.0))).x;
    }
  `;
  const result = new Float32Array(3);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.ok(Math.abs(result[0] - 2) < 1e-5);
  assert.equal(result[1], 0);
  assert.ok(Math.abs(result[2] - 0.0001) < 1e-6);
});

test("PTGI spatial pairs are reciprocal and balance weights partition the sampled integral", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_spatial_common.wgsl", import.meta.url),
    "utf8"
  );
  const partner = source.slice(source.indexOf("fn ptgi_spatial_dispatch_pixel"), source.indexOf("fn ptgi_spatial_pair_valid"));
  const balance = source.slice(source.indexOf("fn ptgi_spatial_balance_weight"));
  const fused_source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_spatial_fused.wgsl", import.meta.url),
    "utf8"
  );
  const group_lane = fused_source.slice(fused_source.indexOf("fn group_lane"), fused_source.indexOf("fn group_count"));
  const shader = partner + balance + group_lane + `
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      var failures = 0u;
      for (var f = 0u; f < 24u; f++) {
        for (var y = 0u; y < 8u; y++) {
          for (var x = 0u; x < 8u; x++) {
            let p = vec2<i32>(i32(x), i32(y));
            let mapped = ptgi_spatial_dispatch_pixel(vec2<u32>(p), f);
            let shift = 2u + ((f >> 1u) & 1u);
            for (var j = 1u; j < 4u; j++) {
              let physical_partner = vec2<u32>(u32(p.x) ^ ((j & 1u) * 4u), u32(p.y) ^ ((j >> 1u) * 4u));
              let mapped_partner = ptgi_spatial_dispatch_pixel(physical_partner, f);
              let expected = mapped ^ vec2<u32>((j & 1u) << shift, (j >> 1u) << shift);
              if any(mapped_partner != expected) { failures++; }
            }
            if any(ptgi_spatial_dispatch_pixel(mapped, f) != vec2<u32>(p)) { failures++; }
          }
        }
      }
      for (var lane = 0u; lane < 64u; lane++) {
        for (var j = 0u; j < 4u; j++) {
          for (var k = 0u; k < 4u; k++) {
            let source = group_lane(lane, j, 4u, false);
            let receiver = group_lane(lane, k, 4u, false);
            if group_lane(receiver, j ^ k, 4u, false) != source { failures++; }
          }
        }
      }
      result[0] = vec4<f32>(f32(failures), ptgi_spatial_balance_weight(3.0, 7.0) + ptgi_spatial_balance_weight(7.0, 3.0), ptgi_spatial_balance_weight(1.0, 0.0), ptgi_spatial_balance_weight(1.0, 1.0));
      // Discrete proposal domains: target f = [2,3,5], with the second
      // proposal unable to sample endpoint zero. Sum both MIS expectations.
      let q0 = vec3<f32>(0.5, 0.3, 0.2);
      let q1 = vec3<f32>(0.0, 0.2, 0.8);
      let f = vec3<f32>(2.0, 3.0, 5.0);
      let own = dot(q0, f / (q0 + q1));
      let other = dot(q1, f / (q0 + q1));
      result[1] = vec4<f32>(own + other, own, other, 0.0);
    }
  `;
  const result = new Float32Array(8);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.equal(result[0], 0);
  assert.ok(Math.abs(result[1] - 1) < 1e-6);
  assert.equal(result[2], 1);
  assert.equal(result[3], 0.5);
  assert.ok(Math.abs(result[4] - 10) < 1e-5);
});

test("PTGI light hierarchy preserves Morton coverage, source flux and positive support", () => {
  const shader = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_light_tree_common.wgsl", import.meta.url),
    "utf8"
  );
  const sample = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_light_tree_sample.wgsl", import.meta.url),
    "utf8"
  );
  const source = `
    fn rtgi_far_pair_base(records: u32) -> u32 { return records - 100u; }
    fn safe_normalize(v: vec3<f32>) -> vec3<f32> { return v / max(length(v), 1e-12); }
    struct TreeParams { max_ray_length: f32 };
    var<private> params: TreeParams;
    ${shader}
    ${sample.slice(sample.indexOf("fn ptgi_tree_reachable"), sample.indexOf("fn ptgi_tree_leaf_weight"))}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn check() {
      params.max_ray_length=128.0;
      let a = PtgiLightNode(vec4<f32>(0.0,0.0,0.0,3.0),vec4<f32>(0.0,0.0,0.0,1.0),vec4<f32>(0.0,3.0,0.0,64.0),vec4<f32>(0.0,0.0,0.0,3.0));
      let b = PtgiLightNode(vec4<f32>(4.0,0.0,0.0,7.0),vec4<f32>(4.0,0.0,0.0,2.0),vec4<f32>(0.0,7.0,0.0,64.0),vec4<f32>(28.0,0.0,0.0,28.0));
      let merged = ptgi_tree_merge(a,b);
      let n = vec3<f32>(0.0,-1.0,0.0);
      result[0] = merged.lo_power.w;
      result[1] = merged.hi_radius.x;
      result[2] = merged.hi_radius.w;
      result[3] = merged.center_sum.x;
      result[4] = ptgi_tree_importance(merged,vec3<f32>(2.0,3.0,0.0),n);
      result[5] = ptgi_tree_importance(merged,vec3<f32>(2.0,-3.0,0.0),n);
      result[6] = ptgi_tree_importance(ptgi_tree_empty_node(),vec3<f32>(0.0),n);
      for (var z=0u; z<16u; z++) {
        for (var y=0u; y<16u; y++) {
          for (var x=0u; x<16u; x++) {
            let index = ptgi_tree_morton(vec3<u32>(x,y,z));
            result[7u+index] += 1.0;
          }
        }
      }
    }`;
  const result = new Float32Array(4103);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.deepEqual(Array.from(result.slice(0, 4)), [10, 4, 2, 28]);
  assert.ok(result[4] > result[5] && result[5] === 0);
  assert.equal(result[6], 0);
  assert.ok(result.slice(7).every((count) => count === 1));
});

test("PTGI neural gate weights clean changes above noisy transitions", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_neural.wgsl", import.meta.url),
    "utf8"
  );
  const gate = source.slice(
    source.indexOf("fn ptgi_history_response"),
    source.indexOf("fn ptgi_resolve")
  );
  const shader = `
    ${gate}
    @group(0) @binding(0) var<storage, read_write> scores: array<f32>;
    @compute @workgroup_size(1) fn check() {
      scores[0] = ptgi_history_response(vec4<f32>(0.0));
      scores[1] = ptgi_history_response(vec4<f32>(0.5, 0.0, 0.0, 0.0));
      scores[2] = ptgi_history_response(vec4<f32>(0.5, 1.0, 1.0, 1.0));
    }
  `;
  const scores = new Float32Array(3);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: scores } });
  assert.ok(scores[0] < 0.1);
  assert.ok(scores[1] > 0.9);
  assert.ok(scores[2] < 0.5);
});

test("PTGI blue noise stratifies each frame and separates neighboring directions in space and time", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_blue_noise.wgsl", import.meta.url),
    "utf8"
  );
  const mask = source.slice(source.indexOf("const PTGI_BLUE_NOISE"), source.indexOf(");"));
  const packed = mask.match(/0x[0-9a-f]+/g).map(Number);
  assert.equal(packed.length, 64);
  const rank = (index, frame) => (packed[index] >>> (6 * frame)) & 63;
  const distance = (a, b) => {
    const offset = Math.abs(a - b);
    return Math.min(offset, 8 - offset) ** 2;
  };
  const separation = (a, b) => distance(a & 7, b & 7) + distance(a >> 3, b >> 3);
  let spatial = 0;
  let temporal = 0;
  for (let frame = 0; frame < 4; frame++) {
    const strata = new Set();
    for (let i = 0; i < 64; i++) {
      const value = rank(i, frame);
      strata.add(value);
      spatial += separation(value, rank((i & 56) | ((i + 1) & 7), frame));
      spatial += separation(value, rank((i + 8) & 63, frame));
      temporal += separation(value, rank(i, (frame + 1) & 3));
    }
    assert.equal(strata.size, 64);
  }
  // Uncorrelated 8x8 toroidal offsets have mean squared distance 11.
  assert.ok(spatial / 512 > 11);
  assert.ok(temporal / 256 > 11);
});

test("PTGI shares full light between equally occluded receivers and limits cross-contact reuse", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_context.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${source.slice(source.indexOf("fn context_visibility"), source.indexOf("// A global lattice"))}
    @group(0) @binding(0) var<storage,read_write> values: array<f32>;
    @compute @workgroup_size(1) fn check() {
      values[0]=context_visibility(0.3, 0.3);
      values[1]=context_visibility(0.0, 0.3);
      values[2]=context_visibility(0.3, 0.0);
      values[3]=context_visibility(0.0, 0.02);
    }
  `;
  const values = new Float32Array(4).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: values } });
  assert.equal(values[0], 1);
  assert.ok(values[1] < 0.2 && values[1] > 0);
  assert.equal(values[1], values[2]);
  assert.ok(values[3] > 0.8);
});

test("PTGI separates supported short-hit loss from uniform or emissive illumination", () => {
  const read = (name) =>
    readFileSync(new URL("../../assets/engine/shaders/gi/" + name, import.meta.url), "utf8");
  const source = read("ptgi_variance.wgsl");
  const shader = `
    ${read("ptgi_contact.wgsl")}
    ${source.slice(source.indexOf("fn contact_loss"), source.indexOf("@compute"))}
    @group(0) @binding(0) var<storage, read_write> values: array<f32>;
    @compute @workgroup_size(1) fn check() {
      values[0] = contact_loss(10.0,10.0,vec2<f32>(4,4),10.0);
      values[1] = contact_loss(10.0,10.0,vec2<f32>(4,8),10.0);
      values[2] = contact_loss(10.0,10.0,vec2<f32>(4,0),10.0);
      values[3] = contact_loss(10.0,10.0,vec2<f32>(4,0),1.0);
      values[4] = contact_loss(0.0,0.0,vec2<f32>(0),0.0);
      for (var i = 0u; i < 64u; i++) {
        let fraction = f32(i & 15u) / 25.0;
        let confidence = f32(i % 14u) / 13.0;
        let previous = f32(i) / 128.0;
        let metadata = ptgi_contact_pack(fraction, confidence, previous);
        let signals = ptgi_contact_unpack(metadata);
        values[5u + i] = select(1.0,0.0,metadata > 0.0 && metadata < 1.0 && all(abs(signals - vec3<f32>(fraction,confidence,previous)) < vec3<f32>(1e-5)));
      }
    }
  `;
  const values = new Float32Array(69).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: values },
  });
  assert.ok(values[2] > 0.35 && values[2] <= 0.4);
  values[2] = 0;
  assert.ok(values.every((x) => x === 0));
});

test("PTGI tracks short hits and confidence separately and releases unsupported contact", () => {
  const contact = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_contact.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${contact}
    @group(0) @binding(0) var<storage, read_write> values: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let current = vec2<f32>(0.4, 0.4);
      let prior = vec2<f32>(0.2, 0.2);
      let cold = ptgi_contact_update(current, prior, 0.0);
      let mature = ptgi_contact_update(current, prior, 4.0);
      values[0] = cold.x;
      values[1] = cold.y;
      values[2] = mature.x;
      values[3] = mature.y;
      var state = vec2<f32>(0.6, 1.0);
      for (var i = 0u; i < 8u; i++) {
        let next = ptgi_contact_update(vec2<f32>(0.0), state, 4.0);
        state = ptgi_contact_unpack(ptgi_contact_pack(next.x, next.y, 0.0)).xy;
      }
      values[4] = state.x;
      values[5] = state.y;
      values[6] = ptgi_contact_pack(0.6, 1.0, 0.5);
    }
  `;
  const values = new Float32Array(7).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: values },
  });
  assert.deepEqual(values.slice(0, 2), new Float32Array([0.4, 0.4]));
  assert.ok(values[2] > values[3] && values[3] > 0.2 && values[2] < 0.4);
  assert.deepEqual(values.slice(4, 6), new Float32Array(2));
  assert.ok(values[6] > 0.99 && values[6] < 1);
});

test("PTGI variance responds to spatial scatter, sample support and temporal disagreement", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_variance.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${source.slice(source.indexOf("fn variance_risk"), source.indexOf("@compute"))}
    @group(0) @binding(0) var<storage, read_write> values: array<f32>;
    @compute @workgroup_size(1) fn check() {
      values[0] = variance_risk(1.0, 0.99999, 4.0, 4.0, 0.0);
      values[1] = variance_risk(1.0, 1.36, 4.0, 4.0, 0.0);
      values[2] = variance_risk(1.0, 1.36, 16.0, 16.0, 0.0);
      values[3] = variance_risk(1.0, 1.0, 4.0, 4.0, 0.1);
      values[4] = variance_risk(0.0, 0.0, 0.0, 0.0, 0.0);
    }
  `;
  const values = new Float32Array(5).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: values },
  });
  assert.equal(values[0], 0);
  assert.ok(values[1] > values[2] && values[2] > 0);
  assert.equal(values[3], 1);
  assert.equal(values[4], 0);
});

for (const head of ["risk", "radius", "uncertainty"]) {
  const dense = head !== "risk";
  const revealed = head === "uncertainty";
  const confidence = revealed ? 0 : 0.5;
  test(`PTGI ${head} gradients match finite differences for all 39 parameters`, () => {
    const source = readFileSync(
      new URL("../../assets/engine/shaders/gi/ptgi_online.wgsl", import.meta.url),
      "utf8"
    );
    const slice = (start, end) => source.slice(source.indexOf(start), source.indexOf(end));
    // WgslExec cannot branch on a bool struct field. Specialize the mode for each test.
    const targets = slice("fn online_targets", "@compute").replaceAll(
      "estimate.dense",
      String(dense)
    );
    const shader = `
    @group(0) @binding(0) var<storage, read> model: array<f32>;
    @group(0) @binding(1) var<storage, read_write> training: array<f32>;
    ${slice("struct OnlineEstimate", '#include "gi/ptgi_contact.wgsl"').replace("mat3x3<f32>", "array<vec3<f32>, 3>")}
    ${slice("fn model_row", "// Opposite probes")}
    struct OnlinePrior { shadow: f32, };
    ${targets}
    @compute @workgroup_size(1) fn check() {
      var estimate: OnlineEstimate;
      estimate.features = vec4<f32>(0.1, 0.2, 0.3, 0.4);
      estimate.confidence = ${confidence.toFixed(1)};
      estimate.revealed = ${revealed ? "1.0" : "0.0"};
      estimate.hidden = model_row(39u);
      estimate.weights = model_row(43u).xyz;
      let dense = ${dense};
      let scores = vec3<f32>(0, 0, model[46u]);
      let support = estimate.features.w;
      var prior: OnlinePrior;
      ${slice("result.bandwidth = scores.z", "result.valid = 1.0").replaceAll("result.", "estimate.")}
      estimate.colors[0] = vec3<f32>(1,0,0);
      estimate.colors[1] = vec3<f32>(0,1,0);
      estimate.colors[2] = vec3<f32>(0,0,1);
      let targets = online_targets(estimate, vec3<f32>(0.2,0.6,0.8));
      training[80] = targets.x;
      training[81] = targets.y;
      training[82] = targets.z;
      online_gradient(estimate, vec4<f32>(0.2,0.6,0.8,1.0), 0u);
      online_gradient(estimate, vec4<f32>(0.0), 40u);
      estimate.features = vec4<f32>(0.0,0.0,0.0,1.0);
      estimate.boundary = 0.0;
      estimate.colors[2] = estimate.colors[1];
      let corroborated = online_targets(estimate, estimate.colors[0]);
      let isolated = online_targets(estimate, vec3<f32>(0,0,1));
      training[83] = corroborated.x - isolated.x;
      training[84] = isolated.z - corroborated.z;
      estimate.colors[2] = vec3<f32>(0.0);
      let changed = online_targets(estimate, estimate.colors[1]);
      training[85] = isolated.y - changed.y;
    }
  `;
    const params = Float32Array.from({ length: 47 }, (_, i) => Math.sin(i) * 0.25);
    const features = [0.1, 0.2, 0.3, 0.4, confidence, 1];
    const predict = () => {
      const hidden = Array.from({ length: 4 }, (_, i) =>
        Math.tanh(features.reduce((v, x, j) => v + x * params[j * 4 + i], 0))
      );
      const scores = [0, 1, 2].map((i) =>
        hidden.reduce((v, x, j) => v + x * params[24 + i * 4 + j], params[36 + i])
      );
      const fine = 1 / (1 + 3 * Math.exp(-scores[0]));
      const history = revealed ? 0 : 1 / (1 + Math.exp(-scores[1]) / 6.875);
      params.set(hidden, 39);
      params.set([fine, 1 - fine, history, scores[2]], 43);
      const bandwidth = dense ? 1 / (1 + Math.exp((revealed ? 0 : 0.8) - scores[2])) : scores[2];
      return [fine, history, bandwidth];
    };
    predict();
    const gradient = new Float32Array(86).fill(NaN);
    new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
      0: { 0: params, 1: gradient },
    });
    const cross_entropy = (probability, expected) =>
      -expected * Math.log(probability) - (1 - expected) * Math.log1p(-probability);
    const loss = () => {
      const [fine, history, risk] = predict();
      return (
        cross_entropy(fine, gradient[80]) +
        (revealed ? 0 : cross_entropy(history, gradient[81])) +
        (dense ? cross_entropy(risk, gradient[82]) : 0.5 * (risk - gradient[82]) ** 2)
      );
    };
    for (let i = 0; i < 39; i++) {
      const initial = params[i];
      params[i] = initial + 0.001;
      const high = loss();
      params[i] = initial - 0.001;
      const low = loss();
      params[i] = initial;
      assert.ok(Math.abs(gradient[i] - (high - low) / 0.002) < 1e-5, "parameter " + i);
    }
    assert.equal(gradient[39], 1);
    assert.ok(gradient.subarray(40, 80).every((x) => x === 0));
    assert.ok(gradient[83] > 0, "corroborated detail favors the narrow kernel");
    assert.ok(gradient[84] > 0, "isolated noise favors broader reconstruction");
    if (revealed) {
      assert.equal(gradient[81], 0);
      assert.equal(gradient[85], 0);
      assert.ok(
        gradient[84] > 0.95,
        "a corroborated correction removes nearly all of the residual"
      );
    } else {
      assert.ok(gradient[85] > 0, "corroborated change reduces persistence");
    }
  });
}

test("PTGI uncertainty requires fast motion and rejected history after startup", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    struct Prior { count: f32, };
    struct Estimate { features: vec4<f32>, revealed: f32, };
    fn evaluate(dense: bool, history: u32, age: f32, motion_pixels: f32) -> vec3<f32> {
      let update_params = vec4<u32>(0, 0, history, 0);
      var prior: Prior;
      prior.count = age;
      var result: Estimate;
      let contrast = 0.125;
      ${source.slice(source.indexOf("result.revealed ="), source.indexOf("result.confidence ="))}
      return vec3<f32>(result.revealed, result.features.x, result.features.z);
    }
    @group(0) @binding(0) var<storage, read_write> samples: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      samples[0] = vec4<f32>(evaluate(true, 1u, 0, 6), 0);
      samples[1] = vec4<f32>(evaluate(true, 0u, 0, 6), 0);
      samples[2] = vec4<f32>(evaluate(true, 1u, 1, 6), 0);
      samples[3] = vec4<f32>(evaluate(true, 1u, 0, 5), 0);
      samples[4] = vec4<f32>(evaluate(false, 1u, 0, 6), 0);
    }
  `;
  const samples = new Float32Array(20).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: samples },
  });
  assert.deepEqual(Array.from(samples.subarray(0, 4)), [1, 1, 0.5, 0]);
  assert.ok(samples.subarray(4).every((x) => x === 0));
});

test("PTGI teacher excludes its own ray and restores it once for display", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    struct Token { color: vec4<f32>, feature: vec4<f32>, normal: vec3<f32>, position: vec3<f32>, };
    var<private> tokens: array<Token, 144>;
    @group(0) @binding(0) var<storage, read_write> result: array<vec4<f32>>;
    fn online_predict(narrow: vec4<f32>, wide: vec4<f32>, prior: f32, pixel: vec2<i32>, dense: bool, hold_out: bool) -> vec4<f32> {
      return vec4<f32>(narrow.x, wide.x, narrow.w, wide.w);
    }
    fn online_gradient(prediction: vec4<f32>, held: vec4<f32>, slot: u32) {
      result[slot] = prediction;
    }
    fn estimate(teacher: bool, slot: u32, dense: bool, pitch: i32) -> vec4<f32> {
      let center = vec2<i32>(2);
      let pixel = vec2<i32>(4);
      let prior = 0.0;
      let axis = vec2<f32>(0);
      let tolerance = 0.01;
      let query = tokens[2 * pitch + 2];
      ${source.slice(source.indexOf("var narrow ="), source.indexOf("fn online_targets"))}
    @compute @workgroup_size(1) fn check() {
      for (var i = 0; i < 2; i++) {
        let pitch = 8 + i * 4;
        let index = 2 * pitch + 2;
        tokens[index].normal = vec3<f32>(0,0,1);
        tokens[index].feature = vec4<f32>(4,4,0,0);
        tokens[index].color = vec4<f32>(7,0,0,1);
        tokens[index + 1].normal = vec3<f32>(0,0,1);
        tokens[index + 1].feature = vec4<f32>(5,4,0,0);
        tokens[index + 1].color = vec4<f32>(1,0,0,1);
        result[i + 2] = estimate(true, u32(i), i == 1, pitch);
        result[i + 4] = estimate(false, u32(i), i == 1, pitch);
        tokens[index].color = vec4<f32>(0);
        tokens[index + 1].color = vec4<f32>(0);
      }
    }
  `;
  const result = new Float32Array(24).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  for (let i = 0; i < 8; i++) {
    assert.ok(result[i] > 0 && result[i] < 1);
    assert.ok(Math.abs(result[i + 8] - result[i] - (i % 4 < 2 ? 7 : 1)) < 1e-5);
    assert.ok(Math.abs(result[i + 8] - result[i + 16]) < 1e-5);
  }
});

test("PTGI preserves measured shadow detail only with mature, well-supported samples", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_context.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${source.slice(source.indexOf("fn context_light"), source.indexOf("@compute"))}
    @group(0) @binding(0) var<storage, read_write> samples: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      let total = vec4<f32>(10,5,0,5);
      let shadow = vec4<f32>(0,0,0,4);
      samples[0] = vec4<f32>(context_light(shadow, total, 0.0),1);
      samples[1] = vec4<f32>(context_light(shadow, total * 0.2, 0.0),1);
      samples[2] = vec4<f32>(context_light(vec4<f32>(0,0,0,2), total, 0.0),1);
      samples[3] = vec4<f32>(context_light(vec4<f32>(4,2,0,4), total, 0.0),1);
      samples[4] = vec4<f32>(context_light(shadow, total, 1.0),1);
    }
  `;
  const samples = new Float32Array(20).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: samples },
  });
  assert.ok(Math.abs(samples[0] - 1.04) < 1e-6);
  assert.equal(samples[0], 2 * samples[1]);
  assert.equal(samples[2], 0);
  assert.ok(Math.abs(samples[16] - 1.84) < 1e-6);
  for (let i = 4; i < 16; i += 4) {
    assert.deepEqual(Array.from(samples.subarray(i, i + 4)), [2, 1, 0, 1]);
  }
});

test("PTGI anisotropic kernels follow the edge and stay circular on fresh receivers", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_context.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${source.slice(source.indexOf("struct ContextKey"), source.indexOf("fn context_key"))}
    fn response(axis: vec2<f32>, offset: vec2<f32>) -> f32 {
      let width = 6.0;
      ${source.slice(source.indexOf("let along ="), source.indexOf("var total ="))}
      ${source.slice(source.indexOf("let across ="), source.indexOf("let stability ="))}
      return radial * radial;
    }
    @group(0) @binding(0) var<storage, read_write> result: array<vec2<f32>>;
    @compute @workgroup_size(1) fn check() {
      var query: ContextKey;
      query.normal = vec3<f32>(0,0,1);
      query.light = vec4<f32>(1,1,1,4);
      keys[59] = query;
      keys[61] = query;
      keys[49] = query;
      keys[71] = query;
      let x = vec2<f32>(4,0);
      let y = vec2<f32>(0,4);
      let flat = context_axis(query,60,11,6,1);
      result[0] = vec2<f32>(response(flat,x),response(flat,y));
      keys[61].light = vec4<f32>(8,8,8,4);
      let edge = context_axis(query,60,11,6,1);
      result[1] = vec2<f32>(response(edge,x),response(edge,y));
      let fresh = context_axis(query,60,11,6,0);
      result[2] = vec2<f32>(response(fresh,x),response(fresh,y));
      keys[71].light = keys[61].light;
      keys[61] = query;
      let rotated = context_axis(query,60,11,6,1);
      result[3] = vec2<f32>(response(rotated,x),response(rotated,y));
    }
  `;
  const result = new Float32Array(8).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: result } });
  assert.equal(result[0], result[1]);
  assert.ok(result[2] < result[0] && result[3] > result[0]);
  assert.equal(result[4], result[0]);
  assert.equal(result[5], result[1]);
  assert.equal(result[6], result[3]);
  assert.equal(result[7], result[2]);
});

test("PTGI history repair favors stable matching donors and releases them at maturity", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_context.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${source.slice(source.indexOf("fn context_visibility"), source.indexOf("// A global lattice"))}
    @group(0) @binding(0) var<storage, read_write> values: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let mature = context_reliability(4.0, 0.0);
      let same = context_visibility(0.3, 0.3);
      let across = context_visibility(0.3, 0.0);
      values[0] = context_repair(1.0, mature, same);
      values[1] = context_repair(1.0, mature, across);
      values[2] = context_repair(0.0, mature, same);
      values[3] = context_repair(1.0, context_reliability(1.0, 0.0), same);
      values[4] = context_repair(1.0, context_reliability(4.0, 0.5), same);
      values[5] = context_repair(0.5, mature, same);
    }
  `;
  const values = new Float32Array(6).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: values } });
  assert.ok(values[0] > values[5] && values[5] > values[1]);
  assert.deepEqual(values.slice(2, 5), new Float32Array([1, 1, 1]));
});

test("PTGI context borrows stable light only on matching planes and releases it at maturity", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_context.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${source.slice(source.indexOf("struct ContextKey"), source.indexOf("fn context_key"))}
    struct View { view_position: vec4<f32>, };
    var<private> view_buffer: array<View, 1>;
    fn gather(age: f32, gap: f32, dense: bool, risk: f32) -> vec3<f32> {
      let pixel = vec2<i32>(3);
      let origin = vec2<i32>(-4);
      ${source.slice(source.indexOf("let spacing ="), source.indexOf("let origin ="))}
      let center = 5u * pitch + 5u;
      let view = 0u;
      let revealed = dense && age == 1.0;
      let variance_guided = false;
      let guided = false;
      var query: ContextKey;
      query.light = vec4<f32>(1,0,0,age);
      query.normal = vec3<f32>(0,0,1);
      keys[center].normal = query.normal;
      keys[center].position = vec3<f32>(0,0,gap);
      keys[center].light = vec4<f32>(1,0,0,4);
      keys[center].correction = vec3<f32>(-1,1,0);
      ${source.slice(source.indexOf("let young ="), source.indexOf("var light = context_light"))}
      return total.rgb / total.w;
    }
    @group(0) @binding(0) var<storage, read_write> samples: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      samples[0] = vec4<f32>(gather(1,0,false,0),1);
      samples[1] = vec4<f32>(gather(4,0,false,0),1);
      samples[2] = vec4<f32>(gather(1,1,false,0),1);
      keys[55] = ContextKey();
      samples[3] = vec4<f32>(gather(1,0,true,0),1);
      samples[4] = vec4<f32>(gather(4,0,true,0),1);
      samples[5] = vec4<f32>(gather(1,1,true,0),1);
      samples[6] = vec4<f32>(gather(1,0,true,1),1);
      samples[7] = vec4<f32>(gather(1,1,true,1),1);
    }
  `;
  const samples = new Float32Array(32).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: samples },
  });
  assert.ok(samples[1] > 0.75 && samples[1] < 1);
  assert.ok(Math.abs(samples[0] + samples[1] - 1) < 1e-6);
  assert.deepEqual(Array.from(samples.subarray(4, 12)), [1, 0, 0, 1, 1, 0, 0, 1]);
  assert.ok(samples[25] > samples[13], "uncertainty increases trusted same-plane support");
  assert.deepEqual(Array.from(samples.subarray(28)), [1, 0, 0, 1]);
  assert.ok(samples[13] > 0.75 && samples[13] < 1);
  assert.deepEqual(Array.from(samples.subarray(16, 24)), [1, 0, 0, 1, 1, 0, 0, 1]);
});

test("PTGI online limits early excursions and releases the limit as history matures", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_resolve.wgsl", import.meta.url),
    "utf8"
  );
  const blend = source.slice(source.indexOf("fn online_blend"), source.indexOf("fn online_tap"));
  const shader = `
    ${blend}
    @group(0) @binding(0) var<storage, read_write> values: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let young = vec4<f32>(8.0, 0.0, 0.0, 1.0);
      let prior = vec4<f32>(1.0, 0.0, 0.0, 0.75);
      values[0] = online_blend(young, vec4<f32>(0.0)).x;
      values[1] = online_blend(young, prior).x;
      values[2] = online_blend(vec4<f32>(young.rgb, 8.0), prior).x;
      values[3] = online_blend(vec4<f32>(1.0, 0.0, 0.0, 2.0), prior).x;
      values[4] = online_blend(vec4<f32>(0.0), prior).x;
    }
  `;
  const values = new Float32Array(5).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: values } });
  assert.equal(values[0], 8);
  assert.ok(Math.abs(values[1] - 1.108) < 1e-5);
  assert.equal(values[2], 2.75);
  assert.equal(values[3], 1);
  assert.equal(values[4], 0);
});

test("PTGI tiled contact shading rejects light across corners and ignores receding surfaces", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_resolve.wgsl", import.meta.url),
    "utf8"
  );
  const shader = `
    ${source.slice(source.indexOf("struct OnlineTap"), source.indexOf("fn online_blend"))}
    struct View { view_position: vec4<f32>, };
    var<private> view_buffer: array<View, 1>;
    ${source.slice(source.indexOf("fn online_spatial"), source.indexOf("fn online_change"))}
    @group(0) @binding(0) var<storage, read_write> values: array<vec4<f32>>;
    @compute @workgroup_size(1) fn check() {
      tile[68].light = vec4<f32>(1,1,1,8);
      tile[68].normal = vec3<f32>(0,0,1);
      tile[69].light = vec4<f32>(99,0,0,8);
      tile[69].position = vec3<f32>(0.01,0,0.01);
      tile[69].normal = vec3<f32>(-1,0,0);
      values[0] = online_spatial(68,0u,1.0);
      tile[69].light = vec4<f32>(0,0,0,8);
      values[3] = online_spatial(68,0u,1.0);
      tile[69].position = vec3<f32>(0.01,0,-0.01);
      values[1] = online_spatial(68,0u,1.0);
      tile[69].position = vec3<f32>(1,0,1);
      values[2] = online_spatial(68,0u,1.0);
    }
  `;
  const values = new Float32Array(16).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: values } });
  assert.ok(Math.abs(values[3] - (1 - (0.29 + 0.05 / (1 + 3 * Math.sqrt(3))) * 0.45)) < 1e-6);
  assert.deepEqual(Array.from(values.subarray(0, 3)), [1, 1, 1]);
  assert.ok(values.subarray(4, 12).every((v) => v === 1));
  assert.ok(values[15] < values[3] && values[15] > 0.5);
});

test("PTGI shadow history keeps risk and occlusion distinct and rejects stale receivers", () => {
  const read = (name) =>
    readFileSync(new URL("../../assets/engine/shaders/gi/" + name, import.meta.url), "utf8");
  const kernel = read("ptgi_online.wgsl");
  const resolve = read("ptgi_online_resolve.wgsl");
  const shader = `
    struct Prediction { revealed: f32, valid: f32, bandwidth: f32, shadow: f32, };
    ${kernel.slice(kernel.indexOf("fn online_metadata"), kernel.indexOf("@compute"))}
    ${resolve.slice(resolve.indexOf("fn online_shadow"), resolve.indexOf("fn online_change"))}
    @group(0) @binding(0) var<storage, read_write> samples: array<f32>;
    @compute @workgroup_size(1) fn check() {
      samples[0] = online_metadata(0.0, 0.0);
      samples[1] = online_metadata(1.0, 0.0);
      samples[2] = online_metadata(1.0, 0.5);
      samples[3] = online_shadow(0.2, 0.2, 0.9, 8.0);
      samples[4] = online_shadow(0.0, 0.3, 0.0, 1.0);
      samples[5] = online_shadow(0.3, 0.3, 0.9, 0.0);
      samples[6] = online_shadow(0.3, 0.0, 0.9, 2.0);
      samples[7] = online_shadow(0.3, 0.0, 0.9, 8.0);
      samples[8] = online_metadata(0.5, 0.25);
      samples[9] = online_shadow(0.1, 0.3, 0.0, 1.0);
      for (var i = 0u; i < 32u; i++) {
        var result: Prediction;
        result.revealed = 1.0;
        result.valid = 1.0;
        result.bandwidth = f32(i) / 31.0;
        ${kernel.slice(kernel.indexOf("let metadata = result.valid"), kernel.indexOf("textureStore(reconstructed"))}
        samples[10u + i] = metadata;
      }
    }
  `;
  const samples = new Float32Array(42).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, {
    0: { 0: samples },
  });
  assert.deepEqual(Array.from(samples.subarray(0, 3)), [1, 32, 2048]);
  for (let i = 0; i < 32; i++) assert.equal(samples[10 + i], i + 1.5);
  assert.equal(((samples[8] - 1) >> 5) / 128, 0.25);
  assert.equal((samples[8] - 1) & 31, 16);
  assert.ok(Math.abs(samples[3] - 0.2) < 1e-6);
  assert.equal(samples[4], 0);
  assert.ok(Math.abs(samples[9] - 0.03) < 1e-6);
  assert.equal(samples[5], 0);
  assert.ok(samples[6] > 0 && samples[6] < samples[7] && samples[7] < 0.3);
});

test("PTGI lighting evidence requires mature, consistent changes over the footprint", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_resolve.wgsl", import.meta.url),
    "utf8"
  );
  const change = source.slice(source.indexOf("fn online_change"), source.indexOf("@compute"));
  const shader = `
    const spatial = 0u;
    const temporal = 1u;
    var<private> age: f32;
    var<private> level: f32;
    var<private> isolated: bool;
    fn load_sample(kind: u32, pixel: vec2<i32>, mip: i32) -> vec4<f32> {
      if kind == temporal {return vec4<f32>(1.0);}
      let value = select(level, 1.0, isolated && any(pixel != vec2<i32>(12)));
      return vec4<f32>(vec3<f32>(value), age);
    }
    ${change.replaceAll("textureLoad(", "load_sample(")}
    @group(0) @binding(0) var<storage, read_write> values: array<f32>;
    @compute @workgroup_size(1) fn check() {
      let p = vec2<i32>(12);
      let size = vec2<u32>(25);
      age = 4.0;
      level = 3.0;
      values[0] = online_change(p, size);
      level = 0.25;
      values[1] = online_change(p, size);
      isolated = true;
      values[2] = online_change(p, size);
      isolated = false;
      age = 3.0;
      values[3] = online_change(p, size);
    }
  `;
  const values = new Float32Array(4).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: values } });
  assert.equal(values[0], 1);
  assert.equal(values[1], -1);
  assert.ok(Math.abs(values[2]) < 0.5);
  assert.equal(values[3], 0);
});

test("PTGI limits moving radiance feedback while allowing confirmed light changes", () => {
  const source = readFileSync(
    new URL("../../assets/engine/shaders/gi/ptgi_online_resolve.wgsl", import.meta.url),
    "utf8"
  );
  const feedback = source.slice(
    source.indexOf("let startup_limit ="),
    source.indexOf("let packed_tail")
  );
  const shader = `
    struct Tap { speed: f32, };
    var<private> tile: array<Tap, 1>;
    fn evaluate(speed: f32, change: f32, persistence: f32, step_size: f32, light_level: f32) -> vec2<f32> {
      let index = 0;
      let guided = false;
      let previous_shadow = 0.0;
      let attenuation = 0.0;
      tile[index].speed = speed;
      let previous = vec4<f32>(light_level, 0, 0, persistence);
      let result = vec4<f32>(light_level + step_size, 0, 0, 4);
      let filtered = result;
      let candidate = result.rgb;
      let current = vec4<f32>(2, 0, 0, 4);
      let young = 0.0;
      ${feedback}
      return vec2<f32>(light.x, seed.x);
    }
    fn reveal_light(neighbor: f32, age: f32, shadow: f32, occlusion: f32, persistence: f32, guided: bool) -> vec2<f32> {
      let index = 0;
      tile[index].speed = 5;
      let previous_shadow = shadow;
      let attenuation = occlusion;
      let previous = vec4<f32>(1, 0, 0, persistence);
      let result = vec4<f32>(1, 0, 0, age);
      let filtered = vec4<f32>(neighbor, 0, 0, age);
      let candidate = filtered.rgb;
      let current = vec4<f32>(3, 0, 0, age);
      let young = 1.0 - smoothstep(1.0, 3.0, age);
      let change = 0.0;
      ${feedback}
      return vec2<f32>(light.x, seed.x);
    }
    @group(0) @binding(0) var<storage, read_write> values: array<vec2<f32>>;
    @compute @workgroup_size(1) fn check() {
      values[0] = evaluate(5, 0, 0.95, 0.05, 1);
      values[1] = evaluate(5, 1, 0.95, 0.05, 1);
      values[2] = evaluate(0, 0, 0.95, 0.05, 1);
      values[3] = evaluate(5, 0, 0, 0.05, 1);
      values[4] = evaluate(20, 0, 0.95, 0.05, 1);
      values[5] = evaluate(20, 1, 0.95, 0.05, 1);
      values[6] = evaluate(5, 0, 0.95, 10, 1);
      values[7] = evaluate(5, 0, 0.95, 0.05, 0.1);
      values[8] = evaluate(50, 0, 0.95, 0.05, 1);
      values[9] = evaluate(50, 1, 0.95, 0.05, 1);
      values[10] = reveal_light(2, 1, 0, 0, 0.9, true);
      values[11] = reveal_light(2, 2, 0, 0, 0.9, true);
      values[12] = reveal_light(2, 3, 0, 0, 0.9, true);
      values[13] = reveal_light(2, 1, 0.1, 0, 0.9, true);
      values[14] = reveal_light(2, 1, 0, 0.1, 0.9, true);
      values[15] = reveal_light(2, 1, 0, 0, 0, true);
      values[16] = reveal_light(2, 1, 0, 0, 0.9, false);
      values[17] = reveal_light(1.01, 1, 0, 0, 0.9, true);
    }
  `;
  const values = new Float32Array(36).fill(NaN);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups("check", 1, { 0: { 0: values } });
  const spatial_weight = 0.26 * 0.75 ** 2 * (3 - 2 * 0.75);
  const expected = (limit) =>
    1 + 0.05 * spatial_weight + (1 - spatial_weight) * 1.2 * 0.135 * limit;
  assert.ok(Math.abs(values[0] - expected(0.03)) < 1e-6);
  assert.ok(Math.abs(values[14] - (0.1 + 0.3 * 0.135 * 0.03)) < 1e-6);
  assert.equal(values[14], values[15]);
  assert.equal(values[0], values[1]);
  assert.ok(values[12] > values[0] && values[12] < 1.025);
  assert.equal(values[12], values[13]);
  assert.ok(values[2] > 1.1);
  assert.equal(values[2], values[3]);
  assert.ok(values.subarray(4, 8).every((value) => Math.abs(value - 1.05) < 1e-5));
  assert.ok(values[8] < expected(0.0045) && values[8] > values[16]);
  assert.ok(Math.abs(values[16] - (1 + 1.2 * 0.135 * 0.0045)) < 1e-6);
  assert.equal(values[16], values[17]);
  assert.equal(values[18], values[2]);
  assert.equal(values[19], values[3]);
  assert.equal(values[9], values[8]);
  assert.equal(values[10], values[2]);
  assert.equal(values[11], values[3]);
  assert.ok(values[20] > 1.5 && values[20] < 2);
  assert.equal(values[20], values[21]);
  assert.ok(values[22] > 1.1 && values[22] < values[20]);
  for (const index of [24, 26, 28, 32]) {
    assert.ok(values[index] >= 1 && values[index] < 1.02);
  }
  assert.equal(values[30], 2);
  assert.ok(Math.abs(values[34] - values[26]) < 1e-6);
});
