import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import test from "node:test";
import { WgslExec, WgslParser, WgslReflect } from "wgsl_reflect/wgsl_reflect.module.js";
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

test("visibility corrects lateral and depth error through the half-float motion channel", () => {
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

    // Depth reconstruction below the floor, with additional lateral error in perspective.
    fn reconstruct_world_position(uv: vec2<f32>, depth: f32, view_index: u32) -> vec3<f32> {
        return vec3<f32>(select(600.04, 600.0, view_index == 1u), -0.05, 800.0);
    }

    ${helper}

    @compute @workgroup_size(1) fn cs() {
        // Both triangle positions are on y=0, toward the camera from the depth sample.
        let perspective_position = vec3<f32>(599.25094, 0.0, 799.00125);
        let orthographic_position = vec3<f32>(600.0, 0.0, 800.0);
        for (var i = 0u; i < 2u; i = i + 1u) {
            let position = select(perspective_position, orthographic_position, i == 1u);
            let uv = vec2<f32>(0.1245, 0.52478125);
            let residual = visibility_encode_position_correction(position, uv, 0.99, i);
            let stored = unpack2x16float(pack2x16float(vec2<f32>(residual, 0.0))).x;
            let corrected = visibility_reconstruct_corrected_position(uv, 0.99, stored, i);
            results[i] = vec4<f32>(corrected - position, stored);
        }
    }
  `;
  const results = new Float32Array(8);
  const view_stride = 40;
  const views = new Float32Array(view_stride * 2);
  views[0] = views[5] = 1;
  views.set([0.001, -0.0005], 8);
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
  assert.equal(reflect.structs.find(({ name }) => name === "RTGIRayWork").size, 32);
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
        let gap = vec3<f32>(0.0, 0.0, 0.03);
        let tilted = 0x4000u;
        result[0] = u32(surface_cache_matches(tangent, 0u, 0u, 0.5));
        result[1] = u32(surface_cache_matches(gap, 0u, 0u, 0.5));
        result[2] = u32(surface_cache_matches(tangent, tilted, 0u, 0.5));
        result[3] = u32(surface_cache_matches(tangent, 0u, tilted, 0.5));
        result[4] = u32(surface_cache_matches(vec3<f32>(0.0), 0u, 0xffffu, 0.5));
    }
  `;
  const result = new Uint32Array(5);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  assert.deepEqual([...result], [1, 0, 0, 0, 0]);
});

const src_common = readFileSync(
  new URL("../../assets/engine/shaders/gi/src_common.wgsl", import.meta.url),
  "utf8"
);

test("RTGI samples new directions on successive visits to the same receiver", () => {
  const source = `
    struct Frame { frame_index: f32, };
    var<private> frame_info: Frame;
    fn hash(x: u32) -> u32 { return x; }
    ${src_common}
    @group(0) @binding(0) var<storage, read_write> indices: array<u32>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
        frame_info.frame_index = f32(id.x * 4u);
        indices[id.x] = src_world_ray_index(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.075);
    }
  `;
  const indices = new Uint32Array(16);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 16, { 0: { 0: indices } });
  assert.equal(new Set(indices).size, indices.length);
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
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", [4, 3, 4], {
    0: { 0: visits },
  });
  assert.deepEqual([...visits], Array(35).fill(1));
});
