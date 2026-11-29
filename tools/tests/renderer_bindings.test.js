import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import test from "node:test";
import { WgslExec, WgslParser } from "wgsl_reflect/wgsl_reflect.module.js";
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

test("visibility position correction survives the half-float motion channel", () => {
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
    };
    @group(0) @binding(0) var<storage, read_write> results: array<vec4<f32>>;
    @group(0) @binding(1) var<storage, read> view_buffer: array<TestView>;

    fn safe_normalize(value: vec3<f32>) -> vec3<f32> {
        return normalize(value);
    }

    // A distant off-axis pixel whose depth reconstruction lies below the floor.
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
            let residual = visibility_encode_position_correction(position, vec2<f32>(0.5), 0.99, i);
            let stored = unpack2x16float(pack2x16float(vec2<f32>(residual, 0.0))).x;
            let corrected = visibility_reconstruct_corrected_position(vec2<f32>(0.5), 0.99, stored, i);
            results[i] = vec4<f32>(corrected - position, stored);
        }
    }
  `;
  const results = new Float32Array(8);
  const view_stride = 24;
  const views = new Float32Array(view_stride * 2);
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
