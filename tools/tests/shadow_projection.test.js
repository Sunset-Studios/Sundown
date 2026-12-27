import { readFileSync } from "node:fs";
import { WgslExec, WgslParser } from "wgsl_reflect/wgsl_reflect.module.js";
import assert from "node:assert/strict";
import test from "node:test";
import { mat4, vec3 } from "gl-matrix";
import {
  compute_directional_light_view_projection,
  VSM_VIRTUAL_DIM,
  VSM_WORLD_UNITS_PER_PAGE,
} from "../../engine/src/renderer/shadows/shadow_utils.js";

test("directional shadow rotation stays fixed and translation tracks whole texels", () => {
  for (const direction of [
    [30, 55, 40],
    [0, 1, 0],
    [0, -1, 0],
  ]) {
    const light = vec3.normalize(vec3.create(), direction);
    let previous_view;
    for (const x of [0, 205.515, 205.516, -1100.221]) {
      const center = [x, 40.4267, 273.94];
      const inverse = mat4.fromTranslation(mat4.create(), center);
      const { view, proj } = compute_directional_light_view_projection(inverse, light, 100000);
      if (previous_view) {
        assert.deepEqual(view.slice(0, 12), previous_view.slice(0, 12));
      }
      previous_view = view;
      const vp = mat4.multiply(mat4.create(), proj, view);
      const projected_center = vec3.transformMat4(vec3.create(), center, vp);
      for (const axis of [0, 1]) {
        assert.ok(Number.isInteger(vp[12 + axis] * VSM_VIRTUAL_DIM * 0.5));
        assert.ok(Math.abs(projected_center[axis]) <= 1.1 / VSM_VIRTUAL_DIM);
      }
      assert.ok(projected_center[2] > 0 && projected_center[2] < 1);
    }
  }
});

test("cached shadow tiles refresh only when snapped movement changes their world texels", () => {
  const shader = readFileSync(
    new URL("../../assets/engine/shaders/shadow/as_vsm/evict_unused_pages.wgsl", import.meta.url),
    "utf8"
  );
  const helper = shader.slice(shader.indexOf("fn vsm_tile_wrapped"), shader.indexOf("@compute"));
  const source = `
    ${helper}
    @group(0) @binding(0) var<storage, read> translations: array<vec4<f32>>;
    @group(0) @binding(1) var<storage, read_write> results: array<u32>;
    @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id: vec3<u32>) {
        let offset = translations[id.x];
        let first = vec2<f32>(f32(id.y), f32(id.z)) * 128.0;
        let wrapped = vsm_tile_wrapped(first, 128.0, 4096.0, offset.xy, offset.zw);
        results[id.x * 1024u + id.y * 32u + id.z] = select(0u, 1u, wrapped);
    }`;
  const cases = [
    [0, 0, 1, -1],
    [37, -42, 37, -42],
    [129, -150, 127, -149],
    [1, -2, 4097, -2],
  ];
  const results = new Uint32Array(cases.length * 1024);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("check", [cases.length, 32, 32], {
    0: { 0: new Float32Array(cases.flat()), 1: results },
  });
  function crosses(tile, before, after) {
    for (let p = tile * 128; p < (tile + 1) * 128; p++) {
      if (Math.floor((p + before) / 4096) !== Math.floor((p + after) / 4096)) return true;
    }
    return false;
  }
  for (const [i, [x0, y0, x1, y1]] of cases.entries()) {
    for (let x = 0; x < 32; x++)
      for (let y = 0; y < 32; y++) {
        assert.equal(
          results[i * 1024 + x * 32 + y],
          Number(crosses(x, x0, x1) || crosses(y, y0, y1)),
          `movement ${i} tile ${x},${y}`
        );
      }
  }
});


test("directional shadow snapping is unaffected by raster jitter at a texel boundary", () => {
  const light = vec3.fromValues(0, 0, 1);
  const position = vec3.fromValues(VSM_WORLD_UNITS_PER_PAGE * 0.51, 0, 1);
  const logical_inverse = mat4.fromTranslation(mat4.create(), position);
  const expected = compute_directional_light_view_projection(logical_inverse, light, 1000).snapped_center;
  const old_centers = [];
  for (const jitter of [[0.0002, 0], [-0.0002, 0]]) {
    const inverse = mat4.translate(mat4.create(), logical_inverse, [-jitter[0], -jitter[1], 0]);
    old_centers.push(Array.from(compute_directional_light_view_projection(inverse, light, 1000).snapped_center));
    assert.deepEqual(compute_directional_light_view_projection(inverse, light, 1000, jitter).snapped_center, expected);
  }
  assert.notDeepEqual(old_centers[0], old_centers[1]);
});
