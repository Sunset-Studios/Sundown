import assert from "node:assert/strict";
import test from "node:test";
import { mat4, vec3 } from "gl-matrix";
import {
  compute_directional_light_view_projection,
  VSM_VIRTUAL_DIM,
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
