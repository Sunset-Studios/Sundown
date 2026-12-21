import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";
import { vec3 } from "gl-matrix";
import { InputProcessor } from "../../engine/src/input/input_processor.js";
import { InputRange } from "../../engine/src/input/input_types.js";

const hooks = registerHooks({
  load(url, context, next_load) {
    if (url.endsWith("/renderer/renderer.js"))
      return {
        format: "module",
        shortCircuit: true,
        source: "export class Renderer { static get() { return this; } }",
      };
    if (url.endsWith("/core/shared_data.js"))
      return {
        format: "module",
        shortCircuit: true,
        source: "export class SharedViewBuffer { static get_view_data() { return this; } }",
      };
    return next_load(url, context);
  },
});
const { FreeformArcballControlProcessor } =
  await import("../../engine/src/core/subsystems/freeform_arcball_control_processor.js");
const { SharedViewBuffer: view } = await import("../../engine/src/core/shared_data.js");
const { Renderer } = await import("../../engine/src/renderer/renderer.js");
const { InputProvider } = await import("../../engine/src/input/input_provider.js");
hooks.deregister();

globalThis.__DEV__ = false;
globalThis.document = { pointerLockElement: null };
Renderer.canvas = {
  width: 1600,
  height: 800,
  clientWidth: 800,
  clientHeight: 400,
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 400 }),
};
InputProvider.push_context(InputProvider.default_context());

function drag(type, fps, dy = 20) {
  const camera = new FreeformArcballControlProcessor();
  const input = (InputProvider.processor = new InputProcessor());
  view.view_position = [0, 0, -10, 1];
  view.view_rotation = [0, 0, 0, 1];
  const event = { pointerType: type, isPrimary: true, clientX: 100, clientY: 100, button: 0 };
  if (type === "mouse") input.handle_key_down({ code: "ShiftLeft" });
  input.handle_pointer_down(event);
  for (let i = 0; i < 8; i++) {
    event.clientX += 10;
    event.clientY += dy / 8;
    input.handle_pointer_move(event);
  }
  if (type === "touch") input.handle_pointer_up(event);
  for (let i = 0; i < fps; i++) {
    InputProvider.update(1 / fps);
    camera.update(1 / fps);
    assert.ok(Math.abs(vec3.length(view.view_position) - 10) < 0.0001);
    if (i === 0) assert.ok(view.view_position[0] < 0 && view.view_position[0] > -2);
  }
  assert.equal(camera.pending_yaw, 0);
  return vec3.transformQuat(vec3.create(), [0, 0, 1], view.view_rotation);
}

test("arcball preserves the pivot and integrates all pointer travel once across frame rates", () => {
  for (const type of ["mouse", "touch"])
    for (const fps of [30, 60, 144]) {
      const direction = drag(type, fps);
      assert.ok(Math.abs(Math.atan2(direction[0], direction[2]) - 0.3) < 0.0001);
      assert.ok(Math.abs(Math.asin(direction[1]) - 0.15) < 0.0001);
    }
});

test("large touch gestures stop short of the pole", () => {
  const direction = drag("touch", 60, 800);
  assert.ok(direction[1] > 0.999 && direction[1] < 1);
});

test("wheel deltas accumulate in pixels and clear on the next frame", () => {
  const input = (InputProvider.processor = new InputProcessor());
  input.handle_mouse_wheel({ deltaMode: 1, deltaY: 2 });
  input.handle_mouse_wheel({ deltaMode: 0, deltaY: 0.5 });
  InputProvider.update(1 / 60);
  assert.equal(InputProvider.get_range(InputRange.M_wheel), 32.5);
  InputProvider.update(1 / 60);
  assert.equal(InputProvider.get_range(InputRange.M_wheel), 0);
});
