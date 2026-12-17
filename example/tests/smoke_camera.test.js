import assert from "node:assert/strict";
import test from "node:test";
import { quat } from "gl-matrix";
import { SmokeCameraReplay, smoke_camera_pose, smoke_camera_warmup } from "../smoke_camera.js";

const origin = [1, 2, 3, 1];
const identity = [0, 0, 0, 1];

test("fixed, rotation, and strafe start and finish at the same scene pose", () => {
  for (const mode of ["fixed", "rotation", "strafe"]) {
    for (const frame of [0, 4]) {
      assert.deepEqual(smoke_camera_pose(mode, origin, identity, frame, 5), {
        position: origin,
        rotation: identity,
      });
    }
  }
  const turn = smoke_camera_pose("rotation", origin, identity, 2, 5);
  assert.deepEqual(turn.position, origin);
  assert.ok(Math.abs(turn.rotation[1] - Math.sin(Math.PI / 30)) < 1e-6);
  const slide = smoke_camera_pose("strafe", origin, identity, 2, 5);
  assert.deepEqual(slide.rotation, identity);
  assert.deepEqual(slide.position, [1.4, 2, 3, 1]);
});

test("strafe follows camera right and never changes the authored quaternion", () => {
  const turned = Array.from(quat.fromEuler(quat.create(), 0, 90, 0));
  const { position, rotation } = smoke_camera_pose("strafe", origin, turned, 2, 5);
  assert.deepEqual(rotation, turned);
  assert.ok(Math.abs(position[0] - origin[0]) < 1e-6);
  assert.ok(Math.abs(position[2] - 2.6) < 1e-6);
});

test("readiness loss resets the replay and final pose is held", () => {
  const view = { view_position: [...origin], view_rotation: [...identity] };
  const replay = new SmokeCameraReplay("strafe", 5);
  const warm = () => {
    for (let i = 0; i < smoke_camera_warmup; i++) {
      assert.equal(replay.next(view, true).sample, null);
    }
  };
  warm();
  assert.equal(replay.next(view, true).sample, 0);
  assert.equal(replay.next(view, true).sample, 1);
  assert.notDeepEqual(view.view_position, origin);
  assert.deepEqual(replay.next(view, false).position, origin);
  warm();
  const result = Array.from({ length: 5 }, () => replay.next(view, true));
  assert.deepEqual(result.map((pose) => pose.sample), [0, 1, 2, 3, 4]);
  assert.deepEqual(result.map((pose) => pose.finished), [false, false, false, false, true]);
  assert.deepEqual(replay.next(view, true).position, origin);
});

test("the anchor is captured after asynchronous scene readiness", () => {
  const view = { view_position: [0, 0, 0, 1], view_rotation: [...identity] };
  const replay = new SmokeCameraReplay("fixed", 5);
  assert.equal(replay.next(view, false), null);
  view.view_position = [...origin];
  assert.deepEqual(replay.next(view, true).position, origin);
});

test("sample-specific strafe distance preserves the same anchor and return path", () => {
  const view = { view_position: [...origin], view_rotation: [...identity] };
  const replay = new SmokeCameraReplay("strafe", 3, 8);
  for (let i = 0; i < smoke_camera_warmup; i++) replay.next(view, true);
  assert.deepEqual(replay.next(view, true).position, origin);
  assert.deepEqual(replay.next(view, true).position, [9, 2, 3, 1]);
  assert.deepEqual(replay.next(view, true).position, origin);
});
