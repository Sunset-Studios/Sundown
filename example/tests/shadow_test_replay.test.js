import assert from "node:assert/strict";
import test from "node:test";
import { create_shadow_replay_random, shadow_sway_time } from "../samples/shadow_test_replay.js";
import { create_sample_scene } from "../samples/registry.js";

test("recreating a Shadow replay repeats the separate city and sign random stream", () => {
  const first = create_shadow_replay_random();
  const values = Array.from({ length: 32000 }, first);
  const second = create_shadow_replay_random();
  assert.deepEqual(values, Array.from({ length: values.length }, second));
  assert.ok(values.every((value) => value >= 0 && value < 1));
  assert.ok(new Set(values).size > 31000);
});

test("Shadow camera replay freezes swaying emitters but normal time keeps moving", () => {
  for (const time of [0, 2000, 500000]) {
    assert.equal(shadow_sway_time(true, time), 0);
    assert.equal(shadow_sway_time(false, time), time * 0.001);
  }
});

test("sample factory prepares camera replay before scene activation only when opted in", async () => {
  const sample = {
    id: "TestScene",
    load: async () => ({
      TestScene: class {
        prepare_camera_replay() {
          this.replay_prepared = true;
        }
      },
    }),
  };
  assert.equal((await create_sample_scene(sample)).replay_prepared, undefined);
  assert.equal((await create_sample_scene(sample, { camera_replay: true })).replay_prepared, true);
});
