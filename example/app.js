import { SharedViewBuffer } from "../engine/src/core/shared_data.js";
import { EngineCVars } from "../engine/config/cvars.js";
import { SmokeCameraReplay, smoke_camera_modes } from "./smoke_camera.js";
import { Simulator } from "../engine/src/core/simulator.js";
import { Renderer } from "../engine/src/renderer/renderer.js";
import { are_engine_assets_ready } from "../engine/src/utility/asset_readiness.js";
import { is_smoke_test, get_smoke_runtime } from "../tools/smoke/runtime.js";
import { SmokeTest } from "../tools/smoke/controller.js";
import { create_sample_scene, select_sample_scenes } from "./samples/registry.js";
import { SceneSwitcher } from "./scene_switcher.js";
import { SceneSettingsPanel } from "./scene_settings_panel.js";
import example_cvar_config from "./config/cvars.js";

// Let Electron finalize its post-completion diagnostics before the next scene begins.
const smoke_sequence_settle_ms = 300;

/**
 * Runs the selected samples through one SceneSwitcher. Each scene owns a smoke
 * controller, deadline and report; a failed scene does not prevent the remaining
 * samples from running. Rendering starts only once the first scene is active.
 */
async function run_smoke_sequence(switcher, selected, runtime, start_rendering, camera_motion) {
  let rendering_started = false;
  try {
    for (const sample of selected) {
      runtime.begin_scene(sample.id);
      if (runtime.finished) return;

      let smoke_test = null;
      try {
        const scene = await create_sample_scene(sample, { camera_replay: !!camera_motion });
        await switcher.set_scene(scene);
        smoke_test = start_smoke_test(scene, runtime, camera_motion, false);
      } catch (error) {
        runtime.fail_scene(error);
      }

      if (!rendering_started && smoke_test) {
        rendering_started = true;
        start_rendering();
      }

      await runtime.when_scene_finished();
      smoke_test?.dispose();
      if (runtime.finished) return;

      await new Promise((resolve) => setTimeout(resolve, smoke_sequence_settle_ms));
    }
    runtime.finish_sequence();
  } catch (error) {
    runtime.abort(error);
  }
}

function start_smoke_test(scene, runtime, mode, stop_application = true) {
  const renderer = Renderer.get();
  const smoke_test = new SmokeTest(
    renderer, runtime.frames, are_engine_assets_ready, runtime, stop_application, !mode
  );
  if (!mode) {
    smoke_test.set_scene(scene);
    return smoke_test;
  }

  const replay = new SmokeCameraReplay(mode, runtime.frames, scene.smoke_camera_strafe_distance);
  const original_pre_update = scene.pre_update;
  let submitted = false;
  scene.pre_update = function (delta_time) {
    original_pre_update.call(this, delta_time);
    if (runtime.scene_finished || submitted) return;
    const pose = replay.next(
      SharedViewBuffer.get_view_data(scene.context.current_view),
      smoke_test.scene_data_ready && are_engine_assets_ready()
    );
    if (!pose) return;
    globalThis.sundown_smoke_camera = {
      ...pose, scene: scene.name, frame_index: renderer.get_frame_number()
    };
    if (!pose.finished) return;
    submitted = true;
    // Simulator renders synchronously after pre-update. Fence the last
    // replay frame, rather than accepting warm-up GPU completions.
    queueMicrotask(async () => {
      try {
        await renderer.device.queue.onSubmittedWorkDone();
        if (smoke_test.scene && !runtime.scene_finished) await smoke_test.complete(runtime.frames);
      } catch (error) {
        if (smoke_test.scene && !runtime.scene_finished) {
          runtime.receive_diagnostic({ severity: "error", category: "gpu-device", message: error.message });
          runtime.fail();
        }
      }
    });
  };
  smoke_test.set_scene(scene, () => {
    scene.pre_update = original_pre_update;
  });
  return smoke_test;
}

async function main() {
  if (!is_smoke_test() && new URLSearchParams(location.search).get("tray") === "1") {
    const { mount_tray_panel } = await import("./tray_panel.js");
    mount_tray_panel();
    return;
  }

  const params = new URLSearchParams(location.search);
  const filters = params.getAll("scene");
  const camera_motion = is_smoke_test() ? params.get("camera_motion") : null;
  if (camera_motion !== null && (
    !smoke_camera_modes.includes(camera_motion) || Number(params.get("frames") ?? 5) < 3
  )) {
    throw new Error("camera_motion requires fixed, rotation, or strafe and at least 3 frames");
  }
  if (is_smoke_test() && !filters.length)
    throw new Error("Smoke instances require a sample scene; use npm run smoke to run the suite");
  const selected = select_sample_scenes(filters);
  if (!selected.length)
    throw new Error("Register at least one scene in example/samples/registry.js");

  const simulator = await Simulator.create("gpu-canvas", "ui-canvas", {
    project: {
      name: "example",
      root: "example",
      cvar_config: camera_motion === null ? example_cvar_config : (context) => {
        const config = example_cvar_config(context);
        config.cvars[EngineCVars.Renderer.GIEnabled] = true;
        config.cvars[EngineCVars.Renderer.GIStrategy] = "rtgi";
        return config;
      },
    },
    pointer_lock: !is_smoke_test(),
  });

  if (is_smoke_test()) {
    const runtime = get_smoke_runtime();

    if (runtime.is_sequence) {
      const switcher = new SceneSwitcher("SceneSwitcher");
      simulator.add_sim_layer(switcher);
      void run_smoke_sequence(switcher, selected, runtime, () => simulator.run(), camera_motion);
      return;
    }

    if (selected.length !== 1)
      throw new Error("Each smoke instance must select exactly one sample scene");
    const scene = await create_sample_scene(selected[0], { camera_replay: !!camera_motion });
    simulator.add_sim_layer(scene);
    start_smoke_test(scene, runtime, camera_motion);
  } else {
    const switcher = new SceneSwitcher("SceneSwitcher");
    for (const sample of selected) {
      await switcher.add_scene(await create_sample_scene(sample));
    }
    simulator.add_sim_layer(switcher);
    simulator.add_sim_layer(new SceneSettingsPanel(switcher));
  }

  simulator.run();
}

void main();
