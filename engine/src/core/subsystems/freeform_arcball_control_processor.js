import { SimulationLayer } from "../simulation_layer.js";
import { SharedViewBuffer } from "../shared_data.js";
import { InputProvider } from "../../input/input_provider.js";
import { InputKey, InputRange } from "../../input/input_types.js";
import { radians, clamp } from "../../utility/math.js";
import { vec4, quat, vec3 } from "gl-matrix";
import { WORLD_FORWARD, WORLD_UP } from "../minimal.js";

export class FreeformArcballControlProcessor extends SimulationLayer {
  max_move_speed = 500.0;
  min_move_speed = 1.0;
  max_rotation_speed = 10.0;
  min_rotation_speed = 0.1;

  move_speed = 1.0;
  rotation_speed = 3.0;
  orbit_distance = 10;
  smoothing_seconds = 0.045;
  scene = null;

  pending_yaw = 0;
  pending_pitch = 0;
  position = vec4.create();
  rotation = quat.create();
  forward = vec3.create();

  cleanup() {
    this.scene = null;
    super.cleanup();
  }

  update(delta_time) {
    super.update(delta_time);

    if (
      InputProvider.get_state(InputKey.K_LControl) ||
      InputProvider.get_state(InputKey.K_RControl)
    ) {
      this.pending_yaw = this.pending_pitch = 0;
      return;
    }

    const wheel = InputProvider.get_range(InputRange.M_wheel);
    if (wheel) {
      this.move_speed = clamp(
        this.move_speed * Math.exp(wheel * 0.003),
        this.min_move_speed,
        this.max_move_speed
      );
    }

    const orbit =
      InputProvider.get_state(InputKey.K_LShift) ||
      InputProvider.get_state(InputKey.K_RShift) ||
      InputProvider.get_state(InputKey.B_mouse_middle);
    this.pending_yaw +=
      InputProvider.get_range(orbit ? InputRange.M_x : InputRange.Touch_x) * this.rotation_speed;
    this.pending_pitch +=
      InputProvider.get_range(orbit ? InputRange.M_y : InputRange.Touch_y) * this.rotation_speed;

    const forward = InputProvider.get_state(InputKey.K_w) - InputProvider.get_state(InputKey.K_s);
    const right = InputProvider.get_state(InputKey.K_d) - InputProvider.get_state(InputKey.K_a);
    const up = InputProvider.get_state(InputKey.K_q) - InputProvider.get_state(InputKey.K_e);
    if (!forward && !right && !up && !this.pending_yaw && !this.pending_pitch) return;

    const view = SharedViewBuffer.get_view_data(this.context.current_view);
    const position = vec4.copy(this.position, view.view_position);
    const step = this.move_speed * delta_time;
    if (forward) vec3.scaleAndAdd(position, position, view.forward, forward * step);
    if (right) vec3.scaleAndAdd(position, position, view.right, right * step);
    if (up) vec3.scaleAndAdd(position, position, WORLD_UP, up * step);

    if (this.pending_yaw || this.pending_pitch) {
      const blend =
        this.smoothing_seconds > 0 ? -Math.expm1(-delta_time / this.smoothing_seconds) : 1;
      const direction = vec3.transformQuat(this.forward, WORLD_FORWARD, view.view_rotation);
      vec3.normalize(direction, direction);
      vec3.scaleAndAdd(position, position, direction, this.orbit_distance);

      const yaw = Math.atan2(direction[0], direction[2]) + this.pending_yaw * blend;
      const pitch = Math.asin(clamp(direction[1], -1, 1));
      const limit = radians(89);
      this.pending_pitch = clamp(this.pending_pitch, -limit - pitch, limit - pitch);
      quat.setAxisAngle(this.rotation, WORLD_UP, yaw);
      quat.rotateX(this.rotation, this.rotation, -(pitch + this.pending_pitch * blend));
      vec3.transformQuat(direction, WORLD_FORWARD, this.rotation);
      vec3.scaleAndAdd(position, position, direction, -this.orbit_distance);
      view.view_rotation = this.rotation;

      this.pending_yaw *= 1 - blend;
      this.pending_pitch *= 1 - blend;
      if (Math.abs(this.pending_yaw) < 0.00001) this.pending_yaw = 0;
      if (Math.abs(this.pending_pitch) < 0.00001) this.pending_pitch = 0;
    }
    view.view_position = position;
  }

  set_scene(scene) {
    this.pending_yaw = this.pending_pitch = 0;
    this.scene = scene;
    this.context.current_view = scene.context.current_view;

    const camera_position = vec4.fromValues(0, 0, 0, 1);
    const camera_rotation = quat.fromEuler(quat.create(), 0, 180.0, 0);

    const view_data = SharedViewBuffer.get_view_data(this.scene.context.current_view);
    view_data.view_position = camera_position;
    view_data.view_rotation = camera_rotation;
    view_data.fov = radians(75);
  }
}
