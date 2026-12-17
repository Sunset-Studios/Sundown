import { quat, vec3 } from "gl-matrix";

export const smoke_camera_modes = ["fixed", "rotation", "strafe"];
export const smoke_camera_warmup = 12;
const yaw_angle = Math.PI / 15;
const default_strafe_distance = 0.4;

// Always evaluate from the same scene-authored anchor to avoid accumulation drift.
export function smoke_camera_pose(mode, position, rotation, sample, frames, strafe_distance = default_strafe_distance) {
  const phase = frames <= 1 ? 0 : sample / (frames - 1);
  const gain = phase <= 0.5 ? 2 * phase : 2 * (1 - phase);
  const next_position = Array.from(position);
  const next_rotation = Array.from(rotation);
  if (mode === "rotation" && gain !== 0) {
    const yaw = quat.setAxisAngle(quat.create(), [0, 1, 0], yaw_angle * gain);
    quat.multiply(next_rotation, yaw, rotation);
  } else if (mode === "strafe" && gain !== 0) {
    const right = vec3.transformQuat(vec3.create(), [1, 0, 0], rotation);
    vec3.scaleAndAdd(next_position, position, right, strafe_distance * gain);
  }
  return { position: next_position, rotation: next_rotation };
}

// Called in the example's simulation pre-update, before ViewProcessor derives the
// frame's matrices. Pose progression is independent of wall time and GPU latency.
export class SmokeCameraReplay {
  constructor(mode, frames, strafe_distance = default_strafe_distance) {
    this.mode = mode;
    this.frames = frames;
    this.strafe_distance = strafe_distance;
    this.warmup = 0;
    this.sample = 0;
    this.finished = false;
    this.anchor = null;
  }

  next(view, ready) {
    if (!ready && this.anchor === null) return null;
    this.anchor ??= { position: Array.from(view.view_position), rotation: Array.from(view.view_rotation) };
    if (!ready && !this.finished) {
      this.warmup = 0;
      this.sample = 0;
    }
    const warm = this.warmup >= smoke_camera_warmup && ready;
    const sample = Math.min(this.sample, this.frames - 1);
    const pose = smoke_camera_pose(
      this.mode, this.anchor.position, this.anchor.rotation, warm ? sample : 0, this.frames, this.strafe_distance
    );
    view.view_position = pose.position;
    view.view_rotation = pose.rotation;
    if (!this.finished && ready) {
      if (!warm) this.warmup++;
      else this.finished = ++this.sample >= this.frames;
    }
    return { ...pose, mode: this.mode, sample: warm ? sample : null, finished: this.finished };
  }
}
