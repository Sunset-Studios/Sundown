import { Buffer } from "../renderer/buffer.js";
import { ComputeTaskQueue } from "../renderer/task_queues/compute_task_queue.js";
import { FragmentGpuBuffer } from "../core/ecs/solar/memory.js";
import { WORKGROUP_SIZE, TILE_SIZE } from "./bvh.js";

export const TLAS_REFIT_MIN_SLOTS = 32768;
const refit_levels = 32;
const rebuild_dispatch_count = 5;
const refit_workgroup_size = 128;
const max_refit_frames = 64;

/**
 * Retains the TLAS topology only while its current GPU leaf membership and
 * mesh/row identities match. Full rebuilds prepare a depth-ordered node list
 * in the existing builder scratch; refits compute exact child unions from
 * deepest level to root in separate dispatches.
 */
export class TLASRefit {
  previous = null;
  frame = 0;
  state_data = new Uint32Array(5);
  state = Buffer.create({
    name: "tlas_reuse_state",
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    size: 5,
  });
  args = Buffer.create({
    name: "tlas_reuse_args",
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    size: (rebuild_dispatch_count + refit_levels) * 3,
  });
  levels = Buffer.create({
    name: "tlas_refit_levels",
    usage: GPUBufferUsage.STORAGE,
    size: refit_levels * 2 + 1,
  });
  uniforms = Array.from({ length: refit_levels }, (_, depth) =>
    Buffer.create({
      name: "tlas_refit_depth_" + depth,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      raw_data: new Uint32Array([depth, 0, 0, 0]),
    })
  );

  invalidate() {
    this.previous = null;
  }

  /**
   * Check current bounds after GPU transforms (including GPU-only animation).
   * A CPU bounds upload or any scratch reallocation invalidates retained nodes.
   */
  begin(bvh, bounds_fragment, primitive_count) {
    const bounds = bounds_fragment.buffer;
    const previous = this.previous;
    const force =
      !previous ||
      previous.count !== primitive_count ||
      previous.bounds !== bounds.buffer ||
      previous.upload_revision !== bounds_fragment.upload_revision ||
      previous.info !== bvh.bvh_info_buffer.buffer ||
      previous.parents !== bvh.parent_idx_buffer.buffer ||
      previous.identities !== bvh.bvh_index_pairs_buffer.buffer ||
      previous.ordered_nodes !== bvh.morton_codes_buffer.buffer;
    this.previous = {
      count: primitive_count,
      bounds: bounds.buffer,
      upload_revision: bounds_fragment.upload_revision,
      info: bvh.bvh_info_buffer.buffer,
      parents: bvh.parent_idx_buffer.buffer,
      identities: bvh.bvh_index_pairs_buffer.buffer,
      ordered_nodes: bvh.morton_codes_buffer.buffer,
    };
    this.state_data[0] = Number(force);
    this.state_data[1] = 0;
    this.state_data[2] = primitive_count;
    this.state_data[3] = Math.ceil(primitive_count / TILE_SIZE);
    this.state_data[4] = Number(++this.frame % max_refit_frames === 0);
    this.state.write(this.state_data);

    ComputeTaskQueue.new_task(
      "tlas_reuse_check",
      "acceleration/tlas_reuse_check.wgsl",
      [
        bvh.bvh_info_buffer,
        bounds,
        bvh.parent_idx_buffer,
        bvh.bvh_index_pairs_buffer,
        FragmentGpuBuffer.entity_flags_buffer.buffer,
        FragmentGpuBuffer.entity_index_map_buffer.buffer,
        this.state,
      ],
      [this.state],
      Math.ceil(primitive_count / WORKGROUP_SIZE)
    );
    ComputeTaskQueue.new_task(
      "tlas_reuse_prepare",
      "acceleration/tlas_reuse.wgsl",
      [this.state, bvh.bvh_info_buffer, this.args, this.levels],
      [bvh.bvh_info_buffer, this.args, this.levels],
      1,
      1,
      1,
      "prepare"
    );
    return ComputeTaskQueue.pre_tasks.length;
  }

  /**
   * Run the full builder and prepare its next refit schedule only when the
   * GPU selected a rebuild. Otherwise run only the requested refit levels.
   */
  end(bvh, bounds, primitive_count, first_build_task) {
    const workgroups = Math.ceil(primitive_count / refit_workgroup_size);
    ComputeTaskQueue.new_task(
      "tlas_reuse_parents",
      "acceleration/tlas_reuse_parents.wgsl",
      [bvh.bvh_info_buffer, bounds, bvh.parent_idx_buffer, bvh.bvh_index_pairs_buffer],
      [bvh.parent_idx_buffer, bvh.bvh_index_pairs_buffer],
      workgroups
    );
    const level_inputs = [
      bvh.bvh_info_buffer,
      bvh.parent_idx_buffer,
      bvh.bvh_index_pairs_buffer,
      this.levels,
      bvh.morton_codes_buffer,
    ];
    ComputeTaskQueue.new_task(
      "tlas_refit_classify",
      "acceleration/tlas_refit_levels.wgsl",
      level_inputs,
      [bvh.bvh_index_pairs_buffer, this.levels],
      workgroups,
      1,
      1,
      "classify"
    );
    ComputeTaskQueue.new_task(
      "tlas_refit_scan",
      "acceleration/tlas_refit_levels.wgsl",
      level_inputs,
      [this.levels],
      1,
      1,
      1,
      "scan"
    );
    ComputeTaskQueue.new_task(
      "tlas_refit_scatter",
      "acceleration/tlas_refit_levels.wgsl",
      level_inputs,
      [bvh.morton_codes_buffer],
      workgroups,
      1,
      1,
      "scatter"
    );

    for (let i = first_build_task; i < ComputeTaskQueue.pre_tasks.length; ++i) {
      const task = ComputeTaskQueue.pre_tasks[i];
      let index = 4;
      if (task.name === "hploc_compute_morton_codes") index = 0;
      else if (task.name === "onesweep_init") index = 1;
      else if (task.name === "onesweep_scan" || task.name === "tlas_refit_scan") index = 3;
      else if (task.name.startsWith("onesweep_")) index = 2;
      task.indirect = { buffer: this.args, offset: index * 12 };
    }

    for (let depth = refit_levels - 1; depth >= 0; --depth) {
      const task = ComputeTaskQueue.new_task(
        "tlas_refit_depth_" + depth,
        "acceleration/tlas_refit.wgsl",
        [bounds, bvh.morton_codes_buffer, this.levels, this.uniforms[depth]],
        [bounds],
        1
      );
      task.indirect = {
        buffer: this.args,
        offset: (rebuild_dispatch_count + depth) * 12,
      };
    }
  }

  destroy() {
    this.state.destroy();
    this.args.destroy();
    this.levels.destroy();
    for (const buffer of this.uniforms) buffer.destroy();
    this.invalidate();
  }
}
