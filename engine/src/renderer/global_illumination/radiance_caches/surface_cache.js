import { SharedFrameInfoBuffer } from "../../../core/shared_data.js";
import { FragmentGpuBuffer } from "../../../core/ecs/solar/memory.js";
import { RenderPassFlags } from "../../renderer_types.js";
import { EMISSIVE_LIGHT_WORD_STRIDE } from "../../pipelines/light_sampling_pipeline.js";
import {
  register_material_buffers,
  register_scene_lighting_data,
  register_texture_pools,
} from "../../render_graph_utils.js";

const CELL_COUNT = 262144;
const UPDATE_SLICES = 4;
const CELL_WORDS = 16;
const RAY_WORDS = 8;
const WORKGROUP_SIZE = 128;
// BVH_SMALL_GROUP halves the per-workgroup BLAS stack for both traversal passes.
const TRACE_WORKGROUP_SIZE = 64;
// The pixel wavefront uses bounded batches and reuses their records for cache tracing.
export const RTGI_PIXEL_BATCH_SIZE = 262144;
// Each twelve-slot bucket spans two ray records in the reserved tail.
const EMITTER_BUCKET_RECORDS = 133120;
const EMITTER_CELL_RECORDS = 131072;
const EMITTER_HEAD_RECORDS = 2048;
// One cell-bounds record per grid lets both trace modes skip empty neighborhoods.
const EMITTER_RECORDS = EMITTER_BUCKET_RECORDS + 2 + 2048 + 4096 + 17 + 256 + 128;
// Two RTGIRayWork records per light-tree node and bounded compact-list links.
const PTGI_TREE_RECORDS = 2 * 4681 + (4096 + 16384 + 2 * 65536) / 8;

const emitter_bin_finalize_shader = {
  pipeline_shaders: { compute: { path: "gi/rtgi_emissive_bin_finalize.wgsl" } },
};
const ptgi_prepare_shader = {
  pipeline_shaders: {
    compute: { path: "gi/surface_cache_prepare.wgsl", defines: { PTGI_MODE: true } },
  },
};
const ptgi_spatial_prepare_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/surface_cache_prepare.wgsl",
      defines: { PTGI_MODE: true, PTGI_SPATIAL_PRIMARY: true },
    },
  },
};
const ptgi_emissive_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_emissive_prepare.wgsl", defines: { PTGI_PRIMARY: true } },
  },
};
const ptgi_clustered_emissive_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/rtgi_emissive_prepare.wgsl",
      defines: { PTGI_PRIMARY: true, PTGI_PRIMARY_SHARED: true },
    },
  },
};
const ptgi_proposal_request_shader = {
  pipeline_shaders: { compute: { path: "gi/ptgi_primary_proposal_request.wgsl" } },
};
const ptgi_proposal_build_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/rtgi_emissive_prepare.wgsl",
      defines: { PTGI_PRIMARY: true, PTGI_PRIMARY_SHARED: true, PTGI_PROPOSAL_BUILD: true },
    },
  },
};
const PTGI_PROPOSAL_SLOTS = 8192;
const PTGI_PROPOSAL_CAP = 192;
const PTGI_PROPOSAL_HEADER_WORDS = 32;
const PTGI_PROPOSAL_TABLE_WORDS =
  PTGI_PROPOSAL_SLOTS * (2 + PTGI_PROPOSAL_HEADER_WORDS + 2 * PTGI_PROPOSAL_CAP);
const PTGI_PROPOSAL_RECORDS = PTGI_PROPOSAL_TABLE_WORDS / RAY_WORDS;
const ptgi_cache_emissive_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/rtgi_emissive_prepare.wgsl",
      defines: { RTGI_CACHE_RAYS: true, PTGI_LIGHT_TREE: true },
    },
  },
};
const ptgi_tree_assign_shader = {
  pipeline_shaders: {
    compute: { path: "gi/ptgi_light_tree_build.wgsl", defines: { PTGI_TREE_ASSIGN: true } },
  },
};
const ptgi_tree_leaves_shader = {
  pipeline_shaders: {
    compute: { path: "gi/ptgi_light_tree_build.wgsl", defines: { PTGI_TREE_LEAVES_PASS: true } },
  },
};
const ptgi_tree_root_shader = {
  pipeline_shaders: { compute: { path: "gi/ptgi_light_tree_build.wgsl" } },
};
const ptgi_tree_shaders = [ptgi_tree_assign_shader, ptgi_tree_leaves_shader, ptgi_tree_root_shader];
const ptgi_shade_shader = {
  pipeline_shaders: { compute: { path: "gi/rtgi_shade.wgsl", defines: { PTGI_MODE: true } } },
};
const ptgi_spatial_shade_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/rtgi_shade.wgsl",
      defines: { PTGI_MODE: true, PTGI_SPATIAL_PRIMARY: true },
    },
  },
};
const ptgi_feedback_shader = {
  pipeline_shaders: {
    compute: { path: "gi/surface_cache_feedback.wgsl", defines: { PTGI_MODE: true } },
  },
};
const ptgi_bin_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_emissive_bin.wgsl", defines: { PTGI_MODE: true } },
  },
};
const ptgi_seed_shader = {
  pipeline_shaders: {
    compute: { path: "gi/surface_cache_seed.wgsl", defines: { PTGI_MODE: true } },
  },
};
const trace_shader = { pipeline_shaders: { compute: { path: "gi/rtgi_trace.wgsl" } } };
const world_trace_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_trace.wgsl", defines: { RTGI_WORLD_PACKET: true } },
  },
};
const world_shade_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_shade.wgsl", defines: { RTGI_WORLD_PACKET: true } },
  },
};
const world_emissive_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/rtgi_emissive_prepare.wgsl",
      defines: { RTGI_WORLD_PACKET: true, RTGI_WORLD_UPPER: true },
    },
  },
};
const world_c0_emissive_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/rtgi_emissive_prepare.wgsl",
      defines: { RTGI_WORLD_PACKET: true, RTGI_WORLD_SHARED_EMITTERS: true },
    },
  },
};
const world_far_emissive_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/rtgi_emissive_prepare.wgsl",
      defines: { RTGI_WORLD_PACKET: true, RTGI_WORLD_UPPER: true, RTGI_FAR_DIRECT: true },
    },
  },
};
const world_c0_far_emissive_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/rtgi_emissive_prepare.wgsl",
      defines: { RTGI_WORLD_PACKET: true, RTGI_WORLD_SHARED_EMITTERS: true, RTGI_FAR_DIRECT: true },
    },
  },
};
const native_emissive_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_emissive_prepare.wgsl", defines: { RTGI_FAR_DIRECT: true } },
  },
};
const default_emissive_shader = {
  pipeline_shaders: { compute: { path: "gi/rtgi_emissive_prepare.wgsl" } },
};
const cache_emissive_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_emissive_prepare.wgsl", defines: { RTGI_CACHE_RAYS: true } },
  },
};
const world_feedback_shader = {
  pipeline_shaders: {
    compute: { path: "gi/surface_cache_feedback.wgsl", defines: { RTGI_WORLD_PACKET: true } },
  },
};
const shade_shader = { pipeline_shaders: { compute: { path: "gi/rtgi_shade.wgsl" } } };
const prepare_shader = { pipeline_shaders: { compute: { path: "gi/surface_cache_prepare.wgsl" } } };
const feedback_shader = {
  pipeline_shaders: { compute: { path: "gi/surface_cache_feedback.wgsl" } },
};
const debug_shader = {
  pipeline_shaders: { compute: { path: "gi/surface_cache_debug.wgsl" } },
};

/** One wavefront batch, with persistent dispatch and binding descriptors. */
export class RayTraceBatch {
  constructor(name, start, cache_mode, reflection_mode = false) {
    this.data = new Uint32Array(4);
    this.data[0] = start;
    this.data[2] = Number(cache_mode);
    this.data[3] = Number(reflection_mode);
    this.uniform_config = {
      name: `${name}_batch`,
      size: 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    };
    this.trace_name = `${name}_trace`;
    this.shade_name = `${name}_shade`;
    this.trace_pass = { shader_setup: trace_shader, inputs: Array(11), outputs: Array(1) };
    this.shade_pass = { shader_setup: shade_shader, inputs: Array(18), outputs: Array(3) };
    this.execute = (graph, frame_data) =>
      graph.get_physical_pass(frame_data.current_pass).dispatch(this.workgroups, 1, 1);
    this.execute_trace = (graph, frame_data) =>
      graph.get_physical_pass(frame_data.current_pass).dispatch(this.trace_workgroups, 1, 1);
    this.upload = (graph) => graph.get_physical_buffer(this.uniform).write_raw(this.data);
  }

  set_size(size) {
    this.data[1] = size;
    this.workgroups = Math.ceil(size / WORKGROUP_SIZE);
    this.trace_workgroups = Math.ceil(size / TRACE_WORKGROUP_SIZE);
  }

  begin(graph) {
    this.uniform = graph.create_buffer(this.uniform_config);
    graph.add_pass(this.uniform_config.name, RenderPassFlags.GraphLocal, {}, this.upload);
  }

  add_trace(graph, cache, frame) {
    const trace = this.trace_pass.inputs;
    trace[0] = cache.params;
    trace[1] = this.uniform;
    trace[2] = cache.ray_work;
    trace[3] = frame.tlas_bounds;
    trace[4] = frame.tlas_info;
    trace[5] = frame.blas_nodes;
    trace[6] = frame.blas_directory;
    trace[7] = frame.compact_transforms;
    trace[8] = frame.index_buffer;
    trace[9] = cache.entity_index_lookup;
    trace[10] = frame.dense_lights;
    this.trace_pass.outputs[0] = cache.ray_work;
    graph.add_pass(this.trace_name, RenderPassFlags.Compute, this.trace_pass, this.execute_trace);
  }

  add_shade(graph, cache, frame, output) {
    const shade = this.shade_pass.inputs;
    shade[0] = cache.params;
    shade[1] = this.uniform;
    shade[2] = cache.cells;
    shade[3] = cache.ray_work;
    shade[4] = cache.lighting.scene_lighting_buffer;
    shade[5] = frame.dense_lights;
    shade[6] = cache.materials.params_gpu_buffer;
    shade[7] = cache.materials.material_offsets_buffer;
    shade[8] = cache.materials.material_palette_buffer;
    shade[9] = frame.compact_transforms;
    shade[10] = cache.textures.albedo;
    shade[11] = cache.textures.metallic;
    shade[12] = cache.textures.emission;
    shade[13] = cache.lighting.skybox_image;
    shade[14] = output;
    shade[15] = cache.textures.roughness;
    if (this.ptgi) {
      shade[16] = frame.extra_c0_counts;
      this.shade_pass.outputs[0] = cache.ray_work;
      this.shade_pass.outputs[1] = output;
      if (this.spatial_reuse) {
        shade[17] = this.shade_pass.outputs[2] = frame.reuse_endpoints;
        shade[18] = this.shade_pass.outputs[3] = frame.reuse_secondary;
      }
    } else if (this.data[3]) {
      shade[16] = cache.textures.specular;
      shade[17] = cache.textures.ao;
      shade[18] = this.reflection_irradiance;
      shade[19] = frame.normal;
      shade[20] = frame.depth;
      shade[21] = frame.motion;
      shade[22] = this.dispatch_args;
      this.shade_pass.outputs[0] = output;
    } else {
      shade[16] = this.shade_pass.outputs[2] = frame.history;
      shade[17] = frame.extra_c0_counts;
      this.shade_pass.outputs[0] = cache.ray_work;
      this.shade_pass.outputs[1] = output;
    }
    graph.add_pass(
      this.shade_name,
      RenderPassFlags.Compute,
      this.shade_pass,
      this.data[3] ? this.execute_trace : this.execute
    );
  }
}

// Experimental deterministic world-probe packet. Full transport is used as
// a diagnostic oracle before splitting the world-owned rays into intervals.
export class WorldProbeTraceBatch extends RayTraceBatch {
  constructor(name, start, size, level) {
    super(name, start, 2 + level);
    this.level = level;
    this.trace_pass.shader_setup = world_trace_shader;
    this.shade_pass.shader_setup = world_shade_shader;
    this.set_size(size);
    this.prepare_name = `${name}_prepare`;
    this.emissive_name = `${name}_emissive`;
    this.deposit_name = `${name}_deposit`;
    const pass = (path, n, out) => ({
      shader_setup: { pipeline_shaders: { compute: { path } } },
      inputs: Array(n),
      outputs: Array(out),
    });
    this.prepare = pass("gi/src_world_prepare.wgsl", 8, 2);
    this.compact_config = {
      name: `${name}_compact`,
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.INDIRECT,
    };
    this.compact_finalize = pass("gi/src_world_compact_finalize.wgsl", 4, 2);
    this.emissive = pass("gi/rtgi_emissive_prepare.wgsl", 14, 1);
    this.emissive.shader_setup = level === 0 ? world_c0_emissive_shader : world_emissive_shader;
    this.far_emissive = pass("gi/rtgi_emissive_prepare.wgsl", 15, 1);
    this.far_emissive.shader_setup =
      level === 0 ? world_c0_far_emissive_shader : world_far_emissive_shader;
    this.deposit = pass("gi/src_world_deposit.wgsl", 8, 1);
    this.witness = pass("gi/src_far_world_witness.wgsl", 11, 1);
    this.feedback = {
      shader_setup: world_feedback_shader,
      inputs: Array(9),
      outputs: Array(2),
      b_force_keep_pass: true,
    };
  }
  add_passes(
    graph,
    cache,
    frame,
    probes,
    counter,
    anchors,
    cascade,
    stage,
    requests,
    dispatch_args,
    batch_index
  ) {
    const launch = (g, f, i) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(dispatch_args), (batch_index * 12 + i) * 4);
    const compact_args = graph.create_buffer(this.compact_config);
    this.execute = (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(compact_args), 16);
    this.execute_trace = (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch_indirect(g.get_physical_buffer(compact_args), 4);
    this.begin(graph);
    this.prepare.inputs = [
      this.uniform,
      probes,
      counter,
      anchors,
      cache.ray_work,
      stage,
      requests,
      compact_args,
      dispatch_args,
    ];
    this.prepare.outputs = [cache.ray_work, compact_args];
    graph.add_pass(
      this.prepare_name + "_clear_compact",
      RenderPassFlags.GraphLocal,
      { outputs: [compact_args] },
      (g, f, e) => e.clearBuffer(g.get_physical_buffer(compact_args).buffer)
    );
    graph.add_pass(this.prepare_name, RenderPassFlags.Compute, this.prepare, (g, f) =>
      launch(g, f, 0)
    );
    this.compact_finalize.inputs = [this.uniform, compact_args, cache.ray_work, dispatch_args];
    this.compact_finalize.outputs = [compact_args, cache.ray_work];
    graph.add_pass(
      this.prepare_name + "_finalize_compact",
      RenderPassFlags.Compute,
      this.compact_finalize,
      (g, f) => launch(g, f, 9)
    );
    this.add_trace(graph, cache, frame);
    if (this.level > 0) {
      this.witness.inputs = [
        this.uniform,
        probes,
        counter,
        anchors,
        cache.ray_work,
        stage,
        cache.params,
        frame.emissive_lights,
        frame.blas_directory,
        frame.index_buffer,
        frame.far_probe_witnesses,
      ];
      this.witness.outputs[0] = frame.far_probe_witnesses;
      graph.add_pass(this.trace_name + "_witness", RenderPassFlags.Compute, this.witness, (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(compact_args), 52)
      );
    }
    for (let i = 0; i < 10; i++) this.emissive.inputs[i] = this.trace_pass.inputs[i];
    this.emissive.inputs[10] = frame.emissive_lights;
    this.emissive.inputs[11] = frame.motion;
    this.emissive.inputs[12] = frame.prev_normal;
    this.emissive.inputs[13] = frame.history;
    this.emissive.outputs[0] = cache.ray_work;
    this.emissive.inputs[14] = compact_args;
    this.far_emissive.inputs = [...this.emissive.inputs];
    this.far_emissive.outputs[0] = cache.ray_work;
    graph.add_pass(this.emissive_name, RenderPassFlags.Compute, this.emissive, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch_indirect(g.get_physical_buffer(compact_args), 28)
    );
    graph.add_pass(
      this.emissive_name + "_far",
      RenderPassFlags.Compute,
      this.far_emissive,
      (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(compact_args), 40)
    );
    this.add_shade(graph, cache, frame, frame.output);
    this.feedback.inputs = [
      cache.params,
      this.uniform,
      cache.cells,
      cache.ray_work,
      frame.depth,
      frame.normal,
      frame.motion,
      frame.ray_indices,
      frame.extra_c0_counts,
    ];
    this.feedback.outputs = [cache.cells, frame.ray_indices];
    graph.add_pass(
      this.deposit_name + "_feedback",
      RenderPassFlags.Compute,
      this.feedback,
      this.execute
    );
    this.deposit.inputs = [
      this.uniform,
      probes,
      counter,
      anchors,
      cache.ray_work,
      cascade,
      stage,
      cache.params,
      dispatch_args,
      compact_args,
    ];
    this.deposit.outputs[0] = cascade;
    graph.add_pass(this.deposit_name, RenderPassFlags.Compute, this.deposit, (g, f) =>
      launch(g, f, 6)
    );
  }
}

export class SurfaceCacheTraceBatch extends RayTraceBatch {
  constructor(name, start, cache_mode) {
    super(name, start, cache_mode);
    this.feedback_name = `${name}_feedback`;
    this.emissive_name = `${name}_emissive_prepare`;
    this.cache_mode = cache_mode;
    this.feedback_pass = {
      shader_setup: feedback_shader,
      inputs: Array(9),
      outputs: Array(2),
      b_force_keep_pass: true,
    };
    this.prepare_name = cache_mode ? "surface_cache_prepare" : `${name}_prepare`;
    this.prepare_pass = { shader_setup: prepare_shader, inputs: Array(15), outputs: Array(4) };
    this.execute_prepare = (graph, frame_data) =>
      graph
        .get_physical_pass(frame_data.current_pass)
        .dispatch(Math.ceil(this.data[1] / 1024), 1, 1);
    this.emissive_pass = {
      shader_setup: cache_mode ? cache_emissive_shader : default_emissive_shader,
      inputs: Array(14),
      outputs: Array(1),
    };
    if (!cache_mode) {
      this.far_emissive_pass = {
        shader_setup: native_emissive_shader,
        inputs: Array(15),
        outputs: Array(1),
      };
      this.far_dispatch_config = {
        name: `${name}_far_dispatch`,
        size: 12,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
      };
      this.far_dispatch_pass = {
        shader_setup: {
          pipeline_shaders: { compute: { path: "gi/rtgi_far_batch_dispatch.wgsl" } },
        },
        inputs: Array(3),
        outputs: Array(1),
      };
    }
  }

  add_passes(graph, cache, frame) {
    this.begin(graph);
    const prepare = this.prepare_pass.inputs;
    prepare[0] = cache.params;
    prepare[1] = this.uniform;
    prepare[2] = cache.cells;
    prepare[3] = this.prepare_pass.outputs[0] = cache.ray_work;
    prepare[4] = frame.depth;
    prepare[5] = frame.normal;
    prepare[6] = frame.motion;
    prepare[7] = frame.albedo;
    prepare[8] = this.prepare_pass.outputs[1] = frame.ray_ranges;
    prepare[9] = this.prepare_pass.outputs[2] = frame.ray_indices;
    prepare[10] = this.prepare_pass.outputs[3] = frame.extra_c0_counts;
    prepare[11] = frame.baseline_c0_counter;
    prepare[12] = frame.world_hashmaps;
    prepare[13] = frame.world_anchors;
    prepare[14] = frame.emitter_influence;
    let far_args = null;
    const indirect = (offset) => (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(far_args), offset);
    if (!this.data[3]) {
      far_args = graph.create_buffer(this.far_dispatch_config);
      this.far_dispatch_pass.inputs = [this.uniform, cache.ray_work, far_args];
      this.far_dispatch_pass.outputs[0] = far_args;
      graph.add_pass(
        this.prepare_name + "_select",
        RenderPassFlags.Compute,
        this.far_dispatch_pass,
        (g, f) => g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
      );
    }
    graph.add_pass(
      this.prepare_name,
      RenderPassFlags.Compute,
      this.prepare_pass,
      this.execute_prepare
    );

    this.add_trace(graph, cache, frame);
    const trace = this.trace_pass.inputs;
    const emissive = this.emissive_pass.inputs;
    for (let i = 0; i < 10; i++) emissive[i] = trace[i];
    emissive[10] = frame.emissive_lights;
    emissive[11] = frame.motion;
    emissive[12] = frame.prev_normal;
    emissive[13] = frame.history;
    this.emissive_pass.outputs[0] = cache.ray_work;
    if (!this.data[3]) {
      emissive[14] = far_args;
      this.far_emissive_pass.inputs = [...emissive];
      this.far_emissive_pass.outputs = [...this.emissive_pass.outputs];
    }
    graph.add_pass(
      this.emissive_name,
      RenderPassFlags.Compute,
      this.emissive_pass,
      this.cache_mode ? this.execute_trace : indirect(24)
    );
    if (!this.cache_mode)
      graph.add_pass(
        this.emissive_name + "_far",
        RenderPassFlags.Compute,
        this.far_emissive_pass,
        indirect(36)
      );

    this.add_shade(graph, cache, frame, frame.output);

    const feedback = this.feedback_pass.inputs;
    feedback[0] = cache.params;
    feedback[1] = this.uniform;
    feedback[2] = cache.cells;
    feedback[3] = cache.ray_work;
    feedback[4] = frame.depth;
    feedback[5] = frame.normal;
    feedback[6] = frame.motion;
    feedback[7] = this.feedback_pass.outputs[1] = frame.ray_indices;
    feedback[8] = frame.extra_c0_counts;
    this.feedback_pass.outputs[0] = cache.cells;
    graph.add_pass(this.feedback_name, RenderPassFlags.Compute, this.feedback_pass, this.execute);
  }
}

/** Per-pixel cosine-weighted wavefront and shared-cache update with no RC resources. */
export class PTGITraceBatch extends RayTraceBatch {
  constructor(name, start, cache_mode = false, spatial_reuse = false) {
    super(name, start, cache_mode);
    this.ptgi = true;
    this.spatial_reuse = spatial_reuse && !cache_mode;
    this.prepare = {
      shader_setup: this.spatial_reuse ? ptgi_spatial_prepare_shader : ptgi_prepare_shader,
      inputs: Array(this.spatial_reuse ? 13 : 11),
      outputs: Array(this.spatial_reuse ? 5 : 3),
    };
    this.emissive = {
      shader_setup: cache_mode ? ptgi_cache_emissive_shader : ptgi_emissive_shader,
      inputs: Array(15),
      outputs: Array(1),
    };
    if (!cache_mode) {
      this.proposal_request = {
        shader_setup: ptgi_proposal_request_shader,
        inputs: Array(4),
        outputs: Array(1),
      };
      this.proposal_build = {
        shader_setup: ptgi_proposal_build_shader,
        inputs: Array(15),
        outputs: Array(1),
      };
      this.clustered_emissive = {
        shader_setup: ptgi_clustered_emissive_shader,
        inputs: Array(15),
        outputs: Array(1),
      };
      this.proposal_clear = (g, f, encoder) => {
        const buffer = g.get_physical_buffer(this.proposals).buffer;
        const offset =
          buffer.size -
          (EMITTER_RECORDS + PTGI_TREE_RECORDS + PTGI_PROPOSAL_RECORDS) * RAY_WORDS * 4;
        encoder.clearBuffer(buffer, offset, PTGI_PROPOSAL_SLOTS * 8);
      };
      this.execute_clustered_emissive = (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(this.emissive_dispatch), 12);
      this.proposal_build_execute = (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(this.emissive_dispatch), 24);
    }
    this.emissive_dispatch_config = {
      name: `${name}_emissive_dispatch`,
      size: cache_mode ? 3 : 9,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    };
    this.execute_emissive = (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(this.emissive_dispatch), 0);
    this.shade_pass.shader_setup = this.spatial_reuse
      ? ptgi_spatial_shade_shader
      : ptgi_shade_shader;
    this.shade_pass.inputs = Array(this.spatial_reuse ? 19 : 17);
    this.shade_pass.outputs = Array(this.spatial_reuse ? 4 : 2);
    this.feedback = {
      shader_setup: ptgi_feedback_shader,
      inputs: Array(9),
      outputs: Array(2),
      b_force_keep_pass: true,
    };
    this.prepare_name = cache_mode ? "ptgi_cache_prepare" : `${name}_prepare`;
    this.emissive_name = `${name}_emissive_prepare`;
    this.emissive_keys = [`${name}_emissive_0`, `${name}_emissive_1`, `${name}_emissive_black`];
    this.feedback_name = `${name}_feedback`;
    this.execute_prepare = (graph, frame_data) =>
      graph
        .get_physical_pass(frame_data.current_pass)
        .dispatch(Math.ceil(this.data[1] / 1024), 1, 1);
  }

  add_passes(graph, cache, frame) {
    this.begin(graph);
    const prepare = this.prepare.inputs;
    prepare[0] = cache.params;
    prepare[1] = this.uniform;
    prepare[2] = cache.cells;
    prepare[3] = this.prepare.outputs[0] = cache.ray_work;
    prepare[4] = frame.depth;
    prepare[5] = frame.normal;
    prepare[6] = frame.motion;
    prepare[7] = frame.albedo;
    prepare[8] = this.prepare.outputs[1] = frame.extra_c0_counts;
    prepare[9] = cache.guides;
    this.emissive_dispatch = graph.create_buffer(this.emissive_dispatch_config);
    prepare[10] = this.prepare.outputs[2] = this.emissive_dispatch;
    if (this.spatial_reuse) {
      prepare[11] = this.prepare.outputs[3] = frame.reuse_receivers;
      prepare[12] = this.prepare.outputs[4] = frame.reuse_guides;
    }
    graph.add_pass(this.prepare_name, RenderPassFlags.Compute, this.prepare, this.execute_prepare);
    this.add_trace(graph, cache, frame);

    this.emissive.bind_group_cache_key = this.emissive_keys[frame.history_slot];
    const emissive = this.emissive.inputs;
    for (let i = 0; i < 10; i++) emissive[i] = this.trace_pass.inputs[i];
    emissive[10] = frame.emissive_lights;
    emissive[11] = frame.motion;
    emissive[12] = frame.prev_normal;
    emissive[13] = frame.history;
    if (!this.data[2]) {
      this.proposals = cache.ray_work;
      graph.add_pass(
        `${this.emissive_name}_proposal_clear`,
        RenderPassFlags.GraphLocal,
        { outputs: [this.proposals] },
        this.proposal_clear
      );
      const request = this.proposal_request;
      request.inputs[0] = cache.params;
      request.inputs[1] = this.uniform;
      request.inputs[2] = request.outputs[0] = cache.ray_work;
      request.inputs[3] = this.emissive_dispatch;
      graph.add_pass(
        `${this.emissive_name}_proposal_request`,
        RenderPassFlags.Compute,
        request,
        this.execute_clustered_emissive
      );
      const build = this.proposal_build;
      build.bind_group_cache_key = `${this.emissive.bind_group_cache_key}_proposal_build`;
      for (let i = 0; i < 14; i++) build.inputs[i] = emissive[i];
      build.inputs[14] = this.emissive_dispatch;
      build.outputs[0] = cache.ray_work;
      graph.add_pass(
        `${this.emissive_name}_proposal_build`,
        RenderPassFlags.Compute,
        build,
        this.proposal_build_execute
      );
      const clustered = this.clustered_emissive;
      clustered.bind_group_cache_key = `${this.emissive.bind_group_cache_key}_clustered`;
      for (let i = 0; i < 14; i++) clustered.inputs[i] = emissive[i];
      clustered.inputs[14] = this.emissive_dispatch;
      clustered.outputs[0] = cache.ray_work;
      graph.add_pass(
        `${this.emissive_name}_clustered`,
        RenderPassFlags.Compute,
        clustered,
        this.execute_clustered_emissive
      );
    }
    emissive[14] = this.emissive_dispatch;
    this.emissive.outputs[0] = cache.ray_work;
    graph.add_pass(
      this.emissive_name,
      RenderPassFlags.Compute,
      this.emissive,
      this.execute_emissive
    );
    this.add_shade(graph, cache, frame, frame.output);

    const feedback = this.feedback.inputs;
    feedback[0] = cache.params;
    feedback[1] = this.uniform;
    feedback[2] = this.feedback.outputs[0] = cache.cells;
    feedback[3] = cache.ray_work;
    feedback[4] = frame.depth;
    feedback[5] = frame.normal;
    feedback[6] = frame.motion;
    feedback[7] = frame.extra_c0_counts;
    feedback[8] = this.feedback.outputs[1] = cache.guides;
    graph.add_pass(this.feedback_name, RenderPassFlags.Compute, this.feedback, this.execute);
  }
}

/** Persistent world-space hash cells, with cold-first scheduling and an RC bootstrap. */
export class SurfaceRadianceCache {
  constructor(ptgi = false) {
    this.ptgi = ptgi;
    this.params_data = new Uint32Array(12);
    this.params_floats = new Float32Array(this.params_data.buffer);
    this.params_data[3] = CELL_COUNT;
    this.params_floats[4] = 0.09375; // Finest world-space cell edge length.
    this.params_floats[5] = 128; // Maximum GI ray distance.
    this.params_data[6] = 48; // Frames since the last primary ray reached this chain.
    this.params_floats[7] = 16; // Capped sample count for the running mean.
    if (ptgi) this.params_data[8] = 1;

    this.params_config = {
      name: "surface_cache_params",
      size: this.params_data.length,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    };
    this.cells_config = {
      name: "surface_cache_cells",
      size: CELL_COUNT * CELL_WORDS,
      usage: GPUBufferUsage.STORAGE,
      force: true,
    };
    this.guide_config = {
      name: "ptgi_cache_guides",
      size: CELL_COUNT * 4,
      usage: GPUBufferUsage.STORAGE,
      force: true,
    };
    this.work_config = {
      name: "rtgi_ray_work",
      size: 0,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    };
    this.emitter_next_config = {
      name: "rtgi_emitter_next",
      size: 65537,
      usage: GPUBufferUsage.STORAGE,
    };
    this.tree_passes = ptgi_tree_shaders.map((shader_setup) => ({
      shader_setup,
      inputs: Array(2),
      outputs: Array(1),
    }));
    this.bin_finalize = {
      shader_setup: emitter_bin_finalize_shader,
      inputs: Array(3),
      outputs: Array(1),
    };
    this.bin_pass = {
      shader_setup: ptgi
        ? ptgi_bin_shader
        : { pipeline_shaders: { compute: { path: "gi/rtgi_emissive_bin.wgsl" } } },
      inputs: Array(7),
      outputs: Array(2),
    };
    this.bin_emitters = (graph, frame_data) =>
      graph.get_physical_pass(frame_data.current_pass).dispatch(this.bin_groups, 1, 1);
    this.debug_config = {
      name: "surface_cache_debug_output",
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.debug_pass = { shader_setup: debug_shader, inputs: Array(7), outputs: Array(1) };
    this.dispatch_debug = (graph, frame_data) =>
      graph
        .get_physical_pass(frame_data.current_pass)
        .dispatch(
          Math.ceil(this.debug_config.width / 8),
          Math.ceil(this.debug_config.height / 8),
          1
        );
    this.upload = (graph, _frame_data, encoder) => {
      graph.get_physical_buffer(this.params).write_raw(this.params_data);
      const work = graph.get_physical_buffer(this.ray_work).buffer;
      const recordBytes = RAY_WORDS * 4;
      const treeRecords = this.ptgi ? PTGI_TREE_RECORDS : 0;
      encoder.clearBuffer(
        work,
        work.size - (EMITTER_RECORDS + treeRecords) * recordBytes,
        (EMITTER_RECORDS + treeRecords - EMITTER_BUCKET_RECORDS) * recordBytes
      );
      encoder.clearBuffer(
        work,
        work.size - EMITTER_HEAD_RECORDS * recordBytes,
        EMITTER_HEAD_RECORDS * recordBytes
      );
    };
    this.update_batch = ptgi
      ? new PTGITraceBatch("ptgi_cache_update", 0, true)
      : new SurfaceCacheTraceBatch("surface_cache_update", 0, true);
    this.update_batch.set_size(CELL_COUNT / UPDATE_SLICES);
    this.schedule_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/surface_cache_schedule.wgsl" } } },
      inputs: Array(3),
      outputs: Array(1),
    };
    this.clear_schedule = (graph, _frame_data, encoder) =>
      encoder.clearBuffer(graph.get_physical_buffer(this.schedule_pass.inputs[2]).buffer, 0, 8);
    this.dispatch_schedule = (graph, frame_data) =>
      graph.get_physical_pass(frame_data.current_pass).dispatch(CELL_COUNT / WORKGROUP_SIZE, 1, 1);
    this.seed_pass = {
      shader_setup: ptgi
        ? ptgi_seed_shader
        : { pipeline_shaders: { compute: { path: "gi/surface_cache_seed.wgsl" } } },
      inputs: Array(ptgi ? 6 : 7),
      outputs: Array(1),
    };
    this.publish_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/surface_cache_publish.wgsl" } } },
      inputs: Array(1),
      outputs: Array(1),
      b_force_keep_pass: true,
    };
    this.publish = (graph, frame_data) =>
      graph.get_physical_pass(frame_data.current_pass).dispatch(CELL_COUNT / WORKGROUP_SIZE, 1, 1);
  }

  begin_frame(graph, width, height, pixel_count, emissive_lights, compact_transforms) {
    this.params_data[0] = width;
    this.params_data[1] = height;
    this.params_data[2] = (SharedFrameInfoBuffer.get_frame_index() % 0x7fffffff) + 1;
    this.params = graph.create_buffer(this.params_config);
    this.cells = graph.create_buffer(this.cells_config);
    if (this.ptgi) {
      this.guide_config.force = this.cells_config.force;
      this.guides = graph.create_buffer(this.guide_config);
    }
    this.cells_config.force = false;

    // Reuse one bounded wavefront across all pixel batches and the cache slice.
    const ray_capacity = Math.max(2 * this.update_batch.data[1], 3 * RTGI_PIXEL_BATCH_SIZE);
    // After feedback, reuse the wavefront for one packed irradiance sample per traced pixel.
    const work_size =
      Math.max(
        ray_capacity +
          EMITTER_RECORDS +
          (this.ptgi ? PTGI_TREE_RECORDS + PTGI_PROPOSAL_RECORDS : 0),
        Math.ceil(pixel_count / RAY_WORDS)
      ) * RAY_WORDS;
    this.work_config.force = work_size > this.work_config.size;
    this.work_config.size = Math.max(work_size, this.work_config.size);
    this.ray_work = graph.create_buffer(this.work_config);
    this.entity_index_lookup = graph.register_buffer(
      FragmentGpuBuffer.entity_index_map_buffer.buffer.config.name
    );
    this.materials = register_material_buffers(graph);
    this.textures = register_texture_pools(graph);
    this.lighting = register_scene_lighting_data(graph);
    const capacity = Math.min(
      65536,
      Math.floor((graph.get_resource_config(emissive_lights).size - 4) / EMISSIVE_LIGHT_WORD_STRIDE)
    );
    this.bin_groups = Math.ceil(capacity / WORKGROUP_SIZE);
    this.bin_pass.inputs[0] = emissive_lights;
    this.bin_pass.inputs[1] = this.bin_pass.outputs[0] = this.ray_work;
    this.bin_pass.inputs[2] = this.materials.params_gpu_buffer;
    this.bin_pass.inputs[3] = this.materials.material_offsets_buffer;
    this.bin_pass.inputs[4] = this.materials.material_palette_buffer;
    this.bin_pass.inputs[5] = compact_transforms;
    graph.add_pass("surface_cache_upload_params", RenderPassFlags.GraphLocal, {}, this.upload);
    const next = graph.create_buffer(this.emitter_next_config);
    this.bin_pass.inputs[6] = this.bin_pass.outputs[1] = next;
    graph.add_pass("rtgi_emissive_bin", RenderPassFlags.Compute, this.bin_pass, this.bin_emitters);
    this.bin_finalize.inputs = [this.bin_pass.inputs[0], this.ray_work, next];
    this.bin_finalize.outputs[0] = this.ray_work;
    this.bin_finalize.outputs[1] = next;
    graph.add_pass(
      "rtgi_emissive_bin_finalize",
      RenderPassFlags.Compute,
      this.bin_finalize,
      (g, f) =>
        g.get_physical_pass(f.current_pass).dispatch((EMITTER_HEAD_RECORDS * RAY_WORDS) / 64, 1, 1)
    );
    if (this.ptgi) {
      const names = ["ptgi_tree_assign", "ptgi_tree_leaves", "ptgi_tree_root"];
      for (let i = 0; i < 3; i++) {
        const pass = this.tree_passes[i];
        pass.inputs[0] = emissive_lights;
        pass.inputs[1] = pass.outputs[0] = this.ray_work;
        const groups = [this.bin_groups, 64, 1][i];
        graph.add_pass(names[i], RenderPassFlags.Compute, pass, (g, f) =>
          g.get_physical_pass(f.current_pass).dispatch(groups, 1, 1)
        );
      }
    }
  }

  add_passes(graph, frame) {
    this.schedule_pass.inputs[0] = this.params;
    this.schedule_pass.inputs[1] = this.cells;
    this.schedule_pass.inputs[2] = this.schedule_pass.outputs[0] = frame.extra_c0_counts;
    graph.add_pass(
      "surface_cache_clear_schedule",
      RenderPassFlags.GraphLocal,
      {},
      this.clear_schedule
    );
    graph.add_pass(
      "surface_cache_schedule",
      RenderPassFlags.Compute,
      this.schedule_pass,
      this.dispatch_schedule
    );
    this.update_batch.add_passes(graph, this, frame);
    this.publish_pass.inputs[0] = this.publish_pass.outputs[0] = this.cells;
    graph.add_pass(
      "surface_cache_publish",
      RenderPassFlags.Compute,
      this.publish_pass,
      this.publish
    );
  }

  add_seed_pass(graph, frame, resolved) {
    const pass = this.seed_pass;
    pass.inputs[0] = this.params;
    pass.inputs[1] = pass.outputs[0] = this.cells;
    pass.inputs[2] = frame.depth;
    pass.inputs[3] = frame.normal;
    pass.inputs[4] = frame.motion;
    pass.inputs[5] = resolved;
    if (!this.ptgi) pass.inputs[6] = frame.ray_indices;
    graph.add_pass("surface_cache_seed", RenderPassFlags.Compute, pass, this.dispatch_schedule);
  }

  invalidate() {
    this.cells_config.force = true;
  }

  add_debug_passes(graph, frame, scene_color) {
    this.debug_config.width = this.params_data[0];
    this.debug_config.height = this.params_data[1];
    this.debug_config.force = frame.force_recreate;
    const output = graph.create_image(this.debug_config);
    const inputs = this.debug_pass.inputs;
    inputs[0] = this.params;
    inputs[1] = this.cells;
    inputs[2] = frame.depth;
    inputs[3] = frame.normal;
    inputs[4] = frame.motion;
    inputs[5] = scene_color;
    inputs[6] = output;
    this.debug_pass.outputs[0] = output;
    graph.add_pass(
      "surface_cache_debug",
      RenderPassFlags.Compute,
      this.debug_pass,
      this.dispatch_debug
    );
    return output;
  }
}
