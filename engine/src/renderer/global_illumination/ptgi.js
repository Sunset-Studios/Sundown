import { EngineCVars } from "../../../config/cvars.js";
import { CVarSystem } from "../../core/cvar_system.js";
import { DebugDrawType, RenderPassFlags } from "../renderer_types.js";
import {
  PTGITraceBatch,
  RTGI_PIXEL_BATCH_SIZE,
  SurfaceRadianceCache,
} from "./radiance_caches/surface_cache.js";

const online_mode = 6;
const online_full_mode = 7;
const variance_mode = 8;
const hit_distance_mode = 9;

function uses_variance_filter(mode) {
  return mode === variance_mode || mode === hit_distance_mode;
}

function uses_recurrent_resolve(mode) {
  return is_online(mode) || uses_variance_filter(mode);
}

function is_online(mode) {
  return mode === online_mode || mode === online_full_mode;
}

const ptgi_transformer_adaptive_shader = {
  pipeline_shaders: {
    compute: {
      path: "gi/ptgi_transformer_adaptive.wgsl",
      defines: { PTGI_TRANSFORMER_TRAIN: true },
    },
  },
};
/** Full-resolution cosine path integration with a world-space multibounce cache. */
export class PTGI {
  constructor() {
    this.radiance_cache = new SurfaceRadianceCache(true);
    this.frame = {};
    this.batches = [];
    this.reuse_batches = [];
    this.spatial_reuse = null;
    this.transformer = hit_distance_mode;
    this.debug_level = -1;
    this.accumulation = "denoised";
    this.history_index = 0;
    this.history_valid = false;
    this.bound_accumulation = null;
    this.width = 0;
    this.height = 0;
    const usage =
      GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
    const image = (name) => ({ name, width: 0, height: 0, format: "rgba16float", usage });
    this.raw_config = image("ptgi_raw");
    this.sparse_config = image("ptgi_sparse_primary");
    this.sparse_debug_config = image("ptgi_sparse_debug");
    this.sparse_debug_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_sparse_debug.wgsl" } } },
      inputs: Array(3),
      outputs: Array(1),
    };
    this.transformer_output_config = image("ptgi_transformer_output");
    this.transformer_grad_config = {
      name: "ptgi_transformer_gradients",
      size: 10,
      usage: GPUBufferUsage.STORAGE,
    };
    this.transformer_update_config = {
      name: "ptgi_transformer_update_params",
      size: 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    };
    this.transformer_update_data = new Uint32Array(4);
    this.transformer_adaptive_config = {
      name: "ptgi_transformer_adaptive_model",
      size: 156,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    };
    this.transformer_adaptive_initial = new Float32Array(156);
    for (let h = 0; h < 2; h++) {
      for (let c = 0; c < 4; c++) this.transformer_adaptive_initial[h * 19 + c * 5] = 1;
      this.transformer_adaptive_initial[h * 19 + 16] = h === 0 ? -3.68 : -0.88;
      this.transformer_adaptive_initial[h * 19 + 17] = 0;
      this.transformer_adaptive_initial[h * 19 + 18] = -1;
    }
    this.transformer_adaptive_update = {
      shader_setup: {
        pipeline_shaders: { compute: { path: "gi/ptgi_transformer_adaptive_update.wgsl" } },
      },
      inputs: Array(3),
      outputs: Array(1),
      b_force_keep_pass: true,
    };
    this.transformer_pass = {
      shader_setup: ptgi_transformer_adaptive_shader,
      inputs: Array(9),
      outputs: Array(2),
    };
    this.variance_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_variance.wgsl" } } },
      keys: ["ptgi_variance_0", "ptgi_variance_1"],
      inputs: Array(13),
      outputs: Array(2),
    };
    this.online_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_online.wgsl" } } },
      keys: ["ptgi_online_0", "ptgi_online_1"],
      inputs: Array(15),
      outputs: Array(3),
    };
    this.online_resolve = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_online_resolve.wgsl" } } },
      keys: ["ptgi_online_resolve_0", "ptgi_online_resolve_1"],
      inputs: Array(8),
      outputs: Array(2),
    };
    this.online_initial = new Float32Array(156);
    for (let i = 0; i < 4; i++) this.online_initial[i * 5] = 1;
    this.dispatch_training = (g, f) => g.get_physical_pass(f.current_pass).dispatch(39, 1, 1);
    this.transformer_upload = (g) =>
      g
        .get_physical_buffer(this.transformer_model)
        .write_raw(
          is_online(this.transformer) ? this.online_initial : this.transformer_adaptive_initial
        );
    this.transformer_update_upload = (g) =>
      g
        .get_physical_buffer(this.transformer_update_uniform)
        .write_raw(this.transformer_update_data);
    this.transformer_batches = [];
    this.transformer_init = true;
    this.reuse_receivers_config = image("ptgi_reuse_receivers");
    this.reuse_receivers_config.format = "rgba32uint";
    this.reuse_guides_config = image("ptgi_reuse_guides");
    this.reuse_guides_config.format = "r32uint";
    this.reuse_endpoints_config = image("ptgi_reuse_endpoints");
    this.reuse_endpoints_config.format = "rgba32uint";
    this.reuse_secondary_config = image("ptgi_reuse_secondary");
    this.reuse_output_config = image("ptgi_reused");
    this.reuse_reconnect = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_spatial_fused.wgsl" } } },
      inputs: Array(17),
      outputs: Array(1),
    };
    this.reuse_keys = ["ptgi_reuse_0", "ptgi_reuse_1", "ptgi_reuse_cold"];
    this.dispatch_reconnect = (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch(Math.ceil(this.width / 16) * 2, Math.ceil(this.height / 16) * 2, 1);
    this.history_configs = [image("ptgi_history_0"), image("ptgi_history_1")];
    this.moment_configs = [image("ptgi_moments_0"), image("ptgi_moments_1")];
    this.block_configs = [image("ptgi_block_0"), image("ptgi_block_1")];
    this.tail_configs = [image("ptgi_tail_0"), image("ptgi_tail_1")];
    for (const block of [...this.block_configs, ...this.tail_configs]) block.format = "rgba32uint";
    this.context_config = image("ptgi_context");
    this.resolved_config = image("ptgi_resolved");
    this.online_context = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_online_context.wgsl" } } },
      keys: ["ptgi_context_0", "ptgi_context_1"],
      inputs: Array(8),
      outputs: Array(1),
    };
    this.black_config = {
      name: "ptgi_black",
      width: 1,
      height: 1,
      format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING,
    };
    this.queue_config = {
      name: "ptgi_cache_queue",
      size: 2 + 2 * this.radiance_cache.params_data[3],
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    };
    this.history_params_config = {
      name: "ptgi_history_params",
      size: 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    };
    this.history_params = new Uint32Array([0, 8, 0, 0]);
    this.history_pass_keys = [
      "ptgi_temporal_0",
      "ptgi_temporal_1",
      "ptgi_neural_temporal_0",
      "ptgi_neural_temporal_1",
    ];
    this.seed_keys = ["ptgi_seed_0", "ptgi_seed_1", "ptgi_seed_filtered"];
    this.neural_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_neural.wgsl" } } },
      keys: ["ptgi_neural_0", "ptgi_neural_1"],
      inputs: Array(11),
      outputs: Array(2),
    };
    this.history_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_temporal.wgsl" } } },
      inputs: Array(15),
      outputs: Array(4),
    };
    this.dispatch = (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);
    this.upload_history_params = (g) =>
      g.get_physical_buffer(this.history_buffer).write_raw(this.history_params);
    this.reset();
  }

  /** Off exposes raw single-frame GI; temporal isolates the history stage. */
  set_accumulation(mode) {
    const next = mode === "off" ? "off" : mode === "temporal" ? "temporal" : "denoised";
    if (next !== this.accumulation) {
      this.accumulation = next;
      this.history_valid = false;
    }
  }

  add_passes(
    graph,
    width,
    height,
    depth,
    prev_depth,
    normal,
    prev_normal,
    albedo,
    _smra,
    motion,
    tlas_bounds,
    tlas_info,
    blas_nodes,
    blas_directory,
    _transforms,
    compact_transforms,
    index_buffer,
    dense_lights,
    emissive_lights,
    draw_count,
    _hzb,
    force_recreate = false
  ) {
    if (draw_count <= 0 || width <= 0 || height <= 0) {
      this.reset();
      return;
    }
    force_recreate ||=
      width !== this.width ||
      height !== this.height ||
      this.final_gi_texture_indirect_diffuse == null;
    if (this.bound_accumulation !== this.accumulation || this.accumulation === "temporal") {
      graph.mark_pass_cache_bind_groups_dirty(true);
      this.bound_accumulation = this.accumulation;
    }
    this.width = width;
    this.height = height;
    const mode = CVarSystem.get(EngineCVars.Renderer.PTGITransformer, hit_distance_mode);
    if (mode !== this.transformer) {
      this.transformer = mode;
      this.transformer_init = true;
      this.history_valid = false;
      graph.mark_pass_cache_bind_groups_dirty(true);
    }
    const denoise = this.accumulation !== "off";
    const sparse = mode !== 0 && mode !== online_full_mode;
    const use_spatial = mode === 0 && CVarSystem.get(EngineCVars.Renderer.PTGISpatialReuse, false);
    if (this.spatial_reuse !== use_spatial) {
      this.spatial_reuse = use_spatial;
      this.history_valid = false;
      graph.mark_pass_cache_bind_groups_dirty(true);
    }
    if (force_recreate) this.history_valid = false;
    const frame = this.frame;
    frame.depth = depth;
    frame.prev_depth = prev_depth;
    frame.normal = normal;
    frame.prev_normal = prev_normal;
    frame.albedo = albedo;
    frame.motion = motion;
    frame.tlas_bounds = tlas_bounds;
    frame.tlas_info = tlas_info;
    frame.blas_nodes = blas_nodes;
    frame.blas_directory = blas_directory;
    frame.compact_transforms = compact_transforms;
    frame.index_buffer = index_buffer;
    frame.dense_lights = dense_lights;
    frame.emissive_lights = emissive_lights;
    frame.force_recreate = force_recreate;
    this.resize_image(this.raw_config, force_recreate);
    frame.output = graph.create_image(this.raw_config);
    frame.online_skip = frame.output;
    if (denoise && uses_recurrent_resolve(mode)) {
      this.resize_image(this.context_config, force_recreate);
      frame.context = graph.create_image(this.context_config);
      if (!sparse) frame.output = frame.context;
    }
    if (sparse) {
      this.sparse_config.width = Math.ceil(width / 2);
      this.sparse_config.height = Math.ceil(height / 2);
      this.sparse_config.force = force_recreate;
      frame.output = frame.sparse_output = graph.create_image(this.sparse_config);
    }
    if (use_spatial) {
      this.resize_image(this.reuse_receivers_config, force_recreate);
      this.resize_image(this.reuse_guides_config, force_recreate);
      this.resize_image(this.reuse_endpoints_config, force_recreate);
      this.resize_image(this.reuse_secondary_config, force_recreate);
      this.resize_image(this.reuse_output_config, force_recreate);
      frame.reuse_receivers = graph.create_image(this.reuse_receivers_config);
      frame.reuse_guides = graph.create_image(this.reuse_guides_config);
      frame.reuse_endpoints = graph.create_image(this.reuse_endpoints_config);
      frame.reuse_secondary = graph.create_image(this.reuse_secondary_config);
      frame.reuse_output = graph.create_image(this.reuse_output_config);
    }
    frame.extra_c0_counts = graph.create_buffer(this.queue_config);
    const black = graph.create_image(this.black_config);
    frame.reuse_prior_moments = black;
    frame.reuse_prior_history = black;
    frame.reuse_key = 2;
    if (denoise) {
      const previous = this.history_index;
      const next = previous ^ 1;
      this.resize_image(this.history_configs[previous], force_recreate);
      this.resize_image(this.history_configs[next], force_recreate);
      this.resize_image(this.moment_configs[previous], force_recreate);
      this.resize_image(this.moment_configs[next], force_recreate);
      this.resize_image(this.block_configs[previous], force_recreate);
      this.resize_image(this.block_configs[next], force_recreate);
      frame.history_slot = previous;
      frame.history = graph.create_image(this.history_configs[previous]);
      frame.next_history = graph.create_image(this.history_configs[next]);
      frame.previous_moments = graph.create_image(this.moment_configs[previous]);
      if (this.history_valid) {
        frame.reuse_prior_moments = frame.previous_moments;
        frame.reuse_prior_history = frame.history;
        frame.reuse_key = previous;
      }
      frame.next_moments = graph.create_image(this.moment_configs[next]);
      frame.previous_block = graph.create_image(this.block_configs[previous]);
      frame.next_block = graph.create_image(this.block_configs[next]);
      this.resize_image(this.tail_configs[previous], force_recreate);
      this.resize_image(this.tail_configs[next], force_recreate);
      frame.previous_tail = graph.create_image(this.tail_configs[previous]);
      frame.next_tail = graph.create_image(this.tail_configs[next]);
    } else {
      frame.history_slot = 2;
      frame.history = black;
    }

    const count = sparse ? Math.ceil(width / 2) * Math.ceil(height / 2) : width * height;
    this.radiance_cache.params_data[11] =
      denoise && mode === hit_distance_mode ? 4 : sparse ? 2 : 0;
    this.primary_sample_count = count;
    this.radiance_cache.begin_frame(
      graph,
      width,
      height,
      count,
      emissive_lights,
      compact_transforms
    );
    const batches = sparse
      ? this.transformer_batches
      : use_spatial
        ? this.reuse_batches
        : this.batches;
    for (let i = 0, start = 0; start < count; ++i, start += RTGI_PIXEL_BATCH_SIZE) {
      const batch = (batches[i] ??= new PTGITraceBatch(
        sparse
          ? `ptgi_sparse_pixels_${i}`
          : use_spatial
            ? `ptgi_reuse_pixels_${i}`
            : `ptgi_pixels_${i}`,
        start,
        false,
        use_spatial
      ));
      batch.set_size(Math.min(count - start, RTGI_PIXEL_BATCH_SIZE));
      batch.add_passes(graph, this.radiance_cache, frame);
    }
    this.radiance_cache.add_passes(graph, frame);
    if (use_spatial) this.add_spatial_reuse(graph, frame);
    if (mode !== 0 && (denoise || sparse)) {
      if (!denoise) {
        this.resize_image(this.sparse_debug_config, frame.force_recreate);
        const output = graph.create_image(this.sparse_debug_config);
        const debug = this.sparse_debug_pass;
        debug.inputs[0] = this.radiance_cache.params;
        debug.inputs[1] = frame.sparse_output;
        debug.inputs[2] = debug.outputs[0] = output;
        graph.add_pass("ptgi_sparse_debug", RenderPassFlags.Compute, debug, this.dispatch);
        frame.output = output;
      } else {
        this.add_transformer(graph, frame);
      }
    }
    let diffuse = frame.output;
    if (denoise) {
      diffuse = this.add_denoise(graph, frame);
      // Only resolved estimates can bootstrap compatible, young visible cells.
      this.radiance_cache.seed_pass.bind_group_cache_key =
        this.seed_keys[
          this.accumulation === "temporal" || (!uses_recurrent_resolve(mode) && mode !== 5)
            ? frame.history_slot
            : 2
        ];
      this.radiance_cache.add_seed_pass(graph, frame, diffuse);
    }
    this.final_gi_texture_direct = black;
    this.final_gi_texture_indirect_diffuse = diffuse;
    this.final_gi_texture_indirect_specular = black;
    this.debug_texture = null;
  }

  /** Reconnect the reciprocal neighbor and combine the two current-frame proposals. */
  add_spatial_reuse(graph, frame) {
    const reconnect = this.reuse_reconnect;
    reconnect.inputs[0] = this.radiance_cache.params;
    reconnect.inputs[1] = frame.reuse_receivers;
    reconnect.inputs[2] = frame.reuse_guides;
    reconnect.inputs[3] = frame.reuse_endpoints;
    reconnect.inputs[4] = frame.reuse_secondary;
    reconnect.inputs[5] = frame.tlas_bounds;
    reconnect.inputs[6] = frame.tlas_info;
    reconnect.inputs[7] = frame.blas_nodes;
    reconnect.inputs[8] = frame.blas_directory;
    reconnect.inputs[9] = frame.compact_transforms;
    reconnect.inputs[10] = frame.index_buffer;
    reconnect.inputs[11] = this.radiance_cache.entity_index_lookup;
    reconnect.inputs[12] = frame.output;
    reconnect.inputs[13] = reconnect.outputs[0] = frame.reuse_output;
    reconnect.inputs[14] = frame.reuse_prior_moments;
    reconnect.inputs[15] = frame.reuse_prior_history;
    reconnect.inputs[16] = frame.motion;
    reconnect.bind_group_cache_key = this.reuse_keys[frame.reuse_key];
    graph.add_pass(
      "ptgi_spatial_reuse",
      RenderPassFlags.Compute,
      reconnect,
      this.dispatch_reconnect
    );
    frame.reuse_base = frame.output;
    frame.output = frame.reuse_output;
  }

  resize_image(config, force) {
    config.width = this.width;
    config.height = this.height;
    config.force = force;
  }

  add_denoise(graph, frame) {
    this.history_params[0] = Number(this.history_valid);
    this.history_params[1] = uses_recurrent_resolve(this.transformer) ? 4 : 8;
    this.history_params[2] = Number(this.transformer !== 0);
    this.history_params[3] =
      this.transformer === hit_distance_mode
        ? 3
        : this.transformer === variance_mode
          ? 2
          : Number(this.transformer === online_full_mode);
    this.history_buffer = graph.create_buffer(this.history_params_config);
    graph.add_pass(
      "ptgi_history_upload",
      RenderPassFlags.GraphLocal,
      {},
      this.upload_history_params
    );
    const pass = this.history_pass;
    const neural_resolve = this.transformer === 5 && this.accumulation === "denoised";
    pass.bind_group_cache_key =
      this.history_pass_keys[frame.history_slot + (neural_resolve ? 2 : 0)];
    const inputs = pass.inputs;
    inputs[0] = this.history_buffer;
    inputs[1] = frame.output;
    inputs[2] = frame.history;
    inputs[3] = frame.previous_moments;
    inputs[4] = frame.depth;
    inputs[5] = frame.prev_depth;
    inputs[6] = frame.normal;
    inputs[7] = frame.prev_normal;
    inputs[8] = frame.motion;
    if (neural_resolve) this.resize_image(this.context_config, frame.force_recreate);
    inputs[9] = pass.outputs[0] = neural_resolve
      ? graph.create_image(this.context_config)
      : frame.next_history;
    inputs[10] = pass.outputs[1] = frame.next_moments;
    inputs[11] = frame.previous_block;
    inputs[12] = pass.outputs[2] = frame.next_block;
    inputs[13] = frame.previous_tail;
    inputs[14] = pass.outputs[3] = frame.next_tail;
    graph.add_pass("ptgi_temporal", RenderPassFlags.Compute, pass, this.dispatch);
    this.history_index ^= 1;
    this.history_valid = true;
    if (this.accumulation === "temporal") return frame.next_history;

    if (!uses_recurrent_resolve(this.transformer) && !neural_resolve) return frame.next_history;
    this.resize_image(this.resolved_config, frame.force_recreate);
    const resolved = graph.create_image(this.resolved_config);
    if (uses_recurrent_resolve(this.transformer)) {
      const context = this.online_context;
      context.bind_group_cache_key = context.keys[frame.history_slot];
      context.inputs[0] = frame.next_history;
      context.inputs[1] = frame.next_moments;
      context.inputs[2] = frame.depth;
      context.inputs[3] = frame.motion;
      context.inputs[4] = frame.output;
      context.inputs[5] = frame.online_skip;
      context.inputs[6] = context.outputs[0] = frame.context;
      context.inputs[7] = this.history_buffer;
      graph.add_pass("ptgi_online_context", RenderPassFlags.Compute, context, this.dispatch);
      const resolve = this.online_resolve;
      resolve.bind_group_cache_key = resolve.keys[frame.history_slot];
      resolve.inputs[0] = context.outputs[0];
      resolve.inputs[1] = frame.online_skip;
      resolve.inputs[2] = resolve.outputs[0] = frame.next_history;
      resolve.inputs[3] = resolve.outputs[1] = resolved;
      resolve.inputs[4] = frame.output;
      resolve.inputs[5] = frame.next_moments;
      resolve.inputs[6] = frame.depth;
      resolve.inputs[7] = frame.motion;
      graph.add_pass("ptgi_online_resolve", RenderPassFlags.Compute, resolve, this.dispatch);
      return resolved;
    }
    const neural = this.neural_pass;
    neural.bind_group_cache_key = neural.keys[frame.history_slot];
    neural.inputs[0] = this.history_buffer;
    neural.inputs[1] = pass.outputs[0];
    neural.inputs[2] = frame.history;
    neural.inputs[3] = frame.next_moments;
    neural.inputs[4] = frame.previous_moments;
    neural.inputs[5] = frame.depth;
    neural.inputs[6] = frame.prev_depth;
    neural.inputs[7] = frame.motion;
    neural.inputs[8] = frame.previous_tail;
    neural.inputs[9] = neural.outputs[0] = frame.next_history;
    neural.inputs[10] = neural.outputs[1] = resolved;
    graph.add_pass("ptgi_neural", RenderPassFlags.Compute, neural, this.dispatch);
    return resolved;
  }

  /** Reconstruct primary observations and train only the learned modes. */
  add_transformer(graph, frame) {
    const online = is_online(this.transformer);
    this.resize_image(this.transformer_output_config, frame.force_recreate);
    const output = graph.create_image(this.transformer_output_config);
    const groups = Math.ceil(this.width / 8) * Math.ceil(this.height / 8);
    this.transformer_update_data[0] = groups;
    this.transformer_update_data[1] = Number(online);
    this.transformer_update_data[2] = Number(this.history_valid);
    this.transformer_update_uniform = graph.create_buffer(this.transformer_update_config);
    graph.add_pass(
      "ptgi_transformer_update_upload",
      RenderPassFlags.GraphLocal,
      {},
      this.transformer_update_upload
    );
    if (uses_variance_filter(this.transformer)) {
      this.transformer_model = null;
      this.transformer_word_count = 0;
      const variance = this.variance_pass;
      variance.bind_group_cache_key = variance.keys[frame.history_slot];
      variance.inputs[0] = this.radiance_cache.params;
      variance.inputs[1] = frame.output;
      variance.inputs[2] = frame.depth;
      variance.inputs[3] = frame.normal;
      variance.inputs[4] = frame.motion;
      variance.inputs[5] = frame.albedo;
      variance.inputs[6] = frame.history;
      variance.inputs[7] = frame.previous_moments;
      variance.inputs[8] = frame.prev_depth;
      variance.inputs[9] = frame.previous_tail;
      variance.inputs[10] = this.transformer_update_uniform;
      variance.inputs[11] = variance.outputs[0] = frame.online_skip;
      variance.inputs[12] = variance.outputs[1] = output;
      graph.add_pass("ptgi_variance", RenderPassFlags.Compute, variance, this.dispatch);
      frame.output = output;
      return;
    }
    const model_config = this.transformer_adaptive_config;
    model_config.force = this.transformer_init;
    this.transformer_model = graph.create_buffer(model_config);
    this.transformer_word_count = model_config.size;
    if (this.transformer_init) {
      graph.add_pass(
        "ptgi_transformer_initialize",
        RenderPassFlags.GraphLocal,
        {},
        this.transformer_upload
      );
      this.transformer_init = false;
    }
    const grad_words = groups * 40;
    this.transformer_grad_config.force = grad_words > this.transformer_grad_config.size;
    this.transformer_grad_config.size = Math.max(grad_words, this.transformer_grad_config.size);
    const gradients = graph.create_buffer(this.transformer_grad_config);
    const pass = online ? this.online_pass : this.transformer_pass;
    if (online) {
      pass.bind_group_cache_key = pass.keys[frame.history_slot];
      pass.inputs[9] = frame.history;
      pass.inputs[10] = frame.previous_moments;
      pass.inputs[11] = frame.prev_depth;
      pass.inputs[12] = frame.previous_tail;
      pass.inputs[13] = this.transformer_update_uniform;
      pass.inputs[14] = pass.outputs[2] = frame.online_skip;
    }
    pass.inputs[0] = this.radiance_cache.params;
    pass.inputs[1] = frame.output;
    pass.inputs[2] = frame.depth;
    pass.inputs[3] = frame.normal;
    pass.inputs[4] = frame.motion;
    pass.inputs[5] = frame.albedo;
    pass.inputs[6] = this.transformer_model;
    pass.inputs[7] = pass.outputs[0] = output;
    pass.inputs[8] = pass.outputs[1] = gradients;
    graph.add_pass(
      online ? "ptgi_online" : this.transformer === 5 ? "ptgi_transformer_5" : "ptgi_transformer_4",
      RenderPassFlags.Compute,
      pass,
      this.dispatch
    );
    const update = this.transformer_adaptive_update;
    update.inputs[0] = this.transformer_update_uniform;
    update.inputs[1] = update.outputs[0] = this.transformer_model;
    update.inputs[2] = gradients;
    graph.add_pass(
      "ptgi_transformer_update",
      RenderPassFlags.Compute,
      update,
      this.dispatch_training
    );
    frame.output = output;
  }

  add_debug_passes(graph, _width, _height, _normal, _depth, scene_color, debug_view) {
    this.debug_texture =
      debug_view === DebugDrawType.GI_SurfaceCache && this.final_gi_texture_indirect_diffuse != null
        ? this.radiance_cache.add_debug_passes(graph, this.frame, scene_color)
        : null;
    return this.debug_texture;
  }

  reset() {
    if (this.final_gi_texture_indirect_diffuse != null) this.radiance_cache.invalidate();
    this.history_valid = false;
    this.transformer_init = true;
    this.final_gi_texture_direct = null;
    this.final_gi_texture_indirect_diffuse = null;
    this.final_gi_texture_indirect_specular = null;
    this.debug_texture = null;
  }
}
