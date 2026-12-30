import { DebugDrawType, RenderPassFlags } from "../renderer_types.js";
import {
  PTGITraceBatch,
  RTGI_PIXEL_BATCH_SIZE,
  SurfaceRadianceCache,
} from "./radiance_caches/surface_cache.js";

const ptgi_filter_shader = {
  pipeline_shaders: { compute: { path: "gi/ptgi_atrous.wgsl" } },
};
const ptgi_filter_first_shader = {
  pipeline_shaders: {
    compute: { path: "gi/ptgi_atrous.wgsl", defines: { PTGI_WIDE_FIRST: true } },
  },
};

/** Full-resolution cosine path integration with a world-space multibounce cache. */
export class PTGI {
  constructor() {
    this.radiance_cache = new SurfaceRadianceCache(true);
    this.frame = {};
    this.batches = [];
    this.debug_level = -1;
    this.accumulation = "denoised";
    this.history_index = 0;
    this.history_phase = 0;
    this.history_valid = false;
    this.bound_accumulation = null;
    this.width = 0;
    this.height = 0;
    const usage =
      GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
    const image = (name) => ({ name, width: 0, height: 0, format: "rgba16float", usage });
    this.raw_config = image("ptgi_raw");
    this.history_configs = [image("ptgi_history_0"), image("ptgi_history_1")];
    this.moment_configs = [image("ptgi_moments_0"), image("ptgi_moments_1")];
    this.block_configs = [image("ptgi_block_0"), image("ptgi_block_1")];
    for (const block of this.block_configs) block.format = "rgba32uint";
    this.filter_configs = [image("ptgi_filter_0"), image("ptgi_filter_1")];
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
    this.history_pass_keys = ["ptgi_temporal_0", "ptgi_temporal_1"];
    this.seed_keys = ["ptgi_seed_0", "ptgi_seed_1", "ptgi_seed_filtered"];
    this.history_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/ptgi_temporal.wgsl" } } },
      inputs: Array(13),
      outputs: Array(3),
    };
    this.filter_passes = [1, 2, 4, 8, 16].map((step, index) => ({
      data: new Uint32Array([step, 0, 0, 0]),
      keys: [`ptgi_atrous_${index}_0`, `ptgi_atrous_${index}_1`],
      config: {
        name: `ptgi_filter_params_${index}`,
        size: 4,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      },
      shader_setup: index === 0 ? ptgi_filter_first_shader : ptgi_filter_shader,
      inputs: Array(7),
      outputs: Array(1),
    }));
    this.dispatch = (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);
    this.upload_history_params = (g) =>
      g.get_physical_buffer(this.history_buffer).write_raw(this.history_params);
    this.upload_filter_params = this.filter_passes.map(
      (pass) => (g) => g.get_physical_buffer(pass.uniform).write_raw(pass.data)
    );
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
    frame.extra_c0_counts = graph.create_buffer(this.queue_config);
    const black = graph.create_image(this.black_config);
    const denoise = this.accumulation !== "off";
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
      frame.next_moments = graph.create_image(this.moment_configs[next]);
      frame.previous_block = graph.create_image(this.block_configs[previous]);
      frame.next_block = graph.create_image(this.block_configs[next]);
    } else {
      frame.history_slot = 2;
      frame.history = black;
    }

    const count = width * height;
    this.radiance_cache.begin_frame(
      graph,
      width,
      height,
      count,
      emissive_lights,
      compact_transforms
    );
    for (let i = 0, start = 0; start < count; ++i, start += RTGI_PIXEL_BATCH_SIZE) {
      const batch = (this.batches[i] ??= new PTGITraceBatch(`ptgi_pixels_${i}`, start));
      batch.set_size(Math.min(count - start, RTGI_PIXEL_BATCH_SIZE));
      batch.add_passes(graph, this.radiance_cache, frame);
    }
    this.radiance_cache.add_passes(graph, frame);
    let diffuse = frame.output;
    if (denoise) {
      diffuse = this.add_denoise(graph, frame);
      // Only resolved estimates can bootstrap compatible, young visible cells.
      this.radiance_cache.seed_pass.bind_group_cache_key =
        this.seed_keys[this.accumulation === "temporal" ? frame.history_slot : 2];
      this.radiance_cache.add_seed_pass(graph, frame, diffuse);
    }
    this.final_gi_texture_direct = black;
    this.final_gi_texture_indirect_diffuse = diffuse;
    this.final_gi_texture_indirect_specular = black;
    this.debug_texture = null;
  }

  resize_image(config, force) {
    config.width = this.width;
    config.height = this.height;
    config.force = force;
  }

  add_denoise(graph, frame) {
    if (!this.history_valid) this.history_phase = 0;
    this.history_params[0] = Number(this.history_valid);
    this.history_params[2] = this.history_phase;
    this.history_buffer = graph.create_buffer(this.history_params_config);
    graph.add_pass(
      "ptgi_history_upload",
      RenderPassFlags.GraphLocal,
      {},
      this.upload_history_params
    );
    const pass = this.history_pass;
    pass.bind_group_cache_key = this.history_pass_keys[frame.history_slot];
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
    inputs[9] = pass.outputs[0] = frame.next_history;
    inputs[10] = pass.outputs[1] = frame.next_moments;
    inputs[11] = frame.previous_block;
    inputs[12] = pass.outputs[2] = frame.next_block;
    graph.add_pass("ptgi_temporal", RenderPassFlags.Compute, pass, this.dispatch);
    this.history_index ^= 1;
    this.history_phase = (this.history_phase + 1) & 1;
    this.history_valid = true;
    if (this.accumulation === "temporal") return frame.next_history;

    let diffuse = frame.next_history;
    const filter_images = (this.filter_images ??= Array(2));
    for (let i = 0; i < 2; ++i) {
      this.resize_image(this.filter_configs[i], frame.force_recreate);
      filter_images[i] = graph.create_image(this.filter_configs[i]);
    }
    for (let i = 0; i < this.filter_passes.length; ++i) {
      const filter = this.filter_passes[i];
      const output = filter_images[i & 1];
      filter.bind_group_cache_key = filter.keys[frame.history_slot];
      filter.uniform = graph.create_buffer(filter.config);
      graph.add_pass(
        filter.config.name,
        RenderPassFlags.GraphLocal,
        {},
        this.upload_filter_params[i]
      );
      filter.inputs[0] = filter.uniform;
      filter.inputs[1] = diffuse;
      filter.inputs[2] = frame.next_moments;
      filter.inputs[3] = frame.depth;
      filter.inputs[4] = frame.normal;
      filter.inputs[5] = frame.motion;
      filter.inputs[6] = filter.outputs[0] = output;
      graph.add_pass(`ptgi_atrous_${i}`, RenderPassFlags.Compute, filter, this.dispatch);
      diffuse = output;
    }
    return diffuse;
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
    this.final_gi_texture_direct = null;
    this.final_gi_texture_indirect_diffuse = null;
    this.final_gi_texture_indirect_specular = null;
    this.debug_texture = null;
  }
}
