import { DebugDrawType, RenderPassFlags } from "../renderer_types.js";
import {
  RTGI_PIXEL_BATCH_SIZE,
  SurfaceCacheTraceBatch,
  SurfaceRadianceCache,
} from "./radiance_caches/surface_cache.js";

const HASH_WORDS = (262144 + 65536 + 16384 + 8192) * 2;
const PROBE_WORDS = (65536 + 16384 + 4096 + 2048) * 4;
const CASCADE_SLOTS = [65536 * 17, 16384 * 64, 4096 * 256, 2048 * 1024];
const COUNTER_WORDS = 12;
const THREAD_DISPATCH_OFFSET = 16;
const PROBE_DISPATCH_OFFSET = 32;
const CASCADE_DIRS = [16, 64, 256, 1024];

const init_c0_shader = { pipeline_shaders: { compute: { path: "gi/src_init_c0.wgsl" } } };
const init_parent_shader = { pipeline_shaders: { compute: { path: "gi/src_init_parent.wgsl" } } };
const deposit_shader = { pipeline_shaders: { compute: { path: "gi/src_deposit.wgsl" } } };
const merge_shader = { pipeline_shaders: { compute: { path: "gi/src_merge.wgsl" } } };
const merge_c0_shader = { pipeline_shaders: { compute: { path: "gi/src_merge_c0.wgsl" } } };
const shade_shader = { pipeline_shaders: { compute: { path: "gi/src_shade.wgsl" } } };

/** Checkerboard world-space Split Radiance Cascades with a recurrent multibounce cache. */
export class RTGI {
  constructor() {
    this.radiance_cache = new SurfaceRadianceCache();
    this.batches = [];
    this.frame = {};
    this.output_config = {
      name: "rtgi_indirect_diffuse",
      format: "rgba16float",
      usage:
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    };
    this.history_config = {
      name: "rtgi_diffuse_history",
      format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    };
    this.history_pass = { inputs: Array(1), outputs: Array(1) };
    this.edge_config = { name: "rtgi_edge_history", size: 0, usage: GPUBufferUsage.STORAGE };
    this.store_history = (graph, _frame_data, encoder) => {
      graph
        .get_physical_image(this.frame.history)
        .copy_texture(encoder, graph.get_physical_image(this.frame.output));
    };
    this.atlas_config = {
      name: "rtgi_src_irradiance_atlas",
      format: "rgba16float",
      width: 2048,
      height: 2048,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.black_config = {
      name: "rtgi_black",
      format: "rgba16float",
      width: 1,
      height: 1,
      usage: GPUTextureUsage.TEXTURE_BINDING,
    };

    this.hashmaps_config = {
      name: "rtgi_src_hashmaps",
      size: HASH_WORDS,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    };
    this.probes_config = {
      name: "rtgi_src_probes",
      size: PROBE_WORDS,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    };
    this.counter_configs = [0, 1, 2, 3].map((level) => ({
      name: `rtgi_src_counter_${level}`,
      size: COUNTER_WORDS,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    }));
    this.cascade_configs = [0, 1, 2, 3].map((level) => ({
      name: `rtgi_src_cascade_${level}`,
      size: CASCADE_SLOTS[level] * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }));
    this.stage_configs = [0, 1, 2, 3].map((level) => ({
      name: `rtgi_src_stage_${level}`,
      size: 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));
    this.stage_data = CASCADE_DIRS.map((dirs, level) => new Uint32Array([level, dirs, 0, 0]));
    this.counter_init_data = new Uint32Array([0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0]);

    this.counters = Array(4);
    this.cascades = Array(4);
    this.stages = Array(4);

    this.init_c0_pass = { shader_setup: init_c0_shader, inputs: Array(6), outputs: Array(3) };
    this.deposit_pass = { shader_setup: deposit_shader, inputs: Array(11), outputs: Array(5) };
    this.merge_c0_pass = { shader_setup: merge_c0_shader, inputs: Array(6), outputs: Array(1) };
    this.shade_pass = { shader_setup: shade_shader, inputs: Array(15), outputs: Array(2) };

    this.init_parent_passes = [0, 1, 2].map((level) => ({
      name: `rtgi_src_init_parent_${level}`,
      shader_setup: init_parent_shader,
      inputs: Array(5),
      outputs: Array(3),
      execute: (graph, frame_data) =>
        graph
          .get_physical_pass(frame_data.current_pass)
          .dispatch_indirect(
            graph.get_physical_buffer(this.counters[level]),
            THREAD_DISPATCH_OFFSET
          ),
    }));
    this.merge_passes = [3, 2, 1].map((level) => ({
      name: `rtgi_src_merge_${level}`,
      level,
      shader_setup: merge_shader,
      inputs: Array(6),
      outputs: Array(1),
      execute: (graph, frame_data) =>
        graph
          .get_physical_pass(frame_data.current_pass)
          .dispatch_indirect(
            graph.get_physical_buffer(this.counters[level]),
            PROBE_DISPATCH_OFFSET
          ),
    }));

    this.dispatch_samples = (graph, frame_data) =>
      graph
        .get_physical_pass(frame_data.current_pass)
        .dispatch(
          Math.ceil(this.output_config.width / 16),
          Math.ceil(this.output_config.height / 8),
          1
        );
    this.dispatch_screen = (graph, frame_data) =>
      graph
        .get_physical_pass(frame_data.current_pass)
        .dispatch(
          Math.ceil(this.output_config.width / 8),
          Math.ceil(this.output_config.height / 8),
          1
        );
    this.dispatch_merge_c0 = (graph, frame_data) =>
      graph
        .get_physical_pass(frame_data.current_pass)
        .dispatch_indirect(graph.get_physical_buffer(this.counters[0]), PROBE_DISPATCH_OFFSET);
    this.clear_state = (graph, _frame_data, encoder) => {
      encoder.clearBuffer(graph.get_physical_buffer(this.hashmaps).buffer);
      for (let i = 0; i < 4; ++i) {
        encoder.clearBuffer(graph.get_physical_buffer(this.cascades[i]).buffer);
        graph.get_physical_buffer(this.counters[i]).write_raw(this.counter_init_data);
        graph.get_physical_buffer(this.stages[i]).write_raw(this.stage_data[i]);
      }
    };
    this.reset();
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
    smra,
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

    force_recreate ||= width !== this.output_config.width || height !== this.output_config.height;
    this.output_config.width = width;
    this.output_config.height = height;
    this.output_config.force = force_recreate;

    const frame = this.frame;
    frame.output = graph.create_image(this.output_config);
    this.history_config.force = force_recreate || this.final_gi_texture_indirect_diffuse == null;
    this.history_config.width = width;
    this.history_config.height = height;
    frame.history = graph.create_image(this.history_config);
    this.edge_config.size = Math.ceil(width / 8) * Math.ceil(height / 8) * 32;
    this.edge_config.force = this.history_config.force;
    frame.edge_history = graph.create_buffer(this.edge_config);
    frame.prev_depth = prev_depth;
    frame.prev_normal = prev_normal;
    frame.force_recreate = force_recreate;
    frame.depth = depth;
    frame.normal = normal;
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

    this.add_probe_init(graph, frame);

    const pixel_count = Math.ceil(width / 2) * height;
    this.radiance_cache.begin_frame(graph, width, height, pixel_count, emissive_lights);
    const batch_count = Math.ceil(pixel_count / RTGI_PIXEL_BATCH_SIZE);
    for (let index = 0; index < batch_count; ++index) {
      const start = index * RTGI_PIXEL_BATCH_SIZE;
      const batch = (this.batches[index] ??= new SurfaceCacheTraceBatch(
        `rtgi_pixels_${index}`,
        start,
        false
      ));
      batch.set_size(Math.min(pixel_count - start, RTGI_PIXEL_BATCH_SIZE));
      batch.add_passes(graph, this.radiance_cache, frame);
    }
    this.radiance_cache.add_passes(graph, frame);

    this.add_deposit_merge_and_shade(graph, frame, smra);

    const black = graph.create_image(this.black_config);
    this.final_gi_texture_direct = black;
    this.final_gi_texture_indirect_diffuse = frame.output;
    this.final_gi_texture_indirect_specular = black;
    this.debug_texture = null;
  }

  add_probe_init(graph, frame) {
    this.hashmaps = graph.create_buffer(this.hashmaps_config);
    this.probes = graph.create_buffer(this.probes_config);
    for (let i = 0; i < 4; ++i) {
      this.counters[i] = graph.create_buffer(this.counter_configs[i]);
      this.cascades[i] = graph.create_buffer(this.cascade_configs[i]);
      this.stages[i] = graph.create_buffer(this.stage_configs[i]);
    }
    this.atlas = graph.create_image(this.atlas_config);

    graph.add_pass("rtgi_src_clear", RenderPassFlags.GraphLocal, {}, this.clear_state);

    const init_c0 = this.init_c0_pass.inputs;
    init_c0[0] = frame.depth;
    init_c0[1] = frame.normal;
    init_c0[2] = frame.motion;
    init_c0[3] = this.init_c0_pass.outputs[0] = this.hashmaps;
    init_c0[4] = this.init_c0_pass.outputs[1] = this.probes;
    init_c0[5] = this.init_c0_pass.outputs[2] = this.counters[0];
    graph.add_pass(
      "rtgi_src_init_c0",
      RenderPassFlags.Compute,
      this.init_c0_pass,
      this.dispatch_samples
    );

    for (let level = 0; level < 3; ++level) {
      const pass = this.init_parent_passes[level];
      pass.inputs[0] = this.stages[level];
      pass.inputs[1] = pass.outputs[0] = this.hashmaps;
      pass.inputs[2] = pass.outputs[1] = this.probes;
      pass.inputs[3] = this.counters[level];
      pass.inputs[4] = pass.outputs[2] = this.counters[level + 1];
      graph.add_pass(pass.name, RenderPassFlags.Compute, pass, pass.execute);
    }
  }

  add_deposit_merge_and_shade(graph, frame, smra) {
    const dep = this.deposit_pass.inputs;
    dep[0] = frame.output;
    dep[1] = frame.depth;
    dep[2] = frame.normal;
    dep[3] = frame.motion;
    dep[4] = this.hashmaps;
    dep[5] = this.probes;
    dep[6] = this.deposit_pass.outputs[0] = this.cascades[0];
    dep[7] = this.deposit_pass.outputs[1] = this.cascades[1];
    dep[8] = this.deposit_pass.outputs[2] = this.cascades[2];
    dep[9] = this.deposit_pass.outputs[3] = this.cascades[3];
    dep[10] = this.deposit_pass.outputs[4] = this.radiance_cache.ray_work;
    graph.add_pass(
      "rtgi_src_deposit",
      RenderPassFlags.Compute,
      this.deposit_pass,
      this.dispatch_samples
    );

    const far_merged = graph.create_buffer({
      name: "rtgi_src_far_merged",
      size: 2048 * 256 * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    for (let i = 0; i < this.merge_passes.length; ++i) {
      const pass = this.merge_passes[i];
      const level = pass.level;
      pass.inputs[0] = this.stages[level];
      pass.inputs[1] = this.hashmaps;
      pass.inputs[2] = this.probes;
      pass.inputs[3] = this.counters[level];
      pass.inputs[4] = level === 2 ? far_merged : this.cascades[Math.min(3, level + 1)];
      pass.inputs[5] = pass.outputs[0] = level === 3 ? far_merged : this.cascades[level];
      graph.add_pass(pass.name, RenderPassFlags.Compute, pass, pass.execute);
    }

    const merge_c0 = this.merge_c0_pass.inputs;
    merge_c0[0] = this.hashmaps;
    merge_c0[1] = this.probes;
    merge_c0[2] = this.counters[0];
    merge_c0[3] = this.cascades[1];
    merge_c0[4] = this.cascades[0];
    merge_c0[5] = this.merge_c0_pass.outputs[0] = this.atlas;
    graph.add_pass(
      "rtgi_src_merge_c0",
      RenderPassFlags.Compute,
      this.merge_c0_pass,
      this.dispatch_merge_c0
    );

    const shade = this.shade_pass.inputs;
    shade[0] = frame.depth;
    shade[1] = frame.normal;
    shade[2] = frame.motion;
    shade[3] = smra;
    shade[4] = this.hashmaps;
    shade[5] = this.probes;
    shade[6] = this.atlas;
    shade[7] = this.shade_pass.outputs[0] = frame.output;
    shade[8] = frame.history;
    shade[9] = frame.prev_depth;
    shade[10] = frame.prev_normal;
    shade[11] = this.shade_pass.outputs[1] = frame.edge_history;
    shade[12] = this.radiance_cache.ray_work;
    shade[13] = this.radiance_cache.params;
    shade[14] = this.radiance_cache.cells;
    graph.add_pass(
      "rtgi_src_shade",
      RenderPassFlags.Compute,
      this.shade_pass,
      this.dispatch_screen
    );
    this.history_pass.inputs[0] = frame.output;
    this.history_pass.outputs[0] = frame.history;
    graph.add_pass(
      "rtgi_store_history",
      RenderPassFlags.GraphLocal,
      this.history_pass,
      this.store_history
    );
  }

  add_debug_passes(graph, _width, _height, _normal, _depth, scene_color, debug_view) {
    this.debug_texture =
      debug_view === DebugDrawType.GI_SurfaceCache && this.final_gi_texture_indirect_diffuse != null
        ? this.radiance_cache.add_debug_passes(graph, this.frame, scene_color)
        : null;
    return this.debug_texture;
  }

  reset() {
    if (this.final_gi_texture_indirect_diffuse != null) {
      this.radiance_cache.invalidate();
    }
    this.final_gi_texture_direct = null;
    this.final_gi_texture_indirect_diffuse = null;
    this.final_gi_texture_indirect_specular = null;
    this.debug_texture = null;
  }
}
