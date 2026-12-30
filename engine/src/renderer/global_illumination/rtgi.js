import { EMISSIVE_LIGHT_WORD_STRIDE } from "../pipelines/light_sampling_pipeline.js";
import { CVarSystem } from "../../core/cvar_system.js";
import { EngineCVars } from "../../../config/cvars.js";
import { DebugDrawType, RenderPassFlags } from "../renderer_types.js";
import {
  RTGI_PIXEL_BATCH_SIZE,
  SurfaceCacheTraceBatch,
  WorldProbeTraceBatch,
  SurfaceRadianceCache,
} from "./radiance_caches/surface_cache.js";

const INTERVAL_KEY_WORDS = 65536 * 4;
const HASH_WORDS = (262144 + 65536 + 16384 + 8192) * 2;
const PROBE_LIMITS = [65536, 16384, 4096, 2048];
const PROBE_WORDS = PROBE_LIMITS.reduce((total, limit) => total + limit, 0) * 4;
const STATS_ENABLED = new Uint32Array([1]);
const CASCADE_SLOTS = [65536 * 33, 16384 * 128, 4096 * 512, 2048 * 2048];
const COUNTER_WORDS = 12;
const THREAD_DISPATCH_OFFSET = 16;
const PROBE_DISPATCH_OFFSET = 32;
const CASCADE_DIRS = [32, 128, 512, 2048];

const init_parent_shader = { pipeline_shaders: { compute: { path: "gi/src_init_parent.wgsl" } } };
const deposit_shader = { pipeline_shaders: { compute: { path: "gi/src_deposit.wgsl" } } };
const cascade_debug_shader = { pipeline_shaders: { compute: { path: "gi/src_debug.wgsl" } } };
const cascade_debug_names = CASCADE_DIRS.map((_, level) => `rtgi_src_debug_${level}`);
const cascade_metrics = [
  "off",
  "radiance",
  "transmittance",
  "samples",
  "coverage",
  "occupancy",
  "cones",
];
const merge_shader = { pipeline_shaders: { compute: { path: "gi/src_merge.wgsl" } } };
const merge_c0_shader = { pipeline_shaders: { compute: { path: "gi/src_merge_c0.wgsl" } } };
const resolve_shader = { pipeline_shaders: { compute: { path: "gi/src_resolve.wgsl" } } };
const far_receiver_anchor_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_far_receiver.wgsl", defines: { RTGI_FAR_ANCHOR: true } },
  },
};
const far_receiver_fallback_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_far_receiver.wgsl", defines: { RTGI_FAR_FALLBACK: true } },
  },
};
const source_trace_shader = {
  pipeline_shaders: { compute: { path: "gi/src_source_trace.wgsl" } },
};
const shade_shader = { pipeline_shaders: { compute: { path: "gi/src_shade.wgsl" } } };

/** Full-rate world-space Split Radiance Cascades with a recurrent multibounce cache. */
export class RTGI {
  constructor() {
    this.radiance_cache = new SurfaceRadianceCache();
    this.batches = [];
    this.world_batches = PROBE_LIMITS.map((n, l) =>
      Array.from(
        { length: Math.ceil((n * (16 * 4 ** l)) / RTGI_PIXEL_BATCH_SIZE) },
        (_, i) =>
          new WorldProbeTraceBatch(
            `rtgi_world_${l}_${i}`,
            i * RTGI_PIXEL_BATCH_SIZE,
            RTGI_PIXEL_BATCH_SIZE,
            l
          )
      )
    );
    this.world_dispatch_configs = this.world_batches.map((batches, l) => ({
      name: `rtgi_world_dispatch_${l}`,
      size: batches.length * 12 + 3,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    }));
    this.world_dispatch_passes = this.world_batches.map(() => ({
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_world_dispatch.wgsl" } } },
      inputs: Array(4),
      outputs: Array(1),
    }));
    this.world_request_config = {
      name: "rtgi_world_requests",
      size: 65536,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    };
    this.world_request_passes = Array.from({ length: 3 }, () => ({
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_world_request.wgsl" } } },
      inputs: Array(7),
      outputs: Array(1),
    }));
    this.world_packet_configs = PROBE_LIMITS.map((n, l) => ({
      name: `rtgi_world_packets_${l}`,
      size: n + 1,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }));
    this.world_publish_config = {
      name: "rtgi_world_publish_dispatch",
      size: 3,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    };
    this.world_publish_dispatch = {
      shader_setup: {
        pipeline_shaders: { compute: { path: "gi/src_world_publish_dispatch.wgsl" } },
      },
      inputs: Array(5),
      outputs: Array(1),
    };
    this.influence_buffer_config = {
      name: "rtgi_emitter_influence_data",
      size: 8192,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    };
    this.influence_texture_config = {
      name: "rtgi_emitter_influence",
      width: 256,
      height: 32,
      format: "r32uint",
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.influence_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_emitter_influence.wgsl" } } },
      inputs: Array(2),
      outputs: Array(1),
    };
    this.world_anchor_config = {
      name: "rtgi_world_anchors",
      size: PROBE_WORDS,
      usage: GPUBufferUsage.STORAGE,
    };
    this.native_counter_configs = PROBE_LIMITS.map((_, l) => ({
      name: `rtgi_src_native_counter_${l}`,
      size: COUNTER_WORDS,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));
    this.world_parent_passes = [0, 1, 2].map(() => ({
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_world_parent.wgsl" } } },
      inputs: Array(9),
      outputs: Array(5),
    }));
    this.world_parent_halo_passes = [0, 1, 2].map(() => ({
      shader_setup: {
        pipeline_shaders: {
          compute: { path: "gi/src_world_parent.wgsl", entry_point: "cs_halo_count" },
        },
      },
      inputs: Array(9),
      outputs: Array(5),
    }));
    this.world_parent_publish_passes = [0, 1, 2].map(() => ({
      shader_setup: {
        pipeline_shaders: {
          compute: { path: "gi/src_world_parent.wgsl", entry_point: "cs_halo_publish" },
        },
      },
      inputs: Array(9),
      outputs: Array(5),
    }));
    this.world_parent_budget_passes = [0, 1, 2].map(() => ({
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_world_halo_budget.wgsl" } } },
      inputs: Array(3),
      outputs: Array(1),
    }));
    this.world_parent_budget_configs = [0, 1, 2].map((l) => ({
      name: `rtgi_world_halo_budget_${l}`,
      size: 65,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }));
    this.clear_new_passes = [0, 1, 2, 3].map(() => ({
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_world_clear_new.wgsl" } } },
      inputs: Array(4),
      outputs: Array(1),
    }));
    this.world_anchor_passes = PROBE_LIMITS.map(() => ({
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_world_anchor.wgsl" } } },
      inputs: Array(13),
      outputs: Array(1),
    }));
    this.world_pack_passes = PROBE_LIMITS.map(() => ({
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_world_pack.wgsl" } } },
      inputs: Array(8),
      outputs: Array(2),
    }));
    this.frame = {};
    this.output_config = {
      name: "rtgi_indirect_diffuse",
      format: "rgba16float",
      usage:
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    };
    this.raw_config = { ...this.output_config, name: "rtgi_src_raw" };
    this.history_configs = [0, 1].map((index) => ({
      name: `rtgi_src_history_${index}`,
      size: 0,
      usage: GPUBufferUsage.STORAGE,
    }));
    this.history_index = 0;
    this.resolve_pass = { shader_setup: resolve_shader, inputs: Array(9), outputs: Array(2) };
    this.interval_configs = [0, 1, 2].map((age) => ({
      name: `rtgi_src_intervals_${age}`,
      size: 0,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }));
    this.intervals = Array(3);
    this.interval_index = 0;
    this.interval_count = 0;
    this.accumulation = "interval";
    this.copy_interval_keys = (graph, _frame_data, encoder) => {
      encoder.copyBufferToBuffer(
        graph.get_physical_buffer(this.probes).buffer,
        0,
        graph.get_physical_buffer(this.deposit_pass.outputs[5]).buffer,
        0,
        INTERVAL_KEY_WORDS * 4
      );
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
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    };
    this.counter_configs = [0, 1, 2, 3].map((level) => ({
      name: `rtgi_src_counter_${level}`,
      size: COUNTER_WORDS,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.UNIFORM |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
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

    this.ranges_config = {
      name: "rtgi_src_ray_ranges",
      size: HASH_WORDS / 2 + PROBE_WORDS / 4 + 3,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    };
    this.indices_config = { name: "rtgi_src_ray_indices", size: 0, usage: GPUBufferUsage.STORAGE };
    this.extra_c0_counts_config = {
      name: "rtgi_src_extra_c0_counts",
      size: 2 * 262144,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    };
    this.baseline_c0_counter_config = {
      name: "rtgi_src_baseline_c0_counter",
      size: COUNTER_WORDS,
      usage:
        GPUBufferUsage.UNIFORM |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.STORAGE,
    };
    this.capacity_config = {
      name: "rtgi_src_capacity_control",
      size: 12,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.UNIFORM |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST,
    };
    const capacity_pass = (path, inputs, outputs, entry_point) => ({
      shader_setup: {
        pipeline_shaders: { compute: { path, ...(entry_point ? { entry_point } : {}) } },
      },
      inputs: Array(inputs),
      outputs: Array(outputs),
    });
    this.capacity_dispatch_configs = ["baseline", "halo"].map((name) => ({
      name: `rtgi_src_${name}_dispatch`,
      size: 3,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    }));
    this.capacity_begin = capacity_pass("gi/src_capacity_begin.wgsl", 2, 2);
    this.capacity_upper_pressure = capacity_pass("gi/src_capacity_upper_pressure.wgsl", 4, 1);
    this.capacity_checks = Array.from({ length: 3 }, () =>
      capacity_pass("gi/src_capacity_check.wgsl", 3, 1)
    );
    this.capacity_clears = Array.from({ length: 3 }, () =>
      capacity_pass("gi/src_capacity_clear.wgsl", 5, 4)
    );
    this.capacity_runs = Array.from({ length: 4 }, () => ({
      init: capacity_pass("gi/src_init_c0.wgsl", 11, 6),
      baseline: capacity_pass("gi/src_capacity_snapshot.wgsl", 4, 2),
      expand: capacity_pass("gi/src_expand_c0.wgsl", 8, 4),
      expand_small: capacity_pass("gi/src_expand_c0.wgsl", 8, 4, "cs_small"),
      halo_snapshot: capacity_pass("gi/src_capacity_snapshot.wgsl", 4, 2),
      halo: capacity_pass("gi/src_expand_c0.wgsl", 8, 4, "cs_world_halo"),
    }));
    this.halo_counter_config = {
      ...this.baseline_c0_counter_config,
      name: "rtgi_src_halo_counter",
    };
    this.replay_passes = this.interval_configs.map((config) => ({
      name: `${config.name}_replay`,
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_replay.wgsl" } } },
      inputs: Array(8),
      outputs: Array(4),
    }));
    this.clear_cascade_passes = CASCADE_DIRS.map((_, level) => ({
      name: `rtgi_src_clear_active_${level}`,
      shader_setup: {
        pipeline_shaders: {
          compute: { path: "gi/src_clear_active.wgsl", entry_point: level === 0 ? "cs_c0" : "cs" },
        },
      },
      inputs: Array(3),
      outputs: Array(1),
      execute: (graph, frame_data) =>
        graph
          .get_physical_pass(frame_data.current_pass)
          .dispatch_indirect(
            graph.get_physical_buffer(this.counters[level]),
            level === 0 ? THREAD_DISPATCH_OFFSET : PROBE_DISPATCH_OFFSET
          ),
    }));
    this.deposit_pass = { shader_setup: deposit_shader, inputs: Array(15), outputs: Array(6) };
    this.probe_overlay = null;
    this.debug_level = -1;
    this.debug_pass = { shader_setup: cascade_debug_shader, inputs: Array(10), outputs: Array(1) };
    this.merge_c0_pass = { shader_setup: merge_c0_shader, inputs: Array(5), outputs: Array(1) };
    this.far_visibility_dispatch_config = {
      name: "rtgi_far_visibility_dispatch",
      size: 21,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    };
    this.far_visibility_dispatch_pass = {
      shader_setup: {
        pipeline_shaders: { compute: { path: "gi/rtgi_far_visibility_dispatch.wgsl" } },
      },
      inputs: Array(6),
      outputs: Array(4),
    };
    const source_usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    this.source_chart_config = {
      name: "src_source_representatives",
      size: 12 + PROBE_LIMITS[0] * (1 + 16 * 3),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    };
    this.source_receiver_config = {
      name: "src_source_receiver_geometry",
      format: "r32uint",
      width: 1,
      height: 1,
      usage: source_usage,
    };
    this.source_anchor_config = {
      name: "src_source_anchors",
      format: "rgba32uint",
      width: 256,
      height: PROBE_LIMITS[0] / 256,
      usage: source_usage,
    };
    this.source_field_config = {
      name: "src_source_field",
      format: "r32uint",
      width: 4096,
      height: PROBE_LIMITS[0] / 256,
      usage: source_usage,
    };
    const source_pass = (path, input_count, output_count) => ({
      shader_setup: { pipeline_shaders: { compute: { path } } },
      inputs: Array(input_count),
      outputs: Array(output_count),
    });
    this.source_clear_pass = source_pass("gi/src_source_clear_charts.wgsl", 2, 1);
    this.source_representative_pass = source_pass("gi/src_source_representative.wgsl", 15, 2);
    this.source_anchor_pass = source_pass("gi/src_source_anchor.wgsl", 15, 2);
    this.source_trace_pass = {
      shader_setup: source_trace_shader,
      inputs: Array(12),
      outputs: Array(1),
    };
    this.far_pair_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/rtgi_far_pair.wgsl" } } },
      inputs: Array(2),
      outputs: Array(1),
    };
    this.far_c0_meta_config = {
      name: "src_far_c0_meta",
      format: "rgba32uint",
      width: 256,
      height: 256,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_c0_parent_config = {
      name: "src_far_c0_parents",
      format: "rgba32uint",
      width: 768,
      height: 256,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_c0_direct_config = {
      name: "src_far_c0_direct",
      format: "rgba16float",
      width: 256,
      height: 256,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_c0_indices_config = {
      name: "src_far_c0_receiver_indices",
      format: "rgba32uint",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_c0_meta_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_far_c0_meta.wgsl" } } },
      inputs: Array(11),
      outputs: Array(5),
    };
    this.far_c0_queue_config = {
      name: "src_far_c0_queue",
      format: "r32uint",
      width: 256,
      height: 256,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_c0_args_config = {
      name: "src_far_c0_args",
      size: 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.UNIFORM |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST,
    };
    this.far_c0_demand_config = {
      name: "src_far_c0_demand",
      size: 2048,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    };
    this.far_fallback_queue_config = {
      name: "rtgi_far_fallback_queue",
      format: "r32uint",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_fallback_args_config = {
      name: "rtgi_far_fallback_args",
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.INDIRECT,
    };
    this.far_c0_direct_pass = {
      shader_setup: far_receiver_anchor_shader,
      inputs: Array(16),
      outputs: Array(1),
    };
    this.far_probe_meta_config = {
      name: "src_far_probe_meta",
      format: "rgba32uint",
      width: 256,
      height: 88,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_probe_meta_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_far_probe_meta.wgsl" } } },
      inputs: Array(7),
      outputs: Array(1),
    };
    this.far_probe_complete_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_far_probe_complete.wgsl" } } },
      inputs: Array(13),
      outputs: Array(1),
    };
    this.far_probe_witness_config = {
      name: "src_far_probe_witnesses",
      format: "rgba32uint",
      width: 256 * 13,
      height: 88,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_probe_index_config = {
      name: "src_far_receiver_indices",
      format: "rgba32uint",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    };
    this.far_probe_index_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_far_receiver_indices.wgsl" } } },
      inputs: Array(11),
      outputs: Array(3),
    };
    this.far_coarse_config = { ...this.raw_config, name: "rtgi_far_coarse" };
    this.far_direct_config = { ...this.raw_config, name: "rtgi_far_direct" };
    this.far_coarse_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/rtgi_far_receiver.wgsl" } } },
      inputs: Array(19),
      outputs: Array(1),
    };
    this.far_resolve_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_far_reconstruct.wgsl" } } },
      inputs: Array(14),
      outputs: Array(3),
    };
    this.far_fallback_pass = {
      shader_setup: far_receiver_fallback_shader,
      inputs: Array(20),
      outputs: Array(1),
    };
    this.resolve_c0_pass = {
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_resolve_c0_atlas.wgsl" } } },
      inputs: Array(5),
      outputs: Array(1),
    };
    this.shade_pass = { shader_setup: shade_shader, inputs: Array(19), outputs: Array(1) };

    this.init_parent_passes = [0, 1, 2].map((level) => ({
      name: `rtgi_src_init_parent_${level}`,
      shader_setup: init_parent_shader,
      inputs: Array(9),
      outputs: Array(5),
      execute: (graph, frame_data) =>
        graph
          .get_physical_pass(frame_data.current_pass)
          .dispatch_indirect(
            graph.get_physical_buffer(this.counters[level]),
            THREAD_DISPATCH_OFFSET
          ),
    }));
    this.native_parent_counts = [0, 1, 2].map(() => ({
      shader_setup: {
        pipeline_shaders: { compute: { path: "gi/src_init_parent.wgsl", entry_point: "cs_count" } },
      },
      inputs: Array(10),
      outputs: Array(5),
    }));
    this.native_parent_publishes = [0, 1, 2].map(() => ({
      shader_setup: {
        pipeline_shaders: {
          compute: { path: "gi/src_init_parent.wgsl", entry_point: "cs_publish" },
        },
      },
      inputs: Array(10),
      outputs: Array(5),
    }));
    this.native_parent_plans = [0, 1, 2].map(() => ({
      shader_setup: { pipeline_shaders: { compute: { path: "gi/src_native_parent_budget.wgsl" } } },
      inputs: Array(3),
      outputs: Array(1),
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
      if (this.capacity_needs_reset) {
        graph.get_physical_buffer(this.frame.capacity).write_raw(new Uint32Array(12));
        this.capacity_needs_reset = false;
      }
      const ranges = graph.get_physical_buffer(this.frame.ray_ranges);
      const flag_offset = ranges.buffer.size - 4;
      encoder.clearBuffer(ranges.buffer, 0, this.stats_request ? flag_offset : ranges.buffer.size);
      if (this.stats_request) ranges.write_raw(STATS_ENABLED, flag_offset);
      encoder.clearBuffer(graph.get_physical_buffer(this.hashmaps).buffer);
      encoder.clearBuffer(graph.get_physical_buffer(this.frame.extra_c0_counts).buffer);
      for (let i = 0; i < 4; ++i) {
        graph.get_physical_buffer(this.counters[i]).write_raw(this.counter_init_data);
        graph.get_physical_buffer(this.stages[i]).write_raw(this.stage_data[i]);
      }
    };
    this.stats_request = null;
    this.capture_stats = (graph, _frame_data, encoder) => {
      const request = this.stats_request;
      const ranges = graph.get_physical_buffer(this.frame.ray_ranges).buffer;
      encoder.copyBufferToBuffer(ranges, ranges.size - 12, request.buffer, 0, 8);
      for (let i = 0; i < this.counters.length; i++) {
        const counter = graph.get_physical_buffer(this.counters[i]).buffer;
        encoder.copyBufferToBuffer(counter, 0, request.buffer, 8 + i * 4, 4);
      }
      this.stats_request = null;
      queueMicrotask(request.read);
    };
    this.reset();
  }

  /** Benchmark modes are mutually exclusive: never accumulate a temporal result twice. */
  set_accumulation(mode) {
    if (!["interval", "screen", "off"].includes(mode))
      throw new RangeError(`Invalid SRC accumulation: ${mode}`);
    if (mode === this.accumulation) return;
    this.accumulation = mode;
    this.final_gi_texture_indirect_diffuse = null;
  }

  /** Inspect raw probe data in GI_Diffuse, bypassing merge and temporal history. */
  set_cascade_debug(metric = "off", level = 0, next_shell = false) {
    const index = cascade_metrics.indexOf(metric);
    if (index < 0 || !Number.isInteger(level) || level < 0 || level > 3) {
      throw new RangeError(`Invalid RTGI cascade view: ${metric} C${level}`);
    }
    if (this.debug_level >= 0 && !index) this.final_gi_texture_indirect_diffuse = null;
    this.debug_level = index ? level : -1;
    this.stage_data[level][2] = index;
    this.stage_data[level][3] = next_shell ? 1 : 0;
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
    force_recreate = false,
    source_geometry = null
  ) {
    if (draw_count <= 0 || width <= 0 || height <= 0) {
      this.reset();
      return;
    }

    force_recreate ||= width !== this.output_config.width || height !== this.output_config.height;
    if (force_recreate) this.capacity_needs_reset = true;
    this.output_config.width = width;
    this.output_config.height = height;

    const frame = this.frame;
    this.raw_config.width = width;
    this.raw_config.height = height;
    this.raw_config.force = force_recreate;
    frame.output = graph.create_image(this.raw_config);
    this.output_config.force = force_recreate || this.final_gi_texture_indirect_diffuse == null;
    frame.history = graph.create_image(this.output_config);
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
    frame.source_geometry = source_geometry;
    frame.transforms = _transforms;

    const pixel_count = width * height;
    this.indices_config.force = force_recreate;
    this.indices_config.size = 2 * pixel_count;
    frame.ray_indices = graph.create_buffer(this.indices_config);
    frame.extra_c0_counts = graph.create_buffer(this.extra_c0_counts_config);
    frame.baseline_c0_counter = graph.create_buffer(this.baseline_c0_counter_config);
    frame.halo_counter = graph.create_buffer(this.halo_counter_config);
    frame.capacity = graph.create_buffer(this.capacity_config);
    frame.capacity_dispatches = this.capacity_dispatch_configs.map((config) =>
      graph.create_buffer(config)
    );
    frame.ray_ranges = graph.create_buffer(this.ranges_config);
    this.bind_interval_history(graph, pixel_count);
    this.add_emitter_influence(graph, frame);
    this.add_probe_init(graph, frame);
    this.radiance_cache.begin_frame(
      graph,
      width,
      height,
      pixel_count,
      emissive_lights,
      compact_transforms
    );
    graph.add_pass("rtgi_src_copy_capacity_mode", RenderPassFlags.GraphLocal, {}, (g, f, e) => {
      e.copyBufferToBuffer(
        g.get_physical_buffer(frame.baseline_c0_counter).buffer,
        4,
        g.get_physical_buffer(this.radiance_cache.params).buffer,
        32,
        4
      );
      e.copyBufferToBuffer(
        g.get_physical_buffer(frame.baseline_c0_counter).buffer,
        44,
        g.get_physical_buffer(this.radiance_cache.params).buffer,
        36,
        4
      );
    });
    frame.world_hashmaps = this.hashmaps;
    frame.world_anchors = graph.create_buffer(this.world_anchor_config);
    frame.world_dispatches = this.world_dispatch_configs.map((config) =>
      graph.create_buffer(config)
    );
    frame.world_packets = this.world_packet_configs.map((config) => graph.create_buffer(config));
    frame.native_counters = this.native_counter_configs.map((config) =>
      graph.create_buffer(config)
    );
    frame.world_parent_budgets = this.world_parent_budget_configs.map((config) =>
      graph.create_buffer(config)
    );
    this.add_world_anchor_dispatch(graph, frame, 0);
    this.add_native_parents(graph, frame);
    graph.add_pass("rtgi_src_save_native_counts", RenderPassFlags.GraphLocal, {}, (g, f, e) => {
      for (let l = 1; l < 4; l++)
        e.copyBufferToBuffer(
          g.get_physical_buffer(this.counters[l]).buffer,
          0,
          g.get_physical_buffer(frame.native_counters[l]).buffer,
          0,
          COUNTER_WORDS * 4
        );
    });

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

    this.add_deposit_merge_and_shade(graph, frame);
    if (this.stats_request) {
      graph.add_pass("rtgi_stats", RenderPassFlags.GraphLocal, {}, this.capture_stats);
    }

    const black = graph.create_image(this.black_config);
    this.final_gi_texture_direct = black;
    this.final_gi_texture_indirect_diffuse = this.debug_level >= 0 ? frame.output : frame.history;
    this.final_gi_texture_indirect_specular = black;
    this.debug_texture = null;
  }

  add_emitter_influence(graph, frame) {
    const buffer = graph.create_buffer(this.influence_buffer_config);
    frame.emitter_influence = graph.create_image(this.influence_texture_config);
    graph.add_pass(
      "rtgi_clear_emitter_influence",
      RenderPassFlags.GraphLocal,
      { outputs: [buffer] },
      (g, f, e) => e.clearBuffer(g.get_physical_buffer(buffer).buffer)
    );
    const pass = this.influence_pass;
    pass.inputs[0] = frame.emissive_lights;
    pass.inputs[1] = pass.outputs[0] = buffer;
    const count = Math.min(
      65536,
      Math.floor(
        (graph.get_resource_config(frame.emissive_lights).size - 4) / EMISSIVE_LIGHT_WORD_STRIDE
      )
    );
    graph.add_pass("rtgi_build_emitter_influence", RenderPassFlags.Compute, pass, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch(Math.ceil(count / 128), 1, 1)
    );
    graph.add_pass(
      "rtgi_copy_emitter_influence",
      RenderPassFlags.GraphLocal,
      { inputs: [buffer], outputs: [frame.emitter_influence] },
      (g, f, e) =>
        e.copyBufferToTexture(
          { buffer: g.get_physical_buffer(buffer).buffer, bytesPerRow: 1024 },
          { texture: g.get_physical_image(frame.emitter_influence).image },
          { width: 256, height: 32, depthOrArrayLayers: 1 }
        )
    );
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

    const begin = this.capacity_begin;
    begin.inputs = [frame.capacity, this.counters[0]];
    begin.outputs = [frame.capacity, this.counters[0]];
    graph.add_pass("rtgi_src_capacity_begin", RenderPassFlags.Compute, begin, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
    );
    for (let attempt = 0; attempt < 4; attempt++) {
      const run = this.capacity_runs[attempt];
      const init = run.init;
      init.inputs = [
        frame.depth,
        frame.normal,
        frame.motion,
        this.hashmaps,
        this.probes,
        this.counters[0],
        frame.ray_ranges,
        frame.ray_indices,
        frame.extra_c0_counts,
        frame.capacity,
        frame.emitter_influence,
      ];
      init.outputs = [
        this.hashmaps,
        this.probes,
        this.counters[0],
        frame.ray_ranges,
        frame.ray_indices,
        frame.extra_c0_counts,
      ];
      graph.add_pass(`rtgi_src_init_c0_${attempt}`, RenderPassFlags.Compute, init, (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(frame.capacity), 16)
      );
      const base = run.baseline;
      base.inputs = [
        frame.capacity,
        this.counters[0],
        frame.baseline_c0_counter,
        frame.capacity_dispatches[0],
      ];
      base.outputs = [frame.baseline_c0_counter, frame.capacity_dispatches[0]];
      graph.add_pass(
        `rtgi_src_snapshot_baseline_${attempt}`,
        RenderPassFlags.Compute,
        base,
        (g, f) => g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
      );
      for (const [pass, tag] of [
        [run.expand, "expand"],
        [run.expand_small, "expand_small"],
      ]) {
        pass.inputs = [
          this.hashmaps,
          this.probes,
          this.counters[0],
          frame.ray_ranges,
          frame.extra_c0_counts,
          frame.baseline_c0_counter,
          frame.capacity,
          frame.emitter_influence,
        ];
        pass.outputs = [this.hashmaps, this.probes, this.counters[0], frame.ray_ranges];
        graph.add_pass(`rtgi_src_${tag}_${attempt}`, RenderPassFlags.Compute, pass, (g, f) =>
          g
            .get_physical_pass(f.current_pass)
            .dispatch_indirect(g.get_physical_buffer(frame.capacity_dispatches[0]), 0)
        );
      }
      const snap = run.halo_snapshot;
      snap.inputs = [
        frame.capacity,
        this.counters[0],
        frame.halo_counter,
        frame.capacity_dispatches[1],
      ];
      snap.outputs = [frame.halo_counter, frame.capacity_dispatches[1]];
      graph.add_pass(`rtgi_src_snapshot_halo_${attempt}`, RenderPassFlags.Compute, snap, (g, f) =>
        g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
      );
      const halo = run.halo;
      halo.inputs = [
        this.hashmaps,
        this.probes,
        this.counters[0],
        frame.ray_ranges,
        frame.extra_c0_counts,
        frame.halo_counter,
        frame.capacity,
        frame.emitter_influence,
      ];
      halo.outputs = [this.hashmaps, this.probes, this.counters[0], frame.ray_ranges];
      graph.add_pass(`rtgi_src_world_halo_${attempt}`, RenderPassFlags.Compute, halo, (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(frame.capacity_dispatches[1]), 0)
      );
      if (attempt < 3) {
        const check = this.capacity_checks[attempt];
        check.inputs = [frame.capacity, this.counters[0], frame.halo_counter];
        check.outputs = [frame.capacity];
        graph.add_pass(
          `rtgi_src_capacity_check_${attempt}`,
          RenderPassFlags.Compute,
          check,
          (g, f) => g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
        );
        const clear = this.capacity_clears[attempt];
        clear.inputs = [
          frame.capacity,
          this.hashmaps,
          frame.ray_ranges,
          frame.extra_c0_counts,
          this.counters[0],
        ];
        clear.outputs = [this.hashmaps, frame.ray_ranges, frame.extra_c0_counts, this.counters[0]];
        graph.add_pass(
          `rtgi_src_capacity_clear_${attempt}`,
          RenderPassFlags.Compute,
          clear,
          (g, f) =>
            g
              .get_physical_pass(f.current_pass)
              .dispatch_indirect(g.get_physical_buffer(frame.capacity), 32)
        );
      }
    }
  }

  add_native_parents(graph, frame) {
    for (let level = 0; level < 3; ++level) {
      const pass = this.init_parent_passes[level];
      pass.inputs[0] = this.stages[level];
      pass.inputs[1] = pass.outputs[0] = this.hashmaps;
      pass.inputs[2] = pass.outputs[1] = this.probes;
      pass.inputs[3] = this.counters[level];
      pass.inputs[4] = pass.outputs[2] = this.counters[level + 1];
      pass.inputs[5] = pass.outputs[3] = frame.ray_ranges;
      pass.inputs[6] = pass.outputs[4] = frame.extra_c0_counts;
      pass.inputs[7] = frame.world_anchors;
      pass.inputs[8] = frame.capacity;
      const budget = frame.world_parent_budgets[level];
      pass.inputs[9] = budget;
      graph.add_pass(
        `rtgi_native_clear_budget_${level}`,
        RenderPassFlags.GraphLocal,
        { outputs: [budget] },
        (g, f, e) => e.clearBuffer(g.get_physical_buffer(budget).buffer)
      );
      graph.add_pass(pass.name, RenderPassFlags.Compute, pass, pass.execute);
      const count = this.native_parent_counts[level];
      count.inputs = [...pass.inputs];
      count.outputs = [
        this.hashmaps,
        this.probes,
        this.counters[level + 1],
        frame.ray_ranges,
        budget,
      ];
      graph.add_pass(`rtgi_native_count_${level}`, RenderPassFlags.Compute, count, pass.execute);
      const plan = this.native_parent_plans[level];
      plan.inputs = [this.stages[level], frame.capacity, budget];
      plan.outputs[0] = budget;
      graph.add_pass(`rtgi_native_plan_${level}`, RenderPassFlags.Compute, plan, (g, f) =>
        g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
      );
      const publish = this.native_parent_publishes[level];
      publish.inputs = [...count.inputs];
      publish.outputs = [...count.outputs];
      graph.add_pass(
        `rtgi_native_publish_${level}`,
        RenderPassFlags.Compute,
        publish,
        pass.execute
      );
    }
  }

  add_world_anchor_dispatch(graph, frame, l) {
    const packets = frame.world_packets[l];
    graph.add_pass(
      `rtgi_world_clear_packets_${l}`,
      RenderPassFlags.GraphLocal,
      { outputs: [packets] },
      (g, f, e) => e.clearBuffer(g.get_physical_buffer(packets).buffer, 0, 4)
    );
    const pass = this.world_anchor_passes[l];
    const a = pass.inputs;
    a[0] = this.probes;
    a[1] = this.counters[l];
    a[2] = pass.outputs[0] = frame.world_anchors;
    a[3] = frame.tlas_bounds;
    a[4] = frame.tlas_info;
    a[5] = frame.blas_nodes;
    a[6] = frame.blas_directory;
    a[7] = frame.compact_transforms;
    a[8] = frame.index_buffer;
    a[9] = this.radiance_cache.entity_index_lookup;
    a[10] = this.stages[l];
    a[11] = frame.capacity;
    a[12] = frame.emitter_influence;
    graph.add_pass(`rtgi_world_anchors_${l}`, RenderPassFlags.Compute, pass, (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(this.counters[l]), THREAD_DISPATCH_OFFSET)
    );
    const pack = this.world_pack_passes[l];
    pack.inputs = [
      this.counters[l],
      this.stages[l],
      frame.world_anchors,
      packets,
      this.probes,
      this.hashmaps,
      frame.capacity,
      frame.emitter_influence,
    ];
    pack.outputs[0] = packets;
    pack.outputs[1] = frame.world_anchors;
    graph.add_pass(`rtgi_world_pack_${l}`, RenderPassFlags.Compute, pack, (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(this.counters[l]), THREAD_DISPATCH_OFFSET)
    );
    const dispatch = this.world_dispatch_passes[l];
    dispatch.inputs = [packets, this.stages[l], frame.world_dispatches[l], frame.capacity];
    dispatch.outputs[0] = frame.world_dispatches[l];
    graph.add_pass(`rtgi_world_dispatch_${l}`, RenderPassFlags.Compute, dispatch, (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch(Math.ceil(this.world_batches[l].length / 8), 1, 1)
    );
  }

  add_world_parents(graph, frame, l) {
    const budget = frame.world_parent_budgets[l];
    graph.add_pass(`rtgi_world_clear_halo_budget_${l}`, RenderPassFlags.GraphLocal, {}, (g, f, e) =>
      e.clearBuffer(g.get_physical_buffer(budget).buffer)
    );
    const add = (pass, tag) => {
      pass.inputs = [
        this.stages[l],
        this.hashmaps,
        this.probes,
        frame.world_packets[l],
        this.counters[l + 1],
        frame.ray_ranges,
        frame.world_anchors,
        this.cascades[l],
        budget,
      ];
      pass.outputs = [this.hashmaps, this.probes, this.counters[l + 1], frame.ray_ranges, budget];
      graph.add_pass(`rtgi_world_parent_${l}_${tag}`, RenderPassFlags.Compute, pass, (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(
            g.get_physical_buffer(frame.world_dispatches[l]),
            this.world_batches[l].length * 48
          )
      );
    };
    add(this.world_parent_passes[l], "primary");
    add(this.world_parent_halo_passes[l], "halo_count");
    const plan = this.world_parent_budget_passes[l];
    plan.inputs = [this.stages[l], this.counters[l + 1], budget];
    plan.outputs[0] = budget;
    graph.add_pass(`rtgi_world_halo_budget_${l}`, RenderPassFlags.Compute, plan, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
    );
    add(this.world_parent_publish_passes[l], "halo_publish");
    const clear = this.clear_new_passes[l + 1];
    clear.inputs = [
      this.stages[l + 1],
      this.counters[l + 1],
      this.cascades[l + 1],
      frame.native_counters[l + 1],
    ];
    clear.outputs[0] = this.cascades[l + 1];
    graph.add_pass(`rtgi_world_clear_new_${l + 1}`, RenderPassFlags.Compute, clear, (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(this.counters[l + 1]), PROBE_DISPATCH_OFFSET)
    );
    this.add_world_anchor_dispatch(graph, frame, l + 1);
  }

  add_deposit_merge_and_shade(graph, frame) {
    // The allocation passes publish dense probe ranges. Clear only those
    // ranges before replay/deposit; inactive capacity is unreachable.
    for (let level = 0; level < 4; level++) {
      const clear = this.clear_cascade_passes[level];
      clear.inputs[0] = this.stages[level];
      clear.inputs[1] = this.counters[level];
      clear.inputs[2] = clear.outputs[0] = this.cascades[level];
      graph.add_pass(clear.name, RenderPassFlags.Compute, clear, clear.execute);
    }
    for (let age = 0; age < this.interval_count; age++) {
      const replay = this.replay_passes[age];
      replay.inputs[0] = frame.depth;
      replay.inputs[1] = this.hashmaps;
      replay.inputs[2] = this.probes;
      for (let i = 0; i < 4; i++) replay.inputs[i + 3] = replay.outputs[i] = this.cascades[i];
      replay.inputs[7] = this.intervals[age];
      graph.add_pass(replay.name, RenderPassFlags.Compute, replay, this.dispatch_screen);
    }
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
    dep[11] = frame.history;
    dep[13] = frame.baseline_c0_counter;
    dep[14] = frame.emitter_influence;
    dep[10] = this.deposit_pass.outputs[4] = frame.ray_indices;
    graph.add_pass(
      "rtgi_src_deposit",
      RenderPassFlags.Compute,
      this.deposit_pass,
      this.dispatch_screen
    );

    // Capture deposits before temporal reuse and in-place cascade merges.
    if (CVarSystem.get(EngineCVars.Renderer.DebugDraw) === DebugDrawType.RTGI_Probes) {
      this.add_probe_markers(graph, frame);
    }

    if (this.accumulation === "interval" && this.debug_level < 0) {
      this.interval_count = Math.min(3, this.interval_count + 1);
      this.interval_index = (this.interval_index + 1) % 3;
      graph.add_pass("rtgi_src_save_keys", RenderPassFlags.GraphLocal, {}, this.copy_interval_keys);
    }

    if (this.debug_level >= 0) {
      const inputs = this.debug_pass.inputs;
      inputs[0] = this.stages[this.debug_level];
      inputs[1] = frame.depth;
      inputs[2] = frame.normal;
      inputs[3] = frame.motion;
      inputs[4] = this.hashmaps;
      inputs[5] = this.probes;
      inputs[6] = this.cascades[this.debug_level];
      inputs[7] = this.debug_pass.outputs[0] = frame.output;
      inputs[8] = frame.capacity;
      inputs[9] = frame.emitter_influence;
      graph.add_pass(
        cascade_debug_names[this.debug_level],
        RenderPassFlags.Compute,
        this.debug_pass,
        this.dispatch_screen
      );
      return;
    }

    frame.far_probe_witnesses = graph.create_image(this.far_probe_witness_config);
    graph.add_pass(
      "src_far_clear_witnesses",
      RenderPassFlags.Compute,
      {
        shader_setup: { pipeline_shaders: { compute: { path: "gi/src_far_witness_clear.wgsl" } } },
        inputs: [frame.far_probe_witnesses, this.radiance_cache.ray_work],
        outputs: [frame.far_probe_witnesses],
      },
      (g, f) => g.get_physical_pass(f.current_pass).dispatch(32, 11, 1)
    );
    frame.world_requests = graph.create_buffer(this.world_request_config);
    graph.add_pass("rtgi_world_clear_requests", RenderPassFlags.GraphLocal, {}, (g, f, e) =>
      e.clearBuffer(g.get_physical_buffer(frame.world_requests).buffer)
    );
    for (let l = 0; l < 4; l++) {
      for (let j = 0; j < this.world_batches[l].length; j++)
        this.world_batches[l][j].add_passes(
          graph,
          this.radiance_cache,
          frame,
          this.probes,
          frame.world_packets[l],
          frame.world_anchors,
          this.cascades[l],
          this.stages[l],
          frame.world_requests,
          frame.world_dispatches[l],
          j
        );
      if (l < 3) {
        this.add_world_parents(graph, frame, l);
        const req = this.world_request_passes[l];
        req.inputs = [
          this.stages[l],
          this.counters[l],
          this.probes,
          this.hashmaps,
          this.cascades[l],
          frame.world_requests,
          frame.world_packets[l + 1],
        ];
        req.outputs[0] = frame.world_requests;
        graph.add_pass(`rtgi_world_requests_${l}`, RenderPassFlags.Compute, req, (g, f) =>
          g
            .get_physical_pass(f.current_pass)
            .dispatch_indirect(g.get_physical_buffer(this.counters[l]), PROBE_DISPATCH_OFFSET)
        );
      }
    }
    const publish_args = graph.create_buffer(this.world_publish_config);
    const publish_dispatch = this.world_publish_dispatch;
    publish_dispatch.inputs = [...frame.world_packets, publish_args];
    publish_dispatch.outputs[0] = publish_args;
    graph.add_pass("rtgi_world_publish_args", RenderPassFlags.Compute, publish_dispatch, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
    );
    graph.add_pass(
      "rtgi_world_publish_cache",
      RenderPassFlags.Compute,
      this.radiance_cache.publish_pass,
      (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(publish_args), 0)
    );
    for (let i = 0; i < this.merge_passes.length; ++i) {
      const pass = this.merge_passes[i];
      const level = pass.level;
      pass.inputs[0] = this.stages[level];
      pass.inputs[1] = this.hashmaps;
      pass.inputs[2] = this.probes;
      pass.inputs[3] = this.counters[level];
      pass.inputs[4] = this.cascades[(level + 1) % 4];
      pass.inputs[5] = pass.outputs[0] = this.cascades[level];
      graph.add_pass(pass.name, RenderPassFlags.Compute, pass, pass.execute);
    }

    const merge_c0 = this.merge_c0_pass.inputs;
    merge_c0[0] = this.hashmaps;
    merge_c0[1] = this.probes;
    merge_c0[2] = this.counters[0];
    merge_c0[3] = this.cascades[1];
    merge_c0[4] = this.merge_c0_pass.outputs[0] = this.cascades[0];
    graph.add_pass(
      "rtgi_src_merge_c0",
      RenderPassFlags.Compute,
      this.merge_c0_pass,
      this.dispatch_merge_c0
    );

    this.far_coarse_config.width = Math.ceil(this.raw_config.width / 4);
    this.far_coarse_config.height = Math.ceil(this.raw_config.height / 4);
    this.far_coarse_config.force = this.raw_config.force;
    this.far_direct_config.width = this.raw_config.width;
    this.far_direct_config.height = this.raw_config.height;
    this.far_direct_config.force = this.raw_config.force;
    this.far_pair_pass.inputs = [this.radiance_cache.ray_work, frame.emissive_lights];
    this.far_pair_pass.outputs[0] = this.radiance_cache.ray_work;
    graph.add_pass("rtgi_far_pair", RenderPassFlags.Compute, this.far_pair_pass, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch(2, 1, 1)
    );
    const coarse = graph.create_image(this.far_coarse_config);
    const direct = graph.create_image(this.far_direct_config);
    const common = [
      this.radiance_cache.params,
      this.radiance_cache.ray_work,
      frame.tlas_bounds,
      frame.tlas_info,
      frame.blas_nodes,
      frame.blas_directory,
      frame.compact_transforms,
      frame.index_buffer,
      this.radiance_cache.entity_index_lookup,
      frame.emissive_lights,
      frame.depth,
      frame.normal,
      frame.motion,
      frame.albedo,
    ];
    const visibility_args = graph.create_buffer(this.far_visibility_dispatch_config);
    this.far_fallback_queue_config.width = this.raw_config.width;
    this.far_fallback_queue_config.height = this.raw_config.height;
    this.far_fallback_queue_config.force = this.raw_config.force;
    const fallback_queue = graph.create_image(this.far_fallback_queue_config);
    const fallback_args = graph.create_buffer(this.far_fallback_args_config);
    const c0_demand = graph.create_buffer(this.far_c0_demand_config);
    const c0_args = graph.create_buffer(this.far_c0_args_config);
    graph.add_pass("src_far_clear_demand", RenderPassFlags.GraphLocal, {}, (g, f, e) => {
      e.clearBuffer(g.get_physical_buffer(c0_demand).buffer);
      e.clearBuffer(g.get_physical_buffer(c0_args).buffer);
    });
    this.source_chart_config.force = frame.force_recreate;
    frame.source_charts = graph.create_buffer(this.source_chart_config);
    const visibility = this.far_visibility_dispatch_pass;
    visibility.inputs[0] = this.radiance_cache.params;
    visibility.inputs[1] = visibility.outputs[2] = this.radiance_cache.ray_work;
    visibility.inputs[2] = visibility.outputs[0] = visibility_args;
    visibility.inputs[3] = visibility.outputs[1] = fallback_args;
    visibility.inputs[4] = this.counters[0];
    visibility.inputs[5] = visibility.outputs[3] = frame.source_charts;
    graph.add_pass(
      "rtgi_far_visibility_dispatch",
      RenderPassFlags.Compute,
      this.far_visibility_dispatch_pass,
      (g, f) => g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
    );
    this.far_probe_index_config.width = this.far_coarse_config.width * 3;
    this.far_probe_index_config.height = this.far_coarse_config.height;
    this.far_probe_index_config.force = this.raw_config.force;
    const probe_witnesses = frame.far_probe_witnesses;
    const probe_meta = graph.create_image(this.far_probe_meta_config);
    this.far_probe_meta_pass.inputs = [
      this.probes,
      this.counters[1],
      this.counters[2],
      this.counters[3],
      frame.world_anchors,
      probe_meta,
      visibility_args,
    ];
    this.far_probe_meta_pass.outputs[0] = probe_meta;
    graph.add_pass(
      "src_far_probe_meta",
      RenderPassFlags.Compute,
      this.far_probe_meta_pass,
      (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(visibility_args), 24)
    );
    this.far_probe_complete_pass.inputs = [
      ...common.slice(0, 10),
      probe_meta,
      probe_witnesses,
      visibility_args,
    ];
    this.far_probe_complete_pass.outputs[0] = probe_witnesses;
    graph.add_pass(
      "src_far_probe_complete",
      RenderPassFlags.Compute,
      this.far_probe_complete_pass,
      (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(visibility_args), 24)
    );
    const probe_indices = graph.create_image(this.far_probe_index_config);
    frame.far_probe_indices = probe_indices;
    this.far_c0_indices_config.width = this.far_coarse_config.width * 2;
    this.far_c0_indices_config.height = this.far_coarse_config.height;
    this.far_c0_indices_config.force = this.raw_config.force;
    const c0_meta = graph.create_image(this.far_c0_meta_config);
    const c0_parents = graph.create_image(this.far_c0_parent_config);
    const c0_direct = graph.create_image(this.far_c0_direct_config);
    const c0_queue = graph.create_image(this.far_c0_queue_config);
    const c0_indices = graph.create_image(this.far_c0_indices_config);
    this.far_probe_index_pass.inputs = [
      frame.depth,
      frame.normal,
      frame.motion,
      this.hashmaps,
      this.probes,
      this.radiance_cache.params,
      frame.emitter_influence,
      probe_indices,
      c0_indices,
      c0_demand,
      visibility_args,
    ];
    this.far_probe_index_pass.outputs = [probe_indices, c0_indices, c0_demand];
    graph.add_pass(
      "src_far_receiver_indices",
      RenderPassFlags.Compute,
      this.far_probe_index_pass,
      (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(visibility_args), 0)
    );
    this.far_c0_meta_pass.inputs = [
      this.probes,
      this.hashmaps,
      this.counters[0],
      c0_meta,
      c0_parents,
      c0_demand,
      frame.world_anchors,
      c0_direct,
      c0_queue,
      c0_args,
      visibility_args,
    ];
    this.far_c0_meta_pass.outputs = [c0_meta, c0_parents, c0_direct, c0_queue, c0_args];
    graph.add_pass("src_far_c0_meta", RenderPassFlags.Compute, this.far_c0_meta_pass, (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(visibility_args), 36)
    );
    this.far_c0_direct_pass.inputs = [
      ...common.slice(0, 10),
      c0_meta,
      c0_parents,
      probe_witnesses,
      c0_direct,
      c0_queue,
      c0_args,
    ];
    this.far_c0_direct_pass.outputs[0] = c0_direct;
    graph.add_pass("src_far_c0_direct", RenderPassFlags.Compute, this.far_c0_direct_pass, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch_indirect(g.get_physical_buffer(c0_args), 4)
    );
    this.far_coarse_pass.inputs = [
      ...common,
      coarse,
      probe_indices,
      probe_witnesses,
      c0_indices,
      c0_direct,
      visibility_args,
    ];
    this.far_coarse_pass.outputs[0] = coarse;
    graph.add_pass(
      "rtgi_far_coarse_visibility",
      RenderPassFlags.Compute,
      this.far_coarse_pass,
      (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(visibility_args), 48)
    );
    this.far_resolve_pass.inputs = [
      this.radiance_cache.params,
      frame.depth,
      frame.normal,
      frame.motion,
      frame.albedo,
      coarse,
      direct,
      fallback_queue,
      fallback_args,
      this.hashmaps,
      this.probes,
      c0_direct,
      frame.emitter_influence,
      visibility_args,
    ];
    this.far_resolve_pass.outputs = [direct, fallback_queue, fallback_args];
    graph.add_pass(
      "rtgi_far_receiver_resolve",
      RenderPassFlags.Compute,
      this.far_resolve_pass,
      (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(visibility_args), 12)
    );
    this.far_fallback_pass.inputs = [
      ...common,
      fallback_queue,
      fallback_args,
      direct,
      probe_indices,
      probe_witnesses,
    ];
    this.far_fallback_pass.outputs[0] = direct;
    graph.add_pass(
      "rtgi_far_receiver_fallback",
      RenderPassFlags.Compute,
      this.far_fallback_pass,
      (g, f) =>
        g
          .get_physical_pass(f.current_pass)
          .dispatch_indirect(g.get_physical_buffer(fallback_args), 4)
    );
    this.add_native_source_field(graph, frame, common, visibility_args);
    const resolve_c0 = this.resolve_c0_pass.inputs;
    resolve_c0[0] = this.hashmaps;
    resolve_c0[1] = this.probes;
    resolve_c0[2] = this.counters[0];
    resolve_c0[3] = this.cascades[0];
    resolve_c0[4] = this.resolve_c0_pass.outputs[0] = this.atlas;
    graph.add_pass(
      "rtgi_src_resolve_c0_atlas",
      RenderPassFlags.Compute,
      this.resolve_c0_pass,
      this.dispatch_merge_c0
    );

    const shade = this.shade_pass.inputs;
    shade[0] = frame.depth;
    shade[1] = frame.normal;
    shade[2] = frame.motion;
    shade[3] = this.hashmaps;
    shade[4] = this.probes;
    shade[5] = this.atlas;
    const screen = this.accumulation === "screen";
    this.shade_pass.bind_group_cache_key = screen ? "rtgi_src_shade_screen" : "rtgi_src_shade";
    shade[6] = this.shade_pass.outputs[0] = screen ? frame.output : frame.history;
    shade[7] = frame.ray_indices;
    shade[8] = this.radiance_cache.params;
    shade[9] = this.radiance_cache.cells;
    shade[10] = frame.emitter_influence;
    shade[11] = direct;
    shade[12] = this.radiance_cache.ray_work;
    shade[13] = frame.emissive_lights;
    shade[14] = frame.source_anchors;
    shade[15] = frame.source_field;
    shade[16] = frame.source_receiver_geometry;
    shade[17] = frame.source_charts;
    shade[18] = frame.albedo;
    graph.add_pass(
      "rtgi_src_shade",
      RenderPassFlags.Compute,
      this.shade_pass,
      this.dispatch_screen
    );
    this.radiance_cache.add_seed_pass(graph, frame, screen ? frame.output : frame.history);
    if (screen) this.add_resolve_passes(graph, frame);
    // Do not mutate the current receiver policy until every consumer has used it.
    const pressure = this.capacity_upper_pressure;
    pressure.inputs = [frame.capacity, this.counters[1], this.counters[2], this.counters[3]];
    pressure.outputs[0] = frame.capacity;
    graph.add_pass("rtgi_src_capacity_upper_pressure", RenderPassFlags.Compute, pressure, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch(1, 1, 1)
    );
  }

  add_native_source_field(graph, frame, common, args) {
    const geometry = frame.source_geometry;
    const representatives = frame.source_charts;
    this.source_receiver_config.width = this.raw_config.width;
    this.source_receiver_config.height = this.raw_config.height;
    this.source_receiver_config.force =
      this.source_anchor_config.force =
      this.source_field_config.force =
        frame.force_recreate;
    const receiver_geometry = graph.create_image(this.source_receiver_config);
    const anchors = graph.create_image(this.source_anchor_config);
    const field = graph.create_image(this.source_field_config);
    frame.source_receiver_geometry = receiver_geometry;
    frame.source_field = field;
    frame.source_anchors = anchors;
    frame.source_hashmaps = this.hashmaps;
    frame.source_probes = this.probes;

    const clear = this.source_clear_pass;
    clear.inputs[0] = this.counters[0];
    clear.inputs[1] = clear.outputs[0] = representatives;
    graph.add_pass("src_source_clear_charts", RenderPassFlags.Compute, clear, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch_indirect(g.get_physical_buffer(args), 72)
    );
    const rep = this.source_representative_pass;
    rep.inputs[0] = frame.depth;
    rep.inputs[1] = frame.normal;
    rep.inputs[2] = frame.motion;
    rep.inputs[3] = this.hashmaps;
    rep.inputs[4] = this.probes;
    rep.inputs[5] = this.radiance_cache.params;
    rep.inputs[6] = frame.emitter_influence;
    rep.inputs[7] = rep.outputs[0] = representatives;
    rep.inputs[8] = geometry.visibility_entity_image;
    rep.inputs[9] = geometry.visibility_surface_image;
    rep.inputs[10] = frame.transforms;
    rep.inputs[11] = geometry.meshlet_buffer;
    rep.inputs[12] = geometry.meshlet_vertex_buffer;
    rep.inputs[13] = geometry.meshlet_triangle_buffer;
    rep.inputs[14] = rep.outputs[1] = receiver_geometry;
    graph.add_pass("src_source_representative", RenderPassFlags.Compute, rep, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch_indirect(g.get_physical_buffer(args), 60)
    );
    const anchor = this.source_anchor_pass;
    anchor.inputs[0] = this.probes;
    anchor.inputs[1] = frame.world_anchors;
    anchor.inputs[2] = anchor.outputs[1] = representatives;
    anchor.inputs[3] = this.counters[0];
    anchor.inputs[4] = frame.depth;
    anchor.inputs[5] = frame.normal;
    anchor.inputs[6] = frame.motion;
    anchor.inputs[7] = frame.albedo;
    anchor.inputs[8] = geometry.visibility_entity_image;
    anchor.inputs[9] = geometry.visibility_surface_image;
    anchor.inputs[10] = frame.transforms;
    anchor.inputs[11] = geometry.meshlet_buffer;
    anchor.inputs[12] = geometry.meshlet_vertex_buffer;
    anchor.inputs[13] = geometry.meshlet_triangle_buffer;
    anchor.inputs[14] = anchor.outputs[0] = anchors;
    graph.add_pass("src_source_anchor", RenderPassFlags.Compute, anchor, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch_indirect(g.get_physical_buffer(args), 72)
    );
    const trace = this.source_trace_pass;
    for (let i = 0; i < 10; i++) trace.inputs[i] = common[i];
    trace.inputs[10] = anchors;
    trace.inputs[11] = trace.outputs[0] = field;
    graph.add_pass("src_source_trace", RenderPassFlags.Compute, trace, (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch_indirect(g.get_physical_buffer(representatives), PROBE_DISPATCH_OFFSET)
    );
  }

  /** Legacy screen-space control for comparison against world-space replay. */
  add_resolve_passes(graph, frame) {
    const previous = this.history_configs[this.history_index];
    this.history_index ^= 1;
    const next = this.history_configs[this.history_index];
    previous.size = next.size = this.raw_config.width * this.raw_config.height * 3;
    previous.force = next.force = this.output_config.force;
    this.resolve_pass.bind_group_cache_key = previous.name;
    const resolve = this.resolve_pass.inputs;
    resolve[0] = frame.depth;
    resolve[1] = frame.normal;
    resolve[2] = frame.motion;
    resolve[3] = frame.output;
    resolve[4] = frame.prev_depth;
    resolve[5] = frame.prev_normal;
    resolve[6] = graph.create_buffer(previous);
    resolve[7] = this.resolve_pass.outputs[0] = graph.create_buffer(next);
    resolve[8] = this.resolve_pass.outputs[1] = frame.history;
    graph.add_pass(
      "rtgi_src_resolve",
      RenderPassFlags.Compute,
      this.resolve_pass,
      this.dispatch_screen
    );
  }

  /** Rotate the oldest raw observation out only after replaying all three ages. */
  bind_interval_history(graph, pixel_count) {
    const enabled = this.accumulation === "interval" && this.debug_level < 0;
    if (this.output_config.force || !enabled) {
      this.interval_index = 0;
      this.interval_count = 0;
    }
    const pass = this.deposit_pass;
    pass.bind_group_cache_key = this.interval_configs[this.interval_index].name;
    for (let age = 0; age < (enabled ? 3 : 1); ++age) {
      const config = this.interval_configs[age];
      config.size = INTERVAL_KEY_WORDS + pixel_count * 3;
      config.force = this.output_config.force;
      this.intervals[age] = graph.create_buffer(config);
    }
    pass.outputs[5] = pass.inputs[12] = this.intervals[this.interval_index];
  }

  add_probe_markers(graph, frame) {
    if (!this.probe_overlay) {
      const pass = (path) => ({
        shader_setup: { pipeline_shaders: { compute: { path } } },
        inputs: [],
        outputs: [],
      });
      this.probe_overlay = {
        clear: pass("gi/svlm_probe_debug_depth_clear.wgsl"),
        splat: pass("gi/src_probe_splat.wgsl"),
        resolve: pass("gi/svlm_probe_debug_resolve.wgsl"),
        params: { ...this.stage_configs[0], name: "rtgi_probe_params" },
        data: new Uint32Array(4),
        depth: { name: "rtgi_probe_depth", usage: GPUBufferUsage.STORAGE },
        output: { ...this.raw_config, name: "rtgi_probe_debug" },
        dispatch: (g, f) => {
          const { uniform, data } = this.probe_overlay;
          g.get_physical_buffer(uniform).write_raw(data);
          g.get_physical_pass(f.current_pass).dispatch(Math.ceil(PROBE_LIMITS[data[0]] / 64), 1, 1);
        },
      };
    }
    const overlay = this.probe_overlay;
    const { width, height } = this.output_config;
    overlay.depth.size = width * height;
    overlay.depth.force = overlay.output.force = frame.force_recreate;
    overlay.output.width = width;
    overlay.output.height = height;
    const depth = graph.create_buffer(overlay.depth);
    const level = Math.min(
      3,
      Math.max(0, CVarSystem.get(EngineCVars.Renderer.DebugTextureLevel, 0))
    );
    overlay.data[0] = level;
    overlay.data[1] = CASCADE_DIRS[level];
    overlay.data[2] = CVarSystem.get(EngineCVars.Renderer.DebugRTGILod, -1) + 1;
    overlay.uniform = graph.create_buffer(overlay.params);
    const { clear, splat } = overlay;
    clear.inputs[0] = clear.outputs[0] = depth;
    clear.inputs[1] = frame.depth;
    graph.add_pass("rtgi_probe_clear", RenderPassFlags.Compute, clear, this.dispatch_screen);
    splat.inputs[0] = overlay.uniform;
    splat.inputs[1] = this.probes;
    splat.inputs[2] = this.counters[level];
    splat.inputs[3] = this.cascades[level];
    splat.inputs[4] = frame.depth;
    splat.inputs[5] = splat.outputs[0] = depth;
    graph.add_pass("rtgi_probe_splat", RenderPassFlags.Compute, splat, overlay.dispatch);
  }

  add_debug_passes(graph, _width, _height, _normal, _depth, scene_color, debug_view) {
    if (
      debug_view === DebugDrawType.RTGI_Probes &&
      this.final_gi_texture_indirect_diffuse != null &&
      this.probe_overlay
    ) {
      const { resolve, output, splat } = this.probe_overlay;
      resolve.inputs[0] = scene_color;
      resolve.inputs[1] = splat.outputs[0];
      this.debug_texture = resolve.inputs[2] = resolve.outputs[0] = graph.create_image(output);
      graph.add_pass("rtgi_probe_resolve", RenderPassFlags.Compute, resolve, this.dispatch_screen);
      return this.debug_texture;
    }
    this.debug_texture =
      debug_view === DebugDrawType.GI_SurfaceCache && this.final_gi_texture_indirect_diffuse != null
        ? this.radiance_cache.add_debug_passes(graph, this.frame, scene_color)
        : null;
    return this.debug_texture;
  }

  /** One frame only. The graph submits synchronously before the readback microtask. */
  request_stats(request) {
    this.stats_request = request;
    return PROBE_LIMITS;
  }

  reset() {
    this.capacity_needs_reset = true;
    this.stats_request = null;
    if (this.final_gi_texture_indirect_diffuse != null) {
      this.radiance_cache.invalidate();
    }
    this.final_gi_texture_direct = null;
    this.final_gi_texture_indirect_diffuse = null;
    this.final_gi_texture_indirect_specular = null;
    this.debug_texture = null;
  }
}
