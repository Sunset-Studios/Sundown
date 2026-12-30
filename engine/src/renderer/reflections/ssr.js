import { Renderer } from "../renderer.js";
import { RenderPassFlags } from "../renderer_types.js";
import {
  RayTraceBatch,
  RTGI_PIXEL_BATCH_SIZE,
} from "../global_illumination/radiance_caches/surface_cache.js";

const ssr_raycast_shader_setup = {
  pipeline_shaders: {
    compute: { path: "reflections/ssr.wgsl" },
  },
};

const ssr_resolve_shader_setup = {
  pipeline_shaders: {
    compute: { path: "reflections/ssr_resolve.wgsl" },
  },
};

const ptgi_ssr_resolve_shader_setup = {
  pipeline_shaders: {
    compute: { path: "reflections/ssr_resolve.wgsl", defines: { PTGI_REFLECTION_SOURCE: true } },
  },
};
const ssr_temporal_shader_setup = {
  pipeline_shaders: {
    compute: { path: "reflections/ssr_temporal.wgsl" },
  },
};

const ssr_depth_base_shader_setup = {
  pipeline_shaders: {
    compute: { path: "reflections/ssr_depth_mip.wgsl", defines: { SSR_DEPTH_BASE: true } },
  },
};
const ssr_depth_mip_shader_setup = {
  pipeline_shaders: {
    compute: { path: "reflections/ssr_depth_mip.wgsl" },
  },
};
const ssr_nearest_depth_config = {
  name: "ssr_nearest_depth",
  format: "r32float",
  width: 0,
  height: 0,
  mip_levels: 1,
  b_one_view_per_mip: true,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  force: false,
};

const ssr_output_image_config = {
  name: "ssr_output",
  format: "rgba16float",
  width: 0,
  height: 0,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  force: false,
};

const ssr_raycast_image_config = {
  name: "ssr_raycast",
  format: "rgba16float",
  width: 0,
  height: 0,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  force: false,
};

const ssr_resolve_image_config = {
  name: "ssr_resolve",
  format: "rgba16float",
  width: 0,
  height: 0,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  force: false,
};

const ssr_emissive_image_config = {
  name: "ssr_emissive",
  format: "rgba16float",
  width: 0,
  height: 0,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  force: false,
};
const ssr_source_field_shader = {
  pipeline_shaders: { compute: { path: "reflections/rtgi_reflection_source_field.wgsl" } },
};
const ptgi_emissive_samples_config = {
  ...ssr_emissive_image_config,
  name: "ptgi_reflection_samples",
};
const ptgi_emissive_coarse_config = {
  ...ssr_emissive_image_config,
  name: "ptgi_reflection_visibility",
  format: "rgba32uint",
};
const ptgi_emissive_coarse_shader = {
  pipeline_shaders: {
    compute: {
      path: "reflections/rtgi_reflection_emissive.wgsl",
      defines: { REFLECTION_EMISSIVE_COARSE: true },
    },
  },
};
const ptgi_emissive_shader = {
  pipeline_shaders: { compute: { path: "reflections/rtgi_reflection_emissive.wgsl" } },
};
const ssr_temporal_image_config = {
  name: "ssr_temporal",
  format: "rgba16float",
  width: 0,
  height: 0,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  force: false,
};

const hybrid_shader = {
  pipeline_shaders: {
    compute: { path: "reflections/ssr.wgsl", defines: { BVH_REFLECTIONS: true } },
  },
};

const compact_reflection_trace_shader = {
  pipeline_shaders: {
    compute: { path: "gi/rtgi_trace.wgsl", defines: { RTGI_REFLECTION_COMPACT: true } },
  },
};
const reflection_shade_shader = {
  pipeline_shaders: { compute: { path: "reflections/rtgi_reflection_shade.wgsl" } },
};
const empty_reflection_dispatch = new Uint32Array([0, 0, 1, 1]);

/** Reuse the wavefront after RTGI has consumed its receiver samples. */
class ReflectionBatch extends RayTraceBatch {
  constructor(index, start) {
    super(`reflection_${index}`, start, false, true);
    this.prepare_name = `reflection_${index}_ssr`;
    this.prepare_pass = { shader_setup: hybrid_shader, inputs: Array(10), outputs: Array(3) };
    this.dispatch_config = {
      name: `reflection_${index}_dispatch`,
      size: 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.UNIFORM |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST,
    };
    this.trace_pass.shader_setup = compact_reflection_trace_shader;
    this.shade_pass = {
      shader_setup: reflection_shade_shader,
      inputs: Array(23),
      outputs: Array(1),
    };
    this.trace_pass.inputs = Array(12);
    this.execute_prepare = (graph, frame_data) => {
      graph.get_physical_buffer(this.dispatch_args).write_raw(empty_reflection_dispatch);
      this.execute(graph, frame_data);
    };
    this.execute_trace = (graph, frame_data) =>
      graph
        .get_physical_pass(frame_data.current_pass)
        .dispatch_indirect(graph.get_physical_buffer(this.dispatch_args), 4);
  }

  add_passes(graph, rtgi, smra, nearest_depth, output) {
    this.begin(graph);
    const cache = rtgi.radiance_cache;
    const frame = rtgi.frame;
    this.dispatch_args = graph.create_buffer(this.dispatch_config);
    const inputs = this.prepare_pass.inputs;
    inputs[0] = frame.normal;
    inputs[1] = smra;
    inputs[2] = nearest_depth;
    inputs[3] = this.prepare_pass.outputs[0] = output;
    inputs[4] = this.uniform;
    inputs[5] = this.prepare_pass.outputs[1] = cache.ray_work;
    inputs[6] = frame.depth;
    inputs[7] = frame.motion;
    inputs[8] = frame.albedo;
    inputs[9] = this.prepare_pass.outputs[2] = this.dispatch_args;
    graph.add_pass(
      this.prepare_name,
      RenderPassFlags.Compute,
      this.prepare_pass,
      this.execute_prepare
    );
    this.trace_pass.inputs[11] = this.dispatch_args;
    this.add_trace(graph, cache, frame);
    this.add_shade(graph, cache, frame, output);
  }
}

export class SSR {
  batches = [];
  reflection_texture = null;
  emissive_pass = { shader_setup: ssr_source_field_shader, inputs: Array(17), outputs: Array(1) };

  add_ptgi_emissives(graph, rtgi, width, height, depth, normal, motion, albedo, smra, force) {
    const cache = rtgi.radiance_cache;
    const frame = rtgi.frame;
    const coarse_pass = (this.ptgi_coarse_pass ??= {
      shader_setup: ptgi_emissive_coarse_shader,
      inputs: Array(16),
      outputs: Array(1),
    });
    const direct_pass = (this.ptgi_direct_pass ??= {
      shader_setup: ptgi_emissive_shader,
      inputs: Array(17),
      outputs: Array(1),
    });
    const inputs = direct_pass.inputs;
    inputs[0] = cache.params;
    inputs[1] = cache.ray_work;
    inputs[2] = frame.tlas_bounds;
    inputs[3] = frame.tlas_info;
    inputs[4] = frame.blas_nodes;
    inputs[5] = frame.blas_directory;
    inputs[6] = frame.compact_transforms;
    inputs[7] = frame.index_buffer;
    inputs[8] = cache.entity_index_lookup;
    inputs[9] = frame.emissive_lights;
    inputs[10] = depth;
    inputs[11] = normal;
    inputs[12] = motion;
    inputs[13] = albedo;
    inputs[14] = smra;
    ptgi_emissive_coarse_config.width = Math.ceil(width / 12) * 7;
    ptgi_emissive_coarse_config.height = Math.ceil(height / 12);
    ptgi_emissive_coarse_config.force = force;
    const coarse = graph.create_image(ptgi_emissive_coarse_config);
    for (let i = 0; i < 15; i++) coarse_pass.inputs[i] = inputs[i];
    coarse_pass.inputs[15] = coarse_pass.outputs[0] = coarse;
    graph.add_pass("ptgi_reflection_visibility", RenderPassFlags.Compute, coarse_pass, (g, f) =>
      g.get_physical_pass(f.current_pass).dispatch(Math.ceil(width / 12), Math.ceil(height / 12), 1)
    );
    const half_width = Math.ceil(width / 2);
    const half_height = Math.ceil(height / 2);
    ptgi_emissive_samples_config.width = half_width;
    ptgi_emissive_samples_config.height = half_height;
    ptgi_emissive_samples_config.force = force;
    const samples = graph.create_image(ptgi_emissive_samples_config);
    inputs[15] = coarse;
    inputs[16] = direct_pass.outputs[0] = samples;
    graph.add_pass("ptgi_reflection_integrate", RenderPassFlags.Compute, direct_pass, (g, f) =>
      g
        .get_physical_pass(f.current_pass)
        .dispatch(Math.ceil(half_width / 8), Math.ceil(half_height / 4), 1)
    );
    return samples;
  }

  add_depth_pyramid(render_graph, width, height, depth_texture, force_recreate) {
    ssr_nearest_depth_config.width = Math.max(1, width >> 1);
    ssr_nearest_depth_config.height = Math.max(1, height >> 1);
    ssr_nearest_depth_config.mip_levels = Math.min(
      6,
      Math.floor(
        Math.log2(Math.max(ssr_nearest_depth_config.width, ssr_nearest_depth_config.height))
      ) + 1
    );
    ssr_nearest_depth_config.force = force_recreate;
    const nearest_depth = render_graph.create_image(ssr_nearest_depth_config);
    for (let mip = 0; mip < ssr_nearest_depth_config.mip_levels; ++mip) {
      render_graph.add_pass(
        `ssr_depth_mip_${mip}`,
        RenderPassFlags.Compute,
        {
          inputs: [mip === 0 ? depth_texture : nearest_depth, nearest_depth],
          outputs: [nearest_depth],
          input_views: [mip === 0 ? 0 : mip, mip + 1],
          shader_setup: mip === 0 ? ssr_depth_base_shader_setup : ssr_depth_mip_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          const image = graph.get_physical_image(nearest_depth);
          pass.dispatch(
            Math.ceil(Math.max(1, image.config.width >> mip) / 8),
            Math.ceil(Math.max(1, image.config.height >> mip) / 8),
            1
          );
        }
      );
    }
    return nearest_depth;
  }

  add_passes(
    render_graph,
    width,
    height,
    gbuffer_normal,
    depth_texture,
    prev_gbuffer_normal,
    prev_depth_texture,
    gbuffer_motion_emissive,
    gbuffer_smra,
    gbuffer_albedo,
    lighting_history_texture,
    _hzb_texture,
    force_recreate = false,
    rtgi = null
  ) {
    const ping_pong_frame = Renderer.get().get_buffered_frame_number();

    ssr_output_image_config.width = width;
    ssr_output_image_config.height = height;
    ssr_output_image_config.force = force_recreate;

    ssr_raycast_image_config.width = width;
    ssr_raycast_image_config.height = height;
    ssr_raycast_image_config.force = force_recreate;

    ssr_resolve_image_config.width = width;
    ssr_resolve_image_config.height = height;
    ssr_resolve_image_config.force = force_recreate;

    ssr_temporal_image_config.width = width;
    ssr_temporal_image_config.height = height;
    ssr_temporal_image_config.force = force_recreate;

    const output = render_graph.create_image(ssr_output_image_config);
    const ssr_raycast_texture = render_graph.create_image(ssr_raycast_image_config);
    const ssr_resolve_texture = render_graph.create_image(ssr_resolve_image_config);
    const temporal = render_graph.create_image(ssr_temporal_image_config);
    this.reflection_texture = ping_pong_frame === 0 ? output : temporal;
    const history = ping_pong_frame === 0 ? temporal : output;

    const nearest_depth = this.add_depth_pyramid(
      render_graph,
      width,
      height,
      depth_texture,
      force_recreate
    );
    if (rtgi) {
      const count = width * height;
      for (let index = 0, start = 0; start < count; index++, start += RTGI_PIXEL_BATCH_SIZE) {
        const batch = (this.batches[index] ??= new ReflectionBatch(index, start));
        batch.reflection_irradiance = rtgi.final_gi_texture_indirect_diffuse;
        batch.data[3] = rtgi.debug_level >= 0 ? 2 : 1;
        batch.set_size(Math.min(count - start, RTGI_PIXEL_BATCH_SIZE));
        batch.add_passes(render_graph, rtgi, gbuffer_smra, nearest_depth, ssr_raycast_texture);
      }
    } else {
      render_graph.add_pass(
        `ssr_raycast_${ping_pong_frame}`,
        RenderPassFlags.Compute,
        {
          inputs: [gbuffer_normal, gbuffer_smra, nearest_depth, ssr_raycast_texture, depth_texture],
          outputs: [ssr_raycast_texture],
          shader_setup: ssr_raycast_shader_setup,
        },
        (g, fd) => {
          const pass = g.get_physical_pass(fd.current_pass);
          pass.dispatch(Math.ceil(width / 8), Math.ceil(height / 8), 1);
        }
      );
    }

    const has_ptgi_sources = rtgi && rtgi.debug_level < 0 && rtgi.radiance_cache.ptgi;
    const source_samples = has_ptgi_sources
      ? this.add_ptgi_emissives(
          render_graph,
          rtgi,
          width,
          height,
          depth_texture,
          gbuffer_normal,
          gbuffer_motion_emissive,
          gbuffer_albedo,
          gbuffer_smra,
          force_recreate
        )
      : null;
    const resolve_pass = has_ptgi_sources
      ? (this.ptgi_resolve_pass ??= {
          shader_setup: ptgi_ssr_resolve_shader_setup,
          inputs: Array(9),
          outputs: Array(1),
        })
      : (this.resolve_pass ??= {
          shader_setup: ssr_resolve_shader_setup,
          inputs: Array(8),
          outputs: Array(1),
        });
    const resolve_inputs = resolve_pass.inputs;
    resolve_inputs[0] = ssr_raycast_texture;
    resolve_inputs[1] = gbuffer_normal;
    resolve_inputs[2] = depth_texture;
    resolve_inputs[3] = gbuffer_smra;
    resolve_inputs[4] = lighting_history_texture;
    resolve_inputs[5] = gbuffer_motion_emissive;
    resolve_inputs[6] = gbuffer_albedo;
    resolve_inputs[7] = resolve_pass.outputs[0] = ssr_resolve_texture;
    if (has_ptgi_sources) resolve_inputs[8] = source_samples;
    render_graph.add_pass(
      has_ptgi_sources ? `ssr_resolve_ptgi_${ping_pong_frame}` : `ssr_resolve_${ping_pong_frame}`,
      RenderPassFlags.Compute,
      resolve_pass,
      (g, fd) => {
        const pass = g.get_physical_pass(fd.current_pass);
        pass.dispatch(Math.ceil(width / 8), Math.ceil(height / 8), 1);
      }
    );

    render_graph.add_pass(
      `ssr_temporal_${ping_pong_frame}`,
      RenderPassFlags.Compute,
      {
        inputs: [
          ssr_resolve_texture,
          history,
          gbuffer_motion_emissive,
          gbuffer_smra,
          gbuffer_normal,
          prev_gbuffer_normal,
          depth_texture,
          prev_depth_texture,
          this.reflection_texture,
        ],
        outputs: [this.reflection_texture],
        shader_setup: ssr_temporal_shader_setup,
      },
      (g, fd) => {
        const pass = g.get_physical_pass(fd.current_pass);
        pass.dispatch(Math.ceil(width / 8), Math.ceil(height / 8), 1);
      }
    );
    if (rtgi && rtgi.debug_level < 0 && rtgi.frame.source_field != null) {
      ssr_emissive_image_config.width = width;
      ssr_emissive_image_config.height = height;
      ssr_emissive_image_config.force = force_recreate;
      const combined = render_graph.create_image(ssr_emissive_image_config);
      const cache = rtgi.radiance_cache;
      const frame = rtgi.frame;
      const inputs = this.emissive_pass.inputs;
      inputs[0] = cache.params;
      inputs[1] = cache.ray_work;
      inputs[2] = frame.emissive_lights;
      inputs[3] = depth_texture;
      inputs[4] = gbuffer_normal;
      inputs[5] = gbuffer_motion_emissive;
      inputs[6] = gbuffer_albedo;
      inputs[7] = gbuffer_smra;
      inputs[8] = this.reflection_texture;
      inputs[9] = frame.source_hashmaps;
      inputs[10] = frame.source_probes;
      inputs[11] = frame.emitter_influence;
      inputs[12] = frame.source_anchors;
      inputs[13] = frame.source_field;
      inputs[14] = frame.source_receiver_geometry;
      inputs[15] = frame.source_charts;
      inputs[16] = this.emissive_pass.outputs[0] = combined;
      render_graph.add_pass(
        "ssr_source_field_integrate",
        RenderPassFlags.Compute,
        this.emissive_pass,
        (g, fd) =>
          g
            .get_physical_pass(fd.current_pass)
            .dispatch(Math.ceil(width / 8), Math.ceil(height / 4), 1)
      );
      this.reflection_texture = combined;
    }
  }
}
