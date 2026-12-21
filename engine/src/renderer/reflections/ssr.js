import { Renderer } from "../renderer.js";
import { RenderPassFlags } from "../renderer_types.js";
import {
  RayTraceBatch,
  RTGI_PIXEL_BATCH_SIZE,
} from "../global_illumination/radiance_caches/surface_cache.js";

// Trace resolution scale (0.25 = quarter-res, ~4x faster raycast; 0.5 = half-res, better quality).
const SSR_TRACE_RESOLUTION_SCALE = 0.5;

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

const ssr_temporal_shader_setup = {
  pipeline_shaders: {
    compute: { path: "reflections/ssr_temporal.wgsl" },
  },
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

/** Reuse the wavefront after RTGI has consumed its receiver samples. */
class ReflectionBatch extends RayTraceBatch {
  constructor(index, start) {
    super(`reflection_${index}`, start, false, true);
    this.prepare_name = `reflection_${index}_ssr`;
    this.prepare_pass = { shader_setup: hybrid_shader, inputs: Array(8), outputs: Array(2) };
  }

  add_passes(graph, rtgi, smra, hzb, output) {
    this.begin(graph);
    const cache = rtgi.radiance_cache;
    const frame = rtgi.frame;
    const inputs = this.prepare_pass.inputs;
    inputs[0] = frame.normal;
    inputs[1] = smra;
    inputs[2] = hzb;
    inputs[3] = this.prepare_pass.outputs[0] = output;
    inputs[4] = this.uniform;
    inputs[5] = this.prepare_pass.outputs[1] = cache.ray_work;
    inputs[6] = frame.depth;
    inputs[7] = frame.motion;
    graph.add_pass(this.prepare_name, RenderPassFlags.Compute, this.prepare_pass, this.execute);
    this.add_trace(graph, cache, frame);
    this.add_shade(graph, cache, frame, output);
  }
}

export class SSR {
  batches = [];
  reflection_texture = null;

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
    hzb_texture,
    force_recreate = false,
    rtgi = null
  ) {
    const trace_width = Math.max(1, Math.ceil(width * SSR_TRACE_RESOLUTION_SCALE));
    const trace_height = Math.max(1, Math.ceil(height * SSR_TRACE_RESOLUTION_SCALE));
    const ping_pong_frame = Renderer.get().get_buffered_frame_number();

    ssr_output_image_config.width = width;
    ssr_output_image_config.height = height;
    ssr_output_image_config.force = force_recreate;

    ssr_raycast_image_config.width = trace_width;
    ssr_raycast_image_config.height = trace_height;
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

    if (rtgi) {
      const count = trace_width * trace_height;
      for (let index = 0, start = 0; start < count; index++, start += RTGI_PIXEL_BATCH_SIZE) {
        const batch = (this.batches[index] ??= new ReflectionBatch(index, start));
        batch.set_size(Math.min(count - start, RTGI_PIXEL_BATCH_SIZE));
        batch.add_passes(render_graph, rtgi, gbuffer_smra, hzb_texture, ssr_raycast_texture);
      }
    } else {
      render_graph.add_pass(
        `ssr_raycast_${ping_pong_frame}`,
        RenderPassFlags.Compute,
        {
          inputs: [gbuffer_normal, gbuffer_smra, hzb_texture, ssr_raycast_texture],
          outputs: [ssr_raycast_texture],
          shader_setup: ssr_raycast_shader_setup,
        },
        (g, fd) => {
          const pass = g.get_physical_pass(fd.current_pass);
          pass.dispatch(Math.ceil(trace_width / 8), Math.ceil(trace_height / 8), 1);
        }
      );
    }

    render_graph.add_pass(
      `ssr_resolve_${ping_pong_frame}`,
      RenderPassFlags.Compute,
      {
        inputs: [
          ssr_raycast_texture,
          gbuffer_normal,
          depth_texture,
          gbuffer_smra,
          lighting_history_texture,
          gbuffer_motion_emissive,
          gbuffer_albedo,
          ssr_resolve_texture,
        ],
        outputs: [ssr_resolve_texture],
        shader_setup: ssr_resolve_shader_setup,
      },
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
  }
}
