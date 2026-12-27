import { Renderer } from "../renderer.js";
import { RenderPassFlags } from "../renderer_types.js";
import { rgba16float_format } from "../../utility/config_permutations.js";
import { SharedFrameInfoBuffer, SharedViewBuffer } from "../../core/shared_data.js";

const taa_resolve_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "effects/taa_resolve.wgsl",
    },
  },
};

const taa_output_image_config = {
  name: "taa_output",
  format: rgba16float_format,
  width: 0,
  height: 0,
  usage:
    GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  force: false,
};

// Keep a stable output binding for downstream passes and leave SSR's jittered lighting intact.
const taa_history_image_config = {
  ...taa_output_image_config,
  name: "taa_history",
  usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
};

const taa_params_config = {
  name: "taa_params",
  data: [0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
  usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
};

export class TemporalAntiAliasing {
  output_image = null;
  history_frames = 0;
  history_view_index = -1;

  add_passes(
    render_graph,
    width,
    height,
    current_color,
    motion_texture,
    depth_texture,
    prev_depth_texture,
    normal_texture,
    prev_normal_texture,
    force_recreate = false
  ) {
    const view_index = SharedFrameInfoBuffer.get_view_index();
    if (force_recreate || this.history_view_index !== view_index) {
      this.history_frames = 0;
    }
    this.history_view_index = view_index;

    taa_output_image_config.width = width;
    taa_output_image_config.height = height;
    taa_output_image_config.force = force_recreate;
    this.output_image = render_graph.create_image(taa_output_image_config);

    taa_history_image_config.width = width;
    taa_history_image_config.height = height;
    taa_history_image_config.force = force_recreate;
    const history_color = render_graph.create_image(taa_history_image_config);

    const params = render_graph.create_buffer({
      ...taa_params_config,
      force: force_recreate,
    });
    const history_frames = this.history_frames;

    render_graph.add_pass(
      "taa_resolve",
      RenderPassFlags.Compute,
      {
        inputs: [
          current_color,
          history_color,
          motion_texture,
          depth_texture,
          prev_depth_texture,
          normal_texture,
          this.output_image,
          params,
          prev_normal_texture,
        ],
        outputs: [this.output_image],
        shader_setup: taa_resolve_shader_setup,
      },
      (graph, frame_data) => {
        const pass = graph.get_physical_pass(frame_data.current_pass);
        const params_buffer = graph.get_physical_buffer(params);
        const jitter = SharedViewBuffer.get_view_data(view_index).projection_jitter;

        params_buffer.write([
          jitter[0],
          jitter[1],
          jitter[2],
          jitter[3],
          Math.max(Renderer.get().get_taa_feedback(), 1 / (history_frames + 1)),
          history_frames > 0 ? 1.0 : 0.0,
        ]);

        pass.dispatch(Math.ceil(width / 8), Math.ceil(height / 8), 1);
      }
    );

    const output = this.output_image;
    render_graph.add_pass(
      "copy_taa_history",
      RenderPassFlags.GraphLocal,
      { inputs: [output], outputs: [history_color] },
      (graph, frame_data, encoder) => {
        graph
          .get_physical_image(history_color)
          .copy_texture(encoder, graph.get_physical_image(output));
      }
    );

    this.history_frames++;
  }

  reset_history() {
    this.history_frames = 0;
  }
}
