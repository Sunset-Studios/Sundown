import { rgba16float_format } from "../../utility/config_permutations.js";
import { draw_quad } from "../draw_helpers.js";
import { RenderPassFlags } from "../renderer_types.js";

const deferred_lighting_shader_setup = {
  pipeline_shaders: {
    vertex: {
      path: "deferred_lighting.wgsl",
      defines: {
        SSS_ENABLED: false,
        GI_ENABLED: false,
        GI_INCLUDES_AO: false,
        SHADOWS_ENABLED: false,
        AO_ENABLED: false,
      },
    },
    fragment: {
      path: "deferred_lighting.wgsl",
      defines: {
        SSS_ENABLED: false,
        GI_ENABLED: false,
        GI_INCLUDES_AO: false,
        SHADOWS_ENABLED: false,
        AO_ENABLED: false,
      },
    },
  },
};

const post_lighting_image_config = {
  name: "post_lighting",
  format: rgba16float_format,
  width: 0,
  height: 0,
  usage:
    GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  force: false,
};

const classify_tiles = {
  pipeline_shaders: { compute: { path: "subsurface_classify.wgsl" } },
};
const diffusion_horizontal = {
  pipeline_shaders: { compute: { path: "subsurface.wgsl", defines: { VERTICAL: false } } },
};
const diffusion_vertical = {
  pipeline_shaders: { compute: { path: "subsurface.wgsl", defines: { VERTICAL: true } } },
};
const tile_size = 32;
const args_config = {
  name: "sss_dispatch",
  size: 3,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
};

function draw_fullscreen(graph, frame_data) {
  draw_quad(graph.get_physical_pass(frame_data.current_pass));
}

export class DeferredLightingPipeline {
  sharp_config = { ...post_lighting_image_config, name: "sss_sharp" };
  scattering_config = {
    ...post_lighting_image_config,
    name: "sss_lighting",
    usage: post_lighting_image_config.usage | GPUTextureUsage.STORAGE_BINDING,
  };
  horizontal_config = {
    ...post_lighting_image_config,
    name: "sss_horizontal",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
  };
  tile_config = {
    name: "sss_tiles",
    size: 0,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  };
  tile_columns = 0;
  tile_rows = 0;
  tiles = null;
  args = null;
  output_image_config = post_lighting_image_config;
  gi_lighting_enabled = false;
  gi_lighting_includes_ao = false;
  previous_gi_lighting_enabled = null;
  previous_gi_lighting_includes_ao = null;

  add_pass(
    render_graph,
    {
      image_extent,
      current_buffered_frame,
      force_recreate = false,
      skybox_image,
      main_albedo_image,
      main_smra_image,
      main_normal_image,
      main_motion_emissive_image,
      main_depth_image,
      dense_lights,
      gi_enabled,
      gi_includes_ao = false,
      gi_direct_texture,
      gi_diffuse_texture,
      gi_specular_texture,
      shadows_enabled,
      shadow_atlas,
      shadow_page_table,
      shadow_page_offset,
      shadow_settings,
      visibility_entity_image,
      visibility_surface_image,
      ao_enabled,
      sss_enabled = false,
      ao_texture,
      bent_normal_texture,
    }
  ) {
    this._update_gi_lighting_state(
      render_graph,
      gi_enabled,
      gi_includes_ao,
      gi_direct_texture,
      gi_diffuse_texture,
      gi_specular_texture
    );

    deferred_lighting_shader_setup.pipeline_shaders.vertex.defines.SSS_ENABLED = sss_enabled;
    deferred_lighting_shader_setup.pipeline_shaders.fragment.defines.SSS_ENABLED = sss_enabled;
    deferred_lighting_shader_setup.force_recreate = force_recreate;
    this._set_shader_features(
      this.gi_lighting_enabled,
      this.gi_lighting_includes_ao,
      shadows_enabled,
      ao_enabled
    );

    const lighting_inputs = [
      skybox_image,
      main_albedo_image,
      main_smra_image,
      main_normal_image,
      main_motion_emissive_image,
      main_depth_image,
      dense_lights,
    ];

    if (this.gi_lighting_enabled) {
      lighting_inputs.push(gi_direct_texture, gi_diffuse_texture, gi_specular_texture);
    }
    if (shadows_enabled) {
      lighting_inputs.push(
        shadow_atlas,
        shadow_page_table,
        shadow_page_offset,
        shadow_settings,
        visibility_entity_image,
        visibility_surface_image
      );
    }
    if (ao_enabled) {
      lighting_inputs.push(ao_texture, bent_normal_texture);
    }

    this.output_image_config = sss_enabled ? this.scattering_config : post_lighting_image_config;
    const output_image = this._target(
      render_graph,
      this.output_image_config,
      image_extent,
      force_recreate
    );
    const sharp = sss_enabled
      ? this._target(render_graph, this.sharp_config, image_extent, force_recreate)
      : null;

    // Cached physical passes must not share attachment layouts across SSS toggles.
    const lighting_pass_name = sss_enabled ? "lighting_sss_pass" : "lighting_pass";
    render_graph.add_pass(
      lighting_pass_name,
      RenderPassFlags.Graphics,
      {
        inputs: lighting_inputs,
        outputs: [output_image, sharp],
        shader_setup: deferred_lighting_shader_setup,
        // Some implementations alternate history targets; buffer bindings while reusing one pipeline layout.
        bind_group_cache_key: `${lighting_pass_name}_${current_buffered_frame}`,
      },
      draw_fullscreen
    );

    if (sss_enabled) {
      this._diffuse(render_graph, output_image, sharp, image_extent, force_recreate);
    }
    return output_image;
  }

  _reset_tiles = (graph, frame_data, encoder) => {
    encoder.clearBuffer(graph.get_physical_buffer(this.tiles).buffer, 0, 4);
    encoder.clearBuffer(graph.get_physical_buffer(this.args).buffer, 0, 4);
  };

  _classify_tiles = (graph, frame_data) => {
    graph.get_physical_pass(frame_data.current_pass).dispatch(this.tile_columns, this.tile_rows, 1);
  };

  _dispatch_tiles = (graph, frame_data) => {
    graph
      .get_physical_pass(frame_data.current_pass)
      .dispatch_indirect(graph.get_physical_buffer(this.args));
  };

  _diffuse(graph, lighting, sharp, extent, force) {
    const horizontal = this._target(graph, this.horizontal_config, extent, force);
    this.tile_columns = Math.ceil(extent.width / tile_size);
    this.tile_rows = Math.ceil(extent.height / tile_size);
    this.tile_config.size = 1 + 2 * this.tile_columns * this.tile_rows;
    this.tiles = graph.create_buffer(this.tile_config);
    this.args = graph.create_buffer(args_config);
    classify_tiles.force_recreate = force;
    diffusion_horizontal.force_recreate = force;
    diffusion_vertical.force_recreate = force;
    graph.add_pass(
      "sss_reset_pass",
      RenderPassFlags.GraphLocal,
      { outputs: [this.tiles, this.args] },
      this._reset_tiles
    );
    graph.add_pass(
      "sss_classify_pass",
      RenderPassFlags.Compute,
      {
        inputs: [lighting, this.tiles, this.args],
        outputs: [this.tiles, this.args],
        shader_setup: classify_tiles,
      },
      this._classify_tiles
    );
    graph.add_pass(
      "sss_horizontal_pass",
      RenderPassFlags.Compute,
      {
        inputs: [lighting, sharp, this.tiles, horizontal, this.args],
        outputs: [horizontal],
        shader_setup: diffusion_horizontal,
      },
      this._dispatch_tiles
    );
    graph.add_pass(
      "sss_vertical_pass",
      RenderPassFlags.Compute,
      {
        inputs: [horizontal, sharp, this.tiles, lighting, this.args],
        outputs: [lighting],
        shader_setup: diffusion_vertical,
      },
      this._dispatch_tiles
    );
  }

  _target(graph, config, extent, force) {
    config.width = extent.width;
    config.height = extent.height;
    config.force = force;
    return graph.create_image(config);
  }

  _update_gi_lighting_state(
    render_graph,
    gi_enabled,
    gi_includes_ao,
    gi_direct_texture,
    gi_diffuse_texture,
    gi_specular_texture
  ) {
    this.gi_lighting_enabled =
      gi_enabled &&
      gi_direct_texture != null &&
      gi_diffuse_texture != null &&
      gi_specular_texture != null;
    this.gi_lighting_includes_ao = this.gi_lighting_enabled && gi_includes_ao;

    if (
      (this.previous_gi_lighting_enabled != null &&
        this.previous_gi_lighting_enabled !== this.gi_lighting_enabled) ||
      (this.previous_gi_lighting_includes_ao != null &&
        this.previous_gi_lighting_includes_ao !== this.gi_lighting_includes_ao)
    ) {
      render_graph.recreate_pipeline_states();
    }
    this.previous_gi_lighting_enabled = this.gi_lighting_enabled;
    this.previous_gi_lighting_includes_ao = this.gi_lighting_includes_ao;
  }

  _set_shader_features(gi_enabled, gi_includes_ao, shadows_enabled, ao_enabled) {
    deferred_lighting_shader_setup.pipeline_shaders.vertex.defines.GI_ENABLED = gi_enabled;
    deferred_lighting_shader_setup.pipeline_shaders.vertex.defines.GI_INCLUDES_AO = gi_includes_ao;
    deferred_lighting_shader_setup.pipeline_shaders.vertex.defines.SHADOWS_ENABLED =
      shadows_enabled;
    deferred_lighting_shader_setup.pipeline_shaders.vertex.defines.AO_ENABLED = ao_enabled;
    deferred_lighting_shader_setup.pipeline_shaders.fragment.defines.GI_ENABLED = gi_enabled;
    deferred_lighting_shader_setup.pipeline_shaders.fragment.defines.GI_INCLUDES_AO =
      gi_includes_ao;
    deferred_lighting_shader_setup.pipeline_shaders.fragment.defines.SHADOWS_ENABLED =
      shadows_enabled;
    deferred_lighting_shader_setup.pipeline_shaders.fragment.defines.AO_ENABLED = ao_enabled;
  }
}
