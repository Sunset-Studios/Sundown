import { EngineCVars } from "../../../config/cvars.js";
import { CVarSystem } from "../../core/cvar_system.js";
import { SharedViewBuffer } from "../../core/shared_data.js";
import { ClusterFeedback } from "../cluster_pages.js";
import { MeshData } from "../mesh_data.js";
import { Renderer } from "../renderer.js";
import { FrustumCuller } from "../cull/frustum_culler.js";
import { OcclusionCuller } from "../cull/occlusion_culler.js";
import { ResourceCache } from "../resource_cache.js";
import { RenderPassFlags, CacheTypes } from "../renderer_types.js";
import { Texture } from "../texture.js";
import { Name } from "../../utility/names.js";
import { r32float_format } from "../../utility/config_permutations.js";

// A current-frame prepass is always in current raster space. Previous-frame
// depth is safe to reuse for a stationary logical camera only, and must be
// queried in its own raster projection (not the new jitter phase).
function hzb_camera_mode(depth_prepass_enabled, history_owned, view) {
  if (depth_prepass_enabled) return 0;
  if (!history_owned) return 2;
  const jitter = view.projection_jitter;
  const current = view.projection_matrix;
  const previous = view.prev_projection_matrix;
  const view_matrix = view.view_matrix;
  const previous_view = view.prev_view_matrix;
  for (let i = 0; i < 16; ++i) {
    if (view_matrix[i] !== previous_view[i]) return 2;
    const row = i % 4;
    const w = i - row + 3;
    const a = row < 2 ? Math.fround(current[i] - jitter[row] * current[w]) : current[i];
    const b = row < 2 ? Math.fround(previous[i] - jitter[row + 2] * previous[w]) : previous[i];
    if (a !== b) return 2;
  }
  return 1;
}

const hzb_image_config = {
  name: "hzb",
  format: r32float_format,
  width: 0,
  height: 0,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  mip_levels: 0,
  b_one_view_per_mip: true,
  force: false,
};

const hzb_reduce_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "visibility/hzb_reduce.wgsl",
    },
  },
};

const meshlet_frustum_cull_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "visibility/cull_meshlet_frustum.wgsl",
    },
  },
};

const shadow_selection_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "visibility/cull_meshlet_frustum.wgsl",
      defines: { SHADOWS_ENABLED: true },
    },
  },
};

const meshlet_occlusion_cull_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "visibility/cull_meshlet_occlusion.wgsl",
    },
  },
};

const meshlet_stats_capture_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "visibility/capture_meshlet_draw_stats.wgsl",
    },
  },
};

function read_meshlet_draw_args(buffer_name) {
  const buffer = ResourceCache.get().fetch(CacheTypes.BUFFER, Name.from(buffer_name));
  const raw_data = buffer?.config?.raw_data;
  if (!raw_data || raw_data.length < 4) {
    return null;
  }

  return {
    vertex_count: Number(raw_data[0] ?? 0),
    instance_count: Number(raw_data[1] ?? 0),
    first_vertex: Number(raw_data[2] ?? 0),
    first_instance: Number(raw_data[3] ?? 0),
  };
}

function get_meshlet_stats_buffer_force(buffer_name, force_recreate) {
  const existing_buffer = ResourceCache.get().fetch(CacheTypes.BUFFER, Name.from(buffer_name));
  return (
    force_recreate ||
    !existing_buffer?.config?.cpu_readback ||
    ((existing_buffer?.config?.usage ?? 0) & GPUBufferUsage.COPY_SRC) === 0
  );
}

export class CullingPipeline {
  cluster_feedback = [];
  empty_draw = new Uint32Array([124 * 3, 0, 0, 0]);
  empty_stats = new Uint32Array(4);
  hzb_image = null;
  last_depth_view = -1;
  last_depth_frame = -1;
  frustum_params = new Uint32Array(4);
  frustum_params_float = new Float32Array(this.frustum_params.buffer);
  frustum_culler = null;
  occlusion_culler = null;

  constructor() {
    this.frustum_culler = new FrustumCuller(
      null,
      /* additional_data */ {
        aabb_bounds: 0,
        object_instances: 0,
        entity_index_lookup: 0,
      }
    );

    this.occlusion_culler = new OcclusionCuller(
      this.frustum_culler,
      /* additional_data */ {
        aabb_bounds: 0,
        object_instances: 0,
        main_hzb_image: 0,
        entity_index_lookup: 0,
      }
    );
  }

  reset() {
    this.frustum_culler.reset();
    this.occlusion_culler.reset();
  }

  recreate_persistent_resources(image_extent, force_recreate = false) {
    this.last_depth_view = -1;
    this.last_depth_frame = -1;
    hzb_image_config.mip_levels = Math.max(
      1,
      Math.floor(Math.log2(Math.max(image_extent.width, image_extent.height))) + 1
    );
    hzb_image_config.width = image_extent.width;
    hzb_image_config.height = image_extent.height;
    hzb_image_config.force = force_recreate;

    this.hzb_image = Texture.create(hzb_image_config);
  }

  register_targets(render_graph) {
    return {
      main_hzb_image: render_graph.register_image(this.hzb_image.config.name),
    };
  }

  // Raster and shadow draws consume meshlet lists directly. Only BLAS bounds
  // needs a separate instance list, and only for the camera's first clipmap.
  add_debug_frustum_passes(
    render_graph,
    draw_count,
    current_view,
    aabb_bounds,
    object_instances,
    entity_index_lookup
  ) {
    const culler = this.frustum_culler;
    culler.additional_data.aabb_bounds = aabb_bounds;
    culler.additional_data.object_instances = object_instances;
    culler.additional_data.entity_index_lookup = entity_index_lookup;
    culler.register_view(render_graph, draw_count, current_view, 0);
    culler.init_views(render_graph, draw_count);
    culler.init_visibility(render_graph, draw_count);
    culler.submit_cull(render_graph, draw_count);
    return culler.get_visibility_buffer(current_view, 0);
  }

  register_views(
    render_graph,
    { draw_count, main_hzb_image, aabb_bounds, object_instances, entity_index_lookup }
  ) {
    this.frustum_culler.additional_data.aabb_bounds = aabb_bounds;
    this.frustum_culler.additional_data.object_instances = object_instances;
    this.frustum_culler.additional_data.entity_index_lookup = entity_index_lookup;

    this.occlusion_culler.additional_data.main_hzb_image = main_hzb_image;
    this.occlusion_culler.additional_data.aabb_bounds = aabb_bounds;
    this.occlusion_culler.additional_data.object_instances = object_instances;
    this.occlusion_culler.additional_data.entity_index_lookup = entity_index_lookup;

    const total_views = SharedViewBuffer.get_view_data_count();
    for (let view_index = 0; view_index < total_views; ++view_index) {
      if (!SharedViewBuffer.is_render_active(view_index)) continue;

      const view_data = SharedViewBuffer.get_view_data(view_index);
      const clipmap_count = view_data.clipmap_count || 1;
      const occlusion_enabled = view_data.occlusion_enabled;

      for (let clipmap_index = 0; clipmap_index < clipmap_count; ++clipmap_index) {
        this.frustum_culler.register_view(render_graph, draw_count, view_index, clipmap_index);
        if (occlusion_enabled) {
          this.occlusion_culler.register_view(render_graph, draw_count, view_index, clipmap_index);
        }
      }
    }
  }

  add_init_view_passes(render_graph, draw_count) {
    if (draw_count <= 0) {
      return;
    }

    this.frustum_culler.init_views(render_graph, draw_count);
    this.occlusion_culler.init_views(render_graph, draw_count);
  }

  add_frustum_cull_passes(
    render_graph,
    {
      current_view,
      draw_count,
      meshlet_draw_count,
      entity_transforms,
      object_instances,
      meshlet_instances,
      entity_index_lookup,
      entity_flags,
      meshlet_buffer,
      shadows_enabled = false,
      force_recreate,
    }
  ) {
    const culling_pass_outputs = this._create_pass_resources(render_graph, {
      shadows_enabled,
      current_view,
      meshlet_draw_count,
      force_recreate,
    });
    const {
      frustum_meshlet_list,
      frustum_meshlet_draw_args,
      frustum_meshlet_stats,
      meshlet_list_capacity,
    } = culling_pass_outputs;

    const pages = MeshData.cluster_pages;
    const feedback = (this.cluster_feedback[current_view] ??= new ClusterFeedback(pages));
    const feedback_size = pages.feedback_size;
    const feedback_offset = meshlet_draw_count * 16;
    const collect_pages =
      meshlet_draw_count > 0 &&
      pages.sample_due &&
      !feedback.busy &&
      CVarSystem.get(EngineCVars.Renderer.ClusterLodPixels, 0.5) > 0;
    const meshlet_frustum_params = render_graph.create_buffer({
      name: `meshlet_frustum_params_view_${current_view}`,
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    if (draw_count > 0) {
      render_graph.add_pass(
        `init_meshlet_draw_args_view_${current_view}`,
        RenderPassFlags.GraphLocal,
        {},
        (graph, frame_data) => {
          graph.get_physical_buffer(frustum_meshlet_draw_args).write(this.empty_draw);
          graph
            .get_physical_buffer(culling_pass_outputs.occlusion_meshlet_draw_args)
            .write(this.empty_draw);
        }
      );

      if (__DEV__ && frustum_meshlet_stats && culling_pass_outputs.occlusion_meshlet_stats) {
        render_graph.add_pass(
          `init_meshlet_stats_view_${current_view}`,
          RenderPassFlags.GraphLocal,
          {},
          (graph, frame_data) => {
            graph.get_physical_buffer(frustum_meshlet_stats).write(this.empty_stats);
            graph
              .get_physical_buffer(culling_pass_outputs.occlusion_meshlet_stats)
              .write(this.empty_stats);
          }
        );
      }

      if (this.frustum_culler.registered_views.length > 0) {
        this.frustum_culler.init_visibility(render_graph, draw_count);
        this.frustum_culler.submit_cull(render_graph, draw_count);
      }
      if (this.occlusion_culler.registered_views.length > 0) {
        this.occlusion_culler.init_visibility(render_graph, draw_count);
      }

      render_graph.add_pass(
        `init_meshlet_params_view_${current_view}`,
        RenderPassFlags.GraphLocal,
        collect_pages ? { outputs: [frustum_meshlet_list] } : {},
        (graph, frame_data, encoder) => {
          if (collect_pages)
            encoder.clearBuffer(
              graph.get_physical_buffer(frustum_meshlet_list).buffer,
              feedback_offset,
              feedback_size
            );
          this.frustum_params[3] = Number(collect_pages);
          this.frustum_params[0] = current_view;
          this.frustum_params[1] = meshlet_draw_count;
          this.frustum_params_float[2] = CVarSystem.get(EngineCVars.Renderer.ClusterLodPixels, 0.5);
          graph.get_physical_buffer(meshlet_frustum_params).write(this.frustum_params);
          graph
            .get_physical_buffer(culling_pass_outputs.meshlet_occlusion_params)
            .write(new Uint32Array([current_view, meshlet_list_capacity, 0, 0]));
        }
      );
    }

    if (draw_count > 0 && meshlet_draw_count > 0) {
      render_graph.add_pass(
        `meshlet_frustum_cull_view_${current_view}`,
        RenderPassFlags.Compute,
        {
          inputs: [
            entity_transforms,
            object_instances,
            meshlet_instances,
            entity_index_lookup,
            entity_flags,
            meshlet_buffer,
            meshlet_frustum_params,
            frustum_meshlet_list,
            frustum_meshlet_draw_args,
          ],
          outputs: [frustum_meshlet_list, frustum_meshlet_draw_args],
          shader_setup: shadows_enabled
            ? shadow_selection_shader_setup
            : meshlet_frustum_cull_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          pass.dispatch(Math.ceil(meshlet_draw_count / 64), 1, 1);
        }
      );

      if (collect_pages) {
        render_graph.add_pass(
          `cluster_feedback_view_${current_view}`,
          RenderPassFlags.GraphLocal,
          { inputs: [frustum_meshlet_list] },
          (graph, frame_data, encoder) => {
            feedback.capture(
              Renderer.get().device,
              encoder,
              graph.get_physical_buffer(frustum_meshlet_list).buffer,
              feedback_offset,
              feedback_size
            );
          }
        );
      }

      if (__DEV__ && frustum_meshlet_stats) {
        render_graph.add_pass(
          `capture_meshlet_frustum_stats_view_${current_view}`,
          RenderPassFlags.Compute,
          {
            inputs: [frustum_meshlet_draw_args, frustum_meshlet_stats],
            outputs: [frustum_meshlet_stats],
            shader_setup: meshlet_stats_capture_shader_setup,
          },
          (graph, frame_data) => {
            const pass = graph.get_physical_pass(frame_data.current_pass);
            pass.dispatch(1, 1, 1);
          }
        );
      }
    }

    return culling_pass_outputs;
  }

  add_occlusion_cull_passes(
    render_graph,
    {
      current_view,
      draw_count,
      meshlet_draw_count,
      depth_prepass_enabled,
      main_hzb_image,
      main_depth_image,
      prev_depth_image,
      entity_transforms,
      object_instances,
      entity_index_lookup,
      meshlet_buffer,
      culling_pass_outputs,
    }
  ) {
    const {
      frustum_meshlet_list,
      frustum_meshlet_draw_args,
      occlusion_meshlet_list,
      occlusion_meshlet_draw_args,
      occlusion_meshlet_stats,
      meshlet_occlusion_params,
      meshlet_list_capacity,
    } = culling_pass_outputs;

    this._add_hzb_reduce_passes(render_graph, {
      main_hzb_image,
      depth_prepass_enabled,
      main_depth_image,
      prev_depth_image,
    });
    const frame = Renderer.get().get_frame_number();
    const mode = hzb_camera_mode(
      depth_prepass_enabled,
      this.last_depth_view === current_view && this.last_depth_frame === frame - 1,
      SharedViewBuffer.get_view_data(current_view)
    );
    this.last_depth_view = current_view;
    this.last_depth_frame = frame;

    if (draw_count > 0 && this.occlusion_culler.registered_views.length > 0) {
      this.occlusion_culler.submit_cull(render_graph, draw_count);
    }

    if (meshlet_draw_count > 0) {
      render_graph.add_pass(
        `meshlet_occlusion_cull_view_${current_view}`,
        RenderPassFlags.Compute,
        {
          inputs: [
            main_hzb_image,
            frustum_meshlet_list,
            frustum_meshlet_draw_args,
            occlusion_meshlet_list,
            occlusion_meshlet_draw_args,
            object_instances,
            entity_index_lookup,
            entity_transforms,
            meshlet_buffer,
            meshlet_occlusion_params,
          ],
          outputs: [occlusion_meshlet_list, occlusion_meshlet_draw_args],
          shader_setup: meshlet_occlusion_cull_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          graph.get_physical_buffer(meshlet_occlusion_params)
            .write(new Uint32Array([current_view, meshlet_list_capacity, mode, 0]));
          pass.dispatch(Math.ceil(meshlet_list_capacity / 64), 1, 1);
        }
      );

      if (__DEV__ && occlusion_meshlet_stats) {
        render_graph.add_pass(
          `capture_meshlet_occlusion_stats_view_${current_view}`,
          RenderPassFlags.Compute,
          {
            inputs: [occlusion_meshlet_draw_args, occlusion_meshlet_stats],
            outputs: [occlusion_meshlet_stats],
            shader_setup: meshlet_stats_capture_shader_setup,
          },
          (graph, frame_data) => {
            const pass = graph.get_physical_pass(frame_data.current_pass);
            pass.dispatch(1, 1, 1);
          }
        );
      }
    }

    return {
      frustum_meshlet_list,
      frustum_meshlet_draw_args,
      occlusion_meshlet_list,
      occlusion_meshlet_draw_args,
    };
  }

  _create_pass_resources(
    render_graph,
    { shadows_enabled, current_view, meshlet_draw_count, force_recreate }
  ) {
    const meshlet_list_capacity = Math.max(meshlet_draw_count, 1);
    const frustum_meshlet_list_name = `frustum_meshlet_list_view_${current_view}`;
    const occlusion_meshlet_list_name = `occlusion_meshlet_list_view_${current_view}`;
    const frustum_meshlet_draw_args_name = `frustum_meshlet_draw_args_view_${current_view}`;
    const occlusion_meshlet_draw_args_name = `occlusion_meshlet_draw_args_view_${current_view}`;
    const frustum_meshlet_stats_name = `frustum_meshlet_stats_view_${current_view}`;
    const occlusion_meshlet_stats_name = `occlusion_meshlet_stats_view_${current_view}`;
    // Both lists are GPU-written and count-limited. Size them without per-frame CPU mirrors.
    const required_meshlet_list_size = meshlet_list_capacity * 4 * Uint32Array.BYTES_PER_ELEMENT;
    const frustum_size = required_meshlet_list_size + MeshData.cluster_pages.feedback_size;
    const existing_frustum_meshlet_list = ResourceCache.get().fetch(
      CacheTypes.BUFFER,
      Name.from(frustum_meshlet_list_name)
    );
    const existing_occlusion_meshlet_list = ResourceCache.get().fetch(
      CacheTypes.BUFFER,
      Name.from(occlusion_meshlet_list_name)
    );
    const frustum_meshlet_list_force =
      force_recreate || (existing_frustum_meshlet_list?.config?.size ?? 0) < frustum_size;
    const occlusion_meshlet_list_force =
      force_recreate ||
      (existing_occlusion_meshlet_list?.config?.size ?? 0) < required_meshlet_list_size;

    // Keep the 16-byte indirect command first. Shadow history follows it to stay within
    // the storage binding limit, and survives the per-frame command reset.
    const frustum_args_size = 16 + (shadows_enabled ? meshlet_list_capacity * 12 : 0);
    const existing_args = ResourceCache.get().fetch(
      CacheTypes.BUFFER,
      Name.from(frustum_meshlet_draw_args_name)
    );

    return {
      meshlet_list_capacity,
      frustum_meshlet_list: render_graph.create_buffer({
        name: frustum_meshlet_list_name,
        size: frustum_size / 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        force: frustum_meshlet_list_force,
      }),
      frustum_meshlet_draw_args: render_graph.create_buffer({
        name: frustum_meshlet_draw_args_name,
        size: frustum_args_size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.INDIRECT,
        force: force_recreate || (existing_args?.config.size ?? 0) < frustum_args_size,
      }),
      frustum_meshlet_stats: __DEV__
        ? render_graph.create_buffer({
            name: frustum_meshlet_stats_name,
            raw_data: new Uint32Array([0, 0, 0, 0]),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            cpu_readback: true,
            own_readback: true,
            force: get_meshlet_stats_buffer_force(frustum_meshlet_stats_name, force_recreate),
          })
        : null,
      occlusion_meshlet_list: render_graph.create_buffer({
        name: occlusion_meshlet_list_name,
        size: required_meshlet_list_size / 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        force: occlusion_meshlet_list_force,
      }),
      occlusion_meshlet_draw_args: render_graph.create_buffer({
        name: occlusion_meshlet_draw_args_name,
        raw_data: new Uint32Array([124 * 3, 0, 0, 0]),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.INDIRECT,
        force: force_recreate,
      }),
      occlusion_meshlet_stats: __DEV__
        ? render_graph.create_buffer({
            name: occlusion_meshlet_stats_name,
            raw_data: new Uint32Array([0, 0, 0, 0]),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            cpu_readback: true,
            own_readback: true,
            force: get_meshlet_stats_buffer_force(occlusion_meshlet_stats_name, force_recreate),
          })
        : null,
      meshlet_occlusion_params: render_graph.create_buffer({
        name: `meshlet_occlusion_params_view_${current_view}`,
        raw_data: new Uint32Array([current_view, meshlet_list_capacity, 0, 0]),
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
    };
  }

  _add_hzb_reduce_passes(
    render_graph,
    { main_hzb_image, depth_prepass_enabled, main_depth_image, prev_depth_image }
  ) {
    const hzb_depth_image = depth_prepass_enabled ? main_depth_image : prev_depth_image;
    const hzb_params_chain = [];

    for (let i = 0; i < this.hzb_image.config.mip_levels; i++) {
      hzb_params_chain.push(
        render_graph.create_buffer({
          name: `hzb_params_${i}`,
          data: [0.0, 0.0, 0.0, 0.0],
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
      );
    }

    for (let i = 0; i < this.hzb_image.config.mip_levels; i++) {
      const src_index = i === 0 ? 0 : i - 1;
      const dst_index = i;

      render_graph.add_pass(
        `reduce_hzb_${i}`,
        RenderPassFlags.Compute,
        {
          inputs: [
            i === 0 ? hzb_depth_image : main_hzb_image,
            main_hzb_image,
            hzb_params_chain[dst_index],
          ],
          outputs: [main_hzb_image],
          input_views: [i === 0 ? 0 : i, i + 1],
          shader_setup: hzb_reduce_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);

          const depth = graph.get_physical_image(hzb_depth_image);
          const hzb = graph.get_physical_image(main_hzb_image);
          const hzb_params = graph.get_physical_buffer(hzb_params_chain[dst_index]);

          const src_mip_width = Math.max(
            1,
            i === 0 ? depth.config.width : hzb.config.width >> src_index
          );
          const src_mip_height = Math.max(
            1,
            i === 0 ? depth.config.height : hzb.config.height >> src_index
          );

          const dst_mip_width = Math.max(1, hzb.config.width >> dst_index);
          const dst_mip_height = Math.max(1, hzb.config.height >> dst_index);

          hzb_params.write([src_mip_width, src_mip_height, dst_mip_width, dst_mip_height]);

          pass.dispatch((dst_mip_width + 7) / 8, (dst_mip_height + 7) / 8, 1);
        }
      );
    }
  }

  get_frustum_visibility_buffer(view_index, clipmap_index = 0) {
    return this.frustum_culler.get_visibility_buffer(view_index, clipmap_index);
  }

  get_occlusion_visibility_buffer(view_index, clipmap_index = 0) {
    return this.occlusion_culler.get_visibility_buffer(view_index, clipmap_index);
  }

  get_frustum_culler() {
    return this.frustum_culler;
  }

  get_hzb_mip_level_count() {
    return this.hzb_image?.config?.mip_levels ?? 0;
  }

  get_meshlet_stats(view_index) {
    if (!__DEV__) {
      return null;
    }

    return {
      view_index,
      frustum: read_meshlet_draw_args(`frustum_meshlet_stats_view_${view_index}`),
      occlusion: read_meshlet_draw_args(`occlusion_meshlet_stats_view_${view_index}`),
    };
  }
}
