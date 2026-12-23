import { EntityFlags } from "../../core/minimal.js";
import { EntityManager } from "../../core/ecs/entity.js";
import { DEFAULT_CHUNK_CAPACITY } from "../../core/ecs/solar/types.js";
import { LightFragment } from "../../core/ecs/fragments/light_fragment.js";
import { SharedViewBuffer } from "../../core/shared_data.js";
import { Renderer } from "../renderer.js";
import { RenderPassFlags, DebugDrawType } from "../renderer_types.js";
import { draw_quad } from "../draw_helpers.js";
import { Material } from "../material.js";
import { RenderTaskQueue, text_template_name } from "../task_queues/render_task_queue.js";
import { ShadowCuller } from "../cull/shadow_culler.js";
import {
  rgba8unorm_format,
  rgba16float_format,
  r32uint_format,
  depth32float_format,
  load_op_load,
  load_op_clear,
  rgba32float_format,
} from "../../utility/config_permutations.js";

// ============ GPU Resource Configs ============

const page_table_config = {
  name: "shadow_page_table",
  format: r32uint_format,
  dimension: "2d-array",
  width: 0,
  height: 0,
  depth: 0,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST,
  load_op: load_op_load,
};

const page_offset_config = {
  name: "shadow_page_offset",
  format: rgba32float_format,
  dimension: "2d-array",
  width: 0,
  height: 0,
  depth: 0,
  usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST,
  load_op: load_op_load,
};

const bitmask_buf_config = {
  name: "shadow_bitmask_buf",
  size: 0,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
};

const settings_buf_config = {
  name: "shadow_settings_buf",
  raw_data: new Float32Array([0, 0, 0, 0, 0, 0, 0, 0]),
  usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
};

const lru_buf_config = {
  name: "shadow_lru_buf",
  raw_data: null,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
};

const light_view_buf_config = {
  name: "shadow_light_view_buf",
  size: 0, // filled at runtime
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
};

const light_shadow_idx_buf_config = {
  name: "shadow_light_shadow_idx_buf",
  size: 0, // filled at runtime
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
};

const light_dirty_buf_config = {
  name: "shadow_light_dirty_buf",
  size: 0, // filled at runtime
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
};

const eviction_counter_buf_config = {
  name: "shadow_eviction_counter_buf",
  size: 0, // filled at runtime
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
};

const dirty_slices_buf_config = {
  name: "shadow_dirty_slices_buf",
  size: 0, // filled at runtime
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
};

const dirty_tile_list_buf_config = {
  name: "shadow_dirty_tile_list_buf",
  size: 0, // filled at runtime
  usage: GPUBufferUsage.STORAGE,
};

const dirty_tile_dispatch_args_buf_config = {
  name: "shadow_dirty_tile_dispatch_args_buf",
  size: 0, // filled at runtime
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
};

const debug_shadow_atlas_config = {
  name: "debug_shadow_atlas",
  format: rgba16float_format,
  width: 0,
  height: 0,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
};

const debug_page_table_config = {
  name: "debug_page_table",
  format: rgba8unorm_format,
  width: 0,
  height: 0,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
};

const debug_tile_overlay_config = {
  name: "debug_tile_overlay",
  format: rgba16float_format,
  width: 0,
  height: 0,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
};

const debug_tile_render_output_config = {
  name: "debug_tile_render_output",
  format: rgba16float_format,
  width: 0,
  height: 0,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
};

const debug_dirty_tiles_config = {
  name: "debug_dirty_tiles",
  format: rgba16float_format,
  width: 0,
  height: 0,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
};

const debug_dirty_shadow_meshlets_config = {
  name: "debug_dirty_shadow_meshlets",
  format: rgba8unorm_format,
  width: 0,
  height: 0,
  usage:
    GPUTextureUsage.RENDER_ATTACHMENT |
    GPUTextureUsage.TEXTURE_BINDING |
    GPUTextureUsage.STORAGE_BINDING,
};

// Shadow atlas depth data stored in a GPUBuffer instead of a texture to access atomics
const shadow_atlas_buf_config = {
  name: "shadow_atlas_buf",
  size: 0, // filled at runtime (atlas_size^2 * pools * 4)
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
};

// Only clipmap raster passes require this target. Clear it on attachment,
// including when the previous frame had no raster work.
const dummy_depth_image_config = {
  name: "shadow_dummy_depth",
  format: depth32float_format,
  width: 0, // filled at runtime
  height: 0, // filled at runtime
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  depth_clear: 0.0,
  load_op: load_op_clear,
};

const light_draw_uniform_configs = [];

// ============ Shader Setup ============

const feedback_shader_setup = {
  pipeline_shaders: {
    compute: { path: "shadow/as_vsm/feedback.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const evict_unused_tiles_shader_setup = {
  pipeline_shaders: {
    compute: { path: "shadow/as_vsm/evict_unused_pages.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const page_table_update_shader_setup = {
  pipeline_shaders: {
    compute: { path: "shadow/as_vsm/page_table_update.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const reset_dirty_tile_dispatch_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "shadow/as_vsm/reset_dirty_tile_dispatch.wgsl",
    },
  },
};

const compact_dirty_tiles_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "shadow/as_vsm/compact_dirty_tiles.wgsl",
      defines: { SHADOWS_ENABLED: true },
    },
  },
};

const clear_tile_flags_shader_setup = {
  pipeline_shaders: {
    compute: { path: "shadow/as_vsm/clear_tile_flags.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const render_shader_setup = {
  pipeline_shaders: {
    vertex: { path: "shadow/as_vsm/tile_render.vert.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
  rasterizer_state: {
    // Match visibility rasterization: preserve every authored triangle instead
    // of treating front-face culling as a geometry-dependent shadow bias.
    cull_mode: "none",
  },
  depth_stencil_compare_op: "greater",
  // Receiver-plane PCF handles slope. Only offset reverse-Z rasterization roundoff.
  depth_bias: -2,
};

const text_render_shader_setup = {
  ...render_shader_setup,
  pipeline_shaders: {
    vertex: {
      path: "shadow/as_vsm/tile_render.vert.wgsl",
      defines: { SHADOWS_ENABLED: true, TEXT_SHADOWS: true },
    },
    fragment: {
      path: "shadow/as_vsm/tile_render.vert.wgsl",
      defines: { SHADOWS_ENABLED: true, TEXT_SHADOWS: true },
    },
  },
};

const resolve_depth_to_atlas_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "shadow/as_vsm/resolve_depth_to_atlas.wgsl",
      defines: { SHADOWS_ENABLED: true },
    },
  },
};

const debug_shadow_atlas_shader_setup = {
  pipeline_shaders: {
    vertex: { path: "fullscreen.wgsl" },
    fragment: { path: "shadow/as_vsm/debug_shadow_atlas.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const debug_page_table_shader_setup = {
  pipeline_shaders: {
    vertex: { path: "fullscreen.wgsl" },
    fragment: { path: "shadow/as_vsm/debug_page_table.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const debug_tile_overlay_shader_setup = {
  pipeline_shaders: {
    vertex: { path: "fullscreen.wgsl" },
    fragment: { path: "shadow/as_vsm/debug_tile_overlay.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const debug_tile_render_output_shader_setup = {
  pipeline_shaders: {
    vertex: { path: "fullscreen.wgsl" },
    fragment: { path: "shadow/as_vsm/debug_tile_render.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const debug_dirty_tiles_shader_setup = {
  pipeline_shaders: {
    vertex: { path: "fullscreen.wgsl" },
    fragment: { path: "shadow/as_vsm/debug_dirty_tiles.wgsl", defines: { SHADOWS_ENABLED: true } },
  },
};

const debug_dirty_shadow_meshlets_shader_setup = {
  pipeline_shaders: {
    compute: {
      path: "shadow/as_vsm/debug_dirty_shadow_meshlets.wgsl",
      defines: { SHADOWS_ENABLED: true },
    },
  },
};

const MAX_NUM_TEXTURE_POOLS = 1;

/**
 * Adaptive Sparse Virtual Shadow Maps (AS-VSM)
 * Scaffolding: allocates GPU resources and adds stub passes.
 */
export class AdaptiveSparseVirtualShadowMaps {
  static all_instances = [];

  constructor({ atlas_size, tile_size, virtual_dim, max_lods, clip0_extent }) {
    this.tile_size = tile_size;
    this.virtual_dim = virtual_dim;
    this.atlas_size = atlas_size;
    this.max_lods = max_lods;
    this.clip0_extent = clip0_extent;
    this.virtual_tiles_per_row = Math.ceil(this.virtual_dim / this.tile_size);
    this.total_virtual_tiles =
      this.virtual_tiles_per_row * this.virtual_tiles_per_row * this.max_lods;
    this.physical_tiles_per_row = Math.ceil(this.atlas_size / this.tile_size);
    this.total_physical_tiles =
      this.physical_tiles_per_row * this.physical_tiles_per_row * MAX_NUM_TEXTURE_POOLS;
    this.cached_light_count = null;

    this.active_view_indices = [];
    this.active_shadow_indices = [];
    this.light_dirty = null;
    this.cached_meshlet_count = -1;
    this.cached_draw_count = -1;
    this.collect_shadow_lights = this.collect_shadow_lights.bind(this);

    this.lights_query = EntityManager.create_query([LightFragment]);

    this.shadow_culler = new ShadowCuller(
      null,
      /* additional_data */ {
        aabb_bounds: 0,
        object_instances: 0,
        entity_transforms: 0,
        frustum_meshlet_draw_args: 0,
        meshlet_buffer: 0,
        meshlet_count: 0,
        light_count: 0,
        vsm_settings: 0,
        light_view_buffer: 0,
        light_shadow_idx_buffer: 0,
        page_offset: 0,
        bitmask: 0,
        entity_index_lookup: 0,
        page_table: 0,
        entity_flags: 0,
        dirty_slices: 0,
      }
    );

    AdaptiveSparseVirtualShadowMaps.all_instances.push(this);
  }

  collect_shadow_lights(chunk, flags, counts) {
    const lights = chunk.get_fragment_view(LightFragment);
    for (let i = 0; i < DEFAULT_CHUNK_CAPACITY; i += counts[i] || 1) {
      if (!(flags[i] & EntityFlags.ALIVE) || !lights.shadow_casting[i] || !lights.active[i]) {
        continue;
      }

      const index = lights.shadow_index[i];
      const view = lights.view_index[i];
      if (index < 0 || index >= this.cached_light_count || view < 0) continue;
      if (this.active_view_indices[index] !== view) {
        this.active_view_indices[index] = view;
        this.mapping_changed = true;
      }
      this.active_shadow_indices[index] = index;
      this.light_dirty[index] = Number(this.geometry_changed || lights.shadows_dirty[i] > 0);
    }
  }

  add_passes(
    render_graph,
    {
      depth_texture,
      motion_emissive_texture,
      entity_flags,
      aabb_bounds,
      dense_lights_buffer,
      transforms_buffer,
      object_instances,
      frustum_meshlet_draw_args,
      meshlet_buffer,
      meshlet_vertex_buffer,
      meshlet_triangle_buffer,
      entity_index_lookup,
      visibility_entity_image,
      visibility_surface_image,
      meshlet_draw_count,
      frustum_culler,
      force_recreate = false,
      debug_view = null,
      draw_count,
    }
  ) {
    const max_light_count = LightFragment.total_shadow_casting_lights;

    const adjusted_light_count = Math.max(max_light_count, 1);
    if (this.cached_light_count !== max_light_count) {
      this.cached_light_count = max_light_count;
      force_recreate = true;
      this.light_dirty = new Uint32Array(adjusted_light_count);
      this.active_view_indices.length = max_light_count;
      this.active_shadow_indices.length = max_light_count;
    }

    this.mapping_changed = false;
    this.geometry_changed =
      this.cached_meshlet_count !== meshlet_draw_count || this.cached_draw_count !== draw_count;
    this.cached_meshlet_count = meshlet_draw_count;
    this.cached_draw_count = draw_count;
    this.lights_query.for_each_chunk(this.collect_shadow_lights);
    force_recreate ||= this.mapping_changed;
    const all_lights_dirty = this.light_dirty.every(Boolean);

    if (force_recreate) {
      light_view_buf_config.raw_data = new Uint32Array(
        max_light_count ? this.active_view_indices : [0xffffffff]
      );
      light_shadow_idx_buf_config.raw_data = new Uint32Array(
        max_light_count ? this.active_shadow_indices : [0xffffffff]
      );
    }
    light_dirty_buf_config.size = adjusted_light_count;

    // Create / resize per-light view buffer
    light_view_buf_config.force = force_recreate;
    this.light_view_buf = render_graph.create_buffer(light_view_buf_config);

    // Create / resize per-light shadow index buffer
    light_shadow_idx_buf_config.force = force_recreate;
    this.light_shadow_idx_buf = render_graph.create_buffer(light_shadow_idx_buf_config);

    // Create / resize per-light shadows dirty buffer
    light_dirty_buf_config.force = force_recreate;
    this.light_dirty_buf = render_graph.create_buffer(light_dirty_buf_config);

    // Create / resize settings buffer
    settings_buf_config.force = force_recreate;
    this.settings_buf = render_graph.create_buffer(settings_buf_config);

    // Allocate one bitmask per light so tiles are tracked independently per-light
    this.bitmask_u32_stride = Math.ceil(this.total_virtual_tiles / 32); // words tper light (includes all LODs)
    this.bitmask_u32_count = this.bitmask_u32_stride * adjusted_light_count;

    bitmask_buf_config.size = this.bitmask_u32_count;
    bitmask_buf_config.force = force_recreate;
    this.bitmask_buf = render_graph.create_buffer(bitmask_buf_config);

    // Create Page Table storage texture
    page_table_config.width = this.virtual_tiles_per_row;
    page_table_config.height = this.virtual_tiles_per_row;
    page_table_config.depth = adjusted_light_count * this.max_lods;
    page_table_config.force = force_recreate;
    this.page_table = render_graph.create_image(page_table_config);

    // Create Page Offset storage texture (same dims as page table)
    page_offset_config.width = this.virtual_tiles_per_row;
    page_offset_config.height = this.virtual_tiles_per_row;
    page_offset_config.depth = adjusted_light_count * this.max_lods;
    page_offset_config.force = force_recreate;
    this.page_offset = render_graph.create_image(page_offset_config);

    eviction_counter_buf_config.size = 1; // 1 atomic u32
    eviction_counter_buf_config.force = force_recreate;
    this.eviction_counter_buf = render_graph.create_buffer(eviction_counter_buf_config);

    // Create / update the dummy render-target image
    dummy_depth_image_config.width = this.atlas_size;
    dummy_depth_image_config.height = this.atlas_size;
    dummy_depth_image_config.force = force_recreate;
    this.dummy_depth_image = render_graph.create_image(dummy_depth_image_config);

    // Create storage-buffer version of the atlas for race-free depth updates
    const total_pixels = this.atlas_size * this.atlas_size * MAX_NUM_TEXTURE_POOLS;
    shadow_atlas_buf_config.size = total_pixels;
    shadow_atlas_buf_config.force = force_recreate;
    shadow_atlas_buf_config.raw_data = null;
    if (force_recreate) {
      const shadow_atlas_raw = new Uint32Array(total_pixels);
      // Doing atomic min in shader so we need to fill with max uint
      shadow_atlas_raw.fill(0);
      shadow_atlas_buf_config.raw_data = shadow_atlas_raw;
    }
    this.shadow_atlas_buf = render_graph.create_buffer(shadow_atlas_buf_config);

    // Create dirty slices buffer
    dirty_slices_buf_config.size = adjusted_light_count * this.max_lods;
    dirty_slices_buf_config.force = force_recreate;
    this.dirty_slices = render_graph.create_buffer(dirty_slices_buf_config);

    const slice_count = adjusted_light_count * this.max_lods;
    const tiles_per_slice = this.virtual_tiles_per_row * this.virtual_tiles_per_row;

    // Each slice owns a fixed segment containing vec2(tile_index, pte) entries.
    dirty_tile_list_buf_config.size = slice_count * tiles_per_slice * 2;
    dirty_tile_list_buf_config.force = force_recreate;
    this.dirty_tile_list = render_graph.create_buffer(dirty_tile_list_buf_config);

    // Three u32 values per slice, matching DispatchWorkgroupsIndirect arguments.
    dirty_tile_dispatch_args_buf_config.size = slice_count * 3;
    dirty_tile_dispatch_args_buf_config.force = force_recreate;
    this.dirty_tile_dispatch_args = render_graph.create_buffer(dirty_tile_dispatch_args_buf_config);

    // Create LRU ring buffer
    lru_buf_config.raw_data = null;
    if (force_recreate) {
      // Slot 0 is used as the head pointer for the atomic ring-buffer.
      const lru_raw = new Uint32Array(this.total_physical_tiles + 1);
      lru_raw[0] = 0; // head pointer starts at 0
      for (let i = 0; i < this.total_physical_tiles; i++) {
        lru_raw[i + 1] = i; // physical page id
      }
      lru_buf_config.raw_data = lru_raw;
    }
    lru_buf_config.force = force_recreate;
    this.lru_buf = render_graph.create_buffer(lru_buf_config);

    this.debug_transforms_buffer = transforms_buffer;
    this.debug_object_instances = object_instances;
    this.debug_entity_index_lookup = entity_index_lookup;
    this.debug_visibility_entity_image = visibility_entity_image;
    this.debug_visibility_surface_image = visibility_surface_image;

    if (this.cached_light_count === 0) {
      return;
    }

    const light_uniforms = this._setup_light_draw_uniforms(
      render_graph,
      adjusted_light_count,
      this.max_lods
    );

    // ────────────────────────────────────────────────────────────────
    // Clear Shadow Atlas Targets
    // ────────────────────────────────────────────────────────────────

    // ────────────────────────────────────────────────────────────────
    // VSM Setup Pass
    // ────────────────────────────────────────────────────────────────
    render_graph.add_pass("as_vsm_init", RenderPassFlags.GraphLocal, {}, (graph, frame_data) => {
      graph.get_physical_buffer(this.light_dirty_buf).write_raw(this.light_dirty);
      const settings = graph.get_physical_buffer(this.settings_buf);
      settings.write_raw(
        new Float32Array([
          this.tile_size, // tile_size
          this.virtual_dim, // virtual_dim
          this.virtual_tiles_per_row, // virtual_tiles_per_row
          this.atlas_size, // atlas_size
          this.physical_tiles_per_row, // physical_tiles_per_row
          this.max_lods, // max_lod
          MAX_NUM_TEXTURE_POOLS, // max_physical_pools
          this.clip0_extent, // clip0_extent
        ])
      );
    });

    // ────────────────────────────────────────────────────────────────
    // Screen-space Feedback
    // ────────────────────────────────────────────────────────────────
    render_graph.add_pass(
      "as_vsm_feedback",
      RenderPassFlags.Compute,
      {
        inputs: [
          depth_texture,
          this.settings_buf,
          this.bitmask_buf,
          this.light_view_buf,
          this.light_shadow_idx_buf,
          dense_lights_buffer,
          this.page_table,
          motion_emissive_texture,
        ],
        outputs: [this.bitmask_buf, this.page_table],
        shader_setup: feedback_shader_setup,
      },
      (graph, frame_data) => {
        const pass = graph.get_physical_pass(frame_data.current_pass);
        const depth_img = graph.get_physical_image(depth_texture);
        const w = depth_img.config.width;
        const h = depth_img.config.height;
        pass.dispatch(Math.ceil(w / 8), Math.ceil(h / 8), adjusted_light_count);
      }
    );

    render_graph.add_pass(
      "as_vsm_reset_dirty_tile_dispatch",
      RenderPassFlags.Compute,
      {
        inputs: [this.dirty_tile_dispatch_args],
        outputs: [this.dirty_tile_dispatch_args],
        shader_setup: reset_dirty_tile_dispatch_shader_setup,
      },
      (graph, frame_data) => {
        const pass = graph.get_physical_pass(frame_data.current_pass);
        pass.dispatch(Math.ceil(slice_count / 256), 1, 1);
      }
    );

    // ────────────────────────────────────────────────────────────────
    // Evict tiles that were not referenced this frame
    // ────────────────────────────────────────────────────────────────
    render_graph.add_pass(
      "as_vsm_evict_unused_tiles",
      RenderPassFlags.Compute,
      {
        inputs: [
          this.page_table,
          this.lru_buf,
          this.settings_buf,
          this.bitmask_buf,
          this.light_shadow_idx_buf,
          dense_lights_buffer,
          this.eviction_counter_buf,
          this.page_offset,
          this.light_view_buf,
        ],
        outputs: [this.page_table, this.eviction_counter_buf],
        shader_setup: evict_unused_tiles_shader_setup,
      },
      (graph, frame_data) => {
        const pass = graph.get_physical_pass(frame_data.current_pass);
        const pt_image = graph.get_physical_image(this.page_table);
        const x_groups = Math.ceil(pt_image.config.width / 8);
        const y_groups = Math.ceil(pt_image.config.height / 8);
        const z_groups = Math.ceil(pt_image.config.depth / 4);
        pass.dispatch(x_groups, y_groups, z_groups);
      }
    );

    // ────────────────────────────────────────────────────────────────
    // Page-table update (allocate physical pages for requested tiles)
    //   Must run BEFORE raster passes so they render into up-to-date atlas pages.
    // ────────────────────────────────────────────────────────────────
    render_graph.add_pass(
      "as_vsm_update_page_table",
      RenderPassFlags.Compute,
      {
        inputs: [
          this.lru_buf,
          this.page_table,
          this.light_shadow_idx_buf,
          this.light_view_buf,
          this.settings_buf,
          this.bitmask_buf,
          this.light_dirty_buf,
          this.eviction_counter_buf,
          this.page_offset,
        ],
        outputs: [this.page_table, this.page_offset, this.eviction_counter_buf],
        shader_setup: page_table_update_shader_setup,
      },
      (graph, frame_data) => {
        const pass = graph.get_physical_pass(frame_data.current_pass);
        pass.dispatch(Math.ceil(this.bitmask_u32_count / 256), 1, 1);
      }
    );

    // ────────────────────────────────────────────────────────────────
    // Shadow Culling Pass
    // ────────────────────────────────────────────────────────────────

    {
      this.shadow_culler.reset();
      this.shadow_culler.set_previous_culler(frustum_culler);

      this.shadow_culler.additional_data.aabb_bounds = aabb_bounds;
      this.shadow_culler.additional_data.object_instances = object_instances;
      this.shadow_culler.additional_data.entity_transforms = transforms_buffer;
      this.shadow_culler.additional_data.frustum_meshlet_draw_args = frustum_meshlet_draw_args;
      this.shadow_culler.additional_data.meshlet_buffer = meshlet_buffer;
      this.shadow_culler.additional_data.meshlet_count = meshlet_draw_count;
      this.shadow_culler.additional_data.light_count = this.cached_light_count;
      this.shadow_culler.additional_data.vsm_settings = this.settings_buf;
      this.shadow_culler.additional_data.page_table = this.page_table;
      this.shadow_culler.additional_data.page_offset = this.page_offset;
      this.shadow_culler.additional_data.entity_flags = entity_flags;
      this.shadow_culler.additional_data.bitmask = this.bitmask_buf;
      this.shadow_culler.additional_data.dirty_slices = this.dirty_slices;
      this.shadow_culler.additional_data.entity_index_lookup = entity_index_lookup;

      for (
        let active_view_index = 0;
        active_view_index < this.active_view_indices.length;
        ++active_view_index
      ) {
        const view_index = this.active_view_indices[active_view_index];

        const view_data = SharedViewBuffer.get_view_data(view_index);
        const clipmap_count = view_data.clipmap_count || 1;

        for (let clipmap_index = 0; clipmap_index < clipmap_count; ++clipmap_index) {
          this.shadow_culler.register_view(
            render_graph,
            draw_count,
            view_index,
            clipmap_index,
            active_view_index,
            force_recreate
          );
        }
      }

      this.shadow_culler.init_views(render_graph, draw_count);
      this.shadow_culler.init_visibility(render_graph, draw_count);
      this.shadow_culler.submit_cull(render_graph, draw_count, all_lights_dirty);
    }

    render_graph.add_pass(
      "as_vsm_compact_dirty_tiles",
      RenderPassFlags.Compute,
      {
        inputs: [
          this.page_table,
          this.settings_buf,
          this.dirty_tile_list,
          this.dirty_tile_dispatch_args,
        ],
        outputs: [this.dirty_tile_list, this.dirty_tile_dispatch_args],
        shader_setup: compact_dirty_tiles_shader_setup,
      },
      (graph, frame_data) => {
        const pass = graph.get_physical_pass(frame_data.current_pass);
        const pt_image = graph.get_physical_image(this.page_table);
        pass.dispatch(
          Math.ceil(pt_image.config.width / 8),
          Math.ceil(pt_image.config.height / 8),
          pt_image.config.depth
        );
      }
    );

    // ────────────────────────────────────────────────────────────────
    // Raster shadow casters for each requested tile
    // ────────────────────────────────────────────────────────────────

    let glyph_indices, glyph_data, font_page, ui_data;
    const buckets = RenderTaskQueue.get_visibility_all_buckets();
    for (let i = 0; i < buckets.length; ++i) {
      if (buckets[i].template_name !== text_template_name) continue;
      const material = Material.get(buckets[i].representative_material_id);
      glyph_indices = render_graph.register_buffer(
        material.storage_data.get("ui_text_glyphs").config.name
      );
      glyph_data = render_graph.register_buffer(
        material.storage_data.get("font_glyph_data").config.name
      );
      font_page = render_graph.register_image(
        material.texture_data.get("font_page_texture").config.name
      );
      ui_data = render_graph.register_buffer(material.storage_data.get("ui_data").config.name);
      break;
    }

    for (let light_idx = 0; light_idx < adjusted_light_count; light_idx++) {
      const view_index = this.active_view_indices[light_idx];
      const view_data = SharedViewBuffer.get_view_data(view_index);
      const clipmap_count = view_data.clipmap_count || 1;

      // Match culler registration: unused clipmaps have no current-frame buffers.
      for (let c = 0; c < clipmap_count; c++) {
        const dirty_meshlet_list = this.shadow_culler.get_dirty_shadow_meshlet_list(view_index, c);
        const dirty_meshlet_draw_args = this.shadow_culler.get_dirty_shadow_meshlet_draw_args(
          view_index,
          c
        );

        if (!dirty_meshlet_list || !dirty_meshlet_draw_args) {
          continue;
        }

        const light_uniform = light_uniforms[light_idx * this.max_lods + c];

        const inputs = [
          transforms_buffer,
          dirty_meshlet_list,
          meshlet_buffer,
          meshlet_vertex_buffer,
          meshlet_triangle_buffer,
          this.settings_buf,
          light_uniform,
        ];
        if (font_page !== undefined) inputs.push(glyph_indices, glyph_data, font_page, ui_data);

        render_graph.add_pass(
          `as_vsm_render_${font_page === undefined ? "opaque" : "text"}_light_${light_idx}_c${c}`,
          RenderPassFlags.Graphics,
          {
            inputs,
            outputs: [this.dummy_depth_image],
            shader_setup: font_page === undefined ? render_shader_setup : text_render_shader_setup,
          },
          (graph, frame_data) => {
            const pass = graph.get_physical_pass(frame_data.current_pass);
            const dirty_meshlet_draw_args_phys = graph.get_physical_buffer(dirty_meshlet_draw_args);
            if (dirty_meshlet_draw_args_phys) {
              pass.pass.drawIndirect(dirty_meshlet_draw_args_phys.buffer, 0);
            }
          }
        );

        render_graph.add_pass(
          `as_vsm_resolve_light_${light_idx}_c${c}`,
          RenderPassFlags.Compute,
          {
            inputs: [
              this.dummy_depth_image,
              this.shadow_atlas_buf,
              this.settings_buf,
              light_uniform,
              this.light_view_buf,
              this.light_shadow_idx_buf,
              this.dirty_tile_list,
              this.dirty_tile_dispatch_args,
            ],
            outputs: [this.shadow_atlas_buf],
            shader_setup: resolve_depth_to_atlas_shader_setup,
          },
          (graph, frame_data) => {
            const pass = graph.get_physical_pass(frame_data.current_pass);
            const dispatch_args = graph.get_physical_buffer(this.dirty_tile_dispatch_args);
            const shadow_idx = this.active_shadow_indices[light_idx];
            const slice_index = shadow_idx * this.max_lods + c;
            pass.dispatch_indirect(dispatch_args, slice_index * 3 * Uint32Array.BYTES_PER_ELEMENT);
          }
        );
      }
    }

    // Debug AS-VSM views
    if (debug_view !== DebugDrawType.None) {
      this.add_debug_passes(
        render_graph,
        force_recreate,
        debug_view,
        depth_texture,
        motion_emissive_texture
      );
    }

    // ────────────────────────────────────────────────────────────────
    // Clear dirty tile flags
    // ────────────────────────────────────────────────────────────────
    render_graph.add_pass(
      "as_vsm_clear_dirty_tile_flags",
      RenderPassFlags.Compute,
      {
        inputs: [this.page_table],
        outputs: [this.page_table],
        shader_setup: clear_tile_flags_shader_setup,
      },
      (graph, frame_data) => {
        const pass = graph.get_physical_pass(frame_data.current_pass);
        const pt_image = graph.get_physical_image(this.page_table);
        const dispatch_x = Math.ceil(pt_image.config.width / 16);
        const dispatch_y = Math.ceil(pt_image.config.height / 16);
        pass.dispatch(dispatch_x, dispatch_y, pt_image.config.depth);
      }
    );

    // ────────────────────────────────────────────────────────────────
    // VSM post-update pass
    // ────────────────────────────────────────────────────────────────
    render_graph.add_pass(
      "as_vsm_post_update",
      RenderPassFlags.GraphLocal,
      {},
      (graph, frame_data) => {
        // Clear bitmask buffer – zero all words for every light
        const bitmask = graph.get_physical_buffer(this.bitmask_buf);
        const bitmask_raw = new Uint32Array(this.bitmask_u32_count);
        bitmask.write_raw(bitmask_raw);
      }
    );
  }

  #light_draw_uniforms = [];
  _setup_light_draw_uniforms(render_graph, lights_count, clipmap_levels) {
    this.#light_draw_uniforms.length = 0;
    let uniforms_dirty = false;

    const total = lights_count * clipmap_levels;

    if (light_draw_uniform_configs.length < total) {
      light_draw_uniform_configs.length = total;
    }

    for (let light_idx = 0; light_idx < lights_count; light_idx++) {
      for (let c = 0; c < clipmap_levels; c++) {
        const idx = light_idx * clipmap_levels + c;

        let config = light_draw_uniform_configs[idx];
        if (!config || config.raw_data[0] !== light_idx || config.raw_data[1] !== c) {
          config = {
            name: `light_draw_uniform_${light_idx}_${c}`,
            raw_data: new Uint32Array(4),
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          };
          light_draw_uniform_configs[idx] = config;
          uniforms_dirty = true;
        }
        const data = config.raw_data;
        const view_index = this.active_view_indices[light_idx] ?? 0xffffffff;
        const shadow_index = this.active_shadow_indices[light_idx] ?? 0xffffffff;
        if (
          data[0] !== light_idx ||
          data[1] !== c ||
          data[2] !== view_index ||
          data[3] !== shadow_index
        ) {
          data[0] = light_idx;
          data[1] = c;
          data[2] = view_index;
          data[3] = shadow_index;
          uniforms_dirty = true;
        }

        const light_buf = render_graph.create_buffer(config);
        this.#light_draw_uniforms.push(light_buf);
      }
    }

    // Per-draw indices remove two storage bindings and repeated vertex-stage
    // lookups. Upload changed mappings explicitly because buffers persist.
    if (uniforms_dirty) {
      render_graph.add_pass(
        "as_vsm_upload_light_draw_uniforms",
        RenderPassFlags.GraphLocal,
        // Declare writes so uniforms are realized even when no shadow draw uses them.
        { outputs: this.#light_draw_uniforms },
        (graph) => {
          for (let idx = 0; idx < this.#light_draw_uniforms.length; idx++) {
            graph
              .get_physical_buffer(this.#light_draw_uniforms[idx])
              .write_raw(light_draw_uniform_configs[idx].raw_data);
          }
        }
      );
    }

    return this.#light_draw_uniforms;
  }

  #debug_dirty_shadow_meshlet_params = [];
  add_debug_passes(
    render_graph,
    force_recreate,
    debug_view,
    depth_texture,
    motion_emissive_texture
  ) {
    const renderer = Renderer.get();
    const image_extent = renderer.render_resolution;
    // Debug AS-VSM views
    if (debug_view === DebugDrawType.ASVSM_ShadowAtlas) {
      debug_shadow_atlas_config.width = image_extent.width;
      debug_shadow_atlas_config.height = image_extent.height;
      debug_shadow_atlas_config.force = force_recreate;
      this.debug_shadow_atlas_image = render_graph.create_image(debug_shadow_atlas_config);
      render_graph.add_pass(
        "debug_shadow_atlas_pass",
        RenderPassFlags.Graphics,
        {
          inputs: [this.shadow_atlas_buf, this.settings_buf],
          outputs: [this.debug_shadow_atlas_image],
          shader_setup: debug_shadow_atlas_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          draw_quad(pass);
        }
      );
    }
    if (debug_view === DebugDrawType.ASVSM_ShadowPageTable) {
      debug_page_table_config.width = page_table_config.width;
      debug_page_table_config.height = page_table_config.height;
      debug_page_table_config.force = force_recreate;
      this.debug_page_table_image = render_graph.create_image(debug_page_table_config);
      render_graph.add_pass(
        "debug_page_table_pass",
        RenderPassFlags.Graphics,
        {
          inputs: [this.page_table, this.settings_buf],
          outputs: [this.debug_page_table_image],
          shader_setup: debug_page_table_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          // make sure we cover the full image before drawing the quad
          pass.pass.setViewport(0, 0, page_table_config.width, page_table_config.height, 0, 1);
          draw_quad(pass);
        }
      );
    }
    if (debug_view === DebugDrawType.ASVSM_TileOverlay) {
      debug_tile_overlay_config.width = image_extent.width;
      debug_tile_overlay_config.height = image_extent.height;
      debug_tile_overlay_config.force = force_recreate;
      this.debug_tile_overlay_image = render_graph.create_image(debug_tile_overlay_config);

      render_graph.add_pass(
        "debug_tile_overlay_pass",
        RenderPassFlags.Graphics,
        {
          inputs: [
            this.page_table,
            depth_texture,
            this.settings_buf,
            this.light_view_buf,
            this.shadow_atlas_buf,
            this.page_offset,
            motion_emissive_texture,
            this.debug_visibility_entity_image,
            this.debug_visibility_surface_image,
          ],
          outputs: [this.debug_tile_overlay_image],
          shader_setup: debug_tile_overlay_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          draw_quad(pass);
        }
      );
    }
    if (debug_view === DebugDrawType.ASVSM_TileRenderOutput) {
      debug_tile_render_output_config.width = image_extent.width;
      debug_tile_render_output_config.height = image_extent.height;
      debug_tile_render_output_config.force = force_recreate;
      this.debug_tile_render_output_image = render_graph.create_image(
        debug_tile_render_output_config
      );

      render_graph.add_pass(
        "debug_tile_render_output_pass",
        RenderPassFlags.Graphics,
        {
          inputs: [this.dummy_depth_image],
          outputs: [this.debug_tile_render_output_image],
          shader_setup: debug_tile_render_output_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          draw_quad(pass);
        }
      );
    }
    if (debug_view === DebugDrawType.ASVSM_DirtyTiles) {
      debug_dirty_tiles_config.width = image_extent.width;
      debug_dirty_tiles_config.height = image_extent.height;
      debug_dirty_tiles_config.force = force_recreate;
      this.debug_dirty_tiles_image = render_graph.create_image(debug_dirty_tiles_config);

      render_graph.add_pass(
        "debug_dirty_tiles_pass",
        RenderPassFlags.Graphics,
        {
          inputs: [
            this.page_table,
            depth_texture,
            this.settings_buf,
            this.light_view_buf,
            this.shadow_atlas_buf,
            this.page_offset,
            motion_emissive_texture,
            this.debug_visibility_entity_image,
            this.debug_visibility_surface_image,
          ],
          outputs: [this.debug_dirty_tiles_image],
          shader_setup: debug_dirty_tiles_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          draw_quad(pass);
        }
      );
    }
    if (debug_view === DebugDrawType.ASVSM_DirtyShadowMeshlets) {
      if (this.active_view_indices.length <= 0) {
        return;
      }

      debug_dirty_shadow_meshlets_config.width = image_extent.width;
      debug_dirty_shadow_meshlets_config.height = image_extent.height;
      debug_dirty_shadow_meshlets_config.force = force_recreate;
      this.debug_dirty_shadow_meshlets_image = render_graph.create_image(
        debug_dirty_shadow_meshlets_config
      );

      render_graph.add_pass(
        "debug_dirty_shadow_meshlets_clear_pass",
        RenderPassFlags.Graphics,
        {
          outputs: [this.debug_dirty_shadow_meshlets_image],
          b_skip_pass_pipeline_setup: true,
          b_skip_pass_bind_group_setup: true,
        },
        (graph, frame_data) => {}
      );

      const debug_view_index = this.active_view_indices[0];
      const clipmap_count = SharedViewBuffer.get_view_data(debug_view_index)?.clipmap_count || 1;

      if (this.#debug_dirty_shadow_meshlet_params.length < clipmap_count) {
        this.#debug_dirty_shadow_meshlet_params.length = clipmap_count;
      }

      const base_params = render_graph.create_buffer({
        name: "debug_dirty_shadow_meshlet_params_base",
        raw_data: new Uint32Array([0xffffffff, 0, 0, 0]),
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      render_graph.add_pass(
        "debug_dirty_shadow_meshlets_base_pass",
        RenderPassFlags.Compute,
        {
          inputs: [
            this.debug_dirty_shadow_meshlets_image,
            depth_texture,
            this.debug_visibility_entity_image,
            this.debug_visibility_surface_image,
            this.settings_buf,
            this.light_view_buf,
            this.debug_transforms_buffer,
            this.debug_object_instances,
            this.debug_entity_index_lookup,
            this.shadow_culler.get_dirty_shadow_meshlet_list(debug_view_index, 0),
            this.shadow_culler.get_dirty_shadow_meshlet_draw_args(debug_view_index, 0),
            base_params,
          ],
          outputs: [this.debug_dirty_shadow_meshlets_image],
          shader_setup: debug_dirty_shadow_meshlets_shader_setup,
        },
        (graph, frame_data) => {
          const pass = graph.get_physical_pass(frame_data.current_pass);
          pass.dispatch(Math.ceil(image_extent.width / 8), Math.ceil(image_extent.height / 8), 1);
        }
      );

      for (let clipmap_index = 0; clipmap_index < clipmap_count; ++clipmap_index) {
        const dirty_meshlet_list = this.shadow_culler.get_dirty_shadow_meshlet_list(
          debug_view_index,
          clipmap_index
        );
        const dirty_meshlet_draw_args = this.shadow_culler.get_dirty_shadow_meshlet_draw_args(
          debug_view_index,
          clipmap_index
        );

        this.#debug_dirty_shadow_meshlet_params[clipmap_index] = render_graph.create_buffer({
          name: `debug_dirty_shadow_meshlet_params_${clipmap_index}`,
          raw_data: new Uint32Array([clipmap_index, 0, 0, 0]),
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        render_graph.add_pass(
          `debug_dirty_shadow_meshlets_pass_clipmap_${clipmap_index}`,
          RenderPassFlags.Compute,
          {
            inputs: [
              this.debug_dirty_shadow_meshlets_image,
              depth_texture,
              this.debug_visibility_entity_image,
              this.debug_visibility_surface_image,
              this.settings_buf,
              this.light_view_buf,
              this.debug_transforms_buffer,
              this.debug_object_instances,
              this.debug_entity_index_lookup,
              dirty_meshlet_list,
              dirty_meshlet_draw_args,
              this.#debug_dirty_shadow_meshlet_params[clipmap_index],
            ],
            outputs: [this.debug_dirty_shadow_meshlets_image],
            shader_setup: debug_dirty_shadow_meshlets_shader_setup,
          },
          (graph, frame_data) => {
            graph
              .get_physical_buffer(this.#debug_dirty_shadow_meshlet_params[clipmap_index])
              .write(new Uint32Array([clipmap_index, 0, 0, 0]));
            const pass = graph.get_physical_pass(frame_data.current_pass);
            pass.dispatch(Math.ceil(image_extent.width / 8), Math.ceil(image_extent.height / 8), 1);
          }
        );
      }
    }
  }
}
