import { MATERIAL_PARAMS_SIZE } from "../material_allocation_table.js";
import { BVH } from "../../acceleration/bvh.js";
import { ChunkDispatch } from "../../core/ecs/solar/chunk_dispatch.js";
import { LightFragment } from "../../core/ecs/fragments/light_fragment.js";
import { RenderPassFlags } from "../renderer_types.js";
import { register_material_buffers, register_texture_pools } from "../render_graph_utils.js";

const COMPUTE_WORKGROUP_SIZE = 128;
export const EMISSIVE_LIGHT_WORD_STRIDE = 16;
const LIGHT_LIST_HEADER_WORD_COUNT = 4;
const EMPTY_LIGHT_LIST_HEADER = new Uint32Array(LIGHT_LIST_HEADER_WORD_COUNT);

const compact_lights_shader_setup = {
  pipeline_shaders: {
    compute: { path: "system_compute/compact_lights.wgsl" },
  },
};

const compact_emissive_lights_shader_setup = {
  pipeline_shaders: {
    compute: { path: "system_compute/compact_emissive_lights.wgsl" },
  },
};

const scan_emissive_materials_shader_setup = {
  pipeline_shaders: { compute: { path: "system_compute/scan_emissive_materials.wgsl" } },
};
const prepare_emissive_light_instances_shader_setup = {
  pipeline_shaders: {
    compute: { path: "system_compute/prepare_emissive_light_instances.wgsl" },
  },
};

/**
 * ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║                         LIGHT SAMPLING PIPELINE                             ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║ Builds the frame's shared analytic and emissive light lists once, keeping  ║
 * ║ every lighting consumer on the same compact scene-light representation.     ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝
 */
export class LightSamplingPipeline {
  add_passes(
    render_graph,
    {
      lights,
      occupied_bases,
      light_capacity,
      max_emissive_lights,
      tlas_bvh2_bounds,
      tlas_bvh_info,
      blas_directory,
      index_buffer,
      entity_transforms,
      entity_index_lookup,
      force_recreate = false,
    }
  ) {
    const dense_lights = render_graph.create_buffer({
      name: "dense_lights",
      size: Math.max(LIGHT_LIST_HEADER_WORD_COUNT, light_capacity + LIGHT_LIST_HEADER_WORD_COUNT),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      force: force_recreate,
    });
    const emissive_lights = render_graph.create_buffer({
      name: "emissive_lights",
      size:
        LIGHT_LIST_HEADER_WORD_COUNT +
        Math.max(1, Math.floor(max_emissive_lights)) * EMISSIVE_LIGHT_WORD_STRIDE,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      force: force_recreate,
    });

    const material_buffers = register_material_buffers(render_graph);
    const texture_pools = register_texture_pools(render_graph);

    // Pack the two instance lookups into one binding to keep compaction within
    // 10 storage buffers, including globals. This costs one dispatch and 8 bytes
    // per primitive slot; the graph reuses the allocation until capacity grows.
    const primitive_slot_capacity = Math.floor(
      render_graph.get_resource_config(entity_index_lookup).size / 4
    );
    const light_chunks = ChunkDispatch.lights.update(LightFragment);
    const light_bases = render_graph.register_buffer(light_chunks.name);
    const emissive_light_instances = render_graph.create_buffer({
      name: "emissive_light_instances",
      size: Math.max(1, primitive_slot_capacity) * 2,
      usage: GPUBufferUsage.STORAGE,
      force: force_recreate,
    });

    render_graph.add_pass(
      "scan_emissive_materials",
      RenderPassFlags.Compute,
      {
        shader_setup: scan_emissive_materials_shader_setup,
        inputs: [material_buffers.params_gpu_buffer, emissive_lights],
        outputs: [emissive_lights],
      },
      (graph, frame_data) => {
        graph.get_physical_buffer(emissive_lights).write_raw(EMPTY_LIGHT_LIST_HEADER, 0);
        const material_count = Math.floor(graph.get_resource_config(material_buffers.params_gpu_buffer).size / (MATERIAL_PARAMS_SIZE * 4));
        graph.get_physical_pass(frame_data.current_pass).dispatch(Math.max(1, Math.ceil(material_count / COMPUTE_WORKGROUP_SIZE)), 1, 1);
      }
    );

    render_graph.add_pass(
      "prepare_emissive_light_instances",
      RenderPassFlags.Compute,
      {
        shader_setup: prepare_emissive_light_instances_shader_setup,
        inputs: [
          entity_index_lookup,
          material_buffers.material_offsets_buffer,
          emissive_light_instances,
          occupied_bases,
          emissive_lights,
        ],
        outputs: [emissive_light_instances],
      },
      (graph, frame_data) => {
        graph
          .get_physical_pass(frame_data.current_pass)
          .dispatch(ChunkDispatch.occupied.count, 1, 1);
      }
    );

    render_graph.add_pass(
      "compact_lights",
      RenderPassFlags.Compute,
      {
        shader_setup: compact_lights_shader_setup,
        inputs: [lights, dense_lights, light_bases],
        outputs: [dense_lights],
      },
      (graph, frame_data) => {
        graph.get_physical_buffer(dense_lights).write_raw(EMPTY_LIGHT_LIST_HEADER, 0);
        graph.get_physical_pass(frame_data.current_pass).dispatch(light_chunks.count, 1, 1);
      }
    );

    render_graph.add_pass(
      "compact_emissive_lights",
      RenderPassFlags.Compute,
      {
        shader_setup: compact_emissive_lights_shader_setup,
        inputs: [
          tlas_bvh2_bounds,
          tlas_bvh_info,
          blas_directory,
          index_buffer,
          entity_transforms,
          material_buffers.params_gpu_buffer,
          emissive_light_instances,
          material_buffers.material_palette_buffer,
          emissive_lights,
          texture_pools.albedo,
          texture_pools.emission,
        ],
        outputs: [emissive_lights],
      },
      (graph, frame_data) => {
        // TLAS leaves occupy the active slot domain, not the internal nodes or spare capacity.
        const slots = BVH.get_active_transform_slot_count();
        if (slots === 0) return;
        graph
          .get_physical_pass(frame_data.current_pass)
          .dispatch(Math.ceil(slots / COMPUTE_WORKGROUP_SIZE), 1, 1);
      }
    );

    return { dense_lights, emissive_lights };
  }
}
