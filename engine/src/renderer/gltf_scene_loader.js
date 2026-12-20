import { glTFLoader } from "../utility/gltf_loader.js";
import { load_meshlet_sidecar_async } from "./meshlet_runtime.js";
import { load_sbvh_sidecar_async } from "../acceleration/sbvh_sidecar.js";
import { Mesh } from "./mesh.js";
import { vec3, quat, mat4 } from "gl-matrix";
import { EntityManager } from "../core/ecs/entity.js";
import {
  delete_entity,
  spawn_mesh_entity,
  spawn_transform_entity,
} from "../core/ecs/entity_utils.js";

// ─────────────────────────────────────────────────────────────────────────────
// GLTF Scene Loader
// ─────────────────────────────────────────────────────────────────────────────
// Loads GLTF scenes and spawns entities with configurable loading strategies.
//
// Loading Modes:
// 1. Default (instanced): Creates instanced entities for meshes shared by multiple
//    nodes. Each instance stores its accumulated world transform from the hierarchy.
//
// 2. Single Mesh: Loads the entire GLTF as a single mesh entity. Useful for
//    simple models where you don't need per-mesh control.
//
// 3. Flat (no instancing): Creates one entity per unique mesh without instancing.
//    Simpler than default but may create more draw calls for repeated meshes.
// ─────────────────────────────────────────────────────────────────────────────

export class GLTFSceneLoader {
  /** A pooled root handle can be reused while an earlier load is still pending. */
  static #root_loads = new WeakMap();

  static #release_root(entity) {
    if (!GLTFSceneLoader.#root_loads.delete(entity)) return;

    const children = EntityManager.get_entity_children(entity);
    for (let i = 0; i < children.length; i++) {
      delete_entity(children[i], true);
    }
  }

  // ───────────────────────────────────────────────────────────────────────────
  // Mesh Cache - Stores unique meshes keyed by their GLTF path + mesh ID
  // ───────────────────────────────────────────────────────────────────────────
  static #mesh_cache = new Map();

  /** Keep only local TRS, parent indices and cached meshes, never source buffers or live entities. */
  static #hierarchies = new Map();
  static #cached_node_count = 0;
  static #node_budget = 65536;

  static #cache_hierarchy(key, nodes) {
    if (!nodes.length || nodes.length > this.#node_budget || this.#hierarchies.has(key)) return;

    while (this.#cached_node_count + nodes.length > this.#node_budget) {
      const oldest = this.#hierarchies.keys().next().value;
      this.#cached_node_count -= this.#hierarchies.get(oldest).length;
      this.#hierarchies.delete(oldest);
    }
    this.#hierarchies.set(key, nodes);
    this.#cached_node_count += nodes.length;
  }

  static #spawn_hierarchy(root, nodes) {
    const entities = [root];
    for (let i = 0; i < nodes.length; i++) {
      const { parent_index, position, rotation, scale, mesh } = nodes[i];
      const parent = entities[parent_index];
      entities.push(
        mesh
          ? spawn_mesh_entity(position, rotation, scale, mesh, 0, parent, [], true, 0)
          : spawn_transform_entity(position, rotation, scale, parent, 0)
      );
    }
    return entities;
  }

  /**
   * Gets or creates a mesh for a given GLTF node.
   * Uses caching to ensure unique meshes are only created once.
   *
   * @param {string} gltf_path - Path to the GLTF file
   * @param {Object} gltf_obj - The parsed GLTF object
   * @param {Object} node - The GLTF node containing the mesh reference
   * @returns {Mesh|null} The mesh object, or null if node has no mesh
   */
  static get_mesh_for_node(gltf_path, gltf_obj, node, mesh_variant = "") {
    if (!node || !node.mesh) return null;

    const gltf_mesh = node.mesh;
    const key = `${gltf_path}#${gltf_mesh.meshID}${mesh_variant}`;

    if (this.#mesh_cache.has(key)) {
      return this.#mesh_cache.get(key);
    }

    const mesh = Mesh.from_parsed_gltf_mesh(gltf_path, gltf_obj, gltf_mesh, mesh_variant);
    this.#mesh_cache.set(key, mesh);

    return mesh;
  }

  /**
   * Extracts the local TRS (translation, rotation, scale) from a GLTF node.
   *
   * @param {Object} node - The GLTF node
   * @returns {Object} Object containing { position, rotation, scale }
   */
  static get_node_local_transform(node) {
    return {
      position: node.translation
        ? vec3.fromValues(node.translation[0], node.translation[1], node.translation[2])
        : [0, 0, 0],
      rotation: node.rotation
        ? quat.fromValues(node.rotation[0], node.rotation[1], node.rotation[2], node.rotation[3])
        : [0, 0, 0, 1],
      scale: node.scale ? vec3.fromValues(node.scale[0], node.scale[1], node.scale[2]) : [1, 1, 1],
    };
  }

  /**
   * Computes the world transform for a node by walking up the parent chain.
   * This properly accumulates all ancestor transforms.
   *
   * @param {Object} node - The GLTF node
   * @returns {Object} Object containing { position, rotation, scale }
   */
  static compute_node_world_transform(node) {
    // ─────────────────────────────────────────────────────────────────────────
    // Build parent chain (root -> ... -> parent -> node)
    // ─────────────────────────────────────────────────────────────────────────
    const chain = [];
    let current = node;
    while (current) {
      chain.unshift(current);
      current = current._parent;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Accumulate transforms from root to node
    // ─────────────────────────────────────────────────────────────────────────
    let world_matrix = mat4.create();
    for (let i = 0; i < chain.length; i++) {
      const local = this.get_node_local_transform(chain[i]);
      const local_matrix = mat4.fromRotationTranslationScale(
        mat4.create(),
        local.rotation,
        local.position,
        local.scale
      );
      world_matrix = mat4.mul(mat4.create(), world_matrix, local_matrix);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Decompose the combined matrix back into TRS components
    // ─────────────────────────────────────────────────────────────────────────
    const position = mat4.getTranslation(vec3.create(), world_matrix);
    const rotation = mat4.getRotation(quat.create(), world_matrix);
    const scale = mat4.getScaling(vec3.create(), world_matrix);

    return { position, rotation, scale };
  }

  /**
   * Loads a GLTF scene and spawns entities.
   *
   * @param {string} gltf_path - Path to the GLTF file
   * @param {Array} position - Top-level position [x, y, z] for the scene root
   * @param {Array} rotation - Top-level rotation [x, y, z, w] quaternion for the scene root
   * @param {Array} scale - Top-level scale [x, y, z] for the scene root
   * @param {number|null} scene_index - Index of the GLTF scene to load (null = default)
   * @param {EntityHandle|null} parent_entity - Parent entity for the scene root
   * @param {Function|null} callback - Called with (root_entity, entities) when loading completes
   * @param {Object} options - Loading options
   * @returns {EntityHandle} The root/mesh entity (returned immediately, loading happens async)
   */
  static load_scene(
    gltf_path,
    position = [0, 0, 0],
    rotation = [0, 0, 0, 1],
    scale = [1, 1, 1],
    scene_index = null,
    parent_entity = null,
    callback = null,
    options = {}
  ) {
    const blend_material_mode = options.blend_material_mode;
    if (
      blend_material_mode !== undefined &&
      blend_material_mode !== "OPAQUE" &&
      blend_material_mode !== "MASK"
    ) {
      throw new Error(
        `GLTF blend_material_mode must be 'OPAQUE' or 'MASK', received '${blend_material_mode}'.`
      );
    }
    const mesh_variant = blend_material_mode
      ? `#blend_as_${blend_material_mode.toLowerCase()}`
      : "";

    // ─────────────────────────────────────────────────────────────────────────
    // INSTANCED/FLAT MODE: Create root entity and load scene hierarchy
    // ─────────────────────────────────────────────────────────────────────────
    const root_entity = spawn_transform_entity(position, rotation, scale, parent_entity);

    const load_token = {};
    this.#root_loads.set(root_entity, load_token);
    EntityManager.on_delete(this.#release_root);

    const hierarchy_key = JSON.stringify([gltf_path, scene_index, mesh_variant]);
    const cached = this.#hierarchies.get(hierarchy_key);
    if (cached) {
      queueMicrotask(() => {
        if (this.#root_loads.get(root_entity) !== load_token) return;
        const entities = this.#spawn_hierarchy(root_entity, cached);
        callback?.(root_entity, entities);
      });
      return root_entity;
    }

    void load_meshlet_sidecar_async(gltf_path);
    void load_sbvh_sidecar_async(gltf_path);

    const loader = new glTFLoader();
    loader.load(gltf_path, (gltf_obj) => {
      if (this.#root_loads.get(root_entity) !== load_token) return;

      if (blend_material_mode) {
        // Some conversion pipelines conservatively tag every material as BLEND. An
        // explicit scene override keeps those materials in the depth-writing path while
        // MASK still preserves cutout alpha for foliage, grates, lettering, and decals.
        for (const material of gltf_obj.materials ?? []) {
          if (material.alphaMode === "BLEND") {
            material.alphaMode = blend_material_mode;
          }
        }
      }

      const nodes = [];
      const scene_meshes = new Set();

      const scene_to_use =
        scene_index ?? gltf_obj.defaultScene ?? (gltf_obj.scenes.length > 0 ? 0 : null);
      const scene = scene_to_use !== null ? gltf_obj.scenes[scene_to_use] : null;
      const root_nodes = scene ? scene.nodes : gltf_obj.nodes;

      const collect_node = (node, parent_index) => {
        const local = this.get_node_local_transform(node);
        const mesh = this.get_mesh_for_node(gltf_path, gltf_obj, node, mesh_variant);
        if (mesh) scene_meshes.add(mesh);

        local.parent_index = parent_index;
        local.mesh = mesh;
        const index = nodes.push(local);
        for (const child of node.children ?? []) {
          collect_node(child, index);
        }
      };

      for (const node of root_nodes) {
        collect_node(node, 0);
      }
      const entities = this.#spawn_hierarchy(root_entity, nodes);

      void Promise.all(
        Array.from(scene_meshes, (mesh) => mesh.pending_gltf_build_promise).filter(Boolean)
      ).then(() => {
        for (const mesh of scene_meshes) {
          Mesh.finalize_prepared_gltf_mesh(mesh, gltf_obj);
        }

        this.#cache_hierarchy(hierarchy_key, nodes);
        if (callback && this.#root_loads.get(root_entity) === load_token) {
          callback(root_entity, entities);
        }
      });
    });

    return root_entity;
  }
}
