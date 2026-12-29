// ═══════════════════════════════════════════════════════════════════════════════
// BackroomsScene — Sundown samples
// ═══════════════════════════════════════════════════════════════════════════════

import { EntityManager } from "../../engine/src/core/ecs/entity.js";
import { Scene } from "../../engine/src/core/scene.js";
import { PostProcessStack } from "../../engine/src/renderer/post_process/post_process_stack.js";
import { TransformFragment } from "../../engine/src/core/ecs/fragments/transform_fragment.js";
import { FreeformArcballControlProcessor } from "../../engine/src/core/subsystems/freeform_arcball_control_processor.js";
import { LightFragment } from "../../engine/src/core/ecs/fragments/light_fragment.js";
import { LightType } from "../../engine/src/core/minimal.js";
import {
  Material,
  MaterialTemplate,
  StandardMaterial,
} from "../../engine/src/renderer/material.js";
import { Mesh } from "../../engine/src/renderer/mesh.js";
import { SharedEnvironmentData, SharedViewBuffer } from "../../engine/src/core/shared_data.js";
import { spawn_mesh_entity, delete_entity } from "../../engine/src/core/ecs/entity_utils.js";
import { log } from "../../engine/src/utility/logging.js";
import { quat } from "gl-matrix";

const ceiling_height = 3.12;
const bay_size = 6;

export class BackroomsScene extends Scene {
  name = "BackroomsScene";
  entities = [];
  geometry_batches = new Map();
  cube_mesh = null;
  flicker_material = null;
  fixed_lighting = new URLSearchParams(globalThis.location?.search).has("backrooms_replay");
  circuit_time = 0;
  circuit_dimmed = false;

  init(parent_context) {
    super.init(parent_context);

    this.entities.length = 0;
    this.geometry_batches.clear();
    this.circuit_time = 0;
    this.circuit_dimmed = false;

    const camera_control = this.add_layer(FreeformArcballControlProcessor);
    camera_control.move_speed = 3.2;
    camera_control.min_move_speed = 2.0;
    camera_control.max_move_speed = 24.0;
    camera_control.set_scene(this);

    SharedEnvironmentData.set_skydome("default_scene_skydome");

    const view_data = SharedViewBuffer.get_view_data(0);
    view_data.view_position = [2.65, 1.58, 5.4];
    view_data.view_rotation = quat.fromEuler(quat.create(), 0, 179.4, 0);
    view_data.near = 0.05;
    view_data.far = 180.0;

    const light_entity = EntityManager.create_entity([LightFragment]);
    this.entities.push(light_entity);

    const light_fragment_view = EntityManager.get_fragment(light_entity, LightFragment);
    light_fragment_view.type = LightType.DIRECTIONAL;
    light_fragment_view.color = [1.0, 1.0, 1.0]; // Warm daylight tint
    light_fragment_view.intensity = 0.0;
    light_fragment_view.position = [0.0, 5.0, -10.0];
    light_fragment_view.active = true;
    light_fragment_view.is_primary_sun = 1;

    this.cube_mesh = Mesh.cube();
    const materials = this.create_materials();

    this.create_room_network(materials);
    this.create_liminal_details(materials);
    this.flush_geometry_batches();

    const geometry_count = [...this.geometry_batches.values()].reduce(
      (count, batch) => count + batch.length,
      0
    );
    log(
      `[${this.name}] Initialized ${geometry_count} pieces in ` +
        `${this.geometry_batches.size} material batches.`
    );
  }

  update(delta_time) {
    super.update(delta_time);
    if (this.fixed_lighting) return;
    this.circuit_time = (this.circuit_time + delta_time) % 17;
    const dimmed =
      (this.circuit_time > 6 && this.circuit_time < 6.18) ||
      (this.circuit_time > 6.5 && this.circuit_time < 7.8);
    if (dimmed !== this.circuit_dimmed) {
      this.circuit_dimmed = dimmed;
      this.flicker_material.set_emission(dimmed ? 0.6 : 34);
    }
  }

  create_texture_config(name, path) {
    return {
      name,
      paths: [path],
      format: "rgba8unorm",
      dimension: "2d",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
      material_notifier: name,
    };
  }

  create_porcelain() {
    const surface = StandardMaterial.create(`backrooms_porcelain`);
    const texture = (channel) =>
      this.create_texture_config(
        `backrooms_porcelain_${channel}`,
        `example/textures/backrooms/porcelain_${channel}.ktx2`
      );
    surface.sample_albedo(texture("albedo"));
    surface.sample_normal(texture("normal"));
    surface.sample_roughness(texture("roughness"));
    surface.sample_ao(texture("ao"));
    surface.set_metallic(0);
    surface.set_specular(0.9);
    return surface;
  }

  create_materials() {
    const wallpaper = StandardMaterial.create("backrooms_wallpaper");
    wallpaper.sample_albedo(
      this.create_texture_config(
        "backrooms_wallpaper_albedo",
        "example/textures/backrooms/wallpaper_albedo.ktx2"
      )
    );
    wallpaper.set_roughness(0.88);
    wallpaper.set_metallic(0.0);
    wallpaper.set_specular(0.12);
    wallpaper.set_ao(0.82);
    wallpaper.set_tiling(1.0);

    const carpet = StandardMaterial.create("backrooms_damp_carpet");
    carpet.sample_albedo(
      this.create_texture_config(
        "backrooms_carpet_albedo",
        "example/textures/backrooms/carpet_albedo.ktx2"
      )
    );
    carpet.set_roughness(0.98);
    carpet.set_metallic(0.0);
    carpet.set_specular(0.04);
    carpet.set_ao(0.72);
    carpet.set_tiling(3.0);

    const ceiling = StandardMaterial.create("backrooms_acoustic_ceiling");
    ceiling.sample_albedo(
      this.create_texture_config(
        "backrooms_ceiling_albedo",
        "example/textures/backrooms/ceiling_tile_albedo.ktx2"
      )
    );
    ceiling.set_roughness(0.96);
    ceiling.set_metallic(0.0);
    ceiling.set_specular(0.05);
    ceiling.set_tiling(4.0);

    const baseboard = StandardMaterial.create("backrooms_baseboard");
    baseboard.set_albedo([0.285, 0.25, 0.11, 1.0]);
    baseboard.set_roughness(0.76);
    baseboard.set_metallic(0.02);

    const ceiling_grid = StandardMaterial.create("backrooms_ceiling_grid");
    ceiling_grid.set_albedo([0.47, 0.43, 0.25, 1.0]);
    ceiling_grid.set_roughness(0.64);
    ceiling_grid.set_metallic(0.18);

    const fluorescent = StandardMaterial.create("backrooms_fluorescent");
    fluorescent.set_albedo([1.0, 0.96, 0.68, 1.0]);
    fluorescent.set_emission(38.0);
    fluorescent.set_roughness(0.94);
    fluorescent.set_metallic(0.0);

    this.flicker_material = StandardMaterial.create("backrooms_flickering_fluorescent");
    this.flicker_material.set_albedo([0.92, 0.93, 0.64, 1.0]);
    this.flicker_material.set_emission(34.0);
    this.flicker_material.set_roughness(0.95);
    this.flicker_material.set_metallic(0.0);

    const dark_void = StandardMaterial.create("backrooms_unlit_void");
    dark_void.set_albedo([0.006, 0.007, 0.004, 1.0]);
    dark_void.set_roughness(0.99);
    dark_void.set_metallic(0.0);

    const vinyl = StandardMaterial.create("backrooms_aged_vinyl");
    vinyl.set_albedo([0.42, 0.255, 0.055, 1.0]);
    vinyl.set_roughness(0.58);
    vinyl.set_metallic(0.0);
    vinyl.set_specular(0.26);

    const metal = StandardMaterial.create("backrooms_tarnished_metal");
    metal.set_albedo([0.24, 0.235, 0.19, 1.0]);
    metal.set_roughness(0.62);
    metal.set_metallic(0.74);

    const plastic = StandardMaterial.create("backrooms_brown_plastic");
    plastic.set_albedo([0.105, 0.075, 0.035, 1.0]);
    plastic.set_roughness(0.72);
    plastic.set_metallic(0.0);

    const screen = StandardMaterial.create("backrooms_crt_screen");
    screen.set_albedo([0.055, 0.17, 0.09, 1.0]);
    screen.set_emission(4.2);
    screen.set_roughness(0.2);
    screen.set_metallic(0.05);

    const clock_face = StandardMaterial.create("backrooms_clock_face");
    clock_face.set_albedo([0.76, 0.71, 0.49, 1.0]);
    clock_face.set_roughness(0.86);
    clock_face.set_metallic(0.0);

    const damp_stain = StandardMaterial.create("backrooms_damp_stain");
    damp_stain.set_albedo([0.22, 0.17, 0.055, 1.0]);
    damp_stain.set_roughness(0.9);
    damp_stain.set_metallic(0.0);
    damp_stain.set_specular(0.12);

    const puddle = StandardMaterial.create("backrooms_standing_water");
    puddle.set_albedo([0.11, 0.095, 0.035, 1.0]);
    puddle.set_roughness(0.28);
    puddle.set_metallic(0.0);
    puddle.set_specular(0.72);

    const exit_sign = StandardMaterial.create("backrooms_exit_sign");
    exit_sign.set_albedo([0.09, 0.34, 0.12, 1.0]);
    exit_sign.set_emission(5.5);
    exit_sign.set_roughness(0.7);
    exit_sign.set_metallic(0.0);

    const false_daylight = StandardMaterial.create("backrooms_false_daylight");
    false_daylight.set_albedo([0.41, 0.65, 0.63, 1.0]);
    false_daylight.set_emission(2.4);
    false_daylight.set_roughness(0.88);
    false_daylight.set_metallic(0.0);

    // CC0: https://ambientcg.com/a/Tiles133A (NormalGL, roughness reduced for a wet glaze).
    const porcelain = this.create_porcelain();
    MaterialTemplate.create("backrooms_water", "backrooms_water.wgsl");
    const pool = Material.create("backrooms_pool", "backrooms_water");

    const skylight = StandardMaterial.create("backrooms_pool_skylight");
    skylight.set_albedo([0.8, 0.95, 1, 1]);
    skylight.set_emission(15);
    skylight.set_metallic(0);

    return {
      porcelain: porcelain.material_id,
      pool,
      skylight: skylight.material_id,
      wallpaper: wallpaper.material_id,
      carpet: carpet.material_id,
      ceiling: ceiling.material_id,
      baseboard: baseboard.material_id,
      ceiling_grid: ceiling_grid.material_id,
      fluorescent: fluorescent.material_id,
      flicker: this.flicker_material.material_id,
      dark_void: dark_void.material_id,
      vinyl: vinyl.material_id,
      metal: metal.material_id,
      plastic: plastic.material_id,
      screen: screen.material_id,
      clock_face: clock_face.material_id,
      damp_stain: damp_stain.material_id,
      puddle: puddle.material_id,
      exit_sign: exit_sign.material_id,
      false_daylight: false_daylight.material_id,
    };
  }

  queue_box(position, scale, material_id, rotation = [0, 0, 0, 1]) {
    let batch = this.geometry_batches.get(material_id);
    if (!batch) {
      batch = [];
      this.geometry_batches.set(material_id, batch);
    }
    batch.push({ position, rotation, scale });
  }

  flush_geometry_batches() {
    for (const [material_id, transforms] of this.geometry_batches) {
      if (transforms.length === 0) continue;

      const first = transforms[0];
      const entity = spawn_mesh_entity(
        first.position,
        first.rotation,
        first.scale,
        this.cube_mesh,
        material_id
      );
      EntityManager.set_entity_instance_count(entity, transforms.length);

      for (let i = 0; i < transforms.length; i++) {
        const transform = transforms[i];
        const transform_view = EntityManager.get_fragment(entity, TransformFragment, i);
        transform_view.position = transform.position;
        transform_view.rotation = transform.rotation;
        transform_view.scale = transform.scale;
      }

      this.entities.push(entity);
    }
  }

  create_room_network(materials) {
    this.create_drop_ceiling(materials);
    const walls = [
      ["x", -30, -42, 18],
      ["x", 30, -42, 18],
      ["z", -42, -30, 30],

      ["z", 0, -8.4, -3],
      ["z", 0, 0, 0.6],
      ["x", 0.6, -3.6, 0],
      ["x", 6, -8.4, 2.4],
      ["z", 2.4, 6, 10.8],
      ["z", -6, 4.2, 6],
      ["z", -6, -12, -3.6],
      ["x", -4.8, -6, -2.4],
      ["x", -12, -9.6, 3.6],
      ["z", 6, -18, -4.8],
      ["z", 8.4, -1.2, 12],
      ["x", -1.2, 8.4, 14.4],
      ["x", 12, 6, 12],

      ["x", 1.2, -19.2, -12],
      ["x", 1.2, -30, -21.6],
      ["x", 4.8, -25.2, -12],
      ["x", 4.8, -30, -27.6],
      ["z", -30, -6, 10.8],
      ["x", -6, -30, -25.2],
      ["z", -24, -12, -8.4],
      ["z", -24, -6, -1.2],
      ["x", -2.4, -24, -15.6],
      ["z", -18, -12, -6],
      ["x", -10.2, -18, -12],
      ["x", -12, -30, -20.4],
      ["z", -18, 7.2, 12],
      ["x", 7.8, -15.6, -6],
      ["x", 7.8, -28.8, -21.6],

      ["z", -30, -30, -21.6],
      ["z", -30, -19.2, -12],
      ["x", -24, -27.6, -21.6],
      ["z", -21.6, -24, -18],
      ["z", -12, -30, -26.4],
      ["z", -12, -24, -16.8],
      ["x", -18, -12, -7.2],
      ["z", -3.6, -30, -22.2],
      ["x", -22.2, -3.6, 3.6],
      ["x", -16.2, -3.6, 6],

      ["x", -24, 4.8, 15.6],
      ["z", 9.6, -24, -14.4],
      ["z", 13.2, -20.4, -4.8],
      ["x", -9.6, 13.2, 18],
      ["z", 13.2, 2.4, 8.4],
      ["z", 14.4, 12, 26.4],
      ["x", 18, 8.4, 14.4],
      ["x", 24, 6, 12],

      ["x", -24, -42, -33.6],
      ["x", -18, -38.4, -30],
      ["x", -12, -42, -33.6],
      ["x", -6, -38.4, -32.4],
      ["z", -36, -6, 6],
      ["x", 6, -39.6, -36],
      ["z", -33.6, 8.4, 18],
      ["x", 18, -39.6, -33.6],
      ["z", -36, 21.6, 30],
      ["x", 24, -36, -32.4],
    ];
    for (const [axis, fixed, start, end] of walls) {
      this.add_wall_segment(axis, fixed, start, end, ceiling_height, materials);
    }

    this.add_boundary_wall(
      "z",
      -12,
      -12,
      12,
      [
        { center: -6, width: 3.6 },
        { center: 3, width: 3.6 },
      ],
      ceiling_height,
      materials
    );
    for (let i = 0; i < 4; i++) {
      const width = 3 - 0.36 * i;
      const z = -12 - 4.8 * i;
      this.add_portal("z", z, 3, width, ceiling_height, 2.62 - 0.12 * i, materials);
      for (const side of [-1, 1]) {
        const edge = 3 + side * (1.8 + width * 0.5) * 0.5;
        this.queue_box(
          [edge, ceiling_height / 2, z],
          [(3.6 - width) / 4, ceiling_height / 2, 0.12],
          materials.wallpaper
        );
      }
    }
    this.create_waiting_rooms(materials);
    this.create_pool_room(materials);
  }

  // A low doorway opens onto a cavernous pool hall with no other exit.
  create_pool_room(materials) {
    this.add_boundary_wall("z", 18, -30, 30, [{ center: -3, width: 3 }], ceiling_height, materials);
    this.add_portal("z", 18, -3, 3, ceiling_height, 2.3, materials);
    const tile = materials.porcelain;
    // Each cube face spans one texture repeat. Keep the shell on a 3 m grid.
    const center = -3;
    const front = 18;
    const back = front + 48;
    const half_width = 15;
    const height = 9;
    for (let z = front + 1.5; z < back; z += 3) {
      for (let x = center - half_width + 1.5; x < center + half_width; x += 3) {
        if (Math.abs(x - center) > 9 || z < front + 3 || z > back - 3) {
          this.queue_box([x, -0.25, z], [1.5, 0.25, 1.5], tile);
        }
        this.queue_box([x, height + 0.1, z], [1.5, 0.1, 1.5], tile);
      }
      for (let y = 1.5; y < height; y += 3) {
        for (const x of [center - half_width - 0.1, center + half_width + 0.1]) {
          this.queue_box([x, y, z], [0.1, 1.5, 1.5], tile);
        }
      }
    }
    for (let y = 1.5; y < height; y += 3) {
      for (let x = center - half_width + 1.5; x < center + half_width; x += 3) {
        this.queue_box([x, y, back + 0.1], [1.5, 1.5, 0.1], tile);
        if (Math.abs(x - center) > 1.5) {
          this.queue_box([x, y, front + 0.24], [1.5, 1.5, 0.12], tile);
        }
      }
      for (const side of [-1, 1]) {
        this.queue_box([center + side * 2.25, y, front + 0.24], [0.75, 1.5, 0.12], tile);
      }
      if (y > 3) this.queue_box([center, y, front + 0.24], [1.5, 1.5, 0.12], tile);
    }
    this.queue_box([center, 2.65, front + 0.24], [1.5, 0.35, 0.12], tile);

    this.queue_box([center, -0.22, (front + back) / 2], [9, 0.06, 21], materials.pool);
    for (let z = front + 3; z < back; z += 6) {
      for (const x of [center - 6, center + 6]) {
        this.queue_box([x, height - 0.05, z], [2.8, 0.05, 0.55], materials.skylight);
      }
      for (const x of [center - 10.5, center + 10.5]) {
        for (let y = 1.5; y < height; y += 3) {
          this.queue_box([x, y, z], [0.75, 1.5, 0.75], tile);
        }
      }
    }
    for (const x of [-5.3, -4.6]) {
      for (const z of [20.55, 21.24]) {
        this.queue_box([x, 0.32, z], [0.035, 0.5, 0.035], materials.metal);
      }
      this.queue_box([x, 0.85, 20.895], [0.035, 0.035, 0.38], materials.metal);
    }
    this.queue_box([-4.95, -0.07, 21.24], [0.35, 0.025, 0.045], materials.metal);
  }

  // The ceiling grid continues through partitions; only the light pattern changes.
  create_drop_ceiling(materials) {
    const circuits = [
      "L.LLLxLL.L",
      "Lx.L.Lx.LL",
      "LLLxLLLxLL",
      "x.LL.LxLL.",
      "LLxLLxLLLF",
      "L.L.LFLxLL",
      "xLLL.LLLxL",
      "LL.LLLxLLL",
      "LxLLxLL.Lx",
      ".LL.L.LLL.",
    ];
    const half = bay_size / 2;
    for (let row = 0; row < circuits.length; row++) {
      const z = -42 + half + row * bay_size;
      for (let col = 0; col < circuits[row].length; col++) {
        const x = -30 + half + col * bay_size;
        this.queue_box([x, -0.1, z], [half, 0.1, half], materials.carpet);
        this.queue_box([x, ceiling_height + 0.1, z], [half, 0.1, half], materials.ceiling);
        const state = circuits[row][col];
        if (state === ".") continue;
        const type = state === "x" ? "dead" : state === "F" ? "flicker" : "lit";
        this.add_fluorescent_fixture(x, z, ceiling_height, type, materials);
      }
    }
    for (let i = 1; i < 50; i++) {
      this.queue_box(
        [-30 + 1.2 * i, ceiling_height - 0.012, -12],
        [0.013, 0.012, 30],
        materials.ceiling_grid
      );
      this.queue_box(
        [0, ceiling_height - 0.016, -42 + 1.2 * i],
        [30, 0.016, 0.013],
        materials.ceiling_grid
      );
    }
  }

  add_boundary_wall(axis, fixed, start, end, openings = [], height, materials) {
    const sorted_openings = [...openings].sort((a, b) => a.center - b.center);
    let cursor = start;

    for (const opening of sorted_openings) {
      const opening_start = Math.max(start, opening.center - opening.width * 0.5);
      const opening_end = Math.min(end, opening.center + opening.width * 0.5);
      if (opening_start > cursor) {
        this.add_wall_segment(axis, fixed, cursor, opening_start, height, materials);
      }
      cursor = Math.max(cursor, opening_end);
    }

    if (cursor < end) {
      this.add_wall_segment(axis, fixed, cursor, end, height, materials);
    }
  }

  add_wall_segment(axis, fixed, start, end, height, materials) {
    const length = end - start;
    if (length <= 0.02) return;

    const center = (start + end) * 0.5;
    const along_z = axis === "x";
    const panels = Math.max(1, Math.round(length / height));
    const half_panel = length / (2 * panels);
    for (let i = 0; i < panels; i++) {
      const mid = start + (2 * i + 1) * half_panel;
      this.queue_box(
        along_z ? [fixed, height / 2, mid] : [mid, height / 2, fixed],
        along_z ? [0.12, height / 2, half_panel] : [half_panel, height / 2, 0.12],
        materials.wallpaper
      );
    }
    this.queue_box(
      along_z ? [fixed, 0.065, center] : [center, 0.065, fixed],
      along_z ? [0.145, 0.065, length / 2] : [length / 2, 0.065, 0.145],
      materials.baseboard
    );
  }

  add_portal(axis, fixed, center, width, height, door_height, materials) {
    const header_height = Math.max(0.12, height - door_height);
    if (axis === "x") {
      this.queue_box(
        [fixed, door_height + header_height * 0.5, center],
        [0.14, header_height * 0.5, width * 0.5],
        materials.wallpaper
      );
      this.queue_box(
        [fixed, door_height * 0.5, center - width * 0.5],
        [0.18, door_height * 0.5, 0.1],
        materials.baseboard
      );
      this.queue_box(
        [fixed, door_height * 0.5, center + width * 0.5],
        [0.18, door_height * 0.5, 0.1],
        materials.baseboard
      );
      this.queue_box([fixed, door_height, center], [0.18, 0.1, width * 0.5], materials.baseboard);
    } else {
      this.queue_box(
        [center, door_height + header_height * 0.5, fixed],
        [width * 0.5, header_height * 0.5, 0.14],
        materials.wallpaper
      );
      this.queue_box(
        [center - width * 0.5, door_height * 0.5, fixed],
        [0.1, door_height * 0.5, 0.18],
        materials.baseboard
      );
      this.queue_box(
        [center + width * 0.5, door_height * 0.5, fixed],
        [0.1, door_height * 0.5, 0.18],
        materials.baseboard
      );
      this.queue_box([center, door_height, fixed], [width * 0.5, 0.1, 0.18], materials.baseboard);
    }
  }

  add_fluorescent_fixture(x, z, height, fixture_type, materials) {
    this.queue_box([x, height - 0.035, z], [0.59, 0.035, 0.325], materials.ceiling_grid);

    let panel_material = materials.fluorescent;
    if (fixture_type === "flicker") panel_material = materials.flicker;
    if (fixture_type === "dead") panel_material = materials.dark_void;

    this.queue_box([x, height - 0.08, z], [0.555, 0.01, 0.29], panel_material);
  }

  // The same waiting room loses a seat on each visit. The last door changes sides.
  create_waiting_rooms(materials) {
    for (let i = 0; i < 3; i++) {
      const z = -6 - 12 * i;
      const door = i === 2 ? 15 : 27;
      this.add_boundary_wall(
        "z",
        z,
        12,
        30,
        [{ center: door, width: 2 }],
        ceiling_height,
        materials
      );
      this.add_portal("z", z, door, 2, ceiling_height, 2.32, materials);
      this.add_boundary_wall(
        "x",
        12,
        z,
        z + 12,
        [{ center: z + 8.4, width: 2.4 }],
        ceiling_height,
        materials
      );
      this.add_wall_segment("x", 18, z + 3.6, z + 12, ceiling_height, materials);
      this.add_wall_segment("z", z + 6, 18, 24, ceiling_height, materials);
      this.add_wall_clock(21, z + 0.17, materials);
      for (let seat = 0; seat < 3 - i; seat++) {
        this.add_chair(20.1 + seat * 0.9, z + 0.56, materials);
      }
    }
    this.add_boundary_wall("z", 6, 12, 30, [{ center: 27, width: 2 }], ceiling_height, materials);
    this.add_portal("z", 6, 27, 2, ceiling_height, 2.32, materials);
    this.add_crt_cart(27, -28.8, materials);
  }

  create_reception(materials) {
    // The service window looks into a booth barely deeper than its counter.
    const x = -1.5;
    for (const [y, half_height] of [
      [0.48, 0.48],
      [2.76, 0.36],
    ]) {
      this.queue_box([x, y, 0], [1.5, half_height, 0.12], materials.wallpaper);
    }
    this.queue_box([x, 0.065, 0], [1.5, 0.065, 0.145], materials.baseboard);
    this.queue_box([x, 0.99, 0], [1.65, 0.045, 0.42], materials.plastic);
    this.queue_box([x, 2.4, 0], [1.56, 0.065, 0.16], materials.baseboard);
    for (const offset of [-1.5, -0.5, 0.5, 1.5]) {
      this.queue_box([x + offset, 1.68, 0], [0.035, 0.68, 0.14], materials.baseboard);
    }
    this.add_wall_segment("x", -3.12, -3.6, 0, ceiling_height, materials);
    this.add_wall_segment("z", -3.6, -3.24, 0.6, ceiling_height, materials);
    this.queue_box([x, 1.72, -3.44], [1.54, 0.83, 0.04], materials.false_daylight);
    for (let i = 0; i < 11; i++) {
      this.queue_box([x, 2.26 - i * 0.09, 0.08], [1.5, 0.022, 0.04], materials.ceiling_grid);
    }
    this.add_chair(x, -1.32, materials);
    this.add_wall_clock(x, 0.17, materials, 2.78);
    this.add_chair(-0.14, 0.58, materials);
  }

  add_elevator(x, z, open, materials) {
    // The doors part onto the same patterned wallpaper as the lobby.
    this.queue_box([x, 1.16, z + 0.18], [1.03, 1.16, 0.06], materials.plastic);
    this.queue_box([x, 2.29, z + 0.26], [1.03, 0.055, 0.06], materials.ceiling_grid);
    this.queue_box([x, 0.015, z + 0.32], [1.03, 0.015, 0.15], materials.metal);
    this.queue_box([x, 2.56, z + 0.16], [0.23, 0.11, 0.04], materials.plastic);
    this.queue_box([x, 2.56, z + 0.21], [0.13, 0.024, 0.012], materials.exit_sign);
    this.queue_box([x + 1.22, 1.15, z + 0.15], [0.076, 0.17, 0.03], materials.metal);
    this.queue_box([x + 1.22, 1.15, z + 0.19], [0.033, 0.033, 0.012], materials.exit_sign);
    const gap = open ? 0.62 : 0.01;
    if (open) {
      this.queue_box([x, 1.13, z + 0.25], [gap, 1.1, 0.01], materials.wallpaper);
      this.queue_box([x, 2.2, z + 0.29], [gap, 0.03, 0.03], materials.false_daylight);
    }
    for (const side of [-1, 1]) {
      this.queue_box([x + side * 0.97, 1.13, z + 0.26], [0.06, 1.1, 0.06], materials.ceiling_grid);
      this.queue_box(
        [x + (side * (0.9 + gap)) / 2, 1.13, z + 0.275],
        [(0.9 - gap) / 2, 1.1, 0.035],
        materials.metal
      );
    }
  }

  create_blind_staircase(materials) {
    const x = -6;
    const start = -12;
    const steps = 18;
    const rise = ceiling_height / steps;
    const run = 0.3;
    for (let i = 0; i < steps; i++) {
      const height = (i + 1) * rise;
      const edge = start - i * run;
      this.queue_box(
        [x, height / 2, edge - run / 2],
        [1.35, height / 2, run / 2],
        materials.carpet
      );
      this.queue_box([x, height - 0.012, edge], [1.35, 0.016, 0.025], materials.ceiling_grid);
    }
    // Stop the rails where they disappear into the acoustic tiles.
    const slope = Math.atan2(rise, run);
    const length = (ceiling_height - 0.96) / Math.sin(slope);
    for (const side of [-1, 1]) {
      const rail_x = x + side * 1.26;
      for (let i = 0; i < 12; i += 3) {
        this.queue_box(
          [rail_x, (i + 1) * rise + 0.4, start - (i + 0.5) * run],
          [0.024, 0.4, 0.024],
          materials.metal
        );
      }
      this.queue_box(
        [rail_x, 0.96 + (length * Math.sin(slope)) / 2, start - (length * Math.cos(slope)) / 2],
        [0.043, 0.043, length / 2],
        materials.plastic,
        quat.setAxisAngle(quat.create(), [1, 0, 0], slope)
      );
    }
  }

  add_direction_sign(z, direction, materials) {
    const x = 3;
    for (const side of [-1, 1]) {
      this.queue_box([x + side * 0.42, 2.92, z], [0.012, 0.2, 0.012], materials.metal);
    }
    this.queue_box([x, 2.55, z], [0.58, 0.19, 0.06], materials.plastic);
    this.queue_box([x, 2.55, z], [0.54, 0.15, 0.07], materials.exit_sign);
    this.queue_box([x, 2.55, z], [0.27, 0.022, 0.08], materials.dark_void);
    for (const side of [-1, 1]) {
      this.queue_box(
        [x + direction * 0.22, 2.55 + side * 0.05, z],
        [0.082, 0.022, 0.08],
        materials.dark_void,
        quat.fromEuler(quat.create(), 0, 0, -direction * side * 45)
      );
    }
  }

  create_liminal_details(materials) {
    this.create_reception(materials);
    this.add_elevator(-1.5, -12, false, materials);
    this.add_elevator(6.2, -12, false, materials);
    this.add_elevator(10.2, -12, true, materials);
    this.create_blind_staircase(materials);
    this.add_direction_sign(-2.4, -1, materials);
    this.add_direction_sign(-7.2, 1, materials);

    this.queue_box([3.3, 2.88, 0], [2.7, 0.24, 0.32], materials.wallpaper);
    this.queue_box([-1.8, 2.82, -6], [1.8, 0.3, 0.26], materials.wallpaper);
    this.add_column(-2.9, -7.2, 0.62, materials);
    this.add_column(4.8, 4.8, 0.42, materials);
    this.add_column(-6, 3.6, 0.54, materials);
    this.add_column(10.2, -2.4, 0.54, materials);
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 4; col++) {
        const x = -26.4 + col * 4.2;
        const z = -26.1 + row * 4;
        if (row === 3 && col === 1) continue;
        this.add_column(x, z, row === 2 && col === 2 ? 1.32 : 0.48, materials);
      }
    }
    for (let i = 0; i < 7; i++) {
      this.queue_box([-28.2 + 6 * i, 2.76, -39.6], [0.24, 0.36, 2.4], materials.wallpaper);
    }

    this.queue_box([3, 2.46, -29.83], [0.4, 0.16, 0.055], materials.plastic);
    this.queue_box([3, 2.46, -29.76], [0.36, 0.12, 0.018], materials.exit_sign);
    this.add_wall_phone(3, -29.8, materials);
    for (const z of [-9, -6.6, 0.6, 3]) {
      this.queue_box([-29.85, 1.64, z], [0.03, 0.72, 1.12], materials.false_daylight);
      this.queue_box([-29.76, 0.88, z], [0.14, 0.04, 1.18], materials.baseboard);
      for (let i = 0; i < 8; i++) {
        this.queue_box([-29.78, 2.31 - 0.11 * i, z], [0.045, 0.019, 1.12], materials.ceiling_grid);
      }
    }

    for (const [x, z] of [
      [3.9, -4.5],
      [-18, -16],
      [14, -18],
      [-26, 10],
      [2.5, -23],
    ]) {
      this.queue_box(
        [x, 0.002, z],
        [0.92, 0.002, 0.34],
        materials.damp_stain,
        quat.fromEuler(quat.create(), 0, 12, 0)
      );
      this.queue_box(
        [x + 0.48, 0.003, z - 0.22],
        [0.66, 0.002, 0.26],
        materials.damp_stain,
        quat.fromEuler(quat.create(), 0, -16, 0)
      );
      this.queue_box(
        [x, 0.006, z],
        [0.59, 0.001, 0.18],
        materials.puddle,
        quat.fromEuler(quat.create(), 0, 7, 0)
      );
    }
  }

  add_column(x, z, radius, materials) {
    this.queue_box(
      [x, ceiling_height / 2, z],
      [radius, ceiling_height / 2, radius],
      materials.wallpaper
    );
    this.queue_box([x, 0.065, z], [radius + 0.025, 0.065, radius + 0.025], materials.baseboard);
  }

  add_chair(x, z, materials) {
    this.queue_box([x, 0.46, z], [0.32, 0.06, 0.29], materials.vinyl);
    this.queue_box([x, 0.78, z - 0.24], [0.32, 0.24, 0.05], materials.vinyl);
    for (const side of [-0.26, 0.26]) {
      this.queue_box([x + side, 0.2, z + 0.22], [0.019, 0.2, 0.019], materials.metal);
      this.queue_box([x + side, 0.35, z - 0.24], [0.019, 0.35, 0.019], materials.metal);
    }
  }

  add_wall_clock(x, z, materials, y = 2.12) {
    this.queue_box([x, y, z], [0.26, 0.22, 0.05], materials.plastic);
    this.queue_box([x, y, z + 0.05], [0.23, 0.19, 0.01], materials.clock_face);
    this.queue_box([x, y + 0.07, z + 0.07], [0.007, 0.07, 0.008], materials.plastic);
    this.queue_box(
      [x + 0.04, y - 0.03, z + 0.07],
      [0.008, 0.055, 0.008],
      materials.plastic,
      quat.fromEuler(quat.create(), 0, 0, 54)
    );
  }

  add_wall_phone(x, z, materials) {
    this.queue_box([x, 1.42, z], [0.15, 0.23, 0.08], materials.plastic);
    this.queue_box([x - 0.11, 1.42, z + 0.1], [0.04, 0.19, 0.04], materials.vinyl);
    this.queue_box([x + 0.04, 1.38, z + 0.08], [0.06, 0.07, 0.01], materials.clock_face);
  }

  add_crt_cart(x, z, materials) {
    this.queue_box([x, 1.18, z], [0.39, 0.29, 0.31], materials.plastic);
    this.queue_box([x, 1.2, z + 0.31], [0.31, 0.22, 0.012], materials.screen);
    this.queue_box([x, 0.86, z], [0.48, 0.03, 0.36], materials.metal);
    for (const side of [-0.42, 0.42]) {
      for (const end of [-0.3, 0.3]) {
        this.queue_box([x + side, 0.42, z + end], [0.023, 0.42, 0.023], materials.metal);
      }
    }
  }

  cleanup() {
    PostProcessStack.clear_view(0);

    for (const entity of this.entities) {
      delete_entity(entity);
    }
    this.entities.length = 0;
    this.geometry_batches.clear();
    this.flicker_material = null;
    this.cube_mesh = null;

    this.remove_layer(FreeformArcballControlProcessor);
    super.cleanup();
  }
}
