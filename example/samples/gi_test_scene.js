// ═══════════════════════════════════════════════════════════════════════════════
// GITestScene — Sundown samples
// ═══════════════════════════════════════════════════════════════════════════════

import { EntityManager } from "../../engine/src/core/ecs/entity.js";
import { Scene } from "../../engine/src/core/scene.js";
import { FreeformArcballControlProcessor } from "../../engine/src/core/subsystems/freeform_arcball_control_processor.js";
import { LightFragment } from "../../engine/src/core/ecs/fragments/light_fragment.js";
import { LightType } from "../../engine/src/core/minimal.js";
import { StandardMaterial } from "../../engine/src/renderer/material.js";
import { Mesh } from "../../engine/src/renderer/mesh.js";
import { SharedEnvironmentData, SharedViewBuffer } from "../../engine/src/core/shared_data.js";
import { spawn_mesh_entity, delete_entity } from "../../engine/src/core/ecs/entity_utils.js";
import { Renderer } from "../../engine/src/renderer/renderer.js";
import { TextureChannel } from "../../engine/src/renderer/renderer_types.js";

import { UIContext } from "../../engine/src/ui/2d/immediate.js";

const light_emission = 100;

function hit_distance({ position, scale, sphere }, origin, direction) {
  if (sphere) {
    const x = origin[0] - position[0];
    const y = origin[1] - position[1];
    const z = origin[2] - position[2];
    const projection = -(x * direction[0] + y * direction[1] + z * direction[2]);
    const discriminant = projection ** 2 + scale[0] ** 2 - x * x - y * y - z * z;
    if (discriminant < 0) return Infinity;
    const radius = Math.sqrt(discriminant);
    return projection + radius < 0 ? Infinity : Math.max(0, projection - radius);
  }

  let near = 0;
  let far = Infinity;
  for (let axis = 0; axis < 3; axis++) {
    const offset = position[axis] - origin[axis];
    if (!direction[axis]) {
      if (Math.abs(offset) > scale[axis]) return Infinity;
      continue;
    }
    const a = (offset - scale[axis]) / direction[axis];
    const b = (offset + scale[axis]) / direction[axis];
    near = Math.max(near, Math.min(a, b));
    far = Math.min(far, Math.max(a, b));
    if (near > far) return Infinity;
  }
  return near;
}

export class GITestScene extends Scene {
  name = "GITestScene";
  entities = [];
  pick_shapes = [];

  init(parent_context) {
    super.init(parent_context);
    const renderer = Renderer.get();
    this.previous_sss = renderer.is_sss_enabled();
    renderer.set_sss_enabled(true);

    // Mesh.cube() spans [-1, 1], so final dimensions are 2 * scale.
    // Keep Cornell boxes around 3.5m interior size (target: 3-4m).
    const cornell_box_size_m = 3.5;
    const room_size = cornell_box_size_m * 0.5;
    const wall_thickness = 0.05;
    const box_spacing = 12.0;
    const scene_y_offset = -3.5;
    const ambient_emissive = 0.0;

    // camera arcball
    const freeform_arcball_control_processor = this.add_layer(FreeformArcballControlProcessor);
    freeform_arcball_control_processor.set_scene(this);

    // Set the skydome for this scene.
    SharedEnvironmentData.set_skydome("default_scene_skydome");

    // camera
    const view_data = SharedViewBuffer.get_view_data(0);
    view_data.view_position = [0, 8 + scene_y_offset, 24];
    view_data.view_rotation = [0.0005166, 0.9986818, -0.027326133, 0.0188794];

    // directional light
    const light_entity = EntityManager.create_entity([LightFragment]);
    this.entities.push(light_entity);

    const light_fragment_view = EntityManager.get_fragment(light_entity, LightFragment);
    light_fragment_view.type = LightType.DIRECTIONAL;
    light_fragment_view.color = [1, 1, 1];
    light_fragment_view.intensity = 0.5;
    light_fragment_view.position = [5, 5 + scene_y_offset, 5];
    light_fragment_view.active = true;
    light_fragment_view.is_primary_sun = 1;

    // Load worn panel textures for metallic floor
    let floor_albedo = {
      name: "floor_albedo",
      paths: ["example/textures/rubber_floor/Diffuse.ktx2"],
      format: "rgba8unorm",
      dimension: "2d",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
      material_notifier: "floor_albedo",
    };
    let floor_normal = {
      name: "floor_normal",
      paths: ["example/textures/rubber_floor/Normal.ktx2"],
      format: "rgba8unorm",
      dimension: "2d",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
      material_notifier: "floor_normal",
    };
    let floor_arm_metallic = {
      name: "floor_metallic",
      paths: ["example/textures/rubber_floor/ARM.ktx2"],
      format: "rgba8unorm",
      dimension: "2d",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
      material_notifier: "floor_metallic",
    };
    let floor_arm_roughness = {
      name: "floor_roughness",
      paths: ["example/textures/rubber_floor/ARM.ktx2"],
      format: "rgba8unorm",
      dimension: "2d",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
      material_notifier: "floor_roughness",
    };
    let floor_arm_ao = {
      name: "floor_ao",
      paths: ["example/textures/rubber_floor/ARM.ktx2"],
      format: "rgba8unorm",
      dimension: "2d",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
      material_notifier: "floor_ao",
    };

    // Create metallic floor material
    const metallic_floor_material = StandardMaterial.create("testgym_metallic_floor_material");
    const metallic_floor_material_id = metallic_floor_material.material_id;
    metallic_floor_material.sample_albedo(floor_albedo);
    metallic_floor_material.sample_normal(floor_normal);
    metallic_floor_material.sample_ao(floor_arm_ao, TextureChannel.R);
    metallic_floor_material.sample_roughness(floor_arm_roughness, TextureChannel.G);
    metallic_floor_material.sample_metallic(floor_arm_metallic, TextureChannel.B);
    metallic_floor_material.set_tiling(250.0);

    const cornell_surface = { subsurface_radius: 0.25 };
    const wall_material = StandardMaterial.create("testgym_wall_material", cornell_surface);
    const wall_material_id = wall_material.material_id;
    wall_material.set_albedo([1, 1, 1, 1]);
    wall_material.set_roughness(0.8);
    wall_material.set_metallic(0.01);

    const red_material = StandardMaterial.create("testgym_red_material", cornell_surface);
    const red_material_id = red_material.material_id;
    red_material.set_albedo([1, 0.2, 0.2, 1]);
    red_material.set_metallic(0.01);
    red_material.set_roughness(0.8);

    const blue_material = StandardMaterial.create("testgym_blue_material", cornell_surface);
    const blue_material_id = blue_material.material_id;
    blue_material.set_albedo([0.2, 0.2, 1, 1]);
    blue_material.set_metallic(0.01);
    blue_material.set_roughness(0.8);

    const gray_material = StandardMaterial.create("testgym_gray_material", cornell_surface);
    const gray_material_id = gray_material.material_id;
    gray_material.set_albedo([0.5, 0.5, 0.5, 1]);
    gray_material.set_metallic(0.01);
    gray_material.set_roughness(0.8);

    const sphere_surface = { ...cornell_surface, metallic: 0, roughness: 0.37, ior: 1.43 };
    const blue_sphere = StandardMaterial.create("testgym_blue_sphere", {
      ...sphere_surface,
      albedo: [0.2, 0.2, 1, 1],
    });
    const magenta_sphere = StandardMaterial.create("testgym_magenta_sphere", {
      ...sphere_surface,
      albedo: [1, 0, 1, 1],
    });
    const orange_sphere = StandardMaterial.create("testgym_orange_sphere", {
      ...sphere_surface,
      albedo: [1, 0.5, 0, 1],
    });

    const lights = new Map();
    const create_light_material = (name) => {
      const material = StandardMaterial.create(`testgym_emissive_white_${name}`);
      material.set_albedo([0.9, 0.9, 0.5, 1]);
      material.set_emission(light_emission);
      material.set_metallic(0.01);
      material.set_roughness(0.9);
      lights.set(material.material_id, { material, enabled: true });
      return material.material_id;
    };

    // meshes
    const cube_mesh = Mesh.cube();
    const sphere_mesh = Mesh.sphere();
    const spawn_shape = (position, rotation, scale, mesh, material_id) => {
      this.pick_shapes.push({
        position,
        scale,
        sphere: mesh === sphere_mesh,
        light: lights.get(material_id),
      });
      return spawn_mesh_entity(position, rotation, scale, mesh, material_id);
    };

    // Create large metallic floor plane
    const floor_plane = spawn_shape(
      [0, -5, 0],
      [0, 0, 0, 1],
      [200, 1, 200],
      cube_mesh,
      metallic_floor_material_id
    );
    this.entities.push(floor_plane);

    // Cornell-box walls (tight box)
    {
      // floor top at y=0
      const floor = spawn_shape(
        [0, scene_y_offset - wall_thickness, 0],
        [0, 0, 0, 1],
        [room_size, wall_thickness, room_size],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(floor);

      // ceiling bottom at y=room_size
      const ceiling = spawn_shape(
        [0, scene_y_offset + room_size * 2.0 + wall_thickness, 0.0],
        [0, 0, 0, 1],
        [room_size, wall_thickness, room_size],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(ceiling);

      // White emissive rectangle on ceiling (light)
      const emissive_light = spawn_shape(
        [0, scene_y_offset + room_size * 2.0 - 0.1, 0.0],
        [0, 0, 0, 1],
        [0.5, 0.1, 0.5],
        cube_mesh,
        create_light_material("center")
      );
      this.entities.push(emissive_light);

      // back wall inner surface at z=-room_size/2
      const back_wall = spawn_shape(
        [0, scene_y_offset + room_size, -room_size - wall_thickness],
        [0, 0, 0, 1],
        [room_size, room_size, wall_thickness],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(back_wall);

      // left wall inner surface at x=-room_size/2
      const left_wall = spawn_shape(
        [-room_size - wall_thickness, scene_y_offset + room_size, 0],
        [0, 0, 0, 1],
        [wall_thickness, room_size, room_size],
        cube_mesh,
        red_material_id
      );
      this.entities.push(left_wall);

      // right wall inner surface at x=+room_size/2
      const right_wall = spawn_shape(
        [room_size + wall_thickness, scene_y_offset + room_size, 0],
        [0, 0, 0, 1],
        [wall_thickness, room_size, room_size],
        cube_mesh,
        blue_material_id
      );
      this.entities.push(right_wall);

      // blockout "buildings"
      const building_data = [
        {
          mesh: cube_mesh,
          position: [-0.9, scene_y_offset + 0.65, -0.9],
          scale: [0.45, 0.65, 0.45],
          material_id: gray_material_id,
        },
        {
          mesh: cube_mesh,
          position: [0.85, scene_y_offset + 0.95, -0.45],
          scale: [0.35, 0.95, 0.35],
          material_id: red_material_id,
        },
        {
          mesh: sphere_mesh,
          position: [-0.2, scene_y_offset + 0.35, 0.85],
          scale: [0.35, 0.35, 0.35],
          material_id: blue_sphere.material_id,
        },
      ];
      for (const item of building_data) {
        const b = spawn_shape(item.position, [0, 0, 0, 1], item.scale, item.mesh, item.material_id);
        this.entities.push(b);
      }
    }
    // Additional Cornell box with different wall colors at x = -box_spacing
    {
      const offset_x = -box_spacing;

      const left_wall_material_second = StandardMaterial.create(
        "testgym_left_material_second",
        cornell_surface
      );
      const left_wall_material_second_id = left_wall_material_second.material_id;
      left_wall_material_second.set_albedo([0, 1, 0, 1]);
      left_wall_material_second.set_emission(ambient_emissive);
      left_wall_material_second.set_metallic(0.9);

      const right_wall_material_second = StandardMaterial.create(
        "testgym_right_material_second",
        cornell_surface
      );
      const right_wall_material_second_id = right_wall_material_second.material_id;
      right_wall_material_second.set_albedo([1, 0, 1, 1]);
      right_wall_material_second.set_emission(ambient_emissive);
      right_wall_material_second.set_metallic(0.9);

      // spawn elements for second box
      const floor_second = spawn_shape(
        [offset_x, scene_y_offset - wall_thickness, 0],
        [0, 0, 0, 1],
        [room_size, wall_thickness, room_size],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(floor_second);

      const ceiling_second = spawn_shape(
        [offset_x, scene_y_offset + room_size * 2.0 + wall_thickness, 0],
        [0, 0, 0, 1],
        [room_size, wall_thickness, room_size],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(ceiling_second);

      // White emissive rectangle on ceiling (light)
      const emissive_light_second = spawn_shape(
        [offset_x, scene_y_offset + room_size * 2.0 - 0.1, 0.0],
        [0, 0, 0, 1],
        [0.5, 0.1, 0.5],
        cube_mesh,
        create_light_material("left")
      );
      this.entities.push(emissive_light_second);

      const back_wall_second = spawn_shape(
        [offset_x, scene_y_offset + room_size, -room_size - wall_thickness],
        [0, 0, 0, 1],
        [room_size, room_size, wall_thickness],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(back_wall_second);

      const left_wall_second = spawn_shape(
        [offset_x - (room_size + wall_thickness), scene_y_offset + room_size, 0],
        [0, 0, 0, 1],
        [wall_thickness, room_size, room_size],
        cube_mesh,
        left_wall_material_second_id
      );
      this.entities.push(left_wall_second);

      const right_wall_second = spawn_shape(
        [offset_x + room_size + wall_thickness, scene_y_offset + room_size, 0],
        [0, 0, 0, 1],
        [wall_thickness, room_size, room_size],
        cube_mesh,
        right_wall_material_second_id
      );
      this.entities.push(right_wall_second);

      const building_data_second = [
        {
          mesh: cube_mesh,
          position: [offset_x - 0.7, scene_y_offset + 0.55, -0.7],
          scale: [0.4, 0.55, 0.4],
          material_id: left_wall_material_second_id,
        },
        {
          mesh: sphere_mesh,
          position: [offset_x + 0.55, scene_y_offset + 0.3, 0.75],
          scale: [0.3, 0.3, 0.3],
          material_id: magenta_sphere.material_id,
        },
      ];
      for (const item of building_data_second) {
        const b = spawn_shape(item.position, [0, 0, 0, 1], item.scale, item.mesh, item.material_id);
        this.entities.push(b);
      }
    }
    // Additional Cornell box with different wall colors at x = +box_spacing
    {
      const offset_x = box_spacing;

      const left_wall_material_third = StandardMaterial.create(
        "testgym_left_material_third",
        cornell_surface
      );
      const left_wall_material_third_id = left_wall_material_third.material_id;
      left_wall_material_third.set_albedo([1, 0.5, 0, 1]);
      left_wall_material_third.set_emission(ambient_emissive);
      left_wall_material_third.set_metallic(0.9);

      const right_wall_material_third = StandardMaterial.create(
        "testgym_right_material_third",
        cornell_surface
      );
      const right_wall_material_third_id = right_wall_material_third.material_id;
      right_wall_material_third.set_albedo([0.5, 0, 0.5, 0.3]);
      right_wall_material_third.set_emission(ambient_emissive);
      right_wall_material_third.set_metallic(0.9);

      const floor_third = spawn_shape(
        [offset_x, scene_y_offset - wall_thickness, 0],
        [0, 0, 0, 1],
        [room_size, wall_thickness, room_size],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(floor_third);

      const ceiling_third = spawn_shape(
        [offset_x, scene_y_offset + room_size * 2.0 + wall_thickness, 0],
        [0, 0, 0, 1],
        [room_size, wall_thickness, room_size],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(ceiling_third);

      // White emissive rectangle on ceiling (light)
      const emissive_light_third = spawn_shape(
        [offset_x, scene_y_offset + room_size * 2.0 - 0.1, 0.0],
        [0, 0, 0, 1],
        [0.5, 0.1, 0.5],
        cube_mesh,
        create_light_material("right")
      );
      this.entities.push(emissive_light_third);

      const back_wall_third = spawn_shape(
        [offset_x, scene_y_offset + room_size, -room_size - wall_thickness],
        [0, 0, 0, 1],
        [room_size, room_size, wall_thickness],
        cube_mesh,
        wall_material_id
      );
      this.entities.push(back_wall_third);

      const left_wall_third = spawn_shape(
        [offset_x - (room_size + wall_thickness), scene_y_offset + room_size, 0],
        [0, 0, 0, 1],
        [wall_thickness, room_size, room_size],
        cube_mesh,
        left_wall_material_third_id
      );
      this.entities.push(left_wall_third);

      const right_wall_third = spawn_shape(
        [offset_x + room_size + wall_thickness, scene_y_offset + room_size, 0],
        [0, 0, 0, 1],
        [wall_thickness, room_size, room_size],
        cube_mesh,
        right_wall_material_third_id
      );
      this.entities.push(right_wall_third);

      const building_data_third = [
        {
          mesh: sphere_mesh,
          position: [offset_x - 0.6, scene_y_offset + 0.4, -0.6],
          scale: [0.4, 0.4, 0.4],
          material_id: orange_sphere.material_id,
        },
        {
          mesh: cube_mesh,
          position: [offset_x + 0.7, scene_y_offset + 0.45, 0.7],
          scale: [0.45, 0.45, 0.45],
          material_id: right_wall_material_third_id,
        },
      ];
      for (const item of building_data_third) {
        const b = spawn_shape(item.position, [0, 0, 0, 1], item.scale, item.mesh, item.material_id);
        this.entities.push(b);
      }
    }

    // Load and place the station behind the three Cornell boxes.
    let station_root = this.load_gltf_scene(
      "example/models/station/station.gltf",
      [0, scene_y_offset, -45],
      [0, 0, 0, 1],
      [1.5, 1.5, 1.5]
    );
    this.entities.push(station_root);
  }

  update(delta_time) {
    super.update(delta_time);
    const { clicked, world_position } = UIContext.input_state;
    if (!clicked || !world_position) return;
    const origin = SharedViewBuffer.get_view_data(0).view_position;
    const delta = [0, 1, 2].map((i) => world_position[i] - origin[i]);
    const length = Math.hypot(...delta);
    if (!length) return;
    const direction = delta.map((value) => value / length);
    let closest = Infinity;
    let light = null;
    for (const shape of this.pick_shapes) {
      const distance = hit_distance(shape, origin, direction);
      if (distance < closest) {
        closest = distance;
        light = shape.light;
      }
    }
    if (light) {
      light.enabled = !light.enabled;
      light.material.set_emission(light.enabled ? light_emission : 0);
    }
  }

  cleanup() {
    this.pick_shapes.length = 0;
    Renderer.get().set_sss_enabled(this.previous_sss);
    for (const e of this.entities) {
      delete_entity(e);
    }
    this.entities.length = 0;
    this.remove_layer(FreeformArcballControlProcessor);
    super.cleanup();
  }
}
