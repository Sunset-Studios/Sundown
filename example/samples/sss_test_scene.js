import { Scene } from "../../engine/src/core/scene.js";
import { EntityManager } from "../../engine/src/core/ecs/entity.js";
import { LightFragment } from "../../engine/src/core/ecs/fragments/light_fragment.js";
import { spawn_mesh_entity, delete_entity } from "../../engine/src/core/ecs/entity_utils.js";
import { LightType } from "../../engine/src/core/minimal.js";
import { SharedViewBuffer, SharedEnvironmentData } from "../../engine/src/core/shared_data.js";
import { FreeformArcballControlProcessor } from "../../engine/src/core/subsystems/freeform_arcball_control_processor.js";
import { StandardMaterial } from "../../engine/src/renderer/material.js";
import { Mesh } from "../../engine/src/renderer/mesh.js";
import { Renderer } from "../../engine/src/renderer/renderer.js";

export class SSSTestScene extends Scene {
  name = "SSSTestScene";
  entities = [];

  init(parent_context) {
    super.init(parent_context);
    const renderer = Renderer.get();
    this.previous_sss = renderer.is_sss_enabled();
    renderer.set_sss_enabled(true);
    const controls = this.add_layer(FreeformArcballControlProcessor);
    controls.set_scene(this);
    controls.move_speed = 4;
    SharedEnvironmentData.set_skydome("default_scene_skydome");
    const view = SharedViewBuffer.get_view_data(0);
    this.previous_fov = view.fov;
    view.fov = Math.PI / 6;
    view.view_position = [0, 0.65, 21];
    view.view_rotation = [0, 1, 0, 0];

    const head = Mesh.from_gltf("engine/models/lee_perry_smith/head.gltf");
    for (const side of [-1, 1]) {
      const wax = StandardMaterial.create(`portrait_${side}`, {
        albedo: [0.84, 0.46, 0.29, 1],
        metallic: 0,
        roughness: 0.37,
        ior: 1.43,
        subsurface_radius: side > 0 ? 1 : 0,
      });
      this.entities.push(
        spawn_mesh_entity([side * 4.4, 0, 0], [0, 0, 0, 1], [1, 1, 1], head, wax.material_id)
      );
    }
    const slate = StandardMaterial.create("portrait_slate", {
      albedo: [0.032, 0.045, 0.065, 1],
      metallic: 0,
      roughness: 1,
    });
    this.entities.push(
      spawn_mesh_entity([0, 0, -6], [0, 0, 0, 1], [40, 30, 1], Mesh.cube(), slate.material_id)
    );
    this.entities.push(
      spawn_mesh_entity([0, -4.85, 0], [0, 0, 0, 1], [40, 1, 20], Mesh.cube(), slate.material_id)
    );
    this.add_light([-1, 0.45, 0.35], [1, 0.88, 0.76], 4.2, true);
    this.add_light([1, 0.5, -0.8], [0.53, 0.75, 1], 5, false);
  }

  add_light(direction, color, intensity, primary) {
    const entity = EntityManager.create_entity([LightFragment]);
    this.entities.push(entity);
    const light = EntityManager.get_fragment(entity, LightFragment);
    light.type = LightType.DIRECTIONAL;
    light.position = direction;
    light.color = color;
    light.intensity = intensity;
    light.is_primary_sun = primary ? 1 : 0;
    light.shadow_casting = primary;
    light.active = true;
  }

  cleanup() {
    Renderer.get().set_sss_enabled(this.previous_sss);
    SharedViewBuffer.get_view_data(0).fov = this.previous_fov;
    for (const entity of this.entities) delete_entity(entity);
    this.entities.length = 0;
    this.remove_layer(FreeformArcballControlProcessor);
    super.cleanup();
  }
}
