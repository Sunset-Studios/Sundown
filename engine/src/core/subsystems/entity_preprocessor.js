import { Renderer } from "../../renderer/renderer.js";
import { SimulationLayer } from "../simulation_layer.js";
import { EntityManager } from "../ecs/entity.js";
import { profile_scope } from "../../utility/performance.js";

const entity_preprocessor_pre_update_key = "entity_preprocessor_pre_update";

export class EntityPreprocessor extends SimulationLayer {
  init() {
    this._pre_update_internal = this._pre_update_internal.bind(this);
    this.on_post_render = this.on_post_render.bind(this);
    Renderer.get().on_post_render(this.on_post_render);
  }

  cleanup() {
    Renderer.get().remove_post_render(this.on_post_render);
    EntityManager.process_pending_deletes();
  }

  pre_update(delta_time) {
    super.pre_update(delta_time);
    profile_scope(entity_preprocessor_pre_update_key, this._pre_update_internal);
  }

  _pre_update_internal() {
    EntityManager.process_pending_deletes();
  }

  on_post_render() {
    EntityManager.sync_all_buffers();
  }
}
