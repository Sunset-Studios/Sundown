// ═══════════════════════════════════════════════════════════════════════════════
// SceneSettingsPanel — Sundown samples
// ═══════════════════════════════════════════════════════════════════════════════

import { SimulationLayer } from "../engine/src/core/simulation_layer.js";
import { EntityManager } from "../engine/src/core/ecs/entity.js";
import { LightFragment } from "../engine/src/core/ecs/fragments/light_fragment.js";
import { LightType } from "../engine/src/core/minimal.js";
import { InputProvider } from "../engine/src/input/input_provider.js";
import { InputKey } from "../engine/src/input/input_types.js";
import * as UI from "../engine/src/ui/2d/immediate.js";

const panel_width = 352;
const panel_inset = 16;
const toggle_key = InputKey.K_h;
const widget_namespace = "scene_settings.";
const accent_color = "#c5b5ff";
const label_config = {
  x: 0,
  y: 0,
  width: "100%",
  height: 18,
  font: "600 12px system-ui, sans-serif",
  text_color: "#bcc1d2",
  text_align: "left",
  text_valign: "middle",
};

const scene_settings_panel_config = {
  layout: "column",
  gap: 8,
  x: panel_inset,
  y: panel_inset,
  anchor_x: "right",
  width: panel_width,
  padding: 12,
  background_color: "rgba(19,22,32,0.97)",
  border: "2px solid #41445c",
  corner_radius: 16,
};

const eyebrow_config = {
  ...label_config,
  text_padding: 6,
  font: "700 10px system-ui, sans-serif",
  text_color: accent_color,
};

const header_config = {
  x: 0,
  y: 0,
  width: "100%",
  height: 38,
};

const header_button_config = {
  ...header_config,
  hover_color: "#2b2c42",
  corner_radius: 8,
  font: "650 20px system-ui, sans-serif",
  text_color: "#f6f6fb",
  text_align: "left",
  text_padding: 6,
};

const chevron_config = {
  ...label_config,
  x: 8,
  width: 24,
  height: "100%",
  anchor_x: "right",
  text_align: "center",
  font: "600 16px system-ui, sans-serif",
  text_color: accent_color,
};

const lighting_card_config = {
  layout: "column",
  x: 0,
  y: 0,
  gap: 8,
  width: "100%",
  padding: 8,
  background_color: "#1c2030",
  border: "2px solid #303449",
  corner_radius: 12,
};

const lighting_header_config = {
  ...header_config,
  height: 32,
};

const lighting_button_config = {
  ...header_button_config,
  height: "100%",
  background_color: "#2a2740",
  hover_color: "#393254",
  font: "650 13px system-ui, sans-serif",
  text_color: "#e0d7ff",
  text_padding: 10,
};

const lighting_fields_config = {
  layout: "column",
  x: 0,
  y: 0,
  gap: 10,
  width: "100%",
  padding: 4,
};

const tip_row_config = {
  layout: "row",
  x: 0,
  y: 0,
  gap: 6,
  width: "100%",
  height: 34,
  padding_left: 6,
  padding_top: 8,
  border_top: "2px solid #303449",
};

const tip_label_config = {
  ...label_config,
  width: 25,
  height: 22,
  font: eyebrow_config.font,
  text_color: accent_color,
};

const tip_key_config = {
  ...tip_label_config,
  width: 24,
  background_color: "#2a2740",
  border: "2px solid #4e456b",
  corner_radius: 5,
  font: "600 11px monospace",
  text_align: "center",
};

const tip_text_config = {
  ...label_config,
  width: "fit-content",
  height: 22,
  font: "12px system-ui, sans-serif",
};

const scene_settings_slider_config = {
  x: 0,
  y: 0,
  mode: "numeric",
  background_color: "#242838",
  hover_color: "#35304b",
  active_color: "#453967",
  text_color: "#f4f2ff",
  font: "12px monospace",
  corner_radius: 6,
};

const scene_settings_vector_field_config = {
  label_config,
  component_config: {
    background_color: "#242838",
    corner_radius: 6,
  },
  component_label_config: {
    width: 28,
    corner_radius_top_left: 6,
    corner_radius_bottom_left: 6,
    font: "700 11px system-ui, sans-serif",
  },
  component_label_styles: [
    { text_color: "#ffb2bf", background_color: "#422d3d" },
    { text_color: "#9ee3c2", background_color: "#273d3b" },
    { text_color: "#a9caff", background_color: "#2b3752" },
  ],
};

const intensity_slider_config = {
  ...scene_settings_slider_config,
  id: `${widget_namespace}intensity`,
  width: "100%",
  height: 30,
  min: 0,
  max: 100,
  step: 0.1,
  precision: 1,
  scrub_speed: 0.1,
  show_fill: true,
  fill_color: "rgba(180,151,255,0.22)",
};

const intensity_field_config = {
  layout: "column",
  x: 0,
  y: 0,
  width: "100%",
  height: 52,
  gap: 4,
};

const direction_field_config = {
  ...scene_settings_vector_field_config,
  id: `${widget_namespace}direction`,
  label: "Direction",
  components: ["X", "Y", "Z"],
  slider_config: { ...scene_settings_slider_config, min: -1, max: 1, step: 0.01, precision: 2 },
};

const color_field_config = {
  ...scene_settings_vector_field_config,
  id: `${widget_namespace}color`,
  label: "Color",
  components: ["R", "G", "B"],
  slider_config: { ...scene_settings_slider_config, min: 0, max: 1, step: 0.01, precision: 2 },
};

const no_light_label_config = { ...label_config, height: 28 };
const cursor_config = { icon: "engine/sprites/cursor.png", width: 25, height: 25 };

export class SceneSettingsPanel extends SimulationLayer {
  scene_switcher = null;
  is_visible = true;
  is_open = true;
  directional_light_section_open = true;
  panel_config = { ...scene_settings_panel_config };

  constructor(scene_switcher) {
    super();
    this.name = "SceneSettingsPanel";
    this.scene_switcher = scene_switcher;
  }

  post_update(delta_time) {
    super.post_update(delta_time);

    // Scene input fields process typing first, so an H typed there is not a shortcut.
    if (InputProvider.get_action(toggle_key)) {
      this.is_visible = !this.is_visible;
      if (!this.is_visible) this.release_slider_capture();
    }
    if (!this.is_visible) return;

    const active_scene = this.scene_switcher.scenes[this.scene_switcher.current_scene_index];
    if (active_scene?.show_scene_settings === false) return;
    // Draw a panel cursor only when the scene isn't already drawing one for its own tools.
    if (active_scene?.dev_cursor_enabled && !active_scene.dev_cursor_visible) {
      UI.cursor(cursor_config);
    }

    this.panel_config.width = Math.min(
      panel_width,
      UI.UIContext.canvas_size.width - 2 * panel_inset
    );
    if (this.panel_config.width <= 0) return;
    UI.panel(this.panel_config, () => {
      UI.label("SUNDOWN  /  SCENE TOOLS", eyebrow_config);
      UI.panel(header_config, () => {
        const panel_header = UI.button("Scene settings", header_button_config);
        if (panel_header.clicked) {
          this.is_open = !this.is_open;
          if (!this.is_open) this.release_slider_capture();
        }
        UI.label(this.is_open ? "⌄" : "›", chevron_config);
      });

      if (this.is_open) this.render_lighting_card(active_scene);

      UI.panel(tip_row_config, () => {
        UI.label("TIP", tip_label_config);
        UI.label("H", tip_key_config);
        UI.label("Hide or show this panel", tip_text_config);
      });
    });
  }

  release_slider_capture() {
    // A slider removed mid-drag won't see the pointer release in a later frame.
    const slider_state = UI.UIContext.slider_state;
    if (slider_state.active_widget_id?.startsWith(`2d:${widget_namespace}`)) {
      slider_state.active_widget_id = null;
    }
  }

  render_lighting_card(scene) {
    UI.panel(lighting_card_config, () => {
      UI.panel(lighting_header_config, () => {
        const section_header = UI.button("Directional light", lighting_button_config);
        if (section_header.clicked) {
          this.directional_light_section_open = !this.directional_light_section_open;
          if (!this.directional_light_section_open) this.release_slider_capture();
        }
        UI.label(this.directional_light_section_open ? "⌄" : "›", chevron_config);
      });

      if (!this.directional_light_section_open) return;

      const light = this.find_directional_light(scene);
      UI.panel(lighting_fields_config, () => {
        if (light) {
          this.render_directional_light_fields(light);
        } else {
          UI.label("No active directional light in this scene", no_light_label_config);
        }
      });
    });
  }

  find_directional_light(scene) {
    const entity_lists = [scene?.entities, scene?.scene_entities];
    let fallback = null;

    for (const entities of entity_lists) {
      if (!Array.isArray(entities)) continue;

      for (const entity of entities) {
        if (
          !EntityManager.entity_exists(entity) ||
          !EntityManager.has_fragment(entity, LightFragment)
        ) {
          continue;
        }

        const light = EntityManager.get_fragment(entity, LightFragment);
        if (light.type !== LightType.DIRECTIONAL || !light.active) continue;
        if (light.is_primary_sun) return light;
        fallback ??= light;
      }
    }

    return fallback;
  }

  render_directional_light_fields(light) {
    const position = light.position;
    const direction_length = Math.hypot(position[0], position[1], position[2]);
    let direction = [position[0], position[1], position[2]];

    // Existing scenes use an arbitrary-length position vector for directional lights.
    // Bring legacy values into the editor's -1..1 component range once, then preserve
    // the edited components exactly. Lighting and shadow code normalize this vector.
    if (direction_length < 0.0001) {
      direction = [0, -1, 0];
      light.position = [...direction, position[3]];
      light.shadows_dirty = 1;
    } else if (direction.some((component) => Math.abs(component) > 1)) {
      direction = direction.map((component) => component / direction_length);
      light.position = [...direction, position[3]];
      light.shadows_dirty = 1;
    }

    const direction_result = UI.vector_field(direction, direction_field_config);
    if (
      direction_result.changed &&
      Math.hypot(direction_result.value[0], direction_result.value[1], direction_result.value[2]) >=
        0.0001
    ) {
      light.position = [...direction_result.value, position[3]];
      light.shadows_dirty = 1;
    }

    const color_result = UI.vector_field(light.color, color_field_config);
    if (color_result.changed) {
      light.color = color_result.value;
    }

    UI.panel(intensity_field_config, () => {
      UI.label("Intensity", label_config);
      const result = UI.slider(light.intensity, intensity_slider_config);
      if (result.active && result.changed) {
        light.intensity = result.value;
        light.shadows_dirty = 1;
      }
    });
  }
}
