import { EntityManager } from "../../engine/src/core/ecs/entity.js";
import { LightFragment } from "../../engine/src/core/ecs/fragments/light_fragment.js";
import { LightType } from "../../engine/src/core/minimal.js";
import { delete_entity } from "../../engine/src/core/ecs/entity_utils.js";
import { SharedEnvironmentData } from "../../engine/src/core/shared_data.js";
import { Scene } from "../../engine/src/core/scene.js";
import { button, UIContext } from "../../engine/src/ui/2d/immediate.js";
import { TrainingDemo } from "./ml_models.js";

const mint = "#5df5cd";
const coral = "#ff886c";
const gold = "#ffd078";
const ice = "#88caff";
const paper = "#eff7ff";
const muted = "#a1b6cc";
const mono = "14px Menlo, Consolas, monospace";
const title = '600 25px Poppins, "Avenir Next", sans-serif';
const dash = [5, 5];
const bits = ["0   0", "0   1", "1   0", "1   1"];
const sine_labels = ["IN", "16", "16 + SKIP", "8", "OUT"];
const xor_labels = ["IN", "12", "6", "SOFTMAX"];

function text(ctx, str, x, y, color = muted, font = mono, align = "left") {
  ctx.fillStyle = color;
  ctx.font = font;
  ctx.textAlign = align;
  ctx.fillText(str, x, y);
}

function rect(ctx, x, y, w, h, radius, color) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, radius);
  ctx.fillStyle = color;
  ctx.fill();
}

function dot(ctx, x, y, radius, color) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}

function node_y(index, count) {
  return 245 + (index - (count - 1) / 2) * Math.min(64, 270 / Math.max(1, count - 1));
}

/** The last row of each dense parameter matrix is bias, not a visible input. */
function draw_network(ctx, model, row, labels) {
  const stride = 464 / (model.columns.length - 1);
  for (let i = 0; i < model.connections.length; i++) {
    const weights = model.connections[i].params;
    const inputs = weights.shape[0] - 1;
    const outputs = weights.shape[1];
    const x = 56 + i * stride;
    for (let j = 0; j < inputs; j++) {
      const y = node_y(j, inputs);
      for (let k = 0; k < outputs; k++) {
        const weight = weights.data[j * outputs + k];
        const magnitude = Math.min(1, Math.abs(weight));
        ctx.globalAlpha = (0.06 + magnitude * 0.58) * Math.min(1, 10 / Math.sqrt(inputs * outputs));
        ctx.lineWidth = 0.6 + magnitude * 1.4;
        ctx.strokeStyle = weight < 0 ? coral : mint;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + stride, node_y(k, outputs));
        ctx.stroke();
      }
    }
  }
  ctx.globalAlpha = 1;
  for (let i = 0; i < model.columns.length; i++) {
    const layer = model.columns[i];
    const tensor = i === 0 ? layer.current_input_batch : layer.cached_output;
    const x = 56 + i * stride;
    text(ctx, labels[i], x, 407, muted, mono, "center");
    for (let j = 0; j < tensor.length; j++) {
      const value = tensor.data[row * tensor.length + j];
      const strength = Math.min(1, Math.abs(value));
      const y = node_y(j, tensor.length);
      const radius = tensor.length <= 2 ? 13 : 7;
      const color = value < 0 ? coral : mint;
      ctx.globalAlpha = strength * 0.17;
      dot(ctx, x, y, radius * 1.65, color);
      ctx.globalAlpha = 1;
      dot(ctx, x, y, radius, "#52657a");
      dot(ctx, x, y, radius - 1, "#091522");
      dot(ctx, x, y, (radius - 2) * Math.sqrt(strength), color);
    }
  }
}

function draw_panel(ctx, name, subtitle, loss_name, model, row, labels, accent) {
  rect(ctx, 0, 0, 576, 650, 20, "#293e53");
  rect(ctx, 1, 1, 574, 648, 19, "#101d2e");
  rect(ctx, 24, 24, 5, 48, 2, accent);
  text(ctx, name, 43, 37, paper, title);
  text(ctx, subtitle, 43, 65);
  text(ctx, loss_name, 550, 30, muted, mono, "right");
  text(
    ctx,
    model.loss.loss.data[0].toFixed(6),
    550,
    58,
    accent,
    "bold 21px Menlo, monospace",
    "right"
  );
  rect(ctx, 14, 88, 548, 338, 13, "#091524");
  draw_network(ctx, model, row, labels);
}

function draw_sine(ctx, demo, sample) {
  draw_panel(
    ctx,
    "Sine regression",
    `Residual tanh   /   x = ${demo.sine_x[sample].toFixed(3)}`,
    "MEAN SQUARED ERROR",
    demo.sine,
    sample,
    sine_labels,
    mint
  );
  text(ctx, "sin(πx)", 24, 455, gold);
  text(ctx, "Prediction", 118, 455, mint);
  const values = demo.sine.output.cached_output.data;
  text(ctx, `y = ${values[sample].toFixed(4)}`, 550, 455, paper, mono, "right");
  let peak = 1;
  for (let i = 0; i < values.length; i++) peak = Math.max(peak, Math.abs(values[i]));
  const scale = 58 / peak;
  for (let i = 0; i <= 8; i++) rect(ctx, 32 + 64 * i, 478, 1, 128, 0, "#253549");
  rect(ctx, 32, 542, 512, 1, 0, "#405269");
  text(ctx, "-1", 24, 624);
  text(ctx, "0", 284, 624);
  text(ctx, "1", 540, 624);
  ctx.save();
  ctx.setLineDash(dash);
  ctx.strokeStyle = gold;
  ctx.lineWidth = 5;
  ctx.beginPath();
  for (let i = 0; i < demo.sine_y.length; i++)
    ctx.lineTo(32 + 16 * i, 542 - scale * demo.sine_y[i]);
  ctx.stroke();
  ctx.restore();
  ctx.strokeStyle = mint;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < values.length; i++) ctx.lineTo(32 + 16 * i, 542 - scale * values[i]);
  ctx.stroke();
  const x = 32 + 16 * sample;
  rect(ctx, x, 478, 1, 128, 0, mint);
  dot(ctx, x, 542 - scale * values[sample], 5, paper);
}

function draw_xor(ctx, demo, pair) {
  draw_panel(
    ctx,
    "XOR classification",
    `Tanh + softmax   /   ${bits[pair]}`,
    "CROSS-ENTROPY",
    demo.xor,
    pair,
    xor_labels,
    ice
  );
  text(ctx, "BITS", 38, 455);
  text(ctx, "TARGET", 122, 455);
  text(ctx, "P(XOR = 1)", 224, 455);
  for (let i = 0; i < 4; i++) {
    const y = 491 + 40 * i;
    const probability = demo.xor.output.cached_output.data[2 * i + 1];
    if (i === pair) {
      rect(ctx, 16, y - 18, 544, 36, 8, "#203955");
      rect(ctx, 16, y - 12, 4, 24, 2, ice);
    }
    text(ctx, bits[i], 38, y, paper);
    text(ctx, demo.xor_y[2 * i + 1], 142, y, paper);
    rect(ctx, 224, y - 5, 225, 10, 5, "#30435a");
    rect(ctx, 224, y - 5, 225 * probability, 10, 5, ice);
    text(ctx, `${(100 * probability).toFixed(2)}%`, 540, y, ice, mono, "right");
  }
}

export class MLScene extends Scene {
  show_scene_settings = false;
  draw_command = { z_order: -1, draw: this.draw.bind(this) };
  reset_button = {
    background_color: mint,
    hover_color: "#a4ffe8",
    text_color: "#082921",
  };

  init(parent_context) {
    super.init(parent_context);
    SharedEnvironmentData.set_skybox("default_scene_skybox", [
      "engine/textures/gradientbox/px.ktx2",
      "engine/textures/gradientbox/nx.ktx2",
      "engine/textures/gradientbox/ny.ktx2",
      "engine/textures/gradientbox/py.ktx2",
      "engine/textures/gradientbox/pz.ktx2",
      "engine/textures/gradientbox/nz.ktx2",
    ]);
    this.light_entity = EntityManager.create_entity([LightFragment]);
    const light = EntityManager.get_fragment(this.light_entity, LightFragment);
    light.type = LightType.DIRECTIONAL;
    light.color = [1, 1, 1];
    light.intensity = 3;
    light.position = [50, 0, 0];
    light.active = true;

    this.show_dev_cursor();
    this.demo = new TrainingDemo();
    this.elapsed = 0;
  }

  cleanup() {
    delete_entity(this.light_entity);
    this.demo.destroy();
    this.demo = null;
    super.cleanup();
  }

  update(delta_time) {
    super.update(delta_time);
    const { width, height } = UIContext.canvas_size;
    this.stacked = width < height * 0.86;
    const w = this.stacked ? 608 : 1200;
    const h = this.stacked ? 1466 : 800;
    const scale = Math.min(width / w, height / h);
    this.scale = scale;
    this.left = (width - scale * w) / 2;
    this.top = (height - scale * h) / 2;
    const reset = this.reset_button;
    reset.x = this.left + (w - 196) * scale;
    reset.y = this.top + 22 * scale;
    reset.width = 180 * scale;
    reset.height = 44 * scale;
    reset.corner_radius = 12 * scale;
    reset.font = `bold ${15 * scale}px Poppins, sans-serif`;
    if (button("Reset networks", reset).clicked) {
      this.demo.reset();
      this.elapsed = 0;
    }
    this.demo.tick(delta_time);
    this.elapsed += delta_time;
    UIContext.draw_commands.push(this.draw_command);
  }

  draw(ctx) {
    const { width, height } = ctx.canvas;
    ctx.save();
    const backdrop = ctx.createLinearGradient(0, 0, width, height);
    backdrop.addColorStop(0, "#123237");
    backdrop.addColorStop(0.45, "#060e1b");
    backdrop.addColorStop(1, "#162941");
    ctx.fillStyle = backdrop;
    ctx.fillRect(0, 0, width, height);
    ctx.translate(this.left, this.top);
    ctx.scale(this.scale, this.scale);
    ctx.textBaseline = "middle";
    text(ctx, "Network lab", 16, 43, paper, "bold 32px Poppins, sans-serif");
    dot(ctx, 257, 43, 5, mint);
    text(ctx, `STEP ${this.demo.step}`, 272, 43, mint);
    const baseline = this.stacked ? 1436 : 770;
    dot(ctx, 24, baseline, 5, mint);
    text(ctx, "Positive", 38, baseline);
    dot(ctx, 138, baseline, 5, coral);
    text(ctx, "Negative", 152, baseline);
    text(ctx, "Node fill = activation   /   Line = weight", 238, baseline);
    ctx.translate(16, 86);
    draw_sine(ctx, this.demo, Math.floor(this.elapsed * 3) % this.demo.sine_x.length);
    ctx.translate(this.stacked ? 0 : 592, this.stacked ? 666 : 0);
    draw_xor(ctx, this.demo, Math.floor(this.elapsed) % 4);
    ctx.restore();
  }
}
