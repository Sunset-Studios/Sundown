import { EntityManager } from "../../engine/src/core/ecs/entity.js";
import { LightFragment } from "../../engine/src/core/ecs/fragments/light_fragment.js";
import { LightType } from "../../engine/src/core/minimal.js";
import { delete_entity } from "../../engine/src/core/ecs/entity_utils.js";
import { SharedEnvironmentData } from "../../engine/src/core/shared_data.js";
import { Scene } from "../../engine/src/core/scene.js";
import { button, UIContext } from "../../engine/src/ui/2d/immediate.js";
import { TrainingDemo } from "./ml_models.js";
import { MLOpsCPU } from "../../engine/src/ml/ops/ops.js";
import { MLOpsGPU } from "../../engine/src/ml/ops/gpu_backend.js";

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
  return 164 + (index - (count - 1) / 2) * Math.min(48, 162 / Math.max(1, count - 1));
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
    text(ctx, labels[i], x, 261, muted, mono, "center");
    for (let j = 0; j < tensor.length; j++) {
      const value = tensor.data[row * tensor.length + j];
      const strength = Math.min(1, Math.abs(value));
      const y = node_y(j, tensor.length);
      const radius = tensor.length <= 2 ? 10 : 4.5;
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
  rect(ctx, 0, 0, 576, 418, 20, "#293e53");
  rect(ctx, 1, 1, 574, 416, 19, "#101d2e");
  rect(ctx, 24, 17, 5, 41, 2, accent);
  text(ctx, name, 43, 29, paper, title);
  text(ctx, subtitle, 43, 53);
  text(ctx, loss_name, 550, 22, muted, mono, "right");
  text(
    ctx,
    model.loss.loss.data[0].toFixed(6),
    550,
    48,
    accent,
    "bold 21px Menlo, monospace",
    "right"
  );
  rect(ctx, 14, 73, 548, 202, 13, "#091524");
  draw_network(ctx, model, row, labels);
}

function draw_sine(ctx, demo, sample, backend) {
  draw_panel(
    ctx,
    `${backend} · Sine regression`,
    `STEP ${demo.step}  ·  ${demo.step_ms.toFixed(2)} ms  ·  x = ${demo.sine_x[sample].toFixed(2)}`,
    "MEAN SQUARED ERROR",
    demo.sine,
    sample,
    sine_labels,
    mint
  );
  text(ctx, "sin(πx)", 24, 295, gold);
  text(ctx, "Inference", 118, 295, mint);
  const values = demo.sine.output.cached_output.data;
  text(ctx, `y = ${values[sample].toFixed(4)}`, 550, 295, paper, mono, "right");
  let peak = 1;
  for (let i = 0; i < values.length; i++) peak = Math.max(peak, Math.abs(values[i]));
  const scale = 41 / peak;
  for (let i = 0; i <= 8; i++) rect(ctx, 32 + 64 * i, 306, 1, 88, 0, "#253549");
  rect(ctx, 32, 350, 512, 1, 0, "#405269");
  text(ctx, "-1", 24, 405);
  text(ctx, "0", 284, 405);
  text(ctx, "1", 540, 405);
  ctx.save();
  ctx.setLineDash(dash);
  ctx.strokeStyle = gold;
  ctx.lineWidth = 5;
  ctx.beginPath();
  for (let i = 0; i < demo.sine_y.length; i++)
    ctx.lineTo(32 + 16 * i, 350 - scale * demo.sine_y[i]);
  ctx.stroke();
  ctx.restore();
  ctx.strokeStyle = mint;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < values.length; i++) ctx.lineTo(32 + 16 * i, 350 - scale * values[i]);
  ctx.stroke();
  const x = 32 + 16 * sample;
  rect(ctx, x, 306, 1, 88, 0, mint);
  dot(ctx, x, 350 - scale * values[sample], 5, paper);
}

function draw_xor(ctx, demo, pair, backend) {
  draw_panel(
    ctx,
    `${backend} · XOR classification`,
    `STEP ${demo.step}  ·  ${demo.step_ms.toFixed(2)} ms  ·  ${bits[pair]}`,
    "CROSS-ENTROPY",
    demo.xor,
    pair,
    xor_labels,
    ice
  );
  text(ctx, "BITS", 38, 295);
  text(ctx, "TARGET", 122, 295);
  text(ctx, "P(XOR = 1)", 224, 295);
  for (let i = 0; i < 4; i++) {
    const y = 317 + 25 * i;
    const probability = demo.xor.output.cached_output.data[2 * i + 1];
    if (i === pair) {
      rect(ctx, 16, y - 11, 544, 22, 8, "#203955");
      rect(ctx, 16, y - 9, 4, 18, 2, ice);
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
    this.cpu_demo = new TrainingDemo({ backend: MLOpsCPU, seed: 42, live_inference: true });
    this.gpu_demo = null;
    this.gpu_backend = null;
    this.gpu_pending = null;
    this.gpu_error = null;
    this.reset_requested = false;
    this.elapsed = 0;
    const token = (this.gpu_token = (this.gpu_token ?? 0) + 1);
    MLOpsGPU.from_renderer()
      .then((backend) => {
        if (this.gpu_token !== token) {
          backend.dispose();
          return;
        }
        this.gpu_backend = backend;
        this.gpu_demo = new TrainingDemo({ backend, seed: 42, live_inference: true });
      })
      .catch((error) => {
        if (this.gpu_token !== token) return;
        this.gpu_error = error.message;
        console.error("GPU ML initialization failed:", error);
      });
  }

  cleanup() {
    delete_entity(this.light_entity);
    this.gpu_token++;
    this.cpu_demo?.destroy();
    this.gpu_demo?.destroy();
    this.gpu_backend?.dispose();
    this.cpu_demo = this.gpu_demo = this.gpu_backend = this.gpu_pending = null;
    super.cleanup();
  }

  update(delta_time) {
    super.update(delta_time);
    const { width, height } = UIContext.canvas_size;
    this.stacked = width < height * 0.86;
    const w = this.stacked ? 608 : 1200;
    const h = this.stacked ? 1840 : 985;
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
    if (button("Reset networks", reset).clicked) this.reset_requested = true;
    if (this.reset_requested && !this.gpu_pending) {
      this.cpu_demo.reset();
      this.gpu_demo?.reset();
      this.elapsed = 0;
      this.reset_requested = false;
    }
    if (!this.reset_requested) {
      this.cpu_demo.tick(delta_time);
      if (this.gpu_demo && !this.gpu_pending && !this.gpu_error) {
        const token = this.gpu_token;
        const demo = this.gpu_demo;
        this.gpu_pending = Promise.resolve()
          .then(() => (this.gpu_token === token ? demo.tick(delta_time) : null))
          .catch((error) => {
            if (this.gpu_token !== token) return;
            this.gpu_error = error.message;
            console.error("GPU ML training failed:", error);
          })
          .finally(() => {
            if (this.gpu_token === token) this.gpu_pending = null;
          });
      }
    }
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
    text(ctx, "Network lab", 16, 30, paper, "bold 30px Poppins, sans-serif");
    text(
      ctx,
      "CPU / WebGPU  ·  matched seeds  ·  post-update inference  ·  time = both networks + sync",
      16,
      62,
      muted
    );
    const baseline = this.stacked ? 1805 : 957;
    dot(ctx, 24, baseline, 5, mint);
    text(ctx, "Positive", 38, baseline);
    dot(ctx, 138, baseline, 5, coral);
    text(ctx, "Negative", 152, baseline);
    text(ctx, "Node fill = activation  /  Line = weight", 238, baseline);
    const sample = Math.floor(this.elapsed * 3) % 33;
    const pair = Math.floor(this.elapsed) % 4;
    const demos = [this.cpu_demo, this.gpu_demo];
    for (let i = 0; i < 2; i++) {
      const backend = i === 0 ? "CPU" : "GPU";
      const demo = demos[i]?.display;
      for (let j = 0; j < 2; j++) {
        const x = 16 + (this.stacked ? 0 : j * 592);
        const y = 82 + (this.stacked ? i * 2 + j : i) * 433;
        ctx.save();
        ctx.translate(x, y);
        if (demo && !(i === 1 && this.gpu_error)) {
          if (j === 0) draw_sine(ctx, demo, sample, backend);
          else draw_xor(ctx, demo, pair, backend);
        } else {
          rect(ctx, 0, 0, 576, 418, 20, "#101d2e");
          text(
            ctx,
            `${backend} · ${j === 0 ? "Sine regression" : "XOR classification"}`,
            24,
            30,
            paper,
            title
          );
          text(
            ctx,
            this.gpu_error
              ? "GPU unavailable — see diagnostics"
              : "Waiting for first completed step…",
            24,
            80,
            this.gpu_error ? coral : muted
          );
        }
        ctx.restore();
      }
    }
    ctx.restore();
  }
}
