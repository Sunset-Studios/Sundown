import { DevConsoleTool } from "./dev_console_tool.js";
import { Renderer } from "../renderer/renderer.js";
import { ResourceCache } from "../renderer/resource_cache.js";
import { CacheTypes } from "../renderer/renderer_types.js";
import { UIContext } from "../ui/2d/immediate.js";

const mint = "#63f5cc";
const blue = "#76caff";
const amber = "#ffc476";
const ink = "#eaf5ff";
const muted = "#91aabd";
const numbers = new Intl.NumberFormat("en-US");
const sample_interval_ms = 100;
const rgba16float_bytes = 8;

function mib(bytes) {
  return (bytes / 1048576).toFixed(1) + " MiB";
}

/** Include retained RTGI allocations, but not shared scene inputs or BVHs. */
function allocation_bytes(type) {
  let total = 0;
  for (const resource of ResourceCache.get().fetch_all(type).values()) {
    const config = resource.config;
    if (!config?.name?.startsWith("rtgi_") && !config?.name?.startsWith("surface_cache_")) continue;
    total +=
      type === CacheTypes.BUFFER
        ? resource.buffer.size
        : config.width * config.height * rgba16float_bytes;
  }
  return total;
}

/** A single asynchronous readback, throttled independently of the render rate. */
export class RTGIStats extends DevConsoleTool {
  gi = null;
  buffer = null;
  busy = false;
  ready = false;
  next_sample = 0;
  counts = new Uint32Array(6);
  history = new Float32Array(60);
  command = { z_order: 10, draw: (ctx) => this.draw(ctx) };

  execute() {
    this.toggle();
  }

  hide() {
    super.hide();
    this.release();
  }

  release() {
    if (this.gi) this.gi.request_stats(null);
    this.gi = null;
    if (!this.busy) this.buffer?.destroy();
    this.buffer = null;
    this.ready = false;
    this.next_sample = 0;
    this.history.fill(0);
  }

  update() {
    if (!this.is_open) return;
    const renderer = Renderer.get();
    const gi = renderer.get_render_strategy()?.gi;
    const current =
      gi?.request_stats && renderer.is_gi_enabled() && gi.final_gi_texture_indirect_diffuse != null
        ? gi
        : null;
    if (current !== this.gi) {
      this.release();
      this.gi = current;
    }
    const now = performance.now();
    if (current && !this.busy && now >= this.next_sample) {
      this.buffer ??= renderer.device.createBuffer({
        label: "rtgi_stats_readback",
        size: this.counts.byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      this.limits = current.request_stats(this);
      this.next_sample = now + sample_interval_ms;
    }
    UIContext.draw_commands.push(this.command);
  }

  read = async () => {
    const buffer = this.buffer;
    if (!buffer) return;
    this.busy = true;
    try {
      await buffer.mapAsync(GPUMapMode.READ);
      if (buffer !== this.buffer) return;
      this.counts.set(new Uint32Array(buffer.getMappedRange()));
      this.buffer_bytes = allocation_bytes(CacheTypes.BUFFER);
      this.image_bytes = allocation_bytes(CacheTypes.IMAGE);
      this.history.copyWithin(0, 1);
      this.history[this.history.length - 1] = this.counts[0] + this.counts[1];
      this.ready = true;
    } finally {
      buffer.unmap();
      if (buffer !== this.buffer) buffer.destroy();
      this.busy = false;
    }
  };

  draw(ctx) {
    ctx.save();
    const scale = Math.min(1, ctx.canvas.width / 480, ctx.canvas.height / 368);
    ctx.scale(scale, scale);
    ctx.translate(16, 16);
    ctx.beginPath();
    ctx.roundRect(0, 0, 448, this.ready ? 336 : 86, 12);
    const background = ctx.createLinearGradient(0, 0, 448, 336);
    background.addColorStop(0, "rgba(10,33,40,0.96)");
    background.addColorStop(1, "rgba(7,13,24,0.96)");
    ctx.fillStyle = background;
    ctx.fill();
    ctx.strokeStyle = "#63f5cc55";
    ctx.stroke();
    ctx.textBaseline = "middle";
    text(ctx, "RTGI", 18, 24, mint, 18);
    text(ctx, "// SPLIT RADIANCE CASCADES", 76, 24, ink);
    text(
      ctx,
      this.ready ? "LIVE" : this.gi ? "SAMPLING" : "IDLE",
      430,
      24,
      this.ready ? mint : muted,
      12,
      "right"
    );
    if (this.ready) this.draw_metrics(ctx);
    else
      text(
        ctx,
        this.gi ? "Waiting for GPU counters..." : "Waiting for an active RTGI scene.",
        18,
        60,
        muted
      );
    ctx.restore();
  }

  draw_metrics(ctx) {
    const rays = this.counts[0] + this.counts[1];
    text(ctx, "DIFFUSE RAYS / FRAME", 18, 56, muted);
    text(ctx, numbers.format(rays), 18, 83, mint, 26);
    let peak = 1;
    for (let i = 0; i < this.history.length; i++) peak = Math.max(peak, this.history[i]);
    ctx.fillStyle = mint;
    for (let i = 0; i < this.history.length; i++) {
      const height = (42 * this.history[i]) / peak;
      ctx.globalAlpha = i === this.history.length - 1 ? 1 : 0.15 + (0.55 * i) / this.history.length;
      ctx.fillRect(191 + i * 4, 94 - height, 3, height);
    }
    ctx.globalAlpha = 1;
    text(
      ctx,
      `Pixel ${numbers.format(this.counts[0])}   +   Cache ${numbers.format(this.counts[1])}`,
      18,
      114,
      ink
    );
    let total = 0;
    let capacity = 0;
    for (let i = 0; i < this.limits.length; i++) {
      const limit = this.limits[i];
      const used = Math.min(this.counts[i + 2], limit);
      total += used;
      capacity += limit;
      const ratio = used / limit;
      const color = ratio >= 0.9 ? amber : blue;
      const y = 173 + i * 24;
      text(ctx, `C${i}`, 18, y, color);
      ctx.fillStyle = "#233644";
      ctx.fillRect(48, y - 3, 186, 6);
      ctx.fillStyle = color;
      ctx.fillRect(48, y - 3, 186 * ratio, 6);
      text(ctx, `${numbers.format(used)} / ${numbers.format(limit)}`, 367, y, ink, 12, "right");
      text(ctx, (ratio * 100).toFixed(1) + "%", 430, y, color, 12, "right");
    }
    text(ctx, "ALLOCATED PROBES", 18, 145, muted);
    text(
      ctx,
      `${numbers.format(total)} / ${numbers.format(capacity)}`,
      430,
      145,
      blue,
      14,
      "right"
    );
    ctx.fillStyle = "#29404d";
    ctx.fillRect(18, 263, 412, 1);
    text(ctx, "RTGI GPU MEMORY  /  EST.", 18, 285, muted);
    text(ctx, mib(this.buffer_bytes + this.image_bytes), 430, 285, ink, 16, "right");
    text(
      ctx,
      `Buffers ${mib(this.buffer_bytes)}   +   Textures ${mib(this.image_bytes)}`,
      18,
      313,
      ink
    );
  }
}

function text(ctx, value, x, y, color, size = 12, align = "left") {
  ctx.font = `${size > 12 ? "bold " : ""}${size}px monospace`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(value, x, y);
}
