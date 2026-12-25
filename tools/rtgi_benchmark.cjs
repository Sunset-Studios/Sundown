// Run with Electron against the local Vite sample. All pixel math is linear HDR.
const { app, BrowserWindow } = require("electron");
const fs = require("node:fs");
const port = Number(process.argv[2] ?? 5173);
const shadow = process.argv[3] === "shadow";
const scene = shadow ? "ShadowTestScene&shadow_replay" : "BackroomsScene&backrooms_replay";
const folder = shadow ? "dist/rc/shadow" : "dist/rc/backrooms";
app.commandLine.appendSwitch("enable-unsafe-webgpu");
app.commandLine.appendSwitch("force-device-scale-factor", "1");

/** Executed inside the sample so only per-phase statistics cross IPC. */
async function benchmark(shadow) {
  const module_url = (suffix) =>
    performance.getEntriesByType("resource").find((entry) => entry.name.includes(suffix)).name;
  const { Renderer } = await import(module_url("/renderer/renderer.js"));
  const { SharedViewBuffer } = await import(module_url("/core/shared_data.js"));
  const { GPUTimeQuery } = await import(module_url("/renderer/query.js"));
  const wait = () => new Promise(requestAnimationFrame);
  while (!Renderer.get()?.get_frame_number()) await wait();
  const renderer = Renderer.get();
  const tick = async () => {
    const start = renderer.get_frame_number();
    while (start === renderer.get_frame_number()) await wait();
  };
  renderer.set_gi_enabled(true);
  renderer.set_gi_strategy_type("rtgi");
  renderer.set_debug_draw_type(18);
  await tick();
  const gi = renderer.render_strategy.gi;
  const camera = () => SharedViewBuffer.get_view_data(0);
  const [x, y, z] = camera().view_position;
  const device = renderer.device;
  const pixels = 640 * 360;
  const mask = new Uint8Array(pixels * 4);
  const results = {};
  const read = () => {
    const texture = renderer.render_graph.get_physical_image(
      gi.final_gi_texture_indirect_diffuse
    ).image;
    if (texture.width !== 640 || texture.height !== 360 || texture.format !== "rgba16float")
      throw Error("Expected a 640x360 rgba16float RTGI output");
    const buffer = device.createBuffer({
      size: pixels * 8,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 640 * 8 }, [640, 360]);
    device.queue.submit([encoder.finish()]);
    return buffer.mapAsync(GPUMapMode.READ).then(() => {
      const data = new Float16Array(buffer.getMappedRange()).slice();
      buffer.destroy();
      return data;
    });
  };
  for (const mode of shadow ? ["screen", "off", "interval"] : ["interval"]) {
    gi.set_accumulation(mode);
    camera().view_position = [x, y, z, 1];
    for (let i = 0; i < 92; i++) await tick();
    while (renderer.get_frame_number() % 48 !== 0) await tick();
    results[mode] = {};
    for (const moving of [false, true]) {
      const phases = moving ? 4 : 1;
      const count = moving ? 384 : 128;
      const frames = Array.from({ length: phases }, () => []);
      let serial = GPUTimeQuery.latest_serial;
      const spans = [],
        proposals = [];
      const start = performance.now();
      for (let i = 0; i < count; i++) {
        const offset = moving ? (shadow ? 8 : 1.2) * Math.sin((2 * Math.PI * (i % 48)) / 48) : 0;
        camera().view_position = [x + offset, y, z, 1];
        await tick();
        if (serial !== GPUTimeQuery.latest_serial) {
          serial = GPUTimeQuery.latest_serial;
          spans.push(GPUTimeQuery.span_ms);
          const times = GPUTimeQuery.get_results();
          let elapsed = 0;
          for (let pass = 0; pass < GPUTimeQuery.latest_count; pass++) {
            if (GPUTimeQuery.latest_names[pass].endsWith("_emissive_prepare")) {
              elapsed += Number(times[2 * pass + 1] - times[2 * pass]);
            }
          }
          proposals.push(elapsed / 1e6);
        }
        if (!moving || (i >= 48 && i % 12 === 0)) frames[moving ? (i % 48) / 12 : 0].push(read());
      }
      const seconds = (performance.now() - start) / 1000;
      const groups = Array.from({ length: 3 }, () => ({ pixels: 0, mean: 0, deviation: 0 }));
      for (let phase = 0; phase < phases; phase++) {
        const samples = await Promise.all(frames[phase]);
        for (let i = 0; i < pixels; i++) {
          let sum = 0,
            square = 0,
            age = 0;
          for (const sample of samples) {
            const alpha = sample[4 * i + 3];
            if (!alpha) {
              age = -1;
              break;
            }
            const value = 0.3 * sample[4 * i] + 0.6 * sample[4 * i + 1] + 0.1 * sample[4 * i + 2];
            if (!Number.isFinite(value)) throw Error("Non-finite RTGI output");
            sum += value;
            square += value * value;
            age += alpha;
          }
          if (age < 0) continue;
          const mean = sum / samples.length;
          const deviation = Math.sqrt(Math.max(0, square / samples.length - mean * mean));
          const index = phase * pixels + i;
          if (moving && mode === "screen")
            mask[index] = age === samples.length ? 1 : age === 4 * samples.length ? 2 : 0;
          for (let g = 0; g < 3; g++) {
            if (g && (!moving || mask[index] !== g)) continue;
            groups[g].pixels++;
            groups[g].mean += mean;
            groups[g].deviation += deviation;
          }
        }
        frames[phase] = null;
      }
      const result = { seconds, gpu_samples: spans.length };
      if (spans.length) {
        const average = (values) => values.reduce((a, b) => a + b, 0) / values.length;
        result.frame_ms = average(spans);
        result.emissive_ms = average(proposals);
      }
      for (const [index, name] of ["all", "rejected", "persistent"].entries()) {
        const { pixels, mean, deviation } = groups[index];
        if (pixels) result[name] = { pixels, mean: mean / pixels, deviation: deviation / pixels };
      }
      results[mode][moving ? "motion" : "stationary"] = result;
    }
  }
  return results;
}

async function run() {
  fs.mkdirSync(folder, { recursive: true });
  const window = new BrowserWindow({
    width: 960,
    height: 540,
    useContentSize: true,
    show: false,
    webPreferences: { backgroundThrottling: false },
  });
  const page = window.webContents;
  let invalid = false;
  page.on("console-message", (event) => {
    if (event.level === "error" || event.message.includes("webgpu-validation")) {
      invalid = true;
      console.error(event.message);
    }
  });
  await page.loadURL(`http://localhost:${port}/?scene=${scene}`);
  await new Promise((resolve) => setTimeout(resolve, 1800));
  const results = await page.executeJavaScript(`(${benchmark.toString()})(${shadow})`);
  if (invalid) throw Error("Sample reported errors");
  console.log(JSON.stringify(results, null, 2));
  fs.writeFileSync(`${folder}/results.json`, JSON.stringify(results, null, 2));
  fs.writeFileSync(
    `${folder}/interval.png`,
    (await page.capturePage({ stayHidden: true })).toPNG()
  );
}
setTimeout(() => app.exit(2), 180000);
app
  .whenReady()
  .then(run)
  .then(() => app.exit(0))
  .catch((error) => {
    console.error(error);
    app.exit(1);
  });
