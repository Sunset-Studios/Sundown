const { app, BrowserWindow } = require("electron"),
  fs = require("node:fs"),
  path = require("node:path"),
  zlib = require("node:zlib");
const [port, scene, out, mode = "interval", countArg = "120"] = process.argv.slice(2),
  count = +countArg;
app.commandLine.appendSwitch("enable-unsafe-webgpu");
app.commandLine.appendSwitch("force-device-scale-factor", "1");
app.commandLine.appendSwitch("disable-background-timer-throttling");
async function prepare(
  scene,
  mode,
  count,
  ablate,
  baseline_resolve,
  baseline_kernel,
  baseline_context,
  baseline_temporal
) {
  const resource = (s) =>
    performance.getEntriesByType("resource").find((e) => e.name.includes(s)).name;
  const { Renderer } = await import(resource("/renderer/renderer.js"));
  const { SharedViewBuffer, SharedFrameInfoBuffer } = await import(
    resource("/core/shared_data.js")
  );
  const { default: SimulationCore } = await import(resource("/core/simulation_core.js"));
  const { are_engine_assets_ready } = await import(resource("/utility/asset_readiness.js"));
  const raf = () => new Promise(requestAnimationFrame);
  while (!Renderer.get()?.get_frame_number()) await raf();
  const r = Renderer.get(),
    d = r.device;
  while (!are_engine_assets_ready()) await raf();
  r.set_taa_enabled(true);
  r.set_gi_enabled(true);
  r.set_gi_strategy_type("ptgi");
  r.set_shadows_enabled(true);
  r.set_reflection_enabled(true);
  r.set_ao_enabled(true);
  r.set_debug_draw_type(0);
  let f = r.get_frame_number();
  while (r.get_frame_number() < f + 24) await raf();
  await d.queue.onSubmittedWorkDone();
  const camera = () => SharedViewBuffer.get_view_data(SharedFrameInfoBuffer.get_view_index());
  let budget = 0,
    i = -120,
    audit_index = 1000;
  const oldUpdate = SimulationCore.update,
    oldRender = r.render,
    oldSet = SharedFrameInfoBuffer.set_frame_index;
  const fixed = {
    SciFiCityScene: [[-25, 50, -28], [-22, 49, -30], 34, 100, 5],
    ShadowTestScene: [[203, 14, 169], [203, 14, 141], 2, 190, 7],
    SponzaScene: [[4.5, 7.5, -0.6], [-4.5, 7.5, -0.6], -11, -90, 10],
    BackroomsScene: [[28.364, 1.766, -31.43], [-16.9, 1.766, -31.43], -0.46, 268.24, 0],
  };
  const initial = camera(),
    p0 = Array.from(initial.view_position).slice(0, 3),
    q0 = Array.from(initial.view_rotation),
    dir = Array.from(initial.forward).slice(0, 3);
  const speed =
    {
      SolarECSTestScene: 5,
      RenderingScene: 9,
      BVHScene: 16,
      VoxelTerrainScene: 18,
      ObjectPaintingScene: 2,
      GLTFModelScene: 4,
      TexturesScene: 9,
      GITestScene: 7,
      SSSTestScene: 3,
      UI3DTestScene: 2,
      OfficeTestScene: 2.5,
      LivingRoomScene: 8,
      CityScene: 15,
      SciFiCityScene: 18,
      MLScene: 2,
    }[scene] || 5;
  const n = Math.hypot(dir[0], dir[2]) || 1,
    forward = [dir[0] / n, 0, dir[2] / n],
    right = [forward[2], 0, -forward[0]];
  const start = fixed[scene]?.[0] || p0,
    end = fixed[scene]?.[1] || p0.map((x, k) => x + forward[k] * speed + right[k] * speed * 0.45);
  function quatEuler(pitch, yaw) {
    const x = (pitch * Math.PI) / 360,
      y = (yaw * Math.PI) / 360,
      sx = Math.sin(x),
      cx = Math.cos(x),
      sy = Math.sin(y),
      cy = Math.cos(y);
    return [sx * cy, cx * sy, -sx * sy, cx * cy];
  }
  function mul(a, b) {
    return [
      a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
      a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
      a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
      a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ];
  }
  function pose(idx) {
    const t = Math.max(0, Math.min(1, idx / count)),
      v = camera();
    v.view_position = start.map((x, k) => x + t * (end[k] - x)).concat(1);
    const sway = Math.sin(t * Math.PI * 2);
    let f = fixed[scene];
    v.view_rotation = f
      ? quatEuler(f[2], f[3] + sway * f[4])
      : mul(quatEuler(-2 * Math.sin(t * Math.PI * 2), sway * 9), q0);
  }
  SharedFrameInfoBuffer.set_time(0);
  SharedFrameInfoBuffer.set_frame_index = function () {
    return oldSet.call(this, audit_index++);
  };
  SimulationCore.update = function () {
    if (budget > 0) {
      pose(i);
      i++;
      return oldUpdate.call(this, 1 / 60);
    }
  };
  const { RenderPassFlags } = await import(resource("/renderer/renderer_types.js"));
  const add = r.render_graph.add_pass;
  r.render_graph.add_pass = function (name, ...args) {
    if (false) {
      args[2] = (g, f) => g.get_physical_pass(f.current_pass).dispatch(0, 1, 1);
    }
    let result = add.call(this, name, ...args);
    if (ablate && name === "rtgi_emissive_bin" && mode === "native") {
      const h = r.render_strategy.gi.radiance_cache.ray_work;
      add.call(
        this,
        "audit_clear_far_count",
        RenderPassFlags.GraphLocal,
        { inputs: [h], outputs: [h] },
        (g, f, e) => {
          const b = g.get_physical_buffer(h).buffer;
          e.clearBuffer(b, b.size - (8192 + 2 + 2048 + 4096 + 17) * 32, 4);
        }
      );
    }
    return result;
  };
  let cpu = 0;
  r.render = function (...args) {
    if (budget <= 0) return;
    budget--;
    const t = performance.now();
    const result = oldRender.apply(this, args);
    cpu = performance.now() - t;
    return result;
  };
  const step = async (n) => {
    budget += n;
    while (budget > 0) await raf();
    await d.queue.onSubmittedWorkDone();
  };
  r.render_strategy.gi.set_accumulation(mode);
  const { CVarSystem } = await import(resource("/core/cvar_system.js"));
  CVarSystem.set(
    "renderer.gi.ptgi.transformer",
    {
      off: 0,
      adaptive: 4,
      neural: 5,
      online: 6,
      online_full: 7,
      variance: 8,
      hit_distance: 9,
    }[mode] ?? 0
  );
  r.render_strategy.gi.set_accumulation("denoised");
  if (baseline_kernel) {
    r.render_strategy.gi.online_pass.shader_setup.pipeline_shaders.compute.path = baseline_kernel;
  }
  if (baseline_resolve) {
    r.render_strategy.gi.online_resolve.shader_setup.pipeline_shaders.compute.path =
      baseline_resolve;
  }
  if (baseline_context) {
    r.render_strategy.gi.online_context.shader_setup.pipeline_shaders.compute.path =
      baseline_context;
  }
  if (baseline_temporal) {
    r.render_strategy.gi.history_pass.shader_setup.pipeline_shaders.compute.path =
      baseline_temporal;
  }
  if (baseline_kernel || baseline_resolve || baseline_context || baseline_temporal)
    r.render_graph.recreate_pipeline_states();
  r.render_strategy.gi.reset();
  r.render_strategy.taa.reset_history();
  await step(120);
  const { GPUTimeQuery } = await import(resource("/renderer/query.js"));
  let serial = GPUTimeQuery.latest_serial;
  window.__sample = async () => {
    await step(1);
    for (let j = 0; j < 4 && GPUTimeQuery.latest_serial === serial; j++) await raf();
    if (GPUTimeQuery.latest_serial === serial) return null;
    serial = GPUTimeQuery.latest_serial;
    let t = GPUTimeQuery.get_results(),
      groups = { cpu, frame: GPUTimeQuery.span_ms, gi: 0, emissive: 0, intervals: [] };
    let origin = t[0];
    for (let j = 0; j < GPUTimeQuery.latest_count; j++) {
      let name = GPUTimeQuery.latest_names[j],
        v = Number(t[2 * j + 1] - t[2 * j]) / 1e6;
      groups.intervals.push([
        name,
        Number(t[2 * j] - origin) / 1e6,
        Number(t[2 * j + 1] - origin) / 1e6,
      ]);
      if (name.includes("rtgi") || name.includes("ptgi") || name.includes("surface_cache")) {
        groups.gi += v;
        groups[name] = (groups[name] || 0) + v;
      }
      if (name.endsWith("_emissive_prepare")) groups.emissive += v;
    }
    return groups;
  };
  i = 0;
  return {
    scene,
    start,
    end,
    count,
    mode,
    baseline_resolve,
    baseline_kernel,
    baseline_context,
    baseline_temporal,
    strategy: "ptgi",
    primary_samples: r.render_strategy.gi.primary_sample_count,
    render: r.render_resolution,
  };
}

async function main() {
  fs.mkdirSync(out, { recursive: true });
  let errors = [],
    windows = [],
    samples = [[], []],
    cfg = [];
  for (let p of [port, port]) {
    const w = new BrowserWindow({
        width: 1920,
        height: 1080,
        useContentSize: true,
        show: false,
        webPreferences: { backgroundThrottling: false },
      }),
      wc = w.webContents;
    wc.on("console-message", (e) => {
      if (e.level === "error" || e.message.includes("webgpu-validation")) {
        errors.push(e.message);
        console.error(e.message);
      }
    });
    await wc.loadURL(
      "http://127.0.0.1:" +
        p +
        "/?scene=" +
        scene +
        (scene === "BackroomsScene"
          ? "&backrooms_replay"
          : scene === "ShadowTestScene"
            ? "&shadow_replay"
            : "")
    );
    await new Promise((r) => setTimeout(r, 1000));
    const baseline = windows.length === 0 ? process.env.PTGI_BASELINE_RESOLVE : null;
    const kernel = windows.length === 0 ? process.env.PTGI_BASELINE_KERNEL : null;
    const context = windows.length === 0 ? process.env.PTGI_BASELINE_CONTEXT : null;
    const temporal = windows.length === 0 ? process.env.PTGI_BASELINE_TEMPORAL : null;
    const reference =
      mode === "hit_distance"
        ? "variance"
        : mode === "online_full" || mode === "variance"
          ? "online"
          : "denoised";
    const variant =
      windows.length === 0 && !baseline && !kernel && !context && !temporal ? reference : mode;
    cfg.push(
      await wc.executeJavaScript(
        "(" +
          prepare.toString() +
          ")(" +
          [
            scene,
            variant,
            count,
            false,
            baseline || null,
            kernel || null,
            context || null,
            temporal || null,
          ]
            .map(JSON.stringify)
            .join(",") +
          ")"
      )
    );
    windows.push(w);
  }
  for (let f = 0; f < count; f++) {
    for (let i of f % 2 ? [1, 0] : [0, 1]) {
      let s = await windows[i].webContents.executeJavaScript("window.__sample()");
      if (s) samples[i].push(s);
    }
  }
  for (let i = 0; i < 2; i++) {
    fs.writeFileSync(
      path.join(out, "frame-" + i + ".png"),
      (await windows[i].webContents.capturePage({ stayHidden: true })).toPNG()
    );
  }
  fs.writeFileSync(
    path.join(out, "timings.json"),
    JSON.stringify({ cfg, samples, errors }, null, 2)
  );
  let med = (a) => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
  console.log(
    JSON.stringify({
      rows: samples.map((a) => a.length),
      errors: errors.length,
      medians: samples.map((a) =>
        Object.fromEntries(
          Object.keys(a[0] || {})
            .filter((k) => k !== "intervals")
            .map((k) => [k, med(a.map((x) => x[k]))])
        )
      ),
    })
  );
  if (errors.length) throw Error("validation errors");
}
setTimeout(() => app.exit(2), 360000);
app
  .whenReady()
  .then(main)
  .then(() => app.exit(0))
  .catch((e) => {
    console.error(e);
    app.exit(1);
  });
