# Sundown Engine 🕹️

An extensible WebGPU game and simulation engine for fun, games, and research.

## Quick start

Install a current LTS release of [Node.js](https://nodejs.org/) with npm and use a
machine with hardware WebGPU support. Run all commands from the repository root.

```sh
git clone https://github.com/Sunset-Studio/Sundown.git
cd Sundown
npm install
```

### Start your own application

```sh
npm run app:init -- --name my-game && cd ../my-game
npm run dev
```

Setup creates `app/app.js`, a lit cube and sky
in `app/main_scene.js`, a smoke catalog in `app/smoke.config.js`, and an
`assets/app/` directory for your assets. It switches `index.html` from the sample
app to your starter and adds `npm run smoke:app`.
`--name` sets the engine project name and renames the repository folder in place
(default: `my-app`). Start the name with a lowercase letter and use only lowercase
letters, digits, and hyphens. Use `--dir_name MyGame` to choose a different folder
name, or `--dir_name Sundown` to keep the original clone name.
The `cd` runs in your shell after setup succeeds. If you override the folder
name, use the matching `cd` command printed by setup.

Open the local URL printed by `npm run dev` to see the starter. To run it in
Electron instead, stop the browser dev server and run `npm run devtop`. The dev
server is local-only by default. Use `npm run dev -- --lan` only when you need
access from another device on a trusted network. Electron development stays
local-only.

```sh
npm run smoke:app -- --list
npm run smoke:app
```

The first command lists `MainScene`. The second cooks assets, builds the app, and
runs that scene in Electron. A successful run exits with code `0` and writes
`diagnostics.json` with `status: "passed"`, ready assets, and at least five
completed GPU frames. Runtime warnings or errors fail the run. The starter
supports isolated smoke runs.

To omit the samples from your fork at setup time, preview with
`npm run app:init -- --name my-game --remove-example --dry-run`. Running without
`--dry-run` **deletes `example/` and `assets/example/`, including local changes**,
and removes the sample test scripts. If you've already initialized your app, don't
rerun setup; see the [full starter guide](example/README.md#start-your-own-application)
for customization and manual sample removal.

### Try the sample application

On a fresh checkout, skip `app:init` and run `npm run dev` for the browser or
`npm run devtop` for an Electron window. The default entry point is `example/app.js`.
Press **H** in an interactive sample to hide or show the Scene settings panel.
To try the tray-first sample, run `npm run devtop -- --tray`, then click the tray
icon on macOS or Windows, or choose **Open panel** from the tray menu on Linux.
See the [desktop tray guide](.agents/docs/desktop/tray.md) to ship your own tray app.

```sh
npm run smoke:example -- --list
npm run smoke:example -- --scene-switching
```

The sample suite supports both isolated runs and scene switching in one Electron
process. See the [sample guide](example/README.md) for sample-specific commands and
the [smoke testing guide](.agents/docs/tools/smoke.md) for custom catalogs, scene filters,
and report details.

## Features

- **WebGPU rendering:** GPU resource abstractions, a render graph for graphics and
  compute passes, a compute task queue, and a configurable post-processing stack.
- **Temporal anti-aliasing:** Enabled by default. Eight jitter positions and
  reprojected history smooth distant edges. Raise `renderer.taa.feedback` from
  `0.1` toward `1` to favor current detail over temporal stability.
- **Spatial upscaling:** By default, scenes render at two-thirds resolution per axis
  (1280x720 for a 1920x1080 canvas). A seven-tap presentation filter samples along
  edges, smooths low-contrast noise and limits sharpening to the local color range.
  The UI stays native. Pass `{ renderer: { upscale_steps: 2 } }` to `Simulator.create`
  for 360p -> 720p -> 1080p. Steps (1-8, default 1) evenly divide the gap between
  the starting scale (default `2 / 3 / upscale_steps`) and native resolution. Each
  extra step adds one pass and texture. Set `renderer.render_scale` to override the
  starting scale, or set it to `1` to bypass all upscaling.
- **GPU-driven geometry:** entity-based instancing and automatic draw batching,
  meshlet culling and visibility-buffer deferred rendering. `npm run cook` builds
  cluster LOD DAGs for static glTF triangle primitives. At LOD 0 the GPU selects
  detail per view, with locked group boundaries to prevent cracks. Set
  `renderer.cluster_lod.pixels` to tune the projected error budget (default `0.5`,
  `0` for full detail). Parent indices stream on GPU demand into a 16 MiB cache;
  finer geometry stays visible until all inputs for a transition are resident.
  Deploy the cooked `*.clusters.meshlet.bin` files alongside the meshlet sidecars
  and enable HTTP byte ranges. Shadows share selection, including off-screen casters.
  Explicit coarser mesh LODs and voxelization keep fixed geometry.
- **Materials and assets:** built-in PBR shaders, custom shader materials,
  pseudo-bindless texture pools and material tables, glTF scene loading, and KTX2
  texture cooking and streaming. `StandardMaterial.create("paint", { metallic: 0,
  roughness: 0.35, ior: 1.5, clear_coat: 1, clear_coat_roughness: 0.15 })`
  enables a dielectric coat. The default IOR is 1.5 (specular 0.5). Use
  `set_ior()` or `set_layers()` to update a material. `set_layers` replaces
  all layers: coat controls have eight levels; world-space `anisotropy`, cloth
  `sheen` and thin-sheet `transmission` have four levels from 0 to 1. `film_nm`
  approximates interference at 0 (off), 200, 400 or 600 nm. These are shading
  effects, not transparency or refractive rays. SSR shares one base roughness.
- **Subsurface scattering:** enable `renderer.sss.enabled` and use
  `StandardMaterial.create("wax", { metallic: 0, subsurface_radius: 0.25 })`.
  The deferred renderer diffuses direct and indirect diffuse light in screen
  space, keeping highlights and emission sharp. Radius is in world units,
  rounded to powers of two from 1/64 to 1 (0 disables it; 32-pixel limit).
  Use opaque materials without clear coat. Full-resolution compute diffusion
  runs only on 32×32 tiles with visible scattering. SSS and its two extra HDR
  targets are off by default. Open `?scene=SSSTestScene` to compare PBR (left)
  and wax (right) on the [Lee Perry-Smith scan](assets/engine/models/lee_perry_smith/README.md).
- **Lighting and ray tracing:** Adaptive Sparse Virtual Shadow Maps (AS-VSM),
  Path-Traced GI (PTGI), Ray-Traced GI (RTGI), probe-based Dynamic Diffuse GI (DDGI), and experimental
  baked GI with streamed SVLM tiles. A multi-bounce compute reference path tracer,
  dynamic scene TLAS, and per-mesh triangle BLAS support software ray tracing and
  ray casting. The reference tracer checks sky visibility at the last shaded
  bounce, but does not continue through additional surfaces.
  Set `renderer.gi.enabled=true` to use the default strategy
  (`renderer.gi.strategy=ptgi`). Point and spot intensity uses inverse-square
  falloff (bounded at 0.1 world units); radius controls the smooth cutoff,
  with nonpositive values meaning unlimited reach. To match an older light
  at half its radius, multiply intensity by `0.16 * radius * radius`.
  Select `renderer.gi.strategy=rtgi` to use Split Radiance Cascades instead.
  RTGI traces a hemisphere ray per visible pixel each frame. Nearby receivers share emissive
  triangle candidates within 6 m per axis (32 m for triangles of at least 3 m²)
  using deterministic physical-cell admission and stable triangle identities,
  and test visibility independently, with extra samples
  for bright emitters and newly exposed receivers. For supported broad emissive
  sources, a geometry-aware world-space visibility field supplies diffuse and
  specular transport from the same source strata; larger source lists retain
  the existing sampling paths. Multiple importance
  sampling combines those samples with hemisphere rays on both visible
  surfaces and cached bounces. Analytic lights are sampled by estimated
  contribution. World-space Split Radiance Cascades adjust camera LODs for
  projected probe coverage on axis-aligned planes at grazing angles. They use
  world-seeded per-probe R2 sampling and 32 equal-area base directions. Only measured continuations
  gather parent light; empty directions are ignored. Irradiance is normalized by
  observed cosine weight after probe interpolation. RTGI pools up to four frames
  of world-space interval observations before merging, without a screen-space
  denoiser. A distance-scaled surface cache reuses
  later bounces, bringing new cells up to their first estimate over four frames.
  If a probe pool fills, RTGI retains the traced light in
  the last available interval or gathers compatible pixel samples.
  PTGI defaults to `renderer.gi.ptgi.transformer=online_full`, tracing one
  primary path per pixel (1 spp). The model learns per-pixel filter widths
  from held-out rays. It filters along edges and estimates radiance
  uncertainty on surfaces revealed during fast motion, giving more weight
  to stable samples on the same surface. Select
  `online` for one path per 2×2 tile (¼ spp) at lower GPU cost.
  Both online modes learn spatial reconstruction and history weighting
  during rendering without pretrained weights. They use a single
  spatial gather over a four-frame sliding window. The resolve
  tracks contact shadows separately and responds faster when nearby
  receivers brighten or darken together.
  Two experimental ¼ spp filters run without training. Set
  `renderer.gi.ptgi.transformer=variance` for spatial and temporal variance
  filtering or `hit_distance` to also estimate contact visibility from
  short, dark ray hits. This mode stabilizes the short-hit fraction and
  confidence in the measured darkening independently during motion.
  It samples directions on reliable planes with spatiotemporal blue noise
  and favors nearby lighting samples with similar contact visibility.
  Newly visible surfaces can borrow light from stable neighbors until
  their own four-frame history fills.
  PTGI shares the BVH, light samplers, world-space multibounce cache and
  SSR/BVH reflection fallback with RTGI. Mature cache cells guide path
  directions with a PDF-compensated proposal.
  Set the reconstruction mode to `off` for full-rate temporal reconstruction,
  `adaptive` for quarter-rate spatial attention or `neural` for the supervised gate.
  See [PTGI reconstruction benchmarks](.agents/docs/renderer/gi/ptgi_transformer.md)
  for quality/performance tradeoffs.
  PTGI skips emitter preparation when the current frame has no emitters.
  A GPU-built Morton light hierarchy provides the source clusters for
  primary and cache-ray emitter sampling. Primary receiver tiles build a
  compact adaptive hierarchy cut; coarse nodes are sampled conditionally,
  rather than switching to exhaustive per-pixel traversal. Selection and
  primary-hit MIS share the same PDFs, with receiver-local visibility.
  In full-rate mode, opt in to experimental current-frame spatial path reuse with
  `renderer.gi.ptgi.spatial_reuse=true` (off by default).
  RTGI remains selectable for comparison.
  Use the `gi_diffuse` and `gi_surface_cache` debug views to
  inspect the pixel result and the cache separately.
  With RTGI selected, press `=` and run `rtgi_stats` for live diffuse rays per frame (visible pixels
  and cache updates, excluding visibility and reflection rays), cascade probe
  occupancy and estimated RTGI GPU memory. Press `=` again to dismiss.
- **Reflections:** With `renderer.reflections.enabled=true`, screen-space
  reflections run first. RTGI and PTGI fill misses with BVH-traced hits, including
  offscreen geometry. Rays that miss both sample the skybox or analytic sky.
  Mirrors (roughness up to 0.05) trace at full resolution. Rougher
  surfaces share one ray per 2x2 block. The full-resolution hit buffer costs
  about 12 MiB more at 1080p than a half-resolution buffer.
  All three sources share a denoiser that filters glossy reflections more
  widely than mirrors. It uses ray distance and estimated curvature to correct
  parallax, checks history against the reflecting plane, and caps accumulation
  at eight frames (two on moving surfaces).
  Use `gi_reflections` to inspect the combined result.
- **Simulation and UI:** modular simulation layers, the TypedArray-backed Solar
  archetype/chunk ECS, context-based input, immediate-mode screen-space and
  world-space UI, and MSDF text.
- **Developer tools:** starter app scaffolding, GPU timing and memory views, BVH and
  mesh LOD inspection, and a WGSL formatter. GPU frame span runs from the earliest
  timed pass start to the latest end. Filtered pass sums can overlap and are not
  frame durations.
- **Smoke testing:** application-owned scene catalogs, isolated Electron runs or
  optional in-process scene switching, asset and GPU-frame readiness checks, and
  per-scene runtime diagnostics in `diagnostics.json`.
- **Desktop:** sandboxed Electron builds with standard windowed and optional
  tray-first launch modes.
- **Machine learning:** layer-based subnet graphs, backpropagation, built-in
  activations and losses, Adam, and `MasterMind` for live training. The CPU tape
  remains the default; the WebGPU executor runs the same f32 tensor operations,
  gradients and optimizer updates on the renderer's device, with persistent
  GPU tensor storage and selective CPU synchronization. Select `MLScene` for
  side-by-side CPU/GPU residual sine regression and XOR classification, including
  post-update inference, actual activation/weight visualization and step timing.
  Reset both from matched initial weights. Run `npm run test:example` and
  `npm run test:ml:gpu` to validate CPU gradients and native WebGPU parity. See
  [the ML backend guide](.agents/docs/ml/gpu.md) for integration and lifetime details.
  Reusable masked scaled dot-product attention and trainable multihead attention
  are supported by both CPU and resident WebGPU MLOps.

## Showcase

Three scenes from the [sample application](example/README.md), highlighting
Sundown's lighting, materials, and GPU-driven rendering.

**Sponza** · Direct sunlight and indirect lighting across a stone atrium.

![Sponza's stone arches and colorful banners, with sunlight across the atrium floor](docs/images/showcase/sponza.webp)

**Voxel Terrain** · Textured terrain blocks under directional lighting and shadows.

![Stepped voxel terrain surrounding a shaded basin under a clear sky](docs/images/showcase/voxel-terrain.webp)

**Object Painting** · Interactive placement of instanced meshes, with 27,137
entities in this capture.

![Red, green, and white meshes painted into dense ribbons, with the entity count displayed](docs/images/showcase/object-painting.webp)

## Packaging

| Command | Output |
| --- | --- |
| `npm run build` | Web build in `dist/` |
| `npm run buildtop` | Unpacked Electron app in `executables/` |
| `npm run make` | Desktop packages in `executables/`: DMG and ZIP on macOS, NSIS installer on Windows, AppImage on Linux |

For web deployment, serve the entire contents of `dist/` over HTTPS and configure
the cross-origin isolation headers used in [`vite.config.mjs`](vite.config.mjs).

Desktop builds bundle [Electron](https://www.electronjs.org/) and use Chromium's
WebGPU implementation. Sundown checks required GPU capabilities at
startup. The desktop renderer is sandboxed with Node integration disabled and uses
the same WebGPU API as the web build. Build on the target OS for distribution;
configure electron-builder for Apple code signing and notarization for public
macOS releases.

## Contributing

Sundown is available for free under the MIT license. You can use and modify the engine for individual or commercial use (a reference or mention is still appreciated!) If you want to contribute features or fixes, please fork this repository and submit PRs. I am a one man team but will check any promising PRs as soon as I can. If you want to become a regular contributor feel free to DM me on [X](https://x.com/SunsetLearn) or shoot me an email at adrians.sanchez@sunsetlearn.com.
