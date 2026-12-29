# RTGI overview: Split Radiance Cascades (SRCGI)

Use one task row below, then read just the matching Stage heading in [srcgi.md](srcgi.md#3-linear-frame-pipeline-breakdown-stages-07). Check [contracts](srcgi.md#5-non-negotiable-invariants) before editing and [verification](srcgi.md#6-agent-verification-checklist) afterwards. For stale context check the [source fingerprints](rtgi.sha256) as described in [INDEX.md](../../INDEX.md).

**Entry points** (paths relative to the repo root):

- **Selection and wiring:** `engine/config/cvars.js` defaults `renderer.gi.strategy` to `rtgi`. Follow `GIStrategyType.RTGI` in `engine/src/renderer/strategies/deferred_shading.js` through construction, `this.gi.add_passes`, reset, reflections and deferred lighting.
- **Frame graph:** `engine/src/renderer/global_illumination/rtgi.js` owns `RTGI.add_passes`, per-frame probe allocation, history and diffuse output. Start at `add_deposit_merge_and_shade` for the second half of the frame.
- **Shared ray work:** `engine/src/renderer/global_illumination/radiance_caches/surface_cache.js` owns `SurfaceRadianceCache` (persistent cells and scratch allocation), `RayTraceBatch` (shared trace/shade) and `SurfaceCacheTraceBatch` (pixel and cache updates).

## Frame order

Allocate probes, trace pixel batches, then schedule cold and mature cache updates within the existing slice limit. Clear active cascade ranges, replay prior intervals, deposit current rays, then merge C3 down to C0 and bake the atlas. Stage 4a describes replay, not a pass after deposit. After normal RC resolve, seed compatible visible cold cache anchors from the current resolved irradiance. Raw cascade debug returns after deposit instead of merging or seeding. See [dataflow](srcgi.md#4-visual-dataflow).

**Shader map** (all names in this table relative to `assets/engine/shaders/gi/`):

| Task / guide stage | JS entry or pass | WGSL to read together |
| --- | --- | --- |
| Probe keys, shell transitions, allocation (0–1) | `RTGI.add_probe_init`, `rtgi_src_clear` | `src_common.wgsl`, `src_receiver.wgsl`, `src_init_c0.wgsl`, `src_insert_c0.wgsl`, `src_expand_c0.wgsl`, `src_init_parent.wgsl`, `src_lookup.wgsl` |
| Pixel dispatch, hits and lighting (2) | `SurfaceCacheTraceBatch.add_passes`, `RayTraceBatch.add_trace` / `add_shade` | `surface_cache_prepare.wgsl`, `rtgi_ray.wgsl`, `rtgi_trace.wgsl`, `rtgi_shade.wgsl` |
| Emissive sampling and weights (2–3) | `SurfaceRadianceCache.begin_frame` bins once; `emissive_pass` runs between trace and shade per batch | `rtgi_emissive_bin.wgsl`, `rtgi_emissive_common.wgsl`, `rtgi_emissive_prepare.wgsl` |
| Multi-bounce leaks, stale cells, leases (3) | `SurfaceRadianceCache.add_passes`, `surface_cache_publish` | `surface_cache_common.wgsl`, `surface_cache_lookup.wgsl`, `surface_cache_schedule.wgsl`, `surface_cache_feedback.wgsl`, `surface_cache_publish.wgsl`, `surface_cache_seed.wgsl`, `surface_cache_debug.wgsl` |
| World history and ray splitting (4–4a) | `bind_interval_history`, replay before `rtgi_src_deposit`, then `rtgi_src_save_keys` | `src_clear_active.wgsl`, `src_interval.wgsl`, `src_replay.wgsl`, `src_deposit.wgsl` |
| World-space probe overlay | `rtgi_probes` splats raw deposits before merge, then composites over scene color | `src_probe_splat.wgsl`, `svlm_probe_debug_depth_clear.wgsl`, `svlm_probe_debug_resolve.wgsl`, `deferred_debug_pipeline.js`, `renderer_types.js` |
| Raw probes vs merged atlas (5–6) | `set_cascade_debug` branches after deposit, before merge | `src_debug.wgsl`, `src_merge.wgsl`, `src_merge_c0.wgsl`, `src_resolve_c0_atlas.wgsl` |
| Reconstruction and screen history (7) | `rtgi_src_shade`, `add_resolve_passes` | `src_lookup.wgsl`, `src_shade.wgsl`, `src_resolve.wgsl` |

## History and output ownership

`frame.output` starts as radiance plus distance rank. Deposit must consume it before screen mode reuses it for irradiance plus support. Normal rendering publishes `frame.history`; raw cascade debug publishes `frame.output` instead.

`set_accumulation("interval")` (default) replays up to three prior world-space streams into current probes. `"screen"` instead reprojects after shading. `"off"` skips both. Neither switch disables the independent multi-bounce surface cache. For reset bugs compare `RTGI.reset`, `output_config.force` and `SurfaceRadianceCache.invalidate`.

## Integration

JS relative to `engine/src/renderer/`, WGSL relative to `assets/engine/shaders/`:

- **Emitter input:** `pipelines/light_sampling_pipeline.js` schedules `system_compute/prepare_emissive_light_instances.wgsl` and `system_compute/compact_emissive_lights.wgsl`. Check the compact record stride against the capacity calculation in `begin_frame` before changing the layout.
- **Reflection reuse after Stage 7:** `reflections/ssr.js` → `ReflectionBatch` uses current depth and a nearest-depth pyramid (`reflections/ssr_depth_mip.wgsl`) for continuous projected crossings in `reflections/ssr.wgsl`, then enqueues screen misses, then shared trace and dedicated compact `reflections/rtgi_reflection_shade.wgsl` with geometry-validated current RC irradiance, filtered offscreen cache, and compensated secondary material response without cache feedback. Follow `reflections/ssr_common.wgsl`, `reflections/ssr_resolve.wgsl` and `reflections/ssr_temporal.wgsl` for hit metadata and history.
- **Distant emissive specular:** `rtgi_far_pair.wgsl` retains compact triangle identity. `reflections/rtgi_reflection_emissive_common.wgsl` partitions only unreachable-by-SSR untextured sources between deterministic integration and stochastic BVH hits (up to 32 triangles; overflow retains the stochastic path). Paired sources extend the narrow-lobe partition smoothly from roughness 0.08 to 0.16; single triangles retain 0.20–0.32. `rtgi_reflection_emissive.wgsl` queries 16 deterministic source-space strata in parallel per tile, shares current native SRC source-conditioned opaque triangle witnesses from `src_far_receiver_indices` and `src_far_probe_witnesses`, and skips a BVH query only after the exact local triangle intersection succeeds. Unknown rays always trace. The tile publishes per-source visibility and validity, exact current receiver position and shading normal; compatible receivers integrate their own compensated GGX lobes, including receiver-local projected half-vector integration for narrow isotropic quads. Unsupported footprints trace locally. The deterministic source term is added after reflection history. Source-enabled reflection rays and the deterministic estimator use the same geometric receiver origin and hemisphere. No extra history or denoiser; mirrors, near and textured emitters, incompatible layered narrow materials and cascade debug retain the original path.
- **Composition:** RTGI supplies indirect diffuse; its direct and specular outputs are black placeholders. Follow `gi_includes_ao` through `pipelines/deferred_lighting_pipeline.js` to `deferred_lighting.wgsl` and `lighting_common.wgsl`. Positive diffuse alpha means supported, even for black RGB.

## Diagnostics

`engine/src/tools/dev_console.js` registers `rtgi_stats` from `engine/src/tools/rtgi_stats.js` (see [Console telemetry](srcgi.md#console-telemetry-rtgi_stats)). See [Inspecting construction before merge](srcgi.md#inspecting-construction-before-merge) for raw cascade views and [benchmarks](srcgi.md#backrooms-and-shadowtestscene-benchmarks) for `tools/rtgi_benchmark.cjs`. Find matching layout, energy and history tests by searching `tools/tests/renderer_bindings.test.js` for `RTGI`.
