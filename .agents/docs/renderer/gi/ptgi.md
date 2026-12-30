# PTGI: per-pixel path tracing with a persistent surface cache

PTGI is the default deferred-renderer GI strategy, not the offline/reference
path tracer and not a radiance-cascade mode. Set the console variable
`renderer.gi.strategy=ptgi` with `renderer.gi.enabled=true`; switch to
`rtgi` for an A/B comparison.

## Data flow

1. Use the visible G-buffer position, depth correction, geometric normal and
   stable receiver-plane position, as in RTGI.
2. Launch one cosine-weighted hemisphere path per valid visible pixel through
   the shared BVH. A temporally advancing R2 sequence supplies the directions.
   The existing triangle emitter proposal and analytic-light sampling provide
   direct-light samples; forward and reverse MIS both use the cosine PDF.
   Broad sources are sampled directly, not subtracted through an RC source
   visibility field. The primary emitter proposal covers 18 m fine-grid
   support and 64–96 m coarse support, tapered consistently in both PDFs.
3. Shade the secondary hit with emission, a visibility-tested analytic light
   and outgoing diffuse radiance from the shared distance-scaled world-space
   cache. The cosine sampling cancels the visible diffuse cosine/PDF term;
   output is irradiance divided by pi, before the visible material's albedo.
4. Feed back observed secondary hits and visible receivers to the shared
   cache's cold-first scheduler. Later cache update rays recursively query
   previous cache values for multibounce; compatible young cells can seed
   from the resolved visible estimate. No cascade buffers, probes, interval
   merge, or source-field visibility passes are allocated by PTGI.
5. Reconstruct fresh primary samples over a geometry-compatible 3×3
   neighborhood before temporal accumulation. Reproject the finite history
   using motion, geometric normals, previous depth and position tests.
   Four RGBE two-frame blocks store chronological estimates and counts;
   advance the blocks every two rendered frames, dropping the oldest block
   entirely. The screen history never contains more than eight frames (seven
   or eight when fully populated), and no filtered-history recursion occurs.
   Five geometry/variance-weighted wavelet passes (steps 1, 2, 4, 8, 16)
   reconstruct the output, with a conservative final pass. Separate
   bind-group keys are required for each ping-pong history slot.
6. Deferred lighting applies the visible material. SSR uses its existing
   ray-traced fallback, with the same world cache and visible diffuse result.

The full-resolution reconstruction storage is seven RGBA16F textures
and two RGBA32Uint block textures (88 bytes per pixel); the cascade
allocations and source field do not exist in this strategy. The cache-guiding
sidecar is four floats per existing cache cell (4 MiB). The shared surface
cache keeps its original capacity and separate multibounce history: the
eight-frame bound is on screen-space reconstruction, not recursive cache
convergence. PTGI is software ray tracing and does not require hardware RT.

## Source map and validation

- `engine/src/renderer/global_illumination/ptgi.js`: strategy, trace queue,
  history and filter scheduling, cache bootstrap and debug result.
- `engine/src/renderer/global_illumination/radiance_caches/surface_cache.js`:
  shared cache, `PTGITraceBatch`, common BVH and emitter pipeline.
- `assets/engine/shaders/gi/surface_cache_prepare.wgsl`,
  `rtgi_emissive_prepare.wgsl`, `rtgi_shade.wgsl`: primary cosine path,
  complementary emitter densities, diffuse integration.
- `assets/engine/shaders/gi/ptgi_guiding.wgsl`: sector sampling and PDF.
- `assets/engine/shaders/gi/ptgi_temporal.wgsl` and `ptgi_atrous.wgsl`:
  receiver-validated temporal and spatial reconstruction.
- `assets/engine/shaders/gi/surface_cache_seed.wgsl`: compatible new cache
  cell seed. `engine/src/renderer/reflections/ssr.js`: shared fallback.
- `gi_diffuse`, `gi_surface_cache` and `gi_reflections` debug views work
  with either strategy. RC probe visualizations and RTGI-specific statistics
  are not applicable to PTGI. For experimental isolation, the strategy's
  `set_accumulation("off")` exposes the raw sample and `"temporal"` isolates
  fresh-sample reconstruction and finite temporal stage; `"denoised"` (default) also runs the wavelet passes.

Validate comparison with identical camera/light clock/warm-up, matched
world-space surface cohorts through long motion, reference path-tracer
images, and capture-free GPU timing. Test disocclusions, dynamic lights and
cache turnover independently. This is an initial baseline, not a guarantee
of noise-free transport: rare light samples, temporal lag and color/occlusion
errors at thin geometry remain possible. Continue validating quality and performance across scenes and dynamic content.
