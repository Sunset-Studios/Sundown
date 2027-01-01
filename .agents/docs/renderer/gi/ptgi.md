# PTGI: per-pixel path tracing with a persistent surface cache

PTGI is the default deferred-renderer GI strategy, not the offline/reference
path tracer and not a radiance-cascade mode. Set the console variable
`renderer.gi.strategy=ptgi` with `renderer.gi.enabled=true`; switch to
`rtgi` for an A/B comparison.

## Data flow

1. Use the visible G-buffer position, depth correction, geometric normal and
   stable receiver-plane position, as in RTGI.
2. Launch one cosine-weighted hemisphere path per pixel by default through
   the shared BVH. An advancing R2 sequence supplies the directions except
   on reliable planes in hit-distance mode, where `ptgi_blue_noise.wgsl` stratifies the primary
   direction with a four-frame spatiotemporal mask.
   The existing triangle emitter proposal and analytic-light sampling provide
   direct-light samples; forward and reverse MIS both use the same
   PDF-compensated cosine/learned-sector mixture. PTGI stores the current
   compact emitter count in a separate word at the end of the reserved far-list tail; the
   prepare pass writes indirect dispatch dimensions. A zero count skips
   emissive preparation and shade uses the original primary/light record.
   Occupied X-row masks are loaded once per block, and projection avoids
   unnecessary spherical excess and redundant hit-identity work.
   Broad sources are sampled directly, not subtracted through an RC
   source visibility field. Primary and secondary-cache emitter selection
   use the same GPU-built world-space Morton source hierarchy. Primary
   receiver tiles construct a complete adaptive cut of this hierarchy,
   and use matching conditional selection and hit PDFs. The primary path
   has no exact per-pixel grid traversal, density switch, or overflow
   fallback. Receiver-local visibility and the near-field integral retain
   their actual receiver evaluation. Empty scenes skip emitter dispatch
   using the current-frame compact count.
3. Shade the secondary hit with emission, a visibility-tested analytic light
   and outgoing diffuse radiance from the shared distance-scaled world-space
   cache. The cosine sampling cancels the visible diffuse cosine/PDF term;
   output is irradiance divided by pi, before the visible material's albedo.
4. Feed back observed secondary hits and visible receivers to the shared
   cache's cold-first scheduler. Later cache update rays recursively query
   previous cache values for multibounce; compatible young cells can seed
   from the resolved visible estimate. No cascade buffers, probes, interval
   merge, or RC source-field visibility passes are allocated by PTGI.
5. Reconstruct full or quarter-rate observations with the online model
   or use variance-guided filtering with optional hit distances at quarter rate.
   At 1 spp the model learns per-pixel anisotropic filtering.
   Reproject the finite history
   using motion, geometric normals, previous depth and position tests.
   Online, variance and hit-distance modes retain three prior RGBE estimates plus the current frame.
   Other modes retain up to seven prior estimates. Each window expires one
   observation per frame. The spare word stores the previous raster depth
   correction, so reprojection compares the actual receiving planes and
   accounts for larger pixel footprints at grazing angles. Keep recurrent display feedback out of the
   chronological window. Accumulate the log-luminance deviation with a weighted
   online variance update in f32; store the variance itself, not a pair of
   half-float raw moments, so bright low-variance areas retain precision.
   Online reconstruction gathers geometry-compatible estimates in a single
   pass using the predicted risk and history age. Newly exposed receivers can
   borrow reprojected light from stable neighbors. The tiled resolve writes
   separate feedback and display textures. Contact shading affects only the
   display. Bind groups distinguish both history slots and neural scratch output.
6. Deferred lighting applies the visible material. SSR uses its existing
   ray-traced fallback, with the same world cache and visible diffuse result.
   Broad glossy reflections of distant, untextured large emitter triangles
   use a separate deterministic source-conditioned term, independent of RC:
   the existing emitter bin admits up to 32 priority-ranked triangles (whole
   priority groups on overflow), pairs compatible coplanar triangles, and
   traces source-stratified opaque visibility at coarse geometry-aware,
   unjittered receiver anchors. The source partition is continuous in
   roughness and distance; the BVH hit shader removes only that selected
   emitted contribution. Mirrors, near/SSR-reachable, textured, and
   unselected sources retain ordinary reflected rays. Evaluate the projected
   GGX integral at the same quarter-rate glossy receivers as SSR, using
   geometry-compatible visibility interpolation and receiver-local visibility
   when no compatible observation exists. The existing SSR resolve combines
   both terms with identical reconstruction weights and applies the broad-lobe
   taper at the receiving pixel before its existing
   finite history; no additional temporal history or RC buffers are needed.
   Empty source sets preserve the stochastic reflection result.

The full-resolution reconstruction storage is seven RGBA16F textures
and four RGBA32Uint sample textures (120 bytes per pixel); the cascade
allocations and source field do not exist in this strategy. The cache-guiding
sidecar is four floats per existing cache cell (4 MiB). The shared surface
cache keeps its original capacity and separate multibounce history: the
window bounds chronological observations only. Reprojected display light,
contact attenuation, model weights and cache state can persist longer. PTGI is software ray tracing and does not require hardware RT.

## Unified clustered emitter proposals

Every compact emissive triangle is assigned to one of 4096 Morton source
leaves (up to the existing 65536-source global capacity), with no per-leaf
admission cap. A prefix distribution of source power is compacted into
contiguous ranges and every triangle receives a reverse CDF address.
Hierarchy nodes contain centroid bounds, maximum radius, flux, and normal
information. Leaf draws are logarithmic in population; no per-pixel scan
of a dense leaf is needed for primary selection.

Each 4×4 primary receiver tile has a direct scratch address, including
partial tiles at wavefront batch boundaries. A maximum-importance queue
refines the full source hierarchy into a cut of at most 48 entries.
An entry is either a source triangle or a complete subtree. Splitting
substitutes all geometrically reachable children; if the cut is full, a
node remains a subtree rather than dropping lights or switching samplers.
Whole-tile geometric bounds conservatively reject only unreachable
sources. The remaining masses are shared proposals, not an irradiance
approximation. The per-pixel sample coordinate is remapped through each
conditional CDF and the reverse primary-hit probability follows the same
path. Two strong-light samples stratify the complete distribution.

A conservative near-source mask on the same cut avoids redundant traversal.
Potential near triangles are evaluated at each actual receiver, including
projected solid angle, local visibility and the complementary MIS term.
There is no reused visibility, additional temporal history, or per-pixel
exact grid-selection path. The tile table reserves 104 32-bit words per
tile (416 B), bounded by the 262144-pixel batch and its partially covered
tile rows. The compact source-leaf CDF and reverse map add about 0.78 MiB
to the existing light hierarchy. All storage is reused each frame; the
source hierarchy is rebuilt from the current compact emitters.

## Experimental spatial path reuse

Select `renderer.gi.ptgi.transformer=off` and set `renderer.gi.ptgi.spatial_reuse=true` to opt in. It remains off by
default: initial tests lower raw transport variance but the remaining
correlated final-image noise and GPU cost do not yet justify enabling it
universally. The feature does not maintain temporal reservoirs.

The primary preparation retains the exact biased world origin, packed
receiver normal and four-sector proposal. Shading splits primary emissive
MIS and explicit emitter illumination from diffuse reflected radiance and
sky radiance. The latter are reusable current-frame candidates. An 8×8
workgroup permutes screen tiles so 4/8-pixel-spaced reciprocal two/four
receiver groups share reconnect densities. Receiver compatibility and the
existing preceding finite history's variance/support determine the number
of proposals before the current ray samples are considered. Each selected
neighbor endpoint is visibility-tested by a BVH any-hit query. For a surface
endpoint, the proposal density is converted from solid angle to area via
the target cosine divided by squared distance; sky samples retain solid
angle measure. The outgoing estimate is divided by the sum of all active
proposal densities (balance MIS), including each proposal's actual
visibility support. Nearby endpoints whose cache lookup depends on hit
distance are excluded symmetrically and keep their original estimate; so
do unsupported groups. No untested neighbor visibility is inherited.
The emitter MIS and direct estimator remain at the actual shading pixel.

Five additional current-frame images use 52 bytes/pixel in opt-in mode:
receiver and endpoint RGBA32Uint, guide R32Uint, secondary and resolved
RGBA16Float. No extra history is allocated. The zero-emitter dispatch
optimization is independent of this option and runs in default mode too.

## Reconstruction modes

`renderer.gi.ptgi.transformer` defaults to `online_full` (1 spp). Select `online`
for the same self-supervised spatial and temporal kernel at ¼ spp or
`variance` for deterministic reconstruction of the same sparse ray lattice.
Use `hit_distance` for blue-noise directions and visibility-weighted reuse. Select `adaptive` for local attention, `neural`
for attention with a supervised gate or `off` for full-rate tracing without the model.
The `off` and `adaptive` modes end at the finite temporal estimate. The
[PTGI reconstruction guide](ptgi_transformer.md) documents the exact ray lattice,
reusable attention math, training, temporal ordering ablations and benchmarks.

## Source map and validation

- `engine/src/renderer/global_illumination/ptgi.js`: strategy, trace queue,
  history and filter scheduling, cache bootstrap and debug result.
- `engine/src/renderer/global_illumination/radiance_caches/surface_cache.js`:
  shared cache, `PTGITraceBatch`, common BVH and emitter pipeline.
- `assets/engine/shaders/gi/surface_cache_prepare.wgsl`,
  `rtgi_emissive_prepare.wgsl`, `rtgi_shade.wgsl`: primary cosine path,
  complementary emitter densities, diffuse integration.
- `assets/engine/shaders/gi/ptgi_light_tree_{common,build,sample}.wgsl`:
  secondary emitter hierarchy, geometric support and matching forward/reverse PDFs.
- `assets/engine/shaders/gi/ptgi_guiding.wgsl`: sector sampling and PDF.
- `assets/engine/shaders/gi/ptgi_spatial_common.wgsl` and
  `ptgi_spatial_fused.wgsl`: opt-in reciprocal spatial proposal reuse.
- `assets/engine/shaders/gi/ptgi_temporal.wgsl` and `ptgi_online_context.wgsl`:
  receiver-validated temporal and spatial reconstruction.
- `assets/engine/shaders/gi/ptgi_variance.wgsl` estimates sparse signal
  variance and short-hit attenuation. `ptgi_contact.wgsl` stabilizes short-hit
  mass and confidence separately using packed history in moments.x. `ptgi_receiver_history.wgsl` shares reprojection with the online model.
- `assets/engine/shaders/gi/ptgi_online.wgsl` and `ptgi_online_resolve.wgsl`:
  online kernel inference, self-supervision and tiled filtering with separately reprojected contact shading. Both
  attention paths use `ptgi_tokens.wgsl` and `ptgi_transformer_adaptive_update.wgsl`.
- `assets/engine/shaders/gi/ptgi_neural.wgsl` and `ptgi_reprojection.wgsl`:
  learned history response and shared previous-position reconstruction.
- `tools/experiments/ptgi_transformer_capture.cjs`, `ptgi_supervision.py` and
  `ptgi_train_gate.js` capture reference pairs, prepare training rows and
  fit the temporal response on WebGPU.
- `assets/engine/shaders/gi/surface_cache_seed.wgsl`: compatible new cache
  cell seed. `engine/src/renderer/reflections/ssr.js`: shared fallback.
- `gi_diffuse`, `gi_surface_cache` and `gi_reflections` debug views work
  with either strategy. RC probe visualizations and RTGI-specific statistics
  are not applicable to PTGI. For experimental isolation, the strategy's
  `set_accumulation("off")` exposes the raw sample and `"temporal"` isolates
  fresh-sample reconstruction and finite temporal stage. The default `"denoised"` runs the selected reconstruction.

Validate comparison with identical camera/light clock/warm-up, matched
world-space surface cohorts through long motion, reference path-tracer
images, and capture-free GPU timing. Test disocclusions, dynamic lights and
cache turnover independently. This is an initial baseline, not a guarantee
of noise-free transport: rare light samples, temporal lag and color/occlusion
errors at thin geometry remain possible. Continue validating quality and performance across scenes and dynamic content.
