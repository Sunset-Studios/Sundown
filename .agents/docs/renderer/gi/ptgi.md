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
   direct-light samples; forward and reverse MIS both use the same
   PDF-compensated cosine/learned-sector mixture. PTGI stores the current
   compact emitter count in its otherwise unused RC far-list word; the
   prepare pass writes indirect dispatch dimensions. A zero count skips
   emissive preparation and shade uses the original primary/light record.
   Occupied X-row masks are loaded once per block, and projection avoids
   unnecessary spherical excess and redundant hit-identity work.
   Broad sources are sampled directly, not subtracted through an RC source
   visibility field. The primary emitter proposal covers 18 m fine-grid
   support and bounded coarse support in dense-emitter scenes. For a
   sparse broad-emitter grid (at most 256 compact triangles), the GPU bin
   pass records its actual maximum centroid radius and count. The exact
   primary proposal searches `ceil((ray reach + max radius) / cell width)`
   cells in each direction and conservatively rejects triangles whose
   bounding sphere cannot intersect the ray reach. There is no artificial
   large-emitter support taper inside that physical domain. Both selection
   and primary-hit MIS use the same untapered support. This prevents rare
   high-energy hits on distant area lights from dominating eight-frame
   reconstruction, without changing the path or visibility-sample cap.
   Dense broad-emitter scenes retain their prior bounded exact proposal to
   avoid an expensive exhaustive per-pixel scan.
   For secondary cache rays, a GPU-built Morton light hierarchy replaces
   exhaustive proposal traversal. Every compact triangle is assigned to one
   of 4096 leaves, including arbitrarily dense leaves, and flux-weighted
   node bounds guide selection. Conservative geometric rejection excludes
   only sources outside the possible receiver hemisphere/ray reach or
   exactly backfacing axial clusters. Selected-leaf probabilities and
   primary-hit reverse probabilities use the same descent and conditional
   distribution; the triangle identity lookup is collision-resolved.
   Three small GPU build passes use about 0.86 MiB of extra scratch
   in the existing PTGI ray-work buffer. The exact primary pixel selector remains unchanged because
   approximate hierarchy proposals increased raw primary path variance.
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
   Seven chronological RGBE estimates plus the current frame form an exact
   sliding eight-frame window, expiring one observation per frame rather than
   two every other frame. The spare word stores the previous raster depth
   correction, so reprojection compares the actual receiving planes and
   accounts for larger pixel footprints at grazing angles. No filtered-history
   recursion occurs. Accumulate the log-luminance deviation with a weighted
   online variance update in f32; store the variance itself, not a pair of
   half-float raw moments, so bright low-variance areas retain precision.
   Five geometry/variance-weighted wavelet passes (steps 1, 2, 4, 8, 16)
   reconstruct the output, weighting samples by valid frame support with a
   conservative final pass. The first two passes share their geometry and
   color neighborhoods in workgroup tiles, retaining the same filter taps.
   Separate
   bind-group keys are required for each ping-pong history slot.
6. Deferred lighting applies the visible material. SSR uses its existing
   ray-traced fallback, with the same world cache and visible diffuse result.

The full-resolution reconstruction storage is seven RGBA16F textures
and four RGBA32Uint sample textures (120 bytes per pixel); the cascade
allocations and source field do not exist in this strategy. The cache-guiding
sidecar is four floats per existing cache cell (4 MiB). The shared surface
cache keeps its original capacity and separate multibounce history: the
eight-frame bound is on screen-space reconstruction, not recursive cache
convergence. PTGI is software ray tracing and does not require hardware RT.

## Clustered primary emissive proposals

`renderer.gi.ptgi.clustered_emissives` selects `auto` (default), `off`, or
`on` (force the experimental clustered route). Auto uses the current-frame
compact emitter count, broad-source count, and fine-grid spatial density to
select the route. Sparse distributions and very dense broad-source scenes
retain the existing exact per-pixel selector; an empty scene dispatches
neither route. This decision is made on the GPU from the current build.

The scene's existing compact emissive triangle buckets supply bounded source
clusters. Occupied world-space receiver cells (0.5 m near-camera, scaling to
4 m at distance; quantized normal) request a compact cumulative distribution
from those source clusters once per pixel wavefront batch. Adjacent coherent
requests coalesce, and bounded probing with exact key validation handles
hash collisions. The cluster build evaluates candidate weights at a world
cell center projected to the representative receiver plane and conservatively
marks potentially near emitters. At most 192 triangle entries and 16
near-source entries per cell; collision, overflow, weak reuse or incompatible
receiver geometry fall back to the exact selector. Per-pixel binary CDF
sampling and complementary primary-hit PDFs use the same stored masses;
selected source geometry, near-light visibility and any-hit shadows are
still evaluated at the actual pixel. No visibility or radiance history is
shared from the anchor. A primary hit absent from the proposal retains its
ordinary path weight. The table reuses a bounded scratch tail in ray work
(roughly 13 MiB), with no new temporal history, persistent light cache or
increased trace cap. The per-frame distribution remains responsive to scene
edits and dynamic emissives.

## Experimental spatial path reuse

Set `renderer.gi.ptgi.spatial_reuse=true` to opt in. It remains off by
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
