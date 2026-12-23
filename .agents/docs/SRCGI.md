# Split Radiance Cascades GI (SRCGI / RTGI) — Architecture & Invariants

This document explains how **Radiance Cascades (RC)** and **Split Radiance Cascades (SRC)** work, gives a linear pass-by-pass breakdown of Sundown's RTGI pipeline (`renderer.gi.strategy=rtgi`), and defines the invariants that must be preserved when modifying any GI or Surface Cache code.

---

## 1. Owned Files

| Layer | Files |
| --- | --- |
| JS Orchestration | `engine/src/renderer/global_illumination/rtgi.js`, `engine/src/renderer/global_illumination/radiance_caches/surface_cache.js` |
| SRC Shaders | `assets/engine/shaders/gi/src_common.wgsl`, `src_receiver.wgsl`, `src_init_c0.wgsl`, `src_init_parent.wgsl`, `src_deposit.wgsl`, `src_merge.wgsl`, `src_merge_c0.wgsl`, `src_shade.wgsl` |
| Wavefront Trace / Shade | `assets/engine/shaders/gi/rtgi_trace.wgsl`, `assets/engine/shaders/gi/rtgi_shade.wgsl` |
| Surface Cache Shaders | `assets/engine/shaders/gi/surface_cache_common.wgsl`, `surface_cache_prepare.wgsl`, `surface_cache_feedback.wgsl`, `surface_cache_publish.wgsl`, `surface_cache_lookup.wgsl`, `surface_cache_debug.wgsl` |
| Deferred Integration | `engine/src/renderer/strategies/deferred_shading.js`, `engine/src/renderer/pipelines/deferred_lighting_pipeline.js`, `assets/engine/shaders/deferred_lighting.wgsl`, `assets/engine/shaders/lighting_common.wgsl` |
| Layout & Logic Tests | `tools/tests/renderer_bindings.test.js` |

---

## 2. Fundamentals: Radiance Cascades & Split RC

### The Radiance Cascades Insight (Penumbra Theorem)
- Light from **nearby** surfaces changes rapidly across space (high **spatial** resolution) but covers a wide solid angle (low **angular** resolution).
- Light from **distant** surfaces changes slowly across space (low **spatial** resolution) but occupies a narrow solid angle (high **angular** resolution).

Radiance Cascades partition the ray distance $[0, \infty)$ into 4 nested distance intervals ($C_0..C_3$):

| Cascade | Distance Interval | Probe Spacing (LOD 0) | Angular Bins (Octahedral) | Max Probes | Hash Table Size |
| --- | --- | --- | --- | --- | --- |
| $C_0$ (finest) | $[0,\; t_0]$ | $0.075\text{ m}$ | $4 \times 4 = 16$ | `65,536` | `262,144` |
| $C_1$ | $(t_0,\; 4t_0]$ | $0.15\text{ m}$ | $8 \times 8 = 64$ | `16,384` | `65,536` |
| $C_2$ | $(4t_0,\; 16t_0]$ | $0.30\text{ m}$ | $16 \times 16 = 256$ | `4,096` | `16,384` |
| $C_3$ (coarsest) | $(16t_0,\; \infty)$ | $0.60\text{ m}$ | $32 \times 32 = 1024$ | `2,048` | `8,192` |

*(where $\Delta s(\text{level}, \text{lod}) = 0.075 \cdot 2^{\text{level} + \text{lod}}$ and $t_0 = 1.6 \cdot \Delta s(0, \text{lod})$.)*

Each step up in cascade level:
- **Spatial spacing doubles** ($\times 2$ per axis)
- **Angular bin count quadruples** ($\times 4$ on the 2D octahedral map, i.e. $\times 2$ per axis)
- **Distance interval quadruples** ($\times 4$)

Each `(probe, direction bin)` stores two quantities:
- $J_c$: radiance arriving from hits **inside** cascade $c$'s interval.
- $\beta_c \in [0, 1]$: **transmittance** (visibility) through cascade $c$'s interval — the fraction of rays that passed cleanly through interval $c$ without hitting geometry.

Full-range radiance is reconstructed by **merging coarse-to-fine** ($C_3 \to C_2 \to C_1 \to C_0$):
$$I_c(\mathbf{p}, \omega) = J_c(\mathbf{p}, \omega) + \beta_c(\mathbf{p}, \omega) \cdot \text{ParentGather}(I_{c+1})(\mathbf{p}, \omega)$$

A ray hitting a nearby wall in $C_0$ drives $\beta_0 \to 0$ (blocking distant light cleanly with accurate contact occlusion); an unobstructed ray drives $\beta_0 \to 1$ (pulling sharp, high-angular-resolution distant illumination from $C_1..C_3$).

### What Makes It **Split** Radiance Cascades (SRC)
Classic RC traces rays from every probe for every direction bin. **Split RC** inverts the work:
1. Trace opposite corners of each 2×2 tile (0.5 spp, two phases).
2. **Split** each pixel's ray across $C_0..C_3$ based on its `hit_distance`:
   - Every cascade whose interval the ray passes completely through receives a pass-through vote (increasing $\beta_c$).
   - The single cascade whose interval contains the hit receives the ray's shaded radiance (and a hit vote with $\beta = 0$).
3. Pixels falling inside the same probe pool their rays via atomics, naturally populating the cascade hierarchy without tracing unused empty-space probes.
4. Merge $C_3 \to C_2 \to C_1 \to C_0$, convolve $C_0$ into an octahedral irradiance atlas, and shade every pixel with reprojected diffuse history.

---

## 3. Linear Frame Pipeline Breakdown (Stages 0–7)

In `deferred_shading.js`, `this.gi.add_passes(...)` calls `RTGI.add_passes(...)` in `rtgi.js`. Every frame executes the following stages in strict order.

### Stage 0: Per-Frame Resources & Clear (`rtgi_src_clear`)
`rtgi.js` owns persistent GPU resources for SRC:
- `rtgi_src_hashmaps`: 4 concatenated open-addressing hash tables (`352,256` entries × 8 B = 2.82 MB; $4\times$ probe capacity, linear probing up to `SRC_HASH_PROBES = 32`).
- `rtgi_src_probes`: dense array of `SrcProbe(grid: vec3<i32>, lod: u32)` (`88,064` max probes × 16 B = 1.41 MB).
- `rtgi_src_counter_0..3`: 48-byte (`12 u32`) buffers holding `probe_count` plus two indirect dispatch structs:
  - `THREAD_DISPATCH_OFFSET = 16`: `(thread_dispatch_x, 1, 1)` for 64-thread workgroups.
  - `PROBE_DISPATCH_OFFSET = 32`: one workgroup per probe. Upper cascades dispatch `(count, 1, 1)`. Nonempty $C_0$ dispatches `(ceil(count / 2), 2, 1)` with index `2*x + y` to fit all 65,536 probes within WebGPU's 65,535 per-axis limit.
- `rtgi_src_cascade_0..3`: `vec4` slot buffers (~16 MB each for $C_0..C_2$, ~32 MB for $C_3$).
- `rtgi_src_irradiance_atlas`: `2048 × 2048` `rgba16float` texture holding $256 \times 256 = 65,536$ probe tiles of $8 \times 8$ texels (exact 1:1 match with `SRC_MAX_PROBES_0`).

`rtgi_src_clear` zeroes `hashmaps` and `cascades[0..3]`, and resets `counters[0..3]` to `[0,0,0,0, 0,1,1,0, 0,1,1,0]` (safe zero-workgroup indirect dispatches when empty) and `stages[0..3]`. Every referenced probe is overwritten during allocation, so its payload needs no clear.

---

### Stage 1: Sparse Probe Hierarchy Allocation
Probes are allocated **only where visible geometry exists**, organized in camera-centered LOD shells.

1. **`rtgi_src_init_c0` (`src_init_c0.wgsl`, half-rate `8×8`):**
   - Initialization, tracing, ray shading and deposition use the same `ceil(width / 2) × height` domain. `src_sample_pixel` hashes the tile to stagger a two-frame cycle alternating diagonals. Discard out-of-bounds lanes on either odd axis.
   - Skips sky/invalid pixels (`depth >= 1.0` or invalid normal).
   - Reconstructs the receiver and its nearest depth neighbors using `visibility_reconstruct_corrected_position`. In perspective, project the depth estimate onto the camera-relative pixel ray and apply the signed triangle residual from `motion.z` there. Adding the residual directly to an inverse-projected world point preserves lateral error.
   - Computes a camera-facing geometric normal (`src_receiver`) from those corrected neighbors. At depth breaks use the shading normal to avoid fitting a plane across a crease.
   - Selects camera-distance LOD (`src_select_lod`) using **Chebyshev distance** (`max(|dx|, |dy|, |dz|)`) so LOD shells are axis-aligned cubes matching the cubic probe grid (`LOD 0` $< 6\text{ m}$, doubling per LOD up to `SRC_MAX_LOD = 15`), with a smooth linear `blend` over the outer 10% (`0.9..1.0`) of each shell. On planar perspective receivers, `src_pixel_footprint` estimates the projected area using axial depth and the geometric normal. Coarsen by at most two levels to target 36 pixels (18 primary rays) per probe, increasing to 64 pixels (32 rays) for grazing surfaces. Layered surfaces keep that footprint even at a crease so the last row can pool rays with its own interior. Other discontinuities use distance alone. At viewport borders the curvature stencil uses three consecutive depth samples inward on the clipped axis.
   - Projects the unjittered pixel ray onto the receiver's geometric plane (`src_unjittered_position`) so TAA jitter does not shift probe cells or ray hashes.
   - Inserts `floor(src_grid_position(stable_pos, ds0, key))` at `lod.base` (and `lod.base + 1` when `lod.blend > 0`) into $C_0$'s hashmap via `atomicCompareExchangeWeak`, appending a `SrcProbe` and updating `counter_0`'s indirect dispatch counts. Allocation, deposit and resolve must use the same normal slice even when reconstruction fluctuates either side of zero.
   - `src_receiver_key` packs the signed dominant geometric axis above the four LOD bits. Preserve these seven bits through C3 so walls and floors do not share directional visibility. For nearly axis-aligned geometry, `src_layer_key` also marks bit 7 and stores the rounded plane coordinate in eighths of a probe spacing above it. This separates thin trim from parallel walls in C0 while retaining tangent interpolation.
2. **`rtgi_src_init_parent_0..2` (`src_init_parent.wgsl`, indirect via `THREAD_DISPATCH_OFFSET`):**
   - Three passes ($C_0 \to C_1 \to C_2 \to C_3$). Each allocated probe at `level` shifts `p.grid >> 1` and inserts its parent at `(level + 1, p.lod & SRC_FACE_LOD_MASK)`. Use the same mask for parent deposit and gather.

---

### Stage 2: Half-Rate Wavefront Ray Tracing & Shading
Selected pixels are processed in batches of up to 262,144 pairs of 32-byte records (16 MiB maximum). The first `batch.size` records hold primary hits. The next `batch.size` hold receiver origins, packed normals and primary directions, then visible emitter samples.

`prepare_emissive_light_instances` must cover allocated ECS rows. The TLAS build's `prim_count` counts dense transform slots, but leaf references can point beyond that count when chunks are sparse.

`rtgi_emissive_bin` runs once per frame. The compact light record adds the entity and three vertex indices (16 extra bytes per light). Up to 65,536 records compete by luminance × area in eight slots per hashed cell. Triangles below 3 m² use 6 m cells; larger triangles use 32 m cells. Both grids share the last 8,192 records of `rtgi_ray_work` (256 KiB, cleared before binning). The two preceding records (64 bytes, cleared together with the buckets) hold per-grid occupied cell bounds. Bin with `atomicMax` on sign-biased coordinates and their complements for maxima and minima respectively. An untouched grid decodes to inverted bounds. Clip the 27-cell search to these bounds but keep the original cell ordering and unclipped RNG indices. Salt the coarse hash and verify the grid and cell on lookup. Atomic insertion carries the weaker key forward; the key packs eight bits of log power, eight triangle hash bits and the 16-bit compact index. Keep the bucket count in `surface_cache.js` and `rtgi_emissive_common.wgsl` synchronized.

After tracing, `rtgi_emissive_prepare` evaluates the surrounding 3×3×3 cells using projected area, luminance and receiver cosine. Track two half-period-offset reservoir draws and the primary hit, even when they differ. The solid-angle density is `p = (weight / total) × distance² / (area × light cosine)`. Primary hits outside the candidate set have `p = 0`. Choose `N = 1` or `2` from total estimated irradiance and receiver support; cache rays use one. With `q = N×p` and `D = q² + h²`, multiply primary emission by `h²/D` and each visible guided sample by `(receiver cosine/π) × q/D`. Evaluate `h` for the respective direction: `1/(2π)` for pixels, `receiver cosine/π` for the cache. Sky and reflected light retain full weight.

Search each grid separately. The 27 cells always contain a sphere of one cell width around the receiver. Fade proposal support `s` smoothly from 1 to 0 between 70% and 100% of that radius, using squared centroid distance. Include `s` in candidate selection, then multiply the guided contribution by `s` and use `1 − s + s × h²/D` for primary emission. This complementary transfer matters even for a single candidate whose selection probability stays at 1 until it disappears. The grid bounds proposal work, not illumination.

Within four triangle radii, sample four equal-area subtriangles and select one point proportional to its guided weight. Trace only its visibility and use the mean of all four weights, including zeroes. This reduces near-field noise without increasing the shadow-ray count. These are candidates for one proposal, so they do not multiply `N`.

Both modes use two work records per lane. The second record's `b` holds the oct-encoded ray direction, analytic light scale, trace queue index and sampling sequence. Preparation replaces these with packed unorm16 barycentrics, the same scale, summed emitter weight and primary emission weight. Keep the primary hit's barycentrics full precision for cache geometry.

Test visibility separately for each area sample. Resample one visible point proportional to its contribution and multiply its textured `albedo * emission` by the summed weights. Write guided diffuse to the unused checkerboard neighbor, average it (including misses) in one extra C0 slot per probe (1 MiB), and add it after directional integration. Unpaired edge pixels use hemisphere sampling alone.

Deferred TAA reads the previous jittered lighting input. Stationary views pair opposite jitter phases when their depth ranges overlap, then run the edge filter on the paired signal so both phases use the same edge direction and HDR highlights retain their unfiltered coverage. Moving silhouettes use foreground motion, validate reprojected depth and normals, and favor current coverage over FXAA, sharpening and stale history at high-contrast HDR edges.

Both prepare passes count-sort 1,024 samples at a time into 64 octahedral bins, followed by inactive lanes. Complete 32-row pixel bands are transposed for spatial locality; partial bands and cache slots stay linear before sorting. Only traversal order changes. The queue aliases word 6 in the second record, so `RTGITraceWork` uses scalar fields there: different workgroups can write the receiver and its queue word. Never overwrite the whole second record during preparation or tracing. All downstream passes use original sample order.

1. **`rtgi_pixels_*_prepare` (`surface_cache_prepare.wgsl`) and `rtgi_pixels_*_trace` (`rtgi_trace.wgsl`, `cache_mode = 0`):**
   - Reconstructs identical `normal`, `lod`, `ds0`, and `stable_pos` as `src_init_c0`.
    - Generates a **progressive world-space ray direction** (`src_world_ray_index` + `src_r2` + `src_decode_sphere`): project `stable_pos` onto its dominant tri-planar axis quantized to `ds0 / 32`. Keep Morton order within each 32×32 block and hash the block, layer and axis for its phase. `SRC_FRAME_STRIDE` advances the fixed-point R2 sequence by approximately one R2 step per two-frame revisit. Map uniformly onto the sphere and flip into the outward geometric hemisphere. Trace and deposit must use the same frame index.
   - Traces `trace_ray_closest` through TLAS/BLAS from the corrected raster sample, **not** `stable_pos`, which can cross an edge. For simplified opaque clusters, negative G-buffer albedo alpha stores the incoming DAG error in world units. Primary and hybrid reflection origins add that distance along the normal to avoid hitting the finer BLAS from inside; probe placement and cache update origins are unchanged. The normal offset covers the half-float residual's rounding error plus `RTGI_RAY_BIAS`, with a world-coordinate precision floor shared by primary, cache and shadow rays.
   - On miss: stores `MAX_HIT_DISTANCE` (`65504.0`) so sky misses always traverse past $t_2$ into $C_3$ at every LOD `0..15`.
   - On backface (`tri_indices.w == 0`): tags `RTGI_BACKFACE` (acts as an opaque black blocker at `hit.t_hit`, never leaks sky).
    - On front-face hit, rotate `K = min(4, count)` evenly spaced analytic candidates by a uniform start. Resample by luminance × intensity × attenuation × cosine and trace one shadow ray from the offset position. The winner's scale is `(count/K) × total_weight/winner_weight`. Without analytic lights, forward the hit directly to shading with an invalid light index.
2. **`rtgi_pixels_*_shade` (`rtgi_shade.wgsl`, `cache_mode = 0`):**
   - On miss: both pixel and cache rays scale skybox or procedural sky radiance by `RTGI_SKYLIGHT_GAIN` ($\pi$) once, matching DDGI's uniform-sky response. This is a source gain, not a change to the $E / \pi$ integration. Never reapply it to reflected light.
    - On front-face hit (`rtgi_shade_hit`): interpolates hit position, normal, UV; samples bindless albedo, metallic, emission and roughness for metallic hits; evaluates direct lighting for the visible light (`* light_weight / PI`); queries `surface_cache_lookup` for **bounce 2+** irradiance; computes `albedo * emission + reflectance * incident`. Both ray modes carry hit distance in `b.w` until shading. For sub-cell rays, reduce interpolation confidence, not radiance, when maximum-axis anchor separation exceeds ray length. Keep support positive for geometrically compatible, unblocked anchors so a lone estimate retains its energy at creases. At one cell width and beyond use full support.
   - Temporarily writes `vec4(radiance.rgb, hit_distance)` to `frame.output` (`rtgi_indirect_diffuse`) — or `hit_distance = -1.0` for inactive/sky pixels — and stores hit `(position, normal, radiance)` back into `ray_work`.
3. **`rtgi_pixels_*_feedback` (`surface_cache_feedback.wgsl`, `cache_mode = 0`):**
   - Allocates or refreshes a persistent 64-byte cell in `surface_cache_cells` (`262,144` cells, 12 triangular probe offsets, lock-bit CAS) for front-face hits. Also observe one rasterized receiver per 4×4 tile, covering all phases in 16 frames so surfaces facing open sky retain leases. Only skip hit feedback when all contributing levels have already been refreshed.
   - The low three bits of `key.w` encode the signed normal axis; upper bits hold the cell level (0–6). Width starts at 0.09375 m, doubles at Chebyshev radii 6, 12, …, 192 m, and caps at 6 m. Allocate both levels over the outer quarter of each shell. Blend by distance and valid confidence, using the sign of lookup alpha for lease status. Blocker updates and backface retention use the queued source's stored level even after a camera move.

---

### Stage 3: Recurrent Surface Cache Update (Multi-Bounce GI)
Immediately after the pixel batches, `SurfaceRadianceCache.add_passes` runs one `SurfaceCacheTraceBatch` with `cache_mode = 1`.

- Updates `1/4` of the 262,144 cells per frame (`UPDATE_SLICES = 4`, interleaved by `params.frame % 4`).
- **6 passes:**
   1. `surface_cache_prepare` (`surface_cache_prepare.wgsl`): stages live cells (`age <= 48` frames) from the current slice into `ray_work`, masking the allocation lock before checking liveness and sorting rays.
  2. `surface_cache_update_trace` (`rtgi_trace.wgsl`, `cache_mode = 1`): traces 1 cosine-weighted hemisphere ray from a per-cell R2 sequence + 1 normal-biased shadow ray per live cell. A scrambled bit-reversed visit index covers each sixteenth of the uniform light distribution once per aligned 16-visit block, independently of the R2 direction.
   3. `surface_cache_update_emissive_prepare` samples one visible-emitter proposal with cosine-hemisphere MIS.
   4. `surface_cache_update_shade` (`rtgi_shade.wgsl`, `cache_mode = 1`): shades the hit using direct light + `surface_cache_lookup` and adds the guided contribution to the source estimate, including on primary misses. Never writes to `diffuse_output`.
   5. `surface_cache_update_feedback` (`surface_cache_feedback.wgsl`, `cache_mode = 1`): updates each source cell's running mean (`history_limit = 16`, sample luminance capped at `64.0`) and allocates newly hit front faces **inheriting the source cell's `lease`** read during shading. Off-screen chains expire after 48 frames. At byte 28 store the previous filtered endpoint as RGBE. Lookups move 25% toward the full-precision mean over four frames, with confidence ramping over eight samples for LOD interpolation and receiver fallback only. Do not scale the mean itself by confidence: that darkens young cells at every bounce. Feedback commits the old endpoint before replacing the mean. Debug uses the unjittered geometric receiver plane and the next shading frame because it runs after feedback.
   6. `surface_cache_publish` clears claim bits after all feedback. WGSL relaxed atomics cannot publish non-atomic geometry within a dispatch. Allocators drop requests at locked slots; separate read passes can safely use the completed payload.

---

### Stage 4: Ray Splitting / Deposition (`rtgi_src_deposit`)
`src_deposit.wgsl` runs on the current half-rate sample set (`8×8`), reading only the `(radiance.rgb, hit_distance)` entries written this frame in `frame.output`:

1. Skips pixels with `ray.w < 0.0`.
2. Recomputes identical `stable_pos`, `lod`, and `oct_uv = encode_octahedral_normalized(src_world_ray_dir(...))`.
3. Quantizes primary and guided radiance with the same `clamp(rgb, 0, 2047) * SRC_RADIANCE_SCALE` (`1024.0`) to `vec3<u32>`. Keep both paths at half-float range until deposit.
4. Walks $C_0 \to C_1 \to C_2 \to C_3$ (for `lod.base`, and `lod.base + 1` if `lod.blend > 0`), using one C3 Morton index (`src_dir_index`) for both LODs. Shift it right by two bits per coarser angular step. Measured black still votes but skips zero RGB atomics:
   - If `hit_dist <= t_level`: atomically adds `q_rgb` to `(r, g, b)` and `+1` to `beta_count` (lower 16 bits = total count), then stops.
   - If `hit_dist > t_level`, first look up the parent (`grid >> 1`). Only if it exists, atomically add `0x00010001` to `beta_count` (`+1` pass-through in upper 16 bits, `+1` total in lower 16 bits) and continue. Otherwise the current bin owns the remaining interval: deposit the radiance and a hit vote here.
   - Reserve each directional slot with `atomicAdd` before writing RGB. If the previous sample count is at least `SRC_MAX_SLOT_SAMPLES` (`2048u`), undo the packed count and beta increment together. Pass-through rays still reach coarser cascades.

After cache feedback the wavefront storage is free. During deposit, write one RGBE word per checkerboard lane (`2 × cosine × primary + guided`, in E/π units) into that storage. Explicitly zero inactive and odd-edge lanes; measured black has a nonzero exponent. Size the work buffer for the larger of the paired wavefront plus grid bounds and buckets and this half-resolution array, rounding to whole 32-byte records so binning and sampling agree on the tail offset.

---

### Stage 5: Coarse-to-Fine Cascade Merging (`rtgi_src_merge_3`, `2`, `1`)
`src_merge.wgsl` runs for `level = 3`, then `2`, then `1`, dispatched indirectly with **1 workgroup of 64 threads per allocated probe** (`PROBE_DISPATCH_OFFSET`):

1. **Parent lookup:** For $C_1$ gathering $C_2$, lanes 0–7 share the eight sparse trilinear neighbors. Each axis weights the parent 3 and the neighbor toward the child 1. This preserves the quarter-cell offset without pulling light from across nearby occluders. Only $C_2$ gathering the open-ended $C_3$ interval uses all 27 neighbors, with axis weights 4 (center), 3 (toward child), 1 (opposite) for sparse distant emitters. Both kernels preserve the same center on complete grids.
2. **Merge in 64-direction chunks:** unpack `count`, `j_rad = rgb / (count * 1024)`, and `beta = (beta_count >> 16) / count`. For `level < 3 && beta > 0`, gather `cascade_upper[nidx * upper_stride + d]` and compute `merged = j_rad + beta * (upper_rad / upper_w)`. Normalize over valid neighbors only; mark unresolved if `upper_w == 0 && beta > 0.5`.
3. **4:1 Morton angular collapse:** At every upper level, bins `[4k..4k+3]` form a 2x2 octahedral patch for parent bin `k`. Sundown uses octahedral directions rather than the [SRC paper's](https://arxiv.org/abs/2607.20384) directional grid. Weight each valid child by the same center solid-angle approximation used at C0. Lanes 0–15 divide summed weighted RGB by summed weight, writing validity 1 for any support, 0 otherwise. Measured black contributes weight; missing bins do not. Only C3 attempts to complete empty bins from its six axial neighbors before weighting. C1 and C2 collapse in place after synchronizing reads; C3 uses a separate output so neighbors can still read all original deposits.

---

### Stage 6: Base Cascade Merge & Irradiance Atlas Baking (`rtgi_src_merge_c0`)
`src_merge_c0.wgsl` runs indirectly with **1 workgroup of 64 threads per $C_0$ probe**:

1. **Merge $C_0$ with $C_1$ (lanes 0–15):** compute $I_0 = J_0 + \beta_0 \cdot \text{ParentGather}(I_1)$ into `shared_i0[16]` with the eight-tap sparse trilinear kernel from Stage 5. For each octahedral bin use the direction before normalization to compute its solid-angle weight `1 / length(v)^3`. Fold XY for negative Z exactly as in `decode_octahedral`; otherwise opposite hemispheres receive unequal weights.
2. **Hemisphere gap filling:** lane 0 computes the ray-count-weighted average observed direction (`shared_hemisphere`); unobserved bins (`count == 0`) in that forward hemisphere borrow valid radiance from $C_1$ at half weight in the convolution.
3. **Outlier rejection and confidence:** Limit weakly sampled directional peaks to `2 + 3 × second_brightest` using the second highest measured bin peak. Scale RGB together to preserve hue, fading out the limit from 4 to 16 rays in the bin. Probe confidence is `smoothstep(0.0, 12.0, total_rays)`.
4. **Cosine-weighted irradiance convolution (lanes 0–35):** integrates the 16 merged directions weighted by `max(dot(n_oct, dir), 0) * solid_angle` into a $6\times 6$ octahedral grid (`oct_uv = (ix + 0.5) / 6.0`), storing premultiplied `vec4((sum / w_sum) * confidence, confidence)` (in $E / \pi$ units).
5. **Octahedral border padding (all 64 lanes):** copies the $6\times 6$ interior into an $8\times 8$ tile with mirrored edge borders (`5 - s` on the same edge) and diagonally opposite corner wrapping, then writes to `(probe_idx % 256, probe_idx / 256)` in `irradiance_atlas`.

---

### Stage 7: Final Full-Resolution Diffuse GI Shading (`rtgi_src_shade`)
`src_shade.wgsl` runs at full resolution (`8×8`) and overwrites `frame.output` (`rtgi_indirect_diffuse`) with the final diffuse GI:

1. Encodes the pixel's **shading normal** (including normal maps) into `oct_local = 1.0 + encode_octahedral_normalized(normal) * 6.0`.
2. Samples `src_sample_lod` at `lod.base` (and blends with `lod.base + 1` when `lod.blend > 0`):
   - For a planar layer, gather a 3×3 quadratic B-spline on its two tangent axes. Its weights and first derivatives are continuous as the receiver moves between probes. Other surfaces use the eight trilinear neighbors. Both paths use bilinear atlas filtering and multiply by `1 - smoothstep(0.35, 0.9, plane_distance / ds0)` to suppress probes far from the receiver plane.
   - Normalizes by `sum(w * s.w)` so low-confidence probes smoothly yield to well-sampled neighbors.
3. Preserves incident irradiance for deferred material evaluation and reprojects the previous indirect estimate using motion vectors. Each bilinear tap must match the shading normal, geometric plane and reconstructed surface position. At grazing angles allow up to 1.5 projected pixel spans along the surface without relaxing the plane test. Reject history below 24% valid coverage. Stationary silhouettes get full coverage weight at 25%; fast motion uses a stricter 20–55% ramp. Fast motion normally caps the count at four; full coverage and close lighting agreement preserve the full eight samples. A missing atlas estimate can borrow history once with zero count.
   - Before the coverage ramp, reject history whose peak exceeds `4 × current_peak + 0.05` if raw support is below 99%, motion exceeds one pixel, or the signed trend is below −0.45. Apply the same peak test to two-frame edge reuse, which lacks adjacent-frame support. Missing atlas estimates require 99% support to borrow history.
   - Valid reprojected history ramps in near the edge new pixels enter. Cap the count from one to eight over seven frames of travel along each axis rather than multiplying down young history on every frame; at or below 0.25 pixels per frame that axis is unchanged. This softens the boundary between freshly visible pixels and settled history without changing offscreen or surface rejection.
   - Alpha below 7 stores the effective count. Decode `[7,8]` as mature history (eight samples) with signed trend `2×alpha−15` before interpolating. The trend follows the sign of the largest channel change with 21% new weight. Keep damping until trend times signed change exceeds 0.25. `src_accumulate` damps small inconsistent changes on mature, validated receivers even during motion. Preserve the trend during motion so sustained changes restore up to 25% current weight on validated surfaces. Extreme spikes lower confidence toward four. Brief highlights may be attenuated.
   - At discontinuities with atlas support below 0.15, use the post-feedback surface cache as additional evidence before reprojection. Require matching geometry and more than half confidence. Fade out cache contributions that are much brighter than the current measurement to preserve contact shadows.
   - For low-motion pixels without adjacent-frame support, elect up to four lanes per 8×8 tile using workgroup atomics. After the tile barrier each winner exclusively updates one `rtgi_edge_history` record for its jitter phase. Require exact two-frame age and matching lane, world-position and normal fingerprint. Cap at four visits. The two phases together cost 128 bytes per tile.
4. Missing C0 estimates first try the next spacing and, at discontinuities, the adjacent planar interior's LOD with the same face key. If still missing, `src_recover_receiver` gathers current checkerboard samples from three pairs across five rows, validating normal, corrected plane gap and world distance before reprojection. `src_repair` checks estimates with fewer than four effective samples against immediate neighbors inside the 8×8 workgroup. Require at least two supported neighbors with compatible normals, both planes, positions and indirect weights. Limit isolated bright outliers; initialize missing estimates from the supported mean at count one, never brighten measured dark contacts. Every lane, including partial tiles, must reach the barrier. `rtgi_store_history` copies the resolved image to a persistent full-resolution `rgba16float` texture (8 bytes/pixel), recreated on reset or resize.
4. Downstream in `deferred_lighting.wgsl`, `GI_INCLUDES_AO` is set when RTGI is active: `calculate_indirect_brdf` multiplies `albedo * irradiance` by material micro-AO (`tex_smra.a`) rather than screen-space `ao` (avoiding double-darkening crevices already occluded by $C_0$), while keeping full `ao` for specular occlusion.

---

### Reflection reuse after Stage 7

When reflections are enabled, `ReflectionBatch` reuses `rtgi_ray_work` only after `rtgi_src_shade` consumes the receiver samples. The half-resolution reflection grid fits within the checkerboard allocation. For each bounded batch, `ssr.wgsl` marks both the trace index and the shade record inactive before any early return. Only eligible screen-space misses enqueue their GGX direction; diffuse hemisphere samples cannot substitute for that direction. `RayTraceBatch` runs the same BVH traversal and material/light shading as RTGI, without emissive guiding or feedback. The surface cache is read-only. In `ssr_raycast`, positive alpha identifies SSR UV (unused blue channel), zero is unsupported, and negative alpha identifies traced radiance. Magnitude is ray travel distance, with 65504 standing in for sky. On BVH misses, write skybox or analytic sky radiance along the traced direction with negative alpha and no diffuse `RTGI_SKYLIGHT_GAIN`. Preserve existing texels for inactive lanes and backfaces. Other GI strategies retain SSR alone.

Reflection batches alone filter the read-only surface cache. At each active LOD, project four cell centers onto the hit plane along its dominant axis and bilinearly combine compatible entries by absolute confidence. Run plane, blocker and support tests at the original hit. The filtered alpha is confidence, not a lease signal; never use it to skip feedback for GI rays.

Trace and resolve use `ssr_receiver` to cycle through the four quadrants of each trace cell over four frames. GGX sampling uses a pixel-scrambled R2 sequence independent of the short receiver cycle. `ssr_resolve` combines SSR and BVH taps in one depth/normal-weighted footprint. Smooth reflections interpolate from the current receiver phase; rough ones blend the four cells more evenly. Reproject SSR hits into the lighting history, which already contains emission. Only usable hits contribute to normalization, including valid black radiance. Resolve averages linear incident radiance, then applies the receiver’s split-sum GGX approximation using reflectance, metallic, albedo and view angle. The directional term fades out as deferred lighting brings in broad reflection. Strength is a compatibility tag, not a radiance multiplier. Resolve alpha stores zero for unsupported pixels. Otherwise it packs five strength bits and six square-root-encoded hit-ratio bits plus one, exactly representable in half precision. Average the ratio `travel / (eye_distance + travel)` across accepted taps, not the raw distances, so a single sky sample cannot dominate nearby geometry.

Instance-count changes can re-upload an entire ECS chunk, clearing the GPU-generated previous transforms even for unchanged neighbors. In `visibility_draw_pipeline`, a zero homogeneous previous position means there is no usable transform. Project the current world position through the previous camera instead. This preserves camera motion and jitter without dividing by zero; the lighting passes must still validate the previous surface.

`ssr_temporal` projects the virtual image into the previous view. For a planar mirror the virtual hit continues along the eye-to-receiver line by the ray travel distance. In homogeneous coordinates this is proportional to `receiver_clip - ratio * eye_clip`, both projected by the previous camera. For convex surfaces, temporal estimates curvature from one-sided normal slopes and shortens the virtual distance using the local spherical mirror approximation. Apply this after unpacking the travel ratio so small virtual offsets survive quantization. Fade the correction on rough surfaces. Remove projection jitter and gather bilinear history, validating each tap against receiver depth, normal and strength before combining colors and decoded counts. Favor surface motion on moving objects.

Scale the 3×3 spatial kernel by the projected GGX cone (`roughness² * focal_pixels * hit_ratio`). Use two-pixel spacing for cones at least two pixels wide, otherwise one. Reject incompatible hit distances most strongly at contacts and on flat surfaces. Clamp history to the current weighted color mean plus or minus a motion-dependent multiple of standard deviation, even for high confidence. If no spatial support remains, halve the count on each reuse and discard exhausted history. Both resolve and temporal use depth tolerance relative to the perspective depth asymptote (3% in inverse depth), or 0.03 world units for orthographic views. Temporal output repurposes the six hit-ratio bits for sample count minus one. Start at one after rejection and cap at 64 for stationary pixels, dropping to two with motion. Give each new sample at least reciprocal-count weight so the first noisy frame cannot dominate newly visible faces. Compatible history raises the HDR outlier threshold for sustained highlights and softens variance clipping on stationary surfaces. It writes directly to alternating `ssr_output` and `ssr_temporal` images. Consumers must use `reflection_texture` rather than a fixed image name.

## 4. Visual Dataflow

```text
G-Buffer (Depth, Normal, Motion)
   │
   ├─► [0] rtgi_src_clear
   │         Clears hashmaps, cascades[0..3]; resets indirect counters & stage params
   │
   ├─► [1] src_init_c0 ─► src_init_parent (0→1→2)
   │         Allocates sparse 4-level LOD probe hashmaps + indirect dispatch counters
   │
    ├─► [2] Bin emitters, then pixel batches (262k pairs/batch, half-rate, cache_mode=0):
   │         rtgi_pixels_*_prepare (Morton-R2 direction + sort) ─► rtgi_trace (BVH + shadow)
   │         rtgi_pixels_*_emissive_prepare (candidate MIS + visibility)
   │           └─► rtgi_shade (direct + surface_cache_lookup ─► temp frame.output = (rgb, hit_dist))
   │                 └─► surface_cache_feedback (allocates/refreshes hit cells in 262k cache)
   │
   ├─► [3] Surface Cache Slice Update (1/4 of 262k cells/frame, multi-bounce, cache_mode=1):
    │         surface_cache_prepare ─► rtgi_trace ─► emissive_prepare ─► rtgi_shade ─► surface_cache_feedback ─► surface_cache_publish
   │
   ├─► [4] src_deposit
   │         Reads temp frame.output, splits each ray across C0..C3 by hit_dist (capped atomics)
   │
   ├─► [5] src_merge (C3 → C2 → C1, indirect 1 wg/probe)
   │         Weighted upper merge (J + beta * I_upper) + in-place 4:1 Morton angular collapse
   │
   ├─► [6] src_merge_c0 (indirect 1 wg/probe)
   │         Merges C0 + C1, fills hemisphere gaps, convolves 16 dirs → 6×6 oct + 8×8 padded tile
   │
   └─► [7] src_shade
             Atlas gather + LOD blend + validated reprojection ─► rtgi_indirect_diffuse ─► rtgi_store_history
```

---

## 5. Non-Negotiable Invariants

### 5.1 Buffer Sizes, Offsets & Struct Layouts
1. **JS $\leftrightarrow$ WGSL constant lockstep:** `rtgi.js` (`HASH_WORDS`, `PROBE_WORDS`, `CASCADE_SLOTS`, `COUNTER_WORDS`, `CASCADE_DIRS`) must match `src_common.wgsl` (`SRC_MAX_PROBES_0..3`, `SRC_PROBE_OFFSET_0..3`, `SRC_HASH_SIZE_0..3`, `SRC_HASH_OFFSET_0..3`) identically. Hash table sizes must remain powers of two (`& (size - 1u)`).
2. **Indirect dispatch offsets:** `SrcCounter` / `SrcCounterAtomic` is 48 bytes (`12 u32`). `THREAD_DISPATCH_OFFSET = 16` and `PROBE_DISPATCH_OFFSET = 32`. `counter_init_data` must keep `y = 1, z = 1` with `x = 0`.
3. **Atlas capacity lockstep:** `2048 × 2048` atlas with `8 × 8` tiles (`SRC_ATLAS_COLS = 256`) holds `65,536 == SRC_MAX_PROBES_0` probes. Any change to `SRC_MAX_PROBES_0` requires updating atlas dimensions and constants together.
4. **Surface Cache dual-view parity:** `SurfaceCacheCell` and `SurfaceCacheWritableCell` in `surface_cache_common.wgsl` must remain byte-for-byte identical (64 B), and `RTGIRayWork` must remain 32 B (verified in `tools/tests/renderer_bindings.test.js`).
5. **No per-frame JS allocations:** Reuse persistent pass descriptors, typed arrays, and `SurfaceCacheTraceBatch` instances inside `RTGI` and `SurfaceRadianceCache`.

### 5.2 Resource Aliasing & Pass Contracts
1. **`frame.output` (`rtgi_indirect_diffuse`) lifecycle:** Written by `rtgi_pixels_*_shade` as `(radiance.rgb, hit_distance)`, read by `rtgi_src_deposit`, then overwritten by `rtgi_src_shade` with final `(diffuse.rgb, confidence_and_trend)`. `surface_cache_update_shade` (`cache_mode == 1`) **must never** write to `diffuse_output`.
2. **No atlas clear required:** `irradiance_atlas` is not cleared because `hashmaps` is cleared every frame and `src_merge_c0` writes all 64 texels of every allocated $C_0$ probe. Never index `irradiance_atlas` without a valid lookup in the current frame's `hashmaps`.
3. **Upper binding on $C_3$:** `rtgi_src_merge_3` reads raw unsigned `cascades[3]` via `cascade_upper` and writes `rtgi_src_far_merged` (256 entries per probe). Only C2 and C1 reinterpret upper words as merged floats. C2 reads the compact far buffer with stride 256; C1 reads C2 with its original stride of 256.
4. **Hashmap overflow safety:** When `probe_count >= max_probes`, `hashmaps[slot].probe_index` must stay `0u` and indirect dispatch counters must not advance. All consumers clamp `min(counter.probe_count, src_max_probes(level))` and require `entry.probe_index != 0u`.

### 5.3 Spatial, Angular & Radiometric Contracts
1. **Cross-pass determinism:** `src_init_c0`, `surface_cache_prepare` (`cache_mode == 0`), and `src_deposit` must compute identical `src_receiver`, corrected world position, `src_select_lod`, `src_unjittered_position`, and `src_world_ray_dir`.
2. **Unjittered NDC sign contract:** `src_unjittered_position` assumes right-handed perspective projection (`P[2][3] == -1`) matching `apply_projection_jitter` in `engine/src/core/shared_data.js` (`jitter_ndc = -vec2(P[2][0], P[2][1])`).
3. **Morton ordering & in-place 4:1 collapse:** `src_dir_index`, `src_c0_oct_uv`, `src_merge.wgsl`, and `src_merge_c0.wgsl` depend on 2D Morton bin ordering so `[4k..4k+3]` at level $L+1$ map to bin `k` at level $L$ and can be collapsed in-place behind the read cursor.
4. **Sky miss distance:** Primary ray misses must record `MAX_HIT_DISTANCE` (`65504.0`) so sky radiance passes through $C_0..C_2$ into $C_3$ across all LODs `0..15` ($t_2(\text{LOD } 15) = 62,914.56 < 65,504.0$).
5. **Fixed-point atomic headroom:** `2047` is the largest half-float below `2048`. At scale `1024` and `2048` accepted samples, the maximum RGB sum is `4,292,870,144 < 2^32`. A separate load followed by an increment can race and exceed that limit. Guided slots use the previous atomic count too, with the denominator capped at merge.
6. **Octahedral UV & border alignment:** Interior $6\times 6$ texels occupy `1..6` in each $8\times 8$ tile (centers `1.5..6.5`); `src_shade.wgsl` samples `1.0 + oct(normal) * 6.0`. Edge borders mirror on the same edge (`5 - s`), and corners wrap to the diagonally opposite interior corner.
7. **Radiometric units ($E / \pi$):** Both `SurfaceRadianceCache` and `irradiance_atlas` store **irradiance divided by $\pi$** ($E / \pi$). `rtgi_shade_hit` uses `src_indirect_weight` for secondary hits. `src_shade` uses that weight only for repair compatibility; the `gi_diffuse` view shows incident lighting. Deferred shading applies the receiver diffuse and compensated broad reflection once, fading the latter in over roughness 0.5–0.7 as SSR cuts out.
8. **Lock-free Surface Cache safety:** `surface_cache_prepare` only queues live cells; `surface_cache_allocate_level` only evicts expired cells (`!live`), requires matching keys, normal dot ≥ 0.95, gaps ≤ min(1% of cell width, 7.5 mm) on both planes and blocker compatibility for refresh and lookup (continue probing past incompatible surfaces), and only atomically updates `lease` on live cells. Secondary rays inherit their source cell's `lease` (strictly in `[1, 0x7fffffff]`).
9. **Local blockers:** Byte offset 12 stores one transverse front- or backface hit within a cell width (oct normal XY, plane gap in cell widths, remaining visits; one byte each). Orient backfaces toward the anchor and keep them opaque black; they never allocate cells. The source lane updates this word atomically because other feedback lanes may read it. Prefer the nearest plane and expire it after 16 visits without renewal. Lookup and refresh reject points across that plane or with one gap below 15% and the other above 40% of cell width. This approximates visibility only for sampled blockers.
10. **Motion spikes:** For moving receivers with at least three prior samples and 90% validated coverage, bound a bright excursion to three times the previous peak plus 0.1, scaling RGB together. Compute disagreement before this limit so genuine changes can still reset confidence.

---

## 6. Agent Verification Checklist

After modifying any file listed in Section 1:
1. Run `npm run format:wgsl -- <changed-gi-wgsl-files>` on modified GI WGSL files.
2. Run `node tools/shader_preprocessor.js` to verify all shader variants preprocess and reflect cleanly.
3. Run `node --test tools/tests/renderer_bindings.test.js` (and `npm run test:smoke`) to verify struct layouts, bindings, and slice/lease logic.
4. Inspect both debug views when testing visually:
   - `gi_diffuse` — verify cascade continuity, LOD transitions (6 m / 12 m shells), close-up wall stability, and contact occlusion.
   - `gi_surface_cache` — verify multi-bounce cache allocation, plane-gap behavior, and lease expiration.
