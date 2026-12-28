# Split Radiance Cascades GI (SRCGI / RTGI) — Architecture & Invariants

This document explains how **Radiance Cascades (RC)** and **Split Radiance Cascades (SRC)** work, gives a linear pass-by-pass breakdown of Sundown's RTGI pipeline (`renderer.gi.strategy=rtgi`), and defines the invariants that must be preserved when modifying any GI or Surface Cache code.

---

## 1. RTGI implementation index

Use the [RTGI overview](rtgi.md) to locate the JS owner, shader and stage for a task. This guide covers the underlying algorithms and contracts. Jump to [dataflow](#4-visual-dataflow), [invariants](#5-non-negotiable-invariants) or [verification](#6-agent-verification-checklist).

---

## 2. Fundamentals: Radiance Cascades & Split RC

### The Radiance Cascades Insight (Penumbra Theorem)
- Light from **nearby** surfaces changes rapidly across space (high **spatial** resolution) but covers a wide solid angle (low **angular** resolution).
- Light from **distant** surfaces changes slowly across space (low **spatial** resolution) but occupies a narrow solid angle (high **angular** resolution).

Radiance Cascades partition the ray distance $[0, \infty)$ into 4 nested distance intervals ($C_0..C_3$):

| Cascade | Distance Interval | Probe Spacing (LOD 0) | Angular Bins (Equal-area) | Max Probes | Hash Table Size |
| --- | --- | --- | --- | --- | --- |
| $C_0$ (finest) | $[0,\; t_0]$ | $0.075\text{ m}$ | $8 \times 4 = 32$ | `65,536` | `262,144` |
| $C_1$ | $(t_0,\; 4t_0]$ | $0.15\text{ m}$ | $16 \times 8 = 128$ | `16,384` | `65,536` |
| $C_2$ | $(4t_0,\; 16t_0]$ | $0.30\text{ m}$ | $32 \times 16 = 512$ | `4,096` | `16,384` |
| $C_3$ (coarsest) | $(16t_0,\; \infty)$ | $0.60\text{ m}$ | $64 \times 32 = 2048$ | `2,048` | `8,192` |

*(where $\Delta s(\text{level}, \text{lod}) = 0.075 \cdot 2^{\text{level} + \text{lod}}$ and $t_0 = 1.6 \cdot \Delta s(0, \text{lod})$.)*

Each step up in cascade level:
- **Spatial spacing doubles** ($\times 2$ per axis)
- **Angular bin count quadruples** ($\times 4$ on the 2D equal-area map, i.e. $\times 2$ per axis)
- **Distance interval quadruples** ($\times 4$)

Each `(probe, direction bin)` stores two quantities:
- $J_c$: radiance arriving from hits **inside** cascade $c$'s interval.
- $\beta_c \in [0, 1]$: **transmittance** (visibility) through cascade $c$'s interval — the fraction of rays that passed cleanly through interval $c$ without hitting geometry.

Full-range radiance is reconstructed by **merging coarse-to-fine** ($C_3 \to C_2 \to C_1 \to C_0$):
$$I_c(\mathbf{p}, \omega) = J_c(\mathbf{p}, \omega) + \beta_c(\mathbf{p}, \omega) \cdot \text{ParentGather}(I_{c+1})(\mathbf{p}, \omega)$$

A ray hitting a nearby wall in $C_0$ drives $\beta_0 \to 0$ (blocking distant light cleanly with accurate contact occlusion); an unobstructed ray drives $\beta_0 \to 1$ (pulling sharp, high-angular-resolution distant illumination from $C_1..C_3$).

### What Makes It **Split** Radiance Cascades (SRC)
Classic RC traces rays from every probe for every direction bin. **Split RC** inverts the work:
1. Trace one hemisphere ray per valid visible pixel per frame.
2. **Split** each pixel's ray across $C_0..C_3$ based on its `hit_distance`:
   - Every cascade whose interval the ray passes completely through receives a pass-through vote (increasing $\beta_c$).
   - The single cascade whose interval contains the hit receives the ray's shaded radiance (and a hit vote with $\beta = 0$).
3. Pixels falling inside the same probe pool their rays via atomics, naturally populating the cascade hierarchy without tracing unused empty-space probes.
4. Merge $C_3 \to C_2 \to C_1 \to C_0$, convolve $C_0$ into an octahedral irradiance atlas, and shade every pixel from the pooled world-space observations.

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
- `rtgi_src_cascade_0..3`: 33/32/32/64 MiB including one guided slot per C0. In-place C3 reduction saves the previous 8 MiB far buffer. Relative to 16 directions this costs 72 MiB more, plus ~1.68 MiB for `rtgi_src_ray_ranges` (cleared each frame) and one `u32` per pixel in `rtgi_src_ray_indices`.
- `rtgi_src_irradiance_atlas`: `2048 × 2048` `rgba16float` texture holding $256 \times 256 = 65,536$ probe tiles of $8 \times 8$ texels (exact 1:1 match with `SRC_MAX_PROBES_0`).

`rtgi_src_clear` zeroes `hashmaps` and ray-range state, and resets `counters[0..3]` to `[0,0,0,0, 0,1,1,0, 0,1,1,0]` (safe zero-workgroup indirect dispatches when empty) and `stages[0..3]`. Every referenced probe is overwritten during allocation, so its payload needs no clear. After allocation, `rtgi_src_clear_active_0..3` initialize all slots of published dense probes, including C0’s guided accumulator. Unpublished capacity remains untouched and unreachable through the current hash table. Replay/deposition start only after the active clears.

---

### Console telemetry (`rtgi_stats`)

Press `=` and run `rtgi_stats` to sample the pipeline at up to 10 Hz. The last three words of `SrcRayRanges` hold pixel rays, cache rays and an opt-in flag. On sampled frames the clear preserves only the uploaded flag. In `surface_cache_prepare.wgsl` the inactive bin's exclusive offset minus the workgroup start counts exactly the valid closest-hit rays, including probe-overflow fallbacks. Visibility and reflection rays are separate. A graph-local pass copies these two counts and four raw probe counts to one 24-byte readback; clamp each count to its pool limit before displaying occupancy. Memory estimates include resident `rtgi_` and `surface_cache_` buffers and single-level RGBA16F images, not shared scene data.

### Stage 1: Sparse Probe Hierarchy Allocation
Probes are allocated where visible geometry exists, with a bounded receiver/transport hierarchy. The world-owned planar mode (PR #59 research) uses fixed physical C0 spacing on compatible planes; native sampling remains available for heterogeneous or capacity-constrained scenes.

**World probe capacity control.** `rtgi_src_capacity_control` is a persistent 48-byte buffer. At reset the fixed-world mode is considered first. The very first nonempty topology sample (one receiver per 4×4 tile) selects hybrid mode if fewer than 90% of valid receivers have compatible signed plane addresses. Blank loading frames do not choose a mode. Independently, an exact C0 reservation-attempt count after primary, overlap and halo allocation triggers a same-frame GPU-indirect rebuild at a coarser policy before tracing or deposition. The policy can only move forward until scene/resolution reset: fixed physical LOD 1 → world-owned near/native distant → native → increasingly coarse native. At most four allocation attempts run in a frame, including one optional emitter-refinement-disable retry; unused retry dispatches are zero. Native fallback retains the full C0 budget; exceptional upper-chain pressure in a world-owned/hybrid mode may advance the next frame’s policy. Once native fallback is selected, each upper cascade reserves its candidate tags and accumulates child observations, then counts distinct parents into 64 deterministic priority buckets ordered by logarithmic observation support and world-key hash. Only complete buckets that fit the physical budget are published. Lower intervals retain the measured full-ray remainder if their containing parent was intentionally omitted; upper pressure no longer forces the entire C0 view to coarsen. Upper counter word 7 tracks intentionally omitted native candidates separately from hard rejections. The bound is the original 65,536 C0 slots, not a larger atlas. Publish dense indices only for admitted probes, clamp dispatch to published counts, and never consume uninitialized tickets from unpublished reservations. In exceptional pressure remaining unadmitted receivers keep the native receiver/cache fallback rather than reading invalid slots. The chosen mode is copied into the cache uniform and frozen C0 snapshot so collection, projected position, deposition, resolve, cache lookup and debug use the same policy.

**Emitter-region world ownership and raster sampling.** Hybrid mode additionally permits world-owned LOD 3 (0.6 m C0 spacing) near bright small emissive triangles. Before C0 allocation, compact triangle power above 0.7 and area below 3 m² mark the containing and adjacent 6 m world cells in a 32 KiB atomic dual-hash bitset, copied to a 256×32 r32uint sampled texture (another 32 KiB). Hash collisions can only request extra optional coverage. All receiver collection, preparation, deposition, resolve, debug, and world anchor/parent eligibility use the same influence and frozen disable flag. Optional C0/halo pressure triggers a dedicated retry disabling refinement before normal capacity escalation; mandatory upper pressure first disables refinement for the next frame. The flag persists until scene or resolution reset and is copied through the C0 snapshot and cache uniform. Actual raster position evaluates the refined irradiance field while the unjittered receiver still selects allocation keys. When a reliable perspective planar pixel footprint exceeds half the C0 cell, four Gauss points integrate the physical receiver-plane footprint and combine atlas numerator and support. No neighboring screen pixels or added denoising/history are used. World ownership removes camera-dependent transport flicker in coarse emissive pools; raster-aligned sampling removes the mismatch with TAA reprojection.

**Demand-driven world parent allocation.** Before screen deposition, initialize C0 anchors and allocate the native containing chain (including overlap rays) only where native receiver observations need it. After each world interval deposit, inspect actual nonzero transmittance and reserve containing parents before optional interpolation neighbors. Count unique optional halo tags into 16 deterministic world-hash priority buckets; admit only complete buckets that fit the remaining physical parent capacity. Publish each reserved slot at most once. Native prefixes already contain measured interval evidence: clear only the newly admitted suffix before anchoring and dispatching upper world packets. This avoids allocating large empty parent hierarchies or selecting a random subset of halos at the capacity cliff. Counters keep admitted dense occupancy separate from demand/rejections. Capacity remains 65,536/16,384/4,096/2,048; no increase in cascade/atlas storage. The small control, snapshots, dispatch arguments and three halo histograms are extra scratch, in addition to the research prototype's existing world anchor/requests buffers.

**Exact shared C0 emitter distribution.** The 16 rays of a world C0 packet have identical biased origin and normal. The C0 emissive pass dispatches original dense packet slots instead of the compact queue. Each 16-lane packet builds the ordered distribution once in workgroup memory; each ray replays the same weighted reservoir draws with its original RNG sequence, prefix weight, and independent primary-hit MIS and visibility tests. The bounded 64-entry list falls back to the original exact selector on overflow. The existing membership mask rejects only impossible primary-light matches. No additional global memory, rays, temporal history or emitter approximation. Separate cache and upper-world shader variants compile out unreachable local/guide branches.

**Meshlet visibility reservations.** Frustum and occlusion cull predicates (including shadow selection updates) are unchanged. Surviving lanes reserve a single contiguous output range per subgroup, then scatter their original payloads using exclusive ranks. Visible list order was already unordered; every selected entry and page request is retained.

**Conservative emissive-material gate.** A GPU scan of the entire uploaded material parameter array sets the reserved emissive-list header word if any material can pass the existing emission-scalar rejection. The original instance preparation and triangle compaction run unchanged when set; otherwise they return before geometry reads. Unused positive materials conservatively keep the old path. The header is cleared once before scanning; dynamic material writes are observed in the same frame.

**Coalesced C0 clear.** Each 128-lane group clears one contiguous block of up to 64 published C0 probes, using the existing thread-dispatch counter instead of one group per probe. Both directional and guided slots are cleared before replay/deposit; unpublished storage is untouched.

**Thin-surface parent witnesses.** An owned coarse cell's ideal tangent center can miss a narrow surface even when its child anchors are valid. A center miss must not erase the parent's continuation coverage. During the existing world-packet pack pass, for level > 0 in world-owned modes only, search the four containing tangent children by exact signed plane key and canonical normal coordinate. Reuse the nearest geometrically verified child anchor when the center is absent; ties at floating-point precision preserve deterministic child order. The selected anchor stays within the parent footprint, a real surface point rather than a fabricated center. An exact parent anchor always wins, and no witness leaves the parent unowned. This permits a thin slab to retain angular continuation through C1–C3 rather than degrading to piecewise cache-only irradiance, restoring the previously missing prescribed angular rays without increasing per-packet ray counts, capacity limits or history samples. Native fallback and C0 ownership remain unchanged. The real-device audit `electron tools/tests/rtgi_world_anchor_audit.cjs` exercises the cooked pack shader with missing centers, signed layer and containing-cell fixtures.

**Compact world packets.** Anchor validation is followed by a workgroup-compacted list of valid owned probe indices, with one count word per level. World preparation, deposition and parent allocation index that list; requested upper angular cones remain indexed by the original dense probe slot. Empty batches skip finalization, and a second surface-cache publish is dispatched only when any world packets exist. The lists total approximately 344 KiB at full capacity; there is no increase in cascade slots. For signed axis-aligned anchors, the exact nested Morton digit permutation and antipodal polar reflection replace repeated spherical encode/decode during deposition. The world C0 ray terminates at its interval boundary; a confirmed pass-through preserves its guided-emitter estimator but skips terminal-hit shading. Upper rays retain the interval-specific truncation. Screen receivers owned by world probes omit primary direction generation, sorting and traversal, while retaining deterministic receiver-local projected emissive quadrature and cache observation. Native and world packet shaders use separate compile-time paths with the same wavefront layout.


1. **`rtgi_src_init_c0` (`src_init_c0.wgsl`, full-rate `8×8`):**
   - Initialization, tracing, ray shading and deposition share a full-resolution row-major domain. Discard out-of-bounds lanes.
   - Nearby large emissive triangles may split their guided contribution into receiver-local direct emission and smooth cascade illumination, with a world-space fade by area, perpendicular distance and projected angle. The projected-angle integral of the emitter's centroid radiance is an unoccluded control variate. The same visibility rays subtract blocked proxy contributions and add visible texture/material residuals. Primary and guided proposal weights remain complementary. Local residuals stay signed through scratch and are combined only at the final receiver; the cascade history contains only the remaining spatial contribution. The ray wavefront reserves one extra record per active pixel and the packed receiver buffer has a second word per pixel. No extra visibility rays or temporal history are added.
   - Skips sky/invalid pixels (`depth >= 1.0` or invalid normal).
   - Reconstruct the visible position with `visibility_reconstruct_corrected_position` using the signed triangle residual from `motion.z`. For jittered views, use the same physical receiver position in primary tracing, allocation, deposit, debug and atlas lookup. Project onto the reliable geometric receiver plane only; unreliable reconstruction keeps the raster position. Bound the displacement to one cell. Keep the original raster position for receiver derivatives.
   - `src_select_lod` uses Chebyshev distance as a baseline. Shells end at `6 m * (internal_height / 1080) * 2^lod`. For perspective receivers with signed plane keys, also target 32 pixels per C0 cell at the shell edge. Use physical radial distance, not camera-space axial depth, in pixel span and incidence so rotation alone cannot reseed a shell. Multiply the conservative pixel span by `sqrt(32 / incidence)` and divide by base spacing. Clamp this ratio between the distance ratio and 2.5 times that ratio to limit detail loss at grazing angles. Scale the collection guard by the radial footprint slope along both plane tangents before applying the guard cap. Allocation, deposit, resolve and debug must use the same G-buffer normal. Keep the LOD0 linear last-10% blend. From LOD1, use a smoothstep over the last 20%, stopping at LOD15. The guarded collection starts at the corresponding blend start.
   - Allocate primary C0 probes before all additional next-shell probes, so overlap cannot consume their capacity. Record immutable primary/guarded observation counts separately in two 1 MiB scratch ranges. A subsequent per-probe dispatch collects all primary observations into the adjacent shell if the frozen primary count is at most half the fixed capacity; otherwise it requests only the guarded observations, prioritizing probes supported by at least four observations in the first expansion dispatch and smaller requests in the second. Each primary requests at most one secondary key. The second dispatch is a no-op when broad support fits. The deposit pass uses the same frozen broad-shell decision; the guarded overlap can still exhaust remaining capacity, but never displaces an already allocated primary. Primary rays and history are unchanged. Shading and debug share the same shell-specific blend.
   - Algorithm 1 centers probes on half-integer grid points. Only cells containing a visible sample are requested. For keyed axis-aligned planes, derive the normal-axis cell from the signed plane layer and center its interpolation coordinate. This keeps depth roundoff from splitting a plane at a cell boundary. Rays start on the surface, not at the cell center.
   - Insert `floor(position / ds0)` with `src_leaf_key`; defer guarded and optional next-shell allocation to the second pass. Axis-aligned receivers partition all cascades by signed axis so coarser radiance does not cross wall or ceiling faces. Derive the axis and projected footprint from a reliable depth-reconstructed geometric plane when a shading normal map would otherwise split that plane into separate sparse probes. Use the same address normal in allocation, deposition, debug and resolve; keep the original shading normal for the irradiance atlas lobe. Bits 0–3 hold camera LOD, bits 4–6 encode axis and sign, and bits 7–31 store the plane coordinate rounded to base spacing (0.075 m). Preserve the full key through allocation, deposit, replay, merge and debug lookup. Other receivers retain the plain LOD. Count each primary ray at both hash slots in the overlap so parent allocation sees the same support as deposit. Using slots avoids reading a dense index before the winning invocation publishes it.
   - `ray_indices` first stores the C0 slot and later the actual R2 index, indexed by global pixel (not sorted ray index).
2. **`rtgi_src_init_parent_0..2` (`src_init_parent.wgsl`, indirect via `THREAD_DISPATCH_OFFSET`):**
   - Insert `grid >> 1` with the identical key. To bound plane-specific probe demand, axis-aligned children need 4, 16 or 64 primary rays to request C1, C2 or C3 respectively. Each child adds its observation count to its parent. After propagating the count, reuse each C0 count as the R2 origin: hash its grid and full key, then subtract the lattice index of the unjittered projected center. Keyed planar leaves in LOD 0–2 share the original 1.2 m world phase; LOD 3–5 share a 2.4 m world phase and its projected center on the actual plane. This keeps the near sampling unchanged and aligns mid-distance collection across LOD 4/5 rather than reseeding each 1.2 m child when it coarsens. Generic leaves use a contiguous R2 ticket range seeded by their world key; distant LOD8+ leaves use a nested angular ticket pattern instead of the sparse projected lattice. A contiguous 16/64/256/1024-ticket range covers all canonical undirected strata in C0/C1/C2/C3, respectively; the now-unused first half of the overlap-count scratch is reused for these tickets after expansion. Their emitter and analytic-light indices still use the original projected lattice, and primary-capacity overflow falls back to that lattice. Trace and deposit use the same LOD and frozen capacity decision for the direction mode, including missing-slot fallback. Near/mid planar rays retain their existing direction lattice. Larger keyed leaves keep their local phase. Deposit and replay can still use a matching parent allocated by a sibling.

---

### Stage 2: Full-Rate Wavefront Ray Tracing & Shading
Selected pixels are processed in batches of up to 262,144 triples of 32-byte records (24 MiB maximum). The first `batch.size` records hold primary hits. The next `batch.size` hold receiver origins, packed normals and primary directions, then visible emitter samples.

`prepare_emissive_light_instances` must cover allocated ECS rows. The TLAS build's `prim_count` counts dense transform slots, but leaf references can point beyond that count when chunks are sparse.

`rtgi_emissive_bin` runs once per frame. The compact light record adds the entity and three vertex indices (16 extra bytes per light). Up to 65,536 records compete by luminance × area in twelve slots per hashed cell. Each of 4,096 buckets uses two eight-word records: twelve ranked triangle slots, one nonzero cell-identity tag, and one conservative maximum emitter bounding radius (positive float bits), and two unused words. Mix the signed grid coordinates independently and salt by grid, then claim the tagged bucket with weak CAS and bounded linear probing (eight buckets). Never advance past a spurious empty-bucket CAS failure. Read the same probe chain to the matching key or first empty bucket; unrelated cells cannot compete for the same twelve slots merely because their bucket indices collide. Stop at the first empty triangle slot, since ranked insertion fills a contiguous prefix. The fixed per-cell capacity and bounded-probe overflow remain deliberate limits. Triangles below 3 m² use 6 m cells; larger triangles use 32 m cells. Both grids share the last 8,192 records of `rtgi_ray_work` (256 KiB, cleared before binning). The two preceding records (64 bytes, cleared together with the buckets) hold per-grid occupied cell bounds. Bin with `atomicMax` on sign-biased coordinates and their complements for maxima and minima respectively. An untouched grid decodes to inverted bounds. Clip the 27-cell search to these bounds but keep the original cell ordering and unclipped RNG indices. Also verify the grid and exact centroid cell on lookup so a tag alias cannot contribute an unrelated triangle. Atomic insertion carries the weaker key forward; the key packs eight bits of log power, eight triangle hash bits and the 16-bit compact index. Keep the reserved bucket record count in `surface_cache.js` and `rtgi_emissive_common.wgsl` synchronized. A further 4,096 records (128 KiB) hold conservative hashed X-row occupancy masks. Binning ORs each centroid cell bit into its signed 32-cell X block, keyed by Y, Z and grid width before bucket admission. Hash collisions only set extra bits. The proposal visits set X bits in ascending order within the original clipped bounds, preserving the exact candidate order, RNG lane and MIS density. The row masks do not replace the exact cell-tag/bucket lookup. Clear the row masks with the bounds and buckets every frame. The maximum radius per bucket allows conservative centroid-support, receiver-hemisphere and near-emitter bounds before scanning individual candidates; no surviving proposal order or PDF changes.

After tracing, `rtgi_emissive_prepare` evaluates the surrounding 3×3×3 cells per grid using projected area, luminance and receiver cosine for primary pixel rays. For surface-cache rays, visit a 7×7×7 fine-grid neighborhood with 18 m support (the 32 m large-emitter grid remains 3×3×3). The wider cache proposal reduces rare distant full-weight primary emissive hits before they can contaminate multi-bounce irradiance. Use the same support width for the light-selection weight, primary-hit MIS fade and guided contribution; keep the original 54 RNG lanes and assign new outer cells separate lanes. Skip a cache cell only if its entire centroid AABB lies behind the receiver hemisphere. No additional ray budget or denoising; the occupancy index costs 128 KiB. Track two half-period-offset reservoir draws and the primary hit, even when they differ. For uniform-area samples, the solid-angle density is `p = (weight / total) × distance² / (area × light cosine)`. For eligible near spherical-triangle samples it is `p = (weight / total) / solid_angle`; use exactly the same conditional density for the primary hit and the guided sample. Primary hits outside the candidate set have `p = 0`. Choose `N = 1` or `2` from total estimated irradiance and receiver support; cache rays use one. With `q = N×p` and `D = q² + h²`, multiply primary emission by `h²/D` and each visible guided sample by `(receiver cosine/π) × q/D`. Evaluate `h` for the respective direction: `1/(2π)` for pixels, `receiver cosine/π` for the cache. Sky and reflected light retain full weight.

Search each grid separately. Each grid covers a box of one cell width per axis (6 m for small triangles, 32 m for large ones). Reject back-facing triangles. For pixel rays, reject a below-horizon centroid only when the entire bounding sphere is below the horizon. Near triangles and triangles straddling the receiver horizon use their actual spherical polygon clipped to the outward hemisphere: integrate its cosine via the signed spherical edge arcs. This retains emitters with a visible portion even when their centroid is below the horizon. The cache keeps the original centroid proxy. Use one shared candidate total for both ranges; each triangle belongs to exactly one grid. Fade proposal support `s` smoothly from 1 to 0 between 90% and 100% of one cell width, using the maximum absolute component of the centroid offset. This covers diagonal candidates without visiting more cells. Include `s` in candidate selection, then multiply the guided contribution by `s` and use `1 − s + s × h²/D` for primary emission. This complementary transfer matters even for a single candidate whose selection probability stays at 1 until it disappears. The grid bounds proposal work, not illumination.

Within four triangle bounding radii, pixel rays use four strata in the uniform solid-angle spherical-triangle domain ([Arvo sampling](https://www.pbr-book.org/4ed/Shapes/Triangle_Meshes)); very small, nearly full-hemisphere or degenerate spherical triangles and cache rays retain four equal-area subtriangles. Select one point proportional to its guided weight. Trace only its visibility and use the mean of all four weights, including zeroes. This reduces near-field noise without increasing the shadow-ray count. These are candidates for one proposal, so they do not multiply `N`.

Cache mode uses two work records per lane; pixel mode reserves a third for the receiver-local projected-light correction. The second record's `b` holds the oct-encoded ray direction, analytic light scale, trace queue index and sampling sequence. Preparation replaces these with packed unorm16 barycentrics, the same scale, summed emitter weight and primary emission weight. Keep the primary hit's barycentrics full precision for cache geometry.

Test visibility separately for each area sample. Resample one visible point proportional to its contribution and multiply its textured `albedo * emission` by the summed weights. Write guided diffuse to the same pixel in `frame.history` (scratch until final shading; previous alpha is spatial support, not a frame count), average it (including misses) in one extra C0 slot per probe (1 MiB), and add it after directional integration.

Deferred TAA reads the previous jittered lighting input. Stationary views pair opposite jitter phases when their depth ranges overlap, then run the edge filter on the paired signal so both phases use the same edge direction and HDR highlights retain their unfiltered coverage. Moving silhouettes use foreground motion, validate reprojected depth and normals, and favor current coverage over FXAA, sharpening and stale history at high-contrast HDR edges.

RTGI trace (including hybrid reflections) and emissive visibility use `BVH_SMALL_GROUP` (64 lanes, 6 KiB BLAS stack). Keep `TRACE_WORKGROUP_SIZE` in `surface_cache.js` synchronized; shading and feedback still use 128 lanes.

Both prepare passes count-sort 1,024 samples at a time into 64 octahedral bins, followed by inactive lanes. Complete 32-row pixel bands are transposed for spatial locality; partial bands and cache slots stay linear before sorting. Only traversal order changes. The queue aliases word 6 in the second record, so `RTGITraceWork` uses scalar fields there: different workgroups can write the receiver and its queue word. Never overwrite the whole second record during preparation or tracing. All downstream passes use original sample order.

1. **`rtgi_pixels_*_prepare` (`surface_cache_prepare.wgsl`) and `rtgi_pixels_*_trace` (`rtgi_trace.wgsl`, `cache_mode = 0`):**
   - Reconstruct the geometric receiver normal from corrected depth neighbors, using the shading normal at depth breaks. Deposit repeats this for direction replay.
   - `src_ray_sequence` adds the original pixel's lattice index (`x + 34364*y`, modulo 2^32) to the leaf origin. Columns are consecutive, and the row stride separates neighboring R2 points. Integer translations of both the leaf and the receiver cancel. GPU scheduling cannot permute which point sees which primary direction or light proposal. Missing slots use a pixel hash. `src_primary_direction` decodes a canonical antipodal line from half the equal-area azimuth, and flips into the outward hemisphere. This preserves the uniform hemisphere PDF while avoiding duplicate antipodal directions in the low-discrepancy sequence. The overlap shell receives the same traced sample but never shares probe storage. The engine retains guided MIS, with raw observations pooled before merging.
   - Traces `trace_ray_closest` through TLAS/BLAS from the corrected raster sample. Only move the origin to the unjittered pixel center when a reliable geometric plane is available, never across a depth discontinuity. For simplified opaque clusters, negative G-buffer albedo alpha stores the incoming DAG error in world units. Primary and hybrid reflection origins add that distance along the normal to avoid hitting the finer BLAS from inside; probe placement and cache update origins are unchanged. The normal offset covers the half-float residual's rounding error plus `RTGI_RAY_BIAS`, with a world-coordinate precision floor shared by primary, cache and shadow rays.
   - On miss: stores `MAX_HIT_DISTANCE` (`65504.0`) so sky misses always traverse past $t_2$ into $C_3$ at every LOD `0..15`.
   - On backface (`tri_indices.w == 0`): tags `RTGI_BACKFACE` (acts as an opaque black blocker at `hit.t_hit`, never leaks sky).
    - On front-face hit, rotate `K = min(4, count)` evenly spaced analytic candidates by a uniform start. Resample by luminance × intensity × attenuation × cosine and trace one shadow ray from the offset position. The winner's scale is `(count/K) × total_weight/winner_weight`. Without analytic lights, forward the hit directly to shading with an invalid light index.
2. **`rtgi_pixels_*_shade` (`rtgi_shade.wgsl`, `cache_mode = 0`):**
   - On miss: pixel and cache rays apply `SKY_DIFFUSE_INTENSITY` from `sky_common.wgsl` once, never on cache lookup or reflection misses. This artistic gain (default 1.5, neutral 1.0) is separate from $E / \pi$ normalization. The path tracer carries the last BSDF's per-channel diffuse gain in `hit_attr0.xyz` until a surface hit replaces it, so only the diffuse part of an escaping ray receives the boost. The analytic sky returns linear radiance, scaled by sunlight intensity. Only camera rays see the solar disk; secondary rays sample atmospheric scattering without duplicating the directional light.
    - On front-face hit (`rtgi_shade_hit`): interpolates hit position, normal, UV; samples bindless albedo, metallic, emission and roughness for metallic hits; evaluates direct lighting for the visible light (`* light_weight / PI`); queries `surface_cache_lookup` for **bounce 2+** irradiance; computes `albedo * emission + reflectance * incident`. Both ray modes carry hit distance in `b.w` until shading. For sub-cell rays, fade both radiance and interpolation weight over half a cell beyond the ray length (maximum-axis separation). Skip unsupported anchors. Weight alone cancels for a lone tap; sample count still affects only confidence. Relax this gate over the second half of the cell. At one cell width and beyond use full support.
   - Temporarily writes `vec4(radiance.rgb, distance_rank)` to `frame.output` (`rtgi_src_raw`) — or rank -1 for inactive pixels. The rank counts strict full-precision dyadic cutoffs below the hit distance and fits exactly in half-float; the original distance remains in ray work. Sky misses retain the terminal rank — and stores hit `(position, normal, radiance)` back into `ray_work`.
3. **`rtgi_pixels_*_feedback` (`surface_cache_feedback.wgsl`, `cache_mode = 0`):**
   - Allocates or refreshes a persistent 64-byte cell in `surface_cache_cells` (`262,144` cells, 12 triangular probe offsets, lock-bit CAS) for front-face hits. Also observe one rasterized receiver per 2×2 tile, covering all phases in four frames so surfaces facing open sky retain leases. Only skip hit feedback when all contributing levels have already been refreshed.
   - The low three bits of `key.w` encode the signed normal axis; upper bits hold the cell level (0–6). Width starts at 0.09375 m, doubles at Chebyshev radii 6, 12, …, 192 m, and caps at 6 m. Allocate both levels over the outer quarter of each shell. Blend by distance and valid confidence, using the sign of lookup alpha for lease status. Blocker updates and backface retention use the queued source's stored level even after a camera move.

---

### Stage 3: Recurrent Surface Cache Update (Multi-Bounce GI)
Immediately after the pixel batches, `SurfaceRadianceCache.add_passes` runs one `SurfaceCacheTraceBatch` with `cache_mode = 1`.

- Updates `1/4` of the 262,144 cells per frame (`UPDATE_SLICES = 4`, interleaved by `params.frame % 4`).
- **6 passes:**
   1. `surface_cache_schedule` clears two queue counts and compacts all live cold cells (including RC-seeded cells that have not traced a ray), overdue cells that missed two slice cycles, and the regular slice of mature cells into separate prefixes in the now-unused C0 scratch. Consume cold entries first, then mature entries, up to the existing 65,536-ray limit. A cell allocated by cache feedback becomes eligible on the next frame. No persistent storage is added. `surface_cache_prepare` stages the selected indices, masking locks and sorting rays; shading and feedback consume the identical immutable queue. Spread inactive lanes across 16 bins after the 64 live direction bins.
  2. `surface_cache_update_trace` (`rtgi_trace.wgsl`, `cache_mode = 1`): traces 1 cosine-weighted hemisphere ray from a digitally shifted Sobol sequence + 1 normal-biased shadow ray per live cell. A third digital dimension selects lights. Every aligned 16-visit block covers all 16 strata per dimension and all 4x4 strata for each pair. Seed by the cell checksum and slot; increment the visit ordinal only on an actual observation, including when cold work preempts a scheduled mature visit.
   3. `surface_cache_update_emissive_prepare` samples one visible-emitter proposal with cosine-hemisphere MIS.
   4. `surface_cache_update_shade` (`rtgi_shade.wgsl`, `cache_mode = 1`): shades the hit using direct light + `surface_cache_lookup` and adds the guided contribution to the source estimate, including on primary misses. Never writes to `diffuse_output`.
   5. `surface_cache_update_feedback` updates the source's running mean (effective history cap 16, radiance cap 64) and allocates front-face hits inheriting the source lease; off-screen chains expire after 48 frames. Byte 28 stores the RGBE endpoint; byte 60 packs effective count (5 bits), actual visit ordinal (19 bits) and last completed update frame modulo 256 (8 bits). The first sample is immediately readable, including measured black. Mature interpolation uses elapsed frames since actual completion, clamped to four, and the existing response `1 / clamp(count / 4, 1, 4)`; a preempted slice never restarts the interpolation. Feedback commits the old endpoint before the new mean. Count controls confidence, not energy. Empty cells are not valid lookup taps. At an overlapping shell boundary use the existing supported side at full confidence while requesting the absent one; if neither expected shell is populated, a compatible finer shell may supply a temporary sample. All plane, blocker, and short-ray support tests remain in force. Allocation retries a spurious CAS at the same slot, but never inserts through a competing claim.
   6. `surface_cache_publish` clears claim bits after all feedback. WGSL relaxed atomics cannot publish non-atomic geometry within a dispatch. Allocators drop requests at locked slots; separate read passes can safely use the completed payload.

After Stage 7's `rtgi_src_shade` (before optional screen resolve and hybrid reflections), `surface_cache_seed` initializes a visible young anchor once from the current RC irradiance, not accumulated screen history or cache fallback. Reproject the anchor and check the nearest pixel and up to three surrounding taps. Require atlas support ≥ 0.15, compatible normals, exact cache key, conservative anchor displacement, plane and blocker agreement, and no significant receiver-local emissive residual. Seed with a four-observation prior, retaining any of the first four measured cache samples; actual ray ordinal is unchanged. The seed and first ray publish their endpoint immediately. Debug and fallback use the same physical receiver address as allocation; post-update readers use the next shading frame. The mature cache retains its existing running mean and interpolation, not an additional screen denoiser.

---

### Stage 4: Ray Splitting / Deposition (`rtgi_src_deposit`)
`src_deposit.wgsl` runs on the current full-rate sample set (`8×8`), reading only the `(radiance.rgb, distance_rank)` entries written this frame in `frame.output`:

1. Skips pixels with `ray.w < 0.0`.
2. Reconstruct the stable position and replay `src_primary_direction` with the stored ray index. `src_encode_sphere` maps azimuth and height to a 2:1 equal-area grid (Algorithm 2 with Y up).
3. Quantizes primary and guided radiance with the same `clamp(rgb, 0, 2047) * SRC_RADIANCE_SCALE` (`1024.0`) to `vec3<u32>`. Keep both paths at half-float range until deposit.
4. Walks $C_0 \to C_1 \to C_2 \to C_3$ (for `lod.base`, and `lod.base + 1` if `lod.blend > 0`), using one C3 Morton index (`src_dir_index`) for both LODs. Shift it right by two bits per coarser angular step. Measured black still votes but skips zero RGB atomics:
   - If `hit_dist <= t_level`: atomically adds `q_rgb` to `(r, g, b)` and `+1` to `beta_count` (lower 16 bits = total count), then stops.
   - If `hit_dist > t_level`, first look up the parent (`grid >> 1`). Only if it exists, atomically add `0x00010001` to `beta_count` (`+1` pass-through in upper 16 bits, `+1` total in lower 16 bits) and continue. Otherwise the current bin owns the remaining interval: deposit the radiance and a hit vote here.
   - Reserve each directional slot with `atomicAdd` before writing RGB. If the previous sample count is at least `SRC_MAX_SLOT_SAMPLES` (`2048u`), undo the packed count and beta increment together. Pass-through rays still reach coarser cascades.

After reading the ray index, overwrite that same pixel's index with one RGBE word (`2 × cosine × primary + guided`, in E/π units). Explicitly zero inactive lanes. This keeps both deposit and replay within eight pass-local storage bindings.

### Stage 4a: Bounded world-space history (Section 5.2)

`set_accumulation("interval")` is the default. Replay up to three completed streams after probe allocation, before current deposit and the destructive merge. Each stream stores the old C0 key table (1 MiB) and three words per pixel: packed leaf/direction/terminal levels/overlap plus primary and guided RGBE. Zero primary word means absent, not measured black. A pixel index is only a stream address, never a reprojection target. Replay matches the original integer grid and LOD against today's hash table separately at every level; parent observations can survive a missing leaf. Once a probe matches, replay folds the remaining radiance into the last available interval just like live deposit; never vote for a missing continuation. Only originally sampled shells vote. Guided contributions stay in the extra C0 slot. Slot saturation remains bounded at 2,048 observations.

Read each stream before overwriting the oldest. Save the current key table after deposit; cache the deposit bind group by destination and replay bindings by stream. Resize, reset and raw debug views invalidate all ages. Memory is 36 bytes/pixel + 3 MiB, about 27 MiB above the old window at 1080p. The four-frame limit applies to SRC only, not secondary cache feedback. Like the paper this assumes semi-static lighting and geometry: changes can leave up to three old samples per ray stream. Use `set_accumulation("off")` to bypass replay or `set_accumulation("screen")` to compare against the old resolve. Never stack these modes.

### Backrooms and ShadowTestScene benchmarks

With cooked shaders and the local Vite example running, use `node_modules/.bin/electron tools/rtgi_benchmark.cjs 5173` (replace the port if needed). The default Backrooms run uses interval accumulation, disables the scripted fluorescent flicker with `backrooms_replay`, and moves ±1.2 m laterally. See `dist/rc/backrooms/results.json` for linear HDR statistics and mean GPU timestamp spans (`frame_ms` from first to last pass and `emissive_ms` summed over emissive preparation passes). Do not use wall time to infer GPU cost. Append `shadow` after the port for the three-mode comparison in `?scene=ShadowTestScene&shadow_replay` with fixed generation and emitter sway and ±8 m motion. At 640×360 each mode records 128 stationary frames, then 384 frames of lateral motion. Compare matching phases of seven repeats after one warm-up cycle. `dist/rc/shadow/results.json` reports the average per-pixel population standard deviation of linear `0.3R + 0.6G + 0.1B`. Rejected/persistent masks are pixels with exactly one/four screen estimates across all repeats; rejection is a proxy, not a visibility oracle.

For lighting ablations set `SRC_LIGHTING_VIEW` in `src_common.wgsl`, rebuild with `node tools/shader_preprocessor.js`, and restart the benchmark. Modes: 0 production, 1 single bounce without guidance (restores primary emission weight), 2 guided MIS term alone, 3 single bounce with MIS, 4 single bounce without emission, 5 per-pixel primary reference without SRC integration, 6 residual MIS-weighted primary emission alone, 7 combined primary and guided emission alone. Average 5 over stationary samples for a noisy Monte Carlo reference, not ground truth. Restore 0 after testing.

---

### Inspecting construction before merge

In an RTGI scene, use the `GI_Diffuse` view and call `renderer.render_strategy.gi.set_cascade_debug("coverage", 1)` for C1. Levels are 0..3. Pass `true` as the third argument to show only the next shell within the overlap. Call `set_cascade_debug()` to restore normal rendering. This diagnostic replaces merge, resolve and history storage, not the ray trace. It reads the chosen raw slots before C1–C3 are overwritten, scanning up to 2,048 bins per pixel. Do not profile normal rendering with it on.

- `radiance`: sum of unmerged RGB divided by total votes across bins, excluding guided emission.
- `transmittance`: pass votes divided by total votes. C3 is terminal.
- `samples`: `min(log2(1 + votes) / 12, 1)`.
- `occupancy`: fraction of full-sphere bins with at least one vote, including opaque black. A fully observed axis-aligned hemisphere fills half the sphere.
- `cones`: fraction of Morton quartets with at least one observed bin before merge. This predicts support after a 4:1 reduction, not actual merged radiance. C0 shows hypothetical quartets only.
- `coverage`: fraction of allocated parent gather taps (8 at every level); C3 has no parent (blue). A planar surface normally fills only one normal slice, so 4/8 can be full planar support. Missing probes are magenta; allocated probes with no votes are cyan in the first three views.

Construction experiments in `src_common.wgsl` require rerunning `node tools/shader_preprocessor.js` and reloading:

- `SRC_FORCE_LOD = 0..15` isolates one shell. Default `-1` uses distance.
- `SRC_UNIT_RADIANCE = true` replaces primary deposits with white at real hit distances, suppresses guided deposits and displays half the reconstructed irradiance without history or repair. Expect uniform mid-gray with missing support in magenta. Default `false`.

### Stage 5: Coarse-to-Fine Cascade Merging (`rtgi_src_merge_3`, `2`, `1`)
`src_merge.wgsl` runs for `level = 3`, then `2`, then `1`, dispatched indirectly with **1 workgroup of 64 threads per allocated probe** (`PROBE_DISPATCH_OFFSET`):

1. **Parent lookup:** Eight trilinear taps at all levels except terminal C3; only probes in the same LOD participate.
2. **Interval merge:** `src_merge_interval` returns local radiance plus measured transmittance times the normalized upper gather. Ignore zero-count bins even if the parent has light (Section 5). If a transmitted interval has no supported continuation, preserve its measured opaque fraction (including black) and premultiplied radiance rather than discard the entire bin. C3 is terminal.
3. **4:1 Morton collapse:** Each four consecutive equal-area bins form one parent cone. Store the sum of valid radiance numerators and validity weights divided by four. Alpha preserves angular coverage through the spatial gather rather than claiming full confidence from a single observed child; measured black still contributes its weight. All upper cascades reduce in place behind the read cursor after a storage barrier.

---

### Stage 6: Base Cascade Merge, Same-Plane Reconstruction & Atlas Baking (`rtgi_src_merge_c0`, `rtgi_src_resolve_c0_atlas`)
Both passes run indirectly with **1 workgroup of 64 threads per $C_0$ probe**:

1. Lanes 0–31 merge observed directions using each bin’s own continuation count. When a partly opaque cone lacks an upper continuation, retain the measured opaque fraction and its premultiplied radiance. In-place C0 slots are now float numerators/support; the guided slots are untouched. Deposition/replay and raw cascade debug must already have finished.
2. In the next pass, a signed plane probe may gather the same angular cone from its adjacent coarser camera shell, only at its exact layer. Use trilinear tangent support, preserving fully measured fine directions (including black). Fill only unresolved mass, weighted by the coarser measured coverage and a bounded 0.8 confidence. Missing evidence is not opaque black. Generic probes do not borrow across layers.
3. Lanes 0–35 integrate valid equal-area directions with normalized cosine weights for each octahedral atlas normal. Store the cosine-weighted sum plus guided irradiance times the observed cosine weight in RGB and the observed weight in alpha. Scale both by 1/8 (32 equal-area bins over the sphere). This defers normalization until after atlas interpolation; repeated votes in one direction do not increase its weight.
4. **Octahedral border padding (all 64 lanes):** copies the $6\times 6$ interior into an $8\times 8$ tile with mirrored edge borders (`5 - s` on the same edge) and diagonally opposite corner wrapping, then writes to `(probe_idx % 256, probe_idx / 256)` in `irradiance_atlas`.

---

### Stage 7: Final Full-Resolution Diffuse GI Shading (`rtgi_src_shade`)
`src_shade.wgsl` runs at full resolution (`8×8`) and writes `frame.history` (`rtgi_indirect_diffuse`) with current irradiance and spatial support by default:

1. Encodes the pixel's **shading normal** (including normal maps) into `oct_local = 1.0 + encode_octahedral_normalized(normal) * 6.0`.
2. Samples `src_sample_lod` at `lod.base` (and blends with `lod.base + 1` when `lod.blend > 0`):
   - For signed plane keys gather nine quadratic B-spline taps along the two tangent axes, without crossing layers. Otherwise gather eight trilinear neighbors. Use bilinear atlas filtering; normalize by interpolated cosine support. Weight the shell blend by each estimate’s cosine support so sparse probes do not receive full weight.
3. For missing estimates, gather compatible pixel samples from three columns across five rows. At discontinuities with support below 0.15 retain the confidence- and brightness-gated surface cache fallback. On planar receivers the fallback fades out at 1/16 cosine support. Even at very low support, a valid dark estimate rejects much brighter cache samples to prevent light leaking across contacts. Missing estimates still accept a reliable cache sample.

Only in the legacy `screen` control, `rtgi_src_resolve` (`src_resolve.wgsl`) operates on the raw image, not on a prior filtered output:

- Reproject three individual ages through four bilinear taps with depth, plane, position and normal rejection. Each age needs at least 12.5% surviving bilinear weight so thin silhouettes can keep geometry-validated taps. Missing samples are zero words; measured black has a nonzero RGBE exponent. Average valid estimates including today’s atlas result, limiting a single extreme peak to 1.5 times the runner-up plus 0.015 when at least three estimates survive. Scale the entire RGB triple to preserve hue.
- Store only the current cascade estimate and the first two reprojected ages. Never feed the temporal mean back. Two alternating three-word buffers cost 24 bytes per pixel, replacing the sparse edge records. Reset both on resize or history invalidation. Use the read buffer name as the resolve bind-group cache key: a pass-name-only key freezes the first read/write pair. The resolved `frame.history` texture (`rtgi_indirect_diffuse`) stores irradiance and count (0–4); emissive preparation checks its alpha before the next resolve. No history copy is needed. The multi-bounce surface cache is independent.

Downstream in `deferred_lighting.wgsl`, `GI_INCLUDES_AO` is set when RTGI is active: `calculate_indirect_brdf` multiplies `albedo * irradiance` by material micro-AO (`tex_smra.a`) rather than screen-space `ao` (avoiding double-darkening crevices already occluded by $C_0$), while keeping full `ao` for specular occlusion.

---

### Reflection reuse after Stage 7

When reflections are enabled, `ReflectionBatch` reuses `rtgi_ray_work` only after `rtgi_src_shade` consumes the receiver samples. The half-resolution reflection grid fits within the full-resolution allocation. For each bounded batch, `ssr.wgsl` marks both the trace index and the shade record inactive before any early return. Only eligible screen-space misses enqueue their GGX direction; diffuse hemisphere samples cannot substitute for that direction. The SSR prepare pass now compacts eligible misses with subgroup ranks and one global reservation per active workgroup into the third wavefront segment. Each record keeps its original pixel index; the compact counter supplies the indirect 64-lane trace dispatch and guards its padded final group. The reflection trace variant never interprets stale diffuse direction/LOD metadata. Shading still consumes original pixel order. Empty queues dispatch zero BVH work. `RayTraceBatch` runs the same BVH traversal and material/light shading as RTGI, without emissive guiding or feedback. The surface cache is read-only. In `ssr_raycast`, positive alpha identifies SSR UV (unused blue channel), zero is unsupported, and negative alpha identifies traced radiance. Magnitude is ray travel distance, with 65504 standing in for sky. On BVH misses, write skybox or analytic sky radiance along the traced direction with negative alpha and no additional gain. Preserve existing texels for inactive lanes and backfaces. Other GI strategies retain SSR alone.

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
   │         Clears hashmaps and ray-range state; resets indirect counters & stage params
   │
   ├─► [1] src_init_c0 ─► src_expand_c0 ─► src_init_parent (0→1→2)
   │         Allocates sparse 4-level LOD probe hashmaps + indirect dispatch counters
   │
   ├─► [2] Bin emitters, then pixel batches (262k pairs/batch, full-rate, cache_mode=0):
   │         rtgi_pixels_*_prepare (world-seeded R2 direction + sort) ─► rtgi_trace (BVH + shadow)
   │         rtgi_pixels_*_emissive_prepare (candidate MIS + visibility)
   │           └─► rtgi_shade (direct + surface_cache_lookup ─► temp frame.output = (rgb, distance_rank))
   │                 └─► surface_cache_feedback (allocates/refreshes hit cells in 262k cache)
   │
   ├─► [3] Surface Cache Update (cold first, at most 1/4 of 262k cells/frame, cache_mode=1):
   │         surface_cache_schedule ─► surface_cache_prepare ─► rtgi_trace ─► emissive_prepare ─► rtgi_shade ─► surface_cache_feedback ─► surface_cache_publish
   │
   ├─► [4] src_clear_active_0..3 ─► src_replay (interval only, up to 3 ages) ─► src_deposit
   │         Reads temp frame.output, splits each ray across C0..C3 by distance rank (capped atomics)
   │
   ├─► [5] src_merge (C3 → C2 → C1, indirect 1 wg/probe)
   │         Weighted upper merge (J + beta * I_upper) + in-place 4:1 Morton angular collapse
   │
   ├─► [6] src_merge_c0 ─► src_resolve_c0_atlas (indirect 1 wg/probe)
   │         Merges C0 + C1, convolves 32 dirs → 6×6 oct + 8×8 padded tile
   │
   └─► [7] src_shade
             Atlas gather + LOD blend ─► rtgi_indirect_diffuse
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
1. **`frame.output` (`rtgi_src_raw`) lifecycle:** Written by `rtgi_pixels_*_shade` as `(radiance.rgb, distance_rank)`, read by `rtgi_src_deposit`, then only in screen mode overwritten by `rtgi_src_shade` with `(irradiance.rgb, support)` for `rtgi_src_resolve`. `surface_cache_update_shade` (`cache_mode == 1`) **must never** write to `diffuse_output`.
2. **No atlas clear required:** `irradiance_atlas` is not cleared because `hashmaps` is cleared every frame and `src_resolve_c0_atlas` writes all 64 texels of every allocated $C_0$ probe. Never index `irradiance_atlas` without a valid lookup in the current frame's `hashmaps`.
3. **Upper binding on C3:** C3 reduces in place. Bind C0 as the unused read-only upper resource so the writable C3 binding never aliases it. Read reduced probes with their original per-probe strides.
4. **Hashmap overflow safety:** When a reservation exceeds the capacity, `hashmaps[slot].probe_index` must stay `0u` and indirect dispatch counters must not advance. `probe_count` is bounded published occupancy; C0 word 7 records unique requested reservations and upper word 2 records demand, word 3 rejected publication. All consumers clamp `min(counter.probe_count, src_max_probes(level))` and require a published index within that level’s physical capacity. Temporary priority reservation markers are not valid probe indices.

### 5.3 Spatial, Angular & Radiometric Contracts
1. **Cross-pass determinism:** Allocation and deposit agree on position, grid and shell. Prepare and deposit agree on the receiver normal and use the identical per-pixel R2 index.
2. **Unjittered NDC sign contract:** `src_unjittered_position` assumes right-handed perspective projection (`P[2][3] == -1`) matching `apply_projection_jitter` in `engine/src/core/shared_data.js` (`jitter_ndc = -vec2(P[2][0], P[2][1])`).
3. **Morton ordering & in-place 4:1 collapse:** `src_dir_index`, `src_c0_uv`, `src_merge.wgsl`, and `src_merge_c0.wgsl` depend on 2D Morton bin ordering so `[4k..4k+3]` at level $L+1$ map to bin `k` at level $L$ and can be collapsed in-place behind the read cursor.
4. **Sky miss distance:** Primary ray misses must record `MAX_HIT_DISTANCE` (`65504.0`) so sky radiance passes through $C_0..C_2$ into $C_3$ across all LODs `0..15` ($t_2(\text{LOD } 15) = 62,914.56 < 65,504.0$).
5. **Fixed-point atomic headroom:** `2047` is the largest half-float below `2048`. At scale `1024` and `2048` accepted samples, the maximum RGB sum is `4,292,870,144 < 2^32`. A separate load followed by an increment can race and exceed that limit. Guided slots use the previous atomic count too, with the denominator capped at merge.
6. **Octahedral UV & border alignment:** Interior $6\times 6$ texels occupy `1..6` in each $8\times 8$ tile (centers `1.5..6.5`); `src_shade.wgsl` samples `1.0 + oct(normal) * 6.0`. Edge borders mirror on the same edge (`5 - s`), and corners wrap to the diagonally opposite interior corner.
7. **Radiometric units ($E / \pi$):** Both `SurfaceRadianceCache` and `irradiance_atlas` store **irradiance divided by $\pi$** ($E / \pi$). `rtgi_shade_hit` uses `src_indirect_weight` for secondary hits. The `gi_diffuse` view shows incident lighting. Deferred shading applies the receiver diffuse and compensated broad reflection once, fading the latter in over roughness 0.5–0.7 as SSR cuts out.
8. **Lock-free Surface Cache safety:** `surface_cache_prepare` only queues live cells; `surface_cache_allocate_level` only evicts expired cells (`!live`), requires matching keys, normal dot ≥ 0.95, gaps ≤ min(1% of cell width, 7.5 mm) on both planes and blocker compatibility for refresh and lookup (continue probing past incompatible surfaces), and only atomically updates `lease` on live cells. Secondary rays inherit their source cell's `lease` (strictly in `[1, 0x7fffffff]`).
9. **Local blockers:** Byte offset 12 stores one transverse front- or backface hit within a cell width (oct normal XY, plane gap in cell widths, remaining visits; one byte each). Orient backfaces toward the anchor and keep them opaque black; they never allocate cells. The source lane updates this word atomically because other feedback lanes may read it. Prefer the nearest plane and expire it after 16 visits without renewal. Lookup and refresh reject points across that plane or with one gap below 15% and the other above 40% of cell width. This approximates visibility only for sampled blockers.

---

## 6. Agent Verification Checklist

After changing the [RTGI implementation](rtgi.md):
1. Run `npm run format:wgsl -- <changed-gi-wgsl-files>` on modified GI WGSL files.
2. Run `node tools/shader_preprocessor.js` to verify all shader variants preprocess and reflect cleanly.
3. Run `node --test tools/tests/renderer_bindings.test.js` (and `npm run test:smoke`) to verify struct layouts, bindings, and slice/lease logic.
4. Inspect the debug views when testing visually:
   - `rtgi_probes` (`renderer.debug.draw`) projects active probe centers over the scene. Select cascade C0-C3 with `renderer.debug.texture_level` (0-3), independently of `renderer.debug.rtgi_lod` (-1 for all camera LODs, 0-15 to isolate one). The center shows compressed sample-weighted mean RGB across directions; the rim runs cyan to amber with log sample count, magenta for no deposits. These are current-frame deposits before history and cascade merge. Markers show through geometry; nearest marker wins overlaps.
   - `gi_diffuse` — verify cascade continuity, LOD transitions (6 m / 12 m shells at 1080p), close-up wall stability, and contact occlusion.
   - `gi_surface_cache` — verify multi-bounce cache allocation, plane-gap behavior, and lease expiration.

Optional native GPU audit: `electron tools/tests/rtgi_frame_compaction_audit.cjs` runs the reflection queue, emissive gate, and meshlet append kernels against deterministic masks and material scalars, including empty and full-capacity queues.
