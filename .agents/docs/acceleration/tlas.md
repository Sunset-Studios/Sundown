# GPU TLAS construction and refitting

The TLAS is rebuilt by H-PLOC when topology changes. Small hierarchies use the
original direct build path. Large hierarchies (32,768 or more dense transform
slots) can retain topology or refit it using the current GPU bounds.

## Scheduling and correctness

- `BVHProcessor.build()` queues transform-dependent bounds processing first. It
  uses the ordinary build when the active dense slot count is small. The large
  path calls `TLASRefit.begin()`, queues the same Morton, OneSweep, and H-PLOC
  build passes, then schedules the topology setup and depth-refit passes.
- `tlas_reuse_check.wgsl` checks each current leaf against the previous
  hierarchy's actual child linkage and recorded mesh/row pair, including
  `EF_IGNORE_TLAS`. It does not infer motion from CPU dirty flags: it sees the
  current GPU AABB and GPU `EF_MOVED` after the transform passes. An unchanged
  or contained leaf can reuse conservative bounds. Changed valid geometry
  refits; admission/identity changes, large displacement, and periodic moving
  frames rebuild. CPU bounds uploads and changed GPU buffer identities also
  invalidate the previous topology.
- `tlas_reuse.wgsl` writes disjoint indirect dispatches for the full build or
  refit. A rebuild reserves the complete dense leaf slot domain before
  allocating internal nodes, so updating sparse/inactive slots cannot overwrite
  retained internal nodes. Empty and singleton builds publish their actual root.
- After a rebuild, `tlas_reuse_parents.wgsl` records actual child-to-parent links
  in the former H-PLOC scratch buffer, not radix-range parent links.
  `tlas_refit_levels.wgsl` classifies internal nodes by depth, scans their counts,
  and packs node indices in the existing Morton scratch buffer. The index-pair
  scratch holds leaf identities and internal scheduling records. An incomplete
  or over-depth schedule cannot be refitted.
- `tlas_refit.wgsl` processes the packed nodes deepest-to-root. Each pass
  reads the previous pass's exact current child unions and writes both parent
  extents. No cross-workgroup spin waiting or relaxed-atomic publish protocol is
  used. Child payloads and ray/triangle work are unchanged. The TLAS traversal
  stack and maximum refit depth are 32; the BLAS stack remains unchanged.
- `ComputeTaskQueue` includes indirect dispatch arguments in graph inputs to
  order their producers before consumers. Refit uses existing builder scratch,
  a few small control buffers and uniforms, not a second hierarchy. Capacity
  reserves up to two nodes per dense slot for parent/depth metadata.

## Verification

From the repo root:

```sh
node tools/shader_preprocessor.js
./node_modules/.bin/electron tools/tests/tlas_refit_audit.cjs
npm run test:smoke
npm run test:example
shasum -a 256 -c .agents/docs/acceleration/tlas.sha256 --quiet
```

The native audit runs the cooked shaders with sparse, singleton, empty,
deep, and moving hierarchies. It compares exact child unions against a CPU
oracle and exercises same-count swaps, equal-bounds mesh substitutions,
ignore-flag changes, displacement, periodic rebuilds and invalidation.
For performance, compare capture-free GPU timestamps in RenderingScene while
its GPU ripple task is enabled, including occasional rebuild frames. Also
check live ray hits at the same geometry pose against a forced full rebuild,
and retain the existing Backrooms/Cornell, Shadow, and Sponza motion holdouts.
