# Sundown context index

Start with the matching overview. Stop when it answers the question. For deeper work, follow the relevant section or symbol rather than loading every guide or shader.

| Task | First read | Detail |
| --- | --- | --- |
| RTGI / SRCGI / Split Radiance Cascades, emissive sampling, multi-bounce surface cache, accumulation, SSR fallback, deferred lighting, `rtgi_stats` | [RTGI overview and implementation map](renderer/gi/rtgi.md) | [Dataflow](renderer/gi/srcgi.md#4-visual-dataflow), [invariants](renderer/gi/srcgi.md#5-non-negotiable-invariants), [verification](renderer/gi/srcgi.md#6-agent-verification-checklist) |
| PTGI / per-pixel path-traced GI, radiance-cache reuse, history and online reconstruction | [PTGI overview](renderer/gi/ptgi.md) | [Shared surface cache](renderer/gi/rtgi.md), [online reconstruction at 1 and ¼ spp](renderer/gi/ptgi_transformer.md) |
| TLAS / BVH construction, topology reuse, GPU refitting | [GPU TLAS construction and refitting](acceleration/tlas.md) | [Validation](acceleration/tlas.md#verification) |
| CPU/GPU ML tape, resident tensors, backpropagation, optimizer and MLScene | [ML backend](ml/gpu.md) | [Verification](ml/gpu.md#verification) |
| Diagnostics, smoke catalogs, Electron smoke lifecycle and reports | [Runtime smoke checks](tools/smoke.md) | [Repair workflow](../skills/smoke-repair/SKILL.md) |
| Tray launch configuration, popup windows and tray example | [Desktop tray mode](desktop/tray.md) | |

## Source freshness

[gpu.sha256](ml/gpu.sha256) tracks the ML backend and demonstration source.

[tlas.sha256](acceleration/tlas.sha256) tracks the GPU TLAS guide.

[ptgi.sha256](renderer/gi/ptgi.sha256) tracks the PTGI-specific strategy and reconstruction shaders.

[rtgi.sha256](renderer/gi/rtgi.sha256) tracks the source snapshot shared by the RTGI overview and SRCGI guide. From the repo root, check it without reading the manifest into context:

```sh
shasum -a 256 -c .agents/docs/renderer/gi/rtgi.sha256 --quiet
```

A mismatch flags a file for review, not necessarily a behavior change. Check the affected symbols using a source outline or narrow ranges. After updating the relevant documentation, replace only the reviewed entries with the output of `shasum -a 256 path/to/file`. Add new sources to the map and manifest, remove deleted paths, and rerun the check. Checksums cannot detect newly added files.
