import { block_indices, max_page_meshlets } from "../engine/src/renderer/cluster_pages.js";
import { MeshoptSimplifier } from "meshoptimizer/simplifier";
import {
  build_meshlets,
  sort_meshlets_spatially,
  compute_position_bounds,
} from "../engine/src/renderer/meshlet_utils.js";

// Check the oriented geometric boundary after welding coincident positions. Both
// sides of an internal UV seam can simplify together, never just one side.
function preserves_boundary(indices, simplified, points) {
  const remap = MeshoptSimplifier.generatePositionRemap(points, 3);
  const vertex_count = remap.length;
  const balance = new Map();
  for (const triangles of [indices, simplified]) {
    const sign = triangles === indices ? 1 : -1;
    for (let i = 0; i < triangles.length; i++) {
      const a = remap[triangles[i]];
      const b = remap[triangles[i % 3 === 2 ? i - 2 : i + 1]];
      if (a === b) continue;
      const edge = Math.min(a, b) * vertex_count + Math.max(a, b);
      const count = (balance.get(edge) ?? 0) + (a < b ? sign : -sign);
      if (count === 0) balance.delete(edge);
      else balance.set(edge, count);
    }
  }
  return balance.size === 0;
}

// Work in a compact vertex domain so the WASM calls don't copy the entire asset per group.
function simplify_group(children, positions, normals, uv, settings, ratio, max_error) {
  const vertices = [...new Set(children.flatMap((child) => child.global_vertices))];
  const local = new Map(vertices.map((vertex, i) => [vertex, i]));
  const indices = Uint32Array.from(
    children.flatMap((child) =>
      child.local_indices.map((index) => local.get(child.global_vertices[index]))
    )
  );
  const points = new Float32Array(vertices.length * 3);
  const weights = [];
  if (normals) weights.push(0.5, 0.5, 0.5);
  if (uv) weights.push(1, 1);
  const attributes = new Float32Array(vertices.length * weights.length);
  for (let i = 0; i < vertices.length; i++) {
    const vertex = vertices[i];
    points.set(positions.subarray(vertex * 3, vertex * 3 + 3), i * 3);
    if (normals) attributes.set(normals.subarray(vertex * 3, vertex * 3 + 3), i * weights.length);
    if (uv) attributes.set(uv.subarray(vertex * 2, vertex * 2 + 2), (i + 1) * weights.length - 2);
  }
  const target = Math.max(1, Math.floor((indices.length / 3) * ratio)) * 3;
  const flags = ["LockBorder", "ErrorAbsolute"];
  const [simplified, error] = weights.length
    ? MeshoptSimplifier.simplifyWithAttributes(
        indices,
        points,
        3,
        attributes,
        weights.length,
        weights,
        null,
        target,
        max_error,
        flags
      )
    : MeshoptSimplifier.simplify(indices, points, 3, target, max_error, flags);
  if (!simplified.length || simplified.length >= indices.length) return null;
  if (!preserves_boundary(indices, simplified, points)) return null;
  const parents = build_meshlets(simplified, points, settings);
  if (parents.length >= children.length) return null;
  for (const parent of parents)
    parent.global_vertices = parent.global_vertices.map((vertex) => vertices[vertex]);
  return { parents, error };
}

// Every transition owns all replacements. One child lane emits each parent and surplus
// lanes retire. Nested bounds and cumulative errors make acceptance imply that every
// input transition was accepted, even after spatial regrouping splits a sibling set.
export function build_cluster_dag(leaves, positions, normals, uv, settings, lod_settings) {
  const parents = [];
  const groups = [];
  const bounds = compute_position_bounds(positions);
  const budget = MeshoptSimplifier.getScale(positions, 3) * lod_settings.max_error;
  let level = leaves;
  for (let depth = 1; depth < lod_settings.ratios.length && level.length > 1; depth++) {
    const next = [];
    const ratio = lod_settings.ratios[depth] / lod_settings.ratios[depth - 1];
    for (let start = 0; start < level.length; start += settings.cluster_group_size) {
      const children = level.slice(start, start + settings.cluster_group_size);
      if (children.length < 2) continue;
      const inputs = children.map((child) => child.source_group ?? child);
      const previous = Math.max(...inputs.map((input) => input.error ?? 0));
      const result = simplify_group(
        children,
        positions,
        normals,
        uv,
        settings,
        ratio,
        Math.max(0, budget - previous)
      );
      if (!result) continue;
      const bounds_min = [0, 1, 2].map((axis) =>
        Math.min(...inputs.map((input) => input.bounds_min[axis]))
      );
      const bounds_max = [0, 1, 2].map((axis) =>
        Math.max(...inputs.map((input) => input.bounds_max[axis]))
      );
      const center = bounds_min.map((value, axis) => (value + bounds_max[axis]) * 0.5);
      const radius = Math.hypot(...center.map((value, axis) => value - bounds_min[axis]));
      const group = {
        bounds_min,
        bounds_max,
        center,
        radius,
        error: previous + Math.max(result.error, radius * 0.001),
        local_meshlet_offset: parents.length,
        meshlet_count: result.parents.length,
      };
      groups.push(group);
      for (let i = 0; i < children.length; i++) {
        children[i].transition = groups.length;
        children[i].replacement = i < result.parents.length ? parents.length + i + 1 : 0;
      }
      for (const parent of result.parents) parent.source_group = group;
      parents.push(...result.parents);
      next.push(...result.parents);
    }
    level = sort_meshlets_spatially(next, bounds);
  }
  return { parents, groups };
}

// Keep each transition atomic. Page-local offsets address packed u32 vertex IDs
// followed by byte triangle indices and padding to the next four-byte range.
export function pack_cluster_pages(parents, groups, archive) {
  const pages = [];
  let first = 0;
  let vertices = 0;
  let indices = 0;
  function flush(end) {
    const payload = Buffer.alloc(vertices * 4 + Math.ceil(indices / 4) * 4);
    const vertex_ids = new Uint32Array(payload.buffer, payload.byteOffset, vertices);
    for (let i = first; i < end; i++) {
      const parent = parents[i];
      vertex_ids.set(parent.global_vertices, parent.vertex_offset);
      payload.set(parent.local_indices, vertices * 4 + parent.triangle_offset);
    }
    pages.push({ offset: archive.size, count: end - first });
    archive.chunks.push(payload);
    archive.size += payload.length;
    first = end;
    vertices = indices = 0;
  }
  for (const group of groups) {
    const start = group.local_meshlet_offset;
    const end = start + group.meshlet_count;
    let count = 0;
    for (let i = start; i < end; i++) count += parents[i].local_indices.length;
    if (group.meshlet_count > max_page_meshlets || count > block_indices)
      throw new RangeError("Cluster transition exceeds page capacity");
    if (end - first > max_page_meshlets || indices + count > block_indices) flush(start);
    for (let i = start; i < end; i++) {
      const parent = parents[i];
      parent.vertex_offset = vertices;
      parent.triangle_offset = indices;
      vertices += parent.global_vertices.length;
      indices += parent.local_indices.length;
    }
  }
  if (first < parents.length) flush(parents.length);
  return pages;
}
