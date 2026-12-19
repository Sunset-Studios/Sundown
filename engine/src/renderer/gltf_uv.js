// A primitive has one packed UV stream. Bake only transforms shared by all maps.
export function shared_uv_transform(material) {
  const pbr = material?.pbrMetallicRoughness;
  const maps = [
    pbr?.baseColorTexture,
    pbr?.metallicRoughnessTexture,
    material?.normalTexture,
    material?.occlusionTexture,
    material?.emissiveTexture,
    material?.extensions?.KHR_materials_specular?.specularTexture,
  ];
  let shared = null;
  for (const map of maps) {
    if (!map) continue;
    const transform = map.extensions?.KHR_texture_transform;
    if (!transform || (transform.texCoord ?? map.texCoord ?? 0) !== 0) return null;
    const { scale = [1, 1], offset = [0, 0], rotation = 0 } = transform;
    if (
      shared &&
      (rotation !== shared.rotation ||
        scale[0] !== shared.scale[0] ||
        scale[1] !== shared.scale[1] ||
        offset[0] !== shared.offset[0] ||
        offset[1] !== shared.offset[1])
    )
      return null;
    shared = { scale, offset, rotation };
  }
  return shared;
}

// Accessors may be shared by multiple primitives with different materials.
export function transform_uvs(uvs, transform) {
  if (!transform) return uvs;
  const { scale, offset, rotation } = transform;
  const c = Math.cos(rotation);
  const s = Math.sin(rotation);
  const result = new Float32Array(uvs.length);
  for (let i = 0; i < uvs.length; i += 2) {
    const u = uvs[i] * scale[0];
    const v = uvs[i + 1] * scale[1];
    result[i] = offset[0] + c * u - s * v;
    result[i + 1] = offset[1] + s * u + c * v;
  }
  return result;
}

export function normal_uv_transform(material) {
  const map = material.normalTexture;
  const transform = map?.extensions?.KHR_texture_transform;
  if (
    !transform ||
    transform.rotation ||
    (transform.texCoord ?? map.texCoord ?? 0) !== 0 ||
    shared_uv_transform(material)
  )
    return null;
  return [...(transform.scale ?? [1, 1]), ...(transform.offset ?? [0, 0])];
}
