// Fixed per-scene stream, so unrelated samples and global randomness do not
// affect the building heights, sign positions or emissive material assignments.
export function create_shadow_replay_random() {
  let state = 0x5a17d0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

export function shadow_sway_time(camera_replay, wall_time_ms) {
  return camera_replay ? 0 : wall_time_ms * 0.001;
}
