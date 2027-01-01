"""Build a seeded WebGPU training set and measure full-resolution holdout error."""

import json
import sys
from pathlib import Path

import numpy as np


def load_pair(folder, index):
    reference, pairs = [
        json.loads((folder / f"{name}.json").read_text())
        for name in ("reference", "pairs")
    ]
    cfg = reference["cfg"]
    height, width = cfg["height"], cfg["width"]
    for capture in (reference, pairs):
        if capture["errors"] or capture["cfg"]["scene"] != cfg["scene"]:
            raise ValueError(f"Invalid capture in {folder}")
    if reference["rows"][index]["matrix"] != pairs["rows"][index]["matrix"]:
        raise ValueError(f"Unmatched camera in {folder} pose {index}")
    if reference["rows"][index]["primary"] != width * height:
        raise ValueError("Expected full-rate reference")
    if pairs["rows"][index]["primary"] != ((width + 1) // 2) * ((height + 1) // 2):
        raise ValueError("Expected quarter-rate inputs")
    sums = np.fromfile(folder / f"reference{index}.bin", np.float32).reshape(height, width, 4)
    images = np.fromfile(folder / f"pairs{index}.bin", np.float16)
    images = images.reshape(4, height, -1, 4)[:, :, :width].astype(np.float32)
    if not np.isfinite(images).all() or not np.isfinite(sums).all():
        raise ValueError("Nonfinite PTGI data")
    valid = (sums[..., 3] == cfg["count"]) & (images[0, ..., 3] > 0)
    return images, sums[..., :3] / cfg["count"], valid


def rms(rgb):
    return np.sqrt(np.mean(rgb**2, axis=-1))


def training_rows(folder, index, rng):
    images, target, valid = load_pair(folder, index)
    filtered, history, moments, _ = images
    current = filtered[..., :3]
    prior = history[..., :3]
    valid &= history[..., 3] > 0
    valid[[0, -1], :] = False
    valid[:, [0, -1]] = False
    offsets = [(axis, shift) for axis in (0, 1) for shift in (-1, 1)]
    neighbors = [np.roll(current, shift, axis) for axis, shift in offsets]
    scale = 0.12 + rms(current)
    edge = np.maximum.reduce([rms(current - n) for n in neighbors]) / scale
    noise = np.sqrt(moments[..., 1]) * np.log(2) * np.exp2(moments[..., 0]) / scale
    detail = (current - sum(neighbors) * 0.25) / scale[..., None]
    direction = rng.integers(0, 4, valid.shape)
    fraction = rng.uniform(0, 0.85, valid.shape).astype(np.float32)
    shifted = prior.copy()
    for i, (axis, shift) in enumerate(offsets):
        adjacent = np.roll(history, shift, axis)
        use = (direction == i) & (adjacent[..., 3] > 0)
        shifted[use] += fraction[use, None] * (adjacent[use, :3] - prior[use])
    candidate = np.where((rng.random(valid.shape) < 0.5)[..., None], prior, shifted)
    delta = (current - candidate) / scale[..., None]
    error = (target - candidate) / scale[..., None]
    residual = rms(delta)
    alignment = np.mean(detail * delta, axis=-1) / (residual + 0.005)
    penalty = (0.095 + 0.45 * noise) ** 2
    response = np.mean(error * delta, axis=-1) / (residual**2 + penalty)
    rows = np.stack([residual, noise, edge, alignment, response], axis=-1)
    rows = np.clip(rows, -1, 1)
    rows[..., 4] = np.maximum(rows[..., 4], 0)
    flat = rows[valid]
    edges = rows[valid & (edge > 0.1)]
    return np.concatenate([rng.choice(flat, 16384), rng.choice(edges, 8192)])


def contact_profile(normals, target, resolved, valid):
    """Compare darkening near normal breaks to the same side five pixels inward."""
    reference = rms(target)
    output = rms(resolved)
    profiles = []
    for axis in (0, 1):
        for direction in (-1, 1):
            def offset(image, step):
                return np.roll(image, step * direction, axis)

            boundary = valid & offset(valid, 1) & offset(valid, -5)
            boundary &= rms(normals - offset(normals, 1)) > 0.15
            boundary &= rms(normals - offset(normals, -5)) < 0.01
            boundary[:5, :] = boundary[-5:, :] = False
            boundary[:, :5] = boundary[:, -5:] = False
            profiles.append([
                ((offset(image, -5) - image) / (0.12 + reference))[boundary]
                for image in (reference, output)
            ])
    expected, actual = np.concatenate(profiles, axis=1)
    if expected.size:
        print(
            "boundary samples", expected.size, "reference contrast", expected.mean(),
            "resolved contrast", actual.mean(), "profile MAE", np.abs(actual - expected).mean()
        )


def evaluate(folder):
    images, target, valid = load_pair(folder, 3)
    resolved = images[-1, ..., :3]
    contact_profile(images[2, ..., 2:], target, resolved, valid)
    scale = 0.12 + rms(target)
    error = rms(resolved - target) / scale
    gradients = np.diff(target, axis=1)
    predicted = np.diff(resolved, axis=1)
    mask = valid[:, 1:] & valid[:, :-1] & (rms(gradients) > 0.25 * scale[:, :-1])
    edge_error = rms(gradients - predicted) / scale[:, :-1]
    print(
        folder.name, valid.sum(), "mean RGB error", error[valid].mean(),
        "mean edge error", edge_error[mask].mean(), "edges", mask.sum()
    )


if __name__ == "__main__":
    folders = [Path(name) for name in sys.argv[2:]]
    rng = np.random.default_rng(213)
    rows = []
    for folder in folders:
        evaluate(folder)
        if sys.argv[1] != "--evaluate":
            rows.extend(training_rows(folder, i, rng) for i in range(3))
    if rows:
        data = np.concatenate(rows).astype("<f4")
        print(data.shape, data.mean(axis=0))
        data.tofile(sys.argv[1])
