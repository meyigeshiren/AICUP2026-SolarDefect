"""Recover a relative display color table from unlabelled IR photographs, using disjoint photo components."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from expand_ir_photo_pairs import merged_pairs
from ir_context import colorize, PALETTE_NAMES
from score_ir_detector_crops import digest


def split_photos(names, pairs):
    parents = {k: k for k in names}

    def root(name):
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name

    for row in pairs:
        a, b = row["a"], row["b"]
        if row["H"] and a in parents and b in parents:
            parents[root(a)] = root(b)
    groups = defaultdict(list)
    for name in sorted(names):
        groups[root(name)].append(name)
    parts = [[], []]
    for ids in sorted(groups.values(), key=lambda g: (-len(g), g[0])):
        min(parts, key=len).extend(ids)
    if not all(parts):
        raise ValueError("Two distinct photo components are required to cross-fit the palette")
    return [sorted(p) for p in parts]


def pixel_sample(path, rng):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    # Mask the black cutouts. Keep near-white panel interiors, which constrain the warm endpoint.
    pixels = image[image.max(axis=2) > 16]
    if not len(pixels):
        raise ValueError(f"No active camera pixels in {path}")
    return pixels[rng.choice(len(pixels), min(len(pixels), 1024), replace=False)]


def fit_curve(colors, initial):
    """Alternate nearest palette index and a smooth update to the 33 color control points."""
    grid = np.linspace(0., 255., 33)
    levels = np.arange(256)
    basis = np.stack([np.interp(levels, grid, knot) for knot in np.eye(len(grid))], axis=1)
    prior = np.stack([np.interp(grid, levels, channel) for channel in initial.T], axis=1)
    knots = prior.copy()
    bend = np.diff(np.eye(len(grid)), n=2, axis=0)
    penalty = 20 * (bend.T @ bend) + np.eye(len(grid))
    tree = cKDTree(initial)
    for _ in range(15):
        residual, index = tree.query(colors)
        # Discount JPEG outlier colors so fitted knots follow the populated ramp.
        weights = np.minimum(1., 12. / np.maximum(residual, 1.))
        counts = np.bincount(index, weights, minlength=256)
        sums = np.stack([np.bincount(index, weights * channel, minlength=256) for channel in colors.T], axis=1)
        knots = np.linalg.solve(basis.T @ (counts[:, None] * basis) + penalty, basis.T @ sums + prior)
        curve = np.clip(basis @ knots, 0., 255.)
        tree = cKDTree(curve)
    return np.rint(curve).astype(np.uint8)


def color_errors(table, pixels):
    distances = cKDTree(table).query(pixels)[0]
    return {"median": float(np.median(distances)), "p75": float(np.percentile(distances, 75)),
            "within_20": float(np.mean(distances <= 20))}


def decoder(table):
    centers = np.arange(64) * 4. + 1.5
    bins = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), axis=-1)
    return cKDTree(table).query(bins.reshape(-1, 3))[1].reshape(64, 64, 64).astype(np.uint8)


def decode(image, lookup):
    b, g, r = cv2.split(image >> 2)
    out = lookup[b, g, r]
    out[image.max(axis=2) <= 8] = 0
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "clusters", "pairs", "extra-pairs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output path")
    clusters = json.loads(args.clusters.read_bytes())
    names = sorted(k for k, palette in clusters["palette"].items() if palette)
    pairs = merged_pairs(args.pairs, args.extra_pairs, "test")
    parts = split_photos(names, pairs)
    rng = np.random.default_rng(1202)
    samples = {name: pixel_sample(args.images / name, rng) for name in names}
    ramp = np.arange(256, dtype=np.uint8)[:, None]
    priors = {k: colorize(ramp, k).reshape(256, 3) for k in PALETTE_NAMES}
    report = {"input_sha256": {k: digest(getattr(args, k)) for k in ("clusters", "pairs", "extra_pairs")},
              "pixel_sample_seed": 1202, "photo_parts": parts, "fits": []}
    for i in (0, 1):
        train = np.concatenate([samples[name] for name in parts[i]])
        heldout = np.concatenate([samples[name] for name in parts[1-i]])
        prior_errors = {k: color_errors(table, train)["p75"] for k, table in priors.items()}
        chosen = min(prior_errors, key=prior_errors.get)
        fitted = fit_curve(train, priors[chosen])
        output = {"trained_on_part": i, "chosen_fixed_map": chosen, "train_fixed_map_p75": prior_errors,
                  "heldout_fixed": color_errors(priors[chosen], heldout), "heldout_fitted": color_errors(fitted, heldout),
                  "bgr_table": fitted.tolist()}
        report["fits"].append(output)
        print(i, len(parts[i]), len(parts[1-i]), chosen, output["heldout_fixed"], output["heldout_fitted"], flush=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
