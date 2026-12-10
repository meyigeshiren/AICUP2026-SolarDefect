"""Recognize a thermal render from unlabeled panel pixels with fixed public color tables."""
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ir_context import PALETTE_NAMES, colorize, contour


@lru_cache(maxsize=1)
def palette_trees():
    ramp = np.arange(256, dtype=np.uint8)[:, None]
    return {name: cKDTree(colorize(ramp, name).reshape(-1, 3)) for name in PALETTE_NAMES}


def identify_palette(image, polygons):
    """Nearest color locus on a fixed subsample of chromatic panel pixels, unknown when ambiguous."""
    region = np.zeros(image.shape[:2], np.uint8)
    for polygon in polygons:
        cv2.fillPoly(region, [np.rint(contour(polygon)).astype(np.int32)], 1)
    pixels = image[region != 0]
    if not len(pixels):
        return "unknown"
    pixels = pixels[::max(1, len(pixels) // 1024)]
    chromatic = np.ptp(pixels.astype(np.int16), axis=1) >= 12
    if chromatic.mean() < .05:
        return "native"
    colors = pixels[chromatic]
    # Hot and Jet share part of their red locus; their upper-quartile distance
    # distinguishes mixed-temperature ramps while tolerating JPEG artifacts.
    errors = sorted((float(np.percentile(tree.query(colors, k=1)[0], 75)), name)
                    for name, tree in palette_trees().items())
    (best, name), (second, _) = errors[:2]
    if best > 22 or second < best + 2:
        return "unknown"
    return name
