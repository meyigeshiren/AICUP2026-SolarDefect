"""Frame-relative IR inputs with a true target polygon and optional thermal palettes."""
import cv2
import numpy as np

from crops import order_quad


PALETTES = {
    "inferno": cv2.COLORMAP_INFERNO,
    "hot": cv2.COLORMAP_HOT,
    "jet": cv2.COLORMAP_JET,
    "plasma": cv2.COLORMAP_PLASMA,
    "turbo": cv2.COLORMAP_TURBO,
}

# Piecewise approximation to an ironbow display (RGB, cold to hot).
IRON_STOPS = np.array([[0, 0, 0], [29, 6, 61], [92, 10, 110], [158, 22, 91],
                       [207, 55, 44], [240, 117, 22], [251, 176, 34],
                       [255, 228, 117], [255, 255, 254]], np.float32)
IRON_LUT = np.stack([np.interp(np.arange(256), np.linspace(0, 255, len(IRON_STOPS)), c)
                     for c in IRON_STOPS.T[::-1]], axis=-1).round().astype(np.uint8)
PALETTE_NAMES = (*PALETTES, "ironbow")


def colorize(gray, palette):
    if palette == "gray":
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if palette == "ironbow":
        return IRON_LUT[gray]
    return cv2.applyColorMap(gray, PALETTES[palette])


def contour(points):
    pts = np.asarray(points, np.float32)
    if pts.shape == (2, 2):
        (x1, y1), (x2, y2) = pts
        pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    if pts.ndim != 2 or pts.shape[1:] != (2,) or len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError("Expected a finite, nonempty panel polygon")
    if cv2.contourArea(pts) <= 1:
        raise ValueError("Degenerate panel polygon")
    return pts


def panel_quantiles(image, polygons):
    """Get the panel-only quartiles for each available render from its 256-bin histogram."""
    union = np.zeros(image.shape[:2], np.uint8)
    for points in polygons:
        cv2.fillPoly(union, [np.rint(contour(points)).astype(np.int32)], 1)
    if not union.any():
        raise ValueError("No panel pixels in the image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[union != 0]
    stats = {"native": np.percentile(gray, [25, 50, 75])}
    # Rendered training and stress images go through the same acquisition pipeline
    # as native color input: measure the rendered luminance, then normalize RGB.
    if np.abs(image.astype(np.int16) - image[..., :1].astype(np.int16)).mean() < 2:
        counts = np.bincount(gray, minlength=256)
        indices = (len(gray) - 1) * np.array([.25, .5, .75])
        for name in PALETTE_NAMES:
            lut = cv2.cvtColor(colorize(np.arange(256, dtype=np.uint8)[:, None], name),
                               cv2.COLOR_BGR2GRAY).ravel()
            cdf = np.bincount(lut, weights=counts, minlength=256).cumsum()
            left = np.searchsorted(cdf, np.floor(indices), side="right")
            right = np.searchsorted(cdf, np.ceil(indices), side="right")
            stats[name] = left + (right - left) * (indices % 1)
    return stats


def normalize_panels(image, stats, palette="native"):
    q1, median, q3 = stats[palette]
    gain = 40 / max(8., q3 - q1)
    if palette != "native":
        image = colorize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), palette)
    # A shared gain/offset retains RGB channel ordering on native pseudocolor.
    normalized = np.clip((image.astype(np.float32) - median) * gain + 128, 0, 255).round().astype(np.uint8)
    return normalized


def context_crop(image, points, size, span=3.):
    """Map target quad to center third; warp exact polygon mask with nearest sampling."""
    pts = contour(points)
    quad = order_quad(pts)
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    if sides[0] + sides[2] > sides[1] + sides[3]:
        quad = np.roll(quad, 1, axis=0)
    lo = (size - 1) * (1 - 1 / span) / 2
    hi = (size - 1) - lo
    dest = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    matrix = cv2.getPerspectiveTransform(quad, dest)
    crop = cv2.warpPerspective(image, matrix, (size, size), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
    mask = cv2.warpPerspective(mask, matrix, (size, size), flags=cv2.INTER_NEAREST)
    if not mask.any():
        raise ValueError("Target panel lies outside the image")
    return crop, mask


def augment(crop, mask, rng):
    gamma, gain, bias = rng.uniform(.8, 1.25), rng.uniform(.85, 1.15), rng.uniform(-15, 15)
    tone = np.clip((np.arange(256) / 255) ** gamma * 255 * gain + bias, 0, 255).astype(np.uint8)
    crop = cv2.LUT(crop, tone)
    if rng.random() < .18:
        crop = cv2.GaussianBlur(crop, (3, 3), rng.uniform(.35, .85))
    for axis in (0, 1):
        if rng.random() < .5:
            crop, mask = np.flip(crop, axis), np.flip(mask, axis)
    return crop, mask
