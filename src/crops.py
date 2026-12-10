"""Module crops for the second-stage anomaly classifier.

Every module polygon is perspective-warped to a fixed upright rectangle, so the
classifier sees one module at a consistent scale whatever the scene looks like.
"""
import cv2
import numpy as np

CROP = {"EO": (160, 256), "IR": (128, 192)}  # (w, h), modules are portrait


def polygon_points(points):
    """Expand LabelMe's opposite rectangle corners before polygon operations."""
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return points


def order_quad(pts):
    """4 points -> tl, tr, br, bl; polygons with other counts use their min-area rect."""
    pts = np.asarray(polygon_points(pts), np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise from the left-most-up corner (image coords)
    s = pts.sum(axis=1)
    k = int(np.argmin(s))
    return np.roll(pts, -k, axis=0)


def warp_module(img, pts, mod):
    w, h = CROP[mod]
    q = order_quad(pts)
    tl, tr, br, bl = q
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    if width > height:  # landscape module: rotate so the long side is vertical
        q = np.roll(q, 1, axis=0)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
