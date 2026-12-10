"""Rectify original-resolution EO modules and generate on-the-fly training examples."""
from functools import lru_cache

import cv2
import numpy as np

from crops import order_quad


@lru_cache(maxsize=4)
def read_frame(path):
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Cannot read EO frame {path}")
    return image


def rectified(image, points, size=384, padding=.04):
    p = np.asarray(points, np.float32)
    if p.shape == (2, 2):
        (x0, y0), (x1, y1) = p
        p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("Invalid EO module vertices")
    q = order_quad(p)
    if abs(cv2.contourArea(q)) < 1 or not cv2.isContourConvex(q):
        raise ValueError("Unusable EO module area")
    if np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[3] - q[2]) > (
            np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[0] - q[3])):
        q = np.roll(q, 1, axis=0)
    lo, hi = (size - 1) * padding, (size - 1) * (1 - padding)
    dst = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(q, dst), (size, size),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def surface_curve(image, rng):
    """Subtle curved silver/dark lines, with optional branches away from prominent busbars."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Place the seed in a quiet cell interior. Bright busbars and edges have strong gradients.
    gradients = abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    candidates = rng.uniform(.18, .82, (12, 2)) * [w, h]
    start = min(candidates, key=lambda xy: gradients[int(xy[1]), int(xy[0])])
    theta = rng.uniform(0, 2*np.pi)
    direction = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-direction[1], direction[0]])
    span = rng.uniform(.12, .37) * min(h, w)
    t = np.linspace(0, 1, 30)[:, None]
    def curve(origin, d, n, length):
        control = origin + length * (d * .49 + n * rng.uniform(-.35, .35))
        end = origin + length * (d + n * rng.uniform(-.2, .2))
        return np.rint((1 - t)**2 * origin + 2*(1 - t)*t * control + t**2 * end).astype(np.int32)
    points = curve(start, direction, normal, span)
    width = int(rng.integers(1, 3))
    cv2.polylines(mask, [points], False, 255, width, cv2.LINE_AA)
    if rng.random() < .7:
        branch = curve(points[int(rng.integers(8, 22))], .5 * direction + .65 * normal, direction, span * .48)
        cv2.polylines(mask, [branch], False, 190, 1, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (3, 3), rng.uniform(.3, .65)).astype(np.float32) / 255
    mask[:int(.05*h), :] = mask[-max(1, int(.05*h)):, :] = 0
    mask[:, :int(.05*w)] = mask[:, -max(1, int(.05*w)):] = 0
    contrast = rng.choice([-1, 1]) * rng.uniform(8, 38)
    return np.clip(image.astype(np.float32) + contrast * mask[..., None], 0, 255).astype(np.uint8)


def hard_negative(image, rng):
    """Generate panel glare, reflected bands, shadows and bird droppings on real negatives."""
    h, w = image.shape[:2]
    kind = rng.integers(4)
    y, x = np.ogrid[:h, :w]
    x0, y0 = rng.uniform(.12, .88, 2) * [w, h]
    if kind == 0:
        field = np.exp(-.5 * (((x-x0)/rng.uniform(.05*w,.25*w))**2 + ((y-y0)/rng.uniform(.05*h,.2*h))**2))
    elif kind in (1, 2):
        angle = rng.uniform(.2, 2.8)
        dist = (x-x0)*np.cos(angle) + (y-y0)*np.sin(angle)
        field = np.exp(-.5*(dist/rng.uniform(.016*w,.09*w))**2)
    else:
        mask = np.zeros((h, w), np.uint8)
        for _ in range(4):
            center = (int(x0+rng.normal(0, .015*w)), int(y0+rng.normal(0, .012*h)))
            cv2.ellipse(mask, center, (max(2,int(.018*w)), max(2,int(.009*h))),
                        rng.uniform(0, 180), 0, 360, 255, -1, cv2.LINE_AA)
        field = cv2.GaussianBlur(mask, (3, 3), .6).astype(np.float32)/255
    alpha = field.astype(np.float32)[..., None] * rng.uniform(.27, .83)
    target = 15 if kind == 2 else rng.uniform(180, 252)
    return np.clip((1-alpha)*image + alpha*target, 0, 255).astype(np.uint8)
