"""Deterministic native-detail reduction for training/holdout scale audits."""
import cv2


def reduce_detail(image, scale):
    if not 0 < scale <= 1:
        raise ValueError("Resolution scale must be in (0, 1]")
    if scale == 1:
        return image
    h, w = image.shape[:2]
    reduced = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(reduced, (w, h), interpolation=cv2.INTER_LINEAR)
