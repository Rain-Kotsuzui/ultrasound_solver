"""Aligned depth diagnostics without importing the camera SDK or GUI."""

import numpy as np


def depth_fractions(depth_m, mask=None):
    depth = np.asarray(depth_m)
    if mask is None:
        values = depth.ravel()
        if not values.size:
            return None
    else:
        region = np.asarray(mask) > 0
        if region.shape != depth.shape or not region.any():
            return None
        values = depth[region]
    present = np.isfinite(values) & (values > 0)
    supported = present & (values >= 0.07) & (values <= 0.50)
    return float(1 - present.mean()), float(supported.mean())


def depth_rgb(depth_m):
    """Fixed 70–500 mm scale: near warm, far cool, missing magenta, outside gray."""
    import cv2
    depth = np.asarray(depth_m)
    present = np.isfinite(depth) & (depth > 0)
    supported = present & (depth >= 0.07) & (depth <= 0.50)
    scaled = np.clip((np.where(present, depth, 0.07) - 0.07) / 0.43, 0, 1)
    rgb = cv2.applyColorMap(np.uint8((1 - scaled) * 255), cv2.COLORMAP_TURBO)[:, :, ::-1].copy()
    rgb[~present] = (255, 0, 255)
    rgb[present & ~supported] = (100, 100, 100)
    return rgb
