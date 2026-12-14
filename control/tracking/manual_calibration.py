"""Four corner selection and metric fitting against a frozen camera frame."""

import copy
import numpy as np
from .vendor import tracker


def validate_corners(corners, image_shape):
    import cv2
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("请按左上、右上、右下、左下选择四个阵元中心")
    height, width = image_shape[:2]
    if np.any(points < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
        raise ValueError("选点必须位于相机图像内")
    contour = points.reshape(4, 1, 2)
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour, oriented=True) <= 0:
        raise ValueError("四边形须按左上、右上、右下、左下围成凸区域；请调整或重选")
    return points


def manual_board_pose(source, image, depth_m, corners, orientation):
    if image is None or depth_m is None:
        raise ValueError("所选帧缺少彩色或对齐深度，请重新选取相机帧")
    depth = np.asarray(depth_m)
    if depth.ndim != 2 or depth.shape != image.shape[:2]:
        raise ValueError("所选彩色图与深度图尺寸不一致")
    points = validate_corners(corners, image.shape)
    upstream = tracker()
    # Borrow fixed camera optics, replacing only depth. Never release this copy.
    snapshot = copy.copy(source)
    snapshot.depth_m = depth
    grid = upstream.grid_from_camera_corners(snapshot, points)
    data, grid = upstream.board_pose_from_frame(
        snapshot, image, orientation, grid=grid, manual_corners=True)
    return data, upstream.draw_board_pose(image, grid, orientation, data)
