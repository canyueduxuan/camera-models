import numpy as np
from .camera_base import CameraModel, CameraIntrinsics

class DSCameraModel(CameraModel):
    """
    DS (Double Sphere) 相机模型，适用于鱼眼镜头。

    intrinsics.d 约定为 [alpha,xi]

    args:
        fx, fy, cx, cy: 标准针孔相机内参
        alpha: 0 <= alpha <= 1
        xi
    """
    def __init__(self, intrinsics):
        super().__init__(intrinsics)
        if self.intrinsics.d is None or len(self.intrinsics.d) != 2:
            raise ValueError("DS intrinsics.d must have exactly 2 elements [alpha, xi]")
        if self.intrinsics.d[0] < 0 or self.intrinsics.d[0] > 1:
            raise ValueError("DS alpha must be in the range [0, 1]")
    def project(self, point_3d: np.ndarray) -> np.ndarray:
        d1 = np.sqrt(point_3d[:, 0] ** 2 + point_3d[:, 1] ** 2 + point_3d[:, 2] ** 2)
        d2 = np.sqrt(point_3d[:, 0] ** 2 + point_3d[:, 1] ** 2 + (self.intrinsics.d[1] * d1 + point_3d[:, 2]) ** 2)
        den = self.intrinsics.d[0] * d2 + (1 - self.intrinsics.d[0]) * (self.intrinsics.d[1] * d1 + point_3d[:, 2])
        u = self.intrinsics.fx * point_3d[:, 0] / den + self.intrinsics.cx
        v = self.intrinsics.fy * point_3d[:, 1] / den + self.intrinsics.cy
        return np.stack((u, v), axis=-1)

    def unproject(self, point_2d: np.ndarray) -> np.ndarray:
        mx = (point_2d[:, 0] - self.intrinsics.cx) / self.intrinsics.fx
        my = (point_2d[:, 1] - self.intrinsics.cy) / self.intrinsics.fy
        ru2 = mx ** 2 + my ** 2
        mz = (1 - self.intrinsics.d[0] ** 2 * ru2) / \
        (self.intrinsics.d[0] * np.sqrt(1 - (2 * self.intrinsics.d[0] - 1) * ru2) + (1 - self.intrinsics.d[0]))
        factor = mz * self.intrinsics.d[1] + np.sqrt(mz ** 2 + (1 - self.intrinsics.d[1] ** 2) * ru2) / (mz ** 2 + ru2)
        x = factor * mx
        y = factor * my
        z = factor * mz - self.intrinsics.d[1]
        point_3d = np.stack((x, y, z), axis=-1)
        norm = np.linalg.norm(point_3d, axis=-1, keepdims=True)
        return point_3d / np.maximum(norm, 1e-12)  # 避免除以零
