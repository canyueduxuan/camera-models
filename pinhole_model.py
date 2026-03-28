import numpy as np
from .camera_base import CameraModel, CameraIntrinsics

class PINHOLECameraModel(CameraModel):
    """
    PINHOLE (Pinhole Camera Model) 相机模型，适用于标准镜头。

    intrinsics.d 约定为 [k1, k2, p1, p2, k3]

    args:
        fx, fy, cx, cy: 标准针孔相机内参
        k1, k2, p1, p2, k3: 畸变参数
    """
    def __init__(self, intrinsics):
        super().__init__(intrinsics)
        # no distortion
        if self.intrinsics.d is None:
            self.is_distortion = False
        else:
            self.is_distortion = True
            if len(self.intrinsics.d) != 5:
                raise ValueError("Pinhole intrinsics.d must have exactly 5 elements [k1, k2, p1, p2, k3]")
        self.k1 = self.intrinsics.d[0]
        self.k2 = self.intrinsics.d[1]
        self.p1 = self.intrinsics.d[2]
        self.p2 = self.intrinsics.d[3]
        self.k3 = self.intrinsics.d[4]

    def project(self, point_3d: np.ndarray) -> np.ndarray:
        x = point_3d[:, 0] / np.maximum(point_3d[:, 2], 1e-12)
        y = point_3d[:, 1] / np.maximum(point_3d[:, 2], 1e-12)
        if self.is_distortion:
            r2 = x ** 2 + y ** 2
            x_distorted = x * (1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3) + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x ** 2)
            y_distorted = y * (1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3) + self.p1 * (r2 + 2 * y ** 2) + 2 * self.p2 * x * y
        else:
            x_distorted = x
            y_distorted = y
        u = self.intrinsics.fx * x_distorted + self.intrinsics.cx
        v = self.intrinsics.fy * y_distorted + self.intrinsics.cy
        return np.stack((u, v), axis=-1)

    def unproject(self, point_2d: np.ndarray) -> np.ndarray:   
        mx = (point_2d[:, 0] - self.intrinsics.cx) / self.intrinsics.fx
        my = (point_2d[:, 1] - self.intrinsics.cy) / self.intrinsics.fy
        if self.is_distortion:
            # 反解畸变，使用迭代法
            x = mx.copy()
            y = my.copy()
            for _ in range(5):
                r2 = x ** 2 + y ** 2
                x_distorted = x * (1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3) + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x ** 2)
                y_distorted = y * (1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3) + self.p1 * (r2 + 2 * y ** 2) + 2 * self.p2 * x * y
                x = (mx - (x_distorted - x)) / (1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3)
                y = (my - (y_distorted - y)) / (1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3)
        else:
            x = mx
            y = my
        point_3d = np.stack((x, y, np.ones_like(x)), axis=-1)
        norm = np.linalg.norm(point_3d, axis=-1, keepdims=True)
        return point_3d / np.maximum(norm, 1e-12)  # 避免除以零
