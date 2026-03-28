import numpy as np
from .camera_base import CameraModel, CameraIntrinsics

class KBCameraModel(CameraModel):
    """
    KB (Kannala-Brandt) 相机模型，适用于鱼眼镜头。

    intrinsics.d 约定为 [k1, k2, k3, k4]

    args:
        fx, fy, cx, cy: 标准针孔相机内参
        k1, k2, k3, k4: KB polynomial coefficients for the distortion model
    """
    def __init__(self, intrinsics):
        super().__init__(intrinsics)
        if self.intrinsics.d is None or len(self.intrinsics.d) != 4:
            raise ValueError("KB intrinsics.d must have exactly 4 elements [k1, k2, k3, k4]")
        
    def project(self, point_3d: np.ndarray) -> np.ndarray:
        r = np.sqrt(point_3d[:, 0] ** 2 + point_3d[:, 1] ** 2)
        theta = np.arctan2(r, point_3d[:, 2])
        theta_d = theta * (1 + self.intrinsics.d[0] * theta ** 2 + self.intrinsics.d[1] * theta ** 4 + self.intrinsics.d[2] * theta ** 6 + self.intrinsics.d[3] * theta ** 8)
        scale = theta_d / np.maximum(r, 1e-12)
        u = self.intrinsics.fx * point_3d[:, 0] * scale + self.intrinsics.cx
        v = self.intrinsics.fy * point_3d[:, 1] * scale + self.intrinsics.cy
        return np.stack((u, v), axis=-1)

    def unproject(self, point_2d: np.ndarray) -> np.ndarray:
        mx = (point_2d[:, 0] - self.intrinsics.cx) / self.intrinsics.fx
        my = (point_2d[:, 1] - self.intrinsics.cy) / self.intrinsics.fy
        r_u = np.sqrt(mx ** 2 + my ** 2)

        # 反解 KB 畸变: r_u = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
        k1, k2, k3, k4 = self.intrinsics.d
        theta = r_u.copy()
        for _ in range(12):
            t2 = theta ** 2
            t4 = t2 ** 2
            t6 = t4 * t2
            t8 = t4 ** 2

            f = theta * (1 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - r_u
            df = 1 + 3 * k1 * t2 + 5 * k2 * t4 + 7 * k3 * t6 + 9 * k4 * t8
            theta = theta - f / np.maximum(df, 1e-12)

        # 方位角由 (mx, my) 给出，极角为 theta
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        scale = sin_theta / np.maximum(r_u, 1e-12)
        x = mx * scale
        y = my * scale
        z = cos_theta

        # 中心像素点单独处理，避免 0/0
        center_mask = r_u < 1e-12
        x[center_mask] = 0.0
        y[center_mask] = 0.0
        z[center_mask] = 1.0

        point_3d = np.stack((x, y, z), axis=-1)
        norm = np.linalg.norm(point_3d, axis=-1, keepdims=True)
        return point_3d / np.maximum(norm, 1e-12)  # 避免除以零