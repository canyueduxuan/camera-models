import numpy as np
from .camera_base import CameraModel, CameraIntrinsics

class OCAMCameraModel(CameraModel):
    """
    OCAM (OCamCalib Camera Model) 相机模型，适用于鱼眼镜头。

    args:
        c
        d
        e
        cx
        cy
        a = [a0 a1 a2 a3 a4]
        k = [k0 k1 k2 k3 k4 ... kp]
    """
    def __init__(self, intrinsics: CameraIntrinsics, c: float, d: float, e: float, a: np.ndarray, k: np.ndarray):
        super().__init__(intrinsics)
        if len(a) != 5:
            raise ValueError("OCAM polynomial coefficients a must have exactly 5 elements [a0, a1, a2, a3, a4]")
        self.c = c
        self.d = d
        self.e = e
        self.a = a
        self.k = k
        self.affine_matrix = np.array([[self.c, self.d], [self.e, 1.0]])
        self.inv_affine_matrix = np.linalg.inv(self.affine_matrix)

    def project(self, point_3d: np.ndarray) -> np.ndarray:
        r = np.sqrt(point_3d[:, 0] ** 2 + point_3d[:, 1] ** 2)
        theta = np.arctan2(r, point_3d[:, 2])

        # rho(theta) = k0 + k1*theta + k2*theta^2 + ... + kp*theta^p
        rho = np.zeros_like(theta)
        theta_pow = np.ones_like(theta)
        for ki in self.k:
            rho += ki * theta_pow
            theta_pow *= theta

        # 单位方位方向，乘以径向距离 rho
        scale = rho / np.maximum(r, 1e-12)
        x = point_3d[:, 0] * scale
        y = point_3d[:, 1] * scale

        # 中心点 (r=0) 直接映射到主点
        center_mask = r < 1e-12
        x[center_mask] = 0.0
        y[center_mask] = 0.0

        # OCamCalib 仿射映射
        u = self.c * x + self.d * y + self.intrinsics.cx
        v = self.e * x + y + self.intrinsics.cy

        return np.stack((u, v), axis=-1)

    def unproject(self, point_2d: np.ndarray) -> np.ndarray:
        # 去主点
        uv = point_2d[:, :2].astype(float).copy()
        uv[:, 0] -= self.intrinsics.cx
        uv[:, 1] -= self.intrinsics.cy

        # 逆仿射：[x, y]^T = inv([[c, d], [e, 1]]) * [u-cx, v-cy]^T
        xy = uv @ self.inv_affine_matrix.T
        mx = xy[:, 0]
        my = xy[:, 1]

        # OCamCalib cam2world: z(ru) = a0 + a1*ru + a2*ru^2 + ...
        ru = np.sqrt(mx ** 2 + my ** 2)
        mz = np.zeros_like(ru)
        rho_pow = np.ones_like(ru)
        for ai in self.a:
            mz += ai * rho_pow
            rho_pow *= ru

        point_3d = np.stack((mx, my, mz), axis=-1)
        norm = np.linalg.norm(point_3d, axis=-1, keepdims=True)
        return point_3d / np.maximum(norm, 1e-12)  # 避免除以零
