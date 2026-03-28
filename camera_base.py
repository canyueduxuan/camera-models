import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    d: np.ndarray

class CameraModel(ABC):
    def __init__(self, intrinsics: CameraIntrinsics):
        self.intrinsics = intrinsics

    @abstractmethod
    def project(self, point_3d: np.ndarray) -> np.ndarray:
        """将 3D 点投影到 2D 图像平面
        point_3d: 3D 点坐标，形状至少为 (N, 3) 的数组
        返回值: 2D 点坐标，形状为 (N, 2) 的数组
        """
        pass

    @abstractmethod
    def unproject(self, point_2d: np.ndarray) -> np.ndarray:
        """将 2D 图像点反投影为 3D 方向向量
        point_2d: 2D 点坐标，形状至少为 (N, 2) 的数组
        返回值: 3D 方向向量，形状为 (N, 3) 的数组，已归一化
        """
        pass