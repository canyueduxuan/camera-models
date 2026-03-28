# Camera Models（相机模型库）

一个基于 `NumPy` 的轻量级相机模型集合，包含针孔、及多种广角模型的投影与反投影实现。

## 功能特性

- 统一接口：所有模型均提供 `project` / `unproject`
- 支持批量点输入（`(N, 3)` 与 `(N, 2)`）
- 反投影结果统一归一化为单位方向向量
- 覆盖常见相机模型：PINHOLE / KB / UCM / EUCM / DS / OCAM

## 项目结构

- [camera_base.py](camera_base.py)：基类与内参数据结构
- [pinhole_model.py](pinhole_model.py)：PINHOLE 模型
- [kb_model.py](kb_model.py)：Kannala-Brandt (KB) 模型
- [ucm_model.py](ucm_model.py)：Unified Camera Model (UCM)
- [eucm_model.py](eucm_model.py)：Extended Unified Camera Model (EUCM)
- [ds_model.py](ds_model.py)：Double Sphere (DS)
- [ocamcalib_model.py](ocamcalib_model.py)：OCamCalib (OCAM)

## 安装依赖

```bash
pip install numpy
```

## 快速开始

```python
import numpy as np
from camera_models.camera_base import CameraIntrinsics
from camera_models.pinhole_model import PINHOLECameraModel

# 示例：无畸变可传 None（当前实现建议传 5 维参数时再启用畸变）
intr = CameraIntrinsics(
    fx=500.0, fy=500.0,
    cx=320.0, cy=240.0,
    d=np.array([0.0, 0.0, 0.0, 0.0, 0.0])  # k1, k2, p1, p2, k3
)

cam = PINHOLECameraModel(intr)

pts_3d = np.array([
    [0.0, 0.0, 1.0],
    [0.1, 0.0, 1.0],
    [0.0, 0.1, 1.0],
], dtype=float)

# 3D -> 2D
uv = cam.project(pts_3d)

# 2D -> 3D direction
dirs = cam.unproject(uv)

print("uv:\n", uv)
print("dirs:\n", dirs)
```

## 各模型参数约定

- **PINHOLE**: `d = [k1, k2, p1, p2, k3]`
- **KB**: `d = [k1, k2, k3, k4]`
- **UCM**: `d = [alpha]`
- **EUCM**: `d = [alpha, beta]`
- **DS**: `d = [alpha, xi]`
- **OCAM**: 使用 `c, d, e, a, k`（其中 `a` 为 5 维多项式系数）

## 输入输出说明

- `project(point_3d)`：
  - 输入：`(N, 3)`，相机坐标系 3D 点
  - 输出：`(N, 2)`，像素坐标
- `unproject(point_2d)`：
  - 输入：`(N, 2)`，像素坐标
  - 输出：`(N, 3)`，单位方向向量

## 注意事项

- 输入需为 `numpy.ndarray`，并保证形状正确。
- 部分模型对参数有范围约束（如 `alpha`、`beta`），不满足会抛出 `ValueError`。
- 代码中已使用 `1e-12` 进行除零保护，但极端输入仍建议在上层做数据过滤。
