# owlrscon

[English](README.md)

**支持 Windows、Linux 和 macOS**。用一组有重叠区域的航拍照片，自动生成带纹理的三维模型和真正射影像。项目基于 Rust 和 [CubeCL](https://github.com/tracel-ai/cubecl) 开发。

## 平台支持

| 平台 | 默认 GPU 后端（`wgpu`） | 可选 CUDA 后端 |
| --- | --- | --- |
| Windows | NVIDIA、AMD、Intel | NVIDIA |
| Linux | NVIDIA、AMD、Intel | NVIDIA |
| macOS | Apple Silicon（Metal） | 不支持 |

推荐使用测试最充分的 `wgpu`。CUDA 和纯 CPU 后端的测试较少。

通过 CubeCL，同一套 GPU 内核可以在不同图形 API 上运行。程序会探测可用显存，根据内存预算调整并发量。Apple Silicon 使用 CPU 和 GPU 共享的统一内存。

## 重建示例

本组数据共 **101 张航拍照片**，其中 96 张成功定位。下图直接从 `out/mesh_textured.glb` 渲染，点云和网格预览采用相同视角，方便对比。

![村庄与农田的三维纹理模型](docs/textured_mesh.png)

| 稀疏点云（红点为相机位置） | 稠密点云 | 网格明暗渲染 |
| --- | --- | --- |
| ![稀疏点云](docs/sfm_sparse.png) | ![稠密点云](docs/mvs_dense.png) | ![三角网格](docs/mesh.png) |

| 重建阶段 | `out/` 下的输出文件 | 本组数据 |
| --- | --- | --- |
| 增量式 SfM 与光束法平差 | `camera_poses.json`、`sparse.ply` | 4,087 个场景点、96 个相机位置 |
| 多视角深度估计与融合 | `dense.ply` | 10,820,321 个点 |
| 表面重建 | `mesh.obj` | 1,282,126 个顶点、2,559,311 个三角面 |
| UV 纹理映射 | `mesh_textured.glb` | 648 MB，内嵌 24 张纹理 |
| 真正射影像 | `ortho.tif` | 6,800 × 9,412 像素，192 MB |

<details>
<summary>展开查看真正射影像（由 out/ortho.tif 缩小生成）</summary>

![真正射影像](docs/ortho.png)

</details>

## 快速开始

安装支持 2024 版语言特性的 Rust 工具链，将航拍照片放入 `images/`，在项目根目录运行完整流程。

```bash
cargo run --release -- -dir=./images -out=./out -stage=all
```

## 分阶段运行

程序先提取 SIFT 特征，完成影像配对匹配并建立多视角特征轨迹，再估计相机位姿。用 `-stage` 指定目标阶段，默认运行到 `mvs`。

| 阶段 | 适用场景 |
| --- | --- |
| `features`、`matches`、`tracks`、`coverage` | 检查特征提取、匹配、轨迹或影像覆盖情况。 |
| `sfm`、`cheap_ortho` | 检查相机位姿，或直接用稀疏点云生成 `ortho_cheap.png`，无需等待稠密重建。 |
| `mvs`、`mesh` | 生成稠密点云或三角网格后停止。 |
| `texture`、`ortho`、`all` | 分别生成纹理模型、真正射影像，或同时生成两者。 |

程序会复用已是最新的重建结果。可用 `-force` 强制重算，用 `-first_octave` 调整 SIFT 起始倍频程（默认 `0`）。

```bash
# 从稀疏重建结果快速生成正射预览
cargo run --release -- -stage=cheap_ortho

# 从已有的 out/dense.ply 重建网格
cargo run --release -- -from_dense -stage=mesh
```

## 切换计算后端

```bash
# NVIDIA CUDA
cargo run --release --no-default-features --features cuda -- -stage=all

# CPU
cargo run --release --no-default-features --features cpu -- -stage=all
```

> 项目仍在开发中，重建精度尚未经过专业测绘验证。

[BSD 3-Clause 许可证](LICENSE) · 使用 Claude 辅助开发。
