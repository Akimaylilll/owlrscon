# owlrscon

[中文说明](README.zh.md)

**Windows · Linux · macOS** — Turn overlapping aerial photos into a textured 3D model and a true orthophoto. Built in Rust with [CubeCL](https://github.com/tracel-ai/cubecl).

## Platform support

| Platform | Default GPU backend (`wgpu`) | Optional CUDA |
| --- | --- | --- |
| Windows | NVIDIA, AMD, Intel | NVIDIA |
| Linux | NVIDIA, AMD, Intel | NVIDIA |
| macOS | Apple Silicon via Metal | Unavailable |

`wgpu` is the best-tested backend. CUDA and the CPU fallback have seen less testing.

CubeCL lets the same GPU kernels run across graphics APIs. The pipeline detects available memory and adjusts concurrency to fit the memory budget. On Apple Silicon, the CPU and GPU share system memory.

## Sample reconstruction

Of **101 aerial photos**, 96 were registered. The model below is rendered from `out/mesh_textured.glb`. The point clouds and shaded mesh use the same viewing angle.

![Textured model of the village and surrounding fields](docs/textured_mesh.png)

| Sparse cloud · red dots mark cameras | Dense cloud | Shaded mesh |
| --- | --- | --- |
| ![Sparse cloud](docs/sfm_sparse.png) | ![Dense cloud](docs/mvs_dense.png) | ![Mesh](docs/mesh.png) |

| Stage | Output in `out/` | Sample result |
| --- | --- | --- |
| Incremental SfM and bundle adjustment | `camera_poses.json`, `sparse.ply` | 4,087 scene points and 96 camera positions |
| Multi-view depth estimation and fusion | `dense.ply` | 10,820,321 points |
| Surface reconstruction | `mesh.obj` | 1,282,126 vertices and 2,559,311 triangles |
| UV texture mapping | `mesh_textured.glb` | 648 MB, 24 embedded textures |
| True orthophoto | `ortho.tif` | 6,800 × 9,412 pixels, 192 MB |

<details>
<summary>View the true orthophoto (downsampled from out/ortho.tif)</summary>

![True orthophoto](docs/ortho.png)

</details>

## Quick start

Install Rust with edition 2024 support, place your photos in `images/`, then run the full pipeline from the project root.

```bash
cargo run --release -- -dir=./images -out=./out -stage=all
```

## Running individual stages

The pipeline extracts SIFT features, matches image pairs and links observations across views before estimating camera poses. Use `-stage` to choose how far to run. The default is `mvs`.

| Stage | When to use it |
| --- | --- |
| `features`, `matches`, `tracks`, `coverage` | Inspect feature matching or image coverage before reconstruction. |
| `sfm`, `cheap_ortho` | Check camera poses or generate `ortho_cheap.png` from sparse points without waiting for MVS. |
| `mvs`, `mesh` | Stop at the dense cloud or triangle mesh. |
| `texture`, `ortho`, `all` | Generate the textured model, true orthophoto or both. |

The pipeline reuses up-to-date outputs. Use `-force` to recompute stages or `-first_octave` to change the starting SIFT octave (default `0`).

```bash
# Quick orthophoto from the sparse reconstruction
cargo run --release -- -stage=cheap_ortho

# Rebuild the mesh from an existing out/dense.ply
cargo run --release -- -from_dense -stage=mesh
```

## Alternative backends

```bash
# NVIDIA CUDA
cargo run --release --no-default-features --features cuda -- -stage=all

# CPU
cargo run --release --no-default-features --features cpu -- -stage=all
```

> Under active development. Accuracy has not been validated for professional surveying.

[BSD 3-Clause License](LICENSE) · Developed with assistance from Claude.
