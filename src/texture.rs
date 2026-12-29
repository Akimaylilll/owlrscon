//! 给 Urban 网格贴真实图像：UV 图集（atlas）+ 深度图遮挡剔除。
//!
//! 输入：Urban 网格顶点/三角形（世界坐标）+ camera_poses.json + 全分辨率原图 +
//! MVS 深度图缓存（cache/mvs_dm/{si}.bin）。
//! 输出：`{prefix}.glb`（单一二进制 glTF 2.0，网格 + 内嵌图集纹理）。
//!
//! 先逐相机做可见性检查并保留候选视角，再拟合墙面并分配共享纹理块。
//! 逐张读取全分辨率照片，将整段立面和剩余的独立三角形写入分页图集。

mod charts;
pub(crate) mod facade;
use std::fs;

use image::{RgbImage, imageops::FilterType};
use nalgebra::{Matrix3, Vector3};

/// 每个三角形图集 patch 的最小/最大边长（纹素，不含 margin）。
const MIN_PATCH: u32 = 8;
const MAX_PATCH: u32 = 64;
/// patch 之间的间隔（纹素），避免双线性采样时相邻 patch 串色。
const PATCH_MARGIN: u32 = 2;
/// patch 内部三角形到边界的最小留白（纹素），避免贴到填充色边缘。
const PATCH_INSET: u32 = 1;
/// 图集长边上限与总面积预算（纹素数）。超过预算会自动缩小全局贴图尺度。
const ATLAS_MAX_SIDE: u32 = 4096;
const ATLAS_TARGET: f64 = (ATLAS_MAX_SIDE as f64) * (ATLAS_MAX_SIDE as f64);
/// 全局贴图尺度（1.0 = 投影面积 1:1 出图；总面积超预算时自动缩小以适配）。
const TEX_SCALE: f64 = 1.0;
/// 遮挡测试：顶点深度显著大于深度图记录值（近处有遮挡物）即判定被遮挡。
/// 按深度留出 1% 和 30 cm 的误差，避免跨楼层取色。
const OCC_TOL_REL: f64 = 0.01;
const OCC_TOL_ABS: f64 = 0.3;
/// 与 MVS 融合一致的置信度阈值：cost 低于此的深度图像素视为未知，跳过遮挡测试。
const COST_MIN: f32 = 0.6;
/// 视锥边界留白（像素）：顶点离图像边缘太近视为不可靠（避免取到图像外）。
const FRUSTUM_BORDER: f64 = 2.0;
/// 每台相机的白平衡/曝光增益上下限（把各相机亮度归一到全局平均，抑制相邻相机接缝）。
const GAIN_MIN: f64 = 0.5;
const GAIN_MAX: f64 = 2.0;

/// 纹理贴图用的相机：世界→相机位姿 + 全分辨率内参 + 原图路径。
#[derive(Clone)]
pub(crate) struct Cam {
    pub(crate) r: Matrix3<f64>,
    t: Vector3<f64>,
    pub(crate) center: Vector3<f64>,
    pub(crate) f: f64,
    pub(crate) cx: f64,
    pub(crate) cy: f64,
    pub(crate) path: String,
    pub(crate) w: u32,
    pub(crate) h: u32,
}

/// 每个三角形的视角分配结果。
struct FaceAssign {
    cam: Option<usize>,
    /// 入射角余弦（法向·视线），越大越正对。
    score: f64,
    /// 所选相机内的投影像素坐标（三顶点）。
    proj: [[f64; 2]; 3],
    /// 所选相机内的投影像素面积。
    area: f64,
}

/// 世界点投影到相机：返回 (像素 u, 像素 v, 深度 z)。
#[inline]
fn project(c: &Cam, p: &Vector3<f64>) -> (f64, f64, f64) {
    let x = c.r * p + c.t;
    let u = c.f * x.x / x.z + c.cx;
    let v = c.f * x.y / x.z + c.cy;
    (u, v, x.z)
}

/// 投影三角形的像素面积（2D 叉积的一半）。
fn tri_area_px(p: &[[f64; 2]; 3]) -> f64 {
    let ax = p[1][0] - p[0][0];
    let ay = p[1][1] - p[0][1];
    let bx = p[2][0] - p[0][0];
    let by = p[2][1] - p[0][1];
    (ax * by - ay * bx).abs() * 0.5
}

/// 从 camera_poses.json 加载相机（与 mvs.rs 一致：feature-res f/cx/cy → 全分辨率）。
pub(crate) fn load_cams(paths: &[String], poses_path: &str) -> Result<Vec<Cam>, String> {
    let s = fs::read_to_string(poses_path).map_err(|e| format!("camera_poses.json: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&s).map_err(|e| e.to_string())?;
    let poses = v["poses"].as_array().ok_or("no poses array")?;
    if poses.len() < 2 {
        return Err("need >=2 cameras".into());
    }

    let first_img = image::open(&paths[0]).map_err(|e| e.to_string())?;
    let (ow, oh) = (first_img.width(), first_img.height());
    let (fw, fh) = crate::imgproc::feature_dimensions(ow, oh);
    let sx = ow as f64 / fw as f64;
    let sy = oh as f64 / fh as f64;
    // 与 mvs.rs 完全一致：f 逐相机（feature-res → 全分辨率），cx/cy 取 poses[0] 全局值。
    let f_default = ow.max(oh) as f64;
    let cx_full = poses[0]["cx"].as_f64().unwrap_or(ow as f64 / 2.0) * sx;
    let cy_full = poses[0]["cy"].as_f64().unwrap_or(oh as f64 / 2.0) * sy;

    let mut cams = Vec::with_capacity(poses.len());
    for pv in poses {
        let fname = pv["image"].as_str().unwrap();
        let img_idx = paths
            .iter()
            .position(|p| p.contains(fname))
            .ok_or_else(|| format!("image '{fname}' not in dir"))?;
        let ra = pv["R"].as_array().ok_or("R missing")?;
        let ta = pv["t"].as_array().ok_or("t missing")?;
        let f_full = pv["f"].as_f64().unwrap_or(f_default) * sx;
        let r = Matrix3::new(
            ra[0][0].as_f64().unwrap(),
            ra[0][1].as_f64().unwrap(),
            ra[0][2].as_f64().unwrap(),
            ra[1][0].as_f64().unwrap(),
            ra[1][1].as_f64().unwrap(),
            ra[1][2].as_f64().unwrap(),
            ra[2][0].as_f64().unwrap(),
            ra[2][1].as_f64().unwrap(),
            ra[2][2].as_f64().unwrap(),
        );
        let t = Vector3::new(
            ta[0].as_f64().unwrap(),
            ta[1].as_f64().unwrap(),
            ta[2].as_f64().unwrap(),
        );
        let center = -r.transpose() * t;
        cams.push(Cam {
            r,
            t,
            center,
            f: f_full,
            cx: cx_full,
            cy: cy_full,
            path: paths[img_idx].clone(),
            w: ow,
            h: oh,
        });
    }
    Ok(cams)
}

/// 只读深度图缓存的前 n 个 f32（depth）与第 4n 起 n 个 f32（cost），跳过法向，节省内存。
pub(crate) fn read_depth_cost(si: usize, n: usize, dm_dir: &str) -> Option<(Vec<f32>, Vec<f32>)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = fs::File::open(format!("{}/{}.bin", dm_dir, si)).ok()?;
    if f.metadata().ok()?.len() != n as u64 * 20 {
        return None;
    }
    let mut dbuf = vec![0u8; n * 4];
    f.read_exact(&mut dbuf).ok()?;
    // 布局：depth(n) + normal(3n) + cost(n)，cost 从第 4n 个 f32（字节 16n）起。
    f.seek(SeekFrom::Start((4 * n * 4) as u64)).ok()?;
    let mut cbuf = vec![0u8; n * 4];
    f.read_exact(&mut cbuf).ok()?;
    Some((bytes_to_f32(&dbuf), bytes_to_f32(&cbuf)))
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// 双线性采样（坐标已 clamp 到 [0, w-1]×[0, h-1]）。
fn sample_rgb(img: &RgbImage, x: f64, y: f64) -> [u8; 3] {
    let w = img.width() as f64;
    let h = img.height() as f64;
    let x = x.clamp(0.0, w - 1.0);
    let y = y.clamp(0.0, h - 1.0);
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let x0i = x0 as u32;
    let y0i = y0 as u32;
    let x1i = (x0i + 1).min(img.width() - 1);
    let y1i = (y0i + 1).min(img.height() - 1);
    let p00 = img.get_pixel(x0i, y0i);
    let p10 = img.get_pixel(x1i, y0i);
    let p01 = img.get_pixel(x0i, y1i);
    let p11 = img.get_pixel(x1i, y1i);
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let mut out = [0u8; 3];
    for c in 0..3 {
        let top = lerp(p00[c] as f64, p10[c] as f64, fx);
        let bot = lerp(p01[c] as f64, p11[c] as f64, fx);
        out[c] = lerp(top, bot, fy).round() as u8;
    }
    out
}

/// 应用每相机白平衡/曝光增益（逐通道相乘并截断）。
#[inline]
fn apply_gain(rgb: [u8; 3], gain: [f64; 3]) -> [u8; 3] {
    let mut out = [0u8; 3];
    for c in 0..3 {
        out[c] = ((rgb[c] as f64) * gain[c]).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// 一张 RGB 图的逐通道平均色（确定性下采样统计，最多约 1M 像素，均值不受影响）。
fn mean_color(img: &RgbImage) -> [f64; 3] {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w * h;
    let step = (n / 1_000_000).max(1);
    let mut acc = [0.0f64; 3];
    let mut cnt = 0u64;
    let mut i = 0usize;
    while i < n {
        let p = img.get_pixel((i % w) as u32, (i / w) as u32);
        acc[0] += p[0] as f64;
        acc[1] += p[1] as f64;
        acc[2] += p[2] as f64;
        cnt += 1;
        i += step;
    }
    let cnt = cnt.max(1) as f64;
    [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt]
}

/// 解析 mesh.rs 写出的 OBJ（`v x y z [r g b]` / `f a b c`），返回 (顶点, 三角形)。
/// 贴图模块只消费 mesh.obj 这个磁盘产物，与 mesh.rs 内部实现解耦。
fn load_mesh_obj(path: &str) -> Option<(Vec<Vector3<f64>>, Vec<[usize; 3]>)> {
    let s = fs::read_to_string(path).ok()?;
    let mut verts: Vec<Vector3<f64>> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for line in s.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("v ") {
            let mut it = rest.split_whitespace();
            let x: f64 = it.next()?.parse().ok()?;
            let y: f64 = it.next()?.parse().ok()?;
            let z: f64 = it.next()?.parse().ok()?;
            verts.push(Vector3::new(x, y, z));
        } else if let Some(rest) = t.strip_prefix("f ") {
            let mut idx = [0usize; 3];
            let mut ok = true;
            for (k, tok) in rest.split_whitespace().take(3).enumerate() {
                // 面顶点引用可能是 "v"、"v/vt"、"v//vn"、"v/vt/vn"，只取第一个字段。
                let v = tok.split('/').next().unwrap_or(tok);
                match v.parse::<usize>() {
                    Ok(n) if n >= 1 => idx[k] = n - 1,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                tris.push(idx);
            }
        }
    }
    if verts.is_empty() || tris.is_empty() {
        return None;
    }
    Some((verts, tris))
}

/// 贴图独立入口：读取 mesh.obj（网格阶段产物）+ camera_poses.json + 原图 + MVS 深度图，
/// 写出 `mesh_textured.glb`。与 MVS 管线解耦，只消费其磁盘产物。
pub fn run_texture(paths: &[String], out: &crate::types::Paths) {
    let Some((verts, tris)) = load_mesh_obj(&out.mesh_obj()) else {
        eprintln!("  [texture] mesh.obj 不存在或为空，请先跑 -stage=mesh 生成网格");
        return;
    };
    texture_mesh(paths, &verts, &tris, out);
}

// Adjacent wall strips share a viewing direction even on a stair-stepped grid.
// Average only across a vertical edge, never across the roof/wall boundary.
fn wall_directions(tris: &[[usize; 3]], normals: &[Vector3<f64>]) -> Vec<Vector3<f64>> {
    let mut result = normals.to_vec();
    let mut walls = Vec::new();
    let mut links = std::collections::HashMap::new();
    for (i, n) in normals.iter().enumerate() {
        if n.z.abs() > 0.15 * n.norm() || n.norm_squared() < 1e-16 {
            continue;
        }
        walls.push(i);
        for k in 0..3 {
            let a = tris[i][k];
            let b = tris[i][(k + 1) % 3];
            links.insert((a, b), i);
        }
    }
    let neighbors: Vec<_> = walls
        .iter()
        .map(|&i| {
            let t = tris[i];
            [0, 1, 2].map(|k| links.get(&(t[(k + 1) % 3], t[k])).copied().unwrap_or(i))
        })
        .collect();
    let mut updates = vec![Vector3::zeros(); walls.len()];
    for _ in 0..20 {
        for (idx, &i) in walls.iter().enumerate() {
            let mut sum = result[i];
            for &j in &neighbors[idx] {
                if j != i
                    && result[i].dot(&result[j]) >= -0.25 * result[i].norm() * result[j].norm()
                {
                    sum += result[j];
                }
            }
            updates[idx] = sum.try_normalize(1e-10).unwrap_or(result[i]) * normals[i].norm();
        }
        for (idx, &i) in walls.iter().enumerate() {
            result[i] = updates[idx];
        }
    }
    result
}

// Smooth camera labels over shared edges. Only consider views that passed the
// per-face visibility test; never transfer a neighbour's UV coordinates.
#[derive(Clone, Copy)]
struct Choices([(f32, u32); 6]);
impl Choices {
    fn add(&mut self, ci: usize, score: f64) {
        let mut entry = (score as f32, ci as u32);
        for item in &mut self.0 {
            if entry.0 > item.0 {
                std::mem::swap(item, &mut entry);
            }
        }
    }
}

fn regularize(
    cams: &[Cam],
    verts: &[Vector3<f64>],
    tris: &[[usize; 3]],
    normals: &[Vector3<f64>],
    opts: &[Choices],
    strict: &[bool],
    assign: &mut [FaceAssign],
) {
    let mut adj = vec![[usize::MAX; 3]; tris.len()];
    let mut edges = std::collections::HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            if let Some((j, h)) = edges.remove(&key) {
                let other: Vector3<f64> = normals[j];
                if normals[i].dot(&other) > 0.45 * normals[i].norm() * other.norm() {
                    adj[i][k] = j;
                    adj[j][h] = i;
                }
            } else {
                edges.insert(key, (i, k));
            }
        }
    }
    drop(edges);
    // Prefer a camera supported by a continuous stretch of wall. Propagate
    // scores only through faces for which that camera is a viable candidate.
    let walls: Vec<_> = (0..tris.len())
        .filter(|&i| normals[i].z.abs() < 0.3 * normals[i].norm())
        .collect();
    let mut index = vec![usize::MAX; tris.len()];
    for (j, &i) in walls.iter().enumerate() {
        index[i] = j;
    }
    let mut support = vec![[0f32; 6]; walls.len()];
    let mut next = support.clone();
    for _ in 0..8 {
        for (j, &i) in walls.iter().enumerate() {
            for (k, &(_, id)) in opts[i].0.iter().enumerate() {
                if id == u32::MAX {
                    break;
                }
                let mut value = 0.;
                let mut n = 0;
                for &f in &adj[i] {
                    if f == usize::MAX || index[f] == usize::MAX {
                        continue;
                    }
                    n += 1;
                    if let Some(r) = opts[f].0.iter().position(|&(_, ci)| ci == id) {
                        value += 0.25 * (1. - 0.12 * r as f32) + 0.75 * support[index[f]][r];
                    }
                }
                next[j][k] = value / n.max(1) as f32;
            }
        }
        std::mem::swap(&mut support, &mut next);
    }
    drop(next);
    let mut labels: Vec<_> = assign.iter().map(|a| a.cam).collect();
    let seams = |labels: &[Option<usize>]| {
        adj.iter()
            .enumerate()
            .map(|(i, n)| {
                n.iter()
                    .filter(|&&j| j < i && labels[i] != labels[j])
                    .count()
            })
            .sum::<usize>()
    };
    let before = seams(&labels);
    let wall_seams = |labels: &[Option<usize>]| {
        walls
            .iter()
            .map(|&i| {
                adj[i]
                    .iter()
                    .filter(|&&j| j < i && index[j] != usize::MAX && labels[i] != labels[j])
                    .count()
            })
            .sum::<usize>()
    };
    let initial = wall_seams(&labels);
    for pass in 0..6 {
        let mut changes = 0;
        for k in 0..labels.len() {
            let i = if pass % 2 == 0 {
                k
            } else {
                labels.len() - 1 - k
            };
            let mut best = f32::NEG_INFINITY;
            let mut label = labels[i];
            for (slot, &(score, id)) in opts[i].0.iter().enumerate() {
                if id == u32::MAX {
                    break;
                }
                let cam = Some(id as usize);
                let n = adj[i]
                    .iter()
                    .filter(|&&j| j != usize::MAX && labels[j] == cam)
                    .count();
                let continuity = if index[i] != usize::MAX {
                    0.48 * support[index[i]][slot]
                } else {
                    0.
                };
                let value = score + 0.12 * n as f32 + continuity;
                if value > best {
                    label = cam;
                    best = value;
                }
            }
            if labels[i] != label {
                labels[i] = label;
                changes += 1;
            }
        }
        if changes == 0 {
            break;
        }
    }
    facade::sections(&adj, normals, opts, &mut labels, strict);
    println!(
        "  camera seams on compatible faces: {} -> {}",
        before,
        seams(&labels)
    );
    println!("  wall seams: {initial} -> {}", wall_seams(&labels));
    for (i, a) in assign.iter_mut().enumerate() {
        if labels[i] == a.cam {
            continue;
        }
        if let Some(ci) = labels[i] {
            a.cam = Some(ci);
            a.proj = tris[i].map(|v| {
                let (x, y, _) = project(&cams[ci], &verts[v]);
                [x, y]
            });
            a.area = tri_area_px(&a.proj);
        }
    }
}

// Depth from the actual mesh catches eaves and adjacent buildings that have
// missing or unreliable MVS depth. Rasterize at half image resolution.
fn visibility(cam: &Cam, verts: &[Vector3<f64>], tris: &[[usize; 3]]) -> Vec<f32> {
    let w = cam.w.div_ceil(2) as usize;
    let h = cam.h.div_ceil(2) as usize;
    let mut z = vec![f32::INFINITY; w * h];
    let xy: Vec<_> = verts
        .iter()
        .map(|v| {
            let (x, y, d) = project(cam, v);
            (x * 0.5, y * 0.5, d)
        })
        .collect();
    for t in tris {
        let [(x, y, d), (u, v, e), (a, b, f)] = t.map(|i| xy[i]);
        if d.min(e).min(f) <= 0. {
            continue;
        }
        let x0 = x.min(u).min(a).ceil() as usize;
        let y0 = y.min(v).min(b).ceil() as usize;
        let x1 = (x.max(u).max(a) as usize).min(w - 1);
        let y1 = (y.max(v).max(b) as usize).min(h - 1);
        if x0 > x1 || y0 > y1 || x.max(u).max(a) < 0. || y.max(v).max(b) < 0. {
            continue;
        }
        let det = (u - x) * (b - y) - (v - y) * (a - x);
        if det.abs() < 1e-8 {
            continue;
        }
        for j in y0..=y1 {
            for i in x0..=x1 {
                let r = ((i as f64 - x) * (b - y) - (j as f64 - y) * (a - x)) / det;
                let s = ((j as f64 - y) * (u - x) - (i as f64 - x) * (v - y)) / det;
                if r >= 0. && s >= 0. && r + s <= 1. {
                    let depth = (1. / ((1. - r - s) / d + r / e + s / f)) as f32;
                    z[j * w + i] = z[j * w + i].min(depth);
                }
            }
        }
    }
    z
}

// Use neighbouring wall colours as a low-frequency reference. Keep photograph
// detail where the view is reliable; do not project occluders onto blind walls.
fn balance_facades(
    verts: &[Vector3<f64>],
    tris: &[[usize; 3]],
    normals: &[Vector3<f64>],
    cams: &[Cam],
    assign: &[FaceAssign],
    strict: &[bool],
    ox: &[u32],
    oy: &[u32],
    side: &[u32],
    width: usize,
    atlas: &mut [u8],
) {
    type C = Vector3<f32>;
    let mut walls = Vec::new();
    for (i, &t) in tris.iter().enumerate() {
        if side[i] == 0 || !facade::wall(normals[i]) {
            continue;
        }
        let Some(ci) = assign[i].cam else { continue };
        let center = (verts[t[0]] + verts[t[1]] + verts[t[2]]) / 3.;
        let inc = normals[i]
            .normalize()
            .dot(&(cams[ci].center - center).normalize());
        let quality = if strict[i] {
            ((inc - 0.035) / 0.14).clamp(0., 1.) as f32
        } else {
            0.
        };
        let mut mean = C::zeros();
        let mut count = 0.;
        let n = side[i] as usize;
        for y in 1..n - 1 {
            for x in 1..n - y {
                let p = 3 * ((oy[i] as usize + y) * width + ox[i] as usize + x);
                mean += C::new(atlas[p] as f32, atlas[p + 1] as f32, atlas[p + 2] as f32);
                count += 1.;
            }
        }
        walls.push((i, quality, mean / count));
    }
    println!(
        "  individual facade patches: {} triangles, {} without a verified view",
        walls.len(),
        walls.iter().filter(|(i, _, _)| !strict[*i]).count()
    );
    let mut colors: Vec<_> = walls.iter().map(|&(_, q, c)| (c, q)).collect();
    let mut sums = vec![(C::zeros(), 0f32); verts.len()];
    for _ in 0..10 {
        sums.fill((C::zeros(), 0.));
        for (&(i, _, _), &(c, w)) in walls.iter().zip(&colors) {
            for v in tris[i] {
                sums[v].0 += c * w;
                sums[v].1 += w;
            }
        }
        for (&(i, q, original), dst) in walls.iter().zip(&mut colors) {
            let mut val = C::zeros();
            let mut weight = 0.;
            for v in tris[i] {
                val += sums[v].0;
                weight += sums[v].1;
            }
            if weight > 0. {
                let retain = 0.10 * q;
                *dst = (
                    val / weight * (1. - retain) + original * retain,
                    q.max(0.45),
                );
            }
        }
    }
    for (&(i, q, mean), &(smooth, w)) in walls.iter().zip(&colors) {
        if w == 0. {
            continue;
        }
        let corners = tris[i].map(|v| {
            if sums[v].1 > 0. {
                sums[v].0 / sums[v].1
            } else {
                smooth
            }
        });
        let n = side[i] as usize;
        let span = (n - 2) as f32;
        let difference = (mean - smooth).norm();
        // Reduce contrast when a grazing view samples a different object.
        let detail = q * (1.19 - difference / 360.).clamp(0.70, 1.);
        let keep = detail * (1.08 - difference / 290.).clamp(0.55, 0.96);
        for y in 0..n {
            for x in 0..n {
                let v = ((y as f32 - 0.5) / span).clamp(0., 1.);
                let u = ((x as f32 - 0.5) / span).clamp(0., 1. - v);
                let base = corners[0] * (1. - u - v) + corners[1] * u + corners[2] * v;
                let p = 3 * ((oy[i] as usize + y) * width + ox[i] as usize + x);
                for k in 0..3 {
                    let residual = atlas[p + k] as f32 - mean[k];
                    atlas[p + k] = (base[k] * (1. - keep) + mean[k] * keep + detail * residual)
                        .round()
                        .clamp(0., 255.) as u8;
                }
            }
        }
    }
}

fn texture_mesh(
    paths: &[String],
    verts: &[Vector3<f64>],
    tris: &[[usize; 3]],
    out: &crate::types::Paths,
) {
    let nt = tris.len();
    if nt == 0 || verts.is_empty() {
        println!("  [texture] 空网格，跳过纹理贴图");
        return;
    }

    let cams = match load_cams(paths, &out.camera_poses_json()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("  [texture] 无法加载相机: {e}，跳过纹理贴图");
            return;
        }
    };
    let nc = cams.len();

    println!("\n===== Texturing mesh with {} cameras =====", nc);

    // 预计算每个三角形的质心与几何法向。
    let mut centroids = Vec::with_capacity(nt);
    let mut normals = Vec::with_capacity(nt);
    for t in tris {
        let a = verts[t[0]];
        let b = verts[t[1]];
        let c = verts[t[2]];
        centroids.push((a + b + c) / 3.0);
        normals.push((b - a).cross(&(c - a)));
    }

    let mut projection = facade::projection_mesh(verts, tris, &normals);
    let fixed = facade::smooth_setbacks(verts, tris, &normals, &mut projection);
    let originals = &normals;
    let mut projected_normals = normals.clone();
    for (i, t) in tris.iter().enumerate() {
        if !facade::wall(normals[i]) {
            continue;
        }
        let [a, b, c] = t.map(|v| projection[v]);
        let n = (b - a).cross(&(c - a));
        if n.norm_squared() > 1e-16 {
            projected_normals[i] = n;
            centroids[i] = (a + b + c) / 3.;
        }
    }
    let normals = &projected_normals;
    let directions = wall_directions(tris, normals);
    // ---- 第一趟：逐相机选最佳视角 + 深度图遮挡测试（多数票，宽松容差） ----
    let mut assign: Vec<FaceAssign> = (0..nt)
        .map(|_| FaceAssign {
            cam: None,
            score: -1.0,
            proj: [[0.0; 2]; 3],
            area: 0.0,
        })
        .collect();

    // 诊断：每个面在「任一台相机」下是否通过过视锥（用于归类未分配原因）。
    let mut seen_frustum = vec![false; nt]; // 通过视锥（含深度>0）
    let mut choices = vec![Choices([(-1., u32::MAX); 6]); nt];
    let mut cams_no_depth = 0usize;

    for ci in 0..nc {
        let cam = &cams[ci];
        let n_px = (cam.w as usize) * (cam.h as usize);
        let Some((depth, cost)) = read_depth_cost(ci, n_px, &out.mvs_dm_dir()) else {
            cams_no_depth += 1; // 该相机无深度图，跳过
            continue;
        };
        let w = cam.w as f64;
        let h = cam.h as f64;
        let wu = cam.w as usize;
        let visible = visibility(cam, &projection, tris);

        for ti in 0..nt {
            let centroid = centroids[ti];
            let nrm = normals[ti];
            let verts = if facade::wall(originals[ti]) {
                projection.as_slice()
            } else {
                verts
            };
            let to_cam = cam.center - centroid;
            let dist = to_cam.norm();
            if dist <= 1e-9 {
                continue;
            }
            let inc = nrm.normalize().dot(&(to_cam / dist));
            if !inc.is_finite() || inc <= 0.0 {
                continue;
            }

            // 投影三顶点，要求全部在视锥内且深度 > 0。
            let mut proj = [[0.0f64; 2]; 3];
            let mut deps = [0.0f64; 3];
            let mut in_frustum = true;
            for k in 0..3 {
                let (u, v, d) = project(cam, &verts[tris[ti][k]]);
                if d <= 0.0
                    || u < FRUSTUM_BORDER
                    || v < FRUSTUM_BORDER
                    || u > w - FRUSTUM_BORDER
                    || v > h - FRUSTUM_BORDER
                {
                    in_frustum = false;
                    break;
                }
                proj[k] = [u, v];
                deps[k] = d;
            }
            if !in_frustum {
                continue;
            }
            seen_frustum[ti] = true;

            // 两个采样点被挡时放弃，容忍单个边缘噪点。
            let (cu, cv, cd) = project(cam, &centroid);
            let surface =
                visible[(cv * 0.5).round() as usize * wu.div_ceil(2) + (cu * 0.5).round() as usize];
            if cd > surface as f64 + 0.45 {
                continue;
            }
            let wall = facade::wall(nrm);
            if wall && inc < 0.095 {
                continue;
            }
            let mut occ_count = 0usize;
            for k in 0..4 {
                let (u, v, d) = if k < 3 {
                    if wall {
                        // Sample inside the face, not on the roof or street seam.
                        let q = centroid * 0.35 + verts[tris[ti][k]] * 0.65;
                        project(cam, &q)
                    } else {
                        (proj[k][0], proj[k][1], deps[k])
                    }
                } else {
                    (cu, cv, cd)
                };
                let xi = u.round() as i64;
                let yi = v.round() as i64;
                if xi < 0 || yi < 0 || xi >= cam.w as i64 || yi >= cam.h as i64 {
                    occ_count += 1;
                    continue;
                }
                if wall
                    && d > visible
                        [(v * 0.5).round() as usize * wu.div_ceil(2) + (u * 0.5).round() as usize]
                        as f64
                        + 0.4
                {
                    occ_count += 1;
                    continue;
                }
                let di = (yi as usize) * wu + xi as usize;
                let dm = depth[di];
                if dm > 0.0
                    && cost[di] >= COST_MIN
                    && d > dm as f64 * (1.0 + OCC_TOL_REL) + OCC_TOL_ABS
                {
                    occ_count += 1;
                }
            }
            if occ_count >= 2 {
                continue;
            }

            let area = tri_area_px(&proj);
            // Prefer near-nadir images on roofs to limit relief displacement;
            // for walls retain oblique views. Penalize partial occlusions.
            let up = nrm.z.abs() / nrm.norm();
            let inc = if wall {
                directions[ti].normalize().dot(&(to_cam / dist)) * 0.65 + inc * 0.35
            } else {
                inc + (to_cam.z / dist - inc) * 0.85 * up.powi(2)
            } - 0.05 * occ_count as f64;
            choices[ti].add(ci, inc);
            let better = match assign[ti].cam {
                None => true,
                Some(_) => {
                    if inc > assign[ti].score + 1e-3 {
                        true
                    } else if (inc - assign[ti].score).abs() <= 1e-3 && area > assign[ti].area {
                        true
                    } else {
                        false
                    }
                }
            };
            if better {
                assign[ti] = FaceAssign {
                    cam: Some(ci),
                    score: inc,
                    proj,
                    area,
                };
            }
        }
    }

    let strict: Vec<_> = assign
        .iter()
        .map(|a| a.cam.is_some() || cams_no_depth == nc)
        .collect();
    let assigned = assign.iter().filter(|a| a.cam.is_some()).count();

    // ---- 第二趟：兜底 —— 对第一趟未分配的面，去掉遮挡测试再选一次（只看视锥）。
    // 兜底保证「至少被一台相机看到」的面都能贴上。
    let mut fallback = 0usize;
    for ti in 0..nt {
        if assign[ti].cam.is_some() {
            continue;
        }
        let mut best: Option<(usize, f64, f64, [[f64; 2]; 3])> = None;
        for ci in 0..nc {
            let cam = &cams[ci];
            let to_cam = cam.center - centroids[ti];
            let dist = to_cam.norm();
            if dist <= 1e-9 {
                continue;
            }
            let verts = if facade::wall(originals[ti]) {
                projection.as_slice()
            } else {
                verts
            };
            let cosine = directions[ti].normalize().dot(&(to_cam / dist));
            // 无可靠深度时仍优先正面，背面仅在没有正面照片时使用。
            let inc = if cosine > 0.0 {
                1.0 + cosine
            } else {
                cosine.abs()
            };
            let mut proj = [[0.0f64; 2]; 3];
            let mut ok = true;
            for k in 0..3 {
                let (u, v, d) = project(cam, &verts[tris[ti][k]]);
                if d <= 0.0
                    || u < FRUSTUM_BORDER
                    || v < FRUSTUM_BORDER
                    || u > cam.w as f64 - FRUSTUM_BORDER
                    || v > cam.h as f64 - FRUSTUM_BORDER
                {
                    ok = false;
                    break;
                }
                proj[k] = [u, v];
            }
            if !ok {
                continue;
            }
            let area = tri_area_px(&proj);
            choices[ti].add(ci, inc);
            let better = match best {
                None => true,
                Some((_, bs, ba, _)) => {
                    if inc > bs + 1e-3 {
                        true
                    } else if (inc - bs).abs() <= 1e-3 && area > ba {
                        true
                    } else {
                        false
                    }
                }
            };
            if better {
                best = Some((ci, inc, area, proj));
            }
        }
        if let Some((ci, score, area, proj)) = best {
            assign[ti] = FaceAssign {
                cam: Some(ci),
                score,
                proj,
                area,
            };
            fallback += 1;
        }
    }

    facade::register(
        &cams,
        &mut projection,
        tris,
        &directions,
        &strict,
        &choices,
        &fixed,
    );
    facade::pool(tris, &projection, &directions, &mut choices, &strict);
    regularize(
        &cams,
        verts,
        tris,
        &directions,
        &choices,
        &strict,
        &mut assign,
    );
    for (i, a) in assign.iter_mut().enumerate() {
        if !facade::wall(originals[i]) {
            continue;
        }
        if let Some(ci) = a.cam {
            let adjusted = tris[i].map(|v| {
                let (x, y, _) = project(&cams[ci], &projection[v]);
                [x, y]
            });
            if adjusted.iter().all(|&[x, y]| {
                x >= 1. && y >= 1. && x < cams[ci].w as f64 - 1. && y < cams[ci].h as f64 - 1.
            }) {
                a.proj = adjusted;
            }
            a.area = tri_area_px(&a.proj);
        }
    }
    let mut layout = charts::build(verts, tris, originals, &cams, &choices, &strict);
    drop(choices);
    drop(directions);
    let assigned_final = assign.iter().filter(|a| a.cam.is_some()).count();
    if cams_no_depth > 0 {
        println!("  [warn] {} 台相机无深度图，第一趟跳过", cams_no_depth);
    }
    println!(
        "  best-view assignment: {} strict + {} fallback = {} / {} faces",
        assigned, fallback, assigned_final, nt
    );
    // 归类最终仍未分配面的原因（只统计，不影响结果）。
    let mut r_frustum = 0usize;
    let mut r_occ = 0usize;
    for ti in 0..nt {
        if assign[ti].cam.is_some() {
            continue;
        }
        if !seen_frustum[ti] {
            r_frustum += 1;
        } else {
            r_occ += 1;
        }
    }
    if assigned_final < nt {
        println!(
            "  untextured: {} (frustum {} / occluded {})",
            nt - assigned_final,
            r_frustum,
            r_occ
        );
    }

    // ---- patch 尺寸：边长 = clamp(sqrt(面积) * scale, MIN, MAX)，全局 scale 适配图集预算 ----
    let mut side: Vec<u32> = vec![MIN_PATCH; nt];
    let mut sqrt_area = vec![0.0f64; nt];
    for ti in 0..nt {
        if assign[ti].cam.is_some() {
            sqrt_area[ti] = assign[ti].area.sqrt();
        }
    }
    let raw_total: f64 = sqrt_area
        .iter()
        .map(|&s| s.clamp(MIN_PATCH as f64, MAX_PATCH as f64).powi(2))
        .sum();
    let scale = if raw_total > ATLAS_TARGET {
        TEX_SCALE * (ATLAS_TARGET / raw_total).sqrt()
    } else {
        TEX_SCALE
    };
    for ti in 0..nt {
        if layout.owner[ti] != usize::MAX {
            side[ti] = 0;
            continue;
        }
        let p = &assign[ti].proj;
        let span = (0..3)
            .map(|i| {
                let a = p[i];
                let b = p[(i + 1) % 3];
                (a[0] - b[0]).hypot(a[1] - b[1])
            })
            .fold(0., f64::max);
        // Long wall triangles require extra samples along projected edges.
        side[ti] = (sqrt_area[ti] * scale)
            .max((span * 0.5).min(32.))
            .max(if facade::wall(originals[ti]) {
                (span * 0.85).min(15.)
            } else {
                0.
            })
            .clamp(MIN_PATCH as f64, MAX_PATCH as f64) as u32;
    }

    // ---- shelf 打包：按有效边长降序放进固定宽度的货架 ----
    // 先求图集宽度（≈ sqrt(总面积)，向上取 2 的幂，限制在 [512, 4096]）。
    let mut total_eff_area: f64 = side
        .iter()
        .filter(|&&s| s > 0)
        .map(|&s| ((s + 2 * PATCH_MARGIN) as f64).powi(2))
        .sum();
    let mut min_width = 512;
    for chart in &layout.charts {
        total_eff_area += (chart.w * chart.h) as f64;
        min_width = min_width.max(chart.w);
    }
    let atlas_w = (total_eff_area.sqrt().ceil() as u32)
        .clamp(min_width, ATLAS_MAX_SIDE)
        .next_power_of_two();

    let mut order: Vec<usize> = (0..nt).filter(|&ti| side[ti] > 0).collect();
    order.sort_by_key(|&ti| std::cmp::Reverse((side[ti], ti))); // 稳定 + 确定性

    let mut patch_ox = vec![0u32; nt];
    let mut patch_oy = vec![0u32; nt];
    let mut shelf_x: u32 = 0;
    let mut shelf_y: u32 = 0;
    let mut shelf_h: u32 = 0;
    for &ti in &order {
        let eff = side[ti] + 2 * PATCH_MARGIN;
        if shelf_x + eff > atlas_w {
            shelf_y += shelf_h;
            shelf_x = 0;
            shelf_h = 0;
        }
        // 整行换页，避免三角形跨越两张 PNG。
        if shelf_y % ATLAS_MAX_SIDE + eff > ATLAS_MAX_SIDE {
            shelf_y = shelf_y.next_multiple_of(ATLAS_MAX_SIDE);
            shelf_x = 0;
            shelf_h = 0;
        }
        if eff > shelf_h {
            shelf_h = eff;
        }
        patch_ox[ti] = shelf_x + PATCH_MARGIN;
        patch_oy[ti] = shelf_y + PATCH_MARGIN;
        shelf_x += eff;
    }
    // Rectified wall charts occupy full rectangles with their own border.
    let patch_count = order.len() + layout.charts.len();
    let mut chart_order: Vec<_> = (0..layout.charts.len()).collect();
    chart_order.sort_by_key(|&i| std::cmp::Reverse(layout.charts[i].h));
    for i in chart_order {
        let chart = &mut layout.charts[i];
        if shelf_x + chart.w > atlas_w {
            shelf_y += shelf_h;
            shelf_h = 0;
            shelf_x = 0;
        }
        if shelf_y % ATLAS_MAX_SIDE + chart.h > ATLAS_MAX_SIDE {
            shelf_y = shelf_y.next_multiple_of(ATLAS_MAX_SIDE);
            shelf_x = 0;
            shelf_h = 0;
        }
        chart.x = shelf_x;
        chart.y = shelf_y;
        shelf_h = shelf_h.max(chart.h);
        shelf_x += chart.w;
        for &face in &chart.faces {
            patch_oy[face] = chart.y;
            order.push(face);
        }
    }
    let atlas_h = (shelf_y + shelf_h).max(1);
    let aw = atlas_w as usize;
    let ah = atlas_h as usize;
    println!(
        "  atlas {}x{} px, {} patches, tex scale {:.3}",
        atlas_w, atlas_h, patch_count, scale
    );

    // ---- 第二趟：逐相机把分配到的三角形光栅化进图集（单相机内存） ----
    let mut atlas: Vec<u8> = vec![128u8; aw * ah * 3];
    let mut cam_faces: Vec<Vec<usize>> = vec![Vec::new(); nc];
    for ti in 0..nt {
        if side[ti] == 0 {
            continue;
        }
        if let Some(ci) = assign[ti].cam {
            cam_faces[ci].push(ti);
        }
    }

    let mut cam_charts = vec![Vec::new(); nc];
    for chart in &layout.charts {
        cam_charts[chart.cam].push(chart);
    }
    // ---- 色彩补偿：逐相机平均色 → 全局平均 → 每相机增益。
    // 道路/湖面等大块匀色区域对相机间曝光/白平衡差最敏感：统一亮度后斑块感大幅下降。
    let mut cam_gain: Vec<[f64; 3]> = vec![[1.0; 3]; nc];
    {
        let mut cam_mean: Vec<[f64; 3]> = vec![[0.0; 3]; nc];
        let mut cam_used = vec![false; nc];
        for ci in 0..nc {
            if cam_faces[ci].is_empty() && cam_charts[ci].is_empty() {
                continue;
            }
            if let Ok(im) = image::open(&cams[ci].path) {
                let im = im
                    .resize_exact(cams[ci].w, cams[ci].h, FilterType::Lanczos3)
                    .to_rgb8();
                cam_mean[ci] = mean_color(&im);
                cam_used[ci] = true;
            }
        }
        let mut global = [0.0f64; 3];
        let mut used_cnt = 0usize;
        for ci in 0..nc {
            if cam_used[ci] {
                global[0] += cam_mean[ci][0];
                global[1] += cam_mean[ci][1];
                global[2] += cam_mean[ci][2];
                used_cnt += 1;
            }
        }
        if used_cnt > 0 {
            for c in 0..3 {
                global[c] /= used_cnt as f64;
            }
            for ci in 0..nc {
                if cam_used[ci] {
                    for c in 0..3 {
                        cam_gain[ci][c] =
                            (global[c] / cam_mean[ci][c].max(1.0)).clamp(GAIN_MIN, GAIN_MAX);
                    }
                }
            }
        }
        println!(
            "  color gain: {} cams, global mean ({:.0},{:.0},{:.0})",
            used_cnt, global[0], global[1], global[2]
        );
    }

    for ci in 0..nc {
        if cam_faces[ci].is_empty() && cam_charts[ci].is_empty() {
            continue;
        }
        let img = match image::open(&cams[ci].path) {
            Ok(im) => im
                .resize_exact(cams[ci].w, cams[ci].h, FilterType::Lanczos3)
                .to_rgb8(),
            Err(e) => {
                eprintln!("  [texture] 读图 {} 失败: {}", cams[ci].path, e);
                continue;
            }
        };
        for chart in &cam_charts[ci] {
            chart.paint(&cams[ci], &img, cam_gain[ci], aw, &mut atlas);
        }
        for &ti in &cam_faces[ci] {
            rasterize_face(
                &img,
                &assign[ti].proj,
                patch_ox[ti],
                patch_oy[ti],
                side[ti],
                aw,
                &mut atlas,
                cam_gain[ci],
            );
        }
    }

    balance_facades(
        &projection,
        tris,
        normals,
        &cams,
        &assign,
        &strict,
        &patch_ox,
        &patch_oy,
        &side,
        aw,
        &mut atlas,
    );

    facade::stitch(
        verts, tris, originals, &strict, &layout, &patch_ox, &patch_oy, &side, aw, &mut atlas,
    );
    // ---- 写出 GLB（单一二进制 glTF，内嵌图集纹理） ----
    let glb_path = out.mesh_textured_glb();
    write_glb(
        verts, tris, &patch_ox, &patch_oy, &side, atlas_w, atlas_h, atlas, &order, &layout,
        &glb_path,
    );
    println!(
        "  -> {} ({} faces, {} vertices, atlas {}x{})",
        glb_path,
        nt,
        nt * 3,
        atlas_w,
        atlas_h
    );
}

/// 把 f32 切片按小端序追加进字节缓冲。
fn push_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// 写出 GLB（glTF 2.0 二进制）：
/// - 网格：每面独立 3 顶点（不共享），POSITION/NORMAL/TEXCOORD_0 + mode=4 非索引三角形；
/// - 纹理：图集以 PNG 字节内嵌进 BIN buffer（images[].bufferView + mimeType image/png）。
/// glTF 约定 UV (0,0) 在纹理左上角，因此 v = ty/atlas_h（无需 OBJ 式翻转）。
fn write_glb(
    verts: &[Vector3<f64>],
    tris: &[[usize; 3]],
    patch_ox: &[u32],
    patch_oy: &[u32],
    side: &[u32],
    atlas_w: u32,
    atlas_h: u32,
    atlas: Vec<u8>,
    order: &[usize],
    layout: &charts::Layout,
    out_path: &str,
) {
    let nt = tris.len();
    let nv = nt * 3;

    use image::ImageEncoder;
    use serde_json::json;
    let mut bin = Vec::new();
    let mut primitives = Vec::new();
    let mut materials = Vec::new();
    let mut textures = Vec::new();
    let mut images = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut png_len = 0usize;
    let stride = atlas_w as usize * 3;
    let mut remaining = order;
    for (page, pixels) in atlas.chunks(stride * ATLAS_MAX_SIDE as usize).enumerate() {
        let top = page as u32 * ATLAS_MAX_SIDE;
        let height = (atlas_h - top).min(ATLAS_MAX_SIDE);
        let count = remaining.partition_point(|&i| patch_oy[i] < top + height);
        let (faces, rest) = remaining.split_at(count);
        remaining = rest;
        let mut positions = Vec::with_capacity(count * 9);
        let mut normals = Vec::with_capacity(count * 9);
        let mut uvs = Vec::with_capacity(count * 6);
        let mut pmin = [f64::MAX; 3];
        let mut pmax = [f64::MIN; 3];
        let aw = atlas_w as f64;
        let ah = height as f64;
        for &ti in faces {
            let a = verts[tris[ti][0]];
            let b = verts[tris[ti][1]];
            let c = verts[tris[ti][2]];
            let n = (b - a)
                .cross(&(c - a))
                .try_normalize(1e-12)
                .unwrap_or_else(Vector3::z);
            let corners = layout.corners(ti, verts, tris[ti], patch_ox[ti], patch_oy[ti], side[ti]);
            let vs = [a, b, c];
            for k in 0..3 {
                let v = vs[k];
                positions.push(v.x as f32);
                positions.push(v.y as f32);
                positions.push(v.z as f32);
                normals.push(n.x as f32);
                normals.push(n.y as f32);
                normals.push(n.z as f32);
                let (tx, ty) = corners[k];
                uvs.push((tx / aw) as f32);
                uvs.push(((ty - top as f64) / ah) as f32);
                pmin[0] = pmin[0].min(v.x);
                pmin[1] = pmin[1].min(v.y);
                pmin[2] = pmin[2].min(v.z);
                pmax[0] = pmax[0].max(v.x);
                pmax[1] = pmax[1].max(v.y);
                pmax[2] = pmax[2].max(v.z);
            }
        }

        let base = accessors.len();
        for (data, kind) in [(&positions, "VEC3"), (&normals, "VEC3"), (&uvs, "VEC2")] {
            let mut accessor = json!({"bufferView":views.len(), "componentType":5126,
                "count":count*3, "type":kind});
            if accessors.len() == base {
                accessor["min"] = json!(pmin.map(|x| x as f32));
                accessor["max"] = json!(pmax.map(|x| x as f32));
            }
            accessors.push(accessor);
            views.push(
                json!({"buffer":0,"byteOffset":bin.len(),"byteLength":data.len()*4,"target":34962}),
            );
            push_f32s(&mut bin, data);
        }
        let start = bin.len();
        image::codecs::png::PngEncoder::new(&mut bin)
            .write_image(pixels, atlas_w, height, image::ColorType::Rgb8.into())
            .expect("encode atlas page");
        png_len += bin.len() - start;
        images.push(json!({"bufferView":views.len(),"mimeType":"image/png"}));
        views.push(json!({"buffer":0,"byteOffset":start,"byteLength":bin.len()-start}));
        bin.resize(bin.len().next_multiple_of(4), 0);
        textures.push(json!({"source":page,"sampler":0}));
        materials.push(
            json!({"pbrMetallicRoughness":{"baseColorTexture":{"index":page},
            "metallicFactor":0.0,"roughnessFactor":1.0},"doubleSided":true}),
        );
        primitives.push(
            json!({"attributes":{"POSITION":base,"NORMAL":base+1,"TEXCOORD_0":base+2},
            "material":page,"mode":4}),
        );
    }
    assert!(remaining.is_empty());
    println!("  GLB: {} atlas pages", images.len());
    let json = json!({
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
        "meshes":[{"primitives":primitives}],"materials":materials,"textures":textures,"images":images,
        "samplers":[{"magFilter":9729,"minFilter":9729,"wrapS":33071,"wrapT":33071}],
        "buffers":[{"byteLength":bin.len()}],"bufferViews":views,"accessors":accessors
    });
    let json_str = serde_json::to_string(&json).expect("serialize gltf json");
    let json_bytes = json_str.as_bytes();
    let json_padded = (json_bytes.len() + 3) & !3;

    // ---- GLB 容器：12 字节头 + JSON chunk + BIN chunk ----
    let total = 12 + 8 + json_padded + 8 + bin.len();
    // glTF 2.0 GLB 的 header.totalLength 是 u32，单文件上限 4 GiB。超了 `total as u32`
    // 会截断溢出 → 头里写了个错误的小值，文件损坏（MeshLab 报 "Invalid 'byteLength'"，
    // byteLength 声明 4.3 GB 但按溢出的头只读到 9.6 MB）。这里明确报错，不写坏文件。
    if total > u32::MAX as usize {
        eprintln!(
            "  [texture] GLB 总大小 {} 字节超 glTF 4 GiB 上限（u32::MAX {}），跳过写出",
            total,
            u32::MAX
        );
        eprintln!(
            "  [texture]   根因：mesh 三角形过多（{} faces -> {} 顶点）→ 图集 PNG {} 字节过大。请降低三角形数（如增大 OWLRSCON_URBAN_CELL 后重新生成网格）",
            nt, nv, png_len
        );
        return;
    }
    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_padded as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(json_bytes);
    for _ in json_bytes.len()..json_padded {
        out.push(b' ');
    }
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);

    fs::write(out_path, &out).expect("failed to write glb");
}

/// 把三角形光栅化进它在图集中的 patch：patch 内右三角（v0 左上、v1 右上、v2 左下），
/// 重心坐标插值出源图投影像素坐标后双线性采样。
fn rasterize_face(
    img: &RgbImage,
    proj: &[[f64; 2]; 3],
    ox: u32,
    oy: u32,
    side: u32,
    aw: usize,
    atlas: &mut [u8],
    gain: [f64; 3],
) {
    let inset = PATCH_INSET as f64;
    let l = (side as f64 - 2.0 * inset).max(1.0);
    let (ax, ay) = (proj[0][0], proj[0][1]);
    let (bx, by) = (proj[1][0], proj[1][1]);
    let (cx, cy) = (proj[2][0], proj[2][1]);
    // 按纹素中心采样，三角形外延伸最近边缘颜色，避免混入质心色。
    let p0x = ox as f64 + inset;
    let p0y = oy as f64 + inset;

    for ty in oy..oy + side {
        let row_v = (ty as f64 + 0.5 - p0y) / l;
        for tx in ox..ox + side {
            let mut u = ((tx as f64 + 0.5 - p0x) / l).max(0.0);
            let mut v = row_v.max(0.0);
            if u + v > 1.0 {
                u = ((1.0 + u - v) * 0.5).clamp(0.0, 1.0);
                v = 1.0 - u;
            }
            let o = (ty as usize * aw + tx as usize) * 3;
            let sx = ax + u * (bx - ax) + v * (cx - ax);
            let sy = ay + u * (by - ay) + v * (cy - ay);
            let rgb = apply_gain(sample_rgb(img, sx, sy), gain);
            atlas[o] = rgb[0];
            atlas[o + 1] = rgb[1];
            atlas[o + 2] = rgb[2];
        }
    }
}

#[test]
fn atlas_extends_edge_color_to_padding() {
    let img = RgbImage::from_fn(7, 7, |x, y| image::Rgb([x as u8 * 30, y as u8 * 30, 0]));
    let mut atlas = vec![0; 8 * 8 * 3];
    rasterize_face(
        &img,
        &[[0., 0.], [6., 0.], [0., 6.]],
        0,
        0,
        8,
        8,
        &mut atlas,
        [1.; 3],
    );
    assert_eq!(&atlas[..3], &[0, 0, 0]);
    assert_eq!(&atlas[21..24], &[180, 0, 0]);
    assert_eq!(&atlas[189..], &[90, 90, 0]);
}

#[test]
fn glb_pages_use_local_uvs_and_matching_materials() {
    let path = std::env::temp_dir().join(format!("owlrscon-atlas-{}.glb", std::process::id()));
    let height = ATLAS_MAX_SIDE + 8;
    write_glb(
        &[Vector3::zeros(), Vector3::x(), Vector3::y()],
        &[[0, 1, 2], [0, 1, 2]],
        &[0, 0],
        &[ATLAS_MAX_SIDE, 0],
        &[8, 8],
        8,
        height,
        vec![128; 24 * height as usize],
        &[1, 0],
        &charts::Layout {
            charts: vec![],
            owner: vec![usize::MAX; 2],
        },
        path.to_str().unwrap(),
    );
    let bytes = fs::read(&path).unwrap();
    fs::remove_file(path).unwrap();
    let end = 20 + u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&bytes[20..end]).unwrap();
    assert_eq!(doc["images"].as_array().unwrap().len(), 2);
    let second = &doc["meshes"][0]["primitives"][1];
    assert_eq!(second["material"], 1);
    let uv = second["attributes"]["TEXCOORD_0"].as_u64().unwrap() as usize;
    let view = doc["accessors"][uv]["bufferView"].as_u64().unwrap() as usize;
    let y = end + 8 + doc["bufferViews"][view]["byteOffset"].as_u64().unwrap() as usize + 4;
    assert_eq!(
        f32::from_le_bytes(bytes[y..y + 4].try_into().unwrap()),
        0.125
    );
}

#[test]
fn visibility_retains_foreground_in_both_orders() {
    let cam = Cam {
        w: 16,
        h: 16,
        cx: 8.,
        cy: 8.,
        f: 8.,
        t: Vector3::zeros(),
        center: Vector3::zeros(),
        r: Matrix3::identity(),
        path: String::new(),
    };
    let v = [
        Vector3::new(-1., -1., 2.),
        Vector3::new(1., -1., 2.),
        Vector3::new(0., 1., 2.),
        Vector3::new(-2., -2., 4.),
        Vector3::new(2., -2., 4.),
        Vector3::new(0., 2., 4.),
    ];
    let a = visibility(&cam, &v, &[[0, 1, 2], [3, 4, 5]]);
    let b = visibility(&cam, &v, &[[3, 4, 5], [0, 1, 2]]);
    assert_eq!(a, b);
    assert_eq!(a[36], 2.);
    assert!(a[0].is_infinite());
}

#[test]
fn wall_smoothing_respects_roof_boundary() {
    let t = [[0, 1, 2], [2, 1, 3], [3, 1, 4]];
    let n = [Vector3::x(), Vector3::y(), Vector3::z()];
    let v = wall_directions(&t, &n);
    assert_eq!(v[2], n[2]);
    assert!(v[0].dot(&v[1]) > 0.99);
}

#[test]
fn hidden_facade_uses_supported_colour_without_bleeding_into_roof() {
    let verts = [
        Vector3::zeros(),
        Vector3::x(),
        Vector3::z(),
        Vector3::x() + Vector3::z(),
        Vector3::y(),
    ];
    let tris = [[0, 1, 2], [1, 3, 2], [0, 4, 1]];
    let normals = [-Vector3::y(), -Vector3::y(), Vector3::z()];
    let cam = Cam {
        r: Matrix3::identity(),
        t: Vector3::zeros(),
        center: Vector3::new(0., -5., 0.),
        f: 8.,
        cx: 8.,
        cy: 8.,
        path: String::new(),
        w: 16,
        h: 16,
    };
    let assign = [0; 3].map(|_| FaceAssign {
        cam: Some(0),
        area: 1.,
        proj: [[0., 0.]; 3],
        score: 1.,
    });
    let mut atlas = vec![0u8; 24 * 8 * 3];
    for row in atlas.chunks_exact_mut(72) {
        row[..24].fill(100);
        row[24..48].fill(235);
        row[48..].fill(12);
    }
    balance_facades(
        &verts,
        &tris,
        &normals,
        &[cam],
        &assign,
        &[true, false, true],
        &[0, 8, 16],
        &[0; 3],
        &[8; 3],
        24,
        &mut atlas,
    );
    for row in atlas.chunks_exact(72) {
        assert!(row[..48].iter().all(|&c| c == 100));
        assert!(row[48..].iter().all(|&c| c == 12));
    }
}
