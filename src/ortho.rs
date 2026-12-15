//! 正射影像（orthophoto / true ortho）生成：把 DSM 场景渲染成一张固定地面分辨率的
//! 二维影像，用 DSM 高度做真射校正（消除建筑倾斜），多相机加权羽化 + 逐相机色彩增益
//! 抑制接缝，深度图遮挡剔除，输出带地理参考的 GeoTIFF。
//!
//! 输入：mesh.obj（DSM 网格）+ camera_poses.json + 全分辨率原图 + MVS 深度图缓存。
//! 输出：`ortho.tif`（GeoTIFF，ModelPixelScale/ModelTiepoint 地理参考）+ `ortho_preview.png`。
//!
//! 与 texture.rs 解耦、但复用同一套相机模型/内参约定/遮挡容差。内存安全：逐相机只载
//! 一张深度图 + 一张 RGB 图，把颜色与权重累加进全局缓冲，全程 O(输出像素) + 单相机。
//!
//! 注意：坐标是 SfM 局部系（无 GCP/EPSG），地理参考只是「像素→局部米」仿射，无 CRS。

use std::fs;

use image::{imageops::FilterType, DynamicImage, ImageFormat, RgbImage};
use nalgebra::{Matrix3, Vector3};

/// 视锥边界留白（像素）：像素离图像边缘太近视为不可靠。
const FRUSTUM_BORDER: f64 = 2.0;
/// 遮挡测试容差：深度显著大于深度图记录值即判被挡。深度图在低纹理区/建筑边缘噪声大
/// （std 可达十几米），容差过小会把大量可见像素误判成被挡（房子边缘黑边、屋顶被第二台
/// 斜视相机接管→错误内容）。放宽后减少误判；代价是极少数真被挡处会放进来（可接受）。
const OCC_TOL_REL: f64 = 0.15;
const OCC_TOL_ABS: f64 = 5.0;
/// 与 MVS 融合一致的置信度阈值。
const COST_MIN: f32 = 0.6;
/// 逐相机白平衡/曝光增益上下限。
const GAIN_MIN: f64 = 0.5;
const GAIN_MAX: f64 = 2.0;
/// 输出总像素上限：超出自适应放宽 GSD，保护内存（4G 下限）。
const MAX_ORTHO_PX: u64 = 64_000_000;

/// 去噪点：非黑非白像素与正常邻点中值的通道差之和超过该阈值即视为孤立杂色噪点，替换。
const DESPECKLE_DIFF: i32 = 120;
/// 白色噪点阈值：三通道都超过该值视为白点/过曝（与黑点一起用正常邻点中值填掉）。
const WHITE_THRESHOLD: i32 = 230;
/// 去噪点/填黑/填白迭代遍数：每遍从黑白区边缘向里填一圈，可填掉几像素宽的噪点/条纹。
const DESPECKLE_PASSES: usize = 8;
#[allow(dead_code)]
const OUT_PREFIX: &str = "ortho";

/// 纹理贴图用的相机：世界→相机位姿 + 全分辨率内参 + 原图路径。
struct Cam {
    r: Matrix3<f64>,
    t: Vector3<f64>,
    center: Vector3<f64>,
    f: f64,
    cx: f64,
    cy: f64,
    path: String,
    w: u32,
    h: u32,
}

/// 世界点投影到相机：返回 (像素 u, 像素 v, 深度 z)。
#[inline]
fn project(c: &Cam, p: &Vector3<f64>) -> (f64, f64, f64) {
    let x = c.r * p + c.t;
    let u = c.f * x.x / x.z + c.cx;
    let v = c.f * x.y / x.z + c.cy;
    (u, v, x.z)
}

/// 从 camera_poses.json 加载相机（与 mvs.rs / texture.rs 一致：f 逐相机、cx/cy 取 poses[0]）。
fn load_cams(paths: &[String], poses_path: &str) -> Result<Vec<Cam>, String> {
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

/// 只读深度图缓存的 depth(n) 与 cost(第 4n 个 f32 起 n 个)，跳过法向，节省内存。
fn read_depth_cost(si: usize, n: usize, dm_dir: &str) -> Option<(Vec<f32>, Vec<f32>)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = fs::File::open(format!("{}/{}.bin", dm_dir, si)).ok()?;
    let mut dbuf = vec![0u8; n * 4];
    f.read_exact(&mut dbuf).ok()?;
    f.seek(SeekFrom::Start((4 * n * 4) as u64)).ok()?;
    let mut cbuf = vec![0u8; n * 4];
    f.read_exact(&mut cbuf).ok()?;
    let mut depth = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    for c in dbuf.chunks_exact(4) {
        depth.push(f32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    for c in cbuf.chunks_exact(4) {
        cost.push(f32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    Some((depth, cost))
}

/// 解析 mesh.obj（`v x y z [r g b]` / `f a b c`），返回 (顶点, 三角形)。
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

/// 应用逐相机白平衡/曝光增益。
#[inline]
fn apply_gain(rgb: [u8; 3], gain: [f64; 3]) -> [u8; 3] {
    let mut out = [0u8; 3];
    for c in 0..3 {
        out[c] = ((rgb[c] as f64) * gain[c]).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// 一张 RGB 图的逐通道平均色（确定性下采样统计，最多约 1M 像素）。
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

/// 中位数（会排序传入切片）。
fn median(vals: &mut Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        (vals[n / 2 - 1] + vals[n / 2]) * 0.5
    }
}

/// 正交光栅化 DSM 三角形到高度缓冲（取最大 z，即顶面优先）。
fn rasterize_height(
    verts: &[Vector3<f64>],
    tris: &[[usize; 3]],
    x0: f64,
    y0: f64,
    gsd: f64,
    w: usize,
    h: usize,
    hgt: &mut [f32],
) {
    for t in tris {
        let a = verts[t[0]];
        let b = verts[t[1]];
        let c = verts[t[2]];
        let px = |v: &Vector3<f64>| (v.x - x0) / gsd;
        let py = |v: &Vector3<f64>| (y0 - v.y) / gsd;
        let (ax, ay) = (px(&a), py(&a));
        let (bx, by) = (px(&b), py(&b));
        let (cx, cy) = (px(&c), py(&c));
        let i0 = ax.min(bx).min(cx).floor().max(0.0) as usize;
        let i1 = ax.max(bx).max(cx).ceil().min(w as f64 - 1.0) as usize;
        let j0 = ay.min(by).min(cy).floor().max(0.0) as usize;
        let j1 = ay.max(by).max(cy).ceil().min(h as f64 - 1.0) as usize;
        let denom = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
        if denom.abs() < 1e-12 {
            continue;
        }
        for j in j0..=j1 {
            let wy = y0 - (j as f64 + 0.5) * gsd;
            for i in i0..=i1 {
                let wx = x0 + (i as f64 + 0.5) * gsd;
                let w0 = ((b.y - c.y) * (wx - c.x) + (c.x - b.x) * (wy - c.y)) / denom;
                let w1 = ((c.y - a.y) * (wx - c.x) + (a.x - c.x) * (wy - c.y)) / denom;
                let w2 = 1.0 - w0 - w1;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let z = (w0 * a.z + w1 * b.z + w2 * c.z) as f32;
                    let k = j * w + i;
                    if z > hgt[k] {
                        hgt[k] = z;
                    }
                }
            }
        }
    }
}

/// 相机在地面（ortho 像素系）的保守足迹：4 个像角在场景深度范围 [dmin,dmax] 的反投影包围盒。
fn footprint(
    cam: &Cam,
    corners: &[Vector3<f64>],
    x0: f64,
    y0: f64,
    gsd: f64,
    w: usize,
    h: usize,
) -> Option<(usize, usize, usize, usize)> {
    let mut dmin = f64::INFINITY;
    let mut dmax = f64::NEG_INFINITY;
    for p in corners {
        let d = (cam.r * p + cam.t).z;
        if d < dmin {
            dmin = d;
        }
        if d > dmax {
            dmax = d;
        }
    }
    if dmax <= 0.0 {
        return None;
    }
    if dmin <= 0.0 {
        dmin = 1e-3;
    }
    let cw = cam.w as f64;
    let ch = cam.h as f64;
    let img_corners = [(0.0, 0.0), (cw - 1.0, 0.0), (cw - 1.0, ch - 1.0), (0.0, ch - 1.0)];
    let mut ix0 = i64::MAX;
    let mut iy0 = i64::MAX;
    let mut ix1 = i64::MIN;
    let mut iy1 = i64::MIN;
    for &(u, v) in &img_corners {
        for &d in &[dmin, dmax] {
            let xc = d * (u - cam.cx) / cam.f;
            let yc = d * (v - cam.cy) / cam.f;
            let p = cam.r.transpose() * Vector3::new(xc, yc, d) + cam.center;
            let px = ((p.x - x0) / gsd).floor() as i64;
            let py = ((y0 - p.y) / gsd).floor() as i64;
            ix0 = ix0.min(px);
            ix1 = ix1.max(px);
            iy0 = iy0.min(py);
            iy1 = iy1.max(py);
        }
    }
    let x0i = (ix0 - 2).max(0) as usize;
    let y0i = (iy0 - 2).max(0) as usize;
    let x1i = ((ix1 + 2) as usize).min(w - 1);
    let y1i = ((iy1 + 2) as usize).min(h - 1);
    if x0i > x1i || y0i > y1i {
        return None;
    }
    Some((x0i, y0i, x1i, y1i))
}

/// 手写最小无压缩基线 TIFF + GeoTIFF 地理参考标签（ModelPixelScale / ModelTiepoint）。
/// 布局：8 字节头 + IFD（升序 tag）+ 额外数据区 + 像素数据（单 strip，行从上到下）。
fn write_geotiff(path: &str, w: u32, h: u32, gsd: f64, x0: f64, y0: f64, rgb: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    const RATIONAL: u16 = 5;
    const DOUBLE: u16 = 12;

    let strip_bytes = (w as u64 * h as u64 * 3) as u32;

    // 条目：(tag, type, count, value4)。需要额外存储的先用占位 offset，稍后回填。
    let mut ent: Vec<(u16, u16, u32, [u8; 4])> = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut blob_at: Vec<usize> = Vec::new();

    // 内联值条目。
    ent.push((256, LONG, 1, w.to_le_bytes())); // ImageWidth
    ent.push((257, LONG, 1, h.to_le_bytes())); // ImageLength
    ent.push((259, SHORT, 1, 1u32.to_le_bytes())); // Compression = none
    ent.push((262, SHORT, 1, 2u32.to_le_bytes())); // PhotometricInterpretation = RGB
    let strip_off_entry = ent.len();
    ent.push((273, LONG, 1, 0u32.to_le_bytes())); // StripOffsets（回填）
    ent.push((277, SHORT, 1, 3u32.to_le_bytes())); // SamplesPerPixel
    ent.push((278, LONG, 1, h.to_le_bytes())); // RowsPerStrip
    ent.push((279, LONG, 1, strip_bytes.to_le_bytes())); // StripByteCounts
    ent.push((284, SHORT, 1, 1u32.to_le_bytes())); // PlanarConfiguration = chunky
    ent.push((296, SHORT, 1, 1u32.to_le_bytes())); // ResolutionUnit = none

    // BitsPerSample = [8,8,8]（3×SHORT，放额外区）。
    let mut b = vec![0u8; 6];
    b[0..2].copy_from_slice(&8u16.to_le_bytes());
    b[2..4].copy_from_slice(&8u16.to_le_bytes());
    b[4..6].copy_from_slice(&8u16.to_le_bytes());
    blobs.push(b);
    blob_at.push(ent.len());
    ent.push((258, SHORT, 3, 0u32.to_le_bytes()));

    // XResolution = 1/1。
    let mut xr = Vec::with_capacity(8);
    xr.extend_from_slice(&1u32.to_le_bytes());
    xr.extend_from_slice(&1u32.to_le_bytes());
    blobs.push(xr);
    blob_at.push(ent.len());
    ent.push((282, RATIONAL, 1, 0u32.to_le_bytes()));

    // YResolution = 1/1。
    let mut yr = Vec::with_capacity(8);
    yr.extend_from_slice(&1u32.to_le_bytes());
    yr.extend_from_slice(&1u32.to_le_bytes());
    blobs.push(yr);
    blob_at.push(ent.len());
    ent.push((283, RATIONAL, 1, 0u32.to_le_bytes()));

    // ModelPixelScaleTag = [gsd, gsd, 0]（3×DOUBLE）。
    let mut ps = Vec::with_capacity(24);
    ps.extend_from_slice(&gsd.to_le_bytes());
    ps.extend_from_slice(&gsd.to_le_bytes());
    ps.extend_from_slice(&0.0f64.to_le_bytes());
    blobs.push(ps);
    blob_at.push(ent.len());
    ent.push((33550, DOUBLE, 3, 0u32.to_le_bytes()));

    // ModelTiepointTag = [0,0,0, x0, y0, 0]（6×DOUBLE）。
    let mut tp = Vec::with_capacity(48);
    for v in [0.0f64, 0.0, 0.0, x0, y0, 0.0] {
        tp.extend_from_slice(&v.to_le_bytes());
    }
    blobs.push(tp);
    blob_at.push(ent.len());
    ent.push((33922, DOUBLE, 6, 0u32.to_le_bytes()));

    // 布局：算 IFD 大小 → 依次分配额外区偏移 → 回填 strip 偏移。
    let n = ent.len() as u32;
    let ifd_off: u32 = 8;
    let ifd_size = 2 + n * 12 + 4;
    let mut data_off = ifd_off + ifd_size;
    for k in 0..blobs.len() {
        ent[blob_at[k]].3 = data_off.to_le_bytes();
        data_off += blobs[k].len() as u32;
    }
    let strip_off = data_off;
    ent[strip_off_entry].3 = strip_off.to_le_bytes();

    // tag 升序（规范友好）。
    ent.sort_by_key(|e| e.0);

    let mut out = Vec::with_capacity(strip_off as usize + rgb.len());
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_off.to_le_bytes());
    out.extend_from_slice(&(n as u16).to_le_bytes());
    for (tag, typ, count, val) in &ent {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&typ.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(val);
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    for b in &blobs {
        out.extend_from_slice(b);
    }
    out.extend_from_slice(rgb);

    let mut f = fs::File::create(path)?;
    f.write_all(&out)?;
    Ok(())
}

/// 正射影像独立入口：读 mesh.obj + camera_poses.json + 原图 + 深度图，写 `ortho.tif`。
pub fn run_ortho(paths: &[String], out: &crate::types::Paths) {
    let Some((verts, tris)) = load_mesh_obj(&out.mesh_obj()) else {
        eprintln!("  [ortho] mesh.obj 不存在或为空，请先跑 -stage=mesh 生成网格");
        return;
    };
    let cams = match load_cams(paths, &out.camera_poses_json()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("  [ortho] 无法加载相机: {e}，跳过正射影像");
            return;
        }
    };
    generate_ortho(&cams, &verts, &tris, out);
}

fn generate_ortho(cams: &[Cam], verts: &[Vector3<f64>], tris: &[[usize; 3]], out: &crate::types::Paths) {
    let nc = cams.len();
    if verts.is_empty() || tris.is_empty() {
        println!("  [ortho] 空网格，跳过");
        return;
    }

    // 包围盒 + 场景中心。
    let (mut xmin, mut xmax, mut ymin, mut ymax, mut zmin, mut zmax) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    let mut center = Vector3::zeros();
    for v in verts {
        xmin = xmin.min(v.x);
        xmax = xmax.max(v.x);
        ymin = ymin.min(v.y);
        ymax = ymax.max(v.y);
        zmin = zmin.min(v.z);
        zmax = zmax.max(v.z);
        center += v;
    }
    center /= verts.len() as f64;

    // 约束正射范围到相机中心包围盒（多视角覆盖区），包围盒外的网格顶点不纳入 extent。
    {
        let (mut cxmin, mut cxmax, mut cymin, mut cymax) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for c in cams {
            cxmin = cxmin.min(c.center.x);
            cxmax = cxmax.max(c.center.x);
            cymin = cymin.min(c.center.y);
            cymax = cymax.max(c.center.y);
        }
        if cxmin <= cxmax && cymin <= cymax {
            xmin = xmin.max(cxmin);
            xmax = xmax.min(cxmax);
            ymin = ymin.max(cymin);
            ymax = ymax.min(cymax);
        }
    }

    // GSD：逐相机在场景中心处的像素尺度 d/f，取中位数（≈ 原始图像分辨率）。
    let mut gsds: Vec<f64> = Vec::with_capacity(nc);
    for c in cams {
        let d = (c.r * center + c.t).z;
        if d > 0.0 {
            gsds.push(d / c.f);
        }
    }
    let mut gsd = median(&mut gsds);
    if !(gsd > 0.0) || gsd.is_nan() {
        gsd = 1.0;
    }

    let mut w = ((xmax - xmin) / gsd).ceil().max(1.0) as u64;
    let mut h = ((ymax - ymin) / gsd).ceil().max(1.0) as u64;
    if w.saturating_mul(h) > MAX_ORTHO_PX {
        let scale = (w as f64 * h as f64 / MAX_ORTHO_PX as f64).sqrt();
        gsd *= scale;
        w = ((xmax - xmin) / gsd).ceil().max(1.0) as u64;
        h = ((ymax - ymin) / gsd).ceil().max(1.0) as u64;
        println!("  [ortho] 输出过大，GSD 放宽到 {:.4} m/px 以限制内存", gsd);
    }
    let (w, h) = (w as usize, h as usize);
    let x0 = xmin;
    let y0 = ymax;

    println!(
        "\n===== Orthophoto: {}x{} px @ {:.4} m/px, {} cameras =====",
        w, h, gsd, nc
    );

    // 高度场：正交光栅化 DSM。
    let mut hgt = vec![f32::NEG_INFINITY; w * h];
    rasterize_height(verts, tris, x0, y0, gsd, w, h, &mut hgt);
    let covered = hgt.iter().filter(|&&z| z != f32::NEG_INFINITY).count();
    println!("  height field: {} / {} px covered", covered, w * h);

    // 逐相机增益：平均色 → 全局平均 → 增益（与 texture.rs 同款，统一曝光/白平衡）。
    let mut gain: Vec<[f64; 3]> = vec![[1.0; 3]; nc];
    {
        let mut cam_mean: Vec<[f64; 3]> = vec![[0.0; 3]; nc];
        let mut used = vec![false; nc];
        for ci in 0..nc {
            if let Ok(im) = image::open(&cams[ci].path) {
                let im = im
                    .resize_exact(cams[ci].w, cams[ci].h, FilterType::Lanczos3)
                    .to_rgb8();
                cam_mean[ci] = mean_color(&im);
                used[ci] = true;
            }
        }
        let mut g = [0.0f64; 3];
        let mut cnt = 0usize;
        for ci in 0..nc {
            if used[ci] {
                g[0] += cam_mean[ci][0];
                g[1] += cam_mean[ci][1];
                g[2] += cam_mean[ci][2];
                cnt += 1;
            }
        }
        if cnt > 0 {
            for c in 0..3 {
                g[c] /= cnt as f64;
            }
            for ci in 0..nc {
                if used[ci] {
                    for c in 0..3 {
                        gain[ci][c] = (g[c] / cam_mean[ci][c].max(1.0)).clamp(GAIN_MIN, GAIN_MAX);
                    }
                }
            }
        }
        println!(
            "  color gain: {} cams, global mean ({:.0},{:.0},{:.0})",
            cnt, g[0], g[1], g[2]
        );
    }

    // 场景包围盒 8 角（用于相机足迹）。
    let mut corners: Vec<Vector3<f64>> = Vec::with_capacity(8);
    for &x in &[xmin, xmax] {
        for &y in &[ymin, ymax] {
            for &z in &[zmin, zmax] {
                corners.push(Vector3::new(x, y, z));
            }
        }
    }

    // 每像素取「最正对/最居中的那台相机」独占（权值最大的相机），不做多相机平均。
    let mut best_w = vec![0.0f32; w * h];
    let mut best_rgb = vec![[0u8; 3]; w * h];
    let (mut c_no_footprint, mut c_no_depth, mut c_no_img) = (0usize, 0usize, 0usize);
    let mut c_accumulated = 0usize;
    for ci in 0..nc {
        let cam = &cams[ci];
        let Some((bx0, by0, bx1, by1)) = footprint(cam, &corners, x0, y0, gsd, w, h) else {
            c_no_footprint += 1;
            continue;
        };
        let n = (cam.w as usize) * (cam.h as usize);
        let Some((depth, cost)) = read_depth_cost(ci, n, &out.mvs_dm_dir()) else {
            c_no_depth += 1;
            continue;
        };
        let img = match image::open(&cam.path) {
            Ok(im) => im.resize_exact(cam.w, cam.h, FilterType::Lanczos3).to_rgb8(),
            Err(_) => {
                c_no_img += 1;
                continue;
            }
        };
        let g = gain[ci];
        let half_w = cam.w as f64 * 0.5;
        let half_h = cam.h as f64 * 0.5;
        let mut wrote_any = false;
        for j in by0..=by1 {
            let wy = y0 - (j as f64 + 0.5) * gsd;
            let row = j * w;
            for i in bx0..=bx1 {
                let idx = row + i;
                let z = hgt[idx];
                if z == f32::NEG_INFINITY {
                    continue;
                }
                let p = Vector3::new(x0 + (i as f64 + 0.5) * gsd, wy, z as f64);
                let (u, v, d) = project(cam, &p);
                if d <= 0.0
                    || u < FRUSTUM_BORDER
                    || v < FRUSTUM_BORDER
                    || u > cam.w as f64 - 1.0 - FRUSTUM_BORDER
                    || v > cam.h as f64 - 1.0 - FRUSTUM_BORDER
                {
                    continue;
                }
                // 遮挡：深度显著大于深度图记录值 → 该相机看不到此点。
                let xi = u.round() as i64;
                let yi = v.round() as i64;
                if xi >= 0 && yi >= 0 && xi < cam.w as i64 && yi < cam.h as i64 {
                    let di = yi as usize * cam.w as usize + xi as usize;
                    let dm = depth[di];
                    if dm > 0.0 && cost[di] >= COST_MIN && d > dm as f64 * (1.0 + OCC_TOL_REL) + OCC_TOL_ABS {
                        continue;
                    }
                }
                let dist = (cam.center - p).norm();
                if dist <= 1e-9 {
                    continue;
                }
                // 入射角余弦（相对 +z 即"向上"）。z 轴翻转的重建里相机在场景下方、
                // cos 全为负，硬剔除会把所有像素判死（与 texture.rs 同款教训）。权重取
                // cos²（符号无关），只按正对程度加权，不做符号剔除。
                let cos_inc = (cam.center.z - p.z) / dist;
                // 权重：正对度² × 图像中心径向衰减²。本像素最终只取权值最大的那台相机
                // （最正对/最居中），不做多相机平均，消除错位平均造成的虚影/双影。
                let dx = (u - cam.cx) / half_w;
                let dy = (v - cam.cy) / half_h;
                let r2 = dx * dx + dy * dy;
                let falloff = (1.0 - r2.min(1.0)).max(0.0);
                let w0 = (cos_inc * cos_inc) * (falloff * falloff);
                if w0 <= 0.0 {
                    continue;
                }
                if w0 as f32 > best_w[idx] {
                    best_w[idx] = w0 as f32;
                    best_rgb[idx] = apply_gain(sample_rgb(&img, u, v), g);
                }
                wrote_any = true;
            }
        }
        if wrote_any {
            c_accumulated += 1;
        }
    }
    println!(
        "  accumulate: {} cams wrote pixels (skipped {} no-footprint / {} no-depth / {} no-img)",
        c_accumulated, c_no_footprint, c_no_depth, c_no_img
    );

    // 合成 RGB：每像素取权值最大的那台相机。
    let mut rgb = vec![0u8; w * h * 3];
    for p in 0..w * h {
        if best_w[p] > 0.0 {
            for c in 0..3 {
                rgb[p * 3 + c] = best_rgb[p][c];
            }
        }
    }

    // 去噪点 + 填黑/填白：黑像素（无相机可见）和白像素（过曝/镜面高光）都用「正常邻点」
    // 的中值填掉；孤立杂色点也替换。黑/白条纹多迭代几遍从边缘向里填；成片无数据的区域
    // （邻点不足）或整片白色屋顶（全是白邻点）填不动、保留。
    let mut despeckled = 0usize;
    for _pass in 0..DESPECKLE_PASSES {
        let src = rgb.clone();
        let mut changed = 0usize;
        for j in 1..h - 1 {
            for i in 1..w - 1 {
                let idx = j * w + i;
                let r0 = src[idx * 3] as i32;
                let g0 = src[idx * 3 + 1] as i32;
                let b0 = src[idx * 3 + 2] as i32;
                let is_black = r0 == 0 && g0 == 0 && b0 == 0;
                let is_white = r0 > WHITE_THRESHOLD && g0 > WHITE_THRESHOLD && b0 > WHITE_THRESHOLD;
                // 收集「正常」邻点（非黑非白），黑白噪点都用它来填。
                let mut med = [[0i32; 3]; 8];
                let mut n = 0usize;
                for dj in -1isize..=1 {
                    for di in -1isize..=1 {
                        if di == 0 && dj == 0 {
                            continue;
                        }
                        let nidx = (j as isize + dj) as usize * w + (i as isize + di) as usize;
                        let nr = src[nidx * 3] as i32;
                        let ng = src[nidx * 3 + 1] as i32;
                        let nb = src[nidx * 3 + 2] as i32;
                        let n_black = nr == 0 && ng == 0 && nb == 0;
                        let n_white = nr > WHITE_THRESHOLD && ng > WHITE_THRESHOLD && nb > WHITE_THRESHOLD;
                        if !n_black && !n_white {
                            med[n] = [nr, ng, nb];
                            n += 1;
                        }
                    }
                }
                if n < 2 {
                    continue; // 正常邻点太少（大片黑白区内部），填不动
                }
                let mut medv = [0i32; 3];
                for c in 0..3 {
                    let mut v = [0i32; 8];
                    for k in 0..n {
                        v[k] = med[k][c];
                    }
                    v[..n].sort_unstable();
                    medv[c] = v[n / 2];
                }
                if is_black || is_white {
                    for c in 0..3 {
                        rgb[idx * 3 + c] = medv[c] as u8;
                    }
                    changed += 1;
                } else {
                    let diff = (r0 - medv[0]).abs() + (g0 - medv[1]).abs() + (b0 - medv[2]).abs();
                    if diff > DESPECKLE_DIFF {
                        for c in 0..3 {
                            rgb[idx * 3 + c] = medv[c] as u8;
                        }
                        changed += 1;
                    }
                }
            }
        }
        despeckled += changed;
        if changed == 0 {
            break;
        }
    }
    if despeckled > 0 {
        println!("  despeckle: {} px replaced", despeckled);
    }

    let colored = rgb
        .chunks_exact(3)
        .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
        .count();
    println!("  colored: {} / {} px", colored, w * h);

    let tif = out.ortho_tif();
    match write_geotiff(&tif, w as u32, h as u32, gsd, x0, y0, &rgb) {
        Ok(()) => println!(
            "  wrote {} ({:.1} MB, extent {:.1}x{:.1} m)",
            tif,
            rgb.len() as f64 / 1e6,
            xmax - xmin,
            ymax - ymin
        ),
        Err(e) => eprintln!("  [ortho] 写 GeoTIFF 失败: {e}"),
    }

    let png = out.ortho_preview_png();
    if let Some(img) = RgbImage::from_raw(w as u32, h as u32, rgb) {
        if let Ok(mut f) = fs::File::create(&png) {
            let _ = DynamicImage::ImageRgb8(img).write_to(&mut f, ImageFormat::Png);
        }
    }
}

/// Minimal camera model used by the cheap orthophoto pipeline:
/// world-to-camera pose + full-resolution intrinsics + source image path.
///
/// The extrinsic convention matches `pixel_to_ground` / `world_to_pixel`:
/// a world point `X` maps to camera coordinates as `x_c = R · X + t`, so the
/// camera center in world coordinates is `C = −Rᵀ · t`.
///
/// Intrinsics are given at the **full image resolution** (i.e. `w × h`), not
/// at the feature resolution — `load_cheap_cams` rescales `f`/`cx`/`cy` from
/// the JSON's feature-resolution values before constructing this struct.
struct CheapCam {
    /// World-to-camera rotation matrix `R` (3×3, orthonormal).
    r: Matrix3<f64>,

    /// World-to-camera translation vector `t`; camera center is `−Rᵀ · t`.
    t: Vector3<f64>,

    /// Focal length in pixels at full resolution (`w × h`).
    f: f64,

    /// Principal point `x` coordinate in pixels at full resolution.
    cx: f64,

    /// Principal point `y` coordinate in pixels at full resolution.
    cy: f64,

    /// Path to the source image on disk; used to read pixel colors during
    /// ortho accumulation and to match pose entries to images.
    path: String,

    /// Source image width in pixels (full resolution).
    w: u32,

    /// Source image height in pixels (full resolution).
    h: u32,
}

/// Parses `camera_poses.json` (same keys as `load_cams` above:
/// `poses[i].{image,R,t,f,cx,cy}`).
///
/// `f`/`cx`/`cy` in the JSON are given at the feature resolution and are
/// rescaled to the full image resolution. Intrinsics are read per image, and
/// entries whose image is missing are skipped.
///
/// # Parameters
/// - `paths`: file paths of the input images; used both to match each pose
///   entry to an image (by substring match on `image`) and to read the full
///   image dimensions;
/// - `out`: project output paths; `out.camera_poses_json()` is the JSON file
///   to read.
///
/// # Returns
/// - A vector of `CheapCam` in pose order, one per successfully parsed and
///   matched pose entry. Empty if the JSON file cannot be read/parsed, has
///   fewer than 2 poses, or no pose entry matches a known image.
///
/// # Notes
/// - Single-camera assumption: `cx`/`cy` are taken from the first pose
///   (same as `load_cams`), then scaled by the per-image resolution factor;
/// - `f` defaults to `1.2 * max(w, h)` if missing;
/// - Per-image scale factors `sx = w / fw`, `sy = h / fh` are derived from
///   `crate::imgproc::feature_dimensions(w, h)`;
/// - Entries missing `image`, `R`, or `t` are skipped silently.
fn load_cheap_cams(paths: &[String], out: &crate::types::Paths) -> Vec<CheapCam> {
    let Ok(s) = fs::read_to_string(out.camera_poses_json()) else {
        return Vec::new();
    };
    let Ok(data) = serde_json::from_str::<serde_json::Value>(&s) else {
        return Vec::new();
    };
    let Some(poses) = data["poses"].as_array() else {
        return Vec::new();
    };
    if poses.len() < 2 {
        return Vec::new();
    }

    // 单相机假设：cx/cy 取首个 pose（同 load_cams）。
    let jcx = poses[0]["cx"].as_f64().unwrap_or(0.0);
    let jcy = poses[0]["cy"].as_f64().unwrap_or(0.0);

    let mut cams = Vec::new();
    for pv in poses {
        let Some(fname) = pv["image"].as_str() else {
            continue;
        };
        let Some(img_idx) = paths.iter().position(|p| p.contains(fname)) else {
            continue;
        };
        let Ok((w, h)) = image::image_dimensions(&paths[img_idx]) else {
            continue;
        };
        let (fw, fh) = crate::imgproc::feature_dimensions(w, h);
        let sx = w as f64 / fw as f64;
        let sy = h as f64 / fh as f64;
        let f_full = pv["f"].as_f64().unwrap_or(1.2 * w.max(h) as f64) * sx;

        let r = match pv["R"].as_array().and_then(|ra| {
            Some(Matrix3::new(
                ra[0][0].as_f64()?, ra[0][1].as_f64()?, ra[0][2].as_f64()?,
                ra[1][0].as_f64()?, ra[1][1].as_f64()?, ra[1][2].as_f64()?,
                ra[2][0].as_f64()?, ra[2][1].as_f64()?, ra[2][2].as_f64()?,
            ))
        }) {
            Some(m) => m,
            None => continue,
        };
        let t = match pv["t"].as_array().and_then(|ta| {
            Some(Vector3::new(ta[0].as_f64()?, ta[1].as_f64()?, ta[2].as_f64()?))
        }) {
            Some(v) => v,
            None => continue,
        };

        cams.push(CheapCam {
            r,
            t,
            f: f_full,
            cx: jcx * sx,
            cy: jcy * sy,
            path: paths[img_idx].clone(),
            w,
            h,
        });
    }
    cams
}

/// Loads sparse 3D points from a PLY file at `out.sparse_ply()`.
///
/// Parses the ASCII PLY body by skipping the 10-line header and reading
/// whitespace-separated lines of the form `x y z r g b ...` (at least 6
/// columns). Points whose RGB is exactly `(255, 0, 0)` (pure red) are
/// treated as error/invalid markers and skipped; the remaining points are
/// returned as `(x, y, z)` tuples.
///
/// # Parameters
/// - `out`: project output paths; `out.sparse_ply()` is the PLY file to
///   read.
///
/// # Returns
/// - A vector of `(x, y, z)` coordinates for every valid point, in file
///   order. Empty if the file cannot be read, has no body lines, or every
///   line fails to parse.
///
/// # Notes
/// - The 10-line header skip is hard-coded, matching the fixed header
///   layout of the PLY files written by this project;
/// - Lines with fewer than 6 columns, or with non-numeric `x`/`y`/`z`,
///   are silently skipped;
/// - The `(255, 0, 0)` filter is the project's convention for marking
///   invalid points (e.g. failed triangulation) in the sparse cloud.
fn load_sparse_points(out: &crate::types::Paths) -> Vec<(f64, f64, f64)> {
    let mut pts = Vec::new();
    if let Ok(sp) = fs::read_to_string(out.sparse_ply()) {
        for line in sp.lines().skip(10) {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() >= 6 {
                if p[3] == "255" && p[4] == "0" && p[5] == "0" {
                    continue;
                }
                if let (Ok(x), Ok(y), Ok(z)) = (p[0].parse(), p[1].parse(), p[2].parse()) {
                    pts.push((x, y, z));
                }
            }
        }
    }
    pts
}

/// Builds a dense Digital Surface Model (DSM) raster from sparse 3D points.
///
/// # Algorithm
///
/// 1. **Coarse binning**: creates a grid of `4.0`-unit cells covering the
///    ortho image extent `(ow·gsd) × (oh·gsd)`, with dimensions
///    `gw = ceil(ow·gsd / 4) + 1`, `gh = ceil(oh·gsd / 4) + 1`. Each sparse
///    point `(x, y, z)` is mapped to cell
///    `(i, j) = (floor((x − x0)/cell), floor((y0 − y)/cell))` and binned
///    there. Points that fall outside `[0, gw) × [0, gh)` are dropped.
/// 2. **Per-cell median**: each non-empty cell's height is the **median** of
///    its `z` values (robust to outliers). Empty cells stay `NaN`.
/// 3. **Hole filling**: iteratively replaces `NaN` cells with the mean of
///    their 4-connected non-`NaN` neighbours, for up to `gw + gh` rounds.
///    This bleeds border values inward so isolated empty regions adjacent to
///    data get filled; cells that remain unreachable stay `NaN`.
/// 4. **Bilinear upsampling**: samples the coarse median grid at every
///    output pixel `(px, py)` using `(gx, gy) = (px·gsd/cell, py·gsd/cell)`.
///    Output pixels whose 4 surrounding cells are not all finite get `0.0`.
///
/// # Parameters
/// - `sparse`: sparse 3D points as `(x, y, z)`; `x`/`y` in the same world
///   units as `x0`/`y0`/`gsd`;
/// - `x0`: world `x` of output pixel `(0, 0)` (top-left);
/// - `y0`: world `y` of output pixel `(0, 0)` — the binning uses
///   `(y0 − y) / cell`, so world `y` decreases as the output raster row
///   index increases (Y-down raster convention);
/// - `gsd`: ground sample distance of the output raster, in world units per
///   pixel;
/// - `ow`, `oh`: output DSM width and height in pixels.
///
/// # Returns
/// - A `Vec<f32>` of length `ow · oh` in row-major order (`dsm[py·ow + px]`),
///   holding the interpolated surface height. Pixels outside the coarse grid
///   or whose bilinear neighbourhood still contains `NaN` are `0.0`.
///
/// # Notes
/// - The cell size is hard-coded to `4.0` world units; a different value
///   requires editing this function;
/// - `z` values are assumed finite and comparable; a `NaN` in the input
///   would poison its bin's median (sorting with `partial_cmp().unwrap()`);
/// - Hole filling is bounded by `gw + gh` rounds — enough for any connected
///   empty region to be reached from the nearest non-empty cell, but not a
///   general inpainting routine.
fn build_dsm(sparse: &[(f64, f64, f64)], x0: f64, y0: f64, gsd: f64, ow: usize, oh: usize) -> Vec<f32> {
    let cell = 4.0;
    let gw = ((ow as f64 * gsd) / cell).ceil() as usize + 1;
    let gh = ((oh as f64 * gsd) / cell).ceil() as usize + 1;
    let mut grid: Vec<Vec<f64>> = vec![Vec::new(); gw * gh];
    for &(x, y, z) in sparse {
        let i = ((x - x0) / cell).floor();
        let j = ((y0 - y) / cell).floor();
        if i < 0.0 || j < 0.0 {
            continue;
        }
        let (i, j) = (i as usize, j as usize);
        if i < gw && j < gh {
            grid[j * gw + i].push(z);
        }
    }
    let mut med: Vec<f64> = vec![f64::NAN; gw * gh];
    for (k, g) in grid.iter().enumerate() {
        if !g.is_empty() {
            let mut g = g.clone();
            g.sort_by(|a, b| a.partial_cmp(b).unwrap());
            med[k] = g[g.len() / 2];
        }
    }
    // 扩散填洞（粗格全空的角落扩散到边界值附近）。
    for _ in 0..(gw + gh) {
        let mut next = med.clone();
        for j in 0..gh {
            for i in 0..gw {
                let k = j * gw + i;
                if med[k].is_nan() {
                    let mut s = 0.0f64;
                    let mut n = 0i32;
                    for (di, dj) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)] {
                        let ni = i as isize + di;
                        let nj = j as isize + dj;
                        if ni >= 0 && nj >= 0 && (ni as usize) < gw && (nj as usize) < gh {
                            let nk = nj as usize * gw + ni as usize;
                            if !med[nk].is_nan() {
                                s += med[nk];
                                n += 1;
                            }
                        }
                    }
                    if n > 0 {
                        next[k] = s / n as f64;
                    }
                }
            }
        }
        med = next;
    }
    // 双线性上采样到 ortho 分辨率。
    let mut dsm = vec![0.0f32; ow * oh];
    for py in 0..oh {
        for px in 0..ow {
            let gx = (px as f64 * gsd) / cell;
            let gy = (py as f64 * gsd) / cell;
            let xi = gx.floor() as usize;
            let yi = gy.floor() as usize;
            let x2 = (xi + 1).min(gw - 1);
            let y2 = (yi + 1).min(gh - 1);
            let fx = gx - xi as f64;
            let fy = gy - yi as f64;
            let d00 = med[yi * gw + xi];
            let d10 = med[yi * gw + x2];
            let d01 = med[y2 * gw + xi];
            let d11 = med[y2 * gw + x2];
            if d00.is_nan() || d10.is_nan() || d01.is_nan() || d11.is_nan() {
                dsm[py * ow + px] = 0.0;
            } else {
                let v = (1.0 - fx) * (1.0 - fy) * d00
                    + fx * (1.0 - fy) * d10
                    + (1.0 - fx) * fy * d01
                    + fx * fy * d11;
                dsm[py * ow + px] = v as f32;
            }
        }
    }
    dsm
}

/// Intersects the camera ray of image pixel `(u, v)` with the plane
/// `z = ground_z` and returns the world `(x, y)` of the hit point.
///
/// # Parameters
/// - `cam`: camera parameters (rotation `R`, translation `t`, focal length
///   `f`, principal point `cx`/`cy`), with pixel coordinates in the camera's
///   own image resolution;
/// - `u`, `v`: pixel coordinates in the camera image;
/// - `ground_z`: height of the ground plane in world coordinates.
///
/// # Returns
/// - `Some((x, y))`: world coordinates where the ray hits the plane;
/// - `None`: the ray is parallel to the plane (`|d_world.z| < 1e-9`) or the
///   intersection lies behind the camera (`t < 0`).
///
/// # Notes
/// - The pixel is first converted to a direction in camera coordinates as
///   `((u − cx)/f, (v − cy)/f, 1)`, rotated into world coordinates by
///   `Rᵀ`, and the camera center is `−Rᵀ t` (i.e. `t` is the world-to-camera
///   translation, so `C = −Rᵀ t`);
/// - Rays that never reach the plane (z ≈ 0 direction) or only reach it
///   behind the camera are rejected rather than returning a bogus point.
fn pixel_to_ground(cam: &CheapCam, u: f64, v: f64, ground_z: f64) -> Option<(f64, f64)> {
    let d_cam = Vector3::new((u - cam.cx) / cam.f, (v - cam.cy) / cam.f, 1.0);
    let r_w = cam.r.transpose();
    let d_world = r_w * d_cam;
    let c_world = -(r_w * cam.t);
    if d_world.z.abs() < 1e-9 {
        return None;
    }
    let t = (ground_z - c_world.z) / d_world.z;
    if t < 0.0 {
        return None;
    }
    let p = c_world + d_world * t;
    Some((p.x, p.y))
}

/// Projects the world point `(wx, wy, ground_z)` into the image of `cam`
/// and returns its pixel coordinates `(u, v)`.
///
/// This is the inverse of `pixel_to_ground`: it transforms the world point
/// into camera coordinates, applies the pinhole projection, and rejects
/// points that are behind the camera or fall outside the image bounds.
///
/// # Parameters
/// - `cam`: camera parameters (rotation `R`, translation `t`, focal length
///   `f`, principal point `cx`/`cy`, image size `w`/`h`), with pixel
///   coordinates in the camera's own image resolution;
/// - `wx`, `wy`: world `x`/`y` of the point to project;
/// - `ground_z`: world `z` of the point (typically the ground plane height,
///   but any finite `z` works).
///
/// # Returns
/// - `Some((u, v))`: pixel coordinates in `cam`'s image, in `[0, w−1] ×
///   [0, h−1]`;
/// - `None` if the point is behind the camera (`xc.z <= 0`) or its
///   projection falls outside the image bounds:
///   `u < 0 || v < 0 || u >= w−1 || v >= h−1`.
///
/// # Notes
/// - Camera coordinates are `xc = R · [wx, wy, ground_z]ᵀ + t`, i.e. `t` is
///   the world-to-camera translation (consistent with `pixel_to_ground`,
///   which uses camera center `−Rᵀ t`);
/// - The upper bound check is `>= w−1` / `>= h−1` (not `>= w` / `>= h`),
///   so the last row/column of pixels is excluded — the bounds check keeps
///   one pixel of margin from the image border;
/// - The depth test is `xc.z <= 0.0` (a point exactly on the camera plane
///   is rejected, avoiding division by zero).
fn world_to_pixel(cam: &CheapCam, wx: f64, wy: f64, ground_z: f64) -> Option<(f64, f64)> {
    let xc = cam.r * Vector3::new(wx, wy, ground_z) + cam.t;
    if xc.z <= 0.0 {
        return None;
    }
    let u = cam.f * xc.x / xc.z + cam.cx;
    let v = cam.f * xc.y / xc.z + cam.cy;
    if u < 0.0 || v < 0.0 || u >= cam.w as f64 - 1.0 || v >= cam.h as f64 - 1.0 {
        return None;
    }
    Some((u, v))
}

/// 中位数（会排序传入切片；切片须非空）。
fn median_slice(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Separable 5-tap binomial blur (≈ a Gaussian with σ ≈ 1), used as the
/// blur input for an unsharp mask.
///
/// # Algorithm
/// Applies the 1D kernel `[1, 4, 6, 4, 1] / 16` horizontally, then vertically.
/// Out-of-bounds taps are simply dropped (the kernel is truncated at the
/// image borders rather than clamped or reflected), and the remaining taps
/// are still divided by `16`, so border pixels are slightly darker than the
/// interior equivalent.
///
/// # Parameters
/// - `src`: input image samples in row-major order (`src[y * w + x]`),
///   length `w * h`;
/// - `w`: image width in pixels;
/// - `h`: image height in pixels.
///
/// # Returns
/// - A new image buffer of the same shape (`w * h`, row-major) containing the
///   blurred result. Allocates two `f32` buffers of size `w * h`.
///
/// # Notes
/// - The 5-tap binomial kernel is `[1, 4, 6, 4, 1] / 16`, whose variance is
///   1 sample, i.e. ≈ a unit-σ Gaussian; it is the standard cheap
///   approximation used inside unsharp masks;
/// - Because out-of-bounds taps are dropped without renormalizing, the
///   effective kernel mass at the 1-2 pixel border is < 1. If exact
///   brightness preservation near borders matters, use `gaussian5` only in
///   the interior, or renormalize per-pixel.
fn gaussian5(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    // 水平
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 6.0 * src[row + x];
            if x >= 1 {
                acc += 4.0 * src[row + x - 1];
            }
            if x >= 2 {
                acc += src[row + x - 2];
            }
            if x + 1 < w {
                acc += 4.0 * src[row + x + 1];
            }
            if x + 2 < w {
                acc += src[row + x + 2];
            }
            tmp[row + x] = acc / 16.0;
        }
    }
    // 垂直
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 6.0 * tmp[row + x];
            if y >= 1 {
                acc += 4.0 * tmp[row - w + x];
            }
            if y >= 2 {
                acc += tmp[row - 2 * w + x];
            }
            if y + 1 < h {
                acc += 4.0 * tmp[row + w + x];
            }
            if y + 2 < h {
                acc += tmp[row + 2 * w + x];
            }
            dst[row + x] = acc / 16.0;
        }
    }
    dst
}

/// Applies an unsharp mask to an RGB image in place:
///
///   out = in + amount × (in − gaussian5(in))
///
/// per channel, with the result clamped to `[0, 255]` and rounded back to
/// `u8`. A suggested `amount` range is 0.3–0.7.
///
/// # Algorithm
/// 1. Split the `RgbImage` into three `f32` planes (R, G, B).
/// 2. For each plane, compute a 5-tap binomial blur via `gaussian5` and add
///    `amount × (original − blurred)` back to the original.
/// 3. Clamp each channel to `[0, 255]`, round to the nearest integer, and
///    write the result back into `img`.
///
/// # Parameters
/// - `img`: RGB image to sharpen, modified in place;
/// - `amount`: sharpening strength. `0.0` is a no-op; suggested range is
///   0.3–0.7. Larger values amplify noise and edge halos.
///
/// # Returns
/// - Nothing; `img` is mutated in place.
///
/// # Notes
/// - Each channel is processed independently (no luminance-preserving
///   weighting), so strong `amount` values can introduce per-channel
///   clipping / color fringes at high-contrast edges;
/// - The unsharp mask relies on `gaussian5`'s border behavior: its
///   unnormalized edge kernel means border pixels have slightly less blur
///   weight, but since the mask is `in − blur`, the effect is a mild
///   border-contrast boost rather than a brightness shift;
/// - Internally allocates three `w * h` `f32` planes plus the `gaussian5`
///   temporaries (two more `w * h` buffers per channel pass).
fn unsharp_mask(img: &mut RgbImage, amount: f32) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let n = w * h;
    let mut planes: [Vec<f32>; 3] = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for (i, px) in img.pixels().enumerate() {
        planes[0][i] = px[0] as f32;
        planes[1][i] = px[1] as f32;
        planes[2][i] = px[2] as f32;
    }
    for c in 0..3 {
        let blur = gaussian5(&planes[c], w, h);
        for i in 0..n {
            let v = planes[c][i] + amount * (planes[c][i] - blur[i]);
            planes[c][i] = v.clamp(0.0, 255.0);
        }
    }
    for (i, px) in img.pixels_mut().enumerate() {
        px[0] = planes[0][i].round() as u8;
        px[1] = planes[1][i].round() as u8;
        px[2] = planes[2][i].round() as u8;
    }
}

/// Generates a simplified orthophoto `ortho_cheap.png` and returns whether the
/// file was successfully written.
///
/// # Algorithm
///
/// 1. **Load inputs**: read cheap camera poses via `load_cheap_cams` and
///    sparse 3D points via `load_sparse_points`. The ground height `ground_z`
///    is the median `z` of the sparse points (or `0.0` if there are none).
/// 2. **Scale estimation**: compute camera centers `C = −Rᵀt`, median
///    flight altitude `median_alt = median(|C.z − ground_z|)`, median focal
///    length `median_f`, and the natural ground sample distance
///    `natural_gsd = median_alt / median_f`.
/// 3. **World bounding box**: take the sparse point-cloud `x`/`y` extent,
///    falling back to the camera-center extent if the sparse cloud is
///    missing/degenerate. Add a 20-unit margin. (Using camera centers with
///    a large margin would pull in oblique/nodata edge regions and produce
///    bad data.)
/// 4. **GSD cap**: choose `gsd = max(natural_gsd, long_side / 5000)` so the
///    longer side of the ortho image is at most ~5000 px.
/// 5. **Ortho grid**: `ow × oh` pixels, top-left at `(xmin, ymax)`, `y`
///    decreasing southward (Y-down raster convention).
/// 6. **Coarse DSM**: build a coarse DSM via `build_dsm` so that pixels are
///    back-projected at local surface height instead of a single ground
///    plane (terrain relief can be ~80 units). `z_min`/`z_max` bound the
///    valid DSM heights and are used to compute each camera's ground
///    footprint.
/// 7. **Per-camera accumulation**: for each camera, take its image corners
///    projected to both `z_min` and `z_max` to get the ground footprint in
///    the ortho grid; for every grid pixel in that footprint, use the local
///    DSM height to back-project the pixel into the camera (`world_to_pixel`),
///    sample the image color, and accumulate it weighted by
///    `cos⁴(incidence) × radial_falloff²` — a near-nadir, near-principal-
///    point pixel dominates, while oblique/edge pixels barely contribute.
///    This reduces ghosting from roof-height mismatches.
/// 8. **Normalize**: divide accumulated RGB by the weight sum per pixel;
///    pixels with zero total weight stay black.
/// 9. **Sharpen**: apply an unsharp mask with `amount = 0.5` to enhance
///    building edges, then save to `out.ortho_cheap_png()`.
///
/// # Parameters
/// - `paths`: input image file paths; passed to `load_cheap_cams` to match
///   pose entries and read image dimensions;
/// - `out`: project output paths; provides `camera_poses_json()` (read),
///   `sparse_ply()` (read), and `ortho_cheap_png()` (write target).
///
/// # Returns
/// - `true` if the ortho image was saved (the `save` result is currently
///   ignored — see `# Notes`);
/// - `false` if no camera poses could be loaded, or the sparse/bbox extent
///   is degenerate after fallback.
///
/// # Notes
/// - The `image.save(...)` return value is discarded (`let _ = ...`), so
///   `true` does not strictly guarantee the file was written; it only
///   means the pipeline reached the save call;
/// - The 20-unit bbox margin and the `5000`-px long-side cap are hard-coded;
/// - The local DSM height is used for back-projection but the `z_local <= 0`
///   test treats `0.0` as "no data" — consistent with `build_dsm`'s
///   out-of-range sentinel, so valid terrain at exactly `z = 0` would be
///   skipped;
/// - Per-pixel color is sampled from the nearest integer pixel
///   (`u.round()`, `v.round()`), clamped to the image bounds, so
///   sub-pixel resampling is not performed (cheap-ortho trade-off).
fn generate_cheap_ortho(paths: &[String], out: &crate::types::Paths) -> bool {
    let cams = load_cheap_cams(paths, out);
    if cams.is_empty() {
        return false;
    }
    let sparse = load_sparse_points(out);
    let ground_z = if sparse.is_empty() {
        0.0
    } else {
        let mut zs: Vec<f64> = sparse.iter().map(|p| p.2).collect();
        median_slice(&mut zs)
    };

    // 1) 相机中心 + 航高/焦距（先算 GSD 相关量）。
    let centers: Vec<Vector3<f64>> = cams.iter().map(|c| -(c.r.transpose() * c.t)).collect();
    let mut alts: Vec<f64> = centers.iter().map(|c| (c.z - ground_z).abs().max(1.0)).collect();
    let median_alt = median_slice(&mut alts);
    let mut fs: Vec<f64> = cams.iter().map(|c| c.f).collect();
    let median_f = median_slice(&mut fs);
    let natural_gsd = median_alt / median_f.max(1.0);

    // 2) 世界 bbox：sparse 点云 x/y 范围 + 小余量（20m，覆盖建筑边缘）。
    //    sparse 覆盖真实场景；相机中心 + 大余量会把边缘斜视/无高度数据区也圈进来 → 异常数据。
    let mut cxmin = f64::MAX;
    let mut cxmax = f64::MIN;
    let mut cymin = f64::MAX;
    let mut cymax = f64::MIN;
    for c in &centers {
        cxmin = cxmin.min(c.x);
        cxmax = cxmax.max(c.x);
        cymin = cymin.min(c.y);
        cymax = cymax.max(c.y);
    }
    let mut sxmin = f64::MAX;
    let mut sxmax = f64::MIN;
    let mut symin = f64::MAX;
    let mut symax = f64::MIN;
    for &(x, y, _) in &sparse {
        sxmin = sxmin.min(x);
        sxmax = sxmax.max(x);
        symin = symin.min(y);
        symax = symax.max(y);
    }
    // sparse 缺失/退化时退回相机中心范围。
    if !sxmin.is_finite() || sxmax - sxmin < 1.0 || symax - symin < 1.0 {
        sxmin = cxmin;
        sxmax = cxmax;
        symin = cymin;
        symax = cymax;
    }
    if !sxmin.is_finite() || sxmax - sxmin < 1.0 {
        return false;
    }
    let margin = 20.0;
    let xmin = sxmin - margin;
    let xmax = sxmax + margin;
    let ymin = symin - margin;
    let ymax = symax + margin;

    // 3) GSD 封顶 ~5000px 长边。
    let long_side = (xmax - xmin).max(ymax - ymin);
    let gsd = natural_gsd.max(long_side / 5000.0);

    // 4) 正射网格（左上角 (xmin, ymax)，y 向南递减）。
    let ow = ((xmax - xmin) / gsd).ceil() as usize;
    let oh = ((ymax - ymin) / gsd).ceil() as usize;
    let (x0, y0) = (xmin, ymax);
    println!(
        "  [cheap_ortho] grid {}x{} gsd={:.3} m/px ({} cams, {} pts)",
        ow, oh, gsd, cams.len(), sparse.len()
    );
    let n = ow * oh;
    let mut rsum = vec![0.0f32; n];
    let mut gsum = vec![0.0f32; n];
    let mut bsum = vec![0.0f32; n];
    let mut wsum = vec![0.0f32; n];

    // 4.5) 粗 DSM：按局部高度投影，而非单一地面平面（地形起伏 ~80m）。
    let dsm = build_dsm(&sparse, x0, y0, gsd, ow, oh);
    let mut z_min = ground_z;
    let mut z_max = ground_z;
    for &z in &dsm {
        if z > 0.0 {
            z_min = z_min.min(z as f64);
            z_max = z_max.max(z as f64);
        }
    }

    // 5) 逐相机把可见区像素反投影到图像取色，按正对度加权累加（越斜视越不参与，缓解错位糊）。
    for (ci, cam) in cams.iter().enumerate() {
        let Ok(img) = image::open(&cam.path) else {
            continue;
        };
        let img = img.to_rgb8();
        let (iw, ih) = (img.width(), img.height());
        println!("  [cheap_ortho] camera {}/{} ({}x{})", ci + 1, cams.len(), iw, ih);
        let cc = centers[ci];
        let half_w = cam.w as f64 * 0.5;
        let half_h = cam.h as f64 * 0.5;

        // 本相机图像角点 → 地面（z_min/z_max 两个极端）→ 正射 bbox。
        let mut cxmin = f64::MAX;
        let mut cxmax = f64::MIN;
        let mut cymin = f64::MAX;
        let mut cymax = f64::MIN;
        let (w, h) = (cam.w as f64, cam.h as f64);
        for (u, v) in [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)] {
            for z in [z_min, z_max] {
                if let Some((x, y)) = pixel_to_ground(cam, u, v, z) {
                    cxmin = cxmin.min(x);
                    cxmax = cxmax.max(x);
                    cymin = cymin.min(y);
                    cymax = cymax.max(y);
                }
            }
        }
        if !cxmin.is_finite() {
            continue;
        }
        let px0 = (((cxmin - x0) / gsd).floor() as isize).max(0) as usize;
        let px1 = (((cxmax - x0) / gsd).ceil() as usize).min(ow);
        let py0 = (((y0 - cymax) / gsd).floor() as isize).max(0) as usize;
        let py1 = (((y0 - cymin) / gsd).ceil() as usize).min(oh);

        for py in py0..py1 {
            for px in px0..px1 {
                let z_local = dsm[py * ow + px] as f64;
                if z_local <= 0.0 {
                    continue;
                }
                let wx = x0 + px as f64 * gsd;
                let wy = y0 - py as f64 * gsd;
                if let Some((u, v)) = world_to_pixel(cam, wx, wy, z_local) {
                    // 正对度权重 = cos⁴(入射角) × 图像中心径向衰减²。
                    // 相机中心越在表面点正上方、像素离主点越近，权重越大；斜视/图边相机几乎不参与，
                    // 从而削弱因屋顶高度错导致的错位平均（房区糊）。平地区正对相机权重本就占优，变化很小。
                    let ddx = wx - cc.x;
                    let ddy = wy - cc.y;
                    let ddz = z_local - cc.z;
                    let dist = (ddx * ddx + ddy * ddy + ddz * ddz).sqrt();
                    if dist < 1e-6 {
                        continue;
                    }
                    let cos_inc = (cc.z - z_local) / dist;
                    let c2 = cos_inc * cos_inc;
                    let dx = (u - cam.cx) / half_w;
                    let dy = (v - cam.cy) / half_h;
                    let r2 = dx * dx + dy * dy;
                    let falloff = (1.0 - r2.min(1.0)).max(0.0);
                    let wgt = c2 * c2 * falloff * falloff;
                    if wgt <= 0.0 {
                        continue;
                    }
                    let (ui, vi) = (u.round() as u32, v.round() as u32);
                    let p = img.get_pixel(ui.min(iw - 1), vi.min(ih - 1));
                    let idx = py * ow + px;
                    let wf = wgt as f32;
                    rsum[idx] += p[0] as f32 * wf;
                    gsum[idx] += p[1] as f32 * wf;
                    bsum[idx] += p[2] as f32 * wf;
                    wsum[idx] += wf;
                }
            }
        }
    }

    // 6) 归一化（按权重和）→ RgbImage。
    let mut image = RgbImage::new(ow as u32, oh as u32);
    for (idx, p) in image.pixels_mut().enumerate() {
        if wsum[idx] > 0.0 {
            let w = wsum[idx];
            p[0] = (rsum[idx] / w) as u8;
            p[1] = (gsum[idx] / w) as u8;
            p[2] = (bsum[idx] / w) as u8;
        } else {
            p[0] = 0;
            p[1] = 0;
            p[2] = 0;
        }
    }

    // 7) 锐化：unsharp mask（原图 + amount×(原图 − 高斯模糊)），提房区边缘。
    unsharp_mask(&mut image, 0.5);

    println!("  cheap ortho {}x{} @ gsd={:.4} m/px (ground_z={:.1})", ow, oh, gsd, ground_z);
    let _ = image.save(out.ortho_cheap_png());
    true
}

/// 简化正射独立入口：SfM 之后直接用相机位姿 + sparse 点云拼一张快速正射（无需 mesh/dense），
/// 写 `ortho_cheap.png`，供快速预览。不依赖 MVS/网格。
pub fn run_cheap_ortho(paths: &[String], out: &crate::types::Paths) {
    if !generate_cheap_ortho(paths, out) {
        eprintln!("  [cheap_ortho] 无相机位姿或 sparse 点云，跳过（请先跑 -stage=sfm）");
    }
}
