use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::time::Instant;

use cubecl::prelude::*;
use image::RgbImage;
use indicatif::{ProgressBar, ProgressStyle};
use nalgebra::{Matrix3, Vector3};
use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::imgproc::feature_dimensions;
use crate::sfm::CameraIntrinsics;
use crate::types::RANSAC_SEED;

/// NCC 核每组线程数（wgpu 单维工作组上限 65535，单维线程上限通常 256）
const CUBE_THREADS: u32 = 256;

/// 每个参考相机用于多视图代价聚合的邻帧数。
const N_NBR: usize = 8;

/// 多视图代价聚合用「相似度加权平均」（soft best-K，见 census_cost 内注释），
/// 不做硬 top-K 选择：cubecl 0.10 的 #[cube] 辅助函数无法向量化循环里的跨变量
/// top-K 移位/交换（三种写法都报 NativeExpand<f32>），只有 += 归约是安全形式。

/// 核内 popcount（SWAR，cubecl 无内置 count_ones）。
#[cube]
fn popcount(mut x: u32) -> u32 {
    x = x - ((x >> 1) & 0x55555555u32);
    x = (x & 0x33333333u32) + ((x >> 2) & 0x33333333u32);
    x = (x + (x >> 4)) & 0x0F0F0F0Fu32;
    x = x + (x >> 8);
    x = x + (x >> 16);
    x & 0x3Fu32
}

/// 单像素对单源图的 Census 代价（cubecl 辅助，内联）。源图/位姿为打包数组，用 base 偏移取第 k 个源。
#[allow(unused_assignments)]
#[cube]
fn census_for_pixel(
    ref_census: &Array<u32>,
    src_census: &Array<u32>,
    src_base: usize,
    r_sr: &Array<f32>,
    r_base: usize,
    t_sr: &Array<f32>,
    t_base: usize,
    f_src: &Array<f32>,
    f_base: usize,
    f_ref: f32,
    cx: f32,
    cy: f32,
    iw: usize,
    ih: usize,
    half: usize,
    x: usize,
    y: usize,
    d_plane: f32,
    n0: f32,
    n1: f32,
    n2: f32,
) -> f32 {
    let fs = f_src[f_base];
    let mut hamming = 0u32;
    let mut n = 0.0f32;

    let x_s = i64::cast_from(x);
    let y_s = i64::cast_from(y);
    let half_s = i64::cast_from(half);
    let iw_s = i64::cast_from(iw);
    let ih_s = i64::cast_from(ih);

    for dy in -half_s..=half_s {
        let ry = y_s + dy;
        if ry >= 0 && ry < ih_s {
            for dx in -half_s..=half_s {
                let rx = x_s + dx;
                if rx >= 0 && rx < iw_s {
                    let rxf = f32::cast_from(rx);
                    let ryf = f32::cast_from(ry);
                    let u_r = (rxf - cx) / f_ref;
                    let v_r = (ryf - cy) / f_ref;
                    let dot = n0 * u_r + n1 * v_r + n2;

                    let rr0 = r_sr[r_base] * u_r
                        + r_sr[r_base + 1] * v_r
                        + r_sr[r_base + 2]
                        + t_sr[t_base] * dot / d_plane;
                    let rr1 = r_sr[r_base + 3] * u_r
                        + r_sr[r_base + 4] * v_r
                        + r_sr[r_base + 5]
                        + t_sr[t_base + 1] * dot / d_plane;
                    let rr2 = r_sr[r_base + 6] * u_r
                        + r_sr[r_base + 7] * v_r
                        + r_sr[r_base + 8]
                        + t_sr[t_base + 2] * dot / d_plane;

                    if rr2.abs() > 1e-9f32 {
                        let sx = fs * rr0 / rr2 + cx;
                        let sy = fs * rr1 / rr2 + cy;
                        let sxi = i64::cast_from(sx + 0.5f32);
                        let syi = i64::cast_from(sy + 0.5f32);
                        if sxi >= 0 && sxi < iw_s && syi >= 0 && syi < ih_s {
                            let ridx = usize::cast_from(ry) * iw + usize::cast_from(rx);
                            let sidx = usize::cast_from(syi) * iw + usize::cast_from(sxi);
                            let sbase = src_base + sidx * 3;
                            hamming += popcount(ref_census[ridx * 3] ^ src_census[sbase])
                                + popcount(ref_census[ridx * 3 + 1] ^ src_census[sbase + 1])
                                + popcount(ref_census[ridx * 3 + 2] ^ src_census[sbase + 2]);
                            n += 1.0f32;
                        }
                    }
                }
            }
        }
    }

    let mut result = 0.0f32;
    if n < 9.0f32 {
        result = -1.0f32;
    } else {
        result = 1.0f32 - f32::cast_from(hamming) / (n * 80.0f32);
    }
    result
}

/// 单像素对多个源图的 Census 相似度加权均值（soft best-K，cubecl 辅助，内联）。无效返回 -1.0。
#[allow(unused_assignments)]
#[cube]
fn census_cost(
    ref_census: &Array<u32>,
    src_census: &Array<u32>,
    n_px: usize,
    r_sr: &Array<f32>,
    t_sr: &Array<f32>,
    f_src: &Array<f32>,
    f_ref: f32,
    cx: f32,
    cy: f32,
    iw: usize,
    ih: usize,
    half: usize,
    n_nbr: usize,
    x: usize,
    y: usize,
    d: f32,
    n0: f32,
    n1: f32,
    n2: f32,
) -> f32 {
    let xf = f32::cast_from(x);
    let yf = f32::cast_from(y);
    let u = (xf - cx) / f_ref;
    let v = (yf - cy) / f_ref;
    let d_plane = d * (n0 * u + n1 * v + n2);
    let mut result = 0.0f32;
    if d_plane.abs() < 1e-9f32 {
        result = -1.0f32;
    } else {
        // soft best-K：相似度加权平均（weight = sim^4）。被遮挡/发散的源视图相似度低、
        // sim^4 权重几乎为 0，高相似度（未被遮挡）源视图主导，效果逼近 hard best-K
        // （K≈2~3）。为什么不用硬 top-K 选择：cubecl 0.10 的 #[cube] 辅助函数对循环里
        // 跨变量的 top-K 移位/交换无法向量化，三种写法（4 级/3 级 else-if、冒泡交换）
        // 都报 NativeExpand<f32> 编译错；只有 += 归约是验证过的安全形式，故用加权均值。
        let mut total = 0.0f32;
        let mut wsum = 0.0f32;
        for k in 0..n_nbr {
            let sim = census_for_pixel(
                ref_census,
                src_census,
                k * n_px * 3,
                r_sr,
                k * 9,
                t_sr,
                k * 3,
                f_src,
                k,
                f_ref,
                cx,
                cy,
                iw,
                ih,
                half,
                x,
                y,
                d_plane,
                n0,
                n1,
                n2,
            );
            if sim > -0.5f32 {
                let w = sim * sim * sim * sim;
                total += sim * w;
                wsum += w;
            }
        }
        if wsum == 0.0f32 {
            result = 0.0f32;
        } else {
            result = total / wsum;
        }
    }
    result
}

/// 核内哈希 RNG（xorshift32）。
#[cube]
fn xorshift32(mut x: u32) -> u32 {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x
}

/// PatchMatch 红黑传播 + 扰动（cubecl 内核）。
#[cube(launch_unchecked)]
fn pm_propagate(
    ref_census: &Array<u32>,
    src_census: &Array<u32>,
    r_sr: &Array<f32>,
    t_sr: &Array<f32>,
    f_src: &Array<f32>,
    depth: &mut Array<f32>,
    normal: &mut Array<f32>,
    cost: &mut Array<f32>,
    f_ref: f32,
    cx: f32,
    cy: f32,
    iw: usize,
    ih: usize,
    strip_h: usize,
    y_offset: usize,
    half: usize,
    n_nbr: usize,
    dx: i32,
    dy: i32,
    color: u32,
    dmin: f32,
    dmax: f32,
    d_perturb: f32,
    n_perturb: f32,
    seed: u32,
) {
    let idx = ABSOLUTE_POS;
    let n_local = iw * strip_h;
    let n_px = iw * ih;
    if idx < n_local {
        let x = idx % iw;
        let y = idx / iw + y_offset;
        let gidx = idx + y_offset * iw;
        if (x + y) % 2 == color as usize {
            let mut best_d = depth[gidx];
            let mut bn0 = normal[gidx * 3];
            let mut bn1 = normal[gidx * 3 + 1];
            let mut bn2 = normal[gidx * 3 + 2];
            let mut best_cost = cost[gidx];

            // 传播候选：读邻像素 (x+dx, y+dy)
            let px = x as i64 + dx as i64;
            let py = y as i64 + dy as i64;
            if px >= 0 && px < iw as i64 && py >= 0 && py < ih as i64 {
                let pidx = (py as usize) * iw + px as usize;
                let pd = depth[pidx];
                let pn0 = normal[pidx * 3];
                let pn1 = normal[pidx * 3 + 1];
                let pn2 = normal[pidx * 3 + 2];
                let c = census_cost(
                    ref_census, src_census, n_px, r_sr, t_sr, f_src, f_ref, cx, cy, iw, ih, half,
                    n_nbr, x, y, pd, pn0, pn1, pn2,
                );
                if c > best_cost {
                    best_d = pd;
                    bn0 = pn0;
                    bn1 = pn1;
                    bn2 = pn2;
                    best_cost = c;
                }
            }

            // 扰动候选：每个 pass 都做一次（4 方向×2 颜色 = 8 次/迭代）。曾试过只在每迭代末尾做
            // 1 次（do_perturb 门控，census_cost 16→9 次 ≈ -20% 耗时），但平铺航测的大片低纹理
            // 区靠扰动做随机逃逸（平坦代价下传播无梯度可用），减到 1 次后 dense.ply 明显变差，
            // 故回退为每 pass 一次——对这个场景扰动是「承重」的，不能砍。
            let mut state = xorshift32(seed ^ ((gidx as u64) * 2654435761u64) as u32);
            let r1 =
                f32::cast_from(xorshift32(state) & 0x00FF_FFFFu32) / f32::cast_from(0x00FF_FFFFu32);
            state = xorshift32(state);
            let r2 =
                f32::cast_from(xorshift32(state) & 0x00FF_FFFFu32) / f32::cast_from(0x00FF_FFFFu32);
            state = xorshift32(state);
            let r3 =
                f32::cast_from(xorshift32(state) & 0x00FF_FFFFu32) / f32::cast_from(0x00FF_FFFFu32);

            let pd = (best_d + (r1 * 2.0f32 - 1.0f32) * d_perturb).clamp(dmin, dmax);
            let pn0 = (bn0 + (r2 * 2.0f32 - 1.0f32) * n_perturb).clamp(-0.9f32, 0.9f32);
            let pn1 = (bn1 + (r3 * 2.0f32 - 1.0f32) * n_perturb).clamp(-0.9f32, 0.9f32);
            let pn2 = (1.0f32 - pn0 * pn0 - pn1 * pn1).sqrt();

            let c = census_cost(
                ref_census, src_census, n_px, r_sr, t_sr, f_src, f_ref, cx, cy, iw, ih, half,
                n_nbr, x, y, pd, pn0, pn1, pn2,
            );
            if c > best_cost {
                best_d = pd;
                bn0 = pn0;
                bn1 = pn1;
                bn2 = pn2;
                best_cost = c;
            }

            depth[gidx] = best_d;
            normal[gidx * 3] = bn0;
            normal[gidx * 3 + 1] = bn1;
            normal[gidx * 3 + 2] = bn2;
            cost[gidx] = best_cost;
        }
    }
}

/// MVS 使用的相机（位姿 + 焦距 + Census 码 + 紧凑灰度）。
/// 不长期驻留彩色图/全精度灰度，全分辨率下用 Census 码(4B)+灰度(1B) 控制内存。
struct RegCam {
    r: Matrix3<f64>,
    t: Vector3<f64>,
    f: f64,
    gray: Vec<u8>,
    path: String,
    /// 相机 GPS 海拔（ENU 米制，来自 camera_poses.json 的 gps_z）。无 GPS 时为 None。
    gps_z: Option<f64>,
}

/// 在 CPU 上计算 (2*half+1)×(2*half+1) 窗口的 Census 码（9×9 → 80 位，3×u32/像素，rayon 并行）。
/// 每个邻像素与中心比较灰度：大于中心 → 位 1，否则 → 0；中心自身跳过；越界邻域按 0。
/// 位序由本函数统一确定；Census 代价是 popcount(XOR)，对一致的字内位反转不变，故与代价核自洽。
#[allow(dead_code)] // host 参照实现；仅在 OWLRSCON_CENSUS_CHECK 自检时使用（自检已随金字塔重构移除）
fn compute_census(gray: &[u8], iw: usize, ih: usize, half: usize) -> Vec<u32> {
    let n = iw * ih;
    let iw_i = iw as isize;
    let ih_i = ih as isize;
    let half_i = half as isize;
    let mut out = vec![0u32; n * 3];
    out.par_chunks_mut(3)
        .enumerate()
        .for_each(|(idx, o)| {
            let x = (idx % iw) as isize;
            let y = (idx / iw) as isize;
            let center = gray[idx] as u32;
            let mut c0 = 0u32;
            let mut c1 = 0u32;
            let mut c2 = 0u32;
            for dy in -half_i..=half_i {
                for dx in -half_i..=half_i {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    let b = if nx >= 0 && nx < iw_i && ny >= 0 && ny < ih_i {
                        if gray[(ny * iw_i + nx) as usize] as u32 > center {
                            1u32
                        } else {
                            0u32
                        }
                    } else {
                        0u32
                    };
                    // 96 位进位累加器（c2:c1:c0）：只用字面量 <<1 移位 + 进位，
                    // 与 GPU census_from_gray 逐位一致（无运行期变长移位，无 bit 计数器）。
                    let msb0 = c0 >> 31;
                    let msb1 = c1 >> 31;
                    c2 = (c2 << 1) | msb1;
                    c1 = (c1 << 1) | msb0;
                    c0 = (c0 << 1) | b;
                }
            }
            o[0] = c0;
            o[1] = c1;
            o[2] = c2;
        });
    out
}

/// 把 u8 灰度图打包成 u32（每 u32 装 1 个灰度字节，值 0..255），供 GPU census 核读取。
/// 1 灰度/u32 免去核内字节抽取的移位/分支（代价：灰度缓冲 4 倍，~80MB/图，9 图 ~720MB）。
/// 注：早期诊断曾怀疑 4 字节打包 + 字节抽取是 census 全 0 的原因，后经自检读回确认灰度
/// 上传/读回 100% 正确，并非病根；真正病根是核内嵌套 if 表达式被 cubecl 错编译（见 census_from_gray）。
fn pack_gray_u32(gray: &[u8]) -> Vec<u32> {
    gray.iter().map(|&g| g as u32).collect()
}

/// GPU 版 Census：每线程算一个像素的 (2*half+1)×(2*half+1) 窗口 Census 码（9×9 → 80 位，3×u32/像素）。
///
/// 与 host [`compute_census`] **逐位一致**（同为 96 位进位累加器 c2:c1:c0 位序）。
/// 循环结构同已验证正确的 [`census_for_pixel`]：i64 坐标（`i64::cast_from`）+ 嵌套
/// `-half_s..=half_s` 闭区间 range。
///
/// **关键约束（真正的病根）**：b 位必须用 if *语句*（`let mut b = 0u32; if .. { b = 1u32; }`）
/// 赋值，不能用 if *表达式*（`let b = if .. { 1u32 } else { 0u32 }`）——cubecl 会把嵌套的
/// if 表达式错编译成恒 0。三次改写（i32 扁平循环/直接灰度/i64 嵌套循环）输出逐位完全相同全 0，
/// 正是因为三者都用了同一 if 表达式写法；改用 if 语句后 OWLRSCON_CENSUS_CHECK 逐位验证一致。
///
/// `out_base`：输出段起始元素偏移（参考图 = 0，第 k 邻帧 = k*3*n），把多图写进同一打包缓冲。
#[cube(launch_unchecked)]
fn census_from_gray(
    gray: &Array<u32>,
    out: &mut Array<u32>,
    out_base: usize,
    iw: usize,
    ih: usize,
    half: usize,
) {
    let idx = ABSOLUTE_POS;
    let n_px = iw * ih;
    if idx < n_px {
        let center = gray[idx];
        let x_s = i64::cast_from(idx % iw);
        let y_s = i64::cast_from(idx / iw);
        let half_s = i64::cast_from(half);
        let iw_s = i64::cast_from(iw);
        let ih_s = i64::cast_from(ih);
        let mut c0 = 0u32;
        let mut c1 = 0u32;
        let mut c2 = 0u32;
        for dy in -half_s..=half_s {
            let ny = y_s + dy;
            for dx in -half_s..=half_s {
                let nx = x_s + dx;
                if dx != 0 || dy != 0 {
                    // 注意：b 必须用 if *语句*（let mut b=0; if .. { b=1 }），
                    // 不能用 if *表达式*（let b = if .. {1} else {0}）——
                    // cubecl 对嵌套 if 表达式会错编译成恒 0（已用 OWLRSCON_CENSUS_CHECK 逐位验证）。
                    let mut b = 0u32;
                    if ny >= 0 && ny < ih_s && nx >= 0 && nx < iw_s {
                        let nidx = usize::cast_from(ny) * iw + usize::cast_from(nx);
                        if gray[nidx] > center {
                            b = 1u32;
                        }
                    }
                    // 96 位进位累加器（c2:c1:c0）：只用字面量 <<1/>>31 + 进位，
                    // 与 host compute_census 逐位一致。
                    let msb0 = c0 >> 31u32;
                    let msb1 = c1 >> 31u32;
                    c2 = (c2 << 1u32) | msb1;
                    c1 = (c1 << 1u32) | msb0;
                    c0 = (c0 << 1u32) | b;
                }
            }
        }
        let o = out_base + idx * 3;
        out[o] = c0;
        out[o + 1] = c1;
        out[o + 2] = c2;
    }
}

/// 深度/代价统计（诊断用，每相机打印）。
fn depth_stats_line(depth: &[f32], cost: &[f32]) -> String {
    let mut valid: Vec<f64> = Vec::new();
    let mut cost_sum = 0.0f64;
    let mut cost_cnt = 0usize;
    let mut dmin = f64::INFINITY;
    let mut dmax = f64::NEG_INFINITY;
    let mut dsum = 0.0f64;
    for (i, &d) in depth.iter().enumerate() {
        if d > 0.0 {
            let dv = d as f64;
            valid.push(dv);
            dmin = dmin.min(dv);
            dmax = dmax.max(dv);
            dsum += dv;
        }
        if cost[i] > -1.0 {
            cost_sum += cost[i] as f64;
            cost_cnt += 1;
        }
    }
    let valid_ratio = valid.len() as f64 / depth.len() as f64 * 100.0;
    if valid.is_empty() {
        return "valid=0.0%".to_string();
    }
    // 中位数用 O(n) 的 quickselect（select_nth_unstable_by），不做 O(n log n) 全排序；
    // min/max/mean 已在上面一趟循环里算好。20M 点全排序是每相机 ~2-3s 的纯诊断开销
    // （96 相机累计 ~5min），改后降到亚秒级、输出值不变。
    let mean = dsum / valid.len() as f64;
    let mid = valid.len() / 2;
    valid.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
    let median = valid[mid];
    let var = valid.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / valid.len() as f64;
    let cost_mean = if cost_cnt > 0 {
        cost_sum / cost_cnt as f64
    } else {
        0.0
    };
    format!(
        "mean={:.3} median={:.3} std={:.4} min={:.3} max={:.3} valid={:.1}% | cost_mean={:.3}",
        mean,
        median,
        var.sqrt(),
        dmin,
        dmax,
        valid_ratio,
        cost_mean
    )
}

/// 深度直方图（诊断用，`bins` 个等宽桶的百分比分布）。均匀分布 → 各桶接近相等；收敛 → 少数桶尖峰。
fn depth_histogram(depth: &[f32], bins: usize) -> String {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut total = 0usize;
    for &d in depth {
        if d > 0.0 {
            mn = mn.min(d);
            mx = mx.max(d);
            total += 1;
        }
    }
    if total == 0 || !mn.is_finite() || (mx - mn) < 1e-6 {
        return "empty".to_string();
    }
    let mut counts = vec![0usize; bins];
    for &d in depth {
        if d > 0.0 {
            let b = (((d - mn) / (mx - mn)) * bins as f32) as usize;
            counts[b.min(bins - 1)] += 1;
        }
    }
    let mut s = String::new();
    for &c in &counts {
        s.push_str(&format!("{:3.0}% ", c as f64 / total as f64 * 100.0));
    }
    s.trim_end().to_string()
}

/// 稀疏点云统计离群移除（PCL statistical outlier removal）：
/// 对每个点求 k 近邻平均距离，剔除平均距离 > 全局均值 + std_mult * 标准差 的点。
/// 用体素网格做 k-NN，避免 O(n²)。
fn sparse_statistical_filter(
    points: &[Vector3<f64>],
    k_nn: usize,
    std_mult: f64,
) -> Vec<Vector3<f64>> {
    let n = points.len();
    if n < 50 {
        return points.to_vec();
    }
    // 由包围盒与点数估计平均间距，作为体素单元尺寸
    let mut mn = Vector3::new(f64::MAX, f64::MAX, f64::MAX);
    let mut mx = Vector3::new(f64::MIN, f64::MIN, f64::MIN);
    for p in points {
        mn = mn.inf(p);
        mx = mx.sup(p);
    }
    let extent = mx - mn;
    let volume = extent.x.abs() * extent.y.abs() * extent.z.abs();
    let cell = (volume / n as f64).cbrt().max(1e-3);

    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        grid.entry((
            (p.x / cell) as i64,
            (p.y / cell) as i64,
            (p.z / cell) as i64,
        ))
        .or_default()
        .push(i);
    }

    let mut mean_dists: Vec<f64> = vec![f64::INFINITY; n];
    for (i, p) in points.iter().enumerate() {
        let cx = (p.x / cell) as i64;
        let cy = (p.y / cell) as i64;
        let cz = (p.z / cell) as i64;
        let mut dists: Vec<f64> = Vec::new();
        'outer: for rad in 1i64..=8 {
            for dz in -rad..=rad {
                for dy in -rad..=rad {
                    for dx in -rad..=rad {
                        if dx.abs() < rad && dy.abs() < rad && dz.abs() < rad {
                            continue;
                        }
                        if let Some(ids) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &j in ids {
                                if j == i {
                                    continue;
                                }
                                let q = points[j];
                                dists.push(
                                    ((p.x - q.x).powi(2)
                                        + (p.y - q.y).powi(2)
                                        + (p.z - q.z).powi(2))
                                    .sqrt(),
                                );
                                if dists.len() >= k_nn {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !dists.is_empty() {
            let m = dists.len().min(k_nn);
            let s: f64 = dists.iter().take(m).sum();
            mean_dists[i] = s / m as f64;
        }
    }

    let finite: Vec<f64> = mean_dists
        .iter()
        .copied()
        .filter(|d| d.is_finite())
        .collect();
    if finite.is_empty() {
        return points.to_vec();
    }
    let mean_md = finite.iter().sum::<f64>() / finite.len() as f64;
    let var_md = finite.iter().map(|d| (d - mean_md).powi(2)).sum::<f64>() / finite.len() as f64;
    let threshold = mean_md + std_mult * var_md.sqrt();

    points
        .iter()
        .enumerate()
        .filter(|(i, _)| mean_dists[*i] < threshold)
        .map(|(_, p)| *p)
        .collect()
}

/// 为相机 si 生成稀疏深度图：把稀疏点投影到该相机，散射后做邻域扩散，未覆盖处用中位深度填充。
/// 返回完整深度图（无 0 值），用作 PatchMatch 的初始深度先验，让迭代从真实表面附近开始。
fn sparse_depth_map(
    si: usize,
    cams: &[RegCam],
    sparse_pts: &[Vector3<f64>],
    iw: usize,
    ih: usize,
    cx: f64,
    cy: f64,
) -> Vec<f32> {
    let n = iw * ih;
    let mut depth = vec![0.0f32; n];
    let cam = &cams[si];
    let f = cam.f;

    // 1) 散射：每个稀疏点落到对应像素（保留更近的深度，避免楼房屋顶被地面点覆盖）
    for pt in sparse_pts {
        let xc = cam.r * pt + cam.t;
        if xc.z <= 0.5 {
            continue;
        }
        let u = (f * xc.x / xc.z + cx).round();
        let v = (f * xc.y / xc.z + cy).round();
        if u < 0.0 || u >= iw as f64 || v < 0.0 || v >= ih as f64 {
            continue;
        }
        let idx = (v as usize) * iw + u as usize;
        let d = xc.z as f32;
        if depth[idx] == 0.0 || d < depth[idx] {
            depth[idx] = d;
        }
    }

    // 2) 粗格局部表面先验：把稀疏深度按 16px 粗格取中位 → 4 邻域扩散填满粗格 → 5×5 中值
    // 平滑 → 双线性上采样回全分辨率（只填空像素，散射点保留）。这样空隙填的是「局部地形」
    // 而不是全局中位深度（全局中位在地形起伏下偏 ±20m，会把 PatchMatch 初始化为一个薄层）。
    let gw = (iw + 15) / 16;
    let gh = (ih + 15) / 16;
    let mut grid: Vec<Vec<f32>> = vec![Vec::new(); gw * gh];
    for y in 0..ih {
        for x in 0..iw {
            let d = depth[y * iw + x];
            if d > 0.0 {
                grid[(y / 16) * gw + (x / 16)].push(d);
            }
        }
    }
    let mut gmed: Vec<f32> = vec![0.0; gw * gh];
    for (k, g) in grid.iter().enumerate() {
        if !g.is_empty() {
            let mut g = g.clone();
            g.sort_by(|a, b| a.partial_cmp(b).unwrap());
            gmed[k] = g[g.len() / 2];
        }
    }
    // 粗格扩散填满
    for _ in 0..(gw.max(gh) + gh) {
        let mut next = gmed.clone();
        for y in 0..gh {
            for x in 0..gw {
                let k = y * gw + x;
                if gmed[k] != 0.0 {
                    continue;
                }
                let mut sum = 0.0f32;
                let mut cnt = 0i32;
                if x > 0 && gmed[k - 1] != 0.0 {
                    sum += gmed[k - 1];
                    cnt += 1;
                }
                if x + 1 < gw && gmed[k + 1] != 0.0 {
                    sum += gmed[k + 1];
                    cnt += 1;
                }
                if y > 0 && gmed[k - gw] != 0.0 {
                    sum += gmed[k - gw];
                    cnt += 1;
                }
                if y + 1 < gh && gmed[k + gw] != 0.0 {
                    sum += gmed[k + gw];
                    cnt += 1;
                }
                if cnt > 0 {
                    next[k] = sum / cnt as f32;
                }
            }
        }
        gmed = next;
    }
    // 5×5 中值平滑（2 遍，压块状噪声）
    for _ in 0..2 {
        let sm = gmed.clone();
        for y in 0..gh {
            for x in 0..gw {
                let mut win: Vec<f32> = Vec::new();
                for dy in -2i64..=2 {
                    for dx in -2i64..=2 {
                        let xx = x as i64 + dx;
                        let yy = y as i64 + dy;
                        if xx >= 0 && yy >= 0 && xx < gw as i64 && yy < gh as i64 {
                            let v = sm[yy as usize * gw + xx as usize];
                            if v > 0.0 {
                                win.push(v);
                            }
                        }
                    }
                }
                win.sort_by(|a, b| a.partial_cmp(b).unwrap());
                if !win.is_empty() {
                    gmed[y * gw + x] = win[win.len() / 2];
                }
            }
        }
    }
    // 双线性上采样填空像素
    for y in 0..ih {
        for x in 0..iw {
            let idx = y * iw + x;
            if depth[idx] != 0.0 {
                continue;
            }
            let gx = x as f64 / 16.0;
            let gy = y as f64 / 16.0;
            let x0 = gx.floor() as usize;
            let y0 = gy.floor() as usize;
            let x1 = (x0 + 1).min(gw - 1);
            let y1 = (y0 + 1).min(gh - 1);
            let fx = gx - x0 as f64;
            let fy = gy - y0 as f64;
            let d00 = gmed[y0 * gw + x0];
            let d10 = gmed[y0 * gw + x1];
            let d01 = gmed[y1 * gw + x0];
            let d11 = gmed[y1 * gw + x1];
            if d00 > 0.0 && d10 > 0.0 && d01 > 0.0 && d11 > 0.0 {
                let d = (1.0 - fx) * (1.0 - fy) * d00 as f64
                    + fx * (1.0 - fy) * d10 as f64
                    + (1.0 - fx) * fy * d01 as f64
                    + fx * fy * d11 as f64;
                depth[idx] = d as f32;
            }
        }
    }
    // 3) 极少数仍未覆盖的像素（粗格全空）用非零中位深度兜底
    let mut nz: Vec<f32> = depth.iter().copied().filter(|&d| d > 0.0).collect();
    if nz.is_empty() {
        return depth;
    }
    nz.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = nz[nz.len() / 2];
    for d in depth.iter_mut() {
        if *d == 0.0 {
            *d = median;
        }
    }
    depth
}

/// coarse-to-fine 金字塔：最粗层最小边（继续对半降采样直到低于该值或出现奇数边）；层数自动由图像尺寸决定。
const PYRAMID_MIN_DIM: usize = 96;
/// 每个粗层（非全分辨率末层）的 PatchMatch 迭代次数；末层沿用主循环的 num_iterations。
/// 粗层只负责给下一层一个「差不多」的初值（2 次红黑迭代≈16 次传播 pass，足够扩散局部信息），
/// 精细收敛留给末层；原 4 次使 5 个粗层≈3.9 个全分辨率等效，几乎吃掉了末层 10→6 的迭代削减。
const PYRAMID_COARSE_ITERS: usize = 2;

/// 金字塔层序列（粗→细，末层=全分辨率），相邻层宽高各为 2 倍。
/// 要求图像宽高为偶数（无人机图通常偶数；奇数则在对半处提前停止，金字塔相应变浅）。
fn build_pyramid_levels(iw: usize, ih: usize, min_dim: usize) -> Vec<(usize, usize)> {
    let mut levels = vec![(iw, ih)];
    loop {
        let (w, h) = levels[0];
        if w % 2 != 0 || h % 2 != 0 || w / 2 < min_dim || h / 2 < min_dim {
            break;
        }
        levels.insert(0, (w / 2, h / 2));
    }
    levels
}

/// 灰度 2×2 盒式均值降采样（w/h 必须为偶数；金字塔逐层调用）。
fn downsample_half_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let dw = w / 2;
    let dh = h / 2;
    let mut out = vec![0u8; dw * dh];
    for y in 0..dh {
        for x in 0..dw {
            let s = src[(2 * y) * w + 2 * x] as u32
                + src[(2 * y) * w + 2 * x + 1] as u32
                + src[(2 * y + 1) * w + 2 * x] as u32
                + src[(2 * y + 1) * w + 2 * x + 1] as u32;
            out[y * dw + x] = (s / 4) as u8;
        }
    }
    out
}

/// f32 深度 2×2 盒式均值降采样（w/h 必须为偶数）。
fn downsample_half_f32(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let dw = w / 2;
    let dh = h / 2;
    let mut out = vec![0.0f32; dw * dh];
    for y in 0..dh {
        for x in 0..dw {
            let a = src[(2 * y) * w + 2 * x];
            let b = src[(2 * y) * w + 2 * x + 1];
            let c = src[(2 * y + 1) * w + 2 * x];
            let d = src[(2 * y + 1) * w + 2 * x + 1];
            out[y * dw + x] = 0.25 * (a + b + c + d);
        }
    }
    out
}

/// 深度 2× 双线性上采样（(w,h) → (2w,2h)），把上一层深度先验传到下一层。
fn upsample_double_f32(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let dw = w * 2;
    let dh = h * 2;
    let mut out = vec![0.0f32; dw * dh];
    for y in 0..dh {
        for x in 0..dw {
            let sx = x as f32 * 0.5 - 0.25;
            let sy = y as f32 * 0.5 - 0.25;
            let x0 = sx.floor() as i64;
            let y0 = sy.floor() as i64;
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let x0c = x0.clamp(0, w as i64 - 1) as usize;
            let x1c = (x0 + 1).clamp(0, w as i64 - 1) as usize;
            let y0c = y0.clamp(0, h as i64 - 1) as usize;
            let y1c = (y0 + 1).clamp(0, h as i64 - 1) as usize;
            let d00 = src[y0c * w + x0c];
            let d10 = src[y0c * w + x1c];
            let d01 = src[y1c * w + x0c];
            let d11 = src[y1c * w + x1c];
            out[y * dw + x] = (1.0 - fx) * (1.0 - fy) * d00
                + fx * (1.0 - fy) * d10
                + (1.0 - fx) * fy * d01
                + fx * fy * d11;
        }
    }
    out
}

/// 法向（3*w*h 交错）2× 双线性上采样 + 归一化。
fn upsample_normal_double(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let dw = w * 2;
    let dh = h * 2;
    let mut out = vec![0.0f32; 3 * dw * dh];
    for y in 0..dh {
        for x in 0..dw {
            let sx = x as f32 * 0.5 - 0.25;
            let sy = y as f32 * 0.5 - 0.25;
            let x0 = sx.floor() as i64;
            let y0 = sy.floor() as i64;
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let x0c = x0.clamp(0, w as i64 - 1) as usize;
            let x1c = (x0 + 1).clamp(0, w as i64 - 1) as usize;
            let y0c = y0.clamp(0, h as i64 - 1) as usize;
            let y1c = (y0 + 1).clamp(0, h as i64 - 1) as usize;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let base = (y * dw + x) * 3;
            for c in 0..3 {
                let d00 = src[(y0c * w + x0c) * 3 + c];
                let d10 = src[(y0c * w + x1c) * 3 + c];
                let d01 = src[(y1c * w + x0c) * 3 + c];
                let d11 = src[(y1c * w + x1c) * 3 + c];
                out[base + c] = w00 * d00 + w10 * d10 + w01 * d01 + w11 * d11;
            }
            let nx = out[base];
            let ny = out[base + 1];
            let nz = out[base + 2];
            let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9f32);
            out[base] = nx / len;
            out[base + 1] = ny / len;
            out[base + 2] = nz / len;
        }
    }
    out
}

/// PatchMatch 立体匹配（GPU 版）：coarse-to-fine 金字塔 + 红黑传播 + 扰动 + 稀疏深度初始化。
/// 用 80-bit Census(9×9, 3×u32) + 连续法向 + 8 邻帧，传播机制把好深度从纹理区扩散到低纹理区。
/// 从最粗层开始逐层 PatchMatch，粗层深度/法向双线性上采样作为下一层初值，末层=全分辨率。
/// 返回 (深度, 法向, 代价)。
fn patch_match_image_gpu(
    si: usize,
    cams: &[RegCam],
    neighbors: &[usize],
    dmin: f64,
    dmax: f64,
    iw: usize,
    ih: usize,
    cx: f64,
    cy: f64,
    num_iterations: usize,
    sparse_depth: &[f32],
) -> (Vec<f32>, Vec<[f32; 3]>, Vec<f32>) {
    let levels = build_pyramid_levels(iw, ih, PYRAMID_MIN_DIM);
    let n_nbr = neighbors.len();
    let n_imgs = n_nbr + 1;
    let last = levels.len() - 1;

    // 灰度金字塔 [层][图]：层 0=最粗 … 层 last=全分辨率；图 0=参考图，1..=n_nbr=邻帧。
    // 全分辨率层直接 clone（每相机瞬时 9 张灰度，随本函数返回释放），粗层由上一层 2×2 均值降采样。
    let timing = std::env::var("OWLRSCON_MVS_TIMING")
        .map(|v| v.trim() == "1")
        .unwrap_or(false);
    let t_pyr0 = Instant::now();
    let mut gray_pyr: Vec<Vec<Vec<u8>>> = Vec::with_capacity(levels.len());
    for _ in 0..levels.len() {
        gray_pyr.push(Vec::with_capacity(n_imgs));
    }
    gray_pyr[last].push(cams[si].gray.clone());
    for &ri in neighbors {
        gray_pyr[last].push(cams[ri].gray.clone());
    }
    for l in (0..last).rev() {
        let (pw, ph) = levels[l + 1];
        for img in 0..n_imgs {
            let g = downsample_half_u8(&gray_pyr[l + 1][img], pw, ph);
            gray_pyr[l].push(g);
        }
    }

    // 稀疏深度先验降到最粗层（仅最粗层用它做初值；后续层用上一层结果上采样）。
    let (w0, h0) = levels[0];
    let mut coarse_sparse: Vec<f32> = sparse_depth.to_vec();
    let (mut cw, mut ch) = (iw, ih);
    while (cw, ch) != (w0, h0) {
        coarse_sparse = downsample_half_f32(&coarse_sparse, cw, ch);
        cw /= 2;
        ch /= 2;
    }
    if timing {
        println!(
            "[TIMING] cam {} host pyramid build {} ms",
            si,
            t_pyr0.elapsed().as_millis()
        );
    }

    // 最粗层初值仍沿用原来的确定性 RNG 抖动；细层初值来自上一层结果（无 RNG，确定性不变）。
    let mut rng = StdRng::seed_from_u64(RANSAC_SEED ^ (si as u64).wrapping_mul(0x9e3779b97f4a7c15));

    let mut prev_depth: Option<Vec<f32>> = None;
    let mut prev_normal: Option<Vec<f32>> = None;
    let mut out_depth: Vec<f32> = Vec::new();
    let mut out_normal_flat: Vec<f32> = Vec::new();
    let mut out_cost: Vec<f32> = Vec::new();

    for (li, &(wl, hl)) in levels.iter().enumerate() {
        let scale = (iw / wl) as f64;
        let iters = if li == last {
            num_iterations
        } else {
            PYRAMID_COARSE_ITERS
        };

        let (depth_init, normal_init): (Vec<f32>, Vec<f32>) = if li == 0 {
            let mut d = coarse_sparse.clone();
            for v in d.iter_mut() {
                let jitter = if *v > 0.0 { 0.01 } else { 0.05 };
                let base = if *v > 0.0 {
                    *v
                } else {
                    (dmin as f32 + dmax as f32) * 0.5
                };
                *v = (base * (1.0 + rng.gen_range(-1.0f32..1.0f32) * jitter))
                    .clamp(dmin as f32, dmax as f32);
            }
            let mut nrm = vec![0.0f32; 3 * wl * hl];
            for i in 0..(wl * hl) {
                let nx = rng.gen_range(-0.2f32..0.2f32);
                let ny = rng.gen_range(-0.2f32..0.2f32);
                let nz = (1.0f32 - nx * nx - ny * ny).sqrt();
                nrm[i * 3] = nx;
                nrm[i * 3 + 1] = ny;
                nrm[i * 3 + 2] = nz;
            }
            (d, nrm)
        } else {
            let up_d = upsample_double_f32(prev_depth.as_ref().unwrap(), wl / 2, hl / 2);
            let up_n = upsample_normal_double(prev_normal.as_ref().unwrap(), wl / 2, hl / 2);
            (up_d, up_n)
        };

        let (d, n, c) = patch_match_level(
            si,
            cams,
            neighbors,
            &gray_pyr[li][0],
            &gray_pyr[li][1..],
            scale,
            wl,
            hl,
            cx,
            cy,
            dmin,
            dmax,
            iters,
            &depth_init,
            &normal_init,
        );
        prev_depth = Some(d.clone());
        prev_normal = Some(n.clone());
        out_depth = d;
        out_normal_flat = n;
        out_cost = c;
    }

    // 末层=全分辨率，法向展平转 SOA（与旧签名一致）。
    let n_full = iw * ih;
    let mut normal = vec![[0.0f32, 0.0f32, 1.0f32]; n_full];
    for i in 0..n_full {
        normal[i] = [
            out_normal_flat[i * 3],
            out_normal_flat[i * 3 + 1],
            out_normal_flat[i * 3 + 2],
        ];
    }

    (out_depth, normal, out_cost)
}

/// 单层 PatchMatch（某一分辨率的完整流程）：灰度→Census、上传初值、红黑传播+扰动、读回。
/// 位姿 R/t 与分辨率无关，在此按层算 f_src；焦距/主点按 scale=iw/wl 缩放以保持光线方向。
/// 返回该层的 (深度, 展平法向 3*n, 代价)。
#[allow(clippy::too_many_arguments)]
fn patch_match_level(
    si: usize,
    cams: &[RegCam],
    neighbors: &[usize],
    gray_ref: &[u8],
    gray_src: &[Vec<u8>],
    scale: f64,
    wl: usize,
    hl: usize,
    cx_full: f64,
    cy_full: f64,
    dmin: f64,
    dmax: f64,
    num_iterations_l: usize,
    depth_init: &[f32],
    normal_init: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let client = crate::backend::client();
    let n = wl * hl;
    let n_nbr = neighbors.len();
    let patch_half = 1usize; // 3×3 Census 聚合 patch

    let dmin_f = dmin as f32;
    let dmax_f = dmax as f32;
    let f_ref_l = (cams[si].f / scale) as f32;
    let cx_l = (cx_full / scale) as f32;
    let cy_l = (cy_full / scale) as f32;

    // 2D grid：全分辨率下 n/256 可能超过 wgpu 单维 65535 上限，用 x/y 两维分摊。
    let groups = n.div_ceil(CUBE_THREADS as usize);
    let gx = 512u32;
    let gy = groups.div_ceil(gx as usize) as u32;
    let cube_count = CubeCount::Static(gx, gy, 1);
    let cube_dim = CubeDim::new_1d(CUBE_THREADS);

    // 位姿参数（参考图 ↔ 各邻帧的 R/t/f，小数组，走 CPU 上传）。R/t 分辨率无关，f 按层缩放。
    let mut r_sr = vec![0.0f32; n_nbr * 9];
    let mut t_sr = vec![0.0f32; n_nbr * 3];
    let mut f_src = vec![0.0f32; n_nbr];
    for (k, &ri) in neighbors.iter().enumerate() {
        let (r, t) = relative_pose_mvs(&cams[si].r, &cams[si].t, &cams[ri].r, &cams[ri].t);
        for i in 0..3 {
            for j in 0..3 {
                r_sr[k * 9 + i * 3 + j] = r[(i, j)] as f32;
            }
            t_sr[k * 3 + i] = t[i] as f32;
        }
        f_src[k] = (cams[ri].f / scale) as f32;
    }

    // —— 计时（诊断用，OWLRSCON_MVS_TIMING=1 时逐层打印 census+上传/迭代/读回耗时）——
    let timing = std::env::var("OWLRSCON_MVS_TIMING")
        .map(|v| v.trim() == "1")
        .unwrap_or(false);
    let t0 = Instant::now();

    // Census 码（9×9 80bit，3×u32/像素）在 GPU 上计算（census_from_gray），
    // 与 host compute_census 逐位一致（96 位进位累加器、无变长移位、i32 坐标、越界按 0）。
    // 灰度 1 字节/u32 上传（不做 4 字节打包/字节抽取），参考图与各邻帧分别跑核，
    // 直接写进 GPU 打包缓冲（免 host census staging）。
    let mut gray_handles = Vec::with_capacity(n_nbr + 1);

    let ref_gray_handle = client.create_from_slice(u32::as_bytes(&pack_gray_u32(gray_ref)));
    let ref_census_handle = client.empty(3 * n * core::mem::size_of::<u32>());
    unsafe {
        census_from_gray::launch_unchecked::<crate::backend::BackendRuntime>(
            &client,
            cube_count.clone(),
            cube_dim,
            ArrayArg::from_raw_parts(ref_gray_handle.clone(), gray_ref.len()),
            ArrayArg::from_raw_parts(ref_census_handle.clone(), 3 * n),
            0usize,
            wl,
            hl,
            4usize,
        );
    }
    gray_handles.push(ref_gray_handle);

    let src_census_handle = client.empty(n_nbr * 3 * n * core::mem::size_of::<u32>());
    for k in 0..n_nbr {
        let gray_handle = client.create_from_slice(u32::as_bytes(&pack_gray_u32(&gray_src[k])));
        unsafe {
            census_from_gray::launch_unchecked::<crate::backend::BackendRuntime>(
                &client,
                cube_count.clone(),
                cube_dim,
                ArrayArg::from_raw_parts(gray_handle.clone(), gray_src[k].len()),
                ArrayArg::from_raw_parts(src_census_handle.clone(), n_nbr * 3 * n),
                k * 3 * n,
                wl,
                hl,
                4usize,
            );
        }
        gray_handles.push(gray_handle);
    }

    // 上传常驻缓冲（depth/normal 为读改写，先写初值）。Census 已在 GPU 上算好，位姿走小数组上传。
    let depth_handle = client.create_from_slice(f32::as_bytes(depth_init));
    let normal_handle = client.create_from_slice(f32::as_bytes(normal_init));
    // cost 必须在 host 侧显式初始化成“比任何真实代价都差”的值（-1.0 = 本工程的无效哨兵，
    // 真实 Census 相似度 ∈ [-1,1]）。pm_propagate 里 `best_cost = cost[idx]` 是先读后写，
    // 若用 `client.empty()`（未初始化显存，内容依赖 GPU/驱动，机器间不一致且常为 NaN/超大值），
    // 则 `c > best_cost` 恒为假 → 传播/扰动永远不更新 → 深度停在稀疏先验，产生多层点云。
    let cost_handle = client.create_from_slice(f32::as_bytes(&vec![-1.0f32; n]));
    let r_handle = client.create_from_slice(f32::as_bytes(&r_sr));
    let t_handle = client.create_from_slice(f32::as_bytes(&t_sr));
    let f_handle = client.create_from_slice(f32::as_bytes(&f_src));
    let t1 = Instant::now();

    // 红黑迭代：传播 + 扰动
    // 分 strip（整宽行带，128 行/带）并每 SYNC_EVERY_STRIPS 个 strip 才 sync() 一次：既避免
    // wgpu/DX12 把全部 pm_propagate launch 合成一个 >2s 的命令列表触发 Windows TDR
    // （"Parent device is lost"），又不至于像「每 strip sync 一次」那样反复放空 GPU 流水线。
    // 红黑传播只读反色邻像素（本 pass 内不被修改），故 strip 顺序执行与整图一次执行逐位等价，
    // 同步粒度只影响提交开销、不影响数值；扰动 RNG 用全局 gidx 做种子，与整图版完全一致。
    const STRIP_H: usize = 128;
    // 每多少个 strip 同步一次：16 个 strip 的命令列表远小于 2s（该尺寸下约一个 pass 的小半）。
    const SYNC_EVERY_STRIPS: usize = 16;
    let n_strips = hl.div_ceil(STRIP_H);

    // 迭代前先 sync 一次，确保 census 与 uploads 已真正提交执行（不再积压在命令队列）。
    client.sync();

    for iter in 0..num_iterations_l {
        let d_perturb = (dmax_f - dmin_f) * 0.5f32.powi(iter as i32);
        let n_perturb = 0.5f32.powi(iter as i32 + 1);
        for dir in 0..4u32 {
            let (dx, dy) = match dir {
                0 => (-1i32, 0i32),
                1 => (1, 0),
                2 => (0, -1),
                _ => (0, 1),
            };
            for color in 0..2u32 {
                let seed = (RANSAC_SEED as u32)
                    .wrapping_add(si as u32)
                    .wrapping_mul(0x9e3779b9)
                    .wrapping_add(iter as u32 * 131)
                    .wrapping_add(dir * 17)
                    .wrapping_add(color * 7);
                for s in 0..n_strips {
                    let y0 = s * STRIP_H;
                    let h = STRIP_H.min(hl - y0);
                    let sgroups = (wl * h).div_ceil(CUBE_THREADS as usize);
                    let sgx = 512u32;
                    let sgy = sgroups.div_ceil(sgx as usize).max(1) as u32;
                    let strip_count = CubeCount::Static(sgx, sgy, 1);
                    unsafe {
                        pm_propagate::launch_unchecked::<crate::backend::BackendRuntime>(
                            &client,
                            strip_count,
                            cube_dim,
                            ArrayArg::from_raw_parts(ref_census_handle.clone(), 3 * n),
                            ArrayArg::from_raw_parts(src_census_handle.clone(), n_nbr * 3 * n),
                            ArrayArg::from_raw_parts(r_handle.clone(), n_nbr * 9),
                            ArrayArg::from_raw_parts(t_handle.clone(), n_nbr * 3),
                            ArrayArg::from_raw_parts(f_handle.clone(), n_nbr),
                            ArrayArg::from_raw_parts(depth_handle.clone(), n),
                            ArrayArg::from_raw_parts(normal_handle.clone(), 3 * n),
                            ArrayArg::from_raw_parts(cost_handle.clone(), n),
                            f_ref_l,
                            cx_l,
                            cy_l,
                            wl,
                            hl,
                            h,
                            y0,
                            patch_half,
                            n_nbr,
                            dx,
                            dy,
                            color,
                            dmin_f,
                            dmax_f,
                            d_perturb,
                            n_perturb,
                            seed,
                        );
                    }
                    if (s + 1) % SYNC_EVERY_STRIPS == 0 {
                        client.sync();
                    }
                }
            }
        }
    }
    let t2 = Instant::now();

    // 读回
    let depth_bytes = client.read_one(depth_handle).expect("read depth");
    let normal_bytes = client.read_one(normal_handle).expect("read normal");
    let cost_bytes = client.read_one(cost_handle).expect("read cost");
    // 显式释放仍存活的大缓冲（Census/位姿），再归还显存池，避免跨相机累积逼近显存上限。
    drop(ref_census_handle);
    drop(src_census_handle);
    drop(r_handle);
    drop(t_handle);
    drop(f_handle);
    drop(gray_handles);
    let depth = f32::from_bytes(&depth_bytes).to_vec();
    let normal_flat = f32::from_bytes(&normal_bytes).to_vec();
    let cost = f32::from_bytes(&cost_bytes).to_vec();
    let t3 = Instant::now();

    if timing {
        println!(
            "[TIMING] cam {} {}x{}: census+upload {} ms, iter {} ms, readback {} ms",
            si,
            wl,
            hl,
            (t1 - t0).as_millis(),
            (t2 - t1).as_millis(),
            (t3 - t2).as_millis()
        );
    }

    crate::backend::memory_cleanup();

    (depth, normal_flat, cost)
}

/// 深度图融合（单参考相机）：对每像素反投影为 3D 点，在邻帧间做深度一致性检查，
/// 达到 min_consistent 个一致视角才保留该点（仿 COLMAP StereoFusion 的几何一致性）。
///
/// `nbr_depths`/`nbr_normals` 与 `neighbors` 一一对应。
/// 稠密点：世界系坐标 + 世界系法向（朝相机/朝外，由深度图反算）+ 颜色。
/// 法向是网格重建的关键输入，随点云一起贯穿去重/滤波/MLS 并写进 dense.ply。
#[derive(Clone, Copy)]
struct DensePt {
    x: f64,
    y: f64,
    z: f64,
    nx: f64,
    ny: f64,
    nz: f64,
    r: u8,
    g: u8,
    b: u8,
}

/// 竖直面（房墙）判定阈值：|nz| < 0.5 ≈ 与水平面夹角 > 30°（墙/陡坡 nz≈0，坡屋顶/地面 nz≈0.7~1）。
/// 用于融合与离群滤波里对墙点放宽门槛——航拍下墙面法向近水平、只在少数视角可见、法向估计噪声大、
/// 点稀疏，若与地物共用同一套门槛会被过度剔除。放宽后由网格阶段过滤孤立噪声。
const WALL_NZ_MAX: f64 = 0.5;

fn fuse_camera(
    si: usize,
    cams: &[RegCam],
    neighbors: &[usize],
    depth: &[f32],
    normal: &[[f32; 3]],
    costs: &[f32],
    nbr_depths: &[&[f32]],
    nbr_normals: &[&[[f32; 3]]],
    color: &RgbImage,
    iw: usize,
    ih: usize,
    cx: f64,
    cy: f64,
    cost_min: f32,
    depth_err_px: f64,
    min_consistent: usize,
    max_normal_error: f64,
) -> Vec<DensePt> {
    let max_normal_cos = max_normal_error.cos();
    // 竖直面（房墙）松绑：见 WALL_NZ_MAX 注释。墙点用法向「不反向」(夹角<90°)即算一致、
    // 深度相对容差放宽 3×、最少一致视角数减 1，让房区墙体保留更多点。
    let wall_normal_cos = 0.0f64;
    let wall_min_consistent = min_consistent.saturating_sub(1).max(1);
    let wall_depth_err_px = depth_err_px * 3.0;
    let f = cams[si].f;
    let r_w = cams[si].r.transpose();
    let mut fused: Vec<DensePt> = Vec::new();
    for y in 0..ih {
        for x in 0..iw {
            let idx = y * iw + x;
            let d = depth[idx];
            if d <= 0.0 || costs[idx] < cost_min {
                continue;
            }
            let d_f = d as f64;
            let u = (x as f64 - cx) / f;
            let v = (y as f64 - cy) / f;
            let xc = Vector3::new(u * d_f, v * d_f, d_f);
            let xw = r_w * (xc - cams[si].t);

            // 参考视角的法向（相机系 → 世界系）
            let nc = normal[idx];
            let nw = r_w * Vector3::new(nc[0] as f64, nc[1] as f64, nc[2] as f64);

            // 竖直面（房墙）松绑：墙点用更宽的门槛（见函数顶部注释）
            let is_wall = nw.z.abs() < WALL_NZ_MAX;
            let depth_err = if is_wall { wall_depth_err_px } else { depth_err_px };
            let n_thr = if is_wall { wall_normal_cos } else { max_normal_cos };
            let need_consistent = if is_wall { wall_min_consistent } else { min_consistent };

            // 几何一致性：投影到邻帧，比较深度 + 法向夹角
            let mut consistent = 0usize;
            for (k, &ri) in neighbors.iter().enumerate() {
                let xc2 = cams[ri].r * xw + cams[ri].t;
                if xc2.z <= 1e-6 {
                    continue;
                }
                let ux = (cams[ri].f * xc2.x / xc2.z + cx).round();
                let uy = (cams[ri].f * xc2.y / xc2.z + cy).round();
                if ux < 0.0 || ux >= iw as f64 || uy < 0.0 || uy >= ih as f64 {
                    continue;
                }
                let j = (uy as usize) * iw + ux as usize;
                let d2 = nbr_depths[k][j];
                if d2 <= 0.0 {
                    continue;
                }
                if (d2 as f64 - xc2.z).abs() / xc2.z < depth_err {
                    // 法向一致性：两视角估计的法向（世界系）夹角要小（墙点放宽到不反向即可）
                    let nc2 = nbr_normals[k][j];
                    let nw2 = cams[ri].r.transpose()
                        * Vector3::new(nc2[0] as f64, nc2[1] as f64, nc2[2] as f64);
                    if nw.dot(&nw2) > n_thr {
                        consistent += 1;
                    }
                }
            }
            if consistent < need_consistent {
                continue;
            }
            let pix = color.get_pixel(x as u32, y as u32);
            fused.push(DensePt {
                x: xw.x,
                y: xw.y,
                z: xw.z,
                nx: nw.x,
                ny: nw.y,
                nz: nw.z,
                r: pix[0],
                g: pix[1],
                b: pix[2],
            });
        }
    }
    fused
}

/// MLS 平滑（坐标投影）：对每个点拟合局部平面，把坐标投影到平面上消除表面毛刺。
/// 法向保持 PatchMatch 逐像素估计的原样（不在此重估/翻转）。
fn mls_smooth_pts(points: &[DensePt], h: f64) -> Vec<DensePt> {
    let n = points.len();
    if n < 10 || h <= 0.0 {
        return points.to_vec();
    }
    let h2 = h * h;
    let cell = h.max(1e-4);
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        grid.entry(((p.x / cell) as i64, (p.y / cell) as i64, (p.z / cell) as i64))
            .or_default()
            .push(i);
    }
    let mut out: Vec<DensePt> = Vec::with_capacity(n);
    for p in points {
        let cx = (p.x / cell) as i64;
        let cy = (p.y / cell) as i64;
        let cz = (p.z / cell) as i64;
        let mut wsum = 0.0f64;
        let mut cent = Vector3::zeros();
        let mut cov = Matrix3::zeros();
        for dz in -1i64..=1 {
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if let Some(ids) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &j in ids {
                            let q = &points[j];
                            let d2 =
                                (p.x - q.x).powi(2) + (p.y - q.y).powi(2) + (p.z - q.z).powi(2);
                            if d2 >= h2 {
                                continue;
                            }
                            // 屋檐与墙体在空间上相邻，但不应共同拟合平面。
                            if p.nx * q.nx + p.ny * q.ny + p.nz * q.nz < 0.5 {
                                continue;
                            }
                            let w = (-d2 / h2).exp();
                            let pj = Vector3::new(q.x, q.y, q.z);
                            wsum += w;
                            cent += w * pj;
                            cov += w * pj * pj.transpose();
                        }
                    }
                }
            }
        }
        if wsum < 1e-9 {
            out.push(*p);
            continue;
        }
        cent /= wsum;
        cov /= wsum;
        cov -= cent * cent.transpose();
        let eig = cov.symmetric_eigen();
        // symmetric_eigen 不保证特征值有序。最小方差方向才是平面法向。
        let mut axes = [0, 1, 2];
        axes.sort_unstable_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let middle = eig.eigenvalues[axes[1]];
        if middle <= 1e-10 || eig.eigenvalues[axes[0]] > 0.25 * middle {
            out.push(*p);
            continue;
        }
        let normal = eig.eigenvectors.column(axes[0]);
        // 坐标投影到局部平面（消除表面毛刺），法向保持 PatchMatch 原始（不重估，避免改动面朝向/噪声）
        let pv = Vector3::new(p.x, p.y, p.z);
        let dist = (pv - cent).dot(&normal);
        let pp = pv - dist * normal;
        out.push(DensePt {
            x: pp.x,
            y: pp.y,
            z: pp.z,
            nx: p.nx,
            ny: p.ny,
            nz: p.nz,
            r: p.r,
            g: p.g,
            b: p.b,
        });
    }
    out
}

/// 深度图落盘目录。
#[allow(dead_code)]
const DM_DIR: &str = crate::types::MVS_DM_DIR;
/// 融合阶段内存中的图缓存上限（张）。
const FUSION_CACHE_CAP: usize = 16;

/// 颜色感知双边平滑：窗口内按灰度相似度加权平均深度。
/// 平滑平坦区（去噪），保留楼房边缘（灰度差大处权重低，不混合）。
fn bilateral_smooth(depth: &[f32], gray: &[u8], iw: usize, ih: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let radius = 3usize;
    let sigma = 20.0f32;
    let sigma2 = 2.0 * sigma * sigma;
    let mut smoothed = depth.to_vec();
    smoothed
        .par_chunks_mut(iw)
        .enumerate()
        .for_each(|(y, row)| {
            if y < radius || y >= ih - radius {
                return;
            }
            for x in radius..iw - radius {
                let idx = y * iw + x;
                let d0 = depth[idx];
                if d0 <= 0.0 {
                    continue;
                }
                let g0 = gray[idx] as f32;
                let mut wsum = 0.0f32;
                let mut dsum = 0.0f32;
                for dy in -(radius as i64)..=(radius as i64) {
                    for dx in -(radius as i64)..=(radius as i64) {
                        let j = (y as i64 + dy) as usize * iw + (x as i64 + dx) as usize;
                        let d = depth[j];
                        if d <= 0.0 {
                            continue;
                        }
                        let g = gray[j] as f32;
                        let diff = g - g0;
                        let w = (-diff * diff / sigma2).exp();
                        wsum += w;
                        dsum += w * d;
                    }
                }
                if wsum > 1e-9 {
                    row[x] = dsum / wsum;
                }
            }
        });
    smoothed
}

/// 深度图中值滤波（5×5）：压掉 PatchMatch 在低纹理区漂出的孤立深度尖峰，让后续正射的
/// 遮挡判断更稳（尖峰深度会造成误遮挡→黑点、误放行→白点）。跳过无效深度（<=0）。
fn median_filter_depth(depth: &[f32], iw: usize, ih: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let radius = 2usize; // 5×5
    let mut out = depth.to_vec();
    out.par_chunks_mut(iw)
        .enumerate()
        .for_each(|(y, row)| {
            if y < radius || y >= ih - radius {
                return;
            }
            for x in radius..iw - radius {
                let idx = y * iw + x;
                if depth[idx] <= 0.0 {
                    continue;
                }
                let mut vals: [f32; 25] = [0.0; 25];
                let mut n = 0usize;
                for dy in -(radius as i64)..=(radius as i64) {
                    for dx in -(radius as i64)..=(radius as i64) {
                        let j = (y as i64 + dy) as usize * iw + (x as i64 + dx) as usize;
                        let d = depth[j];
                        if d > 0.0 {
                            vals[n] = d;
                            n += 1;
                        }
                    }
                }
                if n > 0 {
                    vals[..n].sort_by(|a, b| a.partial_cmp(b).unwrap());
                    row[x] = vals[n / 2];
                }
            }
        });
    out
}

/// 单相机深度图写盘：depth(n) + normal(n×3) + costs(n)，全部 f32。
fn write_depth_map(si: usize, depth: &[f32], normal: &[[f32; 3]], costs: &[f32], dm_dir: &str) {
    let mut flat: Vec<f32> = Vec::with_capacity(depth.len() * 5);
    flat.extend_from_slice(depth);
    for nrm in normal {
        flat.extend_from_slice(nrm);
    }
    flat.extend_from_slice(costs);
    let _ = fs::create_dir_all(dm_dir);
    fs::write(format!("{}/{}.bin", dm_dir, si), f32::as_bytes(&flat)).unwrap();
}

/// 单相机深度图读盘。
fn read_depth_map(si: usize, n: usize, dm_dir: &str) -> (Vec<f32>, Vec<[f32; 3]>, Vec<f32>) {
    let buf = fs::read(format!("{}/{}.bin", dm_dir, si)).unwrap();
    let flat: &[f32] = f32::from_bytes(&buf);
    let depth = flat[..n].to_vec();
    let normal = (0..n)
        .map(|i| {
            let o = n + i * 3;
            [flat[o], flat[o + 1], flat[o + 2]]
        })
        .collect();
    let costs = flat[n + n * 3..].to_vec();
    (depth, normal, costs)
}

/// MVS稠密重建：平面扫描64层ZNCC→LRC几何一致性→深度图融合→体素去重→三角网格→ply+obj
pub(crate) fn run_mvs_dense(paths: &[String], out: &crate::types::Paths) {
    println!("\n============ MVS Dense Reconstruction ============");
    let pose_str = match fs::read_to_string(out.camera_poses_json()) {
        Ok(s) => s,
        Err(_) => {
            println!("No camera_poses.json");
            return;
        }
    };
    let pose_data: serde_json::Value = serde_json::from_str(&pose_str).expect("Invalid JSON");
    let poses = pose_data["poses"].as_array().expect("No poses array");
    if poses.len() < 2 {
        println!("Need >=2 cameras");
        return;
    }
    let gps_aligned = pose_data["gps_aligned"].as_bool().unwrap_or(false);

    println!("Loading {} images...", poses.len());
    let first_img = image::open(&paths[0]).expect("Failed open");
    let (ow, oh) = (first_img.width(), first_img.height());
    let scale = 1u32;
    let (iw, ih) = (ow / scale, oh / scale);
    let intrinsics = CameraIntrinsics::from_image_dimensions(ow, oh);
    let f_default = intrinsics.k[(0, 0)];
    // SfM 在特征分辨率(最长边≤2000px)下标定内参并写进 camera_poses.json，
    // MVS 加载全分辨率图像，需把 JSON 里的 f/cx/cy 换算回全分辨率，否则内参自相矛盾。
    let (fw, fh) = feature_dimensions(ow, oh);
    let sx = ow as f64 / fw as f64;
    let sy = oh as f64 / fh as f64;
    let jcx = poses[0]["cx"].as_f64().unwrap_or(intrinsics.k[(0, 2)]);
    let jcy = poses[0]["cy"].as_f64().unwrap_or(intrinsics.k[(1, 2)]);
    let cx_full = jcx * sx;
    let cy_full = jcy * sy;
    let cx = cx_full / scale as f64;
    let cy = cy_full / scale as f64;

    let mut cams: Vec<RegCam> = Vec::new();
    for pv in poses {
        let fname = pv["image"].as_str().unwrap();
        let img_idx = paths.iter().position(|p| p.contains(fname)).unwrap();
        let ra = pv["R"].as_array().unwrap();
        let ta = pv["t"].as_array().unwrap();
        // 使用稀疏重建阶段每图标定出的焦距（特征分辨率），换算到全分辨率，保证与 sparse.ply 几何一致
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
        let img = image::open(&paths[img_idx])
            .unwrap()
            .resize_exact(iw, ih, image::imageops::FilterType::Lanczos3)
            .to_rgb8();
        let gray: Vec<f32> = img
            .pixels()
            .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
            .collect();
        // 全分辨率下只保留紧凑灰度(1B)，Census 码在 PatchMatch 阶段按需从灰度实时计算，
        // 释放彩色图与全精度灰度，避免 24-bit Census 码(4B/像素)常驻 55 相机撑爆内存。
        let gray_u8: Vec<u8> = gray.iter().map(|&g| g.clamp(0.0, 255.0) as u8).collect();
        cams.push(RegCam {
            r,
            t,
            f: f_full / scale as f64,
            gray: gray_u8,
            path: paths[img_idx].clone(),
            gps_z: pv["gps_z"].as_f64(),
        });
    }
    if cams.len() < 2 {
        return;
    }
    let nc = cams.len();

    let n_nbr = N_NBR.min(nc - 1);
    let cam_centers: Vec<Vector3<f64>> = cams.iter().map(|c| -c.r.transpose() * c.t).collect();

    // Compute per-camera depth ranges from sparse points（跳过相机中心红点，只统计真实场景点）
    let mut cam_depths: Vec<(f64, f64)> = vec![(1.0, 300.0); nc];
    let mut median_depth = 20.0f64;
    let mut sparse_bbox: Option<(Vector3<f64>, Vector3<f64>)> = None;
    let mut sparse_pts: Vec<Vector3<f64>> = Vec::new();
    let mut z_ground = f64::NAN;
    if let Ok(sp) = fs::read_to_string(out.sparse_ply()) {
        for line in sp.lines().skip(10) {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 6 {
                if let (Ok(x), Ok(y), Ok(z)) =
                    (parts[0].parse(), parts[1].parse(), parts[2].parse())
                {
                    // 相机中心在 sparse.ply 中以红色 (255 0 0) 表示，需剔除
                    if parts[3] == "255" && parts[4] == "0" && parts[5] == "0" {
                        continue;
                    }
                    sparse_pts.push(Vector3::new(x, y, z));
                }
            }
        }
        // 统计离群移除：清掉 sparse 里散落在长方体中的离群点，只保留主体表面，
        // 避免深度范围/包围盒/distance-to-sparse 被离群点撑宽，导致 dense 变成长方体。
        let sparse_before = sparse_pts.len();
        sparse_pts = sparse_statistical_filter(&sparse_pts, 8, 1.0);
        println!(
            "  sparse outlier filter: {} -> {} points (kept {:.0}%)",
            sparse_before,
            sparse_pts.len(),
            sparse_pts.len() as f64 / sparse_before as f64 * 100.0
        );

        // 地面海拔（sparse z 中位），供 GPS 海拔兜底深度范围用
        if !sparse_pts.is_empty() {
            let mut zs: Vec<f64> = sparse_pts.iter().map(|p| p.z).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            z_ground = zs[zs.len() / 2];
        }

        if sparse_pts.len() > 20 {
            // 由去噪后的三角化点确定场景边界。XY 至少覆盖相机轨迹，
            // Z 只使用地物高度，避免将飞行高度纳入深度范围。
            let mut lo = sparse_pts[0];
            let mut hi = lo;
            for pt in &sparse_pts[1..] {
                lo = lo.inf(pt);
                hi = hi.sup(pt);
            }
            for c in &cam_centers {
                lo.x = lo.x.min(c.x);
                lo.y = lo.y.min(c.y);
                hi.x = hi.x.max(c.x);
                hi.y = hi.y.max(c.y);
            }
            sparse_bbox = Some((lo, hi));

            for ci in 0..nc {
                let mut ds: Vec<f64> = Vec::new();
                for pt in &sparse_pts {
                    let xc = cams[ci].r * pt + cams[ci].t;
                    if xc.z > 0.5 {
                        ds.push(xc.z);
                    }
                }
                if ds.len() > 10 {
                    ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    // 用 2%~98% 分位（而非 25%~75%）覆盖完整场景深度，避免漏掉近处/远处的表面
                    let dlo = ds[ds.len() / 50].max(0.3);
                    let dhi = ds[ds.len() * 49 / 50].min(500.0);
                    cam_depths[ci] = (dlo, dhi);
                }
            }
            let mut mids: Vec<f64> = cam_depths.iter().map(|&(a, b)| (a + b) * 0.5).collect();
            mids.sort_by(|a, b| a.partial_cmp(b).unwrap());
            median_depth = mids[mids.len() / 2];
            // 视野内稀疏点过少（位姿朝外）的相机沿用默认 300 会扫出巨大深度，
            // 这里回退到全局中位深度附近的合理范围
            for ci in 0..nc {
                if cam_depths[ci].1 > median_depth * 5.0 {
                    cam_depths[ci] = (median_depth * 0.5, median_depth * 2.0);
                }
            }
            println!(
                "  Depth from sparse: cam0=[{:.1},{:.1}] median={:.1}",
                cam_depths[0].0, cam_depths[0].1, median_depth
            );
        }
    }

    // GPS 海拔兜底：视野内 sparse 点太少、深度范围仍是默认 (1,300) 的相机，用相机 GPS 海拔
    // 与地面海拔差（≈飞行高度量级）估计一个更紧的深度范围。无 GPS 时 gps_aligned=false 跳过。
    if gps_aligned && z_ground.is_finite() {
        let mut gps_fallback = 0usize;
        for ci in 0..nc {
            if cam_depths[ci].0 == 1.0 && cam_depths[ci].1 == 300.0 {
                if let Some(z_cam) = cams[ci].gps_z {
                    let dz = (z_cam - z_ground).abs().max(1.0);
                    cam_depths[ci] = (dz * 0.3, dz * 3.0);
                    gps_fallback += 1;
                }
            }
        }
        if gps_fallback > 0 {
            println!(
                "  GPS depth fallback: {} sparse-poor cameras got range from altitude",
                gps_fallback
            );
        }
    }

    // 按基线距离选邻帧：基线太小深度分辨率差（几乎等于单目），取接近 0.25*中位深度的基线，
    // 既保证足够视差又避免过远导致的遮挡/外观变化。
    let target_base = median_depth * 0.25;
    let mut neighbors: Vec<Vec<usize>> = Vec::with_capacity(nc);
    for si in 0..nc {
        let mut order: Vec<(f64, usize)> = (0..nc)
            .filter(|&r| r != si)
            .map(|r| {
                let b = (cam_centers[si] - cam_centers[r]).norm();
                ((b - target_base).abs(), r)
            })
            .collect();
        order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        neighbors.push(order.into_iter().take(n_nbr).map(|(_, r)| r).collect());
    }

    // PatchMatch 迭代次数（传播 + 扰动）。coarse-to-fine 金字塔已给末层近收敛初值，
    // 末层只需少量迭代微调，默认 6（原 10）；可用环境变量 OWLRSCON_MVS_ITERS 覆盖（1..=20）。
    let num_iterations = std::env::var("OWLRSCON_MVS_ITERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(6usize)
        .clamp(1, 20);
    let cost_min = 0.6f32; // 最小 Census 相似度（低于此剔除；随机匹配≈0.5）
    let min_consistent = 3usize; // 融合时最少一致视角数（提高以剔除漂浮的球状噪声）
    let depth_err_px = 0.01f64; // 深度一致性相对误差（收紧以剔除跨视角不一致的漂点）
    let max_normal_error = 60.0f64.to_radians(); // 法向一致性最大夹角（放宽）

    println!(
        "Downsampled {}x{} f={:.0}, PatchMatch stereo (iter={}, {} views)...",
        iw, ih, cams[0].f, num_iterations, n_nbr
    );

    // PatchMatch 逐参考图像估计深度/法向（80-bit Census + 连续法向，传播 + 扰动，并行）。
    // 全分辨率 + 9×9 Census(3×u32) + 8 邻帧下，每相机 GPU 缓冲约 2.5GB，
    // 用保守估计把并行度压到 1，保证显存安全。
    // 全分辨率 MVS 每相机 GPU 缓冲约 6GB（census+gray+depth/normal/cost）；统一内存的 Mac 上
    // 并行度 >1 会让两个 ~6GB 任务同时驻留（~12GB），压爆内存 → Metal/wgpu 原生 segfault。
    // 强制 GPU 单任务（代码注释里「用保守估计把并行度压到 1」的本意），保证显存安全；
    // 宿主后处理（双边/中值/写盘）已挪到独立线程与下一张图的 GPU 计算重叠，见下方流水线。
    let mvs_threads = crate::backend::parallelism(iw as usize * ih as usize * 300 + (1 << 20)).min(1);
    println!("  MVS GPU parallelism: {} (+1 host post-process thread)", mvs_threads);
    println!(
        "  memory before PatchMatch: {}",
        crate::backend::memory_usage()
    );
    let pb = ProgressBar::new(nc as u64);
    pb.set_style(
        ProgressStyle::with_template("[{elapsed_precise}] PatchMatch {bar:40} {pos}/{len} ({eta})")
            .unwrap()
            .progress_chars("=>-"),
    );

    // 流水线重叠：GPU 线程串行跑「稀疏先验 + PatchMatch」（唯一触碰 compute client 的线程），
    // 宿主线程串行跑「诊断 + 双边 + 中值 + 写盘」等纯 CPU/磁盘后处理。两者经容量 1 的通道
    // 交接，使第 N+1 张图的 GPU 计算与第 N 张图的宿主后处理重叠——实测宿主后处理 ~10s/相机
    // 是最大瓶颈，重叠后 GPU 不再空转。顺序仍 0→1→2 串行、逐位确定；GPU 上仍同一时刻只有一个
    // PatchMatch 任务、显存不变；reset_client 只在 GPU 线程发生，满足其「无并发使用」前提。
    std::thread::scope(|s| {
        // tx 声明在 scope 闭包内：闭包正常返回或 panic 展开时，tx 都会被 RAII 丢弃从而关闭
        // 通道，宿主线程的 recv() 收到 Err 后退出，scope 才能 join 而不死锁。
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<(usize, Vec<f32>, Vec<[f32; 3]>, Vec<f32>)>(1);
        // 宿主后处理线程：只读 cams / 写盘，不碰 client。显式借出引用（Copy）供 move 闭包捕获。
        let cams_slice: &[RegCam] = &cams;
        let pb_ref = &pb;
        s.spawn(move || {
            for (si, d, n, c) in rx {
                // 诊断日志（每相机）
                println!("[DEBUG] cam {} depth {}", si, depth_stats_line(&d, &c));
                println!("[DEBUG] cam {} hist  {}", si, depth_histogram(&d, 10));
                let d = bilateral_smooth(&d, &cams_slice[si].gray, iw as usize, ih as usize);
                let d = median_filter_depth(&d, iw as usize, ih as usize);
                write_depth_map(si, &d, &n, &c, &out.mvs_dm_dir());
                pb_ref.inc(1);
            }
        });

        // GPU 线程（当前线程）：顺序处理每张图，完成后交给宿主线程后处理。
        for si in 0..nc {
            let (dlo, dhi) = cam_depths[si];
            let sd = sparse_depth_map(si, &cams, &sparse_pts, iw as usize, ih as usize, cx, cy);

            // 设备丢失（TDR / 驱动重置）会以 panic 的形式从 wgpu 的 Device::poll 抛出，
            // 且无法被「预检测」——只能提交后才知道。GPU 工作只在当前线程发生，因此这里
            // 捕获 panic、重建设备并重试该相机，把间歇性丢失从致命崩溃降级为可恢复的重试；
            // 重试耗尽才恢复原始 panic（保留原始 backtrace）。
            const DEVICE_LOST_MAX_RETRIES: usize = 2;
            let mut attempt = 0usize;
            let (d, n, c) = loop {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    patch_match_image_gpu(
                        si,
                        &cams,
                        &neighbors[si],
                        dlo * 0.5,
                        dhi * 1.4,
                        iw as usize,
                        ih as usize,
                        cx,
                        cy,
                        num_iterations,
                        &sd,
                    )
                }));
                match outcome {
                    Ok(result) => break result,
                    Err(_) if attempt < DEVICE_LOST_MAX_RETRIES => {
                        attempt += 1;
                        eprintln!(
                            "[MVS] cam {}: GPU 设备丢失（device lost），重建设备后重试 ({}/{})",
                            si, attempt, DEVICE_LOST_MAX_RETRIES
                        );
                        crate::backend::reset_client();
                    }
                    Err(payload) => {
                        eprintln!(
                            "[MVS] cam {}: GPU 设备丢失（device lost），重试 {} 次后仍失败，放弃",
                            si, DEVICE_LOST_MAX_RETRIES
                        );
                        std::panic::resume_unwind(payload);
                    }
                }
            };

            // 显存诊断 + 兜底：若清理后仍保留过高（跨相机累积），重建设备强制归还全部显存。
            if let Some(reserved) = crate::backend::memory_reserved_bytes() {
                let total = crate::backend::gpu_total_memory_bytes();
                println!(
                    "[DEBUG] cam {} mem {} MB reserved / {} MB total",
                    si,
                    reserved / 1_000_000,
                    total / 1_000_000
                );
                if reserved > total / 4 {
                    eprintln!(
                        "[MVS] cam {}: 显存保留 {} MB 偏高，重建设备归还显存",
                        si,
                        reserved / 1_000_000
                    );
                    crate::backend::reset_client();
                }
            }

            if tx.send((si, d, n, c)).is_err() {
                // 宿主后处理线程已退出（panic），无法继续消费，中止。
                eprintln!("[MVS] 宿主后处理线程已退出，中止 PatchMatch");
                break;
            }
        }
        // 显式关闭通道：宿主线程 recv() 收到 Err 后退出，scope 才能 join。
        // （tx 声明在本闭包内，即使不写这一行，闭包返回/panic 展开时也会被 RAII 丢弃关闭通道。）
        drop(tx);
    });
    pb.finish_and_clear();
    println!(
        "  depth maps computed + median filtered -> {} ({} cameras)",
        out.mvs_dm_dir(), nc
    );

    // 融合：逐相机从盘读回（带 LRU 缓存），反投影 + 邻帧深度一致性
    let n_px = iw as usize * ih as usize;
    let mut all_pts: Vec<DensePt> = Vec::new();
    let mut cache: HashMap<usize, (Vec<f32>, Vec<[f32; 3]>, Vec<f32>)> = HashMap::new();
    for si in 0..nc {
        let mut needed: Vec<usize> = Vec::with_capacity(neighbors[si].len() + 1);
        needed.push(si);
        needed.extend_from_slice(&neighbors[si]);
        for &m in &needed {
            if !cache.contains_key(&m) {
                cache.insert(m, read_depth_map(m, n_px, &out.mvs_dm_dir()));
            }
        }
        {
            let (d_si, n_si, c_si) = &cache[&si];
            let nbr_depths: Vec<&[f32]> = neighbors[si]
                .iter()
                .map(|&ri| cache[&ri].0.as_slice())
                .collect();
            let nbr_normals: Vec<&[[f32; 3]]> = neighbors[si]
                .iter()
                .map(|&ri| cache[&ri].1.as_slice())
                .collect();
            // 全分辨率下彩色图不常驻内存，融合时按需从磁盘重读
            let color = image::open(&cams[si].path)
                .unwrap()
                .resize_exact(iw as u32, ih as u32, image::imageops::FilterType::Lanczos3)
                .to_rgb8();
            all_pts.extend(fuse_camera(
                si,
                &cams,
                &neighbors[si],
                d_si,
                n_si,
                c_si,
                &nbr_depths,
                &nbr_normals,
                &color,
                iw as usize,
                ih as usize,
                cx,
                cy,
                cost_min,
                depth_err_px,
                min_consistent,
                max_normal_error,
            ));
        }
        // LRU 淘汰：超过上限时淘汰距 si 最远且不在当前邻域中的图
        while cache.len() > FUSION_CACHE_CAP {
            let evict = cache
                .keys()
                .filter(|&&k| k != si && !neighbors[si].contains(&k))
                .map(|&k| (k, (k as i64 - si as i64).abs()))
                .max_by_key(|&(_, d)| d)
                .map(|(k, _)| k);
            match evict {
                Some(k) => {
                    cache.remove(&k);
                }
                None => break,
            }
        }
    }
    println!("  fused {} points", all_pts.len());
    // 用稀疏点云包围盒约束：剔除场景外漂浮噪声
    if let Some((lo, hi)) = sparse_bbox {
        all_pts.retain(|p| {
            p.x > lo.x && p.x < hi.x && p.y > lo.y && p.y < hi.y && p.z > lo.z && p.z < hi.z
        });
        println!(
            "  bbox constraint: {} points within sparse bounds [{:.1},{:.1},{:.1}]~[{:.1},{:.1},{:.1}]",
            all_pts.len(),
            lo.x,
            lo.y,
            lo.z,
            hi.x,
            hi.y,
            hi.z
        );
    }
    if all_pts.is_empty() {
        println!("No dense points");
        return;
    }

    // 到稀疏点云的距离约束：剔除离稀疏表面过远的稠密点（外部团状噪声）
    if !sparse_pts.is_empty() {
        let max_dist = (median_depth * 0.06).max(0.1);
        let cell = max_dist;
        let mut sgrid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        for (i, p) in sparse_pts.iter().enumerate() {
            sgrid
                .entry((
                    (p.x / cell) as i64,
                    (p.y / cell) as i64,
                    (p.z / cell) as i64,
                ))
                .or_default()
                .push(i);
        }
        let before = all_pts.len();
        all_pts.retain(|pt| {
            let cx = (pt.x / cell) as i64;
            let cy = (pt.y / cell) as i64;
            let cz = (pt.z / cell) as i64;
            for dz in -2i64..=2 {
                for dy in -2i64..=2 {
                    for dx in -2i64..=2 {
                        if let Some(ids) = sgrid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &j in ids {
                                let p = sparse_pts[j];
                                if (pt.x - p.x).powi(2)
                                    + (pt.y - p.y).powi(2)
                                    + (pt.z - p.z).powi(2)
                                    < max_dist * max_dist
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            false
        });
        println!(
            "  distance-to-sparse: {} -> {} points (within {:.2})",
            before,
            all_pts.len(),
            max_dist
        );
    }

    let mut xs: Vec<f64> = all_pts.iter().map(|p| p.x).collect();
    let mut ys: Vec<f64> = all_pts.iter().map(|p| p.y).collect();
    let mut zs: Vec<f64> = all_pts.iter().map(|p| p.z).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (mx, my, mz) = (xs[xs.len() / 2], ys[ys.len() / 2], zs[zs.len() / 2]);
    let mut dists: Vec<f64> = all_pts
        .iter()
        .map(|p| ((p.x - mx).powi(2) + (p.y - my).powi(2) + (p.z - mz).powi(2)).sqrt())
        .collect();
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = dists[dists.len() / 2];
    let max_d = (med * 5.0).max(med + 1.0);
    all_pts.retain(|p| {
        ((p.x - mx).powi(2) + (p.y - my).powi(2) + (p.z - mz).powi(2)).sqrt() < max_d
    });

    // 体素尺寸与深度图地面分辨率(GSD)挂钩，取代原来「场景中位半径 1%」的粗糙启发式。
    // GSD = 一个像素在 median_depth 深度处对应的世界尺寸 = median_depth / f（f 为像素焦距）。
    // 本场景 median_depth≈97、f≈4256 → GSD≈2.3cm/px；旧公式 med*0.01≈0.7m 比 GSD 粗约 30 倍，
    // 是 mesh/glb 细节的硬天花板。取 voxel_px 个像素宽作体素边长（默认 2）：保留 PatchMatch
    // 有效细节、压掉单像素噪声。可用环境变量 OWLRSCON_MVS_VOXEL_PX 覆盖（1..=16，越小越密）。
    // 注意：点云密度按 vs² 反比增长（2px→约 10~20M 点），且后续统计滤波/MLS 是单线程 CPU，
    // 点数翻倍耗时约同步翻倍；先用 2 试跑，若融合太久可调到 4~8。
    let gsd = (median_depth / cams[0].f).max(1e-4);
    let voxel_px = std::env::var("OWLRSCON_MVS_VOXEL_PX")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(2.0)
        .clamp(1.0, 16.0);
    let vs = (gsd * voxel_px).max(0.01);
    println!(
        "  dense voxel = {:.3} m (GSD {:.3} m/px x {:.1} px)",
        vs, gsd, voxel_px
    );
    // (count, sx, sy, sz, snx, sny, snz, sr, sg, sb)
    let mut vox: BTreeMap<(i64, i64, i64), (usize, f64, f64, f64, f64, f64, f64, u64, u64, u64)> =
        BTreeMap::new();
    for p in &all_pts {
        let e = vox
            .entry((
                (p.x / vs).round() as i64,
                (p.y / vs).round() as i64,
                (p.z / vs).round() as i64,
            ))
            .or_default();
        e.0 += 1;
        e.1 += p.x;
        e.2 += p.y;
        e.3 += p.z;
        e.4 += p.nx;
        e.5 += p.ny;
        e.6 += p.nz;
        e.7 += p.r as u64;
        e.8 += p.g as u64;
        e.9 += p.b as u64;
    }
    // 体素去重，保留体素坐标用于邻域统计；法向平均后重新归一。
    let dedup_vox: Vec<((i64, i64, i64), DensePt)> = vox
        .into_iter()
        .map(|((vx, vy, vz), (n, sx, sy, sz, snx, sny, snz, sr, sg, sb))| {
            let n = n as f64;
            let (nx, ny, nz) = (snx / n, sny / n, snz / n);
            let nl = (nx * nx + ny * ny + nz * nz).sqrt();
            let (nx, ny, nz) = if nl < 1e-12 {
                (0.0, 0.0, 1.0)
            } else {
                (nx / nl, ny / nl, nz / nl)
            };
            (
                (vx, vy, vz),
                DensePt {
                    x: sx / n,
                    y: sy / n,
                    z: sz / n,
                    nx,
                    ny,
                    nz,
                    r: (sr / n as u64) as u8,
                    g: (sg / n as u64) as u8,
                    b: (sb / n as u64) as u8,
                },
            )
        })
        .collect();

    // 统计离群滤波（PCL statistical outlier removal）：对每个点求 k 近邻平均距离，
    // 剔除平均距离 > 全局均值 + std_mult*标准差 的点。
    let k_nn = 8usize;
    let std_mult = 0.5f64;
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (i, ((vx, vy, vz), _)) in dedup_vox.iter().enumerate() {
        grid.entry((*vx, *vy, *vz)).or_default().push(i);
    }
    let n_pts = dedup_vox.len();
    let mut mean_dists: Vec<f64> = vec![0.0; n_pts];
    for (i, ((vx, vy, vz), p)) in dedup_vox.iter().enumerate() {
        let mut dists: Vec<f64> = Vec::new();
        'outer: for rad in 1i64..=4 {
            for dz in -rad..=rad {
                for dy in -rad..=rad {
                    for dx in -rad..=rad {
                        if dx.abs() < rad && dy.abs() < rad && dz.abs() < rad {
                            continue;
                        }
                        if let Some(pts) = grid.get(&(vx + dx, vy + dy, vz + dz)) {
                            for &j in pts {
                                if j == i {
                                    continue;
                                }
                                let q = &dedup_vox[j].1;
                                dists.push(
                                    ((p.x - q.x).powi(2) + (p.y - q.y).powi(2) + (p.z - q.z).powi(2))
                                        .sqrt(),
                                );
                                if dists.len() >= k_nn {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        }
        if dists.is_empty() {
            mean_dists[i] = f64::MAX;
        } else {
            let m = dists.len().min(k_nn);
            let s: f64 = dists.iter().take(m).sum();
            mean_dists[i] = s / m as f64;
        }
    }
    let finite: Vec<f64> = mean_dists
        .iter()
        .copied()
        .filter(|d| d.is_finite())
        .collect();
    let mean_md = finite.iter().sum::<f64>() / finite.len().max(1) as f64;
    let var_md =
        finite.iter().map(|d| (d - mean_md).powi(2)).sum::<f64>() / finite.len().max(1) as f64;
    let threshold = mean_md + std_mult * var_md.sqrt();
    let dedup: Vec<DensePt> = dedup_vox
        .into_iter()
        .zip(mean_dists)
        .filter(|(_, md)| *md < threshold)
        .map(|(((_, _, _), p), _)| p)
        .collect();

    // MLS 平滑：把每个点投影到局部拟合平面消除表面毛刺（法向保持不变，仅平移点）
    let mls_h = (vs * 3.0).max(0.03);
    let dedup = mls_smooth_pts(&dedup, mls_h);
    println!("  MLS smoothing applied (h={:.3})", mls_h);

    let mut ply = format!("ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n", dedup.len());
    for p in &dedup {
        ply.push_str(&format!(
            "{} {} {} {} {} {} {} {} {}\n",
            p.x, p.y, p.z, p.nx, p.ny, p.nz, p.r, p.g, p.b
        ));
    }
    fs::write(out.dense_ply(), &ply).unwrap();
    println!(
        "Dense: {}→{} pts → dense.ply ({:.1} KB)",
        all_pts.len(),
        dedup.len(),
        ply.len() as f64 / 1024.0
    );

}

fn relative_pose_mvs(
    r_s: &Matrix3<f64>,
    t_s: &Vector3<f64>,
    r_r: &Matrix3<f64>,
    t_r: &Vector3<f64>,
) -> (Matrix3<f64>, Vector3<f64>) {
    let r_sr = r_r * r_s.transpose();
    (r_sr, t_r - r_sr * t_s)
}

#[test]
fn mls_keeps_wall_samples_out_of_roof_fit() {
    let mut pts = Vec::new();
    for i in -2..=2 {
        for j in -2..=2 {
            let p = DensePt {
                x: i as f64, y: j as f64, z: 0.,
                nx: 0., ny: 0., nz: 1., r: 0, g: 0, b: 0,
            };
            pts.push(p);
            pts.push(DensePt { x: 0., z: -1., nx: 1., nz: 0., ..p });
        }
    }
    pts[24].z = 0.1;
    let roof = mls_smooth_pts(&pts, 4.)[24];
    assert!(roof.z.abs() < 0.01);
}
