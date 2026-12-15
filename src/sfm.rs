use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

use image::RgbImage;
use nalgebra::{self as na, DMatrix, DVector, Matrix3, Matrix3x4, Vector3, SVD};
use rand::prelude::*;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::imgproc::feature_dimensions;
use crate::matching::Match;
use crate::tracks::Track;
use crate::types::{ImageFeatures, RANSAC_SEED};

// =====================================================================
//  Sparse Reconstruction (COLMAP-style incremental SfM)
// =====================================================================

// ---------------------------------------------------------------------
//  Options (COLMAP incremental mapper defaults)
// ---------------------------------------------------------------------
const INIT_MIN_NUM_INLIERS: usize = 100;
const INIT_MIN_TRI_ANGLE_DEG: f64 = 4.0;
const INIT_MAX_FORWARD_MOTION: f64 = 0.95;
const INIT_MAX_REG_TRIALS: usize = 3;
const INIT_NUM_TRIALS: usize = 3;

const MAX_REG_TRIALS: usize = 3;
const MAX_MODEL_OVERLAP: usize = 20;

// 选图时的序列邻近权重：grow 优先注册「离最近一张图 index 最近」的图（同航线前向延续），
// 避免被重复纹理/高纹理的跨航线图顶到队首、把航线间距拼乱。对蛇形航线，同航线图 index 相邻，
// 跨航线图 index 差 ~45-60；该权重让前向图（|Δindex|≈1）稳定压过跨航线图（|Δindex|≈60）。
const SEQ_PROXIMITY_WEIGHT: f64 = 50.0;

// 多子模型重建：图像对匹配数达到该阈值才作为子模型种子
const SUB_MODEL_MIN_MATCHES: usize = 50;

// 子模型合并：无共享相机、仅靠薄接缝共享 track 时，可接受的最小内点数。
// 跨线（180° 转向、相邻航线只在掉头处重叠）真对应点本就不多，但 3 个内点
// 会让 1~2 条假 track 就通过门槛，把航线在错误的相对位姿下拼起来（实测
// 13 条航线被拼乱、整体塌缩到 ~1/10 尺度）。10 个内点是安全下限。
const MIN_MERGE_SHARED_TRACKS: usize = 10;

// 纯 track（无共享相机）合并时，至少需要这么多共享 track 才尝试对齐。
// （当前循环式合并用 collect_merge_anchors 的 bn<4 门槛，此常量仅作参考保留。）
#[allow(dead_code)]
const MIN_TRACK_ONLY_ALIGN: usize = 4;

// Sim3 合并的尺度范围保护：子模型尺度任意（无 GPS），但不应极端。
const MERGE_SCALE_MIN: f64 = 0.1;
const MERGE_SCALE_MAX: f64 = 10.0;

// 增量注册时，每注册 N 张图才做一次全局 BA（局部 BA 每张都做），加速重建
const GLOBAL_BA_EVERY: usize = 5;
// 诊断开关：置 true 关闭 grow 阶段的全局 BA（含每 N 张与 grow 结束），只剩 local BA + PnP，
// 用来判断航线被拼乱是全局 BA 导致的还是注册本身导致的。定位后再改回 false。
const DISABLE_GLOBAL_BA_DIAG: bool = false;

// Submodel reconstruction switch: the raw value passed via -submodels is
// parsed here into the actual number of submodels.
// - <=0: automatic = ceil(num_images / MAX_GROW_IMAGES)
// - 1:   single model (goes through `reconstruct`)
// - >=2: user-specified N submodels (cluster the match connectivity graph
//        into N clusters, reconstruct each independently, then merge via Sim3)
//
/// # Parameters
/// - `requested`: raw value passed via `-submodels`; semantics as described above;
/// - `num_images`: total number of images to reconstruct, used for the
///   automatic estimate and for the upper bound.
///
/// # Returns
/// - `1`: single-model reconstruction (goes through `reconstruct`);
/// - `>= 2`: number of submodels for multi-submodel reconstruction,
///   guaranteed to lie in `[2, max(2, num_images / 2)]`.
fn resolve_num_submodels(requested: i64, num_images: usize) -> usize {
    let n = if requested <= 0 {
        (num_images + MAX_GROW_IMAGES - 1) / MAX_GROW_IMAGES
    } else if requested == 1 {
        1
    } else {
        requested as usize
    };
    if n <= 1 {
        return 1;
    }
    let max_k = (num_images / 2).max(2);
    n.clamp(2, max_k)
}

// 每个子模型最多额外注册多少张图（不含种子 2 张）。航线实际 7~10 张不等（日志里 33~42
// 就是 10 张）。旧值 8（2+8=10 张）让每个子模型恰好覆盖一条最长航线，但代价是 101 张图
// 被拆成 13 主子模型 + ~37 桥接子模型，每个桥接又重复重建 ~10 张图，grow+bridge 阶段
// 达 40 分钟（2026-12-10 提速前实测）。
// 抬到 15（2+15=17 张 ≈ 1.5~2 条航线）：子模型数从 50 降到 ~10 上下，桥接和 merge 大幅
// 减少。代价：单条增量链在航线耗尽后会跨到下一条航线（seq 邻近惩罚只在同航线内优先，
// 跨线大跳不可避免），任意尺度子模型内会累积漂移；合并后的 GPS 先验 BA 提供绝对尺度/
// 位置锚定来兜漂移。若最终精度下降，回落到 10~12，或单独收窄桥接子模型的增长上限。
const MAX_GROW_IMAGES: usize = 15;

// 调平开关：合并前把每个子模型的相机视向（R^T e_z）对齐到共同参考。对陡坡地形这会
// 把山坡起伏一起转掉、压扁 z（实测 z 从 94m 压到 40m），先置 false 验证 z 是否恢复。
const ENABLE_LEVELING: bool = false;

// GPS 先验（可选）：有 ≥GPS_MIN_ANCHORS 个带 GPS 的已注册相机时，在全局 BA 里加软约束，
// 把相机中心拉向 EXIF GPS 的 ENU 米制位置，同时给重建一个米制尺度。σ 越小先验越强。
// 无 GPS 时完全不参与，重建走原来的任意尺度 + RMS 归一。
const GPS_MIN_ANCHORS: usize = 3;
const GPS_PRIOR_SIGMA_XY_M: f64 = 1.0;
const GPS_PRIOR_SIGMA_Z_M: f64 = 1.0;

// 姿态先验自检：ENU 对齐后，重建旋转 vs XMP 姿态的中位角度残差超过该阈值（度）就跳过姿态
// 先验（说明 yaw/pitch/roll 的轴序/符号约定或数据不一致，硬拉会损坏重建）。
const ATT_PRIOR_MAX_INIT_RESIDUAL_DEG: f64 = 30.0;

const ABS_POSE_MIN_NUM_INLIERS: usize = 30;
const ABS_POSE_MAX_ERROR_PX: f64 = 12.0;
const ABS_POSE_MIN_INLIER_RATIO: f64 = 0.25;

const CREATE_MAX_ANGLE_ERROR_DEG: f64 = 2.0;
#[allow(dead_code)]
const CONTINUE_MAX_ANGLE_ERROR_DEG: f64 = 2.0;
const MERGE_MAX_REPROJ_ERROR_PX: f64 = 4.0;
const COMPLETE_MAX_REPROJ_ERROR_PX: f64 = 4.0;
const FILTER_MAX_REPROJ_ERROR_PX: f64 = 4.0;
const FILTER_MIN_TRI_ANGLE_DEG: f64 = 1.5;

// 每注册一张图后的「BA+重三角化+合并+过滤」轮数。实测每轮都对全子模型点集做一次
// 局部 BA（serial Jacobian 装配 + SVD 重三角化），8 轮是每步 15~25s 的主因。增量注册
// 第 1 轮修新点、第 2~3 轮基本稳定，3 轮足够；early-break（removed==0 && change<0.01）
// 仍会提前停。若后续发现精度不够再调回 4~6。
const MAX_REFINEMENTS: usize = 3;
const MAX_REFINEMENT_CHANGE: f64 = 0.01;

const BA_LOCAL_NUM_IMAGES: usize = 6;
const BA_LOCAL_MAX_ITERATIONS: usize = 15;
// 全局 BA 的 LM 迭代上限。旧值 400：单模型 ~20K 点时一次全局 BA 实测 ~463~538s（≈400 轮
// ×~1.2s/轮），是末尾 GPS BA 慢的主因。150 对已近收敛的模型（grow 全程 local BA + GPS 先验
// 锚定，末尾 BA 起点已很接近最优）仍非常宽裕，Ceres 同类问题通常 <50 轮收敛；若 [ba-dbg]
// 显示仍撞到 150 上限再单独调。
const BA_GLOBAL_MAX_ITERATIONS: usize = 150;
// LM 收敛判据：单步接受时代价的相对下降低于此值即视为收敛、提前退出。BA 代价是平均
// 重投影误差（px² 量级），旧值 1e-6 相对下降≈1e-6 px²，接近机器精度、会把末尾全局 BA 拖到
// 跑满上限；1e-4（0.01%）对最终点/相机精度的影响 <0.01 px、肉眼不可见，却能把迭代数从
// 数百压到几十。没有它（或太紧）会跑满 BA_GLOBAL_MAX_ITERATIONS（见 bundle_adjust）。
const BA_CONVERGENCE_TOL: f64 = 1e-4;
// BA Jacobian 装配/Schur 补的并行块数：固定值（与机器线程数无关），按块序 0..N 归约，
// 保证跨机逐位一致（同一串 f64 运算、同一顺序）。16 块足以喂满常见 8~16 核。
const BA_PAR_BLOCKS: usize = 16;

const MIN_FOCAL_LENGTH_RATIO: f64 = 0.1;
const MAX_FOCAL_LENGTH_RATIO: f64 = 10.0;

pub(crate) const RANSAC_ITERATIONS: usize = 2000;
// 自适应终止置信度：需要以多大概率保证「已抽到过一组全内点样本」。
const RANSAC_CONFIDENCE: f64 = 0.99;
// 历史：原为固定 8px 几何过滤阈值（4→8px 实验）。现已由 MAGSAC 风格 σ-consensus
// 取代（见 MAGSAC_SIGMA_MAX_PX），此常量仅作参考保留。
#[allow(dead_code)]
pub(crate) const RANSAC_THRESHOLD_PX: f64 = 8.0;

// MAGSAC 风格 σ-consensus：不再用手调 inlier 阈值，而是对噪声标准差 σ 在
// [σ_min, σ_max] 上均匀先验边缘化。σ_max 只是噪声的宽松上界（远不如阈值敏感），
// σ_min 是数值下限（避免 0 除）。单位：像素。
const MAGSAC_SIGMA_MIN_PX: f64 = 0.1;
pub(crate) const MAGSAC_SIGMA_MAX_PX: f64 = 10.0;
// IRLS 精修迭代次数与 σ-consensus 软内点权重门槛。
const MAGSAC_IRLS_ITERATIONS: usize = 10;
const MAGSAC_INLIER_WEIGHT: f64 = 0.5;

// ---------------------------------------------------------------------
//  Core types
// ---------------------------------------------------------------------
#[derive(Clone)]
struct CameraPose {
    r: Matrix3<f64>,
    t: Vector3<f64>,
}

#[derive(Clone)]
struct Point3D {
    xyz: Vector3<f64>,
    track_id: usize,
    error: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum LossType {
    Trivial,
    SoftL1,
    Cauchy,
}

impl LossType {
    fn weight(&self, r2: f64) -> f64 {
        match self {
            LossType::Trivial => 1.0,
            LossType::SoftL1 => (1.0 + r2).powf(-0.5),
            LossType::Cauchy => 1.0 / (1.0 + r2),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum ImageSelectionMethod {
    MaxVisiblePointsNum,
    MaxVisiblePointsRatio,
    MinUncertainty,
}

const IMAGE_SELECTION_METHOD: ImageSelectionMethod = ImageSelectionMethod::MaxVisiblePointsNum;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SfmStatus {
    Success,
    BadInitialPair,
    NoInitialPair,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum TwoViewConfig {
    Undefined,
    Calibrated,
    Uncalibrated,
    Degenerate,
    PlanarOrPanoramic,
}

#[allow(dead_code)]
struct TwoViewGeometry {
    config: TwoViewConfig,
    f: Matrix3<f64>,
    e: Matrix3<f64>,
    h: Matrix3<f64>,
    cam2_from_cam1: CameraPose,
    inliers: Vec<usize>,
    tri_angle: f64,
}

// ---------------------------------------------------------------------
//  Calibration / EXIF
// ---------------------------------------------------------------------
#[derive(Clone)]
pub(crate) struct CameraIntrinsics {
    pub(crate) k: Matrix3<f64>,
    has_prior_focal: bool,
}

impl CameraIntrinsics {
    pub(crate) fn from_image_dimensions(w: u32, h: u32) -> Self {
        let wf = w as f64;
        let hf = h as f64;
        let f = wf.max(hf);
        let cx = wf / 2.0;
        let cy = hf / 2.0;
        let k = Matrix3::new(f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0);
        CameraIntrinsics {
            k,
            has_prior_focal: false,
        }
    }

    fn from_image_with_exif(path: &str, w: u32, h: u32) -> Self {
        let wf = w as f64;
        let hf = h as f64;
        let mut f_px = wf.max(hf);
        let mut has_prior = false;

        if let Ok(data) = fs::read(path) {
            // 优先用 35mm 等效焦距（EXIF 0xA405），与传感器尺寸无关、最可靠：
            // f_px = 图像宽 × (focal35 / 36mm 全画幅宽)。避免依赖易错的传感器宽度猜测。
            if let Some(fl35) = read_exif_focal_length_35mm(&data) {
                let f_from_exif = wf * fl35 / 36.0;
                if f_from_exif > 500.0 && f_from_exif < 100000.0 && f_from_exif > wf * 0.1 {
                    f_px = f_from_exif;
                    has_prior = true;
                }
            }
            // 兜底：物理焦距(mm) + 传感器宽度，仅在没有 35mm 等效焦距时使用
            if !has_prior {
                if let Some(fl_mm) = read_exif_focal_length(&data) {
                    let sensor_w_mm = 6.2;
                    let f_from_exif = wf * fl_mm / sensor_w_mm;
                    if f_from_exif > 500.0 && f_from_exif < 100000.0 && f_from_exif > wf * 0.1 {
                        f_px = f_from_exif;
                        has_prior = true;
                    }
                }
            }
        }

        let cx = wf / 2.0;
        let cy = hf / 2.0;
        let k = Matrix3::new(f_px, 0.0, cx, 0.0, f_px, cy, 0.0, 0.0, 1.0);
        CameraIntrinsics {
            k,
            has_prior_focal: has_prior,
        }
    }
}

fn read_exif_focal_tag(data: &[u8], target_tag: u16) -> Option<f64> {
    let mut pos = 0;
    while pos + 4 < data.len() {
        if data[pos] == 0xFF && data[pos + 1] == 0xE1 {
            break;
        }
        pos += 1;
    }
    if pos + 10 > data.len() {
        return None;
    }
    let app1_len = ((data[pos + 2] as usize) << 8) | (data[pos + 3] as usize);
    if pos + 2 + app1_len > data.len() {
        return None;
    }
    let exif_start = pos + 4;
    if &data[exif_start..exif_start + 6] != b"Exif\x00\x00" {
        return None;
    }
    let tiff_start = exif_start + 6;
    if tiff_start + 8 > data.len() {
        return None;
    }
    let le = &data[tiff_start..tiff_start + 2] == b"\x49\x49";

    let read_u16 = |p: usize| -> u16 {
        if le {
            (data[p] as u16) | ((data[p + 1] as u16) << 8)
        } else {
            ((data[p] as u16) << 8) | (data[p + 1] as u16)
        }
    };
    let read_u32 = |p: usize| -> u32 {
        if le {
            (data[p] as u32)
                | ((data[p + 1] as u32) << 8)
                | ((data[p + 2] as u32) << 16)
                | ((data[p + 3] as u32) << 24)
        } else {
            ((data[p] as u32) << 24)
                | ((data[p + 1] as u32) << 16)
                | ((data[p + 2] as u32) << 8)
                | (data[p + 3] as u32)
        }
    };

    let tiff_off = read_u32(tiff_start + 4) as usize;
    let parse_ifd = |ifd_base: usize| -> Option<f64> {
        if ifd_base + 2 > data.len() {
            return None;
        }
        let n = read_u16(ifd_base) as usize;
        let mut ep = ifd_base + 2;
        for _ in 0..n.min(200) {
            if ep + 12 > data.len() {
                break;
            }
            let tag = read_u16(ep);
            if tag == target_tag {
                let typ = read_u16(ep + 2);
                let count = read_u32(ep + 4);
                if typ == 3 && count >= 1 {
                    // SHORT：值内联存储在 4 字节值域的低 16 位（如 FocalLengthIn35mm）
                    return Some(read_u16(ep + 8) as f64);
                } else if typ == 5 && count >= 1 {
                    // RATIONAL：值存于偏移处，8 字节 num/den（如 FocalLength）
                    let val_off = read_u32(ep + 8) as usize;
                    let vp = tiff_start + val_off;
                    if vp + 8 <= data.len() {
                        let num = read_u32(vp) as f64;
                        let den = read_u32(vp + 4) as f64;
                        if den > 0.0 {
                            return Some(num / den);
                        }
                    }
                }
            }
            ep += 12;
        }
        None
    };

    if let Some(fl) = parse_ifd(tiff_start + tiff_off) {
        return Some(fl);
    }
    let ifd0_pos = tiff_start + tiff_off;
    let n_entries = read_u16(ifd0_pos) as usize;
    let mut ep = ifd0_pos + 2;
    for _ in 0..n_entries.min(200) {
        if ep + 12 > data.len() {
            break;
        }
        if read_u16(ep) == 0x8769 {
            let sub_off = read_u32(ep + 8) as usize;
            if let Some(fl) = parse_ifd(tiff_start + sub_off) {
                return Some(fl);
            }
        }
        ep += 12;
    }
    None
}

/// 物理焦距(mm)，EXIF 0x920A。
fn read_exif_focal_length(data: &[u8]) -> Option<f64> {
    read_exif_focal_tag(data, 0x920A)
}

/// 35mm 等效焦距，EXIF 0xA405。
fn read_exif_focal_length_35mm(data: &[u8]) -> Option<f64> {
    read_exif_focal_tag(data, 0xA405)
}

/// 读取 EXIF GPS（纬度/经度/海拔），返回 `(lat_deg, lon_deg, alt_m)`。无 GPS 时返回 `None`。
/// 解析 GPS IFD（EXIF 0x8825 指向），读 GPSLatitude(0x0002)/GPSLongitude(0x0004)（3 个
/// RATIONAL：度/分/秒）与 GPSAltitude(0x0006)，并处理 N/S、E/W 符号。
fn read_exif_gps(data: &[u8]) -> Option<(f64, f64, f64)> {
    let mut pos = 0;
    while pos + 4 < data.len() {
        if data[pos] == 0xFF && data[pos + 1] == 0xE1 {
            break;
        }
        pos += 1;
    }
    if pos + 10 > data.len() {
        return None;
    }
    let app1_len = ((data[pos + 2] as usize) << 8) | (data[pos + 3] as usize);
    if pos + 2 + app1_len > data.len() {
        return None;
    }
    let exif_start = pos + 4;
    if &data[exif_start..exif_start + 6] != b"Exif\x00\x00" {
        return None;
    }
    let tiff = exif_start + 6;
    if tiff + 8 > data.len() {
        return None;
    }
    let le = &data[tiff..tiff + 2] == b"\x49\x49";
    let read_u16 = |p: usize| -> u16 {
        if le {
            data[p] as u16 | ((data[p + 1] as u16) << 8)
        } else {
            ((data[p] as u16) << 8) | data[p + 1] as u16
        }
    };
    let read_u32 = |p: usize| -> u32 {
        if le {
            (data[p] as u32)
                | ((data[p + 1] as u32) << 8)
                | ((data[p + 2] as u32) << 16)
                | ((data[p + 3] as u32) << 24)
        } else {
            ((data[p] as u32) << 24)
                | ((data[p + 1] as u32) << 16)
                | ((data[p + 2] as u32) << 8)
                | (data[p + 3] as u32)
        }
    };

    let ifd0 = tiff + read_u32(tiff + 4) as usize;
    let n0 = read_u16(ifd0) as usize;
    let mut gps_ifd = None;
    let mut ep = ifd0 + 2;
    for _ in 0..n0.min(200) {
        if ep + 12 > data.len() {
            break;
        }
        if read_u16(ep) == 0x8825 {
            gps_ifd = Some(tiff + read_u32(ep + 8) as usize);
            break;
        }
        ep += 12;
    }
    let gps = gps_ifd?;
    if gps + 2 > data.len() {
        return None;
    }

    let read_rat = |p: usize| -> f64 {
        let num = read_u32(p) as f64;
        let den = read_u32(p + 4) as f64;
        if den > 0.0 {
            num / den
        } else {
            0.0
        }
    };

    let n = read_u16(gps) as usize;
    let mut lat: Option<f64> = None;
    let mut lon: Option<f64> = None;
    let mut alt: Option<f64> = None;
    let mut lat_ref = b'N';
    let mut lon_ref = b'E';
    let mut ep = gps + 2;
    for _ in 0..n.min(64) {
        if ep + 12 > data.len() {
            break;
        }
        let tag = read_u16(ep);
        let typ = read_u16(ep + 2);
        let count = read_u32(ep + 4);
        match tag {
            0x0001 => lat_ref = data[ep + 8],
            0x0003 => lon_ref = data[ep + 8],
            0x0002 if typ == 5 && count >= 3 => {
                let vp = tiff + read_u32(ep + 8) as usize;
                if vp + 24 <= data.len() {
                    lat = Some(read_rat(vp) + read_rat(vp + 8) / 60.0 + read_rat(vp + 16) / 3600.0);
                }
            }
            0x0004 if typ == 5 && count >= 3 => {
                let vp = tiff + read_u32(ep + 8) as usize;
                if vp + 24 <= data.len() {
                    lon = Some(read_rat(vp) + read_rat(vp + 8) / 60.0 + read_rat(vp + 16) / 3600.0);
                }
            }
            0x0006 if typ == 5 && count >= 1 => {
                let vp = tiff + read_u32(ep + 8) as usize;
                if vp + 8 <= data.len() {
                    alt = Some(read_rat(vp));
                }
            }
            _ => {}
        }
        ep += 12;
    }

    let mut lat = lat?;
    let mut lon = lon?;
    if lat_ref == b'S' {
        lat = -lat;
    }
    if lon_ref == b'W' {
        lon = -lon;
    }
    Some((lat, lon, alt.unwrap_or(0.0)))
}

/// GPS 先验数据：每张图的 ENU 米制目标位置（None = 无 GPS）。`count` 为有 GPS 的图数。
struct GpsData {
    enu: Vec<Option<Vector3<f64>>>,
    count: usize,
}

/// 从所有图片 EXIF 读 GPS，转成以平均经纬度为原点的 ENU（东/北/上，米）。
/// 少于 `GPS_MIN_ANCHORS` 张有 GPS 时返回全 None（调用方走无 GPS 路径）。
fn build_gps_enu(paths: &[String]) -> GpsData {
    let n = paths.len();
    let mut raw: Vec<Option<(f64, f64, f64)>> = vec![None; n];
    let mut lats: Vec<f64> = Vec::new();
    let mut lons: Vec<f64> = Vec::new();
    for (i, p) in paths.iter().enumerate() {
        if let Ok(data) = fs::read(p) {
            if let Some((lat, lon, alt)) = read_exif_gps(&data) {
                raw[i] = Some((lat, lon, alt));
                lats.push(lat);
                lons.push(lon);
            }
        }
    }
    if lats.len() < GPS_MIN_ANCHORS {
        return GpsData {
            enu: vec![None; n],
            count: lats.len(),
        };
    }
    let lat0 = lats.iter().sum::<f64>() / lats.len() as f64;
    let lon0 = lons.iter().sum::<f64>() / lons.len() as f64;
    let m_lat = 111_320.0;
    let m_lon = 111_320.0 * lat0.to_radians().cos();
    let enu = raw
        .into_iter()
        .map(|g| {
            g.map(|(lat, lon, alt)| {
                Vector3::new((lon - lon0) * m_lon, (lat - lat0) * m_lat, alt)
            })
        })
        .collect();
    GpsData { enu, count: lats.len() }
}

// ---------------------------------------------------------------------
//  XMP 相机姿态（yaw/pitch/roll）
// ---------------------------------------------------------------------
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// 在 XMP 字节流里找 `key="<数字>"` 属性并解析成 f64。
fn xmp_attr_f64(xmp: &[u8], key: &str) -> Option<f64> {
    let needle = format!("{}=\"", key);
    let pos = find_subslice(xmp, needle.as_bytes())?;
    let start = pos + needle.len();
    let end = start + find_subslice(&xmp[start..], b"\"")?;
    std::str::from_utf8(&xmp[start..end]).ok()?.trim().parse::<f64>().ok()
}

struct XmpAttitude {
    yaw: f64,
    pitch: f64,
    roll: f64,
    yaw_sigma: f64,
    pitch_sigma: f64,
    roll_sigma: f64,
}

/// 从图片 XMP 读相机姿态角（度）与每轴 IMU 精度（度）。无 XMP/无标签时返回 None。
/// senseFly/Pix4D 的 XMP 形如 `Camera:Yaw="96.03" Camera:Pitch="..." Camera:Roll="..."`，
/// 精度为 `Camera:IMUYawAccuracy` / `IMUPitchAccuracy` / `IMURollAccuracy`。
fn read_xmp_attitude(data: &[u8]) -> Option<XmpAttitude> {
    let marker = b"http://ns.adobe.com/xap/1.0/\x00";
    let i = find_subslice(data, marker)?;
    let end = (i + 65536).min(data.len());
    let xmp = &data[i..end];
    let yaw = xmp_attr_f64(xmp, "Camera:Yaw")?;
    let pitch = xmp_attr_f64(xmp, "Camera:Pitch")?;
    let roll = xmp_attr_f64(xmp, "Camera:Roll")?;
    let yaw_sigma = xmp_attr_f64(xmp, "Camera:IMUYawAccuracy").unwrap_or(10.0);
    let pitch_sigma = xmp_attr_f64(xmp, "Camera:IMUPitchAccuracy").unwrap_or(5.0);
    let roll_sigma = xmp_attr_f64(xmp, "Camera:IMURollAccuracy").unwrap_or(5.0);
    Some(XmpAttitude {
        yaw,
        pitch,
        roll,
        yaw_sigma,
        pitch_sigma,
        roll_sigma,
    })
}

/// senseFly/Pix4D `Camera:Yaw/Pitch/Roll`（度）→ 世界(ENU: x=东,y=北,z=上)→相机 旋转矩阵。
/// 约定：yaw 从北顺时针（东=90°）；pitch/roll 为绕机体横/纵轴的小倾角。基线（全 0）正射向下
/// R = diag(1,-1,-1)。组合：R = diag(1,-1,-1) · Rz(yaw) · Ry(pitch) · Rx(roll)。
///
/// 注意：Pix4D 的 yaw/pitch/roll → 旋转有厂商轴序/符号差异；本函数取最常见约定，配合
/// `ATT_PRIOR_MAX_INIT_RESIDUAL_DEG` 自检（残差过大自动跳过）使用，跑一次即可从日志判断对错。
fn yaw_pitch_roll_to_r(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> Matrix3<f64> {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let (sr, cr) = roll_deg.to_radians().sin_cos();
    let rz = Matrix3::new(cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0);
    let ry = Matrix3::new(cp, 0.0, sp, 0.0, 1.0, 0.0, -sp, 0.0, cp);
    let rx = Matrix3::new(1.0, 0.0, 0.0, 0.0, cr, -sr, 0.0, sr, cr);
    let base = Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    base * rz * ry * rx
}

/// 姿态先验数据：每张图的 XMP 姿态 → 世界(ENU)→相机旋转目标 + 每轴 σ（弧度，世界帧）。
struct AttitudeData {
    r: Vec<Option<Matrix3<f64>>>,
    sigma: Vec<Option<Vector3<f64>>>,
    count: usize,
}

/// 从所有图片 XMP 读 yaw/pitch/roll，转成 ENU 世界系的旋转目标。无姿态的图为 None。
fn build_attitude(paths: &[String]) -> AttitudeData {
    let n = paths.len();
    let mut r = vec![None; n];
    let mut sigma = vec![None; n];
    let mut count = 0usize;
    for (i, p) in paths.iter().enumerate() {
        if let Ok(data) = fs::read(p) {
            if let Some(a) = read_xmp_attitude(&data) {
                r[i] = Some(yaw_pitch_roll_to_r(a.yaw, a.pitch, a.roll));
                // 世界帧 σ（弧度）：近正射下 yaw≈绕世界 z（上）轴，pitch/roll≈绕水平轴。
                sigma[i] = Some(Vector3::new(
                    a.pitch_sigma.to_radians(),
                    a.roll_sigma.to_radians(),
                    a.yaw_sigma.to_radians(),
                ));
                count += 1;
            }
        }
    }
    AttitudeData { r, sigma, count }
}

fn img_file_stem(path: &str) -> String {
    std::path::Path::new(path)
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or("?")
        .to_owned()
}

// ---------------------------------------------------------------------
//  SO(3) utilities
// ---------------------------------------------------------------------
fn skew_symmetric(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

fn so3_exp(omega: &Vector3<f64>) -> Matrix3<f64> {
    let theta = omega.norm();
    if theta < 1e-12 {
        return Matrix3::identity() + skew_symmetric(omega);
    }
    let a = omega / theta;
    let ax = skew_symmetric(&a);
    Matrix3::identity() + theta.sin() * ax + (1.0 - theta.cos()) * (ax * ax)
}

fn so3_log(r: &Matrix3<f64>) -> Vector3<f64> {
    let theta = ((r.trace() - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
    if theta.abs() < 1e-8 {
        return Vector3::new(
            (r[(2, 1)] - r[(1, 2)]) * 0.5,
            (r[(0, 2)] - r[(2, 0)]) * 0.5,
            (r[(1, 0)] - r[(0, 1)]) * 0.5,
        );
    }
    let c = theta / (2.0 * theta.sin());
    Vector3::new(
        c * (r[(2, 1)] - r[(1, 2)]),
        c * (r[(0, 2)] - r[(2, 0)]),
        c * (r[(1, 0)] - r[(0, 1)]),
    )
}

pub(crate) fn camera_center(r: &Matrix3<f64>, t: &Vector3<f64>) -> Vector3<f64> {
    r.transpose() * (-t)
}

// ---------------------------------------------------------------------
//  Projection
// ---------------------------------------------------------------------
#[inline]
fn project_point(
    r: &Matrix3<f64>,
    t: &Vector3<f64>,
    pt: &Vector3<f64>,
    f: f64,
    cx: f64,
    cy: f64,
) -> Option<(f64, f64, f64)> {
    let xc = r * pt + t;
    if xc.z <= 1e-8 {
        return None;
    }
    Some((f * xc.x / xc.z + cx, f * xc.y / xc.z + cy, xc.z))
}

fn proj_matrix(r: &Matrix3<f64>, t: &Vector3<f64>, k: &Matrix3<f64>) -> Matrix3x4<f64> {
    let mut p = Matrix3x4::zeros();
    for c in 0..3 {
        p.column_mut(c).copy_from(&r.column(c));
    }
    p.column_mut(3).copy_from(t);
    k * p
}

// ---------------------------------------------------------------------
//  Normalization + DLT solvers
// ---------------------------------------------------------------------
fn normalize_points(points: &[Vector3<f64>]) -> (Vec<Vector3<f64>>, Matrix3<f64>) {
    let n = points.len() as f64;
    let cx: f64 = points.iter().map(|p| p.x).sum::<f64>() / n;
    let cy: f64 = points.iter().map(|p| p.y).sum::<f64>() / n;
    let mean_dist: f64 = points
        .iter()
        .map(|p| ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt())
        .sum::<f64>()
        / n;
    let s = if mean_dist > 1e-10 {
        (2.0_f64).sqrt() / mean_dist
    } else {
        1.0
    };
    let t = Matrix3::new(s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0);
    let normalized: Vec<Vector3<f64>> = points
        .iter()
        .map(|p| Vector3::new(s * p.x - s * cx, s * p.y - s * cy, 1.0))
        .collect();
    (normalized, t)
}

fn compute_fundamental_8point(pts1: &[Vector3<f64>], pts2: &[Vector3<f64>]) -> Matrix3<f64> {
    let n = pts1.len();
    let (norms1, t1) = normalize_points(pts1);
    let (norms2, t2) = normalize_points(pts2);

    let mut a = na::DMatrix::<f64>::zeros(n, 9);
    for i in 0..n {
        let x1 = norms1[i].x;
        let y1 = norms1[i].y;
        let x2 = norms2[i].x;
        let y2 = norms2[i].y;
        a[(i, 0)] = x2 * x1;
        a[(i, 1)] = x2 * y1;
        a[(i, 2)] = x2;
        a[(i, 3)] = y2 * x1;
        a[(i, 4)] = y2 * y1;
        a[(i, 5)] = y2;
        a[(i, 6)] = x1;
        a[(i, 7)] = y1;
        a[(i, 8)] = 1.0;
    }
    let svd = SVD::new(a, true, true);
    let v_t = svd.v_t.unwrap();
    let f_vec = v_t.row(v_t.nrows() - 1);

    let mut f_norm = Matrix3::new(
        f_vec[0], f_vec[1], f_vec[2], f_vec[3], f_vec[4], f_vec[5], f_vec[6], f_vec[7], f_vec[8],
    );

    let svd_f = SVD::new(f_norm, true, true);
    let mut s = svd_f.singular_values;
    s[2] = 0.0;
    let s_mat = Matrix3::from_diagonal(&Vector3::new(s[0], s[1], s[2]));
    f_norm = svd_f.u.unwrap() * s_mat * svd_f.v_t.unwrap();

    t2.transpose() * f_norm * t1
}

fn compute_homography_4point(pts1: &[Vector3<f64>], pts2: &[Vector3<f64>]) -> Matrix3<f64> {
    let n = pts1.len();
    let (norms1, t1) = normalize_points(pts1);
    let (norms2, t2) = normalize_points(pts2);

    let mut a = na::DMatrix::<f64>::zeros(2 * n, 9);
    for i in 0..n {
        let x1 = norms1[i].x;
        let y1 = norms1[i].y;
        let x2 = norms2[i].x;
        let y2 = norms2[i].y;
        a[(2 * i, 0)] = -x1;
        a[(2 * i, 1)] = -y1;
        a[(2 * i, 2)] = -1.0;
        a[(2 * i, 6)] = x2 * x1;
        a[(2 * i, 7)] = x2 * y1;
        a[(2 * i, 8)] = x2;
        a[(2 * i + 1, 3)] = -x1;
        a[(2 * i + 1, 4)] = -y1;
        a[(2 * i + 1, 5)] = -1.0;
        a[(2 * i + 1, 6)] = y2 * x1;
        a[(2 * i + 1, 7)] = y2 * y1;
        a[(2 * i + 1, 8)] = y2;
    }
    let svd = SVD::new(a, true, true);
    let v_t = svd.v_t.unwrap();
    let h_vec = v_t.row(v_t.nrows() - 1);
    let h_norm = Matrix3::new(
        h_vec[0], h_vec[1], h_vec[2], h_vec[3], h_vec[4], h_vec[5], h_vec[6], h_vec[7], h_vec[8],
    );
    let h_unnorm = t2.try_inverse().unwrap() * h_norm * t1;
    h_unnorm / h_unnorm[(2, 2)]
}

fn sampson_distance(f: &Matrix3<f64>, p1: &Vector3<f64>, p2: &Vector3<f64>) -> f64 {
    let fp1 = f * p1;
    let ftp2 = f.transpose() * p2;
    let numerator = (p2.dot(&fp1)).powi(2);
    let denominator = fp1.x.powi(2) + fp1.y.powi(2) + ftp2.x.powi(2) + ftp2.y.powi(2);
    if denominator < 1e-12 {
        return 1e9;
    }
    numerator / denominator
}

// ---------------------------------------------------------------------
//  MAGSAC-style σ-consensus (marginalize noise σ, no hard inlier threshold)
// ---------------------------------------------------------------------

/// Error function erf(x) = (2/√π) ∫₀ˣ e^(−t²) dt,
/// approximated by Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7).
///
/// Formula:
///
///     erf(x) ≈ 1 − (a₁t + a₂t² + a₃t³ + a₄t⁴ + a₅t⁵) · e^(−x²)
///     t      = 1 / (1 + p·x)
///
/// Coefficients (A&S 7.1.26):
///
///     p  = 0.3275911
///     a₁ =  0.254829592
///     a₂ = −0.284496736
///     a₃ =  1.421413741
///     a₄ = −1.453152027
///     a₅ =  1.061405429
///
/// The polynomial is evaluated with Horner's method
/// (poly = a₅; poly = poly·t + a₄; ... ; poly = poly·t + a₁).
///
/// # Parameters
/// - `x`: input value; sign is handled separately since erf is odd.
///
/// # Returns
/// - `erf(x)` in `[-1, 1]`.
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let mut poly: f64 = 1.061405429;
    poly = poly.mul_add(t, -1.453152027);
    poly = poly.mul_add(t, 1.421413741);
    poly = poly.mul_add(t, -0.284496736);
    poly = poly.mul_add(t, 0.254829592);
    sign * (1.0 - t * poly * (-x * x).exp())
}

/// MAGSAC-style σ-consensus scoring.
///
/// For each point the residual is the squared Sampson distance `r²`
/// (in px² or normalized-coordinate²). Assuming inlier residuals follow a
/// Gaussian with noise standard deviation σ, the inlier likelihood is
/// `exp(-r²/(2σ²))`. Marginalizing σ over a uniform prior on
/// `[σ_min, σ_max]` gives:
///
///   q̄ = (1/Δσ) ∫_{σ_min}^{σ_max} exp(-r²/(2σ²)) dσ
///
/// Closed form (let a = r²/2, √a = a.sqrt()):
///
///   ∫ exp(-a/σ²) dσ = σ·exp(-a/σ²) + √(π·a)·erf(√a/σ)
///
/// Note: this uses erf, not erfc. Using erfc would flip the sign of the
/// √(πa) term and systematically overestimate the integral.
///
/// Returns `(mean_score, per_point_soft_weights)`.
/// Higher score is better; there is no hard inlier threshold — the weights
/// are used directly by IRLS.
///
/// # Parameters
/// - `resid2`: squared residuals `r²` of all points;
/// - `sigma_min`: lower bound of the σ prior interval;
/// - `sigma_max`: upper bound of the σ prior interval.
///
/// # Returns
/// - `f64`: mean consensus score over all points, in `[0, 1]`;
/// - `Vec<f64>`: per-point soft inlier weights in `[0, 1]`, one per input
///   residual. Returns `(0.0, zeros)` if the σ interval is empty or the
///   input is empty.
fn sigma_consensus(resid2: &[f64], sigma_min: f64, sigma_max: f64) -> (f64, Vec<f64>) {
    let n = resid2.len();
    let dsigma = sigma_max - sigma_min;
    if dsigma <= 0.0 || n == 0 {
        return (0.0, vec![0.0; n]);
    }
    let inv = 1.0 / dsigma;
    let sqrt_pi = std::f64::consts::PI.sqrt();
    let mut total = 0.0;
    let mut weights = Vec::with_capacity(n);
    for &r2 in resid2 {
        let a = (0.5 * r2).max(0.0);
        let sa = a.sqrt(); // √a
        let sqa = sa * sqrt_pi; // √(π·a)
        let tmax = sa / sigma_max;
        let tmin = sa / sigma_min;
        let fmax = sigma_max * (-tmax * tmax).exp() + sqa * erf(tmax);
        let fmin = sigma_min * (-tmin * tmin).exp() + sqa * erf(tmin);
        let q = ((fmax - fmin) * inv).clamp(0.0, 1.0);
        total += q;
        weights.push(q);
    }
    (total / n as f64, weights)
}

/// Weighted 8-point fundamental matrix estimation.
///
/// Each row of the design matrix is scaled by `sqrt(weight)` (weighted least
/// squares), and everything else follows the standard 8-point algorithm:
/// point normalization (Hartley) + rank-2 enforcement on the result.
///
/// # Parameters
/// - `pts1`: homogeneous 3D points (x, y, 1) in image 1; length n;
/// - `pts2`: homogeneous 3D points (x, y, 1) in image 2; length n;
/// - `weights`: per-correspondence weights (e.g. σ-consensus soft inlier
///   weights); `weights[i]` corresponds to `(pts1[i], pts2[i])`. Missing
///   entries default to 1.0, and negative values are clamped to 0.0.
///   The row is scaled by `sqrt(weight)`, so the effective squared weight
///   is `weight` itself.
///
/// # Returns
/// - A 3×3 fundamental matrix `F` mapping image-1 points to image-2 epipolar
///   lines, i.e. `x2ᵀ F x1 = 0` for corresponding points. The matrix is
///   denormalized back to pixel coordinates, and its two non-zero singular
///   values are enforced to make it rank-2.
///
/// # Notes
/// - Requires `pts1.len() == pts2.len()` and `n >= 8` for a well-defined
///   solution; degenerate configurations (e.g. all points collinear) yield an
///   arbitrary F and should be filtered by the caller.
fn compute_fundamental_weighted(
    pts1: &[Vector3<f64>],
    pts2: &[Vector3<f64>],
    weights: &[f64],
) -> Matrix3<f64> {
    let n = pts1.len();
    let (norms1, t1) = normalize_points(pts1);
    let (norms2, t2) = normalize_points(pts2);

    let mut a = na::DMatrix::<f64>::zeros(n, 9);
    for i in 0..n {
        let w = weights.get(i).copied().unwrap_or(1.0).max(0.0).sqrt();
        let x1 = norms1[i].x;
        let y1 = norms1[i].y;
        let x2 = norms2[i].x;
        let y2 = norms2[i].y;
        a[(i, 0)] = w * x2 * x1;
        a[(i, 1)] = w * x2 * y1;
        a[(i, 2)] = w * x2;
        a[(i, 3)] = w * y2 * x1;
        a[(i, 4)] = w * y2 * y1;
        a[(i, 5)] = w * y2;
        a[(i, 6)] = w * x1;
        a[(i, 7)] = w * y1;
        a[(i, 8)] = w;
    }
    let svd = SVD::new(a, true, true);
    let v_t = svd.v_t.unwrap();
    let f_vec = v_t.row(v_t.nrows() - 1);

    let mut f_norm = Matrix3::new(
        f_vec[0], f_vec[1], f_vec[2], f_vec[3], f_vec[4], f_vec[5], f_vec[6], f_vec[7], f_vec[8],
    );

    let svd_f = SVD::new(f_norm, true, true);
    let mut s = svd_f.singular_values;
    s[2] = 0.0;
    let s_mat = Matrix3::from_diagonal(&Vector3::new(s[0], s[1], s[2]));
    f_norm = svd_f.u.unwrap() * s_mat * svd_f.v_t.unwrap();

    t2.transpose() * f_norm * t1
}

/// Standard RANSAC adaptive iteration count.
///
/// Given an inlier ratio `inlier_ratio`, a minimal sample size `sample_size`,
/// and a desired confidence `confidence`, the number of random samples needed
/// to guarantee, with that confidence, drawing at least one all-inlier sample
/// is:
///
///   N = ln(1 - confidence) / ln(1 - inlier_ratio^sample_size)
///
/// Edge cases return `usize::MAX`, which the caller is expected to cap with
/// `min(max_iterations)`.
///
/// # Parameters
/// - `inlier_ratio`: estimated fraction of inliers, in `[0, 1]`;
/// - `sample_size`: number of points in a minimal sample (e.g. 8 for the
///   8-point fundamental matrix);
/// - `confidence`: desired probability of drawing at least one all-inlier
///   sample, in `(0, 1)`, e.g. `0.99`.
///
/// # Returns
/// - Number of iterations `N` (at least 1);
/// - `usize::MAX` when the input yields a non-finite or unbounded result:
///   `inlier_ratio <= 0`, `inlier_ratio^sample_size >= 1`, or a degenerate
///   denominator. Callers must clamp this with `min(max_iterations)`.
fn iterations_needed(inlier_ratio: f64, sample_size: usize, confidence: f64) -> usize {
    if inlier_ratio <= 0.0 {
        return usize::MAX;
    }
    if inlier_ratio >= 1.0 {
        return 1;
    }
    let w_s = inlier_ratio.powi(sample_size as i32);
    if w_s >= 1.0 {
        return 1;
    }
    let denom = (1.0 - w_s).ln();
    if denom >= 0.0 {
        return usize::MAX;
    }
    let n = ((1.0 - confidence).ln() / denom).ceil();
    if n.is_finite() && n >= 1.0 {
        n as usize
    } else {
        usize::MAX
    }
}

/// Robustly estimates the fundamental matrix between two images using
/// RANSAC with MAGSAC-style σ-consensus scoring and IRLS refinement.
/// 
/// # Parameters
/// - `pts1`: homogeneous 3D points `(x, y, 1)` in image 1; length n;
/// - `pts2`: homogeneous 3D points `(x, y, 1)` in image 2; length n;
///   must have `pts1.len() == pts2.len()`;
/// - `max_iterations`: hard upper bound on the number of RANSAC iterations;
/// - `sigma_max_px`: upper bound of the σ prior interval, in pixels.
///   The lower bound is the constant `MAGSAC_SIGMA_MIN_PX`.
///
/// # Returns
/// - `Matrix3<f64>`: the refined fundamental matrix satisfying
///   `x2ᵀ F x1 ≈ 0` for inliers; `Matrix3::zeros()` if `n < 8` or no
///   positive-scoring model was found;
/// - `Vec<usize>`: indices of inlier correspondences in `0..n`, selected
///   by final soft weight `> MAGSAC_INLIER_WEIGHT`. Empty on the
///   degenerate paths above.
pub(crate) fn ransac_fundamental(
    pts1: &[Vector3<f64>],
    pts2: &[Vector3<f64>],
    max_iterations: usize,
    sigma_max_px: f64,
) -> (Matrix3<f64>, Vec<usize>) {
    let n = pts1.len();
    if n < 8 {
        return (Matrix3::zeros(), Vec::new());
    }
    let mut rng = StdRng::seed_from_u64(RANSAC_SEED);
    let mut best_score = 0.0f64;
    let mut best_f = Matrix3::zeros();
    let mut indices: Vec<usize> = (0..n).collect();

    // RANSAC 采样 + σ-consensus 评分（边缘化噪声 σ，无硬 inlier 阈值）+ 自适应终止。
    // 完整 MAGSAC++ 的渐进采样这里没有，但「按当前最优内点率动态缩迭代数」是标准 RANSAC
    // 的核心加速：好模型（高内点率）十几步就停，坏模型才逼近 max_iterations 上限。
    // RNG 固定种子 + 数据确定 → 自适应路径确定，跨机逐位一致不变。
    let mut adaptive_max = max_iterations;
    let mut iter = 0usize;
    while iter < adaptive_max {
        indices.shuffle(&mut rng);
        let sample = &indices[..8];
        let s1: Vec<Vector3<f64>> = sample.iter().map(|&i| pts1[i]).collect();
        let s2: Vec<Vector3<f64>> = sample.iter().map(|&i| pts2[i]).collect();
        let f = compute_fundamental_8point(&s1, &s2);
        let resid2: Vec<f64> = (0..n)
            .map(|i| sampson_distance(&f, &pts1[i], &pts2[i]))
            .collect();
        let (score, weights) = sigma_consensus(&resid2, MAGSAC_SIGMA_MIN_PX, sigma_max_px);
        if score > best_score {
            best_score = score;
            best_f = f;
            // 硬内点率（与最终 inlier 提取同阈值）驱动自适应迭代数。
            let n_inlier = weights.iter().filter(|&&w| w > MAGSAC_INLIER_WEIGHT).count();
            let ratio = n_inlier as f64 / n as f64;
            adaptive_max = iterations_needed(ratio, 8, RANSAC_CONFIDENCE).min(max_iterations);
        }
        iter += 1;
    }

    if best_score <= 0.0 {
        return (Matrix3::zeros(), Vec::new());
    }

    // IRLS 精修：软权重 = σ-consensus 边缘内点似然，无硬 inlier 边界
    let mut f = best_f;
    let mut weights = {
        let resid2: Vec<f64> = (0..n)
            .map(|i| sampson_distance(&f, &pts1[i], &pts2[i]))
            .collect();
        sigma_consensus(&resid2, MAGSAC_SIGMA_MIN_PX, sigma_max_px).1
    };
    for _ in 0..MAGSAC_IRLS_ITERATIONS {
        f = compute_fundamental_weighted(pts1, pts2, &weights);
        let resid2: Vec<f64> = (0..n)
            .map(|i| sampson_distance(&f, &pts1[i], &pts2[i]))
            .collect();
        weights = sigma_consensus(&resid2, MAGSAC_SIGMA_MIN_PX, sigma_max_px).1;
    }

    let inliers: Vec<usize> = (0..n)
        .filter(|&i| weights[i] > MAGSAC_INLIER_WEIGHT)
        .collect();

    (f, inliers)
}

// 两视图初始化已改为直接五点本质矩阵，单应估计当前无调用方；保留以备后续 F/H 验证用。
#[allow(dead_code)]
fn ransac_homography(
    pts1: &[Vector3<f64>],
    pts2: &[Vector3<f64>],
    max_iterations: usize,
    threshold: f64,
) -> Option<(Matrix3<f64>, Vec<usize>)> {
    let n = pts1.len();
    if n < 4 {
        return None;
    }
    let mut rng = StdRng::seed_from_u64(RANSAC_SEED);
    let mut best_h = Matrix3::zeros();
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut indices: Vec<usize> = (0..n).collect();

    for _ in 0..max_iterations {
        indices.shuffle(&mut rng);
        let sample = &indices[..4];
        let s1: Vec<Vector3<f64>> = sample.iter().map(|&i| pts1[i]).collect();
        let s2: Vec<Vector3<f64>> = sample.iter().map(|&i| pts2[i]).collect();
        let h = compute_homography_4point(&s1, &s2);
        let inliers: Vec<usize> = (0..n)
            .filter(|&i| {
                let p2p = h * pts1[i];
                let w = p2p.z;
                if w.abs() < 1e-12 {
                    return false;
                }
                let dx = p2p.x / w - pts2[i].x;
                let dy = p2p.y / w - pts2[i].y;
                dx * dx + dy * dy < threshold
            })
            .collect();
        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_h = h;
        }
    }

    if best_inliers.len() >= 4 {
        let i1: Vec<Vector3<f64>> = best_inliers.iter().map(|&i| pts1[i]).collect();
        let i2: Vec<Vector3<f64>> = best_inliers.iter().map(|&i| pts2[i]).collect();
        best_h = compute_homography_4point(&i1, &i2);
        best_inliers = (0..n)
            .filter(|&i| {
                let p2p = best_h * pts1[i];
                let w = p2p.z;
                if w.abs() < 1e-12 {
                    return false;
                }
                let dx = p2p.x / w - pts2[i].x;
                let dy = p2p.y / w - pts2[i].y;
                dx * dx + dy * dy < threshold
            })
            .collect();
    }

    Some((best_h, best_inliers))
}

fn essential_from_fundamental(f: &Matrix3<f64>, k: &CameraIntrinsics) -> Matrix3<f64> {
    let e = k.k.transpose() * f * k.k;
    let svd = SVD::new(e, true, true);
    let s = svd.singular_values;
    let avg = (s[0] + s[1]) / 2.0;
    let s_vec = Vector3::new(avg, avg, 0.0);
    svd.u.unwrap() * Matrix3::from_diagonal(&s_vec) * svd.v_t.unwrap()
}

fn decompose_essential(e: &Matrix3<f64>) -> (Matrix3<f64>, Matrix3<f64>, Vector3<f64>) {
    let svd = SVD::new(*e, true, true);
    let u = svd.u.unwrap();
    let v_t = svd.v_t.unwrap();
    let v = v_t.transpose();

    let w = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let mut r1 = u * w * v.transpose();
    let mut r2 = u * w.transpose() * v.transpose();
    if r1.determinant() < 0.0 {
        r1 = -r1;
        r2 = -r2;
    }
    let t = u.column(2).into_owned();
    (r1, r2, t)
}

// ---------------------------------------------------------------------
//  Calibrated five-point essential matrix (Nistér 2004 / Stewénius 2006)
// ---------------------------------------------------------------------
// 与 F→E（KᵀFK 后 SVD 投影）不同，五点法直接由 5 组「标定归一化」对应求解本质矩阵：
// 平面场景下 F 退化（F→E 会得到错误位姿），而五点 E 直接绕开 F、对平面场景同样良态，
// 解法：5 组 epipolar 约束给 9 元 E 的 5 个方程 → 4 维零空间，
// E = x·E1 + y·E2 + z·E3 + E4；再施加 det(E)=0 与 2·E·Eᵀ·E − tr(E·Eᵀ)·E = 0（共 10 个
// 三次方程），用 Stewénius 作用矩阵法化为 10×10 实特征问题，最多 10 个解。

// 三次多项式在 3 变量下 ≤3 次的 20 个单项式，固定顺序：
// [1, x, y, z, x², xy, xz, y², yz, z², x³, x²y, x²z, xy², xyz, xz², y³, y²z, yz², z³]
// 前 10 个（≤2 次）构成商环基 B；后 10 个（3 次）是消去后的「首项」。
const MONO_EXP: [[i32; 3]; 20] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [1, 1, 0],
    [1, 0, 1],
    [0, 2, 0],
    [0, 1, 1],
    [0, 0, 2],
    [3, 0, 0],
    [2, 1, 0],
    [2, 0, 1],
    [1, 2, 0],
    [1, 1, 1],
    [1, 0, 2],
    [0, 3, 0],
    [0, 2, 1],
    [0, 1, 2],
    [0, 0, 3],
];

type Poly3 = [f64; 20];

fn poly3_add(a: &Poly3, b: &Poly3) -> Poly3 {
    let mut r = [0.0f64; 20];
    for i in 0..20 {
        r[i] = a[i] + b[i];
    }
    r
}

fn poly3_sub(a: &Poly3, b: &Poly3) -> Poly3 {
    let mut r = [0.0f64; 20];
    for i in 0..20 {
        r[i] = a[i] - b[i];
    }
    r
}

fn poly3_scale(a: &Poly3, s: f64) -> Poly3 {
    let mut r = [0.0f64; 20];
    for i in 0..20 {
        r[i] = a[i] * s;
    }
    r
}

/// 三次多项式乘法（截断到 ≤3 次）。a[i]·b[j] 的单项式次数和 >3 的项被丢弃。
fn poly3_mul(a: &Poly3, b: &Poly3) -> Poly3 {
    let mut r = [0.0f64; 20];
    for i in 0..20 {
        if a[i] == 0.0 {
            continue;
        }
        for j in 0..20 {
            if b[j] == 0.0 {
                continue;
            }
            let ax = MONO_EXP[i][0] + MONO_EXP[j][0];
            let ay = MONO_EXP[i][1] + MONO_EXP[j][1];
            let az = MONO_EXP[i][2] + MONO_EXP[j][2];
            if ax + ay + az > 3 {
                continue;
            }
            for k in 0..20 {
                if MONO_EXP[k][0] == ax && MONO_EXP[k][1] == ay && MONO_EXP[k][2] == az {
                    r[k] += a[i] * b[j];
                    break;
                }
            }
        }
    }
    r
}

/// 线性多项式 c + cx·x + cy·y + cz·z 的 Poly3 表示。
fn poly3_lin(c: f64, cx: f64, cy: f64, cz: f64) -> Poly3 {
    let mut r = [0.0f64; 20];
    r[0] = c;
    r[1] = cx;
    r[2] = cy;
    r[3] = cz;
    r
}

/// E 的 Sampson 距离（标定归一化坐标，x/z 齐次）。d² = (x'ᵀEx)² / (‖Ex‖₁₂² + ‖Eᵀx'‖₁₂²)。
fn sampson_essential(e: &Matrix3<f64>, x1: &Vector3<f64>, x2: &Vector3<f64>) -> f64 {
    let ex1 = e * x1;
    let etx2 = e.transpose() * x2;
    let num = x2.dot(&ex1);
    let denom = ex1.x * ex1.x + ex1.y * ex1.y + etx2.x * etx2.x + etx2.y * etx2.y;
    num * num / denom.max(1e-16)
}

/// 标定五点本质矩阵求解器：5 组归一化对应 → 至多 10 个 E。
fn five_point_essential(pts1n: &[Vector3<f64>], pts2n: &[Vector3<f64>]) -> Vec<Matrix3<f64>> {
    if pts1n.len() != 5 || pts2n.len() != 5 {
        return Vec::new();
    }

    // 1. 5×9 约束矩阵：每行对应 x'ᵀ E x = 0，E 按行主序展成 9 列。
    let mut q = na::DMatrix::<f64>::zeros(5, 9);
    for i in 0..5 {
        let (x1, y1) = (pts1n[i].x, pts1n[i].y);
        let (x2, y2) = (pts2n[i].x, pts2n[i].y);
        q[(i, 0)] = x2 * x1;
        q[(i, 1)] = x2 * y1;
        q[(i, 2)] = x2;
        q[(i, 3)] = y2 * x1;
        q[(i, 4)] = y2 * y1;
        q[(i, 5)] = y2;
        q[(i, 6)] = x1;
        q[(i, 7)] = y1;
        q[(i, 8)] = 1.0;
    }

    // 2. 零空间：q 的核（q·E = 0，5×9 且秩≤5 → 核维 4）为解空间基 E1..E4。
    //    nalgebra 的 SVD 是 economy 形式（v_t 只有 min(5,9)=5 行，不含核），故改求
    //    qᵀq（9×9 半正定对称）的对称特征分解：核 = 特征值最小的 4 个特征向量。
    let qsym = q.transpose() * q;
    let eig = qsym.symmetric_eigen();
    let mut null = [[0.0f64; 9]; 4];
    let mut order: Vec<usize> = (0..9).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[a].partial_cmp(&eig.eigenvalues[b]).unwrap());
    for (r, &i) in order.iter().take(4).enumerate() {
        for c in 0..9 {
            null[r][c] = eig.eigenvectors[(c, i)];
        }
    }
    let mut e1 = Matrix3::zeros();
    let mut e2 = Matrix3::zeros();
    let mut e3 = Matrix3::zeros();
    let mut e4 = Matrix3::zeros();
    for r in 0..3 {
        for c in 0..3 {
            let idx = r * 3 + c;
            e1[(r, c)] = null[0][idx];
            e2[(r, c)] = null[1][idx];
            e3[(r, c)] = null[2][idx];
            e4[(r, c)] = null[3][idx];
        }
    }

    // 3. E 的 9 个线性多项式（系数 = [E4, E1, E2, E3] 对应 [1, x, y, z]）。
    let mut lin = [[0.0f64; 20]; 9];
    for r in 0..3 {
        for c in 0..3 {
            lin[r * 3 + c] = poly3_lin(e4[(r, c)], e1[(r, c)], e2[(r, c)], e3[(r, c)]);
        }
    }

    // 4. det(E) = 0。
    let e00 = &lin[0];
    let e01 = &lin[1];
    let e02 = &lin[2];
    let e10 = &lin[3];
    let e11 = &lin[4];
    let e12 = &lin[5];
    let e20 = &lin[6];
    let e21 = &lin[7];
    let e22 = &lin[8];
    let t1 = poly3_sub(&poly3_mul(e11, e22), &poly3_mul(e12, e21));
    let t2 = poly3_sub(&poly3_mul(e10, e22), &poly3_mul(e12, e20));
    let t3 = poly3_sub(&poly3_mul(e10, e21), &poly3_mul(e11, e20));
    let det = poly3_add(
        &poly3_sub(&poly3_mul(e00, &t1), &poly3_mul(e01, &t2)),
        &poly3_mul(e02, &t3),
    );

    // 5. 迹约束 Q = 2·E·Eᵀ·E − tr(E·Eᵀ)·E = 0（9 个分量）。
    //    tr(E·Eᵀ) = Σ_{i,k} E[i][k]²
    let mut tr = [0.0f64; 20];
    for i in 0..3 {
        for k in 0..3 {
            let e = &lin[i * 3 + k];
            tr = poly3_add(&tr, &poly3_mul(e, e));
        }
    }
    //    (E·Eᵀ·E)[i][j] = Σ_l Σ_k E[i][k]·E[l][k]·E[l][j]
    let mut eee = [[0.0f64; 20]; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = [0.0f64; 20];
            for l in 0..3 {
                for k in 0..3 {
                    let aik = &lin[i * 3 + k];
                    let alk = &lin[l * 3 + k];
                    let alj = &lin[l * 3 + j];
                    acc = poly3_add(&acc, &poly3_mul(&poly3_mul(aik, alk), alj));
                }
            }
            eee[i * 3 + j] = acc;
        }
    }

    let mut eqs = [[0.0f64; 20]; 10];
    eqs[0] = det;
    for i in 0..3 {
        for j in 0..3 {
            let a = poly3_scale(&eee[i * 3 + j], 2.0);
            let b = poly3_mul(&tr, &lin[i * 3 + j]);
            eqs[1 + i * 3 + j] = poly3_sub(&a, &b);
        }
    }

    // 6. 10×20 系数矩阵 C；D3 = 3 次单项式列（10..20），D2 = ≤2 次单项式列（0..10）。
    //    D3·m3 + D2·m2 = 0 ⇒ m3 = −(D3⁻¹)·D2·m2。
    let mut c = na::DMatrix::<f64>::zeros(10, 20);
    for r in 0..10 {
        for col in 0..20 {
            c[(r, col)] = eqs[r][col];
        }
    }
    let d3: na::DMatrix<f64> = c.view((0, 10), (10, 10)).into_owned();
    let d2: na::DMatrix<f64> = c.view((0, 0), (10, 10)).into_owned();
    let x = match d3.lu().solve(&(-d2)) {
        Some(x) => x,
        None => return Vec::new(),
    };

    // 7. 作用矩阵 M_z（B 上乘 z）。z·b ∈ B 时直接置 1；z·b 是 3 次单项式时代入 m3 表达式。
    let mut mz = na::DMatrix::<f64>::zeros(10, 10);
    mz[(0, 3)] = 1.0; // z·1 = z
    mz[(1, 6)] = 1.0; // z·x = xz
    mz[(2, 8)] = 1.0; // z·y = yz
    mz[(3, 9)] = 1.0; // z·z = z²
    // z·x² = x²z(3次#2)、z·xy = xyz(#4)、z·xz = xz²(#5)、z·y² = y²z(#7)、z·yz = yz²(#8)、z·z² = z³(#9)
    let rows = [(4usize, 2usize), (5, 4), (6, 5), (7, 7), (8, 8), (9, 9)];
    for (bi, rr) in rows {
        for j in 0..10 {
            mz[(bi, j)] = x[(rr, j)];
        }
    }

    // 8. 实 Schur 分解取实特征值；对每个实特征值 λ 用 SVD 求 (M_z − λI) 的零空间，
    //    即对应特征向量（最小奇异值的右奇异向量）。特征向量给出各基单项式在解处的值，
    //    x=v[1]/v[0], y=v[2]/v[0], z=v[3]/v[0]。
    let schur = na::linalg::Schur::new(mz.clone());
    let evals = schur.complex_eigenvalues();
    let mut sols = Vec::new();
    for i in 0..10 {
        let lam = evals[i];
        if lam.im.abs() > 1e-6 {
            continue;
        }
        let mut shifted = mz.clone();
        for k in 0..10 {
            shifted[(k, k)] -= lam.re;
        }
        let svd = SVD::new(shifted, false, true);
        let v_t = svd.v_t.unwrap();
        // 右奇异向量按奇异值降序排列，最后一行对应最小奇异值 → 近似零空间
        let v0 = v_t[(9, 0)];
        if v0.abs() < 1e-10 {
            continue;
        }
        let xx = v_t[(9, 1)] / v0;
        let yy = v_t[(9, 2)] / v0;
        let zz = v_t[(9, 3)] / v0;
        let e = e1 * xx + e2 * yy + e3 * zz + e4;
        if e.iter().all(|v| v.is_finite()) {
            sols.push(e);
        }
    }
    sols
}

/// 加权本质矩阵精修：最小化 Σ w·(x'ᵀE x)²（归一化坐标），再投影到本质矩阵流形
/// （两个奇异值相等、第三个为 0）。软权重来自 σ-consensus，无硬 inlier 边界。
fn refine_essential_weighted(
    pts1n: &[Vector3<f64>],
    pts2n: &[Vector3<f64>],
    weights: &[f64],
) -> Matrix3<f64> {
    let n = pts1n.len();
    let mut a = na::DMatrix::<f64>::zeros(n, 9);
    for i in 0..n {
        let w = weights.get(i).copied().unwrap_or(1.0).max(0.0).sqrt();
        let x1 = pts1n[i].x;
        let y1 = pts1n[i].y;
        let x2 = pts2n[i].x;
        let y2 = pts2n[i].y;
        a[(i, 0)] = w * x2 * x1;
        a[(i, 1)] = w * x2 * y1;
        a[(i, 2)] = w * x2;
        a[(i, 3)] = w * y2 * x1;
        a[(i, 4)] = w * y2 * y1;
        a[(i, 5)] = w * y2;
        a[(i, 6)] = w * x1;
        a[(i, 7)] = w * y1;
        a[(i, 8)] = w;
    }
    let svd = SVD::new(a, true, true);
    let v_t = svd.v_t.unwrap();
    let e_vec = v_t.row(v_t.nrows() - 1);
    let e = Matrix3::new(
        e_vec[0], e_vec[1], e_vec[2], e_vec[3], e_vec[4], e_vec[5], e_vec[6], e_vec[7], e_vec[8],
    );
    let svd_e = SVD::new(e, true, true);
    let s = svd_e.singular_values;
    let avg = (s[0] + s[1]) * 0.5;
    let s_vec = Vector3::new(avg, avg, 0.0);
    svd_e.u.unwrap() * Matrix3::from_diagonal(&s_vec) * svd_e.v_t.unwrap()
}

/// 标定五点本质矩阵的 RANSAC + σ-consensus + IRLS。
/// 返回 (最佳 E, 内点下标)。`sigma_max_px` 为噪声 σ 的宽松上界（像素），
/// 内部按焦距换算到归一化坐标；不再用硬 inlier 阈值。
fn robust_five_point_essential(
    pts1: &[Vector3<f64>],
    pts2: &[Vector3<f64>],
    k: &Matrix3<f64>,
    max_iterations: usize,
    sigma_max_px: f64,
) -> (Matrix3<f64>, Vec<usize>) {
    let n = pts1.len();
    if n < 5 {
        return (Matrix3::zeros(), Vec::new());
    }
    let k_inv = match k.try_inverse() {
        Some(m) => m,
        None => return (Matrix3::zeros(), Vec::new()),
    };
    let p1n: Vec<Vector3<f64>> = pts1.iter().map(|p| k_inv * p).collect();
    let p2n: Vec<Vector3<f64>> = pts2.iter().map(|p| k_inv * p).collect();
    let f = k[(0, 0)];
    let sigma_max_norm = sigma_max_px / f;
    let sigma_min_norm = MAGSAC_SIGMA_MIN_PX / f;

    let mut rng = StdRng::seed_from_u64(RANSAC_SEED);
    let mut best_score = 0.0f64;
    let mut best_e = Matrix3::zeros();
    let mut indices: Vec<usize> = (0..n).collect();

    // 自适应迭代数：按当前最佳内点比例估计「5 点采样到全内点」的概率，达到 99.9%
    // 置信即停。固定 2000 次只在高离群比时才必要；高质量 seed（内点比 ≥0.4）可少
    // 1~2 个数量级——COLMAP/OpenCV 同款策略，显著缩短「所有 seed 都失败、逐个试完」。
    let mut required = max_iterations;
    let log_eps = (1.0f64 - 0.999).ln(); // ln(0.001) ≈ -6.908
    for iter in 0..max_iterations {
        indices.shuffle(&mut rng);
        let s: Vec<usize> = indices[..5].to_vec();
        let s1: Vec<Vector3<f64>> = s.iter().map(|&i| p1n[i]).collect();
        let s2: Vec<Vector3<f64>> = s.iter().map(|&i| p2n[i]).collect();
        for e in five_point_essential(&s1, &s2) {
            let resid2: Vec<f64> = (0..n)
                .map(|i| sampson_essential(&e, &p1n[i], &p2n[i]))
                .collect();
            let (score, _) = sigma_consensus(&resid2, sigma_min_norm, sigma_max_norm);
            if score > best_score {
                best_score = score;
                best_e = e;
                // score ≈ 内点比例（内点 q≈0.9~1，离群点 q≈0），略低估 → 更保守（更多迭代）。
                let ratio = score.clamp(1e-4, 0.999);
                let denom = (1.0 - ratio.powi(5)).max(1e-12);
                required = ((log_eps / denom.ln()).ceil() as usize).min(max_iterations);
            }
        }
        if iter + 1 >= required {
            break;
        }
    }

    if best_score <= 0.0 {
        return (Matrix3::zeros(), Vec::new());
    }

    // IRLS 精修（加权代数拟合 + 本质流形投影）
    let mut e = best_e;
    let mut weights = {
        let resid2: Vec<f64> = (0..n)
            .map(|i| sampson_essential(&e, &p1n[i], &p2n[i]))
            .collect();
        sigma_consensus(&resid2, sigma_min_norm, sigma_max_norm).1
    };
    for _ in 0..MAGSAC_IRLS_ITERATIONS {
        e = refine_essential_weighted(&p1n, &p2n, &weights);
        let resid2: Vec<f64> = (0..n)
            .map(|i| sampson_essential(&e, &p1n[i], &p2n[i]))
            .collect();
        weights = sigma_consensus(&resid2, sigma_min_norm, sigma_max_norm).1;
    }

    let inliers: Vec<usize> = (0..n)
        .filter(|&i| weights[i] > MAGSAC_INLIER_WEIGHT)
        .collect();

    (e, inliers)
}

fn triangulate_dlt_multi(projs: &[Matrix3x4<f64>], pts: &[Vector3<f64>]) -> Option<Vector3<f64>> {
    let n = pts.len();
    if n < 2 {
        return None;
    }
    let mut a = na::DMatrix::<f64>::zeros(2 * n, 4);
    for i in 0..n {
        let p = &projs[i];
        let x = pts[i].x;
        let y = pts[i].y;
        a[(2 * i, 0)] = x * p[(2, 0)] - p[(0, 0)];
        a[(2 * i, 1)] = x * p[(2, 1)] - p[(0, 1)];
        a[(2 * i, 2)] = x * p[(2, 2)] - p[(0, 2)];
        a[(2 * i, 3)] = x * p[(2, 3)] - p[(0, 3)];
        a[(2 * i + 1, 0)] = y * p[(2, 0)] - p[(1, 0)];
        a[(2 * i + 1, 1)] = y * p[(2, 1)] - p[(1, 1)];
        a[(2 * i + 1, 2)] = y * p[(2, 2)] - p[(1, 2)];
        a[(2 * i + 1, 3)] = y * p[(2, 3)] - p[(1, 3)];
    }
    // 只需要最小奇异向量（v_t 最后一行），U 完全用不到。compute_u=true 会在 complete_tracks
    // 每轮对每个点做一次 2n×4 的满 SVD 时额外累加一个 (2n)×(2n) 的 U，纯浪费；关掉它
    // 只算 V（数值上 V 与奇异值不受影响），零语义改变。
    let svd = SVD::new(a, false, true);
    let v_t = svd.v_t.unwrap();
    let x = v_t.row(3);
    let w = x[3];
    if w.abs() < 1e-12 {
        return None;
    }
    Some(Vector3::new(x[0] / w, x[1] / w, x[2] / w))
}

fn calc_triangulation_angle(
    r1: &Matrix3<f64>,
    t1: &Vector3<f64>,
    r2: &Matrix3<f64>,
    t2: &Vector3<f64>,
    pt: &Vector3<f64>,
) -> f64 {
    let c1 = camera_center(r1, t1);
    let c2 = camera_center(r2, t2);
    let v1 = (pt - c1).normalize();
    let v2 = (pt - c2).normalize();
    v1.dot(&v2).clamp(-1.0, 1.0).acos()
}

// ---------------------------------------------------------------------
//  Generic dense Levenberg-Marquardt (numeric Jacobian)
// ---------------------------------------------------------------------
fn lm_refine<F>(mut params: na::DVector<f64>, residual_fn: &F, max_iter: usize) -> na::DVector<f64>
where
    F: Fn(&na::DVector<f64>) -> na::DVector<f64>,
{
    let mut lambda = 1e-3f64;
    for _ in 0..max_iter {
        let r = residual_fn(&params);
        let cost = r.dot(&r);
        let np = params.len();
        let nr = r.len();

        let mut j = na::DMatrix::<f64>::zeros(nr, np);
        let eps = 1e-7;
        for c in 0..np {
            let orig = params[c];
            let h = (orig.abs() * eps).max(1e-8);
            params[c] = orig + h;
            let rp = residual_fn(&params);
            params[c] = orig - h;
            let rm = residual_fn(&params);
            params[c] = orig;
            for row in 0..nr {
                j[(row, c)] = (rp[row] - rm[row]) / (2.0 * h);
            }
        }

        let jt = j.transpose();
        let mut hmat = &jt * &j;
        for d in 0..np {
            hmat[(d, d)] += lambda * hmat[(d, d)].abs().max(1e-6);
        }
        let g = &jt * &r;
        let delta = match hmat.clone().lu().solve(&(-g)) {
            Some(d) => d,
            None => {
                lambda *= 10.0;
                if lambda > 1e12 {
                    break;
                }
                continue;
            }
        };

        let new_params = &params + &delta;
        let new_r = residual_fn(&new_params);
        let new_cost = new_r.dot(&new_r);

        if new_cost < cost {
            params = new_params;
            if (cost - new_cost).abs() < 1e-9 * cost.max(1e-12) {
                break;
            }
            lambda = (lambda * 0.5).max(1e-12);
        } else {
            lambda *= 10.0;
            if lambda > 1e12 {
                break;
            }
        }
    }
    params
}

// ---------------------------------------------------------------------
//  Absolute pose estimation (PnP)
// ---------------------------------------------------------------------
/// 一元多项式乘法（系数按升幂排列，结果截断到 x⁴）。
fn poly_mul(a: &[f64], b: &[f64]) -> [f64; 5] {
    let mut r = [0.0f64; 5];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            if i + j < 5 {
                r[i + j] += ai * bj;
            }
        }
    }
    r
}

/// 实系数多项式 c[0] + c[1]·x + … + c[n-1]·xⁿ⁻¹ = 0 的全部实根（友矩阵特征值法）。
/// 不依赖根的初始猜测，重根/复根均自动处理。
fn real_roots_poly(c: &[f64]) -> Vec<f64> {
    // 修剪尾部（高次）零系数，得到系数个数 n；多项式次数 = n-1。
    let mut n = c.len();
    while n > 0 && c[n - 1].abs() < 1e-14 {
        n -= 1;
    }
    if n <= 1 {
        // 常数（或全零）多项式无有限根。
        return Vec::new();
    }
    let d = n - 1; // 多项式次数
    let a = c[d];
    // 友矩阵为 d×d（次数维，不是系数个数维）——多一维会引入一个虚假特征值。
    let mut m = na::DMatrix::<f64>::zeros(d, d);
    for r in 0..d {
        if r > 0 {
            m[(r, r - 1)] = 1.0;
        }
        m[(r, d - 1)] = -c[r] / a;
    }
    let schur = na::linalg::Schur::new(m);
    let evals = schur.complex_eigenvalues();
    let mut roots = Vec::new();
    for i in 0..d {
        let e = evals[i];
        if e.im.abs() < 1e-7 * (1.0 + e.re.abs()) {
            roots.push(e.re);
        }
    }
    roots
}

/// P3P：由 3 组 3D-2D（标定归一化后的单位方向向量）对应解出至多 4 个 (R, t)。
///
/// 求解思路（Grunert 消元）：设相机中心到三个 3D 点的距离为 x、y=u·x、z=v·x，
/// 三射线两两夹角余弦 p,q,r、三边长平方 d1,d2,d3。由余弦定理得到三个关于
/// (u,v,x) 的方程，消去 x 得关于 (u,v) 的两个二次方程，再消去 u 得 v 的四次
/// 方程。对每个正实根恢复深度，用正交 Procrustes 求 R，最后 t = -R·O。
///
/// P3P 只需 3 点，比 6 点 DLT 在近平面场景数值稳定得多（航片相机能注册的原因）。
fn solve_p3p(
    p3: &[Vector3<f64>; 3],
    b: &[Vector3<f64>; 3],
) -> Vec<(Matrix3<f64>, Vector3<f64>)> {
    // 三边长平方（A=p3[0], B=p3[1], C=p3[2]）
    let d1 = (p3[1] - p3[2]).norm_squared(); // |B-C|²，对角 = 射线 b1·b2 夹角
    let d2 = (p3[0] - p3[2]).norm_squared(); // |A-C|²
    let d3 = (p3[0] - p3[1]).norm_squared(); // |A-B|²
    let p = b[1].dot(&b[2]); // cos α
    let q = b[0].dot(&b[2]); // cos β
    let r = b[0].dot(&b[1]); // cos γ

    // Grunert 消元 → u = N(v)/Den(v)
    let n0 = d1 + d2 - d3;
    let n1 = 2.0 * q * (d3 - d1);
    let n2 = d1 - d2 - d3;
    let den0 = 2.0 * d2 * r;
    let den1 = -2.0 * d2 * p;

    // E1': A·u² + B·u + C(v) = 0，其中 A = d2, B = -2·d2·r, C = -d3·v² + 2·d3·q·v + (d2-d3)
    // 代入 u = N/Den，乘 Den² 得 v 的四次方程 F(v) = A·N² + B·N·Den + C·Den²
    let n = [n0, n1, n2];
    let den = [den0, den1];
    let cc = [d2 - d3, 2.0 * d3 * q, -d3];

    let n2poly = poly_mul(&n, &n); // deg ≤4
    let nd = poly_mul(&n, &den); // deg ≤3
    let d2poly = poly_mul(&den, &den); // deg ≤2
    let cd2 = poly_mul(&cc, &d2poly); // deg ≤4

    let mut f = [0.0f64; 5];
    for k in 0..5 {
        f[k] = d2 * n2poly[k] + (-2.0 * d2 * r) * nd[k] + cd2[k];
    }

    let mut out = Vec::new();
    for v in real_roots_poly(&f) {
        let denom = den0 + den1 * v;
        if denom.abs() < 1e-12 {
            continue;
        }
        let u = (n0 + n1 * v + n2 * v * v) / denom;
        let xsq = d2 / (1.0 + v * v - 2.0 * v * q);
        if !(xsq.is_finite() && xsq > 0.0 && u > 0.0 && v > 0.0) {
            continue;
        }
        let x = xsq.sqrt();
        let da = x;
        let db = u * x;
        let dc = v * x;

        // 相机系下的边向量：R·(B-A) = db·b1 - da·b0, R·(C-A) = dc·b2 - da·b0
        let c1 = db * b[1] - da * b[0];
        let c2 = dc * b[2] - da * b[0];
        let w1 = p3[1] - p3[0];
        let w2 = p3[2] - p3[0];
        let c3 = c1.cross(&c2);
        let w3 = w1.cross(&w2);
        if c3.norm() < 1e-12 || w3.norm() < 1e-12 {
            continue;
        }

        // 正交 Procrustes：R = argmin ||R·[w1 w2 w3] - [c1 c2 c3]||
        // H = W·Cᵀ = Σ w_k·c_kᵀ，SVD(H)=UΣVᵀ，R = V·D·Uᵀ（D 保证 det=1）
        let h = w1 * c1.transpose() + w2 * c2.transpose() + w3 * c3.transpose();
        let svd = SVD::new(h, true, true);
        let u_m = svd.u.unwrap();
        let vt = svd.v_t.unwrap();
        let mut d = Matrix3::identity();
        if (vt * u_m).determinant() < 0.0 {
            d[(2, 2)] = -1.0;
        }
        let r = vt.transpose() * d * u_m.transpose();

        // 相机中心 O = A - Rᵀ·(da·b0)，t = -R·O
        let o = p3[0] - r.transpose() * (da * b[0]);
        let t = -(r * o);

        // cheirality：三个点都应落在相机前方
        if !(0..3).all(|i| (r * p3[i] + t).z > 0.0) {
            continue;
        }
        out.push((r, t));
    }
    out
}

fn refine_absolute_pose(
    pts3d: &[Vector3<f64>],
    pts2d: &[(f64, f64)],
    init: &CameraPose,
    f0: f64,
    cx: f64,
    cy: f64,
    refine_focal: bool,
) -> (CameraPose, f64) {
    let nparam = if refine_focal { 7 } else { 6 };
    let mut params = na::DVector::<f64>::zeros(nparam);
    let w0 = so3_log(&init.r);
    params[0] = w0.x;
    params[1] = w0.y;
    params[2] = w0.z;
    params[3] = init.t.x;
    params[4] = init.t.y;
    params[5] = init.t.z;
    if refine_focal {
        params[6] = f0;
    }

    let residual = |p: &na::DVector<f64>| -> na::DVector<f64> {
        let omega = Vector3::new(p[0], p[1], p[2]);
        let r = so3_exp(&omega);
        let t = Vector3::new(p[3], p[4], p[5]);
        let f = if refine_focal {
            p[6].abs().max(1.0)
        } else {
            f0
        };
        let mut res = na::DVector::<f64>::zeros(pts3d.len() * 2);
        for (i, (p3, p2)) in pts3d.iter().zip(pts2d.iter()).enumerate() {
            match project_point(&r, &t, p3, f, cx, cy) {
                Some((u, v, _)) => {
                    res[2 * i] = u - p2.0;
                    res[2 * i + 1] = v - p2.1;
                }
                None => {
                    res[2 * i] = 1000.0;
                    res[2 * i + 1] = 1000.0;
                }
            }
        }
        res
    };

    let out = lm_refine(params, &residual, 30);
    let omega = Vector3::new(out[0], out[1], out[2]);
    let r = so3_exp(&omega);
    let t = Vector3::new(out[3], out[4], out[5]);
    let f = if refine_focal {
        out[6].abs().max(1.0)
    } else {
        f0
    };
    let fin = residual(&out);
    let _rms = (fin.dot(&fin) / (fin.len() as f64).max(1.0)).sqrt();
    (CameraPose { r, t }, f)
}

fn estimate_absolute_pose(
    pts3d: &[Vector3<f64>],
    pts2d: &[(f64, f64)],
    k_inv: &Matrix3<f64>,
    f0: f64,
    cx: f64,
    cy: f64,
    max_error_px: f64,
    refine_focal: bool,
) -> Option<(CameraPose, f64, Vec<bool>)> {
    let n = pts3d.len();
    if n < 3 {
        return None;
    }

    // 标定归一化方向向量（单位 bearing），供 P3P 使用
    let bearings: Vec<Vector3<f64>> = pts2d
        .iter()
        .map(|&(x, y)| {
            let v = k_inv * Vector3::new(x, y, 1.0);
            let nrm = v.norm();
            if nrm > 1e-12 {
                v / nrm
            } else {
                v
            }
        })
        .collect();

    let mut rng = StdRng::seed_from_u64(RANSAC_SEED);
    let th_sq = max_error_px * max_error_px;
    let mut best_cost = f64::INFINITY;
    let mut best_pose = CameraPose {
        r: Matrix3::identity(),
        t: Vector3::zeros(),
    };

    // MSAC：3 点抽样 P3P，用截断平方代价挑最优（比硬 inlier 计数平滑，无阈值边界抖动）。
    // 自适应迭代数（同 robust_five_point_essential / ransac_fundamental）：按当前最佳内点
    // 比例估计「3 点全抽到内点」的概率，达 99.9% 置信即停。固定 1000 次只在低内点比时
    // 必要；连续航拍图的 P3P 内点比通常 >0.5，能省 1~2 个数量级，把每步注册从秒级压到毫秒级。
    let max_iter = RANSAC_ITERATIONS.min(1000);
    let log_eps = (1.0f64 - RANSAC_CONFIDENCE).ln();
    let mut required = max_iter;
    for iter in 0..max_iter {
        let sample: Vec<usize> = sample(&mut rng, n, 3).into_vec();
        let p3s = [pts3d[sample[0]], pts3d[sample[1]], pts3d[sample[2]]];
        let bs = [
            bearings[sample[0]],
            bearings[sample[1]],
            bearings[sample[2]],
        ];
        for (r, t) in solve_p3p(&p3s, &bs) {
            let mut cost = 0.0;
            let mut ninl = 0usize;
            for i in 0..n {
                let e2 = match project_point(&r, &t, &pts3d[i], f0, cx, cy) {
                    Some((u, v, _)) => (u - pts2d[i].0).powi(2) + (v - pts2d[i].1).powi(2),
                    None => th_sq,
                };
                cost += e2.min(th_sq);
                if e2 < th_sq {
                    ninl += 1;
                }
            }
            if cost < best_cost {
                best_cost = cost;
                best_pose = CameraPose { r, t };
                let ratio = (ninl as f64 / n.max(1) as f64).clamp(1e-4, 0.999);
                let denom = (1.0 - ratio.powi(3)).max(1e-12);
                required = ((log_eps / denom.ln()).ceil() as usize).min(max_iter);
            }
        }
        if iter + 1 >= required {
            break;
        }
    }

    // 按重投影误差提取内点（供 GN 精修与调用方使用）
    let mut in3d = Vec::new();
    let mut in2d = Vec::new();
    let mut mask = vec![false; n];
    for i in 0..n {
        if let Some((u, v, _)) = project_point(&best_pose.r, &best_pose.t, &pts3d[i], f0, cx, cy) {
            let e2 = (u - pts2d[i].0).powi(2) + (v - pts2d[i].1).powi(2);
            if e2 < th_sq {
                in3d.push(pts3d[i]);
                in2d.push(pts2d[i]);
                mask[i] = true;
            }
        }
    }

    if in3d.len() < ABS_POSE_MIN_NUM_INLIERS {
        return None;
    }

    let (refined, f_refined) =
        refine_absolute_pose(&in3d, &in2d, &best_pose, f0, cx, cy, refine_focal);
    Some((refined, f_refined, mask))
}

// ---------------------------------------------------------------------
//  Two-view geometry estimation
// ---------------------------------------------------------------------
fn recover_pose_from_essential(
    e: &Matrix3<f64>,
    pts1: &[Vector3<f64>],
    pts2: &[Vector3<f64>],
    k: &CameraIntrinsics,
    min_num_inliers: usize,
) -> Option<(CameraPose, Vec<Vector3<f64>>, Vec<usize>)> {
    let (r1, r2, t_unit) = decompose_essential(e);
    let proj0 = proj_matrix(&Matrix3::identity(), &Vector3::zeros(), &k.k);

    let poses = [(r1, t_unit), (r1, -t_unit), (r2, t_unit), (r2, -t_unit)];
    let mut best_count = 0usize;
    let mut best_pose = (Matrix3::identity(), Vector3::zeros());
    let mut best_points: Vec<Vector3<f64>> = Vec::new();
    let mut best_valid: Vec<usize> = Vec::new();

    for &(r, t_vec) in &poses {
        let proj1 = proj_matrix(&r, &t_vec, &k.k);
        let mut count = 0usize;
        let mut valid: Vec<usize> = Vec::new();
        let mut points: Vec<Vector3<f64>> = Vec::new();
        for (i, (p1, p2)) in pts1.iter().zip(pts2.iter()).enumerate() {
            if let Some(pt) = triangulate_dlt_multi(&[proj0.clone(), proj1.clone()], &[*p1, *p2]) {
                let xc0 = pt;
                let xc1 = r * pt + t_vec;
                if xc0.z > 0.0 && xc1.z > 0.0 {
                    count += 1;
                    valid.push(i);
                }
                points.push(pt);
            } else {
                points.push(Vector3::zeros());
            }
        }
        if count > best_count {
            best_count = count;
            best_pose = (r, t_vec);
            best_points = points;
            best_valid = valid;
        }
    }

    if best_count < min_num_inliers {
        return None;
    }
    Some((
        CameraPose {
            r: best_pose.0,
            t: best_pose.1,
        },
        best_points,
        best_valid,
    ))
}

fn estimate_two_view_geometry(
    pts1: &[Vector3<f64>],
    pts2: &[Vector3<f64>],
    intrinsics: &CameraIntrinsics,
    min_num_inliers: usize,
) -> Option<TwoViewGeometry> {
    // 标定五点本质矩阵：直接由对应求解 E，平面场景下不再经 F（F 退化 → F→E 错位姿）。
    let (e_mat, e_inliers) = robust_five_point_essential(
        pts1,
        pts2,
        &intrinsics.k,
        RANSAC_ITERATIONS,
        MAGSAC_SIGMA_MAX_PX,
    );
    if e_inliers.len() < 8 {
        return None;
    }
    // 诊断：打印 E 的奇异值（本质矩阵应 s0≈s1>0、s2≈0；若退化这里能直接看出来）
    {
        let svd_e = SVD::new(e_mat, true, true);
        let s = svd_e.singular_values;
        let msg = format!(
            "    [seed] E sing=({:.3e},{:.3e},{:.3e}) inliers={}/{}",
            s[0],
            s[1],
            s[2],
            e_inliers.len(),
            pts1.len()
        );
        println!("{}", msg);
    }

    let (pose, points, valid) =
        recover_pose_from_essential(&e_mat, pts1, pts2, intrinsics, min_num_inliers.min(30))?;

    // 只统计 cheirality 通过（双相机前方）的点。用 pt.z>0 会把「相机1前方但相机2后方」的
    // 垃圾点也算进角度集合，虚高三角化角，让错误位姿混过 tri_angle 门槛。
    let mut angles: Vec<f64> = Vec::new();
    for &i in &valid {
        let pt = &points[i];
        let a = calc_triangulation_angle(
            &Matrix3::identity(),
            &Vector3::zeros(),
            &pose.r,
            &pose.t,
            pt,
        );
        angles.push(a);
    }
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let tri_angle = if angles.is_empty() {
        0.0
    } else {
        angles[angles.len() / 2]
    };

    Some(TwoViewGeometry {
        config: TwoViewConfig::Calibrated,
        f: Matrix3::zeros(),
        e: e_mat,
        h: Matrix3::zeros(),
        cam2_from_cam1: pose,
        inliers: e_inliers,
        tri_angle,
    })
}

// ---------------------------------------------------------------------
//  Reconstruction state (adapted to existing flat arrays)
// ---------------------------------------------------------------------
struct Sfm {
    num_images: usize,
    intrinsics: CameraIntrinsics,
    // 共享传感器内参：所有相机共享同一个焦距（自标定），不再逐相机独立。
    focal: f64,
    has_prior_focal: bool,
    cameras: Vec<Option<CameraPose>>,
    points: Vec<Point3D>,
    track_to_point: BTreeMap<usize, usize>,
    reg_trials: Vec<usize>,
    filtered: Vec<bool>,
    // 每张图的 GPS ENU 目标（米，None = 无 GPS）。仅在最终 GPS 精修阶段被填充；子模型阶段为全 None，
    // 因此 grow/merge 期间的全局 BA 不会吃到 GPS 先验（避免干扰脆弱的增量重建）。
    gps_enu: Vec<Option<Vector3<f64>>>,
    // 姿态先验：XMP yaw/pitch/roll → 世界(ENU)→相机旋转目标 + 每轴 σ（弧度）。同 gps_enu，
    // 仅最终阶段填充；子模型阶段为全 None。
    att_r: Vec<Option<Matrix3<f64>>>,
    att_sigma: Vec<Option<Vector3<f64>>>,
}

impl Sfm {
    fn new(num_images: usize, intrinsics: CameraIntrinsics) -> Self {
        let f = intrinsics.k[(0, 0)];
        let has_prior = intrinsics.has_prior_focal;
        Sfm {
            num_images,
            intrinsics,
            focal: f,
            has_prior_focal: has_prior,
            cameras: vec![None; num_images],
            points: Vec::new(),
            track_to_point: BTreeMap::new(),
            reg_trials: vec![0; num_images],
            filtered: vec![false; num_images],
            gps_enu: vec![None; num_images],
            att_r: vec![None; num_images],
            att_sigma: vec![None; num_images],
        }
    }

    fn cx(&self) -> f64 {
        self.intrinsics.k[(0, 2)]
    }
    fn cy(&self) -> f64 {
        self.intrinsics.k[(1, 2)]
    }

    fn rebuild_track_to_point(&mut self) {
        self.track_to_point.clear();
        for (pidx, pt) in self.points.iter().enumerate() {
            if pt.track_id != usize::MAX {
                self.track_to_point.insert(pt.track_id, pidx);
            }
        }
    }

    fn invalidate_point(&mut self, pidx: usize) {
        self.points[pidx].track_id = usize::MAX;
        self.points[pidx].xyz = Vector3::zeros();
        self.points[pidx].error = f64::MAX;
    }

    fn num_registered(&self) -> usize {
        self.cameras.iter().filter(|c| c.is_some()).count()
    }

    fn registered_images(&self) -> Vec<usize> {
        self.cameras
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_some())
            .map(|(i, _)| i)
            .collect()
    }

    fn visible_points_count(&self, tracks: &[Track], img: usize) -> usize {
        let mut cnt = 0usize;
        for (tid, &pidx) in &self.track_to_point {
            let track = &tracks[*tid];
            if track
                .observations
                .binary_search_by_key(&img, |&(im, _)| im)
                .is_ok()
                && self.points[pidx].track_id != usize::MAX
                && self.points[pidx].xyz.x.is_finite()
            {
                cnt += 1;
            }
        }
        cnt
    }

    fn point_is_valid(&self, pidx: usize) -> bool {
        let pt = &self.points[pidx];
        pt.track_id != usize::MAX
            && pt.xyz.x.is_finite()
            && pt.xyz.y.is_finite()
            && pt.xyz.z.is_finite()
            && pt.xyz.norm_squared() > 1e-12
    }

    fn normalize(&mut self) {
        let mut coords: Vec<Vector3<f64>> = Vec::new();
        for pt in &self.points {
            if pt.track_id != usize::MAX && pt.xyz.x.is_finite() {
                coords.push(pt.xyz);
            }
        }
        for cam in self.cameras.iter().flatten() {
            coords.push(camera_center(&cam.r, &cam.t));
        }
        if coords.is_empty() {
            return;
        }
        let n = coords.len() as f64;
        let mean = coords.iter().fold(Vector3::zeros(), |a, b| a + *b) / n;

        for pt in &mut self.points {
            if pt.track_id != usize::MAX {
                pt.xyz -= mean;
            }
        }
        for cam in self.cameras.iter_mut().flatten() {
            cam.t += cam.r * mean;
        }

        let scale = coords
            .iter()
            .map(|c| {
                let c = c - mean;
                c.x.abs() + c.y.abs() + c.z.abs()
            })
            .sum::<f64>()
            / (3.0 * n);
        if scale > 1e-8 {
            for pt in &mut self.points {
                if pt.track_id != usize::MAX {
                    pt.xyz /= scale;
                }
            }
            for cam in self.cameras.iter_mut().flatten() {
                cam.t /= scale;
            }
        }
    }

    // -----------------------------------------------------------------
    //  Initialization
    // -----------------------------------------------------------------
    fn find_first_initial_image(
        &self,
        index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    ) -> Option<usize> {
        let mut best: Option<(usize, bool, usize)> = None; // (num_corrs, has_prior, img)
        for img in 0..self.num_images {
            if self.filtered[img] || self.reg_trials[img] >= INIT_MAX_REG_TRIALS {
                continue;
            }
            let mut num_corrs = 0usize;
            for (key, v) in index {
                if key.0 == img || key.1 == img {
                    num_corrs += v.len();
                }
            }
            if num_corrs == 0 {
                continue;
            }
            let cand = (num_corrs, self.has_prior_focal, img);
            let replace = match &best {
                None => true,
                Some(b) => (cand.1, cand.0) > (b.1, b.0),
            };
            if replace {
                best = Some(cand);
            }
        }
        best.map(|(_, _, img)| img)
    }

    fn find_second_initial_image(
        &self,
        first: usize,
        index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
        min_num_inliers: usize,
    ) -> Vec<usize> {
        let mut candidates: Vec<(usize, usize, bool)> = Vec::new(); // (num_corrs, img, has_prior)
        for img in 0..self.num_images {
            if img == first || self.filtered[img] || self.reg_trials[img] >= INIT_MAX_REG_TRIALS {
                continue;
            }
            let key = if first < img {
                (first, img)
            } else {
                (img, first)
            };
            let n = index.get(&key).map(|v| v.len()).unwrap_or(0);
            if n >= min_num_inliers {
                candidates.push((n, img, self.has_prior_focal));
            }
        }
        candidates.sort_by(|a, b| (b.2 as usize, b.0).cmp(&(a.2 as usize, a.0)));
        candidates.into_iter().map(|(_, img, _)| img).collect()
    }

    fn estimate_initial_two_view_geometry(
        &self,
        first: usize,
        second: usize,
        index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
        features: &[ImageFeatures],
        min_num_inliers: usize,
        min_tri_angle: f64,
    ) -> Option<TwoViewGeometry> {
        let key = if first < second {
            (first, second)
        } else {
            (second, first)
        };
        let corrs = index.get(&key)?;
        if corrs.len() < min_num_inliers {
            println!("    [seed] ({},{}) reject: {} matches < {}", first, second, corrs.len(), min_num_inliers);
            return None;
        }

        let mut pts1 = Vec::with_capacity(corrs.len());
        let mut pts2 = Vec::with_capacity(corrs.len());
        for &(ka, kb) in corrs {
            let a = if first < second { ka } else { kb };
            let b = if first < second { kb } else { ka };
            let kpa = &features[first].keypoints[a];
            let kpb = &features[second].keypoints[b];
            pts1.push(Vector3::new(kpa.x as f64, kpa.y as f64, 1.0));
            pts2.push(Vector3::new(kpb.x as f64, kpb.y as f64, 1.0));
        }

        let g = match estimate_two_view_geometry(&pts1, &pts2, &self.intrinsics, min_num_inliers) {
            Some(g) => g,
            None => {
                println!("    [seed] ({},{}) reject: two-view geometry failed", first, second);
                return None;
            }
        };
        if g.inliers.len() < min_num_inliers {
            println!("    [seed] ({},{}) reject: E inliers {} < {}", first, second, g.inliers.len(), min_num_inliers);
            return None;
        }
        let fwd = g.cam2_from_cam1.t.z.abs() / g.cam2_from_cam1.t.norm().max(1e-12);
        if fwd > INIT_MAX_FORWARD_MOTION {
            println!("    [seed] ({},{}) reject: forward motion {:.2} > {}", first, second, fwd, INIT_MAX_FORWARD_MOTION);
            return None;
        }
        if g.tri_angle < min_tri_angle {
            println!("    [seed] ({},{}) reject: tri angle {:.2}° < {:.2}°", first, second, g.tri_angle.to_degrees(), min_tri_angle.to_degrees());
            return None;
        }
        Some(g)
    }

    fn find_initial_image_pair(
        &self,
        index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
        features: &[ImageFeatures],
        min_num_inliers: usize,
        min_tri_angle: f64,
    ) -> Option<(usize, usize, TwoViewGeometry)> {
        let first = self.find_first_initial_image(index)?;
        let seconds = self.find_second_initial_image(first, index, min_num_inliers);
        for second in seconds {
            if let Some(g) = self.estimate_initial_two_view_geometry(
                first,
                second,
                index,
                features,
                min_num_inliers,
                min_tri_angle,
            ) {
                return Some((first, second, g));
            }
        }
        None
    }

    fn initialize(
        &mut self,
        index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
        features: &[ImageFeatures],
        tracks: &[Track],
        min_num_inliers: usize,
        min_tri_angle: f64,
    ) -> SfmStatus {
        let (first, second, geometry) =
            match self.find_initial_image_pair(index, features, min_num_inliers, min_tri_angle) {
                Some(v) => v,
                None => return SfmStatus::NoInitialPair,
            };

        self.initialize_with_pair(first, second, &geometry, tracks, features, index)
    }

    fn initialize_with_pair(
        &mut self,
        first: usize,
        second: usize,
        geometry: &TwoViewGeometry,
        tracks: &[Track],
        features: &[ImageFeatures],
        index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    ) -> SfmStatus {
        self.cameras[first] = Some(CameraPose {
            r: Matrix3::identity(),
            t: Vector3::zeros(),
        });
        self.cameras[second] = Some(geometry.cam2_from_cam1.clone());
        self.reg_trials[first] += 1;
        self.reg_trials[second] += 1;

        self.triangulate_image(first, tracks, features, index);
        self.triangulate_image(second, tracks, features, index);
        let after_tri = self
            .points
            .iter()
            .filter(|p| p.track_id != usize::MAX)
            .count();

        // 两视图位姿是可信的（recover_pose 已过 cheirality）。下面的初始对 BA 有尺度 gauge，
        // 对前向航线的种子对（如 16,17）会塌缩到 baseline=0 → 点全错 → filter 全删。
        // 保存 BA 前的第二相机位姿，若 BA 塌缩就回退重三角化。
        let cam_second_pre = self.cameras[second].clone();

        self.adjust_global_bundle_fixed(
            tracks,
            features,
            LossType::SoftL1,
            BA_GLOBAL_MAX_ITERATIONS,
            Some(first),
        );
        let after_ba = self
            .points
            .iter()
            .filter(|p| p.track_id != usize::MAX)
            .count();

        // 注意：不再做 L1 归一化。L1 归一化会把每个子模型按「各自点分布的平均半径」缩放到
        // 单位尺度，导致不同子模型尺度不一致（实测相差 0.6~1.7 倍），刚体 merge（scale=1）
        // 因此对不上（robust_sim3 全部 "no rigid consensus"）。所有子模型用同一相机、同一
        // 焦距，本质矩阵给出的单位基线尺度本就一致，直接保留这个一致尺度即可。
        // self.normalize();
        // BA 塌缩检测：若第二相机中心与第一相机中心重合（baseline→0），说明初始对 BA
        // 掉进了尺度 gauge 的退化解，回退到两视图位姿并重三角化。
        {
            let c0 = camera_center(
                &self.cameras[first].as_ref().unwrap().r,
                &self.cameras[first].as_ref().unwrap().t,
            );
            let c1 = camera_center(
                &self.cameras[second].as_ref().unwrap().r,
                &self.cameras[second].as_ref().unwrap().t,
            );
            let baseline = (c1 - c0).norm();
            if baseline < 1e-4 {
                println!(
                    "    [seed] ({},{}) BA collapsed baseline={:.6}, reverting to two-view pose",
                    first, second, baseline
                );
                self.cameras[second] = cam_second_pre;
                self.points.clear();
                self.rebuild_track_to_point();
                self.triangulate_image(first, tracks, features, index);
                self.triangulate_image(second, tracks, features, index);
                // 保持与主路径一致：不做 L1 归一化（见上方注释），维持本质矩阵的一致尺度。
            }
        }
        // 诊断：过滤前统计初始对位姿/重投影/角度，定位 filter 全删点（16,17 被全删、37,69 只删 33）的原因
        {
            let cx = self.cx();
            let cy = self.cy();
            let c0 = camera_center(
                &self.cameras[first].as_ref().unwrap().r,
                &self.cameras[first].as_ref().unwrap().t,
            );
            let c1 = camera_center(
                &self.cameras[second].as_ref().unwrap().r,
                &self.cameras[second].as_ref().unwrap().t,
            );
            let baseline = (c1 - c0).norm();
            let mut errs: Vec<f64> = Vec::new();
            let mut angs: Vec<f64> = Vec::new();
            for p in self.points.iter().filter(|p| p.track_id != usize::MAX) {
                let track = &tracks[p.track_id];
                let mut best_e = f64::INFINITY;
                for &(im, kp) in &track.observations {
                    if let Some(cam) = self.cameras[im].as_ref() {
                        if let Some((u, v, _)) =
                            project_point(&cam.r, &cam.t, &p.xyz, self.focal, cx, cy)
                        {
                            let kd = &features[im].keypoints[kp];
                            let e = ((u - kd.x as f64).powi(2) + (v - kd.y as f64).powi(2)).sqrt();
                            best_e = best_e.min(e);
                        }
                    }
                }
                if best_e.is_finite() {
                    errs.push(best_e);
                }
                let v0 = (p.xyz - c0).normalize();
                let v1 = (p.xyz - c1).normalize();
                angs.push(v0.dot(&v1).clamp(-1.0, 1.0).acos().to_degrees());
            }
            errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            angs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_e = if errs.is_empty() { -1.0 } else { errs[errs.len() / 2] };
            let med_a = if angs.is_empty() { -1.0 } else { angs[angs.len() / 2] };
            println!(
                "    [seed] ({},{}) pre-filter: baseline={:.4} med_reproj={:.2}px med_angle={:.2}deg",
                first, second, baseline, med_e, med_a
            );
        }
        // 诊断：两视图三角化 0 点 → 逐 track 统计 DLT / cheirality / 角度 三个门槛各卡在哪
        if after_tri == 0 {
            let (mut both, mut dlt_ok, mut dlt_fail, mut cheir_ok, mut cheir_fail, mut ang_ok, mut ang_fail) =
                (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
            let mut diag_angs: Vec<f64> = Vec::new();
            let mut sampled = 0usize;
            let total = tracks.len();
            let mut n_first = 0usize;
            let mut n_second = 0usize;
            for track in tracks.iter() {
                let has_first = track.observations.binary_search_by_key(&first, |&(im, _)| im).is_ok();
                let has_second = track.observations.binary_search_by_key(&second, |&(im, _)| im).is_ok();
                if has_first {
                    n_first += 1;
                }
                if has_second {
                    n_second += 1;
                }
                if !has_first || !has_second {
                    continue;
                }
                both += 1;
                let obs: Vec<(usize, usize)> = track
                    .observations
                    .iter()
                    .filter(|(im, _)| *im == first || *im == second)
                    .copied()
                    .collect();
                if obs.len() < 2 {
                    continue;
                }
                let mut projs = Vec::with_capacity(obs.len());
                let mut pxs = Vec::with_capacity(obs.len());
                for &(im, kp) in &obs {
                    let cam = match self.cameras[im].as_ref() {
                        Some(c) => c,
                        None => continue,
                    };
                    let kk = Matrix3::new(
                        self.focal, 0.0, self.cx(), 0.0, self.focal, self.cy(), 0.0, 0.0, 1.0,
                    );
                    projs.push(proj_matrix(&cam.r, &cam.t, &kk));
                    let kp_pt = &features[im].keypoints[kp];
                    pxs.push(Vector3::new(kp_pt.x as f64, kp_pt.y as f64, 1.0));
                }
                if projs.len() < 2 {
                    continue;
                }
                match triangulate_dlt_multi(&projs, &pxs) {
                    None => {
                        dlt_fail += 1;
                        continue;
                    }
                    Some(pt) => {
                        dlt_ok += 1;
                        let mut cheir = true;
                        for &(im, _) in &obs {
                            let cam = self.cameras[im].as_ref().unwrap();
                            if (cam.r * pt + cam.t).z <= 1e-8 {
                                cheir = false;
                                break;
                            }
                        }
                        if !cheir {
                            cheir_fail += 1;
                            continue;
                        }
                        cheir_ok += 1;
                        let cam0 = self.cameras[obs[0].0].as_ref().unwrap();
                        let cam1 = self.cameras[obs[1].0].as_ref().unwrap();
                        let ang = calc_triangulation_angle(&cam0.r, &cam0.t, &cam1.r, &cam1.t, &pt);
                        diag_angs.push(ang.to_degrees());
                        if ang >= CREATE_MAX_ANGLE_ERROR_DEG.to_radians() {
                            ang_ok += 1;
                        } else {
                            ang_fail += 1;
                        }
                    }
                }
                sampled += 1;
                if sampled >= 400 {
                    break;
                }
            }
            diag_angs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_ang = if diag_angs.is_empty() {
                -1.0
            } else {
                diag_angs[diag_angs.len() / 2]
            };
            let msg = format!(
                "    [seed] ({},{}) DIAG: tracks={} n_first={} n_second={} both={} dlt(ok={},fail={}) cheir(ok={},fail={}) ang(ok={},fail={}) med_angle={:.2}deg f={:.1}",
                first, second, total, n_first, n_second, both, dlt_ok, dlt_fail, cheir_ok, cheir_fail, ang_ok, ang_fail, med_ang, self.focal
            );
            println!("{}", msg);
        }
        let removed = self.filter_points3d(tracks, features);
        self.filter_frames(tracks);
        println!(
            "    [seed] ({},{}) tri={} pts, after_ba={}, filter_removed={}",
            first, second, after_tri, after_ba, removed
        );

        if self.num_registered() > 0
            && self
                .points
                .iter()
                .filter(|p| p.track_id != usize::MAX)
                .count()
                >= ABS_POSE_MIN_NUM_INLIERS
        {
            println!(
                "  Initialized with pair ({},{}) -> {} points",
                first,
                second,
                self.points
                    .iter()
                    .filter(|p| p.track_id != usize::MAX)
                    .count()
            );
            SfmStatus::Success
        } else {
            let np = self.points.iter().filter(|p| p.track_id != usize::MAX).count();
            println!(
                "    [seed] ({},{}) reject: init produced {} points (< {}), {} registered",
                first,
                second,
                np,
                ABS_POSE_MIN_NUM_INLIERS,
                self.num_registered()
            );
            self.cameras[first] = None;
            self.cameras[second] = None;
            self.points.clear();
            self.rebuild_track_to_point();
            SfmStatus::BadInitialPair
        }
    }

    // -----------------------------------------------------------------
    //  Next image selection
    // -----------------------------------------------------------------
    fn find_next_images(
        &self,
        tracks: &[Track],
        features: &[ImageFeatures],
        last_img: Option<usize>,
    ) -> Vec<usize> {
        let mut scored: Vec<(f64, usize)> = (0..self.num_images)
            .into_par_iter()
            .filter(|&img| {
                self.cameras[img].is_none()
                    && !self.filtered[img]
                    && self.reg_trials[img] < MAX_REG_TRIALS
            })
            .filter_map(|img| {
                let visible = self.visible_points_count(tracks, img);
                if visible < ABS_POSE_MIN_NUM_INLIERS {
                    return None;
                }
                let score = match IMAGE_SELECTION_METHOD {
                    ImageSelectionMethod::MaxVisiblePointsNum => visible as f64,
                    ImageSelectionMethod::MaxVisiblePointsRatio => {
                        let total = features[img].keypoints.len().max(1);
                        visible as f64 / total as f64
                    }
                    ImageSelectionMethod::MinUncertainty => {
                        let mut s = 0.0;
                        for (tid, &pidx) in &self.track_to_point {
                            let track = &tracks[*tid];
                            if track
                                .observations
                                .binary_search_by_key(&img, |&(im, _)| im)
                                .is_ok()
                            {
                                s += 1.0 / (1.0 + self.points[pidx].error);
                            }
                        }
                        s
                    }
                };
                let penalty = if self.reg_trials[img] > 0 { 1e6 } else { 0.0 };
                // 序列邻近软惩罚：优先同航线前向延续（index 相邻），其次最近的相邻航线。
                let seq_penalty = match last_img {
                    Some(last) => (img as i64 - last as i64).abs() as f64 * SEQ_PROXIMITY_WEIGHT,
                    None => 0.0,
                };
                Some((score - penalty - seq_penalty, img))
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.into_iter().map(|(_, img)| img).collect()
    }

    // -----------------------------------------------------------------
    //  Structure-less registration candidates
    // -----------------------------------------------------------------
    // Unlike find_next_images, this does NOT require `visible >=
    // ABS_POSE_MIN_NUM_INLIERS` structure points. It returns every
    // unregistered image that has strong *direct* feature matches
    // (>= 2*ABS_POSE_MIN_NUM_INLIERS) against at least one already
    // registered image, ordered by strongest match first. This lets a
    // sub-model grow across a weak seam (few triangulated points but
    // plenty of verified two-view matches) so that neighbouring
    // sub-models overlap on real cameras — which is what makes the
    // later Sim3 merge accurate.
    fn structure_less_candidates(
        &self,
        index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    ) -> Vec<usize> {
        let registered = self.registered_images();
        let mut scored: Vec<(usize, usize)> = (0..self.num_images)
            .into_par_iter()
            .filter(|&img| {
                self.cameras[img].is_none()
                    && !self.filtered[img]
                    && self.reg_trials[img] < MAX_REG_TRIALS
            })
            .filter_map(|img| {
                let mut best = 0usize;
                for &ref_img in &registered {
                    let key = if img < ref_img { (img, ref_img) } else { (ref_img, img) };
                    let n = index.get(&key).map(|v| v.len()).unwrap_or(0);
                    if n > best {
                        best = n;
                    }
                }
                if best >= 2 * ABS_POSE_MIN_NUM_INLIERS {
                    Some((best, img))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        scored.into_iter().map(|(_, img)| img).collect()
    }

    // -----------------------------------------------------------------
    //  Image registration (structure-based PnP)
    // -----------------------------------------------------------------
    fn collect_2d3d(
        &self,
        tracks: &[Track],
        features: &[ImageFeatures],
        img: usize,
    ) -> Vec<(usize, Vector3<f64>, f64, f64)> {
        let mut corrs = Vec::new();
        for (tid, &pidx) in &self.track_to_point {
            if !self.point_is_valid(pidx) {
                continue;
            }
            let track = &tracks[*tid];
            if let Ok(pos) = track.observations.binary_search_by_key(&img, |&(im, _)| im) {
                let kp_idx = track.observations[pos].1;
                let kp = &features[img].keypoints[kp_idx];
                corrs.push((pidx, self.points[pidx].xyz, kp.x as f64, kp.y as f64));
            }
        }
        corrs
    }

    fn register_next_image(
        &mut self,
        img: usize,
        tracks: &[Track],
        features: &[ImageFeatures],
    ) -> bool {
        self.reg_trials[img] += 1;

        let corrs = self.collect_2d3d(tracks, features, img);
        if corrs.len() < ABS_POSE_MIN_NUM_INLIERS {
            return false;
        }

        let pts3d: Vec<Vector3<f64>> = corrs.iter().map(|c| c.1).collect();
        let pts2d: Vec<(f64, f64)> = corrs.iter().map(|c| (c.2, c.3)).collect();

        let f0 = self.focal;
        let k_inv = Matrix3::new(
            1.0 / f0,
            0.0,
            -self.cx() / f0,
            0.0,
            1.0 / f0,
            -self.cy() / f0,
            0.0,
            0.0,
            1.0,
        );

        let refine_focal = !self.has_prior_focal;
        let (pose, f_refined, _mask) = match estimate_absolute_pose(
            &pts3d,
            &pts2d,
            &k_inv,
            f0,
            self.cx(),
            self.cy(),
            ABS_POSE_MAX_ERROR_PX,
            refine_focal,
        ) {
            Some(v) => v,
            None => return false,
        };

        let inlier_ratio = {
            let mut inl = 0usize;
            for c in corrs.iter() {
                if let Some((u, v, _)) =
                    project_point(&pose.r, &pose.t, &c.1, f_refined, self.cx(), self.cy())
                {
                    let e2 = (u - c.2).powi(2) + (v - c.3).powi(2);
                    if e2 < ABS_POSE_MAX_ERROR_PX * ABS_POSE_MAX_ERROR_PX {
                        inl += 1;
                    }
                }
            }
            inl as f64 / corrs.len().max(1) as f64
        };

        if inlier_ratio < ABS_POSE_MIN_INLIER_RATIO {
            return false;
        }

        self.cameras[img] = Some(pose);
        self.focal = f_refined;
        true
    }

    // -----------------------------------------------------------------
    //  Image registration (structure-less 2D-2D essential matrix)
    // -----------------------------------------------------------------
    fn register_structure_less_image(
        &mut self,
        img: usize,
        _tracks: &[Track],
        features: &[ImageFeatures],
        index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    ) -> bool {
        self.reg_trials[img] += 1;

        let mut best_ref: Option<(usize, usize)> = None; // (num_corrs, ref_img)
        for ref_img in self.registered_images() {
            let key = if img < ref_img {
                (img, ref_img)
            } else {
                (ref_img, img)
            };
            let n = index.get(&key).map(|v| v.len()).unwrap_or(0);
            if n >= 2 * ABS_POSE_MIN_NUM_INLIERS {
                if best_ref.map(|(bn, _)| n > bn).unwrap_or(true) {
                    best_ref = Some((n, ref_img));
                }
            }
        }

        let ref_img = match best_ref {
            Some((_, r)) => r,
            None => return false,
        };

        let key = if img < ref_img {
            (img, ref_img)
        } else {
            (ref_img, img)
        };
        let corrs = index.get(&key).cloned().unwrap_or_default();

        let mut pts_new = Vec::with_capacity(corrs.len());
        let mut pts_ref = Vec::with_capacity(corrs.len());
        for &(ka, kb) in &corrs {
            let (kn, kr) = if img < ref_img { (ka, kb) } else { (kb, ka) };
            let kpn = &features[img].keypoints[kn];
            let kpr = &features[ref_img].keypoints[kr];
            pts_new.push(Vector3::new(kpn.x as f64, kpn.y as f64, 1.0));
            pts_ref.push(Vector3::new(kpr.x as f64, kpr.y as f64, 1.0));
        }

        let (f_mat, _) = ransac_fundamental(
            &pts_new,
            &pts_ref,
            RANSAC_ITERATIONS,
            MAGSAC_SIGMA_MAX_PX,
        );
        let e_mat = essential_from_fundamental(&f_mat, &self.intrinsics);
        let (r1, r2, t_rel) = decompose_essential(&e_mat);

        let ref_cam = self.cameras[ref_img].clone().unwrap();
        let mut best_count = 0usize;
        let mut best_pose = (ref_cam.r, ref_cam.t);
        for &(r_rel_c, t_rel_c) in &[(r1, t_rel), (r1, -t_rel), (r2, t_rel), (r2, -t_rel)] {
            let r_w = r_rel_c * ref_cam.r;
            let t_w = r_rel_c * ref_cam.t + t_rel_c;
            let mut cnt = 0usize;
            for (pn, pr) in pts_new.iter().zip(pts_ref.iter()) {
                let proj_new = proj_matrix(&r_w, &t_w, &self.intrinsics.k);
                let proj_ref = proj_matrix(&ref_cam.r, &ref_cam.t, &self.intrinsics.k);
                if let Some(pt) =
                    triangulate_dlt_multi(&[proj_new.clone(), proj_ref.clone()], &[*pn, *pr])
                {
                    if (r_w * pt + t_w).z > 0.0 && (ref_cam.r * pt + ref_cam.t).z > 0.0 {
                        cnt += 1;
                    }
                }
            }
            if cnt > best_count {
                best_count = cnt;
                best_pose = (r_w, t_w);
            }
        }

        if best_count < pts_new.len() / 4 {
            return false;
        }

        let mut pose = CameraPose {
            r: best_pose.0,
            t: best_pose.1,
        };

        // Refine with triangulated 3D points (CAUCHY-style robust via inliers)
        let mut pts3d: Vec<Vector3<f64>> = Vec::new();
        let mut pts2d: Vec<(f64, f64)> = Vec::new();
        for (pn, pr) in pts_new.iter().zip(pts_ref.iter()) {
            let proj_new = proj_matrix(&pose.r, &pose.t, &self.intrinsics.k);
            let proj_ref = proj_matrix(&ref_cam.r, &ref_cam.t, &self.intrinsics.k);
            if let Some(pt) =
                triangulate_dlt_multi(&[proj_new.clone(), proj_ref.clone()], &[*pn, *pr])
            {
                if (pose.r * pt + pose.t).z > 0.0 {
                    pts3d.push(pt);
                    pts2d.push((pn.x, pn.y));
                }
            }
        }
        if pts3d.len() >= ABS_POSE_MIN_NUM_INLIERS {
            let f0 = self.focal;
            let (refined, _) =
                refine_absolute_pose(&pts3d, &pts2d, &pose, f0, self.cx(), self.cy(), false);
            pose = refined;
        }

        self.cameras[img] = Some(pose);
        true
    }

    // -----------------------------------------------------------------
    //  Triangulation
    // -----------------------------------------------------------------
    fn triangulate_image(
        &mut self,
        img: usize,
        tracks: &[Track],
        features: &[ImageFeatures],
        _index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    ) {
        // 并行计算各 track 的三角化结果（只读），再串行应用 push/insert 保序
        let results: Vec<Option<Vector3<f64>>> = tracks
            .par_iter()
            .enumerate()
            .map(|(track_id, track)| {
                if self.track_to_point.contains_key(&track_id) {
                    return None;
                }
                if track
                    .observations
                    .binary_search_by_key(&img, |&(im, _)| im)
                    .is_err()
                {
                    return None;
                }
                let obs: Vec<(usize, usize)> = track
                    .observations
                    .iter()
                    .filter(|(im, _)| self.cameras[*im].is_some())
                    .copied()
                    .collect();
                if obs.len() < 2 {
                    return None;
                }
                self.triangulate_track(track_id, &obs, features)
            })
            .collect();

        for (track_id, pt) in results.into_iter().enumerate() {
            if let Some(pt) = pt {
                let pidx = self.points.len();
                self.points.push(Point3D {
                    xyz: pt,
                    track_id,
                    error: 0.0,
                });
                self.track_to_point.insert(track_id, pidx);
            }
        }
    }

    fn triangulate_track(
        &self,
        _track_id: usize,
        obs: &[(usize, usize)],
        features: &[ImageFeatures],
    ) -> Option<Vector3<f64>> {
        if obs.len() < 2 {
            return None;
        }
        let mut projs = Vec::with_capacity(obs.len());
        let mut pts = Vec::with_capacity(obs.len());
        for &(im, kp) in obs {
            let cam = self.cameras[im].as_ref()?;
            let f = self.focal;
            let k = Matrix3::new(f, 0.0, self.cx(), 0.0, f, self.cy(), 0.0, 0.0, 1.0);
            let kp_pt = &features[im].keypoints[kp];
            projs.push(proj_matrix(&cam.r, &cam.t, &k));
            pts.push(Vector3::new(kp_pt.x as f64, kp_pt.y as f64, 1.0));
        }
        let pt = triangulate_dlt_multi(&projs, &pts)?;
        if !pt.x.is_finite() || !pt.y.is_finite() || !pt.z.is_finite() {
            return None;
        }
        for &(im, _) in obs.iter() {
            let cam = self.cameras[im].as_ref()?;
            if (cam.r * pt + cam.t).z <= 1e-8 {
                return None;
            }
        }
        if obs.len() >= 2 {
            let cam0 = self.cameras[obs[0].0].as_ref()?;
            let cam1 = self.cameras[obs[1].0].as_ref()?;
            let angle = calc_triangulation_angle(&cam0.r, &cam0.t, &cam1.r, &cam1.t, &pt);
            if angle < CREATE_MAX_ANGLE_ERROR_DEG.to_radians() {
                return None;
            }
        }
        Some(pt)
    }

    fn complete_tracks(&mut self, tracks: &[Track], features: &[ImageFeatures]) -> usize {
        // 并行计算每点重三角化结果（只读），再串行应用与计数
        let s = &*self;
        let results: Vec<Option<Vector3<f64>>> = s
            .points
            .par_iter()
            .enumerate()
            .map(|(pidx, _pt)| {
                if !s.point_is_valid(pidx) {
                    return None;
                }
                let track_id = s.points[pidx].track_id;
                let track = &tracks[track_id];
                let obs: Vec<(usize, usize)> = track
                    .observations
                    .iter()
                    .filter(|(im, _)| s.cameras[*im].is_some())
                    .copied()
                    .collect();
                if obs.len() < 3 {
                    return None;
                }
                s.triangulate_track(track_id, &obs, features)
                    .and_then(|pt| {
                        let mut errs: Vec<f64> = Vec::new();
                        for &(im, kp) in &obs {
                            let cam = s.cameras[im].as_ref().unwrap();
                            let f = s.focal;
                            if let Some((u, v, _)) =
                                project_point(&cam.r, &cam.t, &pt, f, s.cx(), s.cy())
                            {
                                let kd = &features[im].keypoints[kp];
                                errs.push(
                                    ((u - kd.x as f64).powi(2) + (v - kd.y as f64).powi(2)).sqrt(),
                                );
                            }
                        }
                        if errs.is_empty() {
                            return None;
                        }
                        errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let median_err = errs[errs.len() / 2];
                        if median_err > COMPLETE_MAX_REPROJ_ERROR_PX {
                            None
                        } else {
                            Some(pt)
                        }
                    })
            })
            .collect();

        let mut changed = 0usize;
        for (pidx, opt) in results.into_iter().enumerate() {
            if let Some(pt) = opt {
                if (pt - self.points[pidx].xyz).norm() > 1e-6 {
                    self.points[pidx].xyz = pt;
                    changed += 1;
                }
            }
        }
        changed
    }

    fn merge_tracks(&mut self, tracks: &[Track], features: &[ImageFeatures]) -> usize {
        // 收集有效点并按 x 排序（保持「保留 x 较小者、合并 x 较大者」的确定性语义）。
        let mut order: Vec<usize> = (0..self.points.len())
            .filter(|&p| self.point_is_valid(p))
            .collect();
        if order.len() < 2 {
            return 0;
        }
        order.sort_by(|&a, &b| {
            self.points[a]
                .xyz
                .x
                .partial_cmp(&self.points[b].xyz.x)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // 空间阈值用「点到『坐标中位数点』的中位距离」。中位数点（x/y/z 分量各自取中位数）
        // 对离群点鲁棒：坏三角化会产出坐标 1e12 的野点，均值质心会被单个野点拉飞，把 med/thr
        // 放大到天文值（日志里 thr=3.4e10），网格单格塌缩整簇点 → cand 爆到 ~n²（百万级）。
        // 中位数点在野点 <50% 时始终落在稠密簇内，med 保持真实点间距量级。
        let n = order.len();
        // order 已按 x 升序排序，x 中位数直接取 order[n/2] 的点。
        let medx = self.points[order[n / 2]].xyz.x;
        let mut ys: Vec<f64> = order.iter().map(|&p| self.points[p].xyz.y).collect();
        let mut zs: Vec<f64> = order.iter().map(|&p| self.points[p].xyz.z).collect();
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let medp = Vector3::new(medx, ys[n / 2], zs[n / 2]);
        let mut dists: Vec<f64> = order
            .iter()
            .map(|&p| (self.points[p].xyz - medp).norm())
            .collect();
        dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = dists[n / 2];
        // 密度修正：med 是「场景尺度」（与点数无关），但近重复点间距随点数增多而缩小
        // （同一场景、点越多越密）。若阈值固定 med*0.05，阈值窗内的点对数按 n² 爆炸——
        // 单模型 ~15K 点时 cand 从数千涨到数千万、merge 步从 ~1s 涨到 ~140s（2026-12-11 实测）。
        // 按 1/√n 收缩阈值（2D 表面场景 cand ∝ n²·thr²，thr∝1/√n 使 cand 随 n 线性而非平方），
        // 基准 n0=2600（多模型子模型点数）处系数不变，多模型行为基本不变。
        let density = (2600.0 / n as f64).sqrt();
        let spatial_threshold = (med * 0.05 * density).max(1e-3);

        // 3D 空间哈希网格：按 cell=threshold 分桶，只比较同格及相邻 26 格，把近重复检测
        // 从 O(n²)（x 单轴扫掠在平铺航拍里阈值窗口内点极多）降到 O(n·k)。确定性：网格仅用于
        // 查找，外层遍历 x 序的 `order`、内层遍历桶内 x 序 Vec，与 HashMap 迭代顺序无关。
        let inv = 1.0 / spatial_threshold;
        // 网格原点用中位数点 medp 而非所有点的 min：坏三角化会产出坐标 ~1e11-1e12 甚至更极端的
        // 野点，把 min 拖到极端负值后，所有正常点的 ((q-lo)*inv) as i64 会饱和成 i64::MAX 并坍缩
        // 进同一格（重新触发 cand 爆炸），随后 ia+dx 越界 panic。medp 已按中位数算出，抗野点。
        let lo = medp;
        let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(n);
        for &p in &order {
            let q = self.points[p].xyz;
            let ix = ((q.x - lo.x) * inv) as i64;
            let iy = ((q.y - lo.y) * inv) as i64;
            let iz = ((q.z - lo.z) * inv) as i64;
            grid.entry((ix, iy, iz)).or_default().push(p);
        }
        // 每点在 x 序中的名次：只把「名次更大」的点并进「名次更小」的点（对应旧版 keep a / drop b）。
        let mut rank: Vec<usize> = vec![usize::MAX; self.points.len()];
        for (r, &p) in order.iter().enumerate() {
            rank[p] = r;
        }

        let mut merged = 0usize;
        let mut n_cand = 0usize;
        let mut n_shared = 0usize;
        for &a in &order {
            if !self.point_is_valid(a) {
                continue;
            }
            let qa = self.points[a].xyz;
            let ia = ((qa.x - lo.x) * inv) as i64;
            let ja = ((qa.y - lo.y) * inv) as i64;
            let ka = ((qa.z - lo.z) * inv) as i64;
            for dx in -1i64..=1 {
                for dy in -1i64..=1 {
                    for dz in -1i64..=1 {
                        let cell = match grid.get(&(
                            ia.saturating_add(dx),
                            ja.saturating_add(dy),
                            ka.saturating_add(dz),
                        )) {
                            Some(c) => c,
                            None => continue,
                        };
                        for &b in cell {
                            if rank[b] <= rank[a] {
                                continue; // 只并名次更大的点，且避免自比/重复
                            }
                            if !self.point_is_valid(b) {
                                continue;
                            }
                            let pa = self.points[a].xyz; // a 可能已被前面合并更新
                            let pb = self.points[b].xyz;
                            if (pa - pb).norm() > spatial_threshold {
                                continue;
                            }
                            n_cand += 1;
                            let ta = self.points[a].track_id;
                            let tb = self.points[b].track_id;
                            // 两 track 的 observations 均按 image 升序 → 双指针求交集 O(la+lb)，
                            // 替代旧版 O(la·log lb) 的逐项二分，结果逐位一致（是否共享任一图）。
                            let (oa, ob) = (&tracks[ta].observations, &tracks[tb].observations);
                            let (mut ia, mut ib) = (0usize, 0usize);
                            let mut shared = false;
                            while ia < oa.len() && ib < ob.len() {
                                match oa[ia].0.cmp(&ob[ib].0) {
                                    std::cmp::Ordering::Less => ia += 1,
                                    std::cmp::Ordering::Greater => ib += 1,
                                    std::cmp::Ordering::Equal => {
                                        shared = true;
                                        break;
                                    }
                                }
                            }
                            if shared {
                                n_shared += 1;
                                continue;
                            }

                            let la = tracks[ta].observations.len() as f64;
                            let lb = tracks[tb].observations.len() as f64;
                            let pm = (pa * la + pb * lb) / (la + lb);

                            let mut errs: Vec<f64> = Vec::new();
                            for &(im, kp) in tracks[ta]
                                .observations
                                .iter()
                                .chain(tracks[tb].observations.iter())
                            {
                                if let Some(cam) = &self.cameras[im] {
                                    let f = self.focal;
                                    if let Some((u, v, _)) =
                                        project_point(&cam.r, &cam.t, &pm, f, self.cx(), self.cy())
                                    {
                                        let kd = &features[im].keypoints[kp];
                                        errs.push(
                                            ((u - kd.x as f64).powi(2) + (v - kd.y as f64).powi(2))
                                                .sqrt(),
                                        );
                                    }
                                }
                            }
                            if errs.is_empty() {
                                continue;
                            }
                            errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            if errs[errs.len() / 2] > MERGE_MAX_REPROJ_ERROR_PX {
                                continue;
                            }

                            // always keep point `a`; drop `b` and remap its track to `a`
                            let drop_track = self.points[b].track_id;
                            self.points[a].xyz = pm;
                            self.track_to_point.insert(drop_track, a);
                            self.invalidate_point(b);
                            merged += 1;
                        }
                    }
                }
            }
        }
        println!(
            "        [merge-dbg] n={} thr={:.4} med={:.3} cand={} shared={} merged={}",
            n, spatial_threshold, med, n_cand, n_shared, merged
        );
        merged
    }

    // -----------------------------------------------------------------
    //  Filtering
    // -----------------------------------------------------------------
    fn filter_points3d(&mut self, tracks: &[Track], features: &[ImageFeatures]) -> usize {
        let cameras = &self.cameras;
        let focal = self.focal;
        let cx = self.cx();
        let cy = self.cy();
        let removed = AtomicUsize::new(0);

        self.points.par_iter_mut().for_each(|pt| {
            if pt.track_id == usize::MAX {
                return;
            }
            let track = &tracks[pt.track_id];
            let xyz = pt.xyz;

            let mut errs: Vec<f64> = Vec::new();
            let mut behind = 0usize;
            let mut reg_ims: Vec<usize> = Vec::new();
            for &(im, kp) in &track.observations {
                if cameras[im].is_none() {
                    continue;
                }
                reg_ims.push(im);
                let cam = cameras[im].as_ref().unwrap();
                let f = focal;
                match project_point(&cam.r, &cam.t, &xyz, f, cx, cy) {
                    Some((u, v, _)) => {
                        let kd = &features[im].keypoints[kp];
                        errs.push(((u - kd.x as f64).powi(2) + (v - kd.y as f64).powi(2)).sqrt());
                    }
                    None => behind += 1,
                }
            }

            let invalidate = |pt: &mut Point3D| {
                pt.track_id = usize::MAX;
                pt.xyz = Vector3::zeros();
                pt.error = f64::MAX;
                removed.fetch_add(1, Ordering::Relaxed);
            };

            let valid_obs = errs.len();
            if valid_obs < 2 {
                invalidate(pt);
                return;
            }

            errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median_err = errs[errs.len() / 2];
            pt.error = median_err;

            if behind > valid_obs {
                invalidate(pt);
                return;
            }

            if reg_ims.len() >= 2 {
                let c0 = cameras[reg_ims[0]].as_ref().unwrap();
                let c1 = cameras[reg_ims[1]].as_ref().unwrap();
                let angle = calc_triangulation_angle(&c0.r, &c0.t, &c1.r, &c1.t, &xyz);
                if angle < FILTER_MIN_TRI_ANGLE_DEG.to_radians() {
                    invalidate(pt);
                    return;
                }
            }

            if median_err > FILTER_MAX_REPROJ_ERROR_PX * 2.0 {
                invalidate(pt);
            }
        });

        let removed = removed.into_inner();
        if removed > 0 {
            self.rebuild_track_to_point();
        }
        removed
    }

    fn filter_negative_depth(&mut self, tracks: &[Track]) -> usize {
        let mut removed = 0usize;
        for pidx in 0..self.points.len() {
            if self.points[pidx].track_id == usize::MAX {
                continue;
            }
            let track_id = self.points[pidx].track_id;
            let track = &tracks[track_id];
            let pt = self.points[pidx].xyz;
            let mut negative = 0usize;
            let mut total = 0usize;
            for &(im, _) in &track.observations {
                if let Some(cam) = &self.cameras[im] {
                    total += 1;
                    if (cam.r * pt + cam.t).z <= 1e-8 {
                        negative += 1;
                    }
                }
            }
            if negative > 0 && negative > total / 2 {
                self.invalidate_point(pidx);
                removed += 1;
            }
        }
        if removed > 0 {
            self.rebuild_track_to_point();
        }
        removed
    }

    fn filter_frames(&mut self, _tracks: &[Track]) -> usize {
        // 共享焦距后不再有「逐相机焦距跑飞」的坏帧检测：所有相机共用一个自标定焦距，
        // 焦距异常由 BA 的焦距上下限约束（MIN/MAX_FOCAL_LENGTH_RATIO）统一管控。
        0
    }

    fn update_point_errors(&mut self, tracks: &[Track], features: &[ImageFeatures]) {
        let cameras = &self.cameras;
        let focal = self.focal;
        let cx = self.cx();
        let cy = self.cy();
        self.points.par_iter_mut().for_each(|pt| {
            if pt.track_id == usize::MAX {
                return;
            }
            let track = &tracks[pt.track_id];
            let xyz = pt.xyz;
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for &(im, kp) in &track.observations {
                if let Some(cam) = &cameras[im] {
                    let f = focal;
                    if let Some((u, v, _)) = project_point(&cam.r, &cam.t, &xyz, f, cx, cy) {
                        let kd = &features[im].keypoints[kp];
                        sum += ((u - kd.x as f64).powi(2) + (v - kd.y as f64).powi(2)).sqrt();
                        cnt += 1;
                    }
                }
            }
            pt.error = if cnt > 0 { sum / cnt as f64 } else { f64::MAX };
        });
    }

    // -----------------------------------------------------------------
    //  Bundle adjustment (local / global)
    // -----------------------------------------------------------------
    fn adjust_global_bundle(
        &mut self,
        tracks: &[Track],
        features: &[ImageFeatures],
        loss: LossType,
        max_iterations: usize,
    ) {
        self.adjust_global_bundle_fixed(tracks, features, loss, max_iterations, None);
    }

    fn adjust_global_bundle_fixed(
        &mut self,
        tracks: &[Track],
        features: &[ImageFeatures],
        loss: LossType,
        max_iterations: usize,
        fixed_cam: Option<usize>,
    ) {
        let t_fnd = Instant::now();
        self.filter_negative_depth(tracks);
        let t_fnd = t_fnd.elapsed().as_secs_f64();
        let active = self.registered_images();
        if active.is_empty() {
            return;
        }
        if active.len() >= 20 {
            println!(
                "        [fnd-dbg] filter_negative_depth {:.1}s (active {})",
                t_fnd,
                active.len()
            );
        }
        let fixed = match fixed_cam {
            Some(fc) => vec![fc],
            None => vec![active[0]],
        };
        bundle_adjust(
            self,
            tracks,
            features,
            &active,
            &fixed,
            loss,
            max_iterations,
        );
    }

    fn find_local_bundle(&self, tracks: &[Track], img: usize, num: usize) -> Vec<usize> {
        let registered = self.registered_images();
        let mut scores: Vec<(usize, usize)> = registered
            .into_par_iter()
            .filter(|&other| other != img)
            .map(|other| {
                let mut shared = 0usize;
                for (tid, _pidx) in &self.track_to_point {
                    let track = &tracks[*tid];
                    let in_a = track
                        .observations
                        .binary_search_by_key(&img, |&(im, _)| im)
                        .is_ok();
                    let in_b = track
                        .observations
                        .binary_search_by_key(&other, |&(im, _)| im)
                        .is_ok();
                    if in_a && in_b {
                        shared += 1;
                    }
                }
                (shared, other)
            })
            .collect();
        scores.sort_by(|a, b| b.0.cmp(&a.0));
        let mut local = vec![img];
        for (_, o) in scores.into_iter().take(num - 1) {
            local.push(o);
        }
        local
    }

    fn adjust_local_bundle(&mut self, tracks: &[Track], features: &[ImageFeatures], img: usize) {
        let local = self.find_local_bundle(tracks, img, BA_LOCAL_NUM_IMAGES);
        if local.len() < 3 {
            return;
        }
        let anchor = *local.iter().min().unwrap();
        let fixed = vec![anchor];
        bundle_adjust(
            self,
            tracks,
            features,
            &local,
            &fixed,
            LossType::SoftL1,
            BA_LOCAL_MAX_ITERATIONS,
        );
    }

    fn iterative_refinement(
        &mut self,
        tracks: &[Track],
        features: &[ImageFeatures],
        global: bool,
        img: Option<usize>,
    ) {
        let (mut t_ba, mut t_complete, mut t_merge, mut t_filter) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut rounds = 0usize;
        for _ in 0..MAX_REFINEMENTS {
            rounds += 1;
            let before = self
                .points
                .iter()
                .filter(|p| p.track_id != usize::MAX)
                .count();
            let t = Instant::now();
            if global {
                self.adjust_global_bundle(
                    tracks,
                    features,
                    LossType::SoftL1,
                    BA_GLOBAL_MAX_ITERATIONS,
                );
            } else if let Some(i) = img {
                self.adjust_local_bundle(tracks, features, i);
            }
            t_ba += t.elapsed().as_secs_f64();
            let t = Instant::now();
            self.complete_tracks(tracks, features);
            t_complete += t.elapsed().as_secs_f64();
            let t = Instant::now();
            self.merge_tracks(tracks, features);
            t_merge += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let removed = self.filter_points3d(tracks, features);
            t_filter += t.elapsed().as_secs_f64();
            let after = self
                .points
                .iter()
                .filter(|p| p.track_id != usize::MAX)
                .count();
            let change = (before as f64 - after as f64).abs() / before.max(1) as f64;
            if removed == 0 && change < MAX_REFINEMENT_CHANGE {
                break;
            }
        }
        println!(
            "      [ref-dbg]{} {} rounds: ba {:.1}s complete {:.1}s merge {:.1}s filter {:.1}s",
            if global { " [global]" } else { "" },
            rounds,
            t_ba,
            t_complete,
            t_merge,
            t_filter
        );
    }
}

// ---------------------------------------------------------------------
//  Bundle adjustment core (Schur-complement Levenberg-Marquardt)
// ---------------------------------------------------------------------
// BA 相机块维度：旋转 3 + 平移 3（共享焦距为独立标量参数，见 bundle_adjust）。
type BaCam = na::SMatrix<f64, 6, 6>;
type BaCamVec = na::SVector<f64, 6>;
type BaCamPoint = na::SMatrix<f64, 6, 3>;

/// 解分块稀疏 SPD 系统 S x = b：对角块在 `sdiag`（nc 个 6×6），下三角非零块在
/// `soff`（键 (i,j) 满足 i>j）。左看稀疏 Cholesky，自然消元顺序，单线程——固定遍历
/// 返回 None 表示矩阵非正定（调用方应加大阻尼 λ）。
// 相机系统 S_cc（nc×nc 个 6×6 块）的稠密 Cholesky 求解。实测 nc=101 时块稀疏 Cholesky
// Schur 补几乎稠密，且矩阵较小（606×606）。nalgebra 的 DMatrix Cholesky 每迭代实测
// ~0.4-0.5s（缓存不友好 + 泛型开销），改用扁平行主序 Vec<f64> 手写 in-place 下三角
// Cholesky（~0.01-0.02s/iter）。soff 的键始终是 (hi,lo) 且 hi>lo（Schur 补里取 max/min），
// 这里按对称写入下三角（L·Lᵀ 只读下三角）。同一次迭代 rhs_c 与 scf 两个右端共享同一个分解。
fn solve_dense_cholesky(
    sdiag: &[BaCam],
    soff: &BTreeMap<(usize, usize), BaCam>,
    b1: &[BaCamVec],
    b2: &[BaCamVec],
) -> Option<(Vec<BaCamVec>, Vec<BaCamVec>)> {
    let nc = sdiag.len();
    let n = 6 * nc;
    // 扁平行主序，只填充下三角 (j<=i)；上三角保持 0。
    let mut a = vec![0.0f64; n * n];
    for ci in 0..nc {
        for r in 0..6 {
            for c in 0..6 {
                a[(6 * ci + r) * n + (6 * ci + c)] = sdiag[ci][(r, c)];
            }
        }
    }
    for (&(hi, lo), blk) in soff {
        for r in 0..6 {
            for c in 0..6 {
                let v = blk[(r, c)];
                a[(6 * hi + r) * n + (6 * lo + c)] = v;
            }
        }
    }
    // in-place 下三角 Cholesky：a[i][j] 存 L（j<=i），i==j 存对角线。
    // 内层是两行点积（606³/3≈74M flops），Vec 下标索引会带边界检查 + 每次重算 i*n/k，
    // 用裸指针显式基址提升 + 连续访问，让编译器去掉边界检查并向量化（约 3-5x）。
    // unsafe 仅限这段自包含核：a 是本地 Vec，i/j/k 有界，指针始终落在 [0, n*n) 内。
    let ptr = a.as_mut_ptr();
    for i in 0..n {
        let base_i = unsafe { ptr.add(i * n) };
        for j in 0..=i {
            let base_j = unsafe { ptr.add(j * n) };
            let mut sum = unsafe { *base_i.add(j) };
            for k in 0..j {
                unsafe {
                    sum -= *base_i.add(k) * *base_j.add(k);
                }
            }
            if i == j {
                if !(sum > 0.0) {
                    return None; // 非正定 → 让调用方 lambda*=3 重试
                }
                unsafe { *base_i.add(j) = sum.sqrt() };
            } else {
                unsafe { *base_i.add(j) = sum / *base_j.add(j) };
            }
        }
    }
    // 前代 L·y=b + 回代 Lᵀ·x=y，两个右端复用同一个 L。
    let solve = |a: &[f64], b: &[BaCamVec]| -> Vec<BaCamVec> {
        let mut x = vec![0.0f64; n];
        for ci in 0..nc {
            for r in 0..6 {
                x[6 * ci + r] = b[ci][r];
            }
        }
        for i in 0..n {
            let mut s = x[i];
            for k in 0..i {
                s -= a[i * n + k] * x[k];
            }
            x[i] = s / a[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for k in (i + 1)..n {
                s -= a[k * n + i] * x[k];
            }
            x[i] = s / a[i * n + i];
        }
        let mut out = vec![BaCamVec::zeros(); nc];
        for ci in 0..nc {
            for r in 0..6 {
                out[ci][r] = x[6 * ci + r];
            }
        }
        out
    };
    let y = solve(&a, b1);
    let z = solve(&a, b2);
    Some((y, z))
}

fn bundle_adjust(
    sfm: &mut Sfm,
    tracks: &[Track],
    features: &[ImageFeatures],
    active_cams: &[usize],
    fixed_cams: &[usize],
    loss: LossType,
    max_iterations: usize,
) {
    let nc = active_cams.len();
    if nc < 2 {
        return;
    }
    // 外层墙钟计时：用来核对 [ref-dbg] 的 ba 计时与 [ba-dbg] 各子阶段之和是否一致，
    // 定位子阶段之外（filter_negative_depth / pts 装配 / 循环内未计时的琐碎段）隐藏的耗时。
    let t_ba_wall = Instant::now();

    let mut cam_block: Vec<Option<usize>> = vec![None; sfm.num_images];
    for (ci, &im) in active_cams.iter().enumerate() {
        cam_block[im] = Some(ci);
    }
    let mut fixed = vec![false; nc];
    for &fim in fixed_cams {
        if let Some(ci) = cam_block[fim] {
            fixed[ci] = true;
        }
    }

    let mut pts: Vec<usize> = Vec::new();
    for (pidx, pt) in sfm.points.iter().enumerate() {
        if pt.track_id == usize::MAX {
            continue;
        }
        if !pt.xyz.x.is_finite() || !pt.xyz.y.is_finite() || !pt.xyz.z.is_finite() {
            continue;
        }
        let track = &tracks[pt.track_id];
        let cnt = track
            .observations
            .iter()
            .filter(|(im, _)| cam_block[*im].is_some())
            .count();
        if cnt >= 2 {
            pts.push(pidx);
        }
    }
    let np = pts.len();
    if np == 0 {
        return;
    }
    let cx = sfm.cx();
    let cy = sfm.cy();

    let mut lambda = 1e-6f64;
    let mut best_cost = f64::MAX;
    let mut tiny_steps = 0usize;

    let mut n_iters = 0usize;
    // 性能埋点：全局 BA 四大阶段累计耗时，用来定位 ~2.6s/iter 花在哪。
    let mut t_jac = 0.0f64;
    let mut t_schur = 0.0f64;
    let mut t_chol = 0.0f64;
    let mut t_update = 0.0f64;
    let mut nobs_out = 0usize;
    let mut t_loop_total = 0.0f64;
    let mut t_prior_acc = 0.0f64;
    for _it in 0..max_iterations {
        n_iters += 1;
        let t_loop = Instant::now();
        // 每相机 6 参数（旋转 3 + 平移 3）；焦距为共享标量。
        let mut u = vec![BaCam::zeros(); nc];
        let mut uf_c = vec![BaCamVec::zeros(); nc]; // Jcᵀ Jf（6×1）
        let mut uf = 0.0f64; // Jfᵀ Jf
        let mut ec = vec![BaCamVec::zeros(); nc];
        let mut ef = 0.0f64; // Jfᵀ r
        let mut point_cams: Vec<Vec<(usize, BaCamPoint)>> = Vec::with_capacity(np);
        let mut wfp: Vec<na::SVector<f64, 3>> = Vec::with_capacity(np); // Jfᵀ Jp（1×3，按列存）
        let mut vpinv: Vec<na::SMatrix<f64, 3, 3>> = Vec::with_capacity(np);
        let mut ep: Vec<na::SVector<f64, 3>> = Vec::with_capacity(np);
        let mut total_cost = 0.0f64;
        let mut nobs = 0usize;

        let t0 = Instant::now();
        {
            let sfm_ro: &Sfm = sfm;
            let nblk = BA_PAR_BLOCKS.min(np).max(1);
            let chunk = (np + nblk - 1) / nblk;
            let blocks: Vec<(usize, usize)> = (0..nblk)
                .map(|b| {
                    let s = (b * chunk).min(np);
                    let e = ((b + 1) * chunk).min(np);
                    (s, e)
                })
                .collect();
            let partials: Vec<_> = blocks
                .into_par_iter()
                .map(|(s, e)| {
                    let mut bu = vec![BaCam::zeros(); nc];
                    let mut bufc = vec![BaCamVec::zeros(); nc];
                    let mut bec = vec![BaCamVec::zeros(); nc];
                    let mut buf = 0.0f64;
                    let mut bef = 0.0f64;
                    let mut bcost = 0.0f64;
                    let mut bnobs = 0usize;
                    let mut bpc: Vec<Vec<(usize, BaCamPoint)>> = Vec::with_capacity(e - s);
                    let mut bwfp: Vec<na::SVector<f64, 3>> = Vec::with_capacity(e - s);
                    let mut bvp: Vec<na::SMatrix<f64, 3, 3>> = Vec::with_capacity(e - s);
                    let mut bep: Vec<na::SVector<f64, 3>> = Vec::with_capacity(e - s);
                    for &pidx in &pts[s..e] {
                        let pt = sfm_ro.points[pidx].xyz;
                        let track = &tracks[sfm_ro.points[pidx].track_id];
                        let mut pc: Vec<(usize, BaCamPoint)> = Vec::new();
                        let mut acc_wfp = na::SVector::<f64, 3>::zeros();
                        let mut acc_vp = na::SMatrix::<f64, 3, 3>::zeros();
                        let mut acc_ep = na::SVector::<f64, 3>::zeros();
                        for &(im, kp) in &track.observations {
                            let ci = match cam_block[im] {
                                Some(ci) => ci,
                                None => continue,
                            };
                            let cam = sfm_ro.cameras[im].as_ref().unwrap();
                            let f = sfm_ro.focal;
                            let xc = cam.r * pt + cam.t;
                            let z = xc.z.max(1e-2);
                            let zi = 1.0 / z;
                            let up = f * xc.x * zi + cx;
                            let vp = f * xc.y * zi + cy;
                            let kd = &features[im].keypoints[kp];
                            let ex = up - kd.x as f64;
                            let ey = vp - kd.y as f64;
                            let e2 = ex * ex + ey * ey;
                            let w = loss.weight(e2);
                            bcost += 0.5 * w * e2;
                            bnobs += 1;

                            let du = (f * zi, 0.0, -f * xc.x * zi * zi);
                            let dv = (0.0, f * zi, -f * xc.y * zi * zi);
                            let sk = skew_symmetric(&(cam.r * pt));
                            let mut jc = na::SMatrix::<f64, 2, 6>::zeros();
                            for k in 0..3 {
                                let col = sk.column(k);
                                jc[(0, k)] = -(du.0 * col.x + du.1 * col.y + du.2 * col.z);
                                jc[(1, k)] = -(dv.0 * col.x + dv.1 * col.y + dv.2 * col.z);
                            }
                            jc[(0, 3)] = du.0;
                            jc[(0, 4)] = du.1;
                            jc[(0, 5)] = du.2;
                            jc[(1, 3)] = dv.0;
                            jc[(1, 4)] = dv.1;
                            jc[(1, 5)] = dv.2;
                            let jf = na::SVector::<f64, 2>::new(xc.x * zi, xc.y * zi);

                            let mut jp = na::SMatrix::<f64, 2, 3>::zeros();
                            let r = &cam.r;
                            jp[(0, 0)] = du.0 * r[(0, 0)] + du.1 * r[(1, 0)] + du.2 * r[(2, 0)];
                            jp[(0, 1)] = du.0 * r[(0, 1)] + du.1 * r[(1, 1)] + du.2 * r[(2, 1)];
                            jp[(0, 2)] = du.0 * r[(0, 2)] + du.1 * r[(1, 2)] + du.2 * r[(2, 2)];
                            jp[(1, 0)] = dv.0 * r[(0, 0)] + dv.1 * r[(1, 0)] + dv.2 * r[(2, 0)];
                            jp[(1, 1)] = dv.0 * r[(0, 1)] + dv.1 * r[(1, 1)] + dv.2 * r[(2, 1)];
                            jp[(1, 2)] = dv.0 * r[(0, 2)] + dv.1 * r[(1, 2)] + dv.2 * r[(2, 2)];

                            let res = na::SVector::<f64, 2>::new(w * ex, w * ey);
                            let wp = jc.transpose() * jp * w;
                            bu[ci] += jc.transpose() * jc * w;
                            bufc[ci] += jc.transpose() * jf * w;
                            buf += jf.dot(&jf) * w;
                            bec[ci] += jc.transpose() * res;
                            bef += jf.dot(&res);
                            pc.push((ci, wp));
                            for rc in 0..3 {
                                acc_wfp[rc] += (jf[0] * jp[(0, rc)] + jf[1] * jp[(1, rc)]) * w;
                            }
                            acc_vp += jp.transpose() * jp * w;
                            acc_ep += jp.transpose() * res;
                        }
                        bpc.push(pc);
                        bwfp.push(acc_wfp);
                        bvp.push(acc_vp);
                        bep.push(acc_ep);
                    }
                    (bu, bufc, bec, buf, bef, bcost, bnobs, bpc, bwfp, bvp, bep)
                })
                .collect();

            for (bu, bufc, bec, buf, bef, bcost, bnobs, bpc, bwfp_b, bvp_b, bep_b) in partials {
                for ci in 0..nc {
                    u[ci] += bu[ci];
                    uf_c[ci] += bufc[ci];
                    ec[ci] += bec[ci];
                }
                uf += buf;
                ef += bef;
                total_cost += bcost;
                nobs += bnobs;
                point_cams.extend(bpc);
                wfp.extend(bwfp_b);
                vpinv.extend(bvp_b);
                ep.extend(bep_b);
            }
        }
        t_jac += t0.elapsed().as_secs_f64();
        nobs_out = nobs;
        let t_prior = Instant::now();

        // GPS 软先验：把带 GPS 的相机中心拉向其 ENU 目标（米）。只在 sfm.gps_enu 有值时
        // 生效——grow/merge 阶段子模型该字段为全 None，不会干扰脆弱的增量重建。先验只进
        // 法方程（u/ec）塑形步长方向，不参与下方 new_cost 的接受判断：接受仍以重投影误差
        // 为准，避免 GPS 压过观测数据。
        if sfm.gps_enu.iter().any(|g| g.is_some()) {
            let wx = 1.0 / (GPS_PRIOR_SIGMA_XY_M * GPS_PRIOR_SIGMA_XY_M);
            let wy = 1.0 / (GPS_PRIOR_SIGMA_XY_M * GPS_PRIOR_SIGMA_XY_M);
            let wz = 1.0 / (GPS_PRIOR_SIGMA_Z_M * GPS_PRIOR_SIGMA_Z_M);
            for ci in 0..nc {
                let im = active_cams[ci];
                let Some(g) = sfm.gps_enu[im] else { continue; };
                let cam = sfm.cameras[im].as_ref().unwrap();
                // 相机中心 C = -R^T t；dC/dw = -R^T skew(t)，dC/dt = -R^T，dC/df = 0
                let center = camera_center(&cam.r, &cam.t);
                let rg = center - g;
                let rt = cam.r.transpose();
                let jw = -rt * skew_symmetric(&cam.t);
                let jt = -rt;
                let mut jg = na::SMatrix::<f64, 3, 6>::zeros();
                for r in 0..3 {
                    for c in 0..3 {
                        jg[(r, c)] = jw[(r, c)];
                        jg[(r, 3 + c)] = jt[(r, c)];
                    }
                }
                let wr = na::Vector3::new(wx * rg.x, wy * rg.y, wz * rg.z);
                for r in 0..6 {
                    for c in 0..6 {
                        let mut acc = 0.0f64;
                        for k in 0..3 {
                            let wk = if k == 0 {
                                wx
                            } else if k == 1 {
                                wy
                            } else {
                                wz
                            };
                            acc += jg[(k, r)] * jg[(k, c)] * wk;
                        }
                        u[ci][(r, c)] += acc;
                    }
                    let mut acc = 0.0f64;
                    for k in 0..3 {
                        acc += jg[(k, r)] * wr[k];
                    }
                    ec[ci][r] += acc;
                }
            }
        }

        // 姿态软先验：把相机旋转拉向 XMP 姿态（ENU 世界系）。同 GPS 先验：只在 att_r 有值时
        // 生效、只进法方程不进接受判断。残差 r = so3_log(R_i R_t^T)（世界帧，弧度），一阶 J≈I，
        // 权重按每轴 σ（σ 来自 XMP 精度字段）。
        if sfm.att_r.iter().any(|r| r.is_some()) {
            for ci in 0..nc {
                let im = active_cams[ci];
                let Some(rt_target) = sfm.att_r[im] else { continue; };
                let Some(sigma) = sfm.att_sigma[im] else { continue; };
                let cam = sfm.cameras[im].as_ref().unwrap();
                let r = so3_log(&(cam.r * rt_target.transpose()));
                let wx = 1.0 / (sigma.x * sigma.x).max(1e-6);
                let wy = 1.0 / (sigma.y * sigma.y).max(1e-6);
                let wz = 1.0 / (sigma.z * sigma.z).max(1e-6);
                for k in 0..3 {
                    let w = if k == 0 {
                        wx
                    } else if k == 1 {
                        wy
                    } else {
                        wz
                    };
                    u[ci][(k, k)] += w;
                    ec[ci][k] += w * r[k];
                }
            }
        }

        let cost = total_cost / nobs.max(1) as f64;
        if _it == 0 {
            best_cost = cost;
        }

        // 逐点 3×3 求逆，无跨点依赖 → 并行安全且逐位一致（每个元素是输入的纯函数）。
        // 手写伴随矩阵求逆替代 nalgebra 通用 try_inverse：后者走 LU/高斯消元，在 3×3 上
        // ~20µs/次（np≈2.6 万点 × 每轮 150 次迭代会放大成几百秒）。closed-form adjugate/det
        // 无分配、~50ns。det 阈值只拦截数值奇异的 Gram 矩阵（与旧 None→zeros 语义一致）。
        //
        // LM 阻尼也加到点块对角线上再求逆：Vp_damped = Vp + λ·max(|diag(Vp)|, eps)·I。
        // 平铺航拍下不少点 Gram 矩阵近奇异（只被 2-3 个近共线视角看到），裸逆 Vp⁻¹ 会让
        // Schur 补 U - W·Vp⁻¹·Wᵀ 非正定 → 触发 ~20% 迭代 Cholesky 失败（[ba-dbg] rest 为负
        // 的那部分，浪费 jac+schur）。加阻尼后 Vp 恒正定，与相机块阻尼同为标准 LM 做法。
        vpinv.par_iter_mut().for_each(|m| {
            m[(0, 0)] += lambda * m[(0, 0)].abs().max(1e-6);
            m[(1, 1)] += lambda * m[(1, 1)].abs().max(1e-6);
            m[(2, 2)] += lambda * m[(2, 2)].abs().max(1e-6);
            let a = m[(0, 0)];
            let b = m[(0, 1)];
            let c = m[(0, 2)];
            let d = m[(1, 0)];
            let e = m[(1, 1)];
            let f = m[(1, 2)];
            let g = m[(2, 0)];
            let h = m[(2, 1)];
            let i = m[(2, 2)];
            let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
            if det.abs() < 1e-12 {
                *m = na::SMatrix::<f64, 3, 3>::zeros();
            } else {
                let idet = 1.0 / det;
                let mut o = na::SMatrix::<f64, 3, 3>::zeros();
                o[(0, 0)] = (e * i - f * h) * idet;
                o[(0, 1)] = (c * h - b * i) * idet;
                o[(0, 2)] = (b * f - c * e) * idet;
                o[(1, 0)] = (f * g - d * i) * idet;
                o[(1, 1)] = (a * i - c * g) * idet;
                o[(1, 2)] = (c * d - a * f) * idet;
                o[(2, 0)] = (d * h - e * g) * idet;
                o[(2, 1)] = (b * g - a * h) * idet;
                o[(2, 2)] = (a * e - b * d) * idet;
                *m = o;
            }
        });

        // Schur 补：相机块（6×6，稀疏）+ 相机-焦距耦合（6×1）+ 焦距标量。
        let mut sdiag: Vec<BaCam> = u.clone();
        let mut scf: Vec<BaCamVec> = uf_c.clone();
        let mut sff = uf;
        let mut esc: Vec<BaCamVec> = ec.clone();
        let mut esf = ef;
        let mut soff: BTreeMap<(usize, usize), BaCam> = BTreeMap::new();

        // Schur 补并行化：同装配，固定块数、块内正累积、按块序归约（BTreeMap 逐键按序合并）。
        t_prior_acc += t_prior.elapsed().as_secs_f64();
        let t1 = Instant::now();
        {
            let nblk = BA_PAR_BLOCKS.min(np).max(1);
            let chunk = (np + nblk - 1) / nblk;
            let blocks: Vec<(usize, usize)> = (0..nblk)
                .map(|b| {
                    let s = (b * chunk).min(np);
                    let e = ((b + 1) * chunk).min(np);
                    (s, e)
                })
                .collect();
            let partials: Vec<_> = blocks
                .into_par_iter()
                .map(|(s, e)| {
                    let mut besc = vec![BaCamVec::zeros(); nc];
                    let mut bsdiag = vec![BaCam::zeros(); nc];
                    let mut bscf = vec![BaCamVec::zeros(); nc];
                    let mut besf = 0.0f64;
                    let mut bsff = 0.0f64;
                    let mut bsoff: BTreeMap<(usize, usize), BaCam> = BTreeMap::new();
                    for pi in s..e {
                        let vinv = vpinv[pi];
                        let epi = ep[pi];
                        let wf = wfp[pi];
                        let list = &point_cams[pi];
                        for &(ci, wpa) in list {
                            let wv = wpa * vinv; // 6×3，每观测只算一次，避免 3 次重复
                            besc[ci] += wv * epi;
                            bsdiag[ci] += wv * wpa.transpose();
                            bscf[ci] += wv * wf;
                        }
                        besf += (wf.transpose() * vinv * epi)[(0, 0)];
                        bsff += (wf.transpose() * vinv * wf)[(0, 0)];
                        for a in 0..list.len() {
                            let (ci, wpa) = list[a];
                            for b in (a + 1)..list.len() {
                                let (cj, wpb) = list[b];
                                let (hi, lo, w_hi, w_lo) = if ci > cj {
                                    (ci, cj, wpa, wpb)
                                } else {
                                    (cj, ci, wpb, wpa)
                                };
                                let e = bsoff.entry((hi, lo)).or_insert(BaCam::zeros());
                                *e += w_hi * vinv * w_lo.transpose();
                            }
                        }
                    }
                    (besc, bsdiag, bscf, besf, bsff, bsoff)
                })
                .collect();
            for (besc, bsdiag, bscf, besf, bsff, bsoff) in partials {
                for ci in 0..nc {
                    esc[ci] -= besc[ci];
                    sdiag[ci] -= bsdiag[ci];
                    scf[ci] -= bscf[ci];
                }
                esf -= besf;
                sff -= bsff;
                for ((hi, lo), blk) in bsoff {
                    let e = soff.entry((hi, lo)).or_insert(BaCam::zeros());
                    *e -= blk;
                }
            }
        }
        t_schur += t1.elapsed().as_secs_f64();

        // 固定相机：对角块抬高、右端清零（保留与其他相机的耦合，维持其对约束的贡献）。
        for ci in 0..nc {
            if fixed[ci] {
                sdiag[ci] = BaCam::identity() * 1e10;
                esc[ci] = BaCamVec::zeros();
            }
        }
        // 有 EXIF 焦距先验：焦距维度固定。
        if sfm.has_prior_focal {
            sff = 1e10;
            esf = 0.0;
        }

        // 阻尼（LM）。
        for ci in 0..nc {
            for d in 0..6 {
                sdiag[ci][(d, d)] += lambda * sdiag[ci][(d, d)].abs().max(1e-6);
            }
        }
        sff += lambda * sff.abs().max(1e-6);

        // 相机系统稠密 Cholesky 求解：S_cc 用稠密分解，焦距经 Schur 补标量解出。
        // 同一次迭代里 rhs_c 与 scf 两个右端共享同一个分解。
        let rhs_c: Vec<BaCamVec> = (0..nc).map(|ci| -esc[ci]).collect();
        let t2 = Instant::now();
        let (y, z) = match solve_dense_cholesky(&sdiag, &soff, &rhs_c, &scf) {
            Some(v) => v,
            None => {
                lambda *= 3.0;
                continue;
            }
        };
        t_chol += t2.elapsed().as_secs_f64();
        let mut scfy = 0.0;
        let mut scfz = 0.0;
        for ci in 0..nc {
            scfy += scf[ci].dot(&y[ci]);
            scfz += scf[ci].dot(&z[ci]);
        }
        let denom = sff - scfz;
        if denom.abs() < 1e-12 {
            lambda *= 3.0;
            continue;
        }
        let df = (-esf - scfy) / denom;
        let delta_c: Vec<BaCamVec> = (0..nc).map(|ci| y[ci] - z[ci] * df).collect();

        let t3 = Instant::now();
        let backup_cams: Vec<CameraPose> = active_cams
            .iter()
            .map(|&im| sfm.cameras[im].clone().unwrap())
            .collect();
        let backup_focal = sfm.focal;
        let backup_pts: Vec<Vector3<f64>> = pts.iter().map(|&pidx| sfm.points[pidx].xyz).collect();

        for ci in 0..nc {
            if fixed[ci] {
                continue;
            }
            let im = active_cams[ci];
            let cam = sfm.cameras[im].as_mut().unwrap();
            let dw = Vector3::new(delta_c[ci][0], delta_c[ci][1], delta_c[ci][2]);
            let dt = Vector3::new(delta_c[ci][3], delta_c[ci][4], delta_c[ci][5]);
            cam.r = so3_exp(&dw) * cam.r;
            cam.t += dt;
        }
        // 共享焦距自标定：无 EXIF 先验时更新，并限制在合理范围内防止发散。
        if !sfm.has_prior_focal {
            let f = sfm.focal;
            sfm.focal =
                (f + df).clamp(f * MIN_FOCAL_LENGTH_RATIO, f * MAX_FOCAL_LENGTH_RATIO);
        }

        // 点更新：dp[pi] = Σ_c W_cᵀ δc + wfᵀ δf，然后 corr = Vp⁻¹(-ep - dp)。
        let mut dp = vec![na::SVector::<f64, 3>::zeros(); np];
        for pi in 0..np {
            let mut acc = na::SVector::<f64, 3>::zeros();
            for &(ci, wpa) in &point_cams[pi] {
                acc += wpa.transpose() * delta_c[ci];
            }
            acc += wfp[pi] * df;
            dp[pi] = acc;
        }
        for pi in 0..np {
            let pidx = pts[pi];
            let mut corr = na::SVector::<f64, 3>::zeros();
            for r in 0..3 {
                for c in 0..3 {
                    corr[r] += vpinv[pi][(r, c)] * (-ep[pi][c] - dp[pi][c]);
                }
            }
            sfm.points[pidx].xyz += Vector3::new(corr[0], corr[1], corr[2]);
        }

        // new_cost 是对全部观测的又一次重投影（与 Jacobian 同为 O(nobs)），旧版单线程串行，
        // 大模型全局 BA 里 ~0.1s/iter、几百秒量级。改成与 Jacobian/Schur 相同的定块并行 +
        // 按块序归约，跨机器逐位一致。
        let nblk_c = BA_PAR_BLOCKS.min(np).max(1);
        let chunk_c = (np + nblk_c - 1) / nblk_c;
        let sfm_ro: &Sfm = sfm;
        let cost_blocks: Vec<(f64, usize)> = (0..nblk_c)
            .into_par_iter()
            .map(|b| {
                let s = (b * chunk_c).min(np);
                let e = ((b + 1) * chunk_c).min(np);
                let mut bcost = 0.0f64;
                let mut bnn = 0usize;
                for &pidx in &pts[s..e] {
                    let pt = sfm_ro.points[pidx].xyz;
                    let track = &tracks[sfm_ro.points[pidx].track_id];
                    for &(im, kp) in &track.observations {
                        if cam_block[im].is_none() {
                            continue;
                        }
                        let cam = sfm_ro.cameras[im].as_ref().unwrap();
                        let f = sfm_ro.focal;
                        let xc = cam.r * pt + cam.t;
                        let z = xc.z.max(1e-2);
                        let up = f * xc.x / z + cx;
                        let vp = f * xc.y / z + cy;
                        let kd = &features[im].keypoints[kp];
                        let e2 = (up - kd.x as f64).powi(2) + (vp - kd.y as f64).powi(2);
                        bcost += 0.5 * loss.weight(e2) * e2;
                        bnn += 1;
                    }
                }
                (bcost, bnn)
            })
            .collect();
        let mut new_cost = 0.0f64;
        let mut nn = 0usize;
        for (bc, bn) in cost_blocks {
            new_cost += bc;
            nn += bn;
        }
        let new_cost = new_cost / nn.max(1) as f64;
        t_update += t3.elapsed().as_secs_f64();

        if new_cost < best_cost {
            // 收敛判据：代价相对下降可忽略时提前退出。原先的 `lambda < 1e-12` break 因
            // 下面 `.max(1e-12)` 夹死而永远为假（死代码），导致每次 BA 都跑满 400 轮，
            // 大模型全局 BA 放大成数小时。改为按相对代价下降判断，并要求连续两轮都几乎
            // 不再下降（避免 LM 首轮因阻尼偏大只走一小步就被误判收敛）。
            let rel_improve = (best_cost - new_cost) / best_cost.max(1e-12);
            best_cost = new_cost;
            lambda = (lambda * 0.5).max(1e-12);
            if rel_improve < BA_CONVERGENCE_TOL {
                tiny_steps += 1;
                if tiny_steps >= 2 {
                    break;
                }
            } else {
                tiny_steps = 0;
            }
        } else {
            for (ci, &im) in active_cams.iter().enumerate() {
                sfm.cameras[im] = Some(backup_cams[ci].clone());
            }
            sfm.focal = backup_focal;
            for (pi, &pidx) in pts.iter().enumerate() {
                sfm.points[pidx].xyz = backup_pts[pi];
            }
            lambda *= 3.0;
            if lambda > 1e12 {
                break;
            }
        }
        t_loop_total += t_loop.elapsed().as_secs_f64();
    }
    // 诊断：全局 BA（相机数多）打印实际迭代数，用来判断几百秒的全局 BA 是「迭代数跑满
    // 400」还是「单步慢」。局部 BA（nc≈6）不打印。
    if nc >= 20 {
        let t_rest = t_loop_total - (t_jac + t_schur + t_chol + t_update + t_prior_acc);
        println!(
            "        [ba-dbg] nc={} np={} nobs={} iters={} final_cost={:.4} | jac {:.1}s schur {:.1}s chol {:.1}s upd {:.1}s prior {:.1}s rest {:.1}s | ba_wall {:.1}s",
            nc,
            np,
            nobs_out,
            n_iters,
            best_cost,
            t_jac,
            t_schur,
            t_chol,
            t_update,
            t_prior_acc,
            t_rest,
            t_ba_wall.elapsed().as_secs_f64()
        );
    }
}

// ---------------------------------------------------------------------
//  Reconstruct (top-level control flow)
// ---------------------------------------------------------------------
fn grow_sub_model(
    sfm: &mut Sfm,
    index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    features: &[ImageFeatures],
    tracks: &[Track],
    paths: &[String],
    gps: &GpsData,
    multi: bool,
    restrict: Option<&HashSet<usize>>,
) {
    let mut prev_success = true;
    let mut reg_count = 0usize;
    let t_grow = Instant::now();
    loop {
        let t_step = Instant::now();
        let mut success = false;
        // 从已注册图里取 index 最大的作为「前沿」（种子对通常是连续两张，取第二张），
        // 这样首次选图就能用序列邻近惩罚优先同航线前向延续，而不是跳去跨航线图。
        let mut last_img = (0..sfm.num_images).rev().find(|&i| sfm.cameras[i].is_some());

        let t_sel = Instant::now();
        let mut n_attempts = 0usize;
        for structure_less in [false, true] {
            let next = if structure_less {
                sfm.structure_less_candidates(index)
            } else {
                sfm.find_next_images(tracks, features, last_img)
            };
            for img in next {
                // 聚簇模式下把增长限制在簇内（保证子模型互不相交）；None=无限制。
                if let Some(r) = restrict {
                    if !r.contains(&img) {
                        continue;
                    }
                }
                n_attempts += 1;
                let ok = if structure_less {
                    sfm.register_structure_less_image(img, tracks, features, index)
                } else {
                    sfm.register_next_image(img, tracks, features)
                };
                if ok {
                    success = true;
                    last_img = Some(img);
                    break;
                }
            }
            if success {
                break;
            }
        }
        let t_sel = t_sel.elapsed().as_secs_f64();

        if success {
            let img = last_img.unwrap();
            let t_tri = Instant::now();
            sfm.triangulate_image(img, tracks, features, index);
            let t_tri = t_tri.elapsed().as_secs_f64();
            let t_ref = Instant::now();
            sfm.iterative_refinement(tracks, features, false, Some(img));
            let t_ref = t_ref.elapsed().as_secs_f64();
            reg_count += 1;
            // 首次凑够 GPS 锚点后，把重建 Umeyama 对齐到米制 ENU 并启用位置先验，让后续所有
            // BA（local + global）把相机中心锚在 GPS 位置上，抑制单模型长链漂移。漂移会导致
            // 新特征补不上已有 track → 重三角化成近重复点（mm 级堆积）→ merge_tracks cand
            // 爆炸到千万级、ref 步几百秒。对齐是纯全局相似变换（不改变结构、确定性不变），
            // 只做一次：对齐成功后 sfm.gps_enu 有值即不再重复。
            if !sfm.gps_enu.iter().any(|g| g.is_some()) {
                let n_gps_reg = sfm
                    .cameras
                    .iter()
                    .enumerate()
                    .filter(|&(i, c)| c.is_some() && gps.enu[i].is_some())
                    .count();
                if n_gps_reg >= GPS_MIN_ANCHORS && align_to_gps(sfm, gps) {
                    sfm.gps_enu = gps.enu.clone();
                }
            }
            let mut t_gba = 0.0f64;
            // 每 GLOBAL_BA_EVERY 张图的全局 BA 只在多模型路径跑（子模型才 ~10 图/2600 点，
            // 全局 BA 1.7s 便宜）。单模型路径模型会长到 ~20K 点，一次全局 BA 要跑几百秒
            // （gba 780s~1356s），且 grow 期间 local BA 已带 GPS 先验锚定每张新相机，全局
            // BA 是冗余的——末尾还有一次完整的 GPS 先验全局 BA 收尾。
            if reg_count % GLOBAL_BA_EVERY == 0 && !DISABLE_GLOBAL_BA_DIAG && multi {
                let t_g = Instant::now();
                sfm.iterative_refinement(tracks, features, true, None);
                t_gba = t_g.elapsed().as_secs_f64();
                // 诊断：打印全局 BA 后相机中心 bbox，观察尺度/结构在 grow 过程中从哪一步开始塌
                let mut lo = Vector3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
                let mut hi = Vector3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
                for cam in sfm.cameras.iter().flatten() {
                    let c = camera_center(&cam.r, &cam.t);
                    lo.x = lo.x.min(c.x); lo.y = lo.y.min(c.y); lo.z = lo.z.min(c.z);
                    hi.x = hi.x.max(c.x); hi.y = hi.y.max(c.y); hi.z = hi.z.max(c.z);
                }
                println!(
                    "    [grow-bbox] after {} reg: x[{:.2},{:.2}] y[{:.2},{:.2}] z[{:.2},{:.2}]",
                    reg_count, lo.x, hi.x, lo.y, hi.y, lo.z, hi.z
                );
            }
            if multi && reg_count >= MAX_GROW_IMAGES {
                println!(
                    "  grow stopped at MAX_GROW_IMAGES={} (sub-model {} images) in {:.1}s",
                    MAX_GROW_IMAGES,
                    sfm.num_registered(),
                    t_grow.elapsed().as_secs_f64()
                );
                break;
            }
            let registered = sfm.num_registered();
            println!(
                "  [{:3}/{:3}] registered {} ({})  {} points  ({:.1}s step: sel {:.1}s/{}att, tri {:.1}s, ref {:.1}s, gba {:.1}s)",
                registered,
                sfm.num_images,
                img,
                img_file_stem(&paths[img]),
                sfm.points
                    .iter()
                    .filter(|p| p.track_id != usize::MAX)
                    .count(),
                t_step.elapsed().as_secs_f64(),
                t_sel,
                n_attempts,
                t_tri,
                t_ref,
                t_gba,
            );
        }

        let shared = 0usize;
        if shared >= MAX_MODEL_OVERLAP {
            break;
        }

        if !success && prev_success {
            let mut diag: Vec<(usize, usize)> = (0..sfm.num_images)
                .filter(|&u| sfm.cameras[u].is_none())
                .map(|u| (u, sfm.visible_points_count(tracks, u)))
                .collect();
            diag.sort_by(|a, b| b.1.cmp(&a.1));
            let top: Vec<String> = diag
                .iter()
                .take(8)
                .map(|(u, c)| format!("{}:{}", u, c))
                .collect();
            println!(
                "  Stalled; best unregistered images (idx:visible) {}",
                top.join(" ")
            );
            // 单模型路径：stall 后的这次全局 BA 结果会被下面 reconstruct 的全局 BA 立即再次
            // 优化（日志里 790s 纯浪费），且末尾还有 GPS 先验全局 BA 收尾；只在多模型跑（那
            // 里子模型 ~10 图，便宜且是合并单元）。
            if multi {
                sfm.iterative_refinement(tracks, features, true, None);
            }
            break;
        }

        if !success && !prev_success {
            break;
        }

        prev_success = success;
    }

    // 结束前做一次全局 BA 优化。多模型路径每个子模型单独跑；单模型路径此处与末尾的
    // GPS 先验全局 BA 重复（grow 期间 local BA 已带 GPS 先验锚定，末尾再统一跑一次即可），
    // 省掉这里的 ~20K 点全局 BA（几百秒）。
    if !DISABLE_GLOBAL_BA_DIAG && multi {
        sfm.iterative_refinement(tracks, features, true, None);
    }
    sfm.update_point_errors(tracks, features);
}

fn reconstruct_sub_model(
    sfm: &mut Sfm,
    index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    features: &[ImageFeatures],
    tracks: &[Track],
    paths: &[String],
    gps: &GpsData,
    min_num_inliers: usize,
    min_tri_angle: f64,
) -> SfmStatus {
    let status = sfm.initialize(index, features, tracks, min_num_inliers, min_tri_angle);
    if status != SfmStatus::Success {
        return status;
    }

    grow_sub_model(sfm, index, features, tracks, paths, gps, false, None);
    SfmStatus::Success
}

fn reconstruct(
    sfm: &mut Sfm,
    index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    features: &[ImageFeatures],
    tracks: &[Track],
    paths: &[String],
    gps: &GpsData,
) {
    let mut min_num_inliers = INIT_MIN_NUM_INLIERS;
    let mut min_tri_angle = INIT_MIN_TRI_ANGLE_DEG.to_radians();

    for _round in 0..2 {
        for _trial in 0..INIT_NUM_TRIALS {
            let status = reconstruct_sub_model(
                sfm,
                index,
                features,
                tracks,
                paths,
                gps,
                min_num_inliers,
                min_tri_angle,
            );
            match status {
                SfmStatus::Success => {
                    // 单模型路径：grow 全程 local BA 已带 GPS 先验锚定，末尾的 GPS 先验全局 BA
                    // 统一收尾，这里不再重复跑全局 BA（省掉 ~291s）。
                    sfm.update_point_errors(tracks, features);
                    return;
                }
                SfmStatus::BadInitialPair => {
                    sfm.cameras = vec![None; sfm.num_images];
                    sfm.points.clear();
                    sfm.rebuild_track_to_point();
                }
                SfmStatus::NoInitialPair => break,
            }
        }
        min_num_inliers /= 2;
        min_tri_angle /= 2.0;
    }
}

/// Umeyama 相似变换（sim3）：求 `dst ≈ scale * rot * src + trans`。
fn umeyama_sim3(
    src: &[Vector3<f64>],
    dst: &[Vector3<f64>],
) -> Option<(f64, Matrix3<f64>, Vector3<f64>)> {
    let n = src.len();
    if n < 3 {
        return None;
    }
    let mx = src.iter().copied().sum::<Vector3<f64>>() / n as f64;
    let my = dst.iter().copied().sum::<Vector3<f64>>() / n as f64;
    let mut cov = Matrix3::zeros();
    let mut var = 0.0f64;
    for (x, y) in src.iter().zip(dst.iter()) {
        let xc = x - mx;
        let yc = y - my;
        cov += yc * xc.transpose();
        var += xc.norm_squared();
    }
    let svd = SVD::new(cov, true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let d = svd.singular_values;
    // 近共线采样退化保护：第二奇异值过小说明采样点近共线，Sim3 不可靠
    if d[1].abs() < 1e-6 * d[0].abs() {
        return None;
    }
    let det = (u * v_t).determinant();
    let sign = if det < 0.0 { -1.0 } else { 1.0 };
    let mut s_corr = Matrix3::identity();
    s_corr[(2, 2)] = sign;
    let rot = u * s_corr * v_t;
    let scale = (d[0] + d[1] + sign * d[2]) / var.max(1e-12);
    let trans = my - scale * (rot * mx);
    Some((scale, rot, trans))
}

/// 刚体变换（旋转 + 平移，尺度固定为 1）：`dst ≈ rot * src + trans`。
/// 用于无共享相机、尺度不可靠时的薄接缝对齐（尺度由先验单独给定）。
fn umeyama_rigid(
    src: &[Vector3<f64>],
    dst: &[Vector3<f64>],
) -> Option<(Matrix3<f64>, Vector3<f64>)> {
    let n = src.len();
    if n < 3 {
        return None;
    }
    let mx = src.iter().copied().sum::<Vector3<f64>>() / n as f64;
    let my = dst.iter().copied().sum::<Vector3<f64>>() / n as f64;
    let mut cov = Matrix3::zeros();
    for (x, y) in src.iter().zip(dst.iter()) {
        cov += (y - my) * (x - mx).transpose();
    }
    let svd = SVD::new(cov, true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let d = svd.singular_values;
    if d[1].abs() < 1e-6 * d[0].abs() {
        return None;
    }
    let det = (u * v_t).determinant();
    let sign = if det < 0.0 { -1.0 } else { 1.0 };
    let mut s_corr = Matrix3::identity();
    s_corr[(2, 2)] = sign;
    let rot = u * s_corr * v_t;
    let trans = my - rot * mx;
    Some((rot, trans))
}

/// 返回把单位向量 `a` 旋转到 `b` 的最短旋转矩阵（绕 a×b 轴，Rodrigues）。
/// 用于「调平」：把各子模型的平均相机视向（上方向）对齐到共同参考。
fn rotation_between(a: &Vector3<f64>, b: &Vector3<f64>) -> Matrix3<f64> {
    let a = a.normalize();
    let b = b.normalize();
    let c = a.dot(&b).clamp(-1.0, 1.0);
    if c > 0.999_999 {
        return Matrix3::identity();
    }
    if c < -0.999_999 {
        let axis = if a.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
        let axis = a.cross(&axis).normalize();
        return so3_exp(&(axis * std::f64::consts::PI));
    }
    let v = a.cross(&b);
    let s = v.norm();
    // Rodrigues：R = I + skew(v) + skew(v)^2 * (1-c)/s^2，其中 skew(v) = sinθ·K（单位轴斜对称）。
    let vx = Matrix3::new(
        0.0, -v.z, v.y,
        v.z, 0.0, -v.x,
        -v.y, v.x, 0.0,
    );
    Matrix3::identity() + vx + vx * vx * ((1.0 - c) / (s * s))
}

/// 鲁棒相似变换：用 RANSAC 剔除离群共享点后求 `dst ≈ scale * rot * src + trans`。
///
/// `scale_prior` 用于无共享相机、仅靠薄接缝共享 track 的合并：薄接缝上自由拟合的
/// 尺度极易被重复纹理污染（曾出现 scale=0.392 的错值，导致子模型被缩小嵌套进主模型），
/// 因此这种情况下把尺度固定为先验值（两个子模型都做过 L1 归一化，真实尺度比应≈1），
/// 只做刚体 RANSAC（3 点）。有共享相机时传 `None`，尺度由数据自由决定（更可靠）。
/// 返回 `(scale, rot, trans, n_inliers)` 供上层诊断与可靠性判断。
fn robust_sim3(
    src: &[Vector3<f64>],
    dst: &[Vector3<f64>],
    scale_prior: Option<f64>,
) -> Option<(f64, Matrix3<f64>, Vector3<f64>, usize)> {
    let n = src.len();
    if n < 4 {
        return None;
    }

    // 内点阈值：取锚点云包围盒对角线的 2%。
    // 注意不能用「中位半径」——子模型原点在种子图像处，共享点若集中在接缝附近
    // （如左右两半仅沿一条薄接缝重叠），中位半径会极小，阈值被压到不合理的低值。
    // 包围盒对角线不依赖原点位置，对薄接缝也保持合理尺度。
    let mut lo = src[0];
    let mut hi = src[0];
    for p in src {
        lo.x = lo.x.min(p.x);
        lo.y = lo.y.min(p.y);
        lo.z = lo.z.min(p.z);
        hi.x = hi.x.max(p.x);
        hi.y = hi.y.max(p.y);
        hi.z = hi.z.max(p.z);
    }
    let spread = (hi - lo).norm().max(1e-3);
    let threshold = (0.02 * spread).max(1e-3);
    // 宽松阈值：两个独立重建在薄接缝处的真对应点会有几%的 BA 漂移，残差可能略超
    // 紧阈值；用宽松阈值把这些点也计入，避免误判为内点不足。错误对应（重复纹理）
    // 残差远大于此，仍会被排除。
    let loose = (0.06 * spread).max(1e-3);

    // ---- 固定尺度（刚体）路径：无共享相机时用先验尺度，避免薄接缝的尺度被污染 ----
    if let Some(p) = scale_prior {
        let p = p.max(1e-6);
        // 预缩放 src，使问题变为纯刚体对齐 dst ≈ R * (p*src) + t
        let ssrc: Vec<Vector3<f64>> = src.iter().map(|x| p * x).collect();

        let mut rng = StdRng::seed_from_u64(RANSAC_SEED);
        let mut best_inliers: Vec<usize> = Vec::new();
        let mut best_rigid: Option<(Matrix3<f64>, Vector3<f64>)> = None;
        for _ in 0..20000 {
            let sample = sample(&mut rng, n, 3).into_vec();
            let s: Vec<Vector3<f64>> = sample.iter().map(|&i| ssrc[i]).collect();
            let d: Vec<Vector3<f64>> = sample.iter().map(|&i| dst[i]).collect();
            let (rot, trans) = match umeyama_rigid(&s, &d) {
                Some(v) => v,
                None => continue,
            };
            let mut inliers = Vec::new();
            for i in 0..n {
                if (rot * ssrc[i] + trans - dst[i]).norm() < threshold {
                    inliers.push(i);
                }
            }
            if inliers.len() > best_inliers.len() {
                best_inliers = inliers;
                best_rigid = Some((rot, trans));
            }
        }

        let mut rigid = best_rigid;
        if best_inliers.len() >= 3 {
            // 用刚性内点精化旋转与平移（尺度保持为先验值）
            let s: Vec<Vector3<f64>> = best_inliers.iter().map(|&i| ssrc[i]).collect();
            let d: Vec<Vector3<f64>> = best_inliers.iter().map(|&i| dst[i]).collect();
            if let Some(v) = umeyama_rigid(&s, &d) {
                rigid = Some(v);
            }
        }
        if let Some((rot, trans)) = rigid {
            let cnt = (0..n)
                .filter(|&i| (rot * ssrc[i] + trans - dst[i]).norm() < loose)
                .count();
            if cnt >= 3 {
                return Some((p, rot, trans, cnt));
            }
        }
        println!(
            "    robust_sim3: n={} spread={:.1} fixed-scale={:.3} no rigid consensus",
            n, spread, p
        );
        return None;
    }

    let mut rng = StdRng::seed_from_u64(RANSAC_SEED);
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_sim: Option<(f64, Matrix3<f64>, Vector3<f64>)> = None;

    // 自适应 RANSAC：按当前最佳内点率动态计算所需迭代数（0.99 置信度），达到即提前退出。
    // 4 点最小样本的全内点命中概率为 ratio^4；固定 1000 次对「内点率高」与「内点率极低」
    // 两种情况都浪费（前者几步就命中、后者永远命中不了）。与 P3P MSAC 同款自适应终止。
    let mut iter = 0usize;
    while iter < 1000 {
        iter += 1;
        let sidx = sample(&mut rng, n, 4).into_vec();
        let s: Vec<Vector3<f64>> = sidx.iter().map(|&i| src[i]).collect();
        let d: Vec<Vector3<f64>> = sidx.iter().map(|&i| dst[i]).collect();
        let (scale, rot, trans) = match umeyama_sim3(&s, &d) {
            Some(v) => v,
            None => continue,
        };
        // scale 合理性保护：子模型都是同一相机的度量重建，scale 不应极端
        if !(MERGE_SCALE_MIN..=MERGE_SCALE_MAX).contains(&scale) {
            continue;
        }
        let mut inliers = Vec::new();
        for i in 0..n {
            let pred = scale * (rot * src[i]) + trans;
            if (pred - dst[i]).norm() < threshold {
                inliers.push(i);
            }
        }
        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_sim = Some((scale, rot, trans));
        }
        // 内点足够后按置信度提前退出（denom = 1 - ratio^4，比值越接近 1 越早停）
        if best_inliers.len() >= 4 {
            let ratio = best_inliers.len() as f64 / n as f64;
            let denom = (1.0 - ratio.powi(4)).max(1e-9);
            let need = ((1.0f64 - RANSAC_CONFIDENCE).ln() / denom.ln()).ceil() as usize;
            if iter >= need {
                break;
            }
        }
    }

    if best_inliers.len() >= 4 {
        // 用紧内点重跑 Umeyama 精化
        let s: Vec<Vector3<f64>> = best_inliers.iter().map(|&i| src[i]).collect();
        let d: Vec<Vector3<f64>> = best_inliers.iter().map(|&i| dst[i]).collect();
        let (mut scale, mut rot, mut trans) = umeyama_sim3(&s, &d).or(best_sim).unwrap();
        // 用宽松阈值重新统计：若更多，则再用这些点精化一次，得到更稳的 Sim3
        let loose_inliers: Vec<usize> = (0..n)
            .filter(|&i| (scale * (rot * src[i]) + trans - dst[i]).norm() < loose)
            .collect();
        if loose_inliers.len() > best_inliers.len() {
            let s2: Vec<Vector3<f64>> = loose_inliers.iter().map(|&i| src[i]).collect();
            let d2: Vec<Vector3<f64>> = loose_inliers.iter().map(|&i| dst[i]).collect();
            if let Some(v) = umeyama_sim3(&s2, &d2) {
                scale = v.0;
                rot = v.1;
                trans = v.2;
            }
        }
        let cnt = (0..n)
            .filter(|&i| (scale * (rot * src[i]) + trans - dst[i]).norm() < loose)
            .count();
        return Some((scale, rot, trans, cnt));
    }

    // RANSAC 未找到共识（薄接缝时四点最小样本命中率低）：退化为全体锚点直接最小二乘，
    // 用中位残差判断整体是否一致，避免把内点占比较高但样本难命中的情况误判为不可合并。
    let (s, r, t) = match umeyama_sim3(src, dst) {
        Some(v) => v,
        None => {
            println!(
                "    robust_sim3: n={} spread={:.1} best_inliers={} -> degenerate",
                n,
                spread,
                best_inliers.len()
            );
            return None;
        }
    };
    if !(MERGE_SCALE_MIN..=MERGE_SCALE_MAX).contains(&s) {
        println!(
            "    robust_sim3: n={} direct-LS scale={:.3} out of range",
            n, s
        );
        return None;
    }
    let mut res: Vec<f64> = (0..n)
        .map(|i| (s * (r * src[i]) + t - dst[i]).norm())
        .collect();
    res.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_res = res[n / 2];
    let inliers = res.iter().filter(|&&v| v < loose).count();
    if med_res > loose {
        println!(
            "    robust_sim3: n={} direct-LS median_res={:.1} > {:.1} -> reject",
            n, med_res, loose
        );
        return None;
    }
    Some((s, r, t, inliers))
}

/// 子模型内有效点数量。
fn submodel_point_count(s: &Sfm) -> usize {
    s.points.iter().filter(|p| p.track_id != usize::MAX).count()
}

/// 子模型场景尺度：有效点到质心的均方根距离。
/// 两个子模型都在 `initialize_with_pair` 做过 L1 归一化，因此各自场景尺度应接近；
/// 两者之比是薄接缝合并时的可靠尺度先验（薄接缝自身无法可靠约束尺度）。
/// 已停用（它是覆盖范围半径不是尺度，做尺度先验会给出错误缩放），保留供参考。
#[allow(dead_code)]
fn scene_spread(s: &Sfm) -> f64 {
    let pts: Vec<Vector3<f64>> = s
        .points
        .iter()
        .filter(|p| p.track_id != usize::MAX)
        .map(|p| p.xyz)
        .collect();
    if pts.len() < 2 {
        return 1.0;
    }
    let mean = pts.iter().copied().sum::<Vector3<f64>>() / pts.len() as f64;
    let var = pts.iter().map(|p| (p - mean).norm_squared()).sum::<f64>() / pts.len() as f64;
    var.sqrt().max(1e-6)
}

/// 收集两个子模型间的共享锚点：共享 3D track + 共享相机中心。
/// 返回 `(src, dst, n_shared_cams)`，其中 `src.len()` 为锚点总数。
/// `src` 在 `sub` 坐标系，`dst` 在 `merged` 坐标系。
fn collect_merge_anchors(
    merged: &Sfm,
    sub: &Sfm,
) -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>, usize) {
    let mut src: Vec<Vector3<f64>> = Vec::new();
    let mut dst: Vec<Vector3<f64>> = Vec::new();

    // 1) 共享 3D track
    for (tid, &pidx_sub) in &sub.track_to_point {
        if let Some(&pidx_merged) = merged.track_to_point.get(tid) {
            if sub.point_is_valid(pidx_sub) && merged.point_is_valid(pidx_merged) {
                src.push(sub.points[pidx_sub].xyz);
                dst.push(merged.points[pidx_merged].xyz);
            }
        }
    }

    // 2) 共享相机（同一张图在两个子模型里都注册了）
    let mut n_shared_cams = 0usize;
    for i in 0..merged.num_images {
        if let (Some(c_m), Some(c_s)) = (&merged.cameras[i], &sub.cameras[i]) {
            src.push(camera_center(&c_s.r, &c_s.t));
            dst.push(camera_center(&c_m.r, &c_m.t));
            n_shared_cams += 1;
        }
    }

    (src, dst, n_shared_cams)
}

/// 把 `sub` 变换到 `merged` 坐标系后并入（相机补未注册的，点去重共享 track）。
fn merge_submodel_into(
    merged: &mut Sfm,
    mut sub: Sfm,
    scale: f64,
    rot: Matrix3<f64>,
    trans: Vector3<f64>,
) {
    // 变换子模型相机位姿：C' = s R C + t，R' = R R_sim^T
    for cam in sub.cameras.iter_mut().flatten() {
        cam.r = cam.r * rot.transpose();
        cam.t = scale * cam.t - cam.r * trans;
    }
    // 变换子模型 3D 点
    for p in sub.points.iter_mut() {
        if p.track_id != usize::MAX {
            p.xyz = scale * (rot * p.xyz) + trans;
        }
    }

    // 合并相机（只补未注册的）
    for i in 0..merged.num_images {
        if merged.cameras[i].is_none() && sub.cameras[i].is_some() {
            merged.cameras[i] = sub.cameras[i].clone();
        }
    }
    // 合并点（去重共享 track）
    for (tid, &pidx_sub) in &sub.track_to_point {
        if sub.point_is_valid(pidx_sub) && !merged.track_to_point.contains_key(tid) {
            merged.points.push(sub.points[pidx_sub].clone());
            let new_pidx = merged.points.len() - 1;
            merged.track_to_point.insert(*tid, new_pidx);
        }
    }
}

/// 合并多个子模型：全局联合配准（姿态图）。
fn merge_submodels(mut submodels: Vec<Sfm>) -> Sfm {
    let n = submodels.len();
    if n <= 1 {
        return submodels.into_iter().max_by_key(submodel_point_count).unwrap();
    }

    // ============ 0) 调平：把每个子模型的「上」方向对齐到共同参考 ============
    // 各子模型坐标系由各自种子对决定，俯仰/滚转任意；农田近乎平面又约束不住这些角，导致
    // 姿态图里 z 漂移。这里先按「相机平均视向」调平：R^T e_z（相机 +z 在世界里的方向）对
    // 正视相机≈竖直向上，把所有子模型的这个方向对齐到共同参考，消除任意俯仰/滚转，让姿态
    // 图只需对齐 yaw + 平移 + z。
    if ENABLE_LEVELING {
        let mut up_ref = Vector3::zeros();
        let mut total = 0usize;
        for s in &submodels {
            for cam in s.cameras.iter().flatten() {
                up_ref += cam.r.row(2).transpose();
                total += 1;
            }
        }
        if total > 0 {
            up_ref /= total as f64;
            up_ref = up_ref.normalize();
            for s in submodels.iter_mut() {
                // 该子模型的上方向
                let mut up_i = Vector3::zeros();
                let mut cnt = 0usize;
                for cam in s.cameras.iter().flatten() {
                    up_i += cam.r.row(2).transpose();
                    cnt += 1;
                }
                if cnt == 0 {
                    continue;
                }
                up_i /= cnt as f64;
                up_i = up_i.normalize();
                // 调平旋转：把 up_i 转到 up_ref
                let l = rotation_between(&up_i, &up_ref);
                // 世界旋转 X' = L X；相机 R' = R L^T，t' = t
                for cam in s.cameras.iter_mut().flatten() {
                    cam.r = cam.r * l.transpose();
                }
                for p in s.points.iter_mut() {
                    if p.track_id != usize::MAX {
                        p.xyz = l * p.xyz;
                    }
                }
            }
        }
    }

    // ============ 全局联合配准（姿态图） ============
    // 不再贪心两两合并（那会形成一条长链、误差逐级累积、把航线位置带乱）。改为：
    //   1) 对每对共享锚点足够的子模型，用鲁棒刚体 RANSAC 估计相对变换（边）；
    //   2) 以最大子模型为根，BFS 生成树求每个子模型的全局位姿（初始）；
    //   3) 迭代平均：每个子模型用所有邻居的位姿提议取平均，把误差全局摊开；
    //   4) 按全局位姿把子模型都变换到根坐标系并合并。

    // 1) 建边：adj[i] = [(j, R_ij, t_ij, n_inliers)]，其中 X_j ≈ R_ij * X_i + t_ij（固定尺度 1）
    // 1) 建边：adj[i] = [(j, s_ij, R_ij, t_ij, n_inliers)]，X_j ≈ s_ij * R_ij * X_i + t_ij。
    // 尺度自由估计（各子模型本质矩阵单位基线在东西向/南北向种子上差 ~10%），并用范围保护。
    let mut adj: Vec<Vec<(usize, f64, Matrix3<f64>, Vector3<f64>, usize)>> = vec![Vec::new(); n];
    let t_edge = Instant::now();
    let mut n_anchored = 0usize;
    let mut n_edges = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let (src, dst, n_cams) = collect_merge_anchors(&submodels[j], &submodels[i]);
            if src.len() < 4 {
                continue;
            }
            n_anchored += 1;
            if let Some((s, r, t, n_inl)) = robust_sim3(&src, &dst, None) {
                if n_inl >= 4 && n_cams >= 2 && (0.5..=2.0).contains(&s) {
                    let inv_s = 1.0 / s;
                    adj[i].push((j, s, r, t, n_inl));
                    adj[j].push((i, inv_s, r.transpose(), -(r.transpose() * t) * inv_s, n_inl));
                    n_edges += 1;
                }
            }
        }
    }
    println!(
        "  [timing] merge edges: {:.1}s ({} pairs tried, {} anchored, {} edges)",
        t_edge.elapsed().as_secs_f64(),
        n * (n - 1) / 2,
        n_anchored,
        n_edges
    );

    // 2) 以点数最多的子模型为根，BFS 生成树求初始全局位姿 (s_g, R_g, t_g)：
    //    X_g = s_g[i] * R_g[i] * X_i + t_g[i]。根 (1, I, 0)。
    let root = (0..n)
        .max_by_key(|&i| submodel_point_count(&submodels[i]))
        .unwrap();
    let mut scale_g: Vec<f64> = vec![1.0; n];
    let mut rot_g: Vec<Matrix3<f64>> = vec![Matrix3::identity(); n];
    let mut trans_g: Vec<Vector3<f64>> = vec![Vector3::zeros(); n];
    let mut visited = vec![false; n];
    visited[root] = true;
    let mut queue = vec![root];
    let mut qi = 0usize;
    while qi < queue.len() {
        let i = queue[qi];
        qi += 1;
        for &(j, s_ij, r_ij, t_ij, _) in &adj[i] {
            if !visited[j] {
                visited[j] = true;
                // 边 i→j: X_j = s_ij r_ij X_i + t_ij；由 X_g = s_i R_i X_i + t_i = s_j R_j X_j + t_j
                // 得 R_j = R_i r_ij^T，s_j = s_i / s_ij，t_j = t_i - s_j R_j t_ij。
                rot_g[j] = rot_g[i] * r_ij.transpose();
                scale_g[j] = scale_g[i] / s_ij;
                trans_g[j] = trans_g[i] - scale_g[j] * rot_g[j] * t_ij;
                queue.push(j);
            }
        }
    }

    // 3) 迭代平均（根固定，Gauss-Seidel）：相似变换平均（旋转 Karcher 均值 + 尺度/平移加权
    // 平均），把链式漂移与尺度不一致全局摊开。
    for _ in 0..10 {
        for i in 0..n {
            if i == root || !visited[i] {
                continue;
            }
            let mut acc_r = Matrix3::zeros();
            let mut acc_s = 0.0f64;
            let mut acc_t = Vector3::zeros();
            let mut total_w = 0.0f64;
            for &(j, s_ij, r_ij, t_ij, w) in &adj[i] {
                // 由邻居 j 提议 i：X_g = s_j R_j (s_ij r_ij X_i + t_ij) + t_j
                // => R_i = R_j r_ij，s_i = s_j s_ij，t_i = s_j R_j t_ij + t_j。
                let wf = w as f64;
                acc_r += (rot_g[j] * r_ij) * wf;
                acc_s += (scale_g[j] * s_ij) * wf;
                acc_t += (scale_g[j] * rot_g[j] * t_ij + trans_g[j]) * wf;
                total_w += wf;
            }
            if total_w <= 0.0 {
                continue;
            }
            let svd = SVD::new(acc_r, true, true);
            if let (Some(u), Some(v_t)) = (svd.u, svd.v_t) {
                let mut r_avg = u * v_t;
                if r_avg.determinant() < 0.0 {
                    r_avg = -r_avg;
                }
                rot_g[i] = r_avg;
                scale_g[i] = acc_s / total_w;
                trans_g[i] = acc_t / total_w;
            }
        }
    }

    // 4) 按相似变换（尺度+旋转+平移）把子模型变换到根坐标系并合并。
    let mut subs: Vec<Option<Sfm>> = submodels.into_iter().map(Some).collect();
    for i in 0..n {
        if i == root || !visited[i] {
            continue;
        }
        let s = subs[i].as_mut().unwrap();
        for cam in s.cameras.iter_mut().flatten() {
            cam.r = cam.r * rot_g[i].transpose();
            cam.t = scale_g[i] * cam.t - cam.r * trans_g[i];
        }
        for p in s.points.iter_mut() {
            if p.track_id != usize::MAX {
                p.xyz = scale_g[i] * (rot_g[i] * p.xyz) + trans_g[i];
            }
        }
    }
    let mut merged = subs[root].take().unwrap();
    for i in 0..n {
        if i == root {
            continue;
        }
        if let Some(sub) = subs[i].take() {
            merge_submodel_into(&mut merged, sub, 1.0, Matrix3::identity(), Vector3::zeros());
        }
    }
    println!(
        "  Global registration: {}/{} sub-models connected (root {} imgs)",
        visited.iter().filter(|&&v| v).count(),
        n,
        merged.num_registered()
    );
    merged
}

// ---------------------------------------------------------------------
//  子模型个数控制：匹配连通图谱聚类（把图像分成指定个数的簇）
// ---------------------------------------------------------------------

/// 两向量平方欧氏距离。
fn squared_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// 确定性 k-means（k-means++ 固定种子初始化 + Lloyd 迭代 + 空簇自愈）。
/// 距离对特征向量的整体符号翻转不变，因此对 SymmetricEigen 特征向量符号不确定性鲁棒；
/// 固定种子 + 并列取编号小者，保证同机/同版本逐位一致。
fn kmeans_embedding(data: &[Vec<f64>], k: usize) -> Vec<usize> {
    let n = data.len();
    if n == 0 {
        return Vec::new();
    }
    let dim = data[0].len();
    let mut rng = StdRng::seed_from_u64(RANSAC_SEED ^ 0x9E37_79B9_7F4A_7C15);

    // k-means++ 初始化
    let mut centers: Vec<Vec<f64>> = Vec::with_capacity(k);
    centers.push(data[rng.gen_range(0..n)].clone());
    while centers.len() < k {
        let d2: Vec<f64> = data
            .iter()
            .map(|p| {
                centers
                    .iter()
                    .map(|c| squared_dist(p, c))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let total: f64 = d2.iter().sum();
        let mut pick = n - 1;
        if total > 0.0 {
            let mut r: f64 = rng.gen_range(0.0..1.0) * total;
            for i in 0..n {
                r -= d2[i];
                if r <= 0.0 {
                    pick = i;
                    break;
                }
            }
        }
        centers.push(data[pick].clone());
    }

    // Lloyd 迭代
    let mut labels = vec![0usize; n];
    for _ in 0..100 {
        // 分配（并列取编号小者）
        for i in 0..n {
            let mut best = 0usize;
            let mut best_d = f64::INFINITY;
            for (c, center) in centers.iter().enumerate() {
                let d = squared_dist(&data[i], center);
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            labels[i] = best;
        }
        // 更新中心
        let mut new_centers = vec![vec![0.0f64; dim]; k];
        let mut counts = vec![0usize; k];
        for (i, &l) in labels.iter().enumerate() {
            counts[l] += 1;
            for d in 0..dim {
                new_centers[l][d] += data[i][d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                for d in 0..dim {
                    new_centers[c][d] /= counts[c] as f64;
                }
            }
        }
        // 空簇自愈：把离自己中心最远的点挪给空簇（确定性 argmax）
        for c in 0..k {
            if counts[c] == 0 {
                let mut far = 0usize;
                let mut far_d = -1.0f64;
                for i in 0..n {
                    let d = squared_dist(&data[i], &centers[labels[i]]);
                    if d > far_d {
                        far_d = d;
                        far = i;
                    }
                }
                new_centers[c] = data[far].clone();
            }
        }
        let changed = centers != new_centers;
        centers = new_centers;
        if !changed {
            break;
        }
    }
    // 最终分配，保证 labels 与最终 centers 一致
    for i in 0..n {
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for (c, center) in centers.iter().enumerate() {
            let d = squared_dist(&data[i], center);
            if d < best_d {
                best_d = d;
                best = c;
            }
        }
        labels[i] = best;
    }
    labels
}

/// 把图像按匹配连通图谱聚类成 `k` 簇（簇内连接强、簇间连接弱）。
/// 返回 `Vec<usize>`：第 i 个元素是图像 i 的簇号（0..k）。
///
/// 做法（Ng-Jordan-Weiss 谱聚类）：邻接权重=图像对匹配数 → 归一化拉普拉斯
/// L = I - D^{-1/2} W D^{-1/2} → 取最小的 k 个非平凡特征向量做嵌入 → 行归一化 →
/// k-means。纯 Rust nalgebra SymmetricEigen 固定算法 + 固定种子 k-means，确定性。
fn cluster_images_spectral(
    index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    num_images: usize,
    k: usize,
) -> Vec<usize> {
    if num_images <= 1 {
        return vec![0; num_images];
    }
    let max_k = num_images.saturating_sub(1).max(2);
    let k = k.clamp(2, max_k);
    let dim = k.min(num_images - 1); // 嵌入维度 = min(k, n-1)（跳过第 0 个平凡特征向量）

    // 1) 邻接矩阵 W（权重=匹配数）+ 度 d
    let mut w = DMatrix::<f64>::zeros(num_images, num_images);
    for (&(a, b), v) in index {
        let wgt = v.len() as f64;
        w[(a, b)] = wgt;
        w[(b, a)] = wgt;
    }
    let mut deg = DVector::<f64>::zeros(num_images);
    for i in 0..num_images {
        deg[i] = w.row(i).iter().sum();
    }

    // 2) 归一化拉普拉斯 L = I - D^{-1/2} W D^{-1/2}（孤立点 deg=0 时对角置 1 当自环）
    let mut l = DMatrix::<f64>::zeros(num_images, num_images);
    for i in 0..num_images {
        let di = if deg[i] > 0.0 { deg[i].sqrt().recip() } else { 0.0 };
        for j in 0..num_images {
            let dj = if deg[j] > 0.0 { deg[j].sqrt().recip() } else { 0.0 };
            l[(i, j)] = if i == j {
                1.0 // deg>0 时 (D-W)[i][i]=d_i → d_i/(√d_i)²=1；孤立点防御性置 1
            } else {
                -di * w[(i, j)] * dj
            };
        }
    }

    // 3) 最小 k 个非平凡特征向量 → 嵌入（跳过第 0 个平凡 ~0 特征向量）
    let eig = l.symmetric_eigen();
    let mut embed: Vec<Vec<f64>> = Vec::with_capacity(num_images);
    for i in 0..num_images {
        let mut row = Vec::with_capacity(dim);
        for j in 1..=dim {
            row.push(eig.eigenvectors[(i, j)]);
        }
        embed.push(row);
    }

    // 4) 行归一化
    for row in embed.iter_mut() {
        let nrm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if nrm > 1e-12 {
            for v in row.iter_mut() {
                *v /= nrm;
            }
        }
    }

    kmeans_embedding(&embed, k)
}

/// 在一组图像里挑匹配数最大的内部图像对（确定性：升序遍历，只取首个最大）。
fn strongest_pair_in_group(
    group: &[usize],
    index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    for (p, &a) in group.iter().enumerate() {
        for &b in group.iter().skip(p + 1) {
            let key = if a < b { (a, b) } else { (b, a) };
            let n = index.get(&key).map(|v| v.len()).unwrap_or(0);
            if n > 0 && best.map_or(true, |(_, _, bn)| n > bn) {
                best = Some((a, b, n));
            }
        }
    }
    best.map(|(a, b, _)| (a, b))
}

/// 多子模型重建：从多个强连接图像对分别启动增量重建，再按共享 track 合并。
fn reconstruct_multi_model(
    sfm: &mut Sfm,
    index: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    features: &[ImageFeatures],
    tracks: &[Track],
    paths: &[String],
    gps: &GpsData,
    n_clusters: usize,
) {
    let t0 = Instant::now();
    let min_num_inliers = INIT_MIN_NUM_INLIERS;
    let min_tri_angle = INIT_MIN_TRI_ANGLE_DEG.to_radians();

    // 1. 收集子模型种子（强连接图像对）：既作主种子，也作桥接接缝种子。
    let mut seeds: Vec<((usize, usize), usize)> = index
        .iter()
        .filter(|&(_, v)| v.len() >= SUB_MODEL_MIN_MATCHES)
        .map(|(&(a, b), v)| ((a, b), v.len()))
        .collect();
    seeds.sort_by_key(|&(_, n)| std::cmp::Reverse(n));

    // 从一个种子对重建子模型（含增量增长）；`restrict` 非 None 时增长限制在给定图集内
    //（聚簇模式保证主子模型互不相交）；两视图初始化失败则返回 None。
    let num_images = sfm.num_images;
    let intrinsics = sfm.intrinsics.clone();
    let build_submodel = |a: usize, b: usize, restrict: Option<&HashSet<usize>>| -> Option<Sfm> {
        let mut sub = Sfm::new(num_images, intrinsics.clone());
        let geometry = sub.estimate_initial_two_view_geometry(
            a,
            b,
            index,
            features,
            min_num_inliers,
            min_tri_angle,
        )?;
        if sub.initialize_with_pair(a, b, &geometry, tracks, features, index) != SfmStatus::Success {
            return None;
        }
        grow_sub_model(&mut sub, index, features, tracks, paths, gps, true, restrict);
        Some(sub)
    };

    // 2. 第一轮：主子模型。记录每张图归属哪个主子模型。
    let mut submodel_of = vec![None; num_images];
    let mut submodels: Vec<Sfm> = Vec::new();

    // 谱聚类成 N 簇，每簇一个主子模型（增长限制在簇内保证互不相交）。
    // 与 cluster_images_spectral 内部相同的 clamp，保证 labels 落在 0..k 内、
    // groups 桶数与标签范围一致（防御性，调用方 resolve_num_submodels 通常已保证 k∈[2,n/2]）。
    let k = n_clusters.clamp(2, num_images.saturating_sub(1).max(2));
    let labels = cluster_images_spectral(index, num_images, k);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (img, &l) in labels.iter().enumerate() {
        groups[l].push(img);
    }
    for (label, group) in groups.iter().enumerate() {
        if group.len() < 2 {
            println!("  Cluster {} has <2 images ({}), skipping", label, group.len());
            continue;
        }
        let Some((a, b)) = strongest_pair_in_group(group, index) else {
            println!("  Cluster {} has no internal match pair, skipping", label);
            continue;
        };
        let restrict: HashSet<usize> = group.iter().copied().collect();
        let sub = match build_submodel(a, b, Some(&restrict)) {
            Some(s) => s,
            None => {
                println!(
                    "  Cluster {} seed ({},{}) failed two-view init, skipping",
                    label, a, b
                );
                continue;
            }
        };
        let idx = submodels.len();
        // 归属按簇划分（而非仅注册结果）：接缝检测覆盖簇边界上的所有强连接对，
        // 即使个别图像没注册进主子模型。
        for &img in group {
            submodel_of[img] = Some(idx);
        }
        let reg = sub.registered_images();
        let np = sub.points.iter().filter(|p| p.track_id != usize::MAX).count();
        println!(
            "  Cluster {} -> sub-model {} (seed {},{}) : {} images, {} points  ({:.1}s)",
            label,
            idx,
            a,
            b,
            reg.len(),
            np,
            t0.elapsed().as_secs_f64()
        );
        submodels.push(sub);
    }

    let n_primary = submodels.len();
    println!(
        "  [timing] primary sub-models: {:.1}s ({} built, n_clusters={})",
        t0.elapsed().as_secs_f64(),
        n_primary,
        k
    );

    // 3. 第二轮：桥接子模型。两端已分属不同主子模型的强连接对（正是第一轮被跳过的
    //    接缝对）作为桥种子，从接缝向外扩张，与两侧主模型共享相机，从而让合并阶段
    //    有可靠的相机中心锚点，避免退化成薄接缝上的弱 Sim3。
    if n_primary >= 2 {
        // 把接缝种子对按 (主子模型 x, y) 分组；seeds 已按匹配数降序，每组内保留强弱顺序。
        let mut seam_seeds: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
        for &((a, b), _n) in &seeds {
            let (x, y) = match (submodel_of[a], submodel_of[b]) {
                (Some(x), Some(y)) if x < n_primary && y < n_primary && x != y => {
                    (x.min(y), x.max(y))
                }
                _ => continue,
            };
            seam_seeds.entry((x, y)).or_default().push((a, b));
        }

        if !seam_seeds.is_empty() {
            println!(
                "  Bridge pass: {} seam pair(s) between primary sub-models",
                seam_seeds.len()
            );
        }

        for ((x, y), cands) in &seam_seeds {
            let mut built_ok = false;
            for &(a, b) in cands {
                let sub = match build_submodel(a, b, None) {
                    Some(s) => s,
                    // 这个种子两视图初始化失败，换同一对子模型里下一个较弱种子再试
                    None => continue,
                };
                let reg = sub.registered_images();
                let np = sub.points.iter().filter(|p| p.track_id != usize::MAX).count();
                println!(
                    "  Bridge sub-model ({},{}) connects sub-models {} & {} -> {} images, {} points",
                    a,
                    b,
                    x,
                    y,
                    reg.len(),
                    np
                );
                submodels.push(sub);
                built_ok = true;
                break;
            }
            if !built_ok {
                println!(
                    "  Bridge FAILED for sub-model pair ({},{}) — all {} seam seed(s) failed two-view init",
                    x,
                    y,
                    cands.len()
                );
            }
        }
    }

    println!(
        "  [timing] bridges done: {:.1}s ({} sub-models total)",
        t0.elapsed().as_secs_f64(),
        submodels.len()
    );

    if submodels.is_empty() {
        reconstruct(sfm, index, features, tracks, paths, gps);
        return;
    }

    println!("\n  Merging {} sub-models...", submodels.len());
    *sfm = merge_submodels(submodels);
    println!("  [timing] merge done: {:.1}s", t0.elapsed().as_secs_f64());

    // 合并后做一次全局 BA：两个半区之间若有残余尺度/漂移，靠接缝处的共享观测联合优化
    // 校正（合并的闭式 Sim3 无法利用全部观测，只用了共享 track 的点位置）。
    if !DISABLE_GLOBAL_BA_DIAG {
        sfm.iterative_refinement(tracks, features, true, None);
    }
    println!(
        "  [timing] post-merge global BA: {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    sfm.update_point_errors(tracks, features);
}

fn build_correspondence_index(matches: &[Match]) -> HashMap<(usize, usize), Vec<(usize, usize)>> {
    let mut map: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    for m in matches {
        let (a, kpa, b, kpb) = if m.img1 < m.img2 {
            (m.img1, m.kp1, m.img2, m.kp2)
        } else {
            (m.img2, m.kp2, m.img1, m.kp1)
        };
        map.entry((a, b)).or_default().push((kpa, kpb));
    }
    map
}

/// 可选：用 GPS 把重建粗对齐到米制 ENU（东/北/高）。
///
/// 有 ≥GPS_MIN_ANCHORS 个带 GPS 的已注册相机才做 Umeyama 相似变换（尺度+旋转+平移），
/// 把相机中心对齐到 GPS ENU 坐标，给重建一个米制尺度；不足或 Umeyama 退化时返回 false、
/// 不改变 sfm，调用方回退到任意尺度 + RMS 归一。这是纯后处理（一个全局相似变换），
/// 不改变 SfM 结构本身。
fn align_to_gps(sfm: &mut Sfm, gps: &GpsData) -> bool {
    let mut src: Vec<Vector3<f64>> = Vec::new();
    let mut dst: Vec<Vector3<f64>> = Vec::new();
    for (i, cam) in sfm.cameras.iter().enumerate() {
        if let (Some(cam), Some(g)) = (cam, gps.enu[i]) {
            src.push(camera_center(&cam.r, &cam.t));
            dst.push(g);
        }
    }
    if src.len() < GPS_MIN_ANCHORS {
        println!(
            "  GPS align: only {} registered cams have GPS (<{}), keep arbitrary scale",
            src.len(),
            GPS_MIN_ANCHORS
        );
        return false;
    }
    let (scale, rot, trans) = match umeyama_sim3(&src, &dst) {
        Some(v) => v,
        None => {
            println!("  GPS align: Umeyama degenerate, skip");
            return false;
        }
    };

    // 点变换 X' = scale * rot * X + trans；相机 R' = R * rot^T，t' = scale*t - R'*trans
    for cam in sfm.cameras.iter_mut().flatten() {
        cam.r = cam.r * rot.transpose();
        cam.t = scale * cam.t - cam.r * trans;
    }
    for p in sfm.points.iter_mut() {
        if p.track_id != usize::MAX {
            p.xyz = scale * (rot * p.xyz) + trans;
        }
    }
    println!(
        "  GPS align: {} registered cams aligned to ENU, scale={:.3}",
        src.len(),
        scale
    );
    true
}

pub(crate) fn run_incremental_sfm(
    matches: &[Match],
    features: &[ImageFeatures],
    tracks: &[Track],
    paths: &[String],
    out: &crate::types::Paths,
    submodels: i64,
) {
    let first_img = image::open(&paths[0]).expect("Failed to open first image");
    let (w, h) = (first_img.width(), first_img.height());
    let mut intrinsics = CameraIntrinsics::from_image_with_exif(&paths[0], w, h);
    let (fw, fh) = feature_dimensions(w, h);
    if fw != w || fh != h {
        let sx = fw as f64 / w as f64;
        let sy = fh as f64 / h as f64;
        intrinsics.k[(0, 0)] *= sx;
        intrinsics.k[(1, 1)] *= sx;
        intrinsics.k[(0, 2)] *= sx;
        intrinsics.k[(1, 2)] *= sy;
    }
    println!(
        "Camera intrinsics: f={:.0}  cx={:.0}  cy={:.0}  prior={}",
        intrinsics.k[(0, 0)],
        intrinsics.k[(0, 2)],
        intrinsics.k[(1, 2)],
        intrinsics.has_prior_focal,
    );

    let index = build_correspondence_index(matches);
    println!("Correspondence graph: {} image pairs", index.len(),);

    let mut sfm = Sfm::new(paths.len(), intrinsics);
    let gps_data = build_gps_enu(paths);
    if gps_data.count >= GPS_MIN_ANCHORS {
        println!("  GPS: {} images have EXIF GPS (prior enabled)", gps_data.count);
    } else {
        println!(
            "  GPS: {} images have EXIF GPS (<{}), running without GPS prior",
            gps_data.count, GPS_MIN_ANCHORS
        );
    }
    let attitude = build_attitude(paths);
    if attitude.count > 0 {
        println!(
            "  Attitude: {} images have XMP yaw/pitch/roll (prior candidate)",
            attitude.count
        );
    }
    let t_sfm = Instant::now();
    let n_sub = resolve_num_submodels(submodels, sfm.num_images);
    if n_sub >= 2 {
        reconstruct_multi_model(&mut sfm, &index, features, tracks, paths, &gps_data, n_sub);
    } else {
        reconstruct(&mut sfm, &index, features, tracks, paths, &gps_data);
    }
    println!(
        "[timing] reconstruct total: {:.1}s (submodels={} -> {})",
        t_sfm.elapsed().as_secs_f64(),
        submodels,
        n_sub
    );

    // 补注册：暂禁用（怀疑其 grow_sub_model 触发的 BA 把尺度重新缩塌，见 2026-11-17 诊断）。
    // 原逻辑：清零未注册图 reg_trials，在合并后的完整模型上再跑一轮增量注册捡回边缘图。
    // let unregistered_before: usize = (0..sfm.num_images)
    //     .filter(|&img| sfm.cameras[img].is_none())
    //     .count();
    // if unregistered_before > 0 {
    //     for img in 0..sfm.num_images {
    //         if sfm.cameras[img].is_none() {
    //             sfm.reg_trials[img] = 0;
    //         }
    //     }
    //     grow_sub_model(&mut sfm, &index, features, tracks, paths);
    //     let unregistered_after: usize = (0..sfm.num_images)
    //         .filter(|&img| sfm.cameras[img].is_none())
    //         .count();
    //     println!(
    //         "  Post-merge re-registration: {} -> {} unregistered",
    //         unregistered_before, unregistered_after
    //     );
    // }

    let registered = sfm.num_registered();
    println!(
        "Final: {}/{} images registered, {} points",
        registered,
        sfm.num_images,
        sfm.points
            .iter()
            .filter(|p| p.track_id != usize::MAX)
            .count(),
    );

    let fixed = sanitize_camera_centers(&mut sfm);
    if fixed > 0 {
        println!("  Sanitized {} wild camera(s)", fixed);
    }

    // 有 GPS：先 Umeyama 粗对齐到米制 ENU，再以 GPS 为软先验跑一轮全局 BA 精修（拉相机
    // 中心到 ENU 位置、消除残差漂移/尺度漂移），最终保持米制。无 GPS（或对齐失败）：保持
    // 原来的 RMS 归一约定（任意尺度），行为与之前完全一致。
    let gps_aligned = if gps_data.count >= GPS_MIN_ANCHORS {
        align_to_gps(&mut sfm, &gps_data)
    } else {
        false
    };
    if gps_aligned {
        sfm.gps_enu = gps_data.enu.clone();

        // 姿态先验自检：对齐到 ENU 后，比较重建旋转与 XMP 姿态的角度残差。中位残差过大说明
        // yaw/pitch/roll 约定（轴序/符号）或数据不一致，跳过姿态先验，避免把重建拉坏。
        {
            let mut resid: Vec<f64> = Vec::new();
            for (i, cam) in sfm.cameras.iter().enumerate() {
                if let (Some(cam), Some(rt)) = (cam, attitude.r[i]) {
                    resid.push(so3_log(&(cam.r * rt.transpose())).norm().to_degrees());
                }
            }
            let n_att = resid.len();
            if n_att >= GPS_MIN_ANCHORS {
                resid.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = resid[n_att / 2];
                let mx = resid[n_att - 1];
                println!(
                    "  Attitude prior: {} images, init angular residual median={:.1}° max={:.1}°",
                    n_att, med, mx
                );
                if med <= ATT_PRIOR_MAX_INIT_RESIDUAL_DEG {
                    sfm.att_r = attitude.r.clone();
                    sfm.att_sigma = attitude.sigma.clone();
                } else {
                    println!(
                        "  Attitude prior: median residual {:.1}° > {:.1}°, SKIP (check yaw/pitch/roll convention)",
                        med, ATT_PRIOR_MAX_INIT_RESIDUAL_DEG
                    );
                }
            }
        }

        let n_anchor = sfm
            .cameras
            .iter()
            .enumerate()
            .filter(|&(i, c)| c.is_some() && sfm.gps_enu[i].is_some())
            .count();
        let t_gps_ba = Instant::now();
        sfm.iterative_refinement(tracks, features, true, None);
        println!(
            "  GPS prior BA: refined with {} anchors (σ_xy={:.1}m σ_z={:.1}m) in {:.1}s",
            n_anchor,
            GPS_PRIOR_SIGMA_XY_M,
            GPS_PRIOR_SIGMA_Z_M,
            t_gps_ba.elapsed().as_secs_f64()
        );
    } else {
        // 约定尺度归一化：把相机轨迹的 RMS 半径归一到 1（同时平移使相机质心回到原点）。
        // 单目 SfM 的绝对尺度不可观测，用这个确定性约定让不同运行的输出数值稳定、可比较
        // （不用 GPS、不改变结构，只做全局相似变换）。
        let centers: Vec<Vector3<f64>> = sfm
            .cameras
            .iter()
            .flatten()
            .map(|c| camera_center(&c.r, &c.t))
            .collect();
        if centers.len() >= 2 {
            let n = centers.len() as f64;
            let mean = centers.iter().fold(Vector3::zeros(), |a, b| a + *b) / n;
            let rms = (centers.iter().map(|c| (c - mean).norm_squared()).sum::<f64>() / n).sqrt();
            if rms > 1e-9 {
                let s = 1.0 / rms;
                for p in sfm.points.iter_mut() {
                    if p.track_id != usize::MAX {
                        p.xyz = (p.xyz - mean) * s;
                    }
                }
                for cam in sfm.cameras.iter_mut().flatten() {
                    cam.t = (cam.t + cam.r * mean) * s;
                }
                println!("  Normalized camera trajectory RMS radius to 1 (scale={:.4})", s);
            }
        }
    }

    let (e0, e1, e2, ratio) = pca_check_cameras(&sfm);
    println!(
        "  Camera PCA: λ=({:.1},{:.1},{:.1}) ratio={:.3} {}",
        e0,
        e1,
        e2,
        ratio,
        if ratio < 0.1 {
            "FLAT DISTRIBUTION"
        } else {
            "3D spread"
        }
    );

    save_sparse_reconstruction(&sfm, features, tracks, paths, out);
}

// ---------------------------------------------------------------------
//  Post-processing / export
// ---------------------------------------------------------------------
fn sanitize_camera_centers(sfm: &mut Sfm) -> usize {
    let centers: Vec<(usize, Vector3<f64>)> = sfm
        .cameras
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.as_ref().map(|c| (i, camera_center(&c.r, &c.t))))
        .collect();
    if centers.len() < 3 {
        return 0;
    }
    let n = centers.len();
    let mut xs: Vec<f64> = centers.iter().map(|(_, c)| c.x).collect();
    let mut ys: Vec<f64> = centers.iter().map(|(_, c)| c.y).collect();
    let mut zs: Vec<f64> = centers.iter().map(|(_, c)| c.z).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = Vector3::new(xs[n / 2], ys[n / 2], zs[n / 2]);

    let mut dists: Vec<f64> = centers.iter().map(|(_, c)| (*c - med).norm()).collect();
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_dist = dists[n / 2].max(1e-3);
    let threshold = (med_dist * 10.0 + 1.0).max(10.0);

    let valid_poses: Vec<CameraPose> = centers
        .iter()
        .filter(|(_, c)| (*c - med).norm() <= threshold)
        .map(|(i, _)| sfm.cameras[*i].clone().unwrap())
        .collect();
    if valid_poses.is_empty() {
        return 0;
    }

    let mut fixed = 0usize;
    for (i, c) in &centers {
        if (*c - med).norm() > threshold {
            let nearest = valid_poses
                .iter()
                .min_by(|a, b| {
                    let da = (camera_center(&a.r, &a.t) - *c).norm();
                    let db = (camera_center(&b.r, &b.t) - *c).norm();
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            sfm.cameras[*i] = Some(nearest.clone());
            fixed += 1;
        }
    }
    fixed
}

fn pca_check_cameras(sfm: &Sfm) -> (f64, f64, f64, f64) {
    let mut centers = Vec::new();
    for cam in sfm.cameras.iter().flatten() {
        centers.push(cam.r.transpose() * (-cam.t));
    }
    if centers.len() < 3 {
        return (1.0, 1.0, 1.0, 1.0);
    }
    let n = centers.len() as f64;
    let mean = centers.iter().fold(Vector3::zeros(), |a, b| a + *b) / n;
    let mut cov = Matrix3::zeros();
    for c in &centers {
        let d = c - mean;
        cov += d * d.transpose();
    }
    cov /= n;
    let eig = cov.symmetric_eigen();
    let mut ev: Vec<f64> = eig.eigenvalues.iter().copied().collect();
    ev.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let ratio = if ev[0] > 1e-10 { ev[2] / ev[0] } else { 1.0 };
    (ev[0], ev[1], ev[2], ratio)
}

fn ransac_remove_planes(points: &mut Vec<(Vector3<f64>, u8, u8, u8)>) -> usize {
    if points.len() < 100 {
        return 0;
    }
    let mut zs: Vec<f64> = points.iter().map(|(p, _, _, _)| p.z).collect();
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let z_lo = zs[zs.len() / 10];
    let z_hi = zs[9 * zs.len() / 10];
    let z_spread = z_hi - z_lo;
    let table_z = z_lo + z_spread * 0.25;

    let before = points.len();
    points.retain(|(pt, _, _, _)| pt.z > table_z);
    let removed = before - points.len();
    if removed > 0 {
        println!("  Table filter: {} pts removed (z<{:.1})", removed, table_z);
    }
    removed
}

fn filter_spatial_outliers(points: &mut Vec<(Vector3<f64>, u8, u8, u8)>) -> usize {
    let n = points.len();
    if n < 20 {
        return 0;
    }
    let mut xs: Vec<f64> = points.iter().map(|(p, _, _, _)| p.x).collect();
    let mut ys: Vec<f64> = points.iter().map(|(p, _, _, _)| p.y).collect();
    let mut zs: Vec<f64> = points.iter().map(|(p, _, _, _)| p.z).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = Vector3::new(xs[n / 2], ys[n / 2], zs[n / 2]);

    let mut dists: Vec<f64> = points.iter().map(|(p, _, _, _)| (p - med).norm()).collect();
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_dist = dists[n / 2];

    let mut devs: Vec<f64> = dists.iter().map(|&d| (d - med_dist).abs()).collect();
    devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = devs[n / 2].max(1e-3);

    let threshold = med_dist + 10.0 * mad;
    let before = points.len();
    points.retain(|(p, _, _, _)| (p - med).norm() <= threshold);
    let removed = before - points.len();
    if removed > 0 {
        println!(
            "  Outlier filter: {} pts removed (dist > {:.1})",
            removed, threshold
        );
    }
    removed
}

/// 局部 z 一致性过滤：把点分到粗格（约 40 格），每格求中位 z 并做几轮扩散填充空格，
/// 再删掉偏离局部中位表面过远的离散点（跨航线假 track 三角化出的离群点）。只删 z 离群、
/// 不碰 x/y，保留地形起伏。
fn filter_local_z_outliers(points: &mut Vec<(Vector3<f64>, u8, u8, u8)>) -> usize {
    let n = points.len();
    if n < 200 {
        return 0;
    }
    let mut mn = Vector3::new(f64::MAX, f64::MAX, f64::MAX);
    let mut mx = Vector3::new(f64::MIN, f64::MIN, f64::MIN);
    for (p, _, _, _) in points.iter() {
        mn = mn.inf(p);
        mx = mx.sup(p);
    }
    let span = (mx - mn).norm().max(1.0);
    let cell = (span / 40.0).max(0.05);
    let nx = (((mx.x - mn.x) / cell).ceil() as usize).max(1) + 1;
    let ny = (((mx.y - mn.y) / cell).ceil() as usize).max(1) + 1;
    let mut grid: Vec<Vec<f64>> = vec![Vec::new(); nx * ny];
    for (p, _, _, _) in points.iter() {
        let gx = (((p.x - mn.x) / cell).floor() as usize).min(nx - 1);
        let gy = (((p.y - mn.y) / cell).floor() as usize).min(ny - 1);
        grid[gy * nx + gx].push(p.z);
    }
    let mut medz: Vec<Option<f64>> = vec![None; nx * ny];
    for (i, g) in grid.iter().enumerate() {
        if g.len() >= 5 {
            let mut zs = g.clone();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            medz[i] = Some(zs[zs.len() / 2]);
        }
    }
    // 扩散填充空格（3 轮 8 邻域平均）
    for _ in 0..3 {
        let old = medz.clone();
        for y in 0..ny {
            for x in 0..nx {
                let idx = y * nx + x;
                if medz[idx].is_some() {
                    continue;
                }
                let mut s = 0.0;
                let mut c = 0usize;
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let xx = x as i64 + dx;
                        let yy = y as i64 + dy;
                        if xx >= 0 && yy >= 0 && xx < nx as i64 && yy < ny as i64 {
                            if let Some(v) = old[(yy * nx as i64 + xx) as usize] {
                                s += v;
                                c += 1;
                            }
                        }
                    }
                }
                if c > 0 {
                    medz[idx] = Some(s / c as f64);
                }
            }
        }
    }
    // 阈值：偏离局部中位 3 倍中位绝对偏差（对每点算 |z - medz|，取中位 MAD）
    let mut devs: Vec<f64> = Vec::new();
    for (p, _, _, _) in points.iter() {
        let gx = (((p.x - mn.x) / cell).floor() as usize).min(nx - 1);
        let gy = (((p.y - mn.y) / cell).floor() as usize).min(ny - 1);
        if let Some(m) = medz[gy * nx + gx] {
            devs.push((p.z - m).abs());
        }
    }
    if devs.len() < 50 {
        return 0;
    }
    devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = devs[devs.len() / 2].max(0.02);
    let threshold = (6.0 * mad).max(0.15);
    let before = points.len();
    points.retain(|(p, _, _, _)| {
        let gx = (((p.x - mn.x) / cell).floor() as usize).min(nx - 1);
        let gy = (((p.y - mn.y) / cell).floor() as usize).min(ny - 1);
        match medz[gy * nx + gx] {
            Some(m) => (p.z - m).abs() <= threshold,
            None => true,
        }
    });
    let removed = before - points.len();
    if removed > 0 {
        println!("  Local-z filter: {} pts removed (z dev > {:.2})", removed, threshold);
    }
    removed
}

/// 温和的局部一致性过滤：粗格（约 60 格）中位表面 + 扩散，只删偏离局部表面超过大阈值
/// （0.5 单位 ≈ 40m）的明显飞散假点。房子（高出地面 5~10m）不会被删，北部房区/葡萄园保留。
fn filter_gentle_outliers(points: &mut Vec<(Vector3<f64>, u8, u8, u8)>) -> usize {
    let n = points.len();
    if n < 200 {
        return 0;
    }
    let mut mn = Vector3::new(f64::MAX, f64::MAX, f64::MAX);
    let mut mx = Vector3::new(f64::MIN, f64::MIN, f64::MIN);
    for (p, _, _, _) in points.iter() {
        mn = mn.inf(p);
        mx = mx.sup(p);
    }
    let ext = mx - mn;
    let cell = (ext.x.max(ext.y) / 60.0).max(0.01);
    let nx = ((ext.x / cell).ceil() as usize).max(2) + 1;
    let ny = ((ext.y / cell).ceil() as usize).max(2) + 1;
    let mut grid: Vec<Vec<f64>> = vec![Vec::new(); nx * ny];
    for (p, _, _, _) in points.iter() {
        let i = ((p.x - mn.x) / cell).floor() as usize;
        let j = ((p.y - mn.y) / cell).floor() as usize;
        if i < nx && j < ny {
            grid[j * nx + i].push(p.z);
        }
    }
    let mut medz: Vec<f64> = vec![f64::NAN; nx * ny];
    for (k, g) in grid.iter().enumerate() {
        if !g.is_empty() {
            let mut g = g.clone();
            g.sort_by(|a, b| a.partial_cmp(b).unwrap());
            medz[k] = g[g.len() / 2];
        }
    }
    for _ in 0..(nx + ny) {
        let mut next = medz.clone();
        for j in 0..ny {
            for i in 0..nx {
                let k = j * nx + i;
                if !medz[k].is_nan() {
                    continue;
                }
                let mut s = 0.0;
                let mut c = 0i32;
                for (di, dj) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                    let ni = i as i64 + di;
                    let nj = j as i64 + dj;
                    if ni >= 0 && nj >= 0 && ni < nx as i64 && nj < ny as i64 {
                        let nk = nj as usize * nx + ni as usize;
                        if !medz[nk].is_nan() {
                            s += medz[nk];
                            c += 1;
                        }
                    }
                }
                if c > 0 {
                    next[k] = s / c as f64;
                }
            }
        }
        medz = next;
    }
    let threshold = 0.5;
    let before = points.len();
    // 1) z 局部一致性：删偏离局部表面太远的点
    points.retain(|(p, _, _, _)| {
        let i = ((p.x - mn.x) / cell).floor() as usize;
        let j = ((p.y - mn.y) / cell).floor() as usize;
        if i >= nx || j >= ny {
            return false;
        }
        let m = medz[j * nx + i];
        if m.is_nan() {
            return false;
        }
        (p.z - m).abs() <= threshold
    });
    // 2) 3D 距离百分位：删离质心最远的 1%（飞散假点在 x/y 上也远离主群）
    if points.len() >= 200 {
        let c = points
            .iter()
            .fold(Vector3::zeros(), |a, (p, _, _, _)| a + *p)
            / points.len() as f64;
        let mut dists: Vec<f64> = points.iter().map(|(p, _, _, _)| (p - c).norm()).collect();
        dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cutoff = dists[(dists.len() as f64 * 0.99) as usize];
        points.retain(|(p, _, _, _)| (p - c).norm() <= cutoff);
    }
    let removed = before - points.len();
    if removed > 0 {
        println!("  Gentle filter: {} pts removed (z dev > {:.2} or 1% farthest)", removed, threshold);
    }
    removed
}

fn save_sparse_reconstruction(
    sfm: &Sfm,
    features: &[ImageFeatures],
    tracks: &[Track],
    paths: &[String],
    out: &crate::types::Paths,
) {
    let num_registered = sfm.num_registered();
    println!("\n============ Final Reconstruction ============");
    println!("Cameras: {}/{} registered", num_registered, sfm.num_images);

    let mut valid_pts: Vec<(Vector3<f64>, u8, u8, u8)> = Vec::new();

    // 只为取色。预收集需要解码的图像，并行解码到 ~1024px 缩略图缓存。旧版按需串行解码整张
    // 20MP 原图并存 101×20MP×3B≈6GB 全分辨率 RGB，内存压力/换页把这一步拖到几分钟；缩略图
    // 缓存 ~200MB，颜色对可视化无影响。decode 仍全分辨率（image crate 无按缩放解码），但并行
    // 化后 101 次 decode 从串行 ~1min 降到 ~几秒。
    let mut needed: Vec<usize> = Vec::new();
    for pt in sfm.points.iter() {
        if pt.track_id == usize::MAX || !pt.xyz.x.is_finite() || pt.xyz.norm() < 0.01 {
            continue;
        }
        let track = &tracks[pt.track_id];
        for &(im, _) in &track.observations {
            if sfm.cameras[im].is_some() {
                needed.push(im);
                break;
            }
        }
    }
    needed.sort_unstable();
    needed.dedup();
    let image_cache: HashMap<usize, (RgbImage, f64)> = needed
        .par_iter()
        .filter_map(|&im| {
            let img = image::open(&paths[im]).ok()?;
            let ow = img.width() as f64;
            let thumb = img.thumbnail(1024, 1024).to_rgb8();
            let scale = thumb.width() as f64 / ow.max(1.0);
            Some((im, (thumb, scale)))
        })
        .collect();

    for pt in sfm.points.iter() {
        if pt.track_id == usize::MAX || !pt.xyz.x.is_finite() || pt.xyz.norm() < 0.01 {
            continue;
        }
        let track = &tracks[pt.track_id];
        let mut r = 128u8;
        let mut g = 128u8;
        let mut b = 128u8;
        for &(im, kp) in &track.observations {
            if sfm.cameras[im].is_some() {
                if let Some((rgb, scale)) = image_cache.get(&im) {
                    let kp_data = &features[im].keypoints[kp];
                    let px = rgb.get_pixel(
                        ((kp_data.x as f64 * scale).round() as u32).min(rgb.width() - 1),
                        ((kp_data.y as f64 * scale).round() as u32).min(rgb.height() - 1),
                    );
                    r = px[0];
                    g = px[1];
                    b = px[2];
                }
                break;
            }
        }
        valid_pts.push((pt.xyz, r, g, b));
    }

    // 温和过滤：只删明显飞散/孤立的假点（重复纹理假 track），保留地面与房子。
    let _ = filter_gentle_outliers(&mut valid_pts);

    // 规定到所有图像中心点（相机中心）包围盒 + FOV 余量的正射范围内：相机覆盖区外的点删掉。
    {
        let mut cmin = Vector3::new(f64::MAX, f64::MAX, f64::MAX);
        let mut cmax = Vector3::new(f64::MIN, f64::MIN, f64::MIN);
        let mut cam_n = 0usize;
        for cam in sfm.cameras.iter().flatten() {
            let c = cam.r.transpose() * (-cam.t);
            cmin = cmin.inf(&c);
            cmax = cmax.sup(&c);
            cam_n += 1;
        }
        if cam_n > 0 {
            // 只保留相机中心包围盒以内的数据（多视角覆盖区）；包围盒外只有边缘相机单视角
            // 看到、精度无保证，直接删。不加 FOV 余量。
            let margin = 0.0;
            let before = valid_pts.len();
            valid_pts.retain(|(p, _, _, _)| {
                p.x >= cmin.x - margin && p.x <= cmax.x + margin
                    && p.y >= cmin.y - margin && p.y <= cmax.y + margin
            });
            let removed = before - valid_pts.len();
            if removed > 0 {
                println!(
                    "  Ortho-range filter: {} pts removed (outside camera bbox)",
                    removed
                );
            }
        }
    }

    if valid_pts.is_empty() {
        println!("No valid 3D points");
        return;
    }

    let mut ply = String::new();
    ply.push_str("ply\nformat ascii 1.0\n");
    ply.push_str(&format!(
        "element vertex {}\n",
        valid_pts.len() + num_registered
    ));
    ply.push_str("property float x\nproperty float y\nproperty float z\n");
    ply.push_str("property uchar red\nproperty uchar green\nproperty uchar blue\n");
    ply.push_str("end_header\n");
    for (pt, r, g, b) in &valid_pts {
        ply.push_str(&format!("{} {} {} {} {} {}\n", pt.x, pt.y, pt.z, r, g, b));
    }
    for cam in sfm.cameras.iter().flatten() {
        let center = cam.r.transpose() * (-cam.t);
        ply.push_str(&format!("{} {} {} 255 0 0\n", center.x, center.y, center.z));
    }

    let mut mn = Vector3::new(f64::MAX, f64::MAX, f64::MAX);
    let mut mx = Vector3::new(f64::MIN, f64::MIN, f64::MIN);
    let mut sm = Vector3::zeros();
    for (pt, _, _, _) in &valid_pts {
        mn = mn.inf(pt);
        mx = mx.sup(pt);
        sm += pt;
    }
    let centroid = sm / valid_pts.len() as f64;

    fs::write(out.sparse_ply(), &ply).unwrap();

    let gps_aligned = sfm.gps_enu.iter().any(|g| g.is_some());
    let mut jposes: Vec<serde_json::Value> = Vec::new();
    for (i, cam) in sfm.cameras.iter().enumerate() {
        if let Some(c) = cam {
            let mut j = serde_json::json!({
                "image": std::path::Path::new(&paths[i]).file_stem().unwrap().to_str().unwrap(),
                "f": sfm.focal,
                "cx": sfm.cx(),
                "cy": sfm.cy(),
                "R": [[c.r[(0,0)], c.r[(0,1)], c.r[(0,2)]],
                      [c.r[(1,0)], c.r[(1,1)], c.r[(1,2)]],
                      [c.r[(2,0)], c.r[(2,1)], c.r[(2,2)]]],
                "t": [c.t.x, c.t.y, c.t.z],
            });
            if let Some(g) = sfm.gps_enu[i] {
                j["gps_z"] = serde_json::json!(g.z);
            }
            jposes.push(j);
        }
    }
    let jdata = serde_json::json!({
        "num_images": sfm.num_images,
        "num_registered": num_registered,
        "num_points": valid_pts.len(),
        "gps_aligned": gps_aligned,
        "poses": jposes,
    });
    fs::write(
        out.camera_poses_json(),
        serde_json::to_string_pretty(&jdata).unwrap(),
    )
    .unwrap();

    println!("Points:  {} with RGB color", valid_pts.len());
    println!(
        "3D bbox: [{:.2},{:.2},{:.2}] → [{:.2},{:.2},{:.2}]",
        mn.x, mn.y, mn.z, mx.x, mx.y, mx.z
    );
    println!(
        "centroid: [{:.2}, {:.2}, {:.2}]",
        centroid.x, centroid.y, centroid.z
    );
    println!(
        "Saved sparse.ply ({} pts + {} cameras, {:.1} KB)",
        valid_pts.len(),
        num_registered,
        ply.len() as f64 / 1024.0
    );
}
