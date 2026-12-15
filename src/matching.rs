use std::collections::HashMap;
use std::fs;
use std::time::Instant;

use cubecl::prelude::*;
use cubecl_runtime::server::Handle;
use image::GenericImageView;
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sift_cubecl::{KeyPoint, Sift, SiftParams};

use crate::imgproc::{feature_dimensions, MAX_IMAGE_DIMENSION};
use crate::sfm::{ransac_fundamental, MAGSAC_SIGMA_MAX_PX, RANSAC_ITERATIONS};
use crate::types::{ImageFeatures, DISTANCE_THRESHOLD, GUIDED_EPIPOLAR_THRESHOLD_PX};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedKeyPoint {
    x: f32,
    y: f32,
    scale: f32,
    octave: usize,
    first_octave: i32,
    orientation: f32,
    scale_idx: usize,
    descriptor: Vec<f32>,
}

impl CachedKeyPoint {
    fn from_parts(kp: &KeyPoint, descriptor: Vec<f32>) -> Self {
        CachedKeyPoint {
            x: kp.x,
            y: kp.y,
            scale: kp.scale,
            octave: kp.octave,
            first_octave: kp.first_octave,
            orientation: kp.orientation,
            scale_idx: kp.scale_idx,
            descriptor,
        }
    }

    fn into_parts(self) -> (KeyPoint, Vec<f32>) {
        let kp = KeyPoint {
            x: self.x,
            y: self.y,
            scale: self.scale,
            octave: self.octave,
            first_octave: self.first_octave,
            orientation: self.orientation,
            scale_idx: self.scale_idx,
        };
        (kp, self.descriptor)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct CachedImageFeatures {
    path: String,
    keypoints: Vec<CachedKeyPoint>,
}

impl From<&ImageFeatures> for CachedImageFeatures {
    fn from(f: &ImageFeatures) -> Self {
        CachedImageFeatures {
            path: f.path.clone(),
            keypoints: f
                .keypoints
                .iter()
                .zip(f.descriptors.iter())
                .map(|(kp, d)| CachedKeyPoint::from_parts(kp, d.clone()))
                .collect(),
        }
    }
}

impl From<CachedImageFeatures> for ImageFeatures {
    fn from(cf: CachedImageFeatures) -> Self {
        let mut keypoints = Vec::with_capacity(cf.keypoints.len());
        let mut descriptors = Vec::with_capacity(cf.keypoints.len());
        for ckp in cf.keypoints {
            let (kp, d) = ckp.into_parts();
            keypoints.push(kp);
            descriptors.push(d);
        }
        ImageFeatures {
            path: cf.path,
            keypoints,
            descriptors,
        }
    }
}

/// 并行提取所有图像的 SIFT 特征点，带缓存机制。
///
/// 先检查 `features_cache/` 目录下是否已有缓存 JSON 文件，命中则直接读取；
/// 否则计算 SIFT 特征并写回缓存，供后续重复运行加速。
///
/// # Arguments
///
/// * `paths` - 图像文件路径列表
/// * `first_octave` - SIFT 首层 octave 参数
///
/// # Examples
///
/// ```rust,ignore
/// let paths = load_image_paths("./images");
/// let features = extract_features(&paths, 0);
/// ```
///
/// 网格均匀挑选：把 SIFT 输出的 top-N 特征按 ~256px 网格分桶，每格保留最强的
/// `target/n_cells` 个（输入按响应降序，所以先遇到的就是强的）。这样低纹理区（房顶/农田）
/// 也能分到特征，不会被高纹理区（公路）占满预算。
fn bucket_keypoints(
    kps: Vec<KeyPoint>,
    descs: Vec<Vec<f32>>,
    w: u32,
    h: u32,
    target: usize,
) -> (Vec<KeyPoint>, Vec<Vec<f32>>) {
    let cell = 256.0f32;
    let nx = ((w as f32 / cell).ceil() as usize).max(1);
    let ny = ((h as f32 / cell).ceil() as usize).max(1);
    let per_cell = (target / (nx * ny)).max(1);
    let mut counts = vec![0usize; nx * ny];
    let mut out_k: Vec<KeyPoint> = Vec::with_capacity(target);
    let mut out_d: Vec<Vec<f32>> = Vec::with_capacity(target);
    for (kp, d) in kps.into_iter().zip(descs.into_iter()) {
        let i = ((kp.x / cell).floor() as usize).min(nx - 1);
        let j = ((kp.y / cell).floor() as usize).min(ny - 1);
        let idx = j * nx + i;
        if counts[idx] < per_cell {
            counts[idx] += 1;
            out_k.push(kp);
            out_d.push(d);
        }
    }
    (out_k, out_d)
}

/// 把描述子 L2 归一化到单位范数（SIFT 描述子距离度量要求）。纯归一化是幂等的：
/// 若 sift_cubecl 已归一化则无副作用；若未归一化（原始梯度直方图），距离会被描述子
/// 幅度主导——最近邻/次近邻几乎等距，Lowe 比率检验会全灭（0 匹配）。这里兜底归一化。
fn l2_normalize_descriptor(d: &mut [f32]) {
    let norm: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for v in d.iter_mut() {
            *v /= norm;
        }
    }
}

pub(crate) fn extract_features(paths: &[String], first_octave: i32, cache_dir: &str) -> Vec<ImageFeatures> {
    fs::create_dir_all(cache_dir).expect("Failed to create features_cache directory");

    println!(
        "Extracting SIFT features from {} images (parallel)...",
        paths.len()
    );
    let start = Instant::now();

    let atomic_cached = std::sync::atomic::AtomicU32::new(0);
    let atomic_computed = std::sync::atomic::AtomicU32::new(0);

    let sift = Sift::default();

    // 有限并发：SIFT 每图像在 GPU 上驻留高斯金字塔+梯度+DoG（约 96 字节/像素），
    // 按显存预算自动计算线程数，避免多图像并发提取导致 OOM。
    // 实际 sift-cubecl 并发开销比预估大（含中间缓冲/编译暂存），用更保守的 256 字节/像素压低并发。
    let per_image_bytes = (MAX_IMAGE_DIMENSION as usize).pow(2) * 256;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(crate::backend::parallelism(per_image_bytes))
        .build()
        .expect("build sift thread pool");

    let mut results: Vec<ImageFeatures> = pool.install(|| {
        paths
            .par_iter()
            .map(|path| {
                let stem = std::path::Path::new(path)
                    .file_stem()
                    .unwrap()
                    .to_str()
                    .unwrap();
                let cache_path = format!("{}/{}.json", cache_dir, stem);

                if let Ok(data) = fs::read_to_string(&cache_path) {
                    if let Ok(cached) = serde_json::from_str::<CachedImageFeatures>(&data) {
                        if cached.path == *path {
                            atomic_cached.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            return ImageFeatures::from(cached);
                        }
                    }
                }

                let img = image::open(path).unwrap_or_else(|_| panic!("Failed to open {}", path));
                let mut gray = img.grayscale();
                let (w, h) = gray.dimensions();
                let (nw, nh) = feature_dimensions(w, h);
                if nw != w || nh != h {
                    gray = gray.resize(nw, nh, image::imageops::FilterType::Triangle);
                }
                let mut params = SiftParams {
                    max_num_features: 32768,
                    first_octave,
                    num_octaves: 4,
                    edge_threshold: 10.0,
                    ..SiftParams::default()
                };
                params.peak_threshold = 0.01 / params.octave_resolution as f32;
                let (keypoints, descriptors) = sift.detect_and_compute(gray, &params);
                // 网格均匀挑选：SIFT 返回的 top-32768 集中在高纹理区（公路），低纹理的房顶/
                // 农田几乎没有。按 ~256px 网格每格保留最强的 target/n_cells 个，把特征铺满整图，
                // 让低纹理区也能有稀疏点。
                let (keypoints, descriptors) =
                    bucket_keypoints(keypoints, descriptors, nw, nh, 8192);

                let result = ImageFeatures {
                    path: path.clone(),
                    keypoints,
                    descriptors,
                };

                let cached: CachedImageFeatures = (&result).into();
                let json = serde_json::to_string(&cached).expect("Failed to serialize features");
                fs::write(&cache_path, json).expect("Failed to write cache file");

                atomic_computed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                result
            })
            .collect()
    });

    let cached_count = atomic_cached.load(std::sync::atomic::Ordering::Relaxed);
    let computed_count = atomic_computed.load(std::sync::atomic::Ordering::Relaxed);

    results.sort_by(|a, b| a.path.cmp(&b.path));

    // 兜底 L2 归一化：缓存里可能是 sift_cubecl 直接输出的原始描述子，未归一化时
    // 距离度量失效、比率检验全灭。归一化后再进入匹配。
    for f in results.iter_mut() {
        for d in f.descriptors.iter_mut() {
            l2_normalize_descriptor(d);
        }
    }

    let elapsed = start.elapsed();
    println!(
        "Feature extraction completed in {:.2}s ({} cached, {} computed)",
        elapsed.as_secs_f32(),
        cached_count,
        computed_count
    );
    let total: usize = results.iter().map(|f| f.keypoints.len()).sum();
    println!("  Total keypoints: {}\n", total);

    for f in &results {
        println!(
            "  {}: {} keypoints",
            std::path::Path::new(&f.path)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap(),
            f.keypoints.len()
        );
    }

    results
}

pub(crate) struct Match {
    pub(crate) img1: usize,
    pub(crate) kp1: usize,
    pub(crate) img2: usize,
    pub(crate) kp2: usize,
}

#[derive(Serialize, Deserialize)]
struct CachedPairMatches {
    img1: usize,
    img2: usize,
    matches: Vec<(usize, usize)>,
}

/// 计算两个 128 维 SIFT 描述子向量之间的欧氏距离。
///
/// 描述子距离越小表示两个特征点越相似，是特征匹配中
/// 判断相似度的基础度量。
///
/// # Arguments
///
/// * `a` - 第一个描述子向量
/// * `b` - 第二个描述子向量
///
/// # Examples
///
/// ```rust,ignore
/// let a = vec![0.0f32; 128];
/// let b = vec![1.0f32; 128];
/// let d = euclidean_distance(&a, &b);
/// assert!(d > 0.0);
/// ```
fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let diff = a[i] - b[i];
        sum += diff * diff;
    }
    sum.sqrt()
}

/// Per-image GPU descriptor buffer cache: row-major (used as database) and
/// dimension-major (used as query).
struct ImageGpu {
    row: Handle,
    transposed: Handle,
    num: usize,
    dim: usize,
}

/// Number of threads per workgroup for the K-NN kernel.
const NNK_THREADS: u32 = 64;

/// Maximum number of neighbor slots kept inside the kernel.
///
/// 只需要 top-3（Lowe 比率检验用 top-2、反向互近邻用 top-3）；之前设 8 槽并配
/// 8 层 `else if` 插入排序，反而触发了 cubecl 0.10 的复杂控制流错编译（输出全 0）。
const MAX_K: usize = 3;

/// Brute-force K-NN descriptor matching (cubecl kernel).
///
/// # Arguments
///
/// * `queries` - Query descriptors in dimension-major layout `[dim * num_query]`.
/// * `db` - Database descriptors in row-major layout `[num_db * dim]`.
/// * `num_query` - Number of query descriptors.
/// * `dim` - Descriptor dimensionality.
/// * `num_db` - Number of database descriptors.
/// * `topk_id` - Output buffer for the top-K neighbor ids, length
///   `num_query * MAX_K`.
/// * `topk_dist` - Output buffer for the top-K distances (ascending), length
///   `num_query * MAX_K`. Unfilled slots are written as `+INF`.
///
/// 注意：查询数必须由宿主显式传入（`num_query`），不能核内用 `queries.len() / dim`
/// 推算——cubecl 0.10 对 `launch_unchecked` + `ArrayArg::from_raw_parts` 下核内
/// `Array::len()` 不可靠（曾致 `nq` 算成 0，`if q < nq` 恒假 → 全核不写输出，
/// 读回全 0 距离）。mvs.rs 已证模式一律显式传 usize 长度参数。
#[cube(launch_unchecked)]
fn nnk_match_kernel(
    queries: &Array<f32>,
    db: &Array<f32>,
    num_query: usize,
    dim: usize,
    num_db: usize,
    topk_id: &mut Array<u32>,
    topk_dist: &mut Array<f32>,
) {
    let q = ABSOLUTE_POS;
    if q < num_query {
        // 升序 top-3（d0 ≤ d1 ≤ d2，id 同步）。空槽用大哨兵 1e30，宿主端 `d < 1e29` 剔除。
        // 全程用具体 f32（非泛型 F: Float）：mvs.rs 已证正确的 census/pm 内核全是具体类型、
        // 启动只有 `::<BackendRuntime>`；泛型 `F: Float` 虽能编译，但在 cubecl 0.10 上会
        // 错编译成恒 0（`F::new`/`+=`/比较全部产出 0），这正是本轮 d0 恒 0 的根因。
        let mut id0 = 0u32;
        let mut id1 = 0u32;
        let mut id2 = 0u32;
        let mut d0 = 1.0e30f32;
        let mut d1 = 1.0e30f32;
        let mut d2 = 1.0e30f32;

        // 单累加器串行求和（与 mvs.rs census_cost 一致的最简形式）。
        for j in 0..num_db {
            let db_base = j * dim;
            let mut acc = 0.0f32;
            for k in 0..dim {
                let x = queries[k * num_query + q] - db[db_base + k];
                acc += x * x;
            }

            // 3 级插入排序（严格 `<` 保证并列时保留先到者，确定性）。
            if acc < d0 {
                d2 = d1;
                id2 = id1;
                d1 = d0;
                id1 = id0;
                d0 = acc;
                id0 = u32::cast_from(j);
            } else if acc < d1 {
                d2 = d1;
                id2 = id1;
                d1 = acc;
                id1 = u32::cast_from(j);
            } else if acc < d2 {
                d2 = acc;
                id2 = u32::cast_from(j);
            }
        }

        // 写回：每查询固定 3 槽（常量偏移，升序），宿主端过滤哨兵后截断到 k。
        let base = q * 3;
        topk_id[base] = id0;
        topk_id[base + 1] = id1;
        topk_id[base + 2] = id2;
        topk_dist[base] = d0.sqrt();
        topk_dist[base + 1] = d1.sqrt();
        topk_dist[base + 2] = d2.sqrt();
    }
}

/// Computes the nearest `k` neighbors from each query descriptor to the
/// database descriptors by Euclidean distance (ascending).
///
/// # Arguments
///
/// * `client` - Backend client used to launch the kernel and read back results.
/// * `query_t` - GPU handle for the query descriptors.
/// * `db_row` - GPU handle for the database descriptors.
/// * `num_query` - Number of query descriptors.
/// * `num_db` - Number of database descriptors.
/// * `dim` - Descriptor dimensionality.
/// * `k` - Number of nearest neighbors to return per query.
///
/// # Returns
///
/// A vector with one entry per query. Each entry contains up to `k`
/// `(neighbor_index, distance)` pairs sorted by ascending Euclidean distance.
///
/// # Panics
///
/// Panics if `k` is not in `1..=MAX_K`, or if reading back the result buffers
/// fails.
fn nnk_match(
    client: &crate::backend::Client,
    query_t: &Handle,
    db_row: &Handle,
    num_query: usize,
    num_db: usize,
    dim: usize,
    k: usize,
) -> Vec<Vec<(usize, f32)>> {
    assert!(k >= 1 && k <= MAX_K, "k must be in 1..={MAX_K}");
    let id_handle = client.empty(num_query * MAX_K * core::mem::size_of::<u32>());
    let dist_handle = client.empty(num_query * MAX_K * core::mem::size_of::<f32>());

    unsafe {
        nnk_match_kernel::launch_unchecked::<crate::backend::BackendRuntime>(
            client,
            CubeCount::Static(num_query.div_ceil(NNK_THREADS as usize) as u32, 1, 1),
            CubeDim::new_1d(NNK_THREADS),
            ArrayArg::from_raw_parts(query_t.clone(), num_query * dim),
            ArrayArg::from_raw_parts(db_row.clone(), num_db * dim),
            num_query,
            dim,
            num_db,
            ArrayArg::from_raw_parts(id_handle.clone(), num_query * MAX_K),
            ArrayArg::from_raw_parts(dist_handle.clone(), num_query * MAX_K),
        );
    }

    let id_bytes = client.read_one(id_handle).expect("read topk_id");
    let dist_bytes = client.read_one(dist_handle).expect("read topk_dist");

    let ids: &[u32] = u32::from_bytes(&id_bytes);
    let dists: &[f32] = f32::from_bytes(&dist_bytes);

    crate::backend::memory_cleanup();

    (0..num_query)
        .map(|i| {
            let base = i * MAX_K;
            let mut v: Vec<(usize, f32)> = (0..MAX_K)
                .filter_map(|t| {
                    let d = dists[base + t];
                    // 哨兵：核内空槽写 1e30 → sqrt 后 ~1e15，真实归一化描述子距离 < 2.0。
                    if d < 1.0e29 {
                        Some((ids[base + t] as usize, d))
                    } else {
                        None
                    }
                })
                .collect();
            v.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            v.truncate(k);
            v
        })
        .collect()
}

/// Mutual K-nearest-neighbor (MNN) matching with a Lowe ratio test.
///
/// 每个查询关键点只保留**最近邻**，并做过滤：
/// 1. 距离阈值：最近邻描述子距离必须 < `distance_threshold`；
/// 2. Lowe 比率检验：最近邻距离必须 < `ratio_threshold * 次近邻距离`，否则视为
///    重复纹理造成的歧义匹配并丢弃；
/// 3. 互近邻：反向 top-k 邻域包含该关键点（比严格互最近邻宽松，保留更多有效匹配）。
///
/// 之前没有比率检验，重复纹理（航拍农田/房顶/树林）会让每个关键点产生大量虚假
/// 匹配（每对 ~22K），把并查集连成巨型连通分量 → build_tracks 产出 0 条 track。
///
/// # Arguments
///
/// * `client` - Backend client used to launch kernels and read back results.
/// * `a` / `b` - GPU descriptor caches for the two images, each containing both
///   row-major and dimension-major handles.
/// * `k` - 读取的近邻数（至少 2，用于比率检验）。
/// * `distance_threshold` - Absolute distance threshold.
/// * `ratio_threshold` - Lowe 比率阈值（越小越严格）。
///
/// # Returns
///
/// A vector of `(query_index, database_index)` 1:1 pairs that pass the ratio +
/// distance + mutual tests. Returns an empty vector if either side has no
/// descriptors.
///
/// # Panics
///
/// Panics if the underlying `nnk_match` calls panic, e.g. when `k` is outside
/// `1..=MAX_K` or when reading back GPU results fails.
fn mutual_knn(
    client: &crate::backend::Client,
    a: &ImageGpu,
    b: &ImageGpu,
    k: usize,
    distance_threshold: f32,
    ratio_threshold: f32,
) -> Vec<(usize, usize)> {
    if a.num == 0 || b.num == 0 {
        return Vec::new();
    }
    // 需要至少 2 个近邻做 Lowe 比率检验。
    let kk = k.max(2);
    let nn_q = nnk_match(client, &a.transposed, &b.row, a.num, b.num, a.dim, kk);
    let nn_db = nnk_match(client, &b.transposed, &a.row, b.num, a.num, b.dim, kk);

    // 一次性诊断：只对第一对打印描述子区分度统计（d0/d1 分布），用于判断 0 匹配是
    // 描述子未归一化还是场景/描述子本身不具区分度。确认后此段可删。
    static DIAG_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !DIAG_ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        let mut below = 0usize;
        let mut ratio_hist = [0usize; 10]; // <0.1, 0.2, ..., 0.9, >=0.9
        let mut d0_acc = 0.0f64;
        for neighs in nn_q.iter() {
            if let Some(&(_, d0)) = neighs.first() {
                if d0 < distance_threshold {
                    below += 1;
                    d0_acc += d0 as f64;
                    let r = match neighs.get(1) {
                        Some(&(_, d1)) if d1 > 0.0 => (d0 / d1) as f64,
                        _ => 0.0,
                    };
                    let b = ((r * 10.0) as usize).min(9);
                    ratio_hist[b] += 1;
                }
            }
        }
        let mean_d0 = if below > 0 { d0_acc / below as f64 } else { 0.0 };
        println!(
            "[diag] mutual_knn first pair: queries={} d0<{:.2}={} mean_d0={:.4} ratio_hist[<.1,.2,.3,.4,.5,.6,.7,.8,.9,>=.9]={:?}",
            nn_q.len(), distance_threshold, below, mean_d0, ratio_hist
        );
    }

    // 反向邻接：每个 b 关键点 j 记录其 top-k 邻里的 a 关键点 i（互近邻判定用）。
    // 用 top-k 而非最近邻，避免「正向有区分度、反向恰好不是最近」的有效匹配被误删。
    let mut reverse: HashMap<usize, std::collections::HashSet<usize>> = HashMap::new();
    for (j, neighs) in nn_db.iter().enumerate() {
        for (i, _) in neighs {
            reverse.entry(*i).or_default().insert(j);
        }
    }

    let mut out = Vec::new();
    for (i, neighs) in nn_q.iter().enumerate() {
        let &(j0, d0) = match neighs.first() {
            Some(v) => v,
            None => continue,
        };
        if d0 >= distance_threshold {
            continue;
        }
        // Lowe 比率检验：次近邻过近 → 歧义（重复纹理）→ 丢弃整条查询。
        // d1==0（两条描述子完全相同）时 ratio*d1=0，d0>=0 恒真 → 同样丢弃。
        if let Some(&(_, d1)) = neighs.get(1) {
            if d0 >= ratio_threshold * d1 {
                continue;
            }
        }
        // 互近邻：反向 top-k 邻域里 b 关键点 j0 必须把 a 关键点 i 列为邻居，
        // 即 reverse[i] ∋ j0 ⟺ i ∈ nn_db[j0]。不要求严格最近，保留更多有效匹配。
        if !reverse.get(&i).map_or(false, |s| s.contains(&j0)) {
            continue;
        }
        out.push((i, j0));
    }
    out
}

/// 引导匹配：利用基础矩阵 F 在未匹配关键点中按极线距离搜索几何一致的新对应点。
///
/// 对每个未使用的查询关键点沿其极线带搜索候选，再以描述子
/// 2-NN 比率检验 + 距离阈值筛选，用于在已有内点基础上增补匹配。
/// 使用空间网格分桶沿极线带采样，避免 O(n²) 全扫描。
///
/// # Arguments
///
/// * `f` - 已估计的基础矩阵
/// * `kp_a` - 图像 A 的关键点
/// * `kp_b` - 图像 B 的关键点
/// * `used_a` - 图像 A 中已匹配的关键点索引
/// * `used_b` - 图像 B 中已匹配的关键点索引
/// * `epi_threshold_px` - 极线距离阈值（像素）
/// * `desc_threshold` - 描述子距离阈值
/// * `ratio_threshold` - Lowe 比率阈值
///
/// # Examples
///
/// ```rust,ignore
/// let extra = guided_matching(&f, &kp_a, &kp_b, &used_a, &used_b, 4.0, 0.7, 0.8);
/// ```
fn guided_matching(
    f: &Matrix3<f64>,
    kp_a: &[KeyPoint],
    kp_b: &[KeyPoint],
    desc_a: &[Vec<f32>],
    desc_b: &[Vec<f32>],
    used_a: &std::collections::HashSet<usize>,
    used_b: &std::collections::HashSet<usize>,
    epi_threshold_px: f64,
    desc_threshold: f32,
    ratio_threshold: f32,
) -> Vec<(usize, usize)> {
    if kp_b.is_empty() {
        return Vec::new();
    }

    let cell = epi_threshold_px.max(8.0);

    // kp_b 的空间包围盒
    let mut xmin = f64::MAX;
    let mut xmax = f64::MIN;
    let mut ymin = f64::MAX;
    let mut ymax = f64::MIN;
    for k2 in kp_b {
        xmin = xmin.min(k2.x as f64);
        xmax = xmax.max(k2.x as f64);
        ymin = ymin.min(k2.y as f64);
        ymax = ymax.max(k2.y as f64);
    }

    // 未被匹配的 B 关键点按网格分桶
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (j, k2) in kp_b.iter().enumerate() {
        if used_b.contains(&j) {
            continue;
        }
        grid.entry(((k2.x as f64 / cell) as i64, (k2.y as f64 / cell) as i64))
            .or_default()
            .push(j);
    }

    let candidates: Vec<(usize, usize, f32)> = kp_a
        .par_iter()
        .enumerate()
        .filter(|(i, _)| !used_a.contains(i))
        .flat_map(|(i, k1)| {
            let p1 = Vector3::new(k1.x as f64, k1.y as f64, 1.0);
            let l = f * p1;
            let (lx, ly, lz) = (l.x, l.y, l.z);
            let denom = (lx * lx + ly * ly).sqrt();
            if denom < 1e-12 {
                return Vec::new();
            }

            let mut visited: std::collections::HashSet<(i64, i64)> =
                std::collections::HashSet::new();
            let mut best: Option<(f32, usize)> = None;
            let mut second: Option<f32> = None;

            // 沿极线带逐步采样网格单元，记录最近/次近描述子距离
            let consider = |j: usize, best: &mut Option<(f32, usize)>, second: &mut Option<f32>| {
                let k2 = &kp_b[j];
                let d = (lx * k2.x as f64 + ly * k2.y as f64 + lz).abs() / denom;
                if d <= epi_threshold_px {
                    let dist = euclidean_distance(&desc_a[i], &desc_b[j]);
                    if dist < desc_threshold {
                        match *best {
                            None => *best = Some((dist, j)),
                            Some((bd, _)) if dist < bd => {
                                *second = Some(bd);
                                *best = Some((dist, j));
                            }
                            Some(_) => {
                                let update = match *second {
                                    Some(s) => dist < s,
                                    None => true,
                                };
                                if update {
                                    *second = Some(dist);
                                }
                            }
                        }
                    }
                }
            };

            let probe = |cx: i64,
                         cy: i64,
                         visited: &mut std::collections::HashSet<(i64, i64)>,
                         best: &mut Option<(f32, usize)>,
                         second: &mut Option<f32>| {
                for dcx in -1i64..=1 {
                    for dcy in -1i64..=1 {
                        let key = (cx + dcx, cy + dcy);
                        if visited.insert(key) {
                            if let Some(pts) = grid.get(&key) {
                                for &j in pts {
                                    consider(j, best, second);
                                }
                            }
                        }
                    }
                }
            };

            if ly.abs() >= lx.abs() {
                let mut x = xmin;
                while x <= xmax {
                    let y = -(lx * x + lz) / ly;
                    let cx = (x / cell) as i64;
                    let cy = (y / cell) as i64;
                    probe(cx, cy, &mut visited, &mut best, &mut second);
                    x += cell;
                }
            } else {
                let mut y = ymin;
                while y <= ymax {
                    let x = -(ly * y + lz) / lx;
                    let cx = (x / cell) as i64;
                    let cy = (y / cell) as i64;
                    probe(cx, cy, &mut visited, &mut best, &mut second);
                    y += cell;
                }
            }

            match (best, second) {
                (Some((dist, j)), Some(s)) if dist < ratio_threshold * s => vec![(i, j, dist)],
                (Some((dist, j)), None) => vec![(i, j, dist)],
                _ => Vec::new(),
            }
        })
        .collect();

    let mut sorted = candidates;
    sorted.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut used_a2 = used_a.clone();
    let mut used_b2 = used_b.clone();
    let mut out = Vec::new();
    for (a, b, _) in sorted {
        if !used_a2.contains(&a) && !used_b2.contains(&b) {
            used_a2.insert(a);
            used_b2.insert(b);
            out.push((a, b));
        }
    }
    out
}

/// Matches all image pairs using mutual K-nearest-neighbor (MNN) matching
/// followed by RANSAC fundamental-matrix epipolar filtering.
///
/// # Arguments
///
/// * `features` - Features of all images.
/// * `k` - Number of neighbors kept for mutual KNN. A pair is accepted only if
///   both sides include each other in their top-`k`.
/// * `ratio_threshold` - Lowe ratio threshold, used for the mutual-KNN ratio
///   test and for guided matching augmentation.
/// * `cache_dir` - Directory used to cache the matching results.
///
/// # Returns
///
/// A vector of accepted matches across all image pairs, after MNN and RANSAC
/// filtering (plus guided-matching inliers for reliable pairs).
///
/// # Examples
///
/// ```rust,ignore
/// let matches = match_all_pairs(&features, 3, 0.8, "matches_cache/");
/// ```
pub(crate) fn match_all_pairs(
    features: &[ImageFeatures],
    k: usize,
    ratio_threshold: f32,
    cache_dir: &str,
) -> Vec<Match> {
    let num_images = features.len();

    let pairs: Vec<(usize, usize)> = (0..num_images)
        .flat_map(|i| ((i + 1)..num_images).map(move |j| (i, j)))
        .collect();

    fs::create_dir_all(cache_dir).expect("Failed to create matches_cache directory");

    println!(
        "Matching all image pairs ({} pairs, mutual K-NN + RANSAC F-matrix)...",
        pairs.len()
    );
    let start = Instant::now();
    let ransac_total = std::sync::atomic::AtomicU32::new(0);
    let cache_hit = std::sync::atomic::AtomicU32::new(0);

    let client = crate::backend::client();
    let gpus: Vec<ImageGpu> = features
        .par_iter()
        .map(|f| {
            let (row, dim, num) = crate::utils::flatten_rows(&f.descriptors);
            let transposed = crate::utils::transpose(&row, dim, num);
            let row_h = client.create_from_slice(f32::as_bytes(&row));
            let t_h = client.create_from_slice(f32::as_bytes(&transposed));
            ImageGpu {
                row: row_h,
                transposed: t_h,
                num,
                dim,
            }
        })
        .collect();

    // 一次性上传自检：读回 image0 的 GPU 描述子，核对 flatten/transpose/上传/读回是否完好。
    // 若 row[:8] 与宿主 desc0[:8] 一致而 GPU 匹配距离仍全 0，则 bug 在核（而非上传）。
    if let (Some(f0), Some(g0)) = (features.first(), gpus.first()) {
        if !f0.descriptors.is_empty() {
            let row_back = client.read_one(g0.row.clone()).expect("read row back");
            let t_back = client.read_one(g0.transposed.clone()).expect("read transposed back");
            let rows: &[f32] = f32::from_bytes(&row_back);
            let ts: &[f32] = f32::from_bytes(&t_back);
            let d0_host = &f0.descriptors[0];
            let n = 8.min(d0_host.len()).min(rows.len()).min(ts.len());
            println!(
                "[diag-upload] img0 num={} dim={} host_desc0[:{}]={:?}",
                g0.num,
                g0.dim,
                n,
                &d0_host[..n]
            );
            println!("[diag-upload]   row[:{}]={:?}", n, &rows[..n]);
            println!("[diag-upload]   transposed[:{}]={:?}", n, &ts[..n]);
        }
    }

    let all_matches: Vec<Match> = pairs
        .par_iter()
        .flat_map(|&(i, j)| {
            // 一次性 CPU 参照：直接用（已 L2 归一化的）描述子在 CPU 上算 query0 的
            // 最近/次近距离，与 GPU 侧 [diag] 对比。若 CPU d0 明显 >0 而 GPU d0≈0，
            // 说明 GPU 核/上传坏；若 CPU d0 也≈0，说明描述子本身退化。
            static CPU_REF_ONCE: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !CPU_REF_ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let dq = &features[i].descriptors;
                let db = &features[j].descriptors;
                if !dq.is_empty() && !db.is_empty() {
                    let q0 = &dq[0];
                    let mut best = f32::INFINITY;
                    let mut second = f32::INFINITY;
                    for dd in db.iter() {
                        let mut s = 0.0f32;
                        for k in 0..q0.len().min(dd.len()) {
                            let x = q0[k] - dd[k];
                            s += x * x;
                        }
                        let d = s.sqrt();
                        if d < best {
                            second = best;
                            best = d;
                        } else if d < second {
                            second = d;
                        }
                    }
                    let ratio = if second > 0.0 { best / second } else { 0.0 };
                    println!(
                        "[diag-cpu] pair ({i},{j}) query0: d0={:.4} d1={:.4} ratio={:.4} (db={} desc, dim={})",
                        best,
                        second,
                        ratio,
                        db.len(),
                        q0.len()
                    );
                }
            }

            let cache_path = format!("{}/{}_{}.json", cache_dir, i, j);

            if let Ok(data) = fs::read_to_string(&cache_path) {
                if let Ok(cached) = serde_json::from_str::<CachedPairMatches>(&data) {
                    if cached.img1 == i && cached.img2 == j {
                        cache_hit.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return cached
                            .matches
                            .into_iter()
                            .map(|(kp1, kp2)| Match {
                                img1: i,
                                kp1,
                                img2: j,
                                kp2,
                            })
                            .collect::<Vec<_>>();
                    }
                }
            }

            let cross_matches =
                mutual_knn(&client, &gpus[i], &gpus[j], k, DISTANCE_THRESHOLD, ratio_threshold);

            if cross_matches.len() < 8 {
                let empty = CachedPairMatches {
                    img1: i,
                    img2: j,
                    matches: Vec::new(),
                };
                if let Ok(json) = serde_json::to_string(&empty) {
                    let _ = fs::write(&cache_path, json);
                }
                return Vec::new();
            }

            let pts_i: Vec<Vector3<f64>> = cross_matches
                .iter()
                .map(|&(kpi, _)| {
                    let kp = &features[i].keypoints[kpi];
                    Vector3::new(kp.x as f64, kp.y as f64, 1.0)
                })
                .collect();
            let pts_j: Vec<Vector3<f64>> = cross_matches
                .iter()
                .map(|&(_, kpj)| {
                    let kp = &features[j].keypoints[kpj];
                    Vector3::new(kp.x as f64, kp.y as f64, 1.0)
                })
                .collect();

            let (f_mat, inliers) =
                ransac_fundamental(&pts_i, &pts_j, RANSAC_ITERATIONS, MAGSAC_SIGMA_MAX_PX);

            ransac_total.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

            let inlier_set: std::collections::HashSet<usize> = inliers.into_iter().collect();

            let mut pair_matches: Vec<Match> = cross_matches
                .iter()
                .enumerate()
                .filter_map(|(idx, &(kp_i, kp_j))| {
                    if inlier_set.contains(&idx) {
                        Some(Match {
                            img1: i,
                            kp1: kp_i,
                            img2: j,
                            kp2: kp_j,
                        })
                    } else {
                        None
                    }
                })
                .collect();

            // 只有当基础矩阵可靠（足够多内点）时才做引导匹配，避免在
            // 无重叠图像对上用退化 F 增补大量虚假匹配
            if pair_matches.len() >= 30 {
                let used_a: std::collections::HashSet<usize> =
                    pair_matches.iter().map(|m| m.kp1).collect();
                let used_b: std::collections::HashSet<usize> =
                    pair_matches.iter().map(|m| m.kp2).collect();
                let extra = guided_matching(
                    &f_mat,
                    &features[i].keypoints,
                    &features[j].keypoints,
                    &features[i].descriptors,
                    &features[j].descriptors,
                    &used_a,
                    &used_b,
                    GUIDED_EPIPOLAR_THRESHOLD_PX,
                    DISTANCE_THRESHOLD,
                    ratio_threshold,
                );
                for (a, b) in extra {
                    pair_matches.push(Match {
                        img1: i,
                        kp1: a,
                        img2: j,
                        kp2: b,
                    });
                }
            }

            let cached = CachedPairMatches {
                img1: i,
                img2: j,
                matches: pair_matches.iter().map(|m| (m.kp1, m.kp2)).collect(),
            };
            let json = serde_json::to_string(&cached).expect("Failed to serialize pair matches");
            fs::write(&cache_path, json).expect("Failed to write match cache file");

            pair_matches
        })
        .collect();

    let hits = cache_hit.load(std::sync::atomic::Ordering::Relaxed);
    let elapsed = start.elapsed();
    println!(
        "Matching completed in {:.2}s ({} cached, {} computed via RANSAC)",
        elapsed.as_secs_f32(),
        hits,
        ransac_total.load(std::sync::atomic::Ordering::Relaxed)
    );
    println!(
        "Found {} mutual K-NN + epipolar matches\n",
        all_matches.len()
    );

    all_matches
}
