//! Aerial surfaces with explicit vertical steps. Coordinates and tolerances are in metres.
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
type Color = (u8, u8, u8);
type Point = (f64, f64, f64);
type V = Vector3<f64>;

#[derive(Clone, Copy)]
struct Sample {
    z: f64,
    rgb: Color,
}
const EMPTY: Sample = Sample {
    z: f64::NAN,
    rgb: (128, 128, 128),
};

struct Grid {
    w: usize,
    h: usize,
    step: f64,
}
impl Grid {
    fn near(&self, i: usize, x: i32, y: i32) -> Option<usize> {
        let u = (i % self.w).checked_add_signed(x as isize)?;
        let v = (i / self.w).checked_add_signed(y as isize)?;
        (u < self.w && v < self.h).then_some(v * self.w + u)
    }

    // Vote over a neighbourhood: individual aerial returns can span several
    // storeys even within a single pixel column. Rank by horizontal support.
    fn clean(&self, s: &[Sample], i: usize, radius: i32) -> Sample {
        let p = s[i];
        if !p.z.is_finite() {
            return EMPTY;
        }
        let mut a = [EMPTY; 169];
        let mut n = 0;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                if let Some(j) = self.near(i, dx, dy) {
                    if s[j].z.is_finite() {
                        a[n] = s[j];
                        n += 1;
                    }
                }
            }
        }
        if n < 5 {
            return EMPTY;
        }
        let (_, m, _) = a[..n].select_nth_unstable_by(n / 2, |a, b| a.z.total_cmp(&b.z));
        let mut q = *m;
        if (p.z - q.z).abs() < 0.6 {
            q.rgb = p.rgb;
        }
        q
    }

    // Require horizontal support at successively larger radii. A real eave
    // has a supported half-disc on one side. A thin spire or pit does not.
    fn despike(&self, s: &[Sample]) -> Vec<Sample> {
        self.filter_support(
            s,
            &[
                (0.85, 1.25),
                (1.65, 2.25),
                (2.8, 4.0),
                (2.0, 2.6),
                (1.8, 2.6),
                (1.0, 1.5),
            ],
        )
    }
    fn filter_support(&self, s: &[Sample], passes: &[(f64, f64)]) -> Vec<Sample> {
        let mut current = s.to_vec();
        let mut changed = 0;
        for (pass, &(metres, relief)) in passes.iter().enumerate() {
            let radius = ((metres / self.step).round() as i32).clamp(2, 24);
            let mut disk = Vec::new();
            for y in -radius..=radius {
                for x in -radius..=radius {
                    if x * x + y * y <= radius * radius {
                        disk.push((x, y));
                    }
                }
            }
            let next: Vec<_> = current
                .par_iter()
                .enumerate()
                .map_init(
                    || Vec::with_capacity(disk.len()),
                    |a, i_p| {
                        let (i, &p) = i_p;
                        if !p.z.is_finite() {
                            return p;
                        }
                        // Early exit for supported surfaces. Count both high and low
                        // neighbours so slopes are not mistaken for isolated returns.
                        let mut above = 0;
                        let mut below = 0;
                        a.clear();
                        for &(x, y) in &disk {
                            let Some(j) = self.near(i, x, y) else {
                                continue;
                            };
                            let q = current[j];
                            if !q.z.is_finite() {
                                continue;
                            }
                            a.push(q);
                            above += usize::from(q.z >= p.z - relief);
                            below += usize::from(q.z <= p.z + relief);
                            if above.min(below) * 5 >= disk.len() {
                                return p;
                            }
                        }
                        if a.len() < 5 || above.min(below) * 5 >= a.len() {
                            return p;
                        }
                        let mid = a.len() / 2;
                        *a.select_nth_unstable_by(mid, |u, v| u.z.total_cmp(&v.z)).1
                    },
                )
                .collect();
            let corrections = current
                .iter()
                .zip(&next)
                .filter(|(a, b)| (a.z - b.z).abs() > 0.5)
                .count();
            changed += corrections;
            current = next;
            if corrections == 0
                && passes[pass + 1..]
                    .iter()
                    .all(|&params| params == (metres, relief))
            {
                break;
            }
        }
        println!("  unsupported height corrections: {changed}");
        current
    }
    // Do not extrapolate depth hypotheses past the survey perimeter. Require
    // existing surface on opposite sides and limit deviations from its height.
    fn envelope(&self, s: &[Sample], i: usize) -> Option<(f64, f64)> {
        if s[i].z.is_finite() {
            return None;
        }
        let r = (22. / self.step).ceil().min(160.) as i32;
        let mut best = None;
        let mut span = f64::INFINITY;
        for (x, y) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
            let ray = |sign| {
                (1..=r).find_map(|d| {
                    let z = s[self.near(i, x * sign * d, y * sign * d)?].z;
                    z.is_finite().then_some((z, d))
                })
            };
            if let (Some((a, u)), Some((b, v))) = (ray(1), ray(-1)) {
                let dist = (u + v) as f64 * self.step * ((x * x + y * y) as f64).sqrt();
                if dist < span && dist < 35. {
                    span = dist;
                    best = Some((a.min(b) - 6., a.max(b) + 6.));
                }
            }
        }
        best
    }

    // Bridge only bounded gaps. A sharp height break is propagated from its nearest
    // side instead of turning a roof and a road into a long ramp.
    fn bridge(&self, s: &[Sample], i: usize) -> Sample {
        if s[i].z.is_finite() {
            return s[i];
        }
        let r = (8.0 / self.step).ceil().clamp(3., 48.) as i32;
        let mut best = EMPTY;
        let mut score = f64::INFINITY;
        for (x, y) in [
            (1, 0),
            (0, 1),
            (1, 1),
            (1, -1),
            (2, 1),
            (1, 2),
            (-1, 2),
            (-2, 1),
        ] {
            let scale = ((x * x + y * y) as f64).sqrt();
            let ray = |sign| {
                (1..=r).find_map(|d| {
                    if d as f64 * scale > r as f64 {
                        return None;
                    }
                    let q = s[self.near(i, x * sign * d, y * sign * d)?];
                    q.z.is_finite().then_some((q, d))
                })
            };
            if let (Some((a, u)), Some((b, v))) = (ray(1), ray(-1)) {
                let dist = (u + v) as f64 * scale * self.step;
                let dz = (a.z - b.z).abs();
                let cost = dist + dz.min(3.);
                if cost >= score {
                    continue;
                }
                score = cost;
                best = if u <= v { a } else { b };
                if dz < 0.55 + 0.7 * dist {
                    best.z = (a.z * v as f64 + b.z * u as f64) / (u + v) as f64;
                }
            }
        }
        best
    }

    // Robust local least squares in grid coordinates. A second pass discounts
    // residuals from trees, eaves and adjacent roofs without flattening slopes.
    fn fit(&self, s: &[Sample], i: usize) -> Sample {
        let p = s[i];
        if !p.z.is_finite() {
            return EMPTY;
        }
        let mut plane = V::zeros();
        for pass in 0..2 {
            let mut a = Matrix3::zeros();
            let mut b = V::zeros();
            for y in -3..=3 {
                for x in -3..=3 {
                    let Some(j) = self.near(i, x, y) else {
                        continue;
                    };
                    let dz = s[j].z - p.z;
                    if !dz.is_finite() {
                        continue;
                    }
                    let d2 = (x * x + y * y) as f64;
                    let v = V::new(x as f64, y as f64, 1.);
                    let tol = if pass == 0 {
                        0.45 + self.step * d2.sqrt()
                    } else {
                        0.18 + self.step * 0.6
                    };
                    let err = (dz - plane.dot(&v)) / tol;
                    if err.abs() >= 2.0 {
                        continue;
                    }
                    let weight = 1. / ((1. + err * err).powi(2) * (1. + d2 / 6.));
                    a += v * v.transpose() * weight;
                    b += v * (dz * weight);
                }
            }
            if let Some(q) = a.lu().solve(&b) {
                plane = q;
            } else {
                break;
            }
        }
        Sample {
            z: p.z + plane.z.clamp(-0.45, 0.45),
            ..p
        }
    }
}

#[derive(Default)]
struct Surface {
    v: Vec<V>,
    c: Vec<Color>,
    f: Vec<[usize; 3]>,
    cuts: HashMap<(usize, usize), [usize; 2]>,
    segments: Vec<(usize, usize)>,
    walls: Vec<[usize; 4]>,
    setbacks: HashMap<(usize, usize), V>,
}
impl Surface {
    fn add(&mut self, v: V, c: Color) -> usize {
        self.v.push(v);
        self.c.push(c);
        self.v.len() - 1
    }
    // Smooth the plan-view contour along the source edges only. Both ends
    // of the vertical edge move together, preserving connectivity and winding.
    fn straighten(&mut self) {
        let mut neighbors: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(a, b) in &self.segments {
            neighbors.entry(a).or_default().push(b);
            neighbors.entry(b).or_default().push(a);
        }
        for _ in 0..4 {
            let mut changes = Vec::new();
            for (&(a, b), &[i, j]) in &self.cuts {
                let Some(n) = neighbors.get(&i) else { continue };
                if n.len() != 2 {
                    continue;
                }
                let mut dir = self.v[b] - self.v[a];
                dir.z = 0.;
                let mid = (self.v[n[0]] + self.v[n[1]]) * 0.5;
                let t = ((mid - self.v[a]).dot(&dir) / dir.norm_squared()).clamp(0.18, 0.82);
                let target = self.v[a] + dir * t;
                let mut delta = (target - self.v[i]) * 0.65;
                delta.z = 0.;
                changes.push((i, j, delta));
            }
            for (i, j, delta) in changes {
                self.v[i] += delta;
                self.v[j] += delta;
            }
        }
    }

    // Long, skinny triangles stretch a single photo across several storeys.
    // Split each edge identically on both incident faces and join the two
    // monotonic chains from the lowest to the highest vertex.
    fn strip_edge(
        &mut self,
        a: usize,
        b: usize,
        cache: &mut HashMap<(usize, usize), Vec<usize>>,
        chain: &mut Vec<usize>,
    ) {
        let setback = self.setbacks.get(&(a, b)).copied();
        let height = self.v[b].z - self.v[a].z;
        let n = (height / if setback.is_some() { 0.65 } else { 1.25 }).ceil() as usize;
        if n > 1 {
            let ids = cache.entry((a, b)).or_insert_with(|| {
                (1..n)
                    .map(|i| {
                        let t = i as f64 / n as f64;
                        let mix = |a: u8, b: u8| ((1. - t) * a as f64 + t * b as f64).round() as u8;
                        let (r, g, bl) = self.c[a];
                        let (u, v, w) = self.c[b];
                        let mut p = self.v[a] * (1. - t) + self.v[b] * t;
                        if let Some(delta) = setback {
                            // Hold the photo-matched lower plane, then transition
                            // back to the observed silhouette in the occluded band.
                            let taper = (delta.norm() / 0.22).clamp(0.9, 0.82 * height);
                            let r = ((self.v[b].z - p.z) / taper).min(1.);
                            p += delta * (r - (1. - t));
                        }
                        self.add(p, (mix(r, u), mix(g, v), mix(bl, w)))
                    })
                    .collect()
            });
            chain.extend_from_slice(ids);
        }
        chain.push(b);
    }
    fn split_walls(&mut self) {
        let mut cache = HashMap::new();
        let mut l = Vec::new();
        let mut r = Vec::new();
        let walls = std::mem::take(&mut self.walls);
        let faces = std::mem::take(&mut self.f);
        self.f.reserve(faces.len());
        for t in faces {
            let mut sorted = t;
            sorted.sort_unstable_by(|&a, &b| self.v[a].z.total_cmp(&self.v[b].z).then(a.cmp(&b)));
            let [a, b, c] = sorted;
            if self.v[c].z - self.v[a].z <= 1.25 {
                self.f.push(t);
                continue;
            }
            let reverse = t[(t.iter().position(|&i| i == a).unwrap() + 1) % 3] != b;
            l.clear();
            r.clear();
            self.strip_edge(a, b, &mut cache, &mut l);
            self.strip_edge(b, c, &mut cache, &mut l);
            self.strip_edge(a, c, &mut cache, &mut r);
            let mut push = |x, y, z| self.f.push(if reverse { [x, z, y] } else { [x, y, z] });
            push(a, l[0], r[0]);
            let (mut i, mut j) = (0, 0);
            while i + 2 < l.len() || j + 2 < r.len() {
                if j + 2 >= r.len() || (i + 2 < l.len() && self.v[l[i + 1]].z <= self.v[r[j + 1]].z)
                {
                    push(l[i], l[i + 1], r[j]);
                    i += 1;
                } else {
                    push(l[i], r[j + 1], r[j]);
                    j += 1;
                }
            }
            push(l[i], c, r[j]);
        }
        // Subdivide paired vertical edges directly. Diagonal cuts would introduce
        // skinny faces and round-off errors in the projected area after OBJ export.
        for [a, b, c, d] in walls {
            let (a, b, c, d) = if self.v[a].z < self.v[b].z {
                (a, b, c, d)
            } else {
                (c, d, a, b)
            };
            l.clear();
            r.clear();
            l.push(a);
            r.push(d);
            self.strip_edge(a, b, &mut cache, &mut l);
            self.strip_edge(d, c, &mut cache, &mut r);
            let (mut i, mut j) = (0, 0);
            while i + 1 < l.len() || j + 1 < r.len() {
                if j + 1 == r.len() || (i + 1 < l.len() && self.v[l[i + 1]].z <= self.v[r[j + 1]].z)
                {
                    self.f.push([l[i], l[i + 1], r[j]]);
                    i += 1;
                } else {
                    self.f.push([l[i], r[j + 1], r[j]]);
                    j += 1;
                }
            }
        }
    }
    fn cut(&mut self, a: usize, b: usize) -> [usize; 2] {
        if a > b {
            let [x, y] = self.cut(b, a);
            return [y, x];
        }
        if let Some(&pair) = self.cuts.get(&(a, b)) {
            return pair;
        }
        let m = (self.v[a] + self.v[b]) * 0.5;
        let pair = [a, b].map(|i| self.add(V::new(m.x, m.y, self.v[i].z), self.c[i]));
        self.cuts.insert((a, b), pair);
        pair
    }
    fn triangle(&mut self, t: [usize; 3], jump: f64) {
        let edges = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        let steep = edges.map(|(a, b)| (self.v[a].z - self.v[b].z).abs() > jump);
        match steep.iter().filter(|&&s| s).count() {
            0 => self.f.push(t),
            2 => {
                let k = steep.iter().position(|&s| !s).unwrap();
                let (b, c) = edges[k];
                let a = t[(k + 2) % 3];
                let [ab, ba] = self.cut(a, b);
                let [ac, ca] = self.cut(a, c);
                self.segments.push((ab.min(ba), ac.min(ca)));
                self.f.extend([[a, ab, ac], [ba, b, c], [ba, c, ca]]);
                self.walls.push([ab, ba, ca, ac]);
            }
            _ => {
                // At a junction, share every split edge with the adjacent triangle.
                let m = self.add(
                    (self.v[t[0]] + self.v[t[1]] + self.v[t[2]]) / 3.,
                    self.c[t[0]],
                );
                for (k, (a, b)) in edges.into_iter().enumerate() {
                    if steep[k] {
                        let [x, y] = self.cut(a, b);
                        self.f.extend([[a, x, m], [x, y, m], [y, b, m]]);
                    } else {
                        self.f.push([a, b, m]);
                    }
                }
            }
        }
    }
}

// Supplement gaps only. Each camera contributes at most one vote to a height
// interval, irrespective of perspective or the number of overlapping pixels.
#[derive(Clone, Copy)]
struct Vote {
    cam: usize,
    z: f32,
    x: u32,
    y: u32,
}
fn consensus(votes: &mut [Vote]) -> Option<Vote> {
    votes.sort_unstable_by(|a, b| a.z.total_cmp(&b.z));
    let mut best = 2;
    let mut chosen = None;
    let mut cams = Vec::new();
    for (i, v) in votes.iter().enumerate() {
        cams.clear();
        let mut end = i;
        for q in &votes[i..] {
            if q.z - v.z > 0.85 {
                break;
            }
            if !cams.contains(&q.cam) {
                cams.push(q.cam);
            }
            end += 1;
        }
        if cams.len() > best {
            best = cams.len();
            chosen = Some(votes[(i + end) / 2]);
        }
    }
    chosen
}
fn restore(
    grid: &Grid,
    lo: V,
    hi: V,
    s: &mut [Sample],
    paths: &[String],
    out: &crate::types::Paths,
) {
    if paths.is_empty()
        || !std::path::Path::new(&out.camera_poses_json()).is_file()
        || std::env::var("OWLRSCON_URBAN_DEPTH").as_deref() == Ok("off")
    {
        return;
    }
    let Ok(cams) = crate::texture::load_cams(paths, &out.camera_poses_json()) else {
        return;
    };
    let limits: Vec<_> = (0..s.len())
        .into_par_iter()
        .map(|i| grid.envelope(s, i))
        .collect();
    if limits.iter().all(Option::is_none) {
        return;
    }
    let mut votes = vec![Vec::new(); s.len()];
    let mut read = 0;
    for (ci, c) in cams.iter().enumerate() {
        let n = c.w as usize * c.h as usize;
        let Some((depth, cost)) = crate::texture::read_depth_cost(ci, n, &out.mvs_dm_dir()) else {
            continue;
        };
        read += 1;
        let rt = c.r.transpose();
        for y in (0..c.h).step_by(5) {
            for x in (0..c.w).step_by(5) {
                let k = (y * c.w + x) as usize;
                if cost[k] < 0.65 || depth[k] <= 0. {
                    continue;
                }
                let ray = V::new((x as f64 - c.cx) / c.f, (y as f64 - c.cy) / c.f, 1.);
                let p = c.center + rt * ray * (depth[k] as f64);
                if !(lo.x..=hi.x).contains(&p.x)
                    || !(lo.y..=hi.y).contains(&p.y)
                    || !(lo.z..=hi.z).contains(&p.z)
                {
                    continue;
                }
                let j = ((p.y - lo.y) / grid.step).round() as usize * grid.w
                    + ((p.x - lo.x) / grid.step).round() as usize;
                if limits[j].is_some_and(|(a, b)| (a..=b).contains(&p.z)) && votes[j].len() < 128 {
                    votes[j].push(Vote {
                        cam: ci,
                        z: p.z as f32,
                        x,
                        y,
                    });
                }
            }
        }
    }
    let mut by_cam = vec![Vec::new(); cams.len()];
    let mut count = 0;
    for (i, v) in votes.iter_mut().enumerate() {
        if let Some(q) = consensus(v) {
            by_cam[q.cam].push((i, q));
            count += 1;
        }
    }
    for (ci, list) in by_cam.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let Ok(im) = image::open(&cams[ci].path) else {
            continue;
        };
        let im = im.into_rgb8();
        for &(i, q) in list {
            if q.x >= im.width() || q.y >= im.height() {
                continue;
            }
            let [r, g, b] = im.get_pixel(q.x, q.y).0;
            s[i] = Sample {
                z: q.z as f64,
                rgb: (r, g, b),
            };
        }
    }
    println!("  {read} cached depth maps, {count} additional cells supported by >=3 views");
}

pub fn build(pts: &[Point], colors: Option<&[Color]>, paths: &[String], out: &crate::types::Paths) {
    let path = &out.mesh_obj();
    let now = std::time::Instant::now();
    let mut lo = V::repeat(f64::INFINITY);
    let mut hi = V::repeat(f64::NEG_INFINITY);
    for &(x, y, z) in pts {
        if x.is_finite() && y.is_finite() && z.is_finite() {
            let p = V::new(x, y, z);
            lo = lo.inf(&p);
            hi = hi.sup(&p);
        }
    }
    let ext = hi - lo;
    assert!(ext.x > 0. && ext.y > 0., "empty or degenerate XY extent");
    let step = std::env::var("OWLRSCON_URBAN_CELL")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s > 0.)
        .unwrap_or(0.20)
        .max(ext.x.max(ext.y) / 2048.);
    let w = (ext.x / step).round() as usize + 1;
    let h = (ext.y / step).round() as usize + 1;
    let grid = Grid { w, h, step };
    let mut bins = vec![Vec::new(); w * h];
    for (i, &(x, y, z)) in pts.iter().enumerate() {
        if x.is_finite() && y.is_finite() && z.is_finite() {
            bins[((y - lo.y) / step).round() as usize * w + ((x - lo.x) / step).round() as usize]
                .push(i);
        }
    }
    let raw: Vec<_> = bins
        .into_par_iter()
        .map(|mut ids| {
            if ids.is_empty() {
                return EMPTY;
            }
            ids.sort_unstable_by(|&a, &b| pts[a].2.total_cmp(&pts[b].2));
            let mut start = 0;
            let mut best = (ids.len() / 2, ids.len() / 2);
            for end in 0..ids.len() {
                while pts[ids[end]].2 - pts[ids[start]].2 > step.max(0.35) {
                    start += 1;
                }
                if end - start > best.1 - best.0 {
                    best = (start, end);
                }
            }
            let idx = ids[(best.0 + best.1) / 2];
            Sample {
                z: pts[idx].2,
                rgb: colors.map_or(EMPTY.rgb, |c| c[idx]),
            }
        })
        .collect();
    println!(
        "  urban: {w} x {h}, cell {step:.3} m, {} occupied",
        raw.iter().filter(|p| p.z.is_finite()).count()
    );
    let clean: Vec<_> = (0..raw.len())
        .into_par_iter()
        .map(|i| grid.clean(&raw, i, 4))
        .collect();
    let filled: Vec<_> = (0..raw.len())
        .into_par_iter()
        .map(|i| grid.bridge(&clean, i))
        .collect();
    let mut supplemented = filled;
    restore(&grid, lo, hi, &mut supplemented, paths, out);
    let mut filtered: Vec<_> = (0..raw.len())
        .into_par_iter()
        .map(|i| grid.bridge(&supplemented, i))
        .collect();
    for radius in [5, 4, 3] {
        filtered = (0..raw.len())
            .into_par_iter()
            .map(|i| grid.clean(&filtered, i, radius))
            .collect();
    }
    sweep::refine(&grid, lo, &mut filtered, paths, &out.camera_poses_json());
    let filtered = grid.despike(&filtered);
    let mut s: Vec<_> = (0..raw.len())
        .into_par_iter()
        .map(|i| grid.fit(&filtered, i))
        .collect();
    let mut mesh = triangulate(&grid, lo, &s);
    facade::refine(
        &mut mesh,
        paths,
        &out.camera_poses_json(),
        &grid,
        lo,
        &mut s,
    );
    mesh.split_walls();
    println!("  {} step edges", mesh.cuts.len());
    let (v, f, c) = remove_small_components_colored(mesh.v, mesh.f, mesh.c, 32);
    assert!(
        !f.is_empty(),
        "no supported urban surface, check point spacing or increase OWLRSCON_URBAN_CELL"
    );
    write_mesh_obj(&v, &f, colors.map(|_| c.as_slice()), path);
    println!(
        "  urban -> {path}: {} vertices, {} faces in {:.2}s",
        v.len(),
        f.len(),
        now.elapsed().as_secs_f32()
    );
}

fn triangulate(grid: &Grid, lo: V, s: &[Sample]) -> Surface {
    let Grid { w, h, step } = *grid;
    let mut mesh = Surface::default();
    let idx: Vec<_> = s
        .iter()
        .enumerate()
        .map(|(i, q)| {
            if q.z.is_finite() {
                mesh.add(
                    V::new(
                        lo.x + (i % w) as f64 * step,
                        lo.y + (i / w) as f64 * step,
                        q.z,
                    ),
                    q.rgb,
                )
            } else {
                usize::MAX
            }
        })
        .collect();
    let jump = (step * 3.).max(1.1);
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = y * w + x;
            let corners = [i, i + 1, i + w + 1, i + w];
            let mut t = corners.map(|j| idx[j]);
            let diag = |k: usize| (s[corners[k]].z - s[corners[k + 2]].z).abs();
            if !diag(0).is_finite() || diag(1) < diag(0) {
                t.rotate_left(1);
            }
            for tri in [[t[0], t[1], t[2]], [t[0], t[2], t[3]]] {
                if !tri.contains(&usize::MAX) {
                    mesh.triangle(tri, jump);
                }
            }
        }
    }
    mesh.straighten();
    mesh
}

/// 删除小连通分量并同步重映射顶点颜色。
fn remove_small_components_colored(
    verts: Vec<Vector3<f64>>,
    tris: Vec<[usize; 3]>,
    colors: Vec<(u8, u8, u8)>,
    min_vertices: usize,
) -> (Vec<Vector3<f64>>, Vec<[usize; 3]>, Vec<(u8, u8, u8)>) {
    if tris.is_empty() {
        return (verts, tris, colors);
    }
    let nv = verts.len();
    let mut parent: Vec<usize> = (0..nv).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for t in &tris {
        let a = find(&mut parent, t[0]);
        let b = find(&mut parent, t[1]);
        if a != b {
            parent[a] = b;
        }
        let a2 = find(&mut parent, t[0]);
        let c = find(&mut parent, t[2]);
        if a2 != c {
            parent[a2] = c;
        }
    }
    let mut comp_size: HashMap<usize, usize> = HashMap::new();
    for i in 0..nv {
        let r = find(&mut parent, i);
        *comp_size.entry(r).or_insert(0) += 1;
    }
    let mut remap: Vec<Option<usize>> = vec![None; nv];
    let mut out_v: Vec<Vector3<f64>> = Vec::new();
    let mut out_c: Vec<(u8, u8, u8)> = Vec::new();
    for i in 0..nv {
        let r = find(&mut parent, i);
        if comp_size[&r] >= min_vertices {
            remap[i] = Some(out_v.len());
            out_v.push(verts[i]);
            out_c.push(colors[i]);
        }
    }
    let mut out_f: Vec<[usize; 3]> = Vec::new();
    for t in &tris {
        if let (Some(a), Some(b), Some(c)) = (remap[t[0]], remap[t[1]], remap[t[2]]) {
            out_f.push([a, b, c]);
        }
    }
    (out_v, out_f, out_c)
}

/// 写 OBJ。若提供 `colors`（与顶点一一对应），写入 `v x y z r g b` 顶点色（r/g/b∈[0,1]）。
fn write_mesh_obj(
    verts: &[Vector3<f64>],
    tris: &[[usize; 3]],
    colors: Option<&[(u8, u8, u8)]>,
    path: &str,
) {
    let mut s = String::with_capacity(verts.len() * 40 + tris.len() * 24);
    s.push_str("# Urban mesh\n");
    if let Some(cols) = colors {
        debug_assert_eq!(cols.len(), verts.len());
        for (v, c) in verts.iter().zip(cols.iter()) {
            s.push_str(&format!(
                "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}\n",
                v.x,
                v.y,
                v.z,
                c.0 as f64 / 255.0,
                c.1 as f64 / 255.0,
                c.2 as f64 / 255.0
            ));
        }
    } else {
        for v in verts {
            s.push_str(&format!("v {:.6} {:.6} {:.6}\n", v.x, v.y, v.z));
        }
    }
    for t in tris {
        s.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
    }
    fs::write(path, &s).expect("Failed to write mesh");
}

/// 按属性名读取 ASCII PLY 的坐标和可选顶点色，跳过法向列。
pub(crate) fn load_ply(path: &str) -> (Vec<Point>, Option<Vec<Color>>) {
    let s = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[mesh] 读取 {} 失败: {}", path, e);
            return (Vec::new(), None);
        }
    };
    // 解析头：按属性名定位 x/y/z/red/green/blue 的列索引。
    let mut props: Vec<String> = Vec::new();
    for line in s.lines() {
        let t = line.trim();
        if t == "end_header" {
            break;
        }
        if let Some(rest) = t.strip_prefix("property ") {
            if let Some(name) = rest.split_whitespace().last() {
                props.push(name.to_string());
            }
        }
    }
    let pos = |name: &str| props.iter().position(|p| p.as_str() == name);
    let (Some(ix), Some(iy), Some(iz)) = (pos("x"), pos("y"), pos("z")) else {
        eprintln!("[mesh] {} 头缺少 xyz 属性", path);
        return (Vec::new(), None);
    };
    let has_color = pos("red").is_some() && pos("green").is_some() && pos("blue").is_some();
    let (ir, ig, ib) = (
        pos("red").unwrap_or(0),
        pos("green").unwrap_or(0),
        pos("blue").unwrap_or(0),
    );

    let mut pts = Vec::new();
    let mut col = Vec::new();
    let mut in_header = true;
    let max_idx = ix.max(iy).max(iz);
    let mut v = Vec::with_capacity(props.len());
    for line in s.lines() {
        if in_header {
            if line.trim() == "end_header" {
                in_header = false;
            }
            continue;
        }
        v.clear();
        v.extend(line.split_ascii_whitespace());
        if v.len() <= max_idx {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (v[ix].parse(), v[iy].parse(), v[iz].parse()) else {
            continue;
        };
        pts.push((x, y, z));
        if has_color && v.len() > ir.max(ig).max(ib) {
            let r: u8 = v[ir].parse().unwrap_or(0);
            let g: u8 = v[ig].parse().unwrap_or(0);
            let b: u8 = v[ib].parse().unwrap_or(0);
            col.push((r, g, b));
        }
    }
    let colors = if has_color && col.len() == pts.len() {
        Some(col)
    } else {
        None
    };
    (pts, colors)
}

mod sweep {
    //! Multi-view plane sweep using local height ranges and semi-global matching.
    use super::{Grid, Sample, V};
    use crate::texture::Cam;
    use rayon::prelude::*;

    const N: usize = 97;
    const MID: i32 = 48;
    const DZ: f64 = 0.2;
    const VIEWS: usize = 8;

    struct Photo {
        cam: Cam,
        grey: Vec<u8>,
        width: usize,
        height: usize,
    }
    impl Photo {
        fn load(cam: Cam) -> Option<Self> {
            let im = image::open(&cam.path).ok()?.into_luma8();
            if im.dimensions() != (cam.w, cam.h) {
                return None;
            }
            let (width, height) = (cam.w as usize / 4, cam.h as usize / 4);
            let grey = image::imageops::thumbnail(&im, width as u32, height as u32).into_raw();
            Some(Self {
                cam,
                grey,
                width,
                height,
            })
        }
        #[inline(always)]
        fn sample(&self, x: f32, y: f32) -> f32 {
            let i = x as usize;
            let j = y as usize;
            let k = j * self.width + i;
            let a = x - i as f32;
            let b = y - j as f32;
            let g = &self.grey;
            let row = |k: usize| g[k] as f32 * (1. - a) + g[k + 1] as f32 * a;
            row(k) * (1. - b) + row(k + self.width) * b
        }
    }

    // Camera-space projection is affine in the height label before perspective division.
    struct Ray<'a> {
        im: &'a Photo,
        start: V,
        delta: V,
    }
    impl Ray<'_> {
        fn patch(&self, l: usize) -> Option<[f32; 5]> {
            let c = &self.im.cam;
            let p = self.start + self.delta * l as f64;
            if p.z <= 0. {
                return None;
            }
            let f = c.f / (4. * p.z);
            let x = (p.x * f + (c.cx - 1.5) / 4.) as f32;
            let y = (p.y * f + (c.cy - 1.5) / 4.) as f32;
            let d = f * 0.16;
            if !(x > d as f32 + 1.
                && y > d as f32 + 1.
                && x < (self.im.width as f64 - d - 2.) as f32
                && y < (self.im.height as f64 - d - 2.) as f32)
            {
                return None;
            }
            let get = |i, j| self.im.sample(i, j);
            let (u, v) = ((c.r[(0, 0)] * d) as f32, (c.r[(1, 0)] * d) as f32);
            let (s, t) = ((c.r[(0, 1)] * d) as f32, (c.r[(1, 1)] * d) as f32);
            Some([
                get(x, y),
                get(x + u, y + v),
                get(x - u, y - v),
                get(x + s, y + t),
                get(x - s, y - t),
            ])
        }
    }

    fn costs(photos: &[Photo], p: V) -> [u8; N] {
        let mut near = Vec::with_capacity(photos.len());
        for im in photos {
            let c = &im.cam;
            let v = p - c.center;
            let q = c.r * v;
            if q.z <= 0.
                || (q.x * c.f / q.z).abs() > 0.46 * c.w as f64
                || (q.y * c.f / q.z).abs() > 0.46 * c.h as f64
            {
                continue;
            }
            near.push((v.x * v.x + v.y * v.y, im, q));
        }
        if near.len() > VIEWS {
            near.select_nth_unstable_by(VIEWS, |a, b| a.0.total_cmp(&b.0));
            near.truncate(VIEWS);
        }
        let rays: Vec<_> = near
            .into_iter()
            .map(|(_, im, q)| {
                let delta = im.cam.r.column(2).into_owned() * DZ;
                Ray {
                    im,
                    start: q - delta * MID as f64,
                    delta,
                }
            })
            .collect();
        std::array::from_fn(|l| {
            let prior = (l as i32 - MID).unsigned_abs() as f32;
            let mut patches = [[0f32; 5]; VIEWS];
            let mut mean = [0f32; 5];
            let mut n = 0;
            for ray in &rays {
                if let Some(a) = ray.patch(l) {
                    for k in 0..5 {
                        mean[k] += a[k];
                    }
                    patches[n] = a;
                    n += 1;
                }
            }
            if n < 4 {
                return (160. + prior) as u8;
            }
            for v in &mut mean {
                *v /= n as f32;
            }
            let mut sum = 0.;
            let mut worst = 0f32;
            for a in &patches[..n] {
                let mut err = 0.;
                for k in 0..5 {
                    err += (a[k] - mean[k]).abs().min(48.);
                }
                worst = worst.max(err);
                sum += err;
            }
            // Discount a single occluded view. The height prior breaks ties on blank walls.
            ((sum - worst) / (n - 1) as f32 + prior * 0.62 + (rays.len() - n) as f32 * 6.).min(255.)
                as u8
        })
    }

    // Label origins differ between cells. Compare absolute elevations along each path.
    fn path(prev: &[u16; N], shift: i32, local: &[u8; N], result: &mut [u16; N]) -> [u16; N] {
        let base = *prev.iter().min().unwrap();
        let get = |i: i32| {
            if (0..N as i32).contains(&i) {
                prev[i as usize] - base
            } else {
                1000
            }
        };
        std::array::from_fn(|i| {
            let j = i as i32 + shift;
            let smooth = get(j).min(7 + get(j - 1).min(get(j + 1))).min(130);
            let v = local[i] as u16 + smooth;
            result[i] += v;
            v
        })
    }

    pub(super) fn refine(grid: &Grid, lo: V, s: &mut [Sample], paths: &[String], poses: &str) {
        if paths.is_empty() || std::env::var("OWLRSCON_URBAN_SWEEP").as_deref() == Ok("off") {
            return;
        }
        let Ok(cams) = crate::texture::load_cams(paths, poses) else {
            return;
        };
        if cams.len() < 4 {
            return;
        }
        let start = std::time::Instant::now();
        let mut photos = Vec::new();
        for batch in cams.chunks(6) {
            photos.extend(
                batch
                    .par_iter()
                    .cloned()
                    .filter_map(Photo::load)
                    .collect::<Vec<_>>(),
            );
        }
        if photos.len() < 4 {
            return;
        }
        println!("  plane sweep: {} views, {} height labels", photos.len(), N);
        let z: Vec<i32> = s.iter().map(|p| (p.z / DZ).round() as i32).collect();
        let w = grid.w;
        let data: Vec<_> = s
            .par_iter()
            .enumerate()
            .map(|(i, p)| {
                if !p.z.is_finite() {
                    return [255; N];
                }
                costs(
                    &photos,
                    V::new(
                        lo.x + (i % w) as f64 * grid.step,
                        lo.y + (i / w) as f64 * grid.step,
                        z[i] as f64 * DZ,
                    ),
                )
            })
            .collect();
        drop(photos);
        let mut total = vec![[0u16; N]; s.len()];
        for (dx, dy) in [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
        ] {
            for start in 0..s.len() {
                if grid.near(start, -dx, -dy).is_some() {
                    continue;
                }
                let mut prev = [0; N];
                let mut last = z[start];
                let mut cur = Some(start);
                while let Some(i) = cur {
                    if !s[i].z.is_finite() {
                        prev = [0; N];
                    } else {
                        prev = path(&prev, z[i] - last, &data[i], &mut total[i]);
                    }
                    last = z[i];
                    cur = grid.near(i, dx, dy);
                }
            }
        }
        let initial = s.to_vec();
        for (i, p) in s.iter_mut().enumerate() {
            if !p.z.is_finite() {
                continue;
            }
            let t = &total[i];
            let l = (0..N).min_by_key(|&l| t[l]).unwrap();
            if data[i][l] >= 160 {
                continue;
            }
            let mut offset = 0.;
            if l > 0 && l + 1 < N {
                let a = (t[l - 1] - t[l]) as f64;
                let b = (t[l + 1] - t[l]) as f64;
                offset = 0.5 * (a - b) / (a + b).max(1.);
            }
            p.z = (f64::from(z[i] + l as i32 - MID) + offset) * DZ;
        }
        // Require spatial agreement before replacing the seed in vegetation or
        // repetitive textures. A supported roof edge needs only one-sided agreement.
        let accepted: Vec<_> = (0..s.len())
            .into_par_iter()
            .map(|i| {
                if !s[i].z.is_finite() {
                    return s[i];
                }
                let mut votes = 0;
                for y in -3..=3 {
                    for x in -3..=3 {
                        if let Some(j) = grid.near(i, x, y) {
                            if (s[j].z - s[i].z).abs()
                                < 0.55 + 0.12 * ((x * x + y * y) as f64).sqrt()
                            {
                                votes += 1;
                            }
                        }
                    }
                }
                if votes < 13 { initial[i] } else { s[i] }
            })
            .collect();
        let median: Vec<_> = (0..s.len())
            .into_par_iter()
            .map(|i| grid.clean(&accepted, i, 3))
            .collect();
        s.par_iter_mut().enumerate().for_each(|(i, p)| {
            let q = grid.clean(&median, i, 2);
            if q.z.is_finite() {
                *p = q;
            } else {
                *p = initial[i];
            }
        });
        println!(
            "  plane sweep finished in {:.2}s",
            start.elapsed().as_secs_f32()
        );
    }

    #[test]
    fn scanline_uses_absolute_height_and_caps_cliff_penalty() {
        let mut prev = [200; N];
        prev[44] = 20;
        let mut total = [0; N];
        let next = path(&prev, -4, &[2; N], &mut total);
        assert_eq!(next[48], 2);
        assert_eq!(next[47], 9);
        assert_eq!(next[0], 132);
        assert_eq!(total, next);
    }

    #[test]
    fn unseen_height_is_rejected() {
        let row = costs(&[], V::zeros());
        assert!(row.iter().all(|&x| x >= 160));
    }
}

mod facade {
    //! Locate recessed facades below aerial roof silhouettes. Distances in metres.
    use super::{Grid, Sample, Surface, V};
    use crate::texture::{
        Cam,
        facade::{load_gray, patch},
    };
    use image::GrayImage;
    use rayon::prelude::*;
    use std::collections::BTreeMap;

    #[derive(Clone, Copy, Debug)]
    struct Span {
        p: V, // eave
        n: V, // horizontal outward normal
        low: f64,
        length: f64,
    }
    type Tile = (i32, i32);
    fn tile(p: V) -> Tile {
        ((p.x / 2.).floor() as i32, (p.y / 2.).floor() as i32)
    }

    fn spans(mesh: &Surface) -> Vec<Span> {
        mesh.walls
            .iter()
            .filter_map(|&[a, b, c, d]| {
                let (a, b, c, d) = if mesh.v[a].z < mesh.v[b].z {
                    (a, b, c, d)
                } else {
                    (c, d, a, b)
                };
                let p = (mesh.v[b] + mesh.v[c]) * 0.5;
                let low = (mesh.v[a].z + mesh.v[d].z) * 0.5;
                let normal = V::z().cross(&(mesh.v[c] - mesh.v[b]));
                (p.z - low > 2.4).then_some(Span {
                    p,
                    n: normal.try_normalize(1e-6)?,
                    low,
                    length: normal.norm(),
                })
            })
            .collect()
    }

    // Fit a local eave direction from oriented segments. Require a continuous
    // span on both sides of the seed, not just a single tall height step.
    fn windows(spans: &[Span]) -> Vec<Span> {
        let mut bins: BTreeMap<Tile, Vec<&Span>> = BTreeMap::new();
        for s in spans {
            bins.entry(tile(s.p)).or_default().push(s);
        }
        let mut frames = Vec::new();
        for (&(x, y), seeds) in &bins {
            let mut tried = Vec::<&Span>::new();
            let mut sorted = seeds.clone();
            sorted.sort_by(|a, b| (b.p.z - b.low).total_cmp(&(a.p.z - a.low)));
            for &s in &sorted {
                if tried
                    .iter()
                    .any(|q| q.n.dot(&s.n) > 0.35 && (q.p.z - s.p.z).abs() < 2.)
                {
                    continue;
                }
                tried.push(s);
                let mut near = Vec::new();
                for i in x - 2..=x + 2 {
                    for j in y - 2..=y + 2 {
                        if let Some(ns) = bins.get(&(i, j)) {
                            for &q in ns {
                                let d = q.p - s.p;
                                if d.xy().norm_squared() < 16.
                                    && d.z.abs() < 1.45
                                    && q.n.dot(&s.n) > 0.05
                                {
                                    near.push(q);
                                }
                            }
                        }
                    }
                }
                let mut n = near
                    .iter()
                    .fold(V::zeros(), |a, q| a + q.n * q.length)
                    .try_normalize(1e-5)
                    .unwrap_or(s.n);
                let mut p = s.p;
                let mut low = s.low;
                let mut length = 0.;
                for _ in 0..3 {
                    let mut sum = V::zeros();
                    let mut norm = V::zeros();
                    let mut floor = 0.;
                    let mut mass = 0.;
                    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
                    for q in &near {
                        let d = q.p - p;
                        let w = q.length * q.n.dot(&n).max(0.) / (1. + (d.dot(&n) / 0.55).powi(2));
                        sum += w * d;
                        floor += w * q.low;
                        mass += w;
                        norm += w * q.n;
                        xx += d.x * d.x * w;
                        xy += d.x * d.y * w;
                        yy += d.y * d.y * w;
                    }
                    length = mass;
                    if mass < 2.8 {
                        break;
                    }
                    sum /= mass;
                    let theta = 0.5
                        * (2. * (xy / mass - sum.x * sum.y))
                            .atan2(xx / mass - sum.x * sum.x - yy / mass + sum.y * sum.y);
                    n = V::new(-theta.sin(), theta.cos(), 0.);
                    if n.dot(&norm) < 0. {
                        n = -n;
                    }
                    p += sum;
                    low = floor / mass;
                }
                if length < 3.3 || p.z - low < 3.1 || (p - s.p).xy().norm() > 1.7 {
                    continue;
                }
                let t = V::z().cross(&n);
                let mut bins = [false; 12];
                for q in &near {
                    let d = q.p - p;
                    if d.dot(&n).abs() < 0.48 && q.n.dot(&n) > 0.2 {
                        if let Some(b) = bins.get_mut((d.dot(&t) * 2. + 6.).floor() as i32 as usize)
                        {
                            *b = true
                        }
                    }
                }
                if bins.iter().filter(|&&b| b).count() >= 8 {
                    frames.push(Span { p, n, low, length });
                }
            }
        }
        frames
    }

    struct View<'a> {
        cam: &'a Cam,
        gray: &'a GrayImage,
        ray: V,
    }

    // A uniform patch or a single contrast edge visible in just one photo
    // cannot locate a plane. Compare rectified, exposure-corrected patches.
    fn similarity(a: &[f32; 9], b: &[f32; 9]) -> f32 {
        let mean = (a.iter().sum::<f32>() - b.iter().sum::<f32>()) / 9.;
        if mean.abs() > 36. {
            return 0.;
        }
        let mut error = 0.;
        let mut contrast = 0.;
        for k in 0..9 {
            error += (a[k] - b[k] - mean).abs();
            contrast += (a[k] - a[4]).abs().min((b[k] - b[4]).abs());
        }
        let strength = (contrast / 160.).min(1.);
        strength * (1. - (error + mean.abs() * 2.) / (70. + contrast * 0.65)).max(0.)
    }

    const D: usize = 56;
    const STEP: f64 = 0.05;
    const ZERO: f64 = 9.;
    const COLS: usize = 33;
    fn vote(views: &[View], p: V, t: V, depth: f64, below: f64) -> f32 {
        let mut samples = [None; 8];
        let mut best = 0f32;
        for (i, v) in views.iter().enumerate() {
            // Reject rays crossing the roof before reaching this facade.
            if depth > below * v.ray.x + 0.32 {
                continue;
            }
            let Some(a) = patch(v.cam, v.gray, p, t) else {
                continue;
            };
            samples[i] = Some(a);
            let mut first = 0f32;
            let mut second = 0f32;
            for j in 0..i {
                let Some(b) = samples[j] else { continue };
                let baseline = (v.ray - views[j].ray).norm();
                if baseline < 0.10 {
                    continue;
                }
                let score = similarity(&a, &b) * (baseline as f32 / 0.28).min(1.);
                second = second.max(first.min(score));
                first = first.max(score);
            }
            best = best.max((first * second).sqrt());
        }
        best
    }

    #[derive(Clone, Copy, Debug)]
    struct Plane {
        origin: Span,
        depth: f64,
        slope: f64,
        confidence: f64,
    }
    fn locate(s: Span, photos: &[(&Cam, &GrayImage)]) -> Option<Plane> {
        let t = V::z().cross(&s.n);
        let mut views = Vec::new();
        for &(cam, gray) in photos {
            let to = cam.center - s.p;
            if to.z <= 0. || to.dot(&s.n) < 0.135 * to.norm() {
                continue;
            }
            let ray = V::new(to.dot(&s.n) / to.z, to.dot(&t) / to.z, 0.);
            if patch(cam, gray, s.p - V::z() * 2., t).is_some() {
                views.push(View { cam, gray, ray });
            }
        }
        if views.len() < 3 {
            return None;
        }
        views.sort_by(|a, b| b.ray.x.total_cmp(&a.ray.x));
        views.truncate(8);
        let mut field = [[0f32; D]; COLS];
        let mut lower = field;
        let heights = (((s.p.z - s.low - 0.65) / 0.25) as usize).min(48);
        for (x, row) in field.iter_mut().enumerate() {
            let q = s.p + t * ((x as f64 - 16.) * 0.18);
            for (k, score) in row.iter_mut().enumerate() {
                let depth = (k as f64 - ZERO) * STEP;
                for h in 0..heights {
                    let below = 0.75 + h as f64 * 0.25;
                    let p = q - s.n * depth - V::z() * below;
                    let weight = vote(&views, p, t, depth, below);
                    *score += weight;
                    if below > 0.52 * (s.p.z - s.low) {
                        lower[x][k] += weight;
                    }
                }
            }
        }
        // A parapet may be easier to match than the recessed ground floor.
        // Prefer a well-localized plane below it over a less informative full-height vote.
        let main = fit(s, &field);
        match fit(s, &lower) {
            Some(p)
                if p.depth > 0.1
                    && p.confidence >= 1.8
                    && main.is_none_or(|m| p.depth > m.depth + 0.25) =>
            {
                Some(p)
            }
            _ => main,
        }
    }

    // Accumulate support along straight lines in the horizontal depth volume.
    // Capping each column reduces the influence of an isolated tree or pole.
    fn fit(s: Span, field: &[[f32; D]; COLS]) -> Option<Plane> {
        let mut scores = [(0f32, 0., 0usize); D];
        for slope in -7..=7 {
            let gradient = slope as f64 * 0.02;
            for (d, entry) in scores.iter_mut().enumerate() {
                let mut sum = 0.;
                let mut count = 0;
                for (i, row) in field.iter().enumerate() {
                    let k = (d as f64 + (i as f64 - 16.) * 0.18 * gradient / STEP).round() as i32;
                    if !(1..D as i32 - 1).contains(&k) {
                        continue;
                    }
                    let j = k as usize;
                    let value = (row[j] * 2. + row[j - 1] + row[j + 1]) * 0.25;
                    sum += value.min(2.);
                    count += usize::from(value > 0.2);
                }
                sum *= 1. - 0.012 * (slope as f32).abs();
                if sum > entry.0 {
                    *entry = (sum, gradient, count);
                }
            }
        }
        let (k, &(best, slope, count)) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0))?;
        let other = scores
            .iter()
            .enumerate()
            .filter(|(i, _)| i.abs_diff(k) >= 6)
            .map(|(_, v)| v.0)
            .fold(0., f32::max);
        if count < 8 || best < 6. || best < other * 1.1 || k < 2 || k >= D - 2 {
            return None;
        }
        Some(Plane {
            origin: s,
            depth: (k as f64 - ZERO) * STEP,
            slope,
            confidence: f64::from(best - other),
        })
    }

    pub(super) fn refine(
        mesh: &mut Surface,
        paths: &[String],
        poses: &str,
        grid: &Grid,
        lo: V,
        cells: &mut [Sample],
    ) {
        if paths.is_empty() || std::env::var("OWLRSCON_URBAN_FACADES").as_deref() == Ok("off") {
            return;
        }
        let now = std::time::Instant::now();
        let windows = windows(&spans(mesh));
        if windows.is_empty() {
            return;
        }
        let Ok(cams) = crate::texture::load_cams(paths, poses) else {
            return;
        };
        if cams.len() < 3 {
            return;
        }
        let gray = load_gray(&cams);
        let views: Vec<_> = cams
            .iter()
            .zip(&gray)
            .filter_map(|(c, g)| Some((c, g.as_ref()?)))
            .collect();
        let planes: Vec<_> = windows
            .par_iter()
            .filter_map(|s| locate(*s, &views))
            .collect();
        drop(gray);
        if planes.is_empty() {
            return;
        }
        if clean_contour(&planes, grid, lo, cells) {
            // Removing an obstruction can expose a shorter outlier at its base.
            clean_contour(&planes, grid, lo, cells);
        }
        align_eaves(&planes, grid, lo, cells);
        // Newly exposed remnants need support after the roof boundary changes.
        let mut passes = [(1.8, 2.8); 7];
        passes[0] = (1.0, 1.8);
        let supported = grid.filter_support(cells, &passes);
        *mesh = super::triangulate(grid, lo, &supported);
        insert(mesh, &planes);
        println!(
            "  facade planes: {} from {} sections in {:.2}s",
            planes.len(),
            windows.len(),
            now.elapsed().as_secs_f32()
        );
    }

    // Pool estimates predicted at the same eave, not distances from different
    // window origins. Give the local depth mode priority at changes of frontage.
    fn correction(p: V, n: V, planes: &[Plane]) -> V {
        let mut votes = Vec::new();
        for &plane in planes {
            let s = plane.origin;
            let d = p - s.p;
            if d.z.abs() > 1.4
                || d.xy().norm_squared() > 14.
                || n.dot(&s.n) < 0.62
                || d.dot(&s.n).abs() > 0.95
            {
                continue;
            }
            let axis = s.n + V::z().cross(&s.n) * plane.slope;
            let depth = (d.dot(&axis) + plane.depth) / axis.norm_squared();
            let w = plane.confidence.min(10.) * (1. - d.xy().norm_squared() / 14.).powi(2);
            votes.push((-axis * depth, w));
        }
        let mut best = V::zeros();
        let mut mass = 0.;
        for (v, _) in &votes {
            let mut sum = V::zeros();
            let mut total = 0.;
            for (q, w) in &votes {
                let weight = w / (1. + (v - q).norm_squared() / 0.12).powi(2);
                total += weight;
                sum += q * weight;
            }
            if total > mass {
                best = sum / total;
                mass = total;
            }
        }
        if mass < 0.35 || best.dot(&n) > -0.08 {
            return V::zeros();
        }
        best.cap_magnitude(2.15) * (mass / 1.8).min(1.)
    }

    fn insert(mesh: &mut Surface, planes: &[Plane]) {
        use std::collections::HashMap;
        // Index complete vertical edges. Only two-sided edges may be split:
        // boundaries and junctions must retain the original vertex pair.
        let mut index = HashMap::new();
        let mut edges = Vec::new();
        let mut links = Vec::<Vec<usize>>::new();
        let mut normals = Vec::<V>::new();
        for &[a, b, c, d] in &mesh.walls {
            let (a, b, c, d) = if mesh.v[a].z < mesh.v[b].z {
                (a, b, c, d)
            } else {
                (c, d, a, b)
            };
            let [i, j] = [(a, b), (d, c)].map(|pair| {
                *index.entry(pair).or_insert_with(|| {
                    links.push(vec![]);
                    normals.push(V::zeros());
                    edges.push(pair);
                    edges.len() - 1
                })
            });
            links[i].push(j);
            links[j].push(i);
            let n = V::z().cross(&(mesh.v[c] - mesh.v[b]));
            normals[i] += n;
            normals[j] += n;
        }
        let top = |i: usize| mesh.v[edges[i].1];
        let target: Vec<_> = edges
            .par_iter()
            .enumerate()
            .map(|(i, &(a, b))| {
                if links[i].len() != 2 || mesh.v[b].z - mesh.v[a].z < 2.6 {
                    return V::zeros();
                }
                let Some(n) = normals[i].try_normalize(1e-6) else {
                    return V::zeros();
                };
                correction(mesh.v[b], n, planes)
            })
            .collect();
        let mut shift = target.clone();
        let mut next = shift.clone();
        // Smooth the *locations*, so that residual grid stair steps are not copied
        // into the wall. Leave the two endpoints fixed and taper near corners.
        for _ in 0..32 {
            for (i, ns) in links.iter().enumerate() {
                let &[j, k] = ns.as_slice() else { continue };
                let n = normals[i];
                if n.norm_squared() < 1e-12 || (top(i).z - mesh.v[edges[i].0].z) < 2.6 {
                    continue;
                }
                let left = top(j) - top(i);
                let right = top(k) - top(i);
                let ratio = left.xy().norm() / (left.xy().norm() + right.xy().norm()).max(1e-6);
                let avg = (shift[j] + left) * (1. - ratio) + (shift[k] + right) * ratio;
                let v = shift[i] * 0.35 + avg.xy().push(0.) * 0.57 + target[i] * 0.08;
                next[i] = if -v.dot(&n) > 0.60 * v.norm() * n.norm()
                    && (target[i].norm_squared() > 0. || shift[j].norm() + shift[k].norm() > 0.12)
                {
                    v
                } else {
                    V::zeros()
                };
            }
            std::mem::swap(&mut shift, &mut next);
        }
        for d in &mut shift {
            if d.norm() < 0.07 {
                *d = V::zeros()
            }
        }
        // Both triangles of the ledge should point into the same half-space.
        // Reduce motion around concave turns until the two profiles do not cross.
        for _ in 0..20 {
            let mut bad = false;
            for (i, ns) in links.iter().enumerate() {
                for &j in ns {
                    if j <= i {
                        continue;
                    }
                    let d = top(j) - top(i);
                    let mut axis = V::z().cross(&d);
                    if axis.dot(&(normals[i] + normals[j])) < 0. {
                        axis = -axis;
                    }
                    let mut inner = V::z().cross(&(d + shift[j] - shift[i]));
                    if axis.dot(&V::z().cross(&d)) < 0. {
                        inner = -inner;
                    }
                    if axis.dot(&shift[i]) > 0.
                        || axis.dot(&shift[j]) > 0.
                        || inner.dot(&shift[i]) > 0.
                        || inner.dot(&shift[j]) > 0.
                        || inner.norm() < 0.15 * axis.norm()
                    {
                        for k in [i, j] {
                            shift[k] *= 0.7;
                            if shift[k].norm() < 0.07 {
                                shift[k] = V::zeros();
                            }
                        }
                        bad = true;
                    }
                }
            }
            if !bad {
                break;
            }
        }
        let mut profiles = HashMap::new();
        for (&(a, b), delta) in edges.iter().zip(shift) {
            if delta.norm() < 0.07 {
                continue;
            }
            let foot = mesh.add(mesh.v[a] + delta + V::z() * 0.08, mesh.c[a]);
            mesh.setbacks.insert((foot, b), delta);
            profiles.insert((a, b), foot);
        }
        println!("  recessed {} wall columns", profiles.len());
        // Keep the eave attached to its original roof, and extend the
        // ground to the new footprint with shared endpoints.
        for [a, b, c, d] in std::mem::take(&mut mesh.walls) {
            let (a, b, c, d) = if mesh.v[a].z < mesh.v[b].z {
                (a, b, c, d)
            } else {
                (c, d, a, b)
            };
            let u = profiles.get(&(a, b)).copied().unwrap_or(a);
            let w = profiles.get(&(d, c)).copied().unwrap_or(d);
            if a != u {
                mesh.f.push([a, u, d]);
            }
            if d != w {
                mesh.f.push([u, w, d]);
            }
            mesh.walls.push([u, b, c, w]);
        }
    }

    // Remove short, intermediate-height protrusions immediately in front of an
    // image-supported facade. Require matching street heights on opposite sides.
    // Preserve continuous foreground objects and genuine gaps in the survey.
    fn clean_contour(planes: &[Plane], grid: &Grid, lo: V, cells: &mut [Sample]) -> bool {
        let mut votes = BTreeMap::<usize, (f64, Sample)>::new();
        let center = |i: usize| {
            V::new(
                lo.x + (i % grid.w) as f64 * grid.step,
                lo.y + (i / grid.w) as f64 * grid.step,
                cells[i].z,
            )
        };
        let index = |p: V| -> Option<usize> {
            let x = ((p.x - lo.x) / grid.step).round() as i32;
            let y = ((p.y - lo.y) / grid.step).round() as i32;
            grid.near(0, x, y)
        };
        let radius = (3.4 / grid.step).ceil().min(32.) as i32;
        for plane in planes {
            if plane.confidence < 2. || plane.depth < 0.25 {
                continue;
            }
            let s = plane.origin;
            let Some(root) = index(s.p) else { continue };
            let t = V::z().cross(&s.n);
            for x in -radius..=radius {
                for y in -radius..=radius {
                    let Some(i) = grid.near(root, x, y) else {
                        continue;
                    };
                    let p = center(i);
                    let d = p - s.p;
                    let across = d.dot(&s.n);
                    let along = d.dot(&t).abs();
                    if !p.z.is_finite()
                        || along > 2.8
                        || !(-0.28..1.45).contains(&across)
                        || d.z > -1.65
                    {
                        continue;
                    }
                    let find = |dir: V| -> Option<(Sample, f64)> {
                        for j in 1..=14 {
                            let dist = 0.18 * j as f64;
                            let q = cells[index(p + dir * dist + s.n * 0.5)?];
                            if q.z.is_finite() && (q.z - s.low).abs() < 3.25 && q.z < p.z - 1.25 {
                                return Some((q, dist));
                            }
                        }
                        None
                    };
                    let (Some((a, da)), Some((b, db))) = (find(-t), find(t)) else {
                        continue;
                    };
                    if (a.z - b.z).abs() > 0.65 || da + db > 3.35 {
                        continue;
                    }
                    let z = (a.z * db + b.z * da) / (da + db);
                    // Require support in front as well, avoiding a slot in vegetation.
                    let Some(k) = index(p + s.n * 1.7) else {
                        continue;
                    };
                    if !cells[k].z.is_finite() || (cells[k].z - z).abs() >= 0.85 {
                        continue;
                    }
                    let score = plane.confidence / (1. + along + da + db);
                    let entry = votes.entry(i).or_insert((0., cells[i]));
                    if score > entry.0 {
                        *entry = (
                            score,
                            Sample {
                                z,
                                rgb: if da < db { a.rgb } else { b.rgb },
                            },
                        );
                    }
                }
            }
        }
        let count = votes.len();
        if count == 0 {
            return false;
        }
        // Avoid leaving thin pillars or notches at the edge of the edited band.
        let mut nearby = std::collections::BTreeSet::new();
        for (i, (_, v)) in votes {
            cells[i] = v;
            for dy in -4..=4 {
                for dx in -4..=4 {
                    if let Some(k) = grid.near(i, dx, dy) {
                        nearby.insert(k);
                    }
                }
            }
        }
        for radius in [4, 3] {
            let corrections: Vec<_> = nearby
                .iter()
                .copied()
                .filter(|&k| cells[k].z.is_finite())
                .filter_map(|k| {
                    let q = grid.clean(cells, k, radius);
                    (q.z.is_finite() && (q.z - cells[k].z).abs() > 1.5).then_some((k, q))
                })
                .collect();
            for (i, p) in corrections {
                cells[i] = p;
            }
        }
        println!("  facade contour: {count} supported street corrections");
        count > 0
    }

    // Fit the footprint and the eave independently. In the narrow ambiguous
    // strip between roof and street, keep a step at the consensus eave when
    // two or more photo windows agree and both height levels are supported.
    fn align_eaves(planes: &[Plane], grid: &Grid, lo: V, cells: &mut [Sample]) {
        let index = |p: V| {
            let x = ((p.x - lo.x) / grid.step).round() as i32;
            let y = ((p.y - lo.y) / grid.step).round() as i32;
            grid.near(0, x, y)
        };
        let mut votes = BTreeMap::<usize, Vec<(f64, f64, Sample, Sample)>>::new();
        let radius = (3. / grid.step).ceil().min(32.) as i32;
        for plane in planes {
            let s = plane.origin;
            if plane.confidence < 2. || plane.depth < 0.20 {
                continue;
            }
            let Some(root) = index(s.p) else { continue };
            let t = V::z().cross(&s.n);
            for y in -radius..=radius {
                for x in -radius..=radius {
                    let Some(i) = grid.near(root, x, y) else {
                        continue;
                    };
                    if !cells[i].z.is_finite() {
                        continue;
                    }
                    let p = V::new(
                        lo.x + (i % grid.w) as f64 * grid.step,
                        lo.y + (i / grid.w) as f64 * grid.step,
                        0.,
                    );
                    let along = (p - s.p).dot(&t);
                    let d = (p - s.p).dot(&s.n);
                    if d.abs() > 0.6 || along.abs() > 2.7 {
                        continue;
                    }
                    let q = s.p + t * along;
                    let sample = |r: f64| {
                        index(q + s.n * r)
                            .map(|k| cells[k])
                            .filter(|v| v.z.is_finite())
                    };
                    let (Some(a), Some(b), Some(c), Some(e)) =
                        (sample(-0.8), sample(-0.55), sample(0.8), sample(1.25))
                    else {
                        continue;
                    };
                    if (a.z - b.z).abs() > 0.6
                        || (s.p.z - b.z).abs() > 1.5
                        || (c.z - e.z).abs() > 0.6
                        || b.z - c.z < 3.
                        || (s.low - c.z).abs() > 3.2
                    {
                        continue;
                    }
                    votes.entry(i).or_default().push((
                        d,
                        plane.confidence.min(10.) / (1. + along * along),
                        b,
                        c,
                    ));
                }
            }
        }
        let mut count = 0;
        for (i, v) in votes {
            if v.len() < 2 {
                continue;
            }
            let (_, _, roof, street) = *v.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            let mut mass = 0.;
            let mut distance = 0.;
            let mut n = 0;
            for (d, w, a, b) in v {
                if (a.z - roof.z).abs() < 0.75 && (b.z - street.z).abs() < 0.75 {
                    mass += w;
                    distance += d * w;
                    n += 1;
                }
            }
            if n < 2 || mass < 2. || distance.abs() > 0.45 * mass {
                continue;
            }
            let replacement = if distance < 0. { roof } else { street };
            let z = cells[i].z;
            if z > roof.z + 0.6 || z < street.z - 0.6 || (z - replacement.z).abs() < 1.2 {
                continue;
            }
            cells[i] = replacement;
            count += 1;
        }
        println!("  aligned {count} eave cells");
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        fn span() -> Span {
            Span {
                p: V::new(0., 0., 7.),
                n: -V::y(),
                low: 0.,
                length: 5.,
            }
        }
        #[test]
        fn recover_sloping_wall_from_support_while_rejecting_ambiguous_matches() {
            let mut data = [[0f32; D]; COLS];
            assert!(fit(span(), &data).is_none());
            for (i, row) in data.iter_mut().enumerate() {
                let j = (ZERO + (1.25 + (i as f64 - 16.) * 0.18 * 0.06) / STEP).round() as usize;
                row[j] = 4.;
            }
            let p = fit(span(), &data).unwrap();
            assert!((p.depth - 1.25).abs() < 0.06);
            assert!((p.slope - 0.06).abs() < 0.021);
            for row in &mut data {
                let old = *row;
                for k in 0..D - 18 {
                    row[k] += old[k + 18];
                }
            }
            assert!(fit(span(), &data).is_none());
        }

        #[test]
        fn blind_areas_do_not_move_and_opposite_faces_do_not_vote() {
            let s = span();
            assert_eq!(similarity(&[100.; 9], &[102.; 9]), 0.);
            assert!(locate(s, &[]).is_none());
            let planes = [Plane {
                origin: s,
                depth: 1.25,
                slope: 0.,
                confidence: 10.,
            }];
            assert_eq!(correction(s.p, -s.n, &planes), V::zeros());
            assert_eq!(correction(s.p + V::x() * 8., s.n, &planes), V::zeros());
            assert!((correction(s.p, s.n, &planes) - 1.25 * V::y()).norm() < 1e-8);
        }
        #[test]
        fn recessed_wall_shares_edges_and_keeps_original_eave() {
            let mut mesh = Surface::default();
            for i in 0..31 {
                let x = (i as f64 - 15.) * 0.2;
                for h in [0., 7.] {
                    mesh.add(V::new(x, 0., h), super::super::EMPTY.rgb);
                }
                if i > 0 {
                    let j = 2 * i;
                    mesh.walls.push([j, j + 1, j - 1, j - 2]);
                }
            }
            let original = mesh.v.clone();
            let planes = [Plane {
                origin: span(),
                depth: 1.3,
                slope: 0.,
                confidence: 10.,
            }];
            insert(&mut mesh, &planes);
            assert!(!mesh.setbacks.is_empty());
            mesh.split_walls();
            assert_eq!(&mesh.v[..original.len()], &original);
            assert!(
                mesh.v
                    .iter()
                    .any(|p| p.x.abs() < 0.25 && p.y > 1.2 && p.z < 1.)
            );
            let mut incidence = BTreeMap::new();
            for t in mesh.f {
                let [a, b, c] = t.map(|k| mesh.v[k]);
                assert!((b - a).cross(&(c - a)).norm() > 1e-8);
                for k in 0..3 {
                    let i = t[k];
                    let j = t[(k + 1) % 3];
                    *incidence.entry((i.min(j), i.max(j))).or_insert(0) +=
                        if i < j { 1 } else { -1 };
                }
            }
            for ((a, b), net) in incidence {
                let p = mesh.v[a];
                let q = mesh.v[b];
                if p.z == q.z && (p.z == 0. || p.z == 7.) || p.x == q.x && p.x.abs() > 2.99 {
                    continue;
                }
                assert_eq!(net, 0, "unpaired edge {p:?} {q:?}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_narrow_pillars_and_pits_but_keep_eaves() {
        let grid = Grid {
            w: 61,
            h: 41,
            step: 0.2,
        };
        let mut s: Vec<_> = (0..grid.w * grid.h)
            .map(|i| Sample {
                z: if i % grid.w < 30 { 0. } else { 9. },
                ..EMPTY
            })
            .collect();
        for y in 19..=21 {
            for x in 12..=14 {
                s[y * grid.w + x].z = 12.;
                s[y * grid.w + x + 30].z = -3.;
            }
        }
        let clean = grid.despike(&s);
        for (i, p) in clean.iter().enumerate() {
            assert_eq!(p.z, if i % grid.w < 30 { 0. } else { 9. });
        }
    }

    #[test]
    fn split_shares_vertices_along_the_common_wall_edge() {
        let mut mesh = Surface::default();
        for (x, z) in [(0., 0.), (0., 8.), (1., 8.), (1., 0.), (2., 7.), (2., 0.)] {
            mesh.add(V::new(x, 0., z), EMPTY.rgb);
        }
        mesh.walls.extend([[0, 1, 2, 3], [3, 2, 4, 5]]);
        mesh.split_walls();
        let mut shared = HashMap::new();
        for t in mesh.f {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if mesh.v[a].x == 1. && mesh.v[b].x == 1. {
                    *shared.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
        }
        assert_eq!(shared.len(), 7);
        assert!(shared.values().all(|&n| n == 2));
    }

    #[test]
    fn roof_step_shares_wall_and_preserves_area() {
        let mut mesh = Surface::default();
        for (x, y, z) in [(0., 0., 4.), (1., 0., 0.), (1., 1., 0.), (0., 1., 4.)] {
            mesh.add(V::new(x, y, z), EMPTY.rgb);
        }
        mesh.triangle([0, 1, 2], 1.);
        mesh.triangle([0, 2, 3], 1.);
        mesh.straighten();
        mesh.split_walls();
        assert_eq!(mesh.cuts.len(), 3);
        let mut area = V::zeros();
        for &[a, b, c] in &mesh.f {
            let normal = (mesh.v[b] - mesh.v[a]).cross(&(mesh.v[c] - mesh.v[a]));
            assert!(normal.norm() > 0. && normal.z >= 0.);
            area += normal * 0.5;
        }
        assert!((area - V::new(4., 0., 1.)).norm() < 1e-8);
    }

    #[test]
    fn require_distinct_views_at_consistent_height() {
        let vote = |cam, z| Vote { cam, z, x: 0, y: 0 };
        let mut v = [vote(1, 10.), vote(1, 10.1), vote(2, 10.2), vote(3, 15.)];
        assert!(consensus(&mut v).is_none());
        v[3] = vote(3, 10.3);
        assert!(consensus(&mut v).is_some());
    }

    #[test]
    fn plane_fit_preserves_pitch_and_rejects_spike() {
        let g = Grid {
            w: 11,
            h: 11,
            step: 0.2,
        };
        let mut s: Vec<_> = (0..121)
            .map(|i| Sample {
                z: (i % 11) as f64 * 0.1,
                ..EMPTY
            })
            .collect();
        assert!((g.fit(&s, 60).z - 0.5).abs() < 1e-9);
        s[60].z = 15.;
        assert!((g.clean(&s, 60, 4).z - 0.5).abs() < 1e-9);
    }

    #[test]
    fn no_extrapolation_past_survey_boundary() {
        let g = Grid {
            w: 11,
            h: 11,
            step: 0.2,
        };
        let mut s = vec![EMPTY; 121];
        s[59].z = 10.;
        assert!(g.envelope(&s, 60).is_none());
        assert!(g.bridge(&s, 60).z.is_nan());
        s[61].z = 10.;
        assert!(g.envelope(&s, 60).is_some());
        assert_eq!(g.bridge(&s, 60).z, 10.);
    }
}
