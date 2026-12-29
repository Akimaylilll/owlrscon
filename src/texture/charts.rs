//! A common photographic coordinate system for an entire facade.
//! The OBJ stays in world coordinates. A supported plane removes depth
//! jitter in texture space so that a window can span hundreds of triangles.
use super::{ATLAS_MAX_SIDE, Cam, Choices, apply_gain, project, sample_rgb};
use image::RgbImage;
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

type V = Vector3<f64>;
type Tile = (i32, i32);
fn tile(p: V) -> Tile {
    ((p.x / 4.).floor() as i32, (p.y / 4.).floor() as i32)
}

#[derive(Clone, Copy)]
struct Sample {
    p: V,
    n: V,
    area: f64,
}
#[derive(Clone, Copy, Debug)]
struct Plane {
    p: V,
    n: V, // horizontal component has unit length
    t: V, // horizontal tangent
}
impl Plane {
    fn at(&self, s: f64, h: f64) -> V {
        let n = self.n.xy().push(0.);
        self.p + self.t * s + V::z() * h - n * (self.n.z * h)
    }
    // A sloping eave transition projects a vertical jamb onto a diagonal.
    // Intersect the horizontal bearing to the foot of the wall with each
    // height slice so that the column retains its bearing in the photo.
    fn sample(&self, eye: V, s: f64, h: f64) -> V {
        let eye = eye - self.p;
        let lateral = eye.dot(&self.t);
        let range = eye.dot(&self.n.xy().push(0.));
        let reference = (range - 3. * self.n.z).max(1.);
        let ratio = ((range + self.n.z * h) / reference).clamp(0.8, 1.2);
        self.at(lateral + (s - lateral) * ratio, h)
    }
    fn uv(&self, p: V) -> (f64, f64) {
        let d = p - self.p;
        (self.t.dot(&d), d.z)
    }
    // A dormer may share vertices with the eave. Extending the lower
    // facade across a recessed, upward-facing step samples roof tiles.
    fn above_eave(&self, q: Sample) -> bool {
        let d = q.p - self.p;
        let setback = -d.dot(&self.n);
        // Projecting balconies can have the same slope as a roof edge.
        // Require an actual step back before breaking the wall chart.
        d.z > 1. && (setback > 0.55 || (setback > 0.24 && q.n.z > 0.22 && q.n.z - self.n.z > 0.30))
    }
}

struct Candidate {
    plane: Plane,
    score: f64,
    left: f64,
    right: f64,
    low: f64,
    high: f64,
}

// Estimate distance along the seed normal as a function of horizontal
// position and height. Reject parallel walls across the street and weight by
// surface area instead of triangle count (wall subdivision is nonuniform).
fn fit(seed: Sample, near: &[&Sample]) -> Option<Candidate> {
    let n = seed.n.xy().try_normalize(1e-6)?.push(0.);
    let t = V::z().cross(&n);
    let mut model = V::new(0., 0., -seed.n.z.clamp(-0.25, 0.25));
    let mut center = V::zeros();
    let mut area = 0.;
    for (reach, width) in [(4., 0.62), (6., 0.55), (9., 0.45), (11., 0.40)] {
        let mut a = Matrix3::<f64>::zeros();
        let mut b = V::zeros();
        let mut sum = V::zeros();
        for q in near {
            let d = q.p - seed.p;
            let along = d.dot(&t);
            if along.abs() > reach || d.z.abs() > 10. {
                continue;
            }
            let dist = n.dot(&d);
            let row = V::new(1., along, d.z);
            let residual = (dist - row.dot(&model)) / width;
            if residual.abs() > 3. {
                continue;
            }
            let w = q.area * q.n.dot(&n).max(0.) / (1. + residual * residual).powi(2);
            a += row * row.transpose() * w;
            b += row * (w * dist);
            sum += row * w;
        }
        area = a[(0, 0)];
        if area < 2.8 {
            return None;
        }
        center = sum / area;
        model = a.try_inverse()? * b;
        if model.y.abs() > 0.85 || model.z.abs() > 0.45 {
            return None;
        }
    }
    let mut normal = n - t * model.y;
    normal.z = -model.z;
    normal /= normal.xy().norm();
    let plane = Plane {
        p: seed.p + n * model.dot(&center) + t * center.y + V::z() * center.z,
        n: normal,
        t: V::z().cross(&normal),
    };
    let mut bins = [[0f64; 2]; 32];
    let mut low = 0f64;
    let mut high = 0f64;
    let mut support = 0.;
    for q in near {
        let d = q.p - plane.p;
        let h = d.z;
        let r = plane.n.dot(&d).abs();
        let s = d.dot(&plane.t);
        if r > 0.48 || s.abs() >= 16. || h.abs() > 10. || q.n.dot(&plane.n) < 0.52 {
            continue;
        }
        let w = q.area * (1. - r);
        bins[(s + 16.).floor() as usize][usize::from(h > 0.)] += w;
        support += w;
        low = low.min(h);
        high = high.max(h);
    }
    let mut left = 16;
    let mut right = 16;
    // Brief interruptions (balconies, tree crowns) should not split the
    // photograph into independently registered fragments.
    for j in (0..16).rev() {
        if left - j > 4 {
            break;
        }
        if bins[j][0] + bins[j][1] > 0.4 {
            left = j
        }
    }
    for j in 16..32 {
        if j - right > 3 {
            break;
        }
        if bins[j][0] + bins[j][1] > 0.4 {
            right = j + 1
        }
    }
    if right - left < 4 || high - low < 2.5 || area < 6. {
        return None;
    }
    let both = bins[left..right]
        .iter()
        .filter(|b| b[0].min(b[1]) > 0.3)
        .count();
    if both < 2 {
        return None;
    }
    Some(Candidate {
        plane,
        score: area + support * 0.25 + both as f64,
        left: left as f64 - 16.6,
        right: right as f64 - 15.4,
        low: low - 0.65,
        high: high + 0.65,
    })
}

fn candidates(samples: &[(usize, Sample)]) -> Vec<Candidate> {
    let mut bins = BTreeMap::<Tile, Vec<usize>>::new();
    let mut seeds = BTreeMap::new();
    let mut voxels = BTreeMap::new();
    for &(_, q) in samples {
        let dir = ((q.n.y.atan2(q.n.x) * 4. / std::f64::consts::PI).round() as i32).rem_euclid(8);
        let key = (
            (q.p.x * 2.).floor() as i32,
            (q.p.y * 2.).floor() as i32,
            (q.p.z * 2.).floor() as i32,
            dir,
        );
        let entry = voxels.entry(key).or_insert((V::zeros(), V::zeros(), 0.));
        entry.0 += q.p * q.area;
        entry.1 += q.n * q.area;
        entry.2 += q.area;
    }
    let compressed: Vec<_> = voxels
        .into_values()
        .map(|(p, n, area)| Sample {
            p: p / area,
            n: n.normalize(),
            area,
        })
        .collect();
    for (i, q) in compressed.iter().enumerate() {
        let key = tile(q.p);
        bins.entry(key).or_default().push(i);
        let dir = ((q.n.y.atan2(q.n.x) * 4. / std::f64::consts::PI).round() as i32).rem_euclid(8);
        let seed = seeds
            .entry((key, dir))
            .or_insert((V::zeros(), V::zeros(), 0.));
        seed.0 += q.p * q.area;
        seed.1 += q.n * q.area;
        seed.2 += q.area;
    }
    let seeds: Vec<_> = seeds
        .into_iter()
        .filter(|(_, (_, _, a))| *a > 1.25)
        .collect();
    let mut result: Vec<_> = seeds
        .par_iter()
        .filter_map(|&(((x, y), _), (p, n, area))| {
            let seed = Sample {
                p: p / area,
                n: n.normalize(),
                area,
            };
            let mut near = Vec::new();
            for i in x - 3..=x + 3 {
                for j in y - 3..=y + 3 {
                    let Some(js) = bins.get(&(i, j)) else {
                        continue;
                    };
                    for &v in js {
                        let q = &compressed[v];
                        let d = q.p - seed.p;
                        if q.n.dot(&seed.n) > 0.3 && d.dot(&seed.n).abs() < 6. && d.z.abs() < 11. {
                            near.push(q)
                        }
                    }
                }
            }
            fit(seed, &near)
        })
        .collect();
    result.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.plane.p.x.total_cmp(&b.plane.p.x))
    });
    result
}

pub(super) struct Chart {
    pub cam: usize,
    plane: Plane,
    left: f64,
    top: f64,
    su: f64,
    sv: f64,
    pub w: u32,
    pub h: u32,
    pub x: u32,
    pub y: u32,
    pub faces: Vec<usize>,
}
const PAD: u32 = 3;
impl Chart {
    fn new(
        cam: usize,
        c: &Cam,
        plane: Plane,
        faces: Vec<usize>,
        verts: &[V],
        tris: &[[usize; 3]],
    ) -> Self {
        let (mut left, mut right, mut low, mut top) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for &i in &faces {
            for v in tris[i] {
                let (s, h) = plane.uv(verts[v]);
                left = left.min(s);
                right = right.max(s);
                low = low.min(h);
                top = top.max(h);
            }
        }
        let area = faces
            .iter()
            .map(|&i| {
                let [a, b, d] = tris[i].map(|j| verts[j]);
                (b - a).cross(&(d - a)).norm() * 0.5
            })
            .sum::<f64>();
        let scale = (area * 2. / ((right - left) * (top - low)).max(0.01))
            .sqrt()
            .clamp(0.3, 1.);
        let (x, y, z) = project(c, &plane.sample(c.center, 0., 0.));
        let rate = |a, b| {
            let (u, v, _) = project(c, &plane.sample(c.center, a, b));
            (u - x).hypot(v - y)
        };
        let dim = |metres: f64, px: f64| {
            (metres * px.clamp(12., 56.) * scale)
                .ceil()
                .clamp(2., (ATLAS_MAX_SIDE - 2 * PAD) as f64) as u32
        };
        let w = dim(right - left, rate(1., 0.));
        let h = dim(top - low, rate(0., 1.).max(c.f / z * 0.5));
        Self {
            cam,
            plane,
            left,
            top,
            su: w as f64 / (right - left).max(1e-6),
            sv: h as f64 / (top - low).max(1e-6),
            w: w + 2 * PAD,
            h: h + 2 * PAD,
            x: 0,
            y: 0,
            faces,
        }
    }
    pub fn uv(&self, p: V) -> (f64, f64) {
        let (s, h) = self.plane.uv(p);
        (
            (self.x + PAD) as f64 + (s - self.left) * self.su,
            (self.y + PAD) as f64 + (self.top - h) * self.sv,
        )
    }
    pub fn paint(&self, c: &Cam, im: &RgbImage, gain: [f64; 3], stride: usize, atlas: &mut [u8]) {
        // Compensate for resampling twice, on the way into the chart
        // and when viewing the GLB. Limit overshoot at bright edges.
        let gain = gain.map(|v| v.clamp(0.93, 1.07));
        for j in 0..self.h {
            let h = self.top - (j as f64 + 0.5 - PAD as f64) / self.sv;
            for i in 0..self.w {
                let s = self.left + (i as f64 + 0.5 - PAD as f64) / self.su;
                let (x, y, _) = project(c, &self.plane.sample(c.center, s, h));
                let mut rgb = sample_rgb(im, x, y);
                let around = [
                    sample_rgb(im, x - 1.25, y),
                    sample_rgb(im, x + 1.25, y),
                    sample_rgb(im, x, y - 1.25),
                    sample_rgb(im, x, y + 1.25),
                ];
                for k in 0..3 {
                    let center = rgb[k] as f32;
                    let blur = around.iter().map(|v| v[k] as f32).sum::<f32>() * 0.25;
                    rgb[k] = (center + (0.8 * (center - blur)).clamp(-15., 15.))
                        .round()
                        .clamp(0., 255.) as u8;
                }
                let rgb = apply_gain(rgb, gain);
                let k = 3 * ((self.y + j) as usize * stride + (self.x + i) as usize);
                atlas[k..k + 3].copy_from_slice(&rgb);
            }
        }
    }
}

pub(super) struct Layout {
    pub charts: Vec<Chart>,
    pub owner: Vec<usize>,
}
fn in_frame(c: &Cam, p: V) -> bool {
    let (x, y, z) = project(c, &p);
    z > 0. && x >= 3. && y >= 3. && x < c.w as f64 - 3. && y < c.h as f64 - 3.
}

pub(super) fn build(
    verts: &[V],
    tris: &[[usize; 3]],
    normals: &[V],
    cams: &[Cam],
    choices: &[Choices],
    strict: &[bool],
) -> Layout {
    let samples: Vec<_> = tris
        .iter()
        .enumerate()
        .filter_map(|(i, &[a, b, c])| {
            let n = normals[i];
            let len = n.norm();
            if !len.is_finite() || len < 1e-8 || n.z.abs() > 0.62 * len {
                return None;
            }
            Some((
                i,
                Sample {
                    n: n / len,
                    p: (verts[a] + verts[b] + verts[c]) / 3.,
                    area: 0.5 * len,
                },
            ))
        })
        .collect();
    let planes = candidates(&samples);
    let mut layout = Layout {
        charts: vec![],
        owner: vec![usize::MAX; tris.len()],
    };
    let mut bins = HashMap::<Tile, Vec<usize>>::new();
    for (k, (_, q)) in samples.iter().enumerate() {
        bins.entry(tile(q.p)).or_default().push(k)
    }

    for candidate in planes {
        let mut plane = candidate.plane;
        let (x, y) = tile(plane.p);
        let mut ids = Vec::new();
        let mut visible = vec![0.; cams.len()];
        let mut total = 0.;
        for u in x - 5..=x + 5 {
            for v in y - 5..=y + 5 {
                let Some(ks) = bins.get(&(u, v)) else {
                    continue;
                };
                for &k in ks {
                    let (i, q) = samples[k];
                    if layout.owner[i] != usize::MAX {
                        continue;
                    }
                    let d = q.p - plane.p;
                    let along = d.dot(&plane.t);
                    if along < candidate.left
                        || along > candidate.right
                        || d.z < candidate.low
                        || d.z > candidate.high
                        || d.dot(&plane.n).abs() > 1.05
                        || q.n.dot(&plane.n) < 0.30
                    {
                        continue;
                    }
                    ids.push(k);
                    total += q.area;
                    if strict[i] {
                        for &(_, id) in &choices[i].0 {
                            if id == u32::MAX {
                                break;
                            }
                            visible[id as usize] += q.area;
                        }
                    }
                }
            }
        }
        if total < 7. {
            continue;
        }
        plane.n.z = plane.n.z.clamp(-0.105, 0.17);
        let mut best = 0.;
        let mut chosen = None;
        for (ci, c) in cams.iter().enumerate() {
            let coverage = visible[ci] / total;
            if coverage < 0.2 {
                continue;
            }
            let dir = (c.center - plane.p).normalize();
            let incidence = dir.dot(&plane.n);
            if incidence < 0.125 {
                continue;
            }
            let (_, _, depth) = project(c, &plane.p);
            if depth <= 0. {
                continue;
            }
            let fraction = ids
                .iter()
                .map(|&k| {
                    let q = samples[k].1;
                    let (s, h) = plane.uv(q.p);
                    if in_frame(c, plane.sample(c.center, s, h)) {
                        q.area
                    } else {
                        0.
                    }
                })
                .sum::<f64>()
                / total;
            // Prefer an uncut photograph and penalize lateral views that
            // shear projecting balconies more than an orthogonal view.
            let score = coverage.sqrt()
                * incidence.min(0.33)
                * (c.f / depth).min(70.)
                * (0.05 + fraction.powi(8))
                / (1. + dir.dot(&plane.t).abs() * 4.);
            if score > best {
                best = score;
                chosen = Some(ci);
            }
        }
        let Some(ci) = chosen else { continue };
        let c = &cams[ci];
        let mut faces = Vec::new();
        let mut area = 0.;
        for k in ids {
            let (i, q) = samples[k];
            if q.n.dot(&plane.n.xy().push(0.)) < 0.16 {
                continue;
            }
            if !tris[i].iter().all(|&v| {
                let (s, h) = plane.uv(verts[v]);
                in_frame(c, plane.sample(c.center, s, h))
            }) {
                continue;
            }
            area += q.area;
            faces.push(i);
        }
        if area < 5. {
            continue;
        }
        for &i in &faces {
            layout.owner[i] = layout.charts.len();
        }

        let chart = Chart::new(ci, c, plane, faces, verts, tris);
        layout.charts.push(chart);
    }
    close_gaps(&mut layout, verts, tris, &samples, cams, choices, strict);
    let taken: usize = layout.charts.iter().map(|c| c.faces.len()).sum();
    println!(
        "  {} facade charts covering {taken} triangles",
        layout.charts.len()
    );
    layout
}

impl Layout {
    pub(super) fn corners(
        &self,
        face: usize,
        verts: &[V],
        tri: [usize; 3],
        x: u32,
        y: u32,
        side: u32,
    ) -> [(f64, f64); 3] {
        if let Some(chart) = self.charts.get(self.owner[face]) {
            return tri.map(|i| chart.uv(verts[i]));
        }
        let inset = super::PATCH_INSET;
        [
            ((x + inset) as f64, (y + inset) as f64),
            ((x + side - inset) as f64, (y + inset) as f64),
            ((x + inset) as f64, (y + side - inset) as f64),
        ]
    }
}
// Tiny slivers and stair steps often have a very different normal from
// the rest of a window. Extend the dominant chart only over shared edges,
// staying inside its support and never wrapping around a perpendicular wall.
fn close_gaps(
    layout: &mut Layout,
    verts: &[V],
    tris: &[[usize; 3]],
    samples: &[(usize, Sample)],
    cams: &[Cam],
    choices: &[Choices],
    strict: &[bool],
) {
    let mut owner = vec![usize::MAX; verts.len()];
    for _ in 0..4 {
        owner.fill(usize::MAX);
        for &(i, _) in samples {
            let id = layout.owner[i];
            if id == usize::MAX {
                continue;
            }
            for v in tris[i] {
                owner[v] = owner[v].min(id);
            }
        }
        for &(i, q) in samples {
            let [a, b, c] = tris[i].map(|v| owner[v]);
            let id = if a == b || a == c {
                a
            } else if b == c {
                b
            } else {
                continue;
            };
            if id >= layout.owner[i] {
                continue;
            }
            let chart = &layout.charts[id];
            let plane = chart.plane;
            let h = plane.n.xy().push(0.);
            if q.n.dot(&h) < 0.16 || (q.p - plane.p).dot(&plane.n).abs() > 1.4 {
                continue;
            }
            let camera = &cams[chart.cam];
            if !tris[i].iter().all(|&v| {
                let (s, z) = plane.uv(verts[v]);
                let (u, w) = chart.uv(verts[v]);
                u >= -0.4 * chart.su
                    && u <= chart.w as f64 + 0.4 * chart.su
                    && w >= -0.4 * chart.sv
                    && w <= chart.h as f64 + 0.4 * chart.sv
                    && in_frame(camera, plane.sample(camera.center, s, z))
            }) {
                continue;
            }
            layout.owner[i] = id;
        }
    }
    for chart in &mut layout.charts {
        chart.faces.clear();
    }
    for &(i, q) in samples {
        if let Some(chart) = layout.charts.get_mut(layout.owner[i]) {
            if !chart.plane.above_eave(q) {
                chart.faces.push(i);
            }
            layout.owner[i] = usize::MAX;
        }
    }
    let mut final_charts = Vec::new();
    for mut chart in layout.charts.drain(..) {
        retain_supported(&mut chart, verts, tris, choices, strict);
        if chart.faces.is_empty() {
            continue;
        }
        for &f in &chart.faces {
            layout.owner[f] = final_charts.len();
        }
        final_charts.push(Chart::new(
            chart.cam,
            &cams[chart.cam],
            chart.plane,
            std::mem::take(&mut chart.faces),
            verts,
            tris,
        ));
    }
    layout.charts = final_charts;
}

// The fitted plane may also pass through a dormer or an unrelated wall.
// Require independent photo support on every disconnected piece before
// using the common projection. Rejected faces retain their individual UVs.
fn retain_supported(
    chart: &mut Chart,
    verts: &[V],
    tris: &[[usize; 3]],
    choices: &[Choices],
    strict: &[bool],
) {
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    let mut parents: Vec<_> = (0..chart.faces.len()).collect();
    let mut incident = HashMap::new();
    for (i, &f) in chart.faces.iter().enumerate() {
        for v in tris[f] {
            if let Some(j) = incident.insert(v, i) {
                let a = root(&mut parents, i);
                let b = root(&mut parents, j);
                parents[a] = b;
            }
        }
    }
    let mut components = vec![(0., 0., f64::INFINITY, f64::NEG_INFINITY); parents.len()];
    for (i, &f) in chart.faces.iter().enumerate() {
        let (total, visible, low, high) = &mut components[root(&mut parents, i)];
        let [a, b, c] = tris[f].map(|v| verts[v]);
        let area = (b - a).cross(&(c - a)).norm() * 0.5;
        *total += area;
        if strict[f] && choices[f].0.iter().any(|&(_, id)| id as usize == chart.cam) {
            *visible += area;
        }
        *low = low.min(a.z).min(b.z).min(c.z);
        *high = high.max(a.z).max(b.z).max(c.z);
    }
    let mut kept = 0;
    for i in 0..chart.faces.len() {
        let (total, visible, low, high) = components[root(&mut parents, i)];
        if total >= 1. && high - low >= 1.5 && visible >= (total * 0.03_f64).max(0.08) {
            chart.faces[kept] = chart.faces[i];
            kept += 1;
        }
    }
    chart.faces.truncate(kept);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera(cx: f64) -> Cam {
        let center = V::new(0., -10., 2.5);
        let r = Matrix3::new(1., 0., 0., 0., 0., -1., 0., 1., 0.);
        Cam {
            center,
            r,
            t: -r * center,
            f: 200.,
            cx,
            cy: 80.,
            w: 256,
            h: 160,
            path: String::new(),
        }
    }

    fn wall() -> (Vec<V>, Vec<[usize; 3]>) {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for z in 0..=5 {
            for x in -4..=4 {
                let a = verts.len();
                verts.push(V::new(x as f64, 0., z as f64));
                if x < 4 && z < 5 {
                    tris.extend([[a, a + 1, a + 9], [a + 9, a + 1, a + 10]]);
                }
            }
        }
        (verts, tris)
    }

    #[test]
    fn prefer_uncut_window_and_share_uv_across_diagonal() {
        let (verts, tris) = wall();
        let n = tris.len();
        let cams = [camera(10.), camera(128.)];
        let mut choices = vec![Choices([(-1., u32::MAX); 6]); n];
        for (i, opts) in choices.iter_mut().enumerate() {
            if tris[i].iter().all(|&v| in_frame(&cams[0], verts[v])) {
                opts.add(0, 1.);
            }
            opts.add(1, 0.7);
        }
        let layout = build(
            &verts,
            &tris,
            &vec![-V::y(); n],
            &cams,
            &choices,
            &vec![true; n],
        );
        assert_eq!(layout.charts.len(), 1);
        assert_eq!(layout.charts[0].cam, 1);
        assert!(layout.owner.iter().all(|&id| id == 0));
        let a = layout.corners(0, &verts, tris[0], 0, 0, 0);
        let b = layout.corners(1, &verts, tris[1], 0, 0, 0);
        assert_eq!((a[1], a[2]), (b[1], b[0]));
        let fallback = build(
            &verts,
            &tris,
            &vec![-V::y(); n],
            &cams,
            &choices,
            &vec![false; n],
        );
        assert!(fallback.charts.is_empty());
        assert!(fallback.owner.iter().all(|&id| id == usize::MAX));
    }

    #[test]
    fn keep_thin_photo_details_inside_shared_chart() {
        let (verts, tris) = wall();
        let n = tris.len();
        let c = camera(128.);
        let normals = vec![-V::y(); n];
        let mut choice = Choices([(-1., u32::MAX); 6]);
        choice.add(0, 1.);
        let strict = vec![true; n];
        let layout = build(
            &verts,
            &tris,
            &normals,
            std::slice::from_ref(&c),
            &vec![choice; n],
            &strict,
        );
        let chart = &layout.charts[0];
        let photo = RgbImage::from_fn(c.w, c.h, |x, _| {
            image::Rgb([if x.abs_diff(128) <= 1 { 15 } else { 225 }; 3])
        });
        let stride = chart.w as usize;
        let mut atlas = vec![0; stride * chart.h as usize * 3];
        chart.paint(&c, &photo, [1.; 3], stride, &mut atlas);
        let (x, y) = chart.uv(V::new(0., 0., 2.5));
        let k = (y as usize * stride + x as usize) * 3;
        assert!(atlas[k] < 100 && atlas[k + 12] > 200);
        let before = atlas.clone();
        let no_patch = vec![0; n];
        super::super::facade::stitch(
            &verts, &tris, &normals, &strict, &layout, &no_patch, &no_patch, &no_patch, stride,
            &mut atlas,
        );
        assert!(before == atlas);
    }

    #[test]
    fn exclude_detached_unsupported_wall_and_small_dormer() {
        let (mut verts, mut tris) = wall();
        let n = tris.len();
        for (x, z, h) in [(5., 0., 4.), (0., 5.1, 0.8)] {
            let i = verts.len();
            verts.extend([
                V::new(x, 0., z),
                V::new(x + 2., 0., z),
                V::new(x, 0., z + h),
                V::new(x + 2., 0., z + h),
            ]);
            tris.extend([[i, i + 1, i + 2], [i + 2, i + 1, i + 3]]);
        }
        let size = tris.len();
        let mut choices = vec![Choices([(-1., u32::MAX); 6]); size];
        for opts in &mut choices {
            opts.add(0, 1.);
        }
        let mut strict = vec![true; size];
        strict[n..n + 2].fill(false);
        let layout = build(
            &verts,
            &tris,
            &vec![-V::y(); size],
            &[camera(128.)],
            &choices,
            &strict,
        );
        assert_eq!(layout.charts[0].faces.len(), n);
        assert!(layout.owner[n..].iter().all(|&id| id == usize::MAX));
    }

    #[test]
    fn separate_recessed_dormer_but_keep_projecting_balcony() {
        let plane = Plane {
            p: V::zeros(),
            n: -V::y(),
            t: V::x(),
        };
        let surface = |y| Sample {
            p: V::new(0., y, 2.),
            n: V::new(0., -0.9, 0.4).normalize(),
            area: 0.5,
        };
        assert!(plane.above_eave(surface(0.5)));
        assert!(!plane.above_eave(surface(-0.5)));
    }

    #[test]
    fn keep_vertical_bearing_on_sloping_wall() {
        let plane = Plane {
            p: V::zeros(),
            n: V::new(0., -1., -0.105),
            t: V::x(),
        };
        let eye = V::new(10., -30., 40.);
        let lo = plane.sample(eye, 3., -3.) - eye;
        let hi = plane.sample(eye, 3., 3.) - eye;
        assert!((lo.x / lo.y - hi.x / hi.y).abs() < 1e-10);
        assert!((plane.n.dot(&(hi + eye))).abs() < 1e-10);
    }
}
