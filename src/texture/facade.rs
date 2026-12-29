//! Photographic coordinates for nearly vertical surfaces. Geometry exported
//! to GLB is untouched; a shared mapping keeps windows continuous across strips.
use super::{Choices, Vector3};
use std::collections::HashMap;
type V = Vector3<f64>;
pub(super) fn wall(n: V) -> bool {
    n.z.abs() < 0.38 * n.norm()
}

// Collapse vertical subdivisions to columns. Relax only the transverse
// displacement along a connected wall, fixing endpoints and sharp junctions.
pub(super) fn projection_mesh(verts: &[V], tris: &[[usize; 3]], normals: &[V]) -> Vec<V> {
    let mut ids = vec![usize::MAX; verts.len()];
    let mut columns = HashMap::new();
    let mut pos = Vec::new();
    let mut adj: Vec<Vec<usize>> = Vec::new();
    for (t, &n) in tris.iter().zip(normals) {
        if !wall(n) {
            continue;
        }
        for &i in t {
            if ids[i] != usize::MAX {
                continue;
            }
            let p = verts[i];
            let key = (p.x.to_bits(), p.y.to_bits());
            ids[i] = *columns.entry(key).or_insert_with(|| {
                adj.push(Vec::new());
                pos.push(V::new(p.x, p.y, 0.));
                pos.len() - 1
            });
        }
        for k in 0..3 {
            let a = ids[t[k]];
            let b = ids[t[(k + 1) % 3]];
            if a != b && !adj[a].contains(&b) && (pos[a] - pos[b]).norm_squared() < 0.64 {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
    }
    let mut refined = pos.clone();
    let mut next = pos.clone();
    for _ in 0..80 {
        for (i, links) in adj.iter().enumerate() {
            let &[a, b] = links.as_slice() else { continue };
            let axis = refined[b] - refined[a];
            let d2 = axis.norm_squared();
            if d2 < 1e-10 {
                continue;
            }
            let t = ((pos[i] - refined[a]).dot(&axis) / d2).clamp(0.15, 0.85);
            let target = refined[a] + axis * t;
            let delta = target - pos[i];
            next[i] = refined[i] * 0.4 + (pos[i] + delta.cap_magnitude(0.32)) * 0.6;
        }
        std::mem::swap(&mut refined, &mut next);
    }
    let mut bounds = vec![(f64::INFINITY, f64::NEG_INFINITY); pos.len()];
    for (v, &id) in verts.iter().zip(&ids) {
        if id != usize::MAX {
            bounds[id].0 = bounds[id].0.min(v.z);
            bounds[id].1 = bounds[id].1.max(v.z);
        }
    }
    fit_columns(&mut refined, &bounds);
    verts
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let id = ids[i];
            if id == usize::MAX {
                p
            } else {
                p + (refined[id] - pos[id])
            }
        })
        .collect()
}

// Plane-supported setbacks slope back under a roof. These vertices have no
// shared XY column. Estimate a local tangent plane from nearby wall samples
// and use one mapping for both faces of every edge.
pub(super) fn smooth_setbacks(
    verts: &[V],
    tris: &[[usize; 3]],
    normals: &[V],
    projection: &mut [V],
) -> Vec<bool> {
    use rayon::prelude::*;
    let mut accum = vec![V::zeros(); verts.len()];
    let mut sloped = vec![false; verts.len()];
    let mut cells = HashMap::<_, Vec<usize>>::new();
    let tile = |p: V| {
        (
            (p.x / 3.).floor() as i32,
            (p.y / 3.).floor() as i32,
            (p.z / 4.).floor() as i32,
        )
    };
    for (t, &n) in tris.iter().zip(normals) {
        if !wall(n) {
            continue;
        }
        for &j in t {
            accum[j] += n;
            sloped[j] |= n.z < -0.08 * n.norm();
        }
    }
    for (i, n) in accum.iter_mut().enumerate() {
        if let Some(dir) = n.try_normalize(1e-7) {
            *n = dir;
            cells.entry(tile(verts[i])).or_default().push(i);
        }
    }
    let changes: Vec<_> = verts
        .par_iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            let n = accum[i].xy().try_normalize(1e-6)?.push(0.);
            let tangent = V::z().cross(&n);
            let (x, y, z) = tile(p);
            let mut a = nalgebra::Matrix3::<f64>::zeros();
            let mut b = V::zeros();
            let mut mass = 0.;
            for u in x - 1..=x + 1 {
                for v in y - 1..=y + 1 {
                    for h in z - 1..=z + 1 {
                        let Some(js) = cells.get(&(u, v, h)) else {
                            continue;
                        };
                        for &j in js {
                            let d = verts[j] - p;
                            let penalty = d.xy().norm_squared() / 9. + (d.z / 4.).powi(2);
                            if penalty >= 1. || n.dot(&accum[j]) < 0.65 {
                                continue;
                            }
                            let dist = d.dot(&n);
                            let w = (1. - penalty).powi(2)
                                / (1. + ((dist + 0.14 * d.z) / 0.55).powi(2));
                            if sloped[j] {
                                mass += w;
                            }
                            let row = V::new(1., d.dot(&tangent), d.z);
                            a += row * row.transpose() * w;
                            b += row * (w * dist);
                        }
                    }
                }
            }
            if mass < 4. || a[(0, 0)] < 12. {
                return None;
            }
            let sol = a.try_inverse()? * b;
            if sol.y.abs() > 0.85 || sol.z < -0.38 || sol.z > 0.10 {
                return None;
            }
            Some((i, p + n * sol.x.clamp(-0.35, 0.35)))
        })
        .collect();
    sloped.fill(false);
    for (i, p) in changes {
        projection[i] = p;
        sloped[i] = true;
    }
    sloped
}

// Fit a line in plan view using robust total least squares, giving taller
// columns more influence. Reject corners, isolated posts and one-sided fits.
fn fit_columns(pos: &mut [V], bounds: &[(f64, f64)]) {
    use rayon::prelude::*;
    let key = |p: V| ((p.x / 4.).floor() as i32, (p.y / 4.).floor() as i32);
    let mut bins: HashMap<_, Vec<usize>> = HashMap::new();
    for (j, &p) in pos.iter().enumerate() {
        if bounds[j].1 - bounds[j].0 > 1.2 {
            bins.entry(key(p)).or_default().push(j);
        }
    }
    let next: Vec<_> = pos
        .par_iter()
        .enumerate()
        .map(|(i, &p)| {
            let (x, y) = key(p);
            let (low, high) = bounds[i];
            if high - low < 0.9 {
                return p;
            }
            let mut pts = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    let Some(ns) = bins.get(&(x + dx, y + dy)) else {
                        continue;
                    };
                    for &j in ns {
                        let q = pos[j] - p;
                        let overlap = high.min(bounds[j].1) - low.max(bounds[j].0);
                        if overlap < 0.7 || q.norm_squared() > 16. {
                            continue;
                        }
                        pts.push((q, overlap.min(5.) * (1. - q.norm_squared() / 17.)));
                    }
                }
            }
            if pts.len() < 10 {
                return p;
            }
            let mut n = V::zeros();
            let mut offset = 0.;
            for _ in 0..4 {
                let mut sum = V::zeros();
                let (mut xx, mut xy, mut yy, mut mass) = (0., 0., 0., 0.);
                for &(q, w) in &pts {
                    let w = w / (1. + ((q.dot(&n) - offset) / 0.4).powi(2)).powi(2);
                    sum += q * w;
                    xx += q.x * q.x * w;
                    xy += q.x * q.y * w;
                    yy += q.y * q.y * w;
                    mass += w;
                }
                if mass < 5. {
                    return p;
                }
                sum /= mass;
                xx = xx / mass - sum.x * sum.x;
                xy = xy / mass - sum.x * sum.y;
                yy = yy / mass - sum.y * sum.y;
                let theta = 0.5 * (2. * xy).atan2(xx - yy);
                n = V::new(-theta.sin(), theta.cos(), 0.);
                offset = n.dot(&sum);
            }
            let mut lo = 0f64;
            let mut hi = 0f64;
            for &(q, _) in &pts {
                if (n.dot(&q) - offset).abs() > 0.35 {
                    continue;
                }
                let d = n.y * q.x - n.x * q.y;
                lo = lo.min(d);
                hi = hi.max(d);
            }
            let weight = ((-lo).min(hi) / 1.4).clamp(0., 1.);
            p + n * offset.clamp(-0.38, 0.38) * weight * 0.72
        })
        .collect();
    pos.copy_from_slice(&next);
}

// A photo that sees most of the same vertical plane is preferable to
// individually sharper slivers. Accumulate area-weighted votes in overlapping
// windows, keeping opposite sides of narrow alleys separate.
pub(super) fn pool(
    tris: &[[usize; 3]],
    verts: &[V],
    dirs: &[V],
    choices: &mut [Choices],
    strict: &[bool],
) {
    let mut cells: HashMap<(i32, i32, i32, u32), (f64, V, V)> = HashMap::new();
    let mut walls = Vec::new();
    for (i, &t) in tris.iter().enumerate() {
        let n = dirs[i];
        if !wall(n) || !strict[i] {
            continue;
        }
        let p = (verts[t[0]] + verts[t[1]] + verts[t[2]]) / 3.;
        let area = n.norm().min(0.6);
        let dir = n.normalize();
        let x = p.x.floor() as i32;
        let y = p.y.floor() as i32;
        let z = (p.z / 3.).floor() as i32;
        walls.push((i, p, dir, x, y, z));
        for &(score, cam) in &choices[i].0 {
            if cam == u32::MAX {
                break;
            }
            let w = area * f64::from(score.max(0.02));
            let e = cells.entry((x, y, z, cam)).or_default();
            e.0 += w;
            e.1 += dir * w;
            e.2 += p * w;
        }
    }
    for (i, p, dir, x, y, z) in walls {
        let mut votes = [0.; 6];
        let mut best = 0.0f64;
        for (k, &(_, cam)) in choices[i].0.iter().enumerate() {
            if cam == u32::MAX {
                break;
            }
            for dx in -3..=3 {
                for dy in -3..=3 {
                    if dx * dx + dy * dy > 10 {
                        continue;
                    }
                    for dz in -1..=1 {
                        let Some(&(w, n, center)) = cells.get(&(x + dx, y + dy, z + dz, cam))
                        else {
                            continue;
                        };
                        let agreement = dir.dot(&n) / w;
                        if agreement < 0.65 {
                            continue;
                        }
                        let delta = center / w - p;
                        let plane = dir.dot(&delta);
                        let weight = agreement.powi(2)
                            / (1. + plane * plane * 4. + delta.norm_squared() * 0.06);
                        votes[k] += w * weight;
                    }
                }
            }
            best = best.max(votes[k]);
        }
        if best > 0.05 {
            for (k, (score, id)) in choices[i].0.iter_mut().enumerate() {
                if *id == u32::MAX {
                    break;
                }
                *score += 1.3 * (votes[k] / best) as f32;
            }
        }
    }
}

// A connected planar section should use one photo wherever it passes the
// visibility test. Keep the local choice for occluded portions or grazing views.
pub(super) fn sections(
    adj: &[[usize; 3]],
    normals: &[V],
    choices: &[Choices],
    labels: &mut [Option<usize>],
    strict: &[bool],
) {
    let mut seen = vec![false; adj.len()];
    let mut seeds: Vec<_> = (0..adj.len())
        .filter(|&i| wall(normals[i]) && strict[i])
        .collect();
    seeds.sort_unstable_by(|&i, &j| {
        normals[j]
            .norm_squared()
            .total_cmp(&normals[i].norm_squared())
            .then(i.cmp(&j))
    });
    let mut section = Vec::new();
    let mut scores = HashMap::<u32, f64>::new();
    let mut changed = 0;
    for seed in seeds {
        if seen[seed] {
            continue;
        }
        let dir = normals[seed].normalize();
        seen[seed] = true;
        section.clear();
        section.push(seed);
        let mut k = 0;
        while k < section.len() {
            for &j in &adj[section[k]] {
                if j == usize::MAX
                    || seen[j]
                    || !wall(normals[j])
                    || dir.dot(&normals[j]) < 0.82 * normals[j].norm()
                {
                    continue;
                }
                seen[j] = true;
                section.push(j);
            }
            k += 1;
        }
        if section.len() < 8 {
            continue;
        }
        scores.clear();
        for &i in &section {
            if !strict[i] {
                continue;
            }
            for &(score, id) in &choices[i].0 {
                if id == u32::MAX {
                    break;
                }
                *scores.entry(id).or_default() += normals[i].norm() * score.max(0.) as f64;
            }
        }
        let Some((&best, _)) = scores
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
        else {
            continue;
        };
        for &i in &section {
            if !strict[i] || labels[i] == Some(best as usize) {
                continue;
            }
            let max = choices[i].0.iter().map(|x| x.0).fold(0., f32::max);
            if choices[i]
                .0
                .iter()
                .any(|&(score, id)| id == best && score >= 0.77 * max)
            {
                labels[i] = Some(best as usize);
                changed += 1;
            }
        }
    }
    println!("  facade section view corrections: {changed}");
}

// Match colour only across changes of photographic coordinates. Two faces
// inside a chart share the very same texels, including at the common edge.
pub(super) fn stitch(
    verts: &[V],
    tris: &[[usize; 3]],
    normals: &[V],
    strict: &[bool],
    layout: &super::charts::Layout,
    ox: &[u32],
    oy: &[u32],
    side: &[u32],
    width: usize,
    atlas: &mut [u8],
) {
    type C = Vector3<f32>;
    type P = nalgebra::Vector2<f64>;
    let mut pending = HashMap::new();
    let mut seams = Vec::new();
    // Pixel indices and weights used by bilinear texture filtering.
    let taps = |(base, delta): (P, P), t: f64| {
        let p = base + delta * t;
        let k = 3 * (p.y as usize * width + p.x as usize);
        let (x, y) = (p.x.fract() as f32, p.y.fract() as f32);
        [
            (k, (1. - x) * (1. - y)),
            (k + 3, x * (1. - y)),
            (k + 3 * width, (1. - x) * y),
            (k + 3 * width + 3, x * y),
        ]
    };
    let sample = |atlas: &[u8], taps: [(usize, f32); 4]| {
        taps.into_iter().fold(C::zeros(), |sum, (k, w)| {
            sum + C::new(atlas[k] as f32, atlas[k + 1] as f32, atlas[k + 2] as f32) * w
        })
    };
    let mut line = Vec::new();
    for (i, t) in tris.iter().enumerate() {
        if normals[i].z.abs() > 0.62 * normals[i].norm() {
            continue;
        }
        for e in 0..3 {
            let (u, v) = (t[e], t[(e + 1) % 3]);
            let Some((j, f)) = pending.remove(&(v, u)) else {
                pending.insert((u, v), (i, e));
                continue;
            };
            if layout.owner[i] != usize::MAX && layout.owner[i] == layout.owner[j] {
                continue;
            }
            let other: V = normals[j];
            if normals[i].dot(&other) < 0.55 * normals[i].norm() * other.norm() {
                continue;
            }
            let segment = |id: usize, k: usize, reverse: bool| {
                let corners = layout.corners(id, verts, tris[id], ox[id], oy[id], side[id]);
                let point = |k: usize| {
                    let (x, y) = corners[k];
                    P::new(x - 0.5, y - 0.5)
                };
                let a = point(k);
                let b = point((k + 1) % 3);
                if reverse { (b, a - b) } else { (a, b - a) }
            };
            let ab = segment(i, e, false);
            let cd = segment(j, f, true);
            let weight = match (strict[i], strict[j]) {
                (true, false) => 0.8,
                (false, true) => 0.2,
                _ => 0.5,
            };
            let len = ab.1.norm().max(cd.1.norm()).ceil().max(2.) as usize;
            line.clear();
            for k in 0..=len {
                let t = k as f64 / len as f64;
                line.push(
                    sample(atlas, taps(ab, t)) * weight
                        + sample(atlas, taps(cd, t)) * (1. - weight),
                );
            }
            for (id, (a, d)) in [(i, ab), (j, cd)] {
                let b = a + d;
                let mut lo = a.inf(&b) - P::repeat(2.6);
                let mut hi = a.sup(&b) + P::repeat(2.6);
                if side[id] != 0 {
                    let origin = P::new(ox[id] as f64, oy[id] as f64);
                    lo = lo.sup(&origin);
                    hi = hi.inf(&(origin + P::repeat(side[id] as f64 - 1.)));
                }
                let l2 = d.norm_squared().max(1e-9);
                for y in lo.y.ceil() as usize..=hi.y.floor() as usize {
                    for x in lo.x.ceil() as usize..=hi.x.floor() as usize {
                        let r = P::new(x as f64, y as f64) - a;
                        let t = (r.dot(&d) / l2).clamp(0., 1.);
                        let distance = (r - d * t).norm();
                        if distance >= 2.6 {
                            continue;
                        }
                        let alpha = ((2.6 - distance) / 1.85).min(1.) as f32;
                        let k = t * len as f64;
                        let s = k as usize;
                        let c = line[s] * (1. - k.fract() as f32)
                            + line[(s + 1).min(len)] * k.fract() as f32;
                        let index = 3 * (y * width + x);
                        for ch in 0..3 {
                            atlas[index + ch] = (atlas[index + ch] as f32 * (1. - alpha)
                                + c[ch] * alpha)
                                .round() as u8;
                        }
                    }
                }
            }
            seams.push((ab, cd, len));
        }
    }
    // Boundary strips can overlap at short edges and corners. Relax the
    // remaining colour difference at subpixel spacing, without broadening
    // the strips or blurring window detail inside a chart.
    for _ in 0..4 {
        for &(ab, cd, len) in &seams {
            for i in 0..=2 * len {
                let t = i as f64 / (2 * len) as f64;
                let a = taps(ab, t);
                let b = taps(cd, t);
                let error = sample(atlas, b) - sample(atlas, a);
                if error.amax() < 1. {
                    continue;
                }
                let denom: f32 = a.iter().chain(&b).map(|(_, w)| w * w).sum();
                let step = error * (0.8 / denom);
                for (pixels, diff) in [(a, step), (b, -step)] {
                    for (k, w) in pixels {
                        for ch in 0..3 {
                            atlas[k + ch] = (atlas[k + ch] as f32 + w * diff[ch])
                                .round()
                                .clamp(0., 255.) as u8;
                        }
                    }
                }
            }
        }
    }
    println!("  feathered {} texture boundaries", seams.len());
}

// Register the facade against its visible photographs. Searching along the
// wall normal compensates for a roof overhang or a misplaced height step.
// Keep one correction per shared vertex, never a separate warp per triangle.
use super::{Cam, project};
use image::GrayImage;

pub(crate) fn load_gray(cams: &[Cam]) -> Vec<Option<GrayImage>> {
    use rayon::prelude::*;
    let total = cams.iter().map(|c| c.w as f64 * c.h as f64).sum::<f64>();
    let scale = ((total / 550_000_000.).sqrt().ceil() as u32).max(2);
    let mut images = Vec::new();
    for batch in cams.chunks(5) {
        images.extend(
            batch
                .par_iter()
                .map(|cam| {
                    let gray = image::open(&cam.path).ok()?.into_luma8();
                    if gray.dimensions() != (cam.w, cam.h) {
                        return None;
                    }
                    Some(image::imageops::thumbnail(
                        &gray,
                        (cam.w / scale).max(1),
                        (cam.h / scale).max(1),
                    ))
                })
                .collect::<Vec<_>>(),
        );
    }
    images
}

pub(crate) fn patch(cam: &Cam, gray: &GrayImage, p: V, along: V) -> Option<[f32; 9]> {
    let (u, v, z) = project(cam, &p);
    if z <= 0. {
        return None;
    }
    let scale = cam.f / z;
    let sx = gray.width() as f64 / cam.w as f64;
    let sy = gray.height() as f64 / cam.h as f64;
    let basis = |axis: V| {
        let q = cam.r * axis;
        (
            (q.x * scale - (u - cam.cx) * q.z / z) * sx,
            (q.y * scale - (v - cam.cy) * q.z / z) * sy,
        )
    };
    let (dx, dy) = basis(along * 0.13);
    let (tx, ty) = basis(V::z() * 0.28);
    let x = (u + 0.5) * sx - 0.5;
    let y = (v + 0.5) * sy - 0.5;
    let bx = dx.abs() + tx.abs() + 1.;
    let by = dy.abs() + ty.abs() + 1.;
    if x < bx || x + bx >= gray.width() as f64 || y < by || y + by >= gray.height() as f64 {
        return None;
    }
    let data = gray.as_raw();
    let w = gray.width() as usize;
    Some(std::array::from_fn(|k| {
        let a = (k % 3) as f64 - 1.;
        let b = (k / 3) as f64 - 1.;
        let u = x + a * dx + b * tx;
        let v = y + a * dy + b * ty;
        let i = v as usize * w + u as usize;
        let fx = u.fract() as f32;
        let fy = v.fract() as f32;
        let row = |i: usize| data[i] as f32 * (1. - fx) + data[i + 1] as f32 * fx;
        row(i) * (1. - fy) + row(i + w) * fy
    }))
}

fn error(a: [f32; 9], b: [f32; 9]) -> f32 {
    let bias = ((a.iter().sum::<f32>() - b.iter().sum::<f32>()) / 9.).clamp(-12., 12.);
    a.into_iter()
        .zip(b)
        .map(|(x, y)| (x - y - bias).abs().min(40.))
        .sum::<f32>()
        / 9.
}

pub(super) fn register(
    cams: &[Cam],
    verts: &mut [V],
    tris: &[[usize; 3]],
    dirs: &[V],
    strict: &[bool],
    choices: &[Choices],
    fixed: &[bool],
) {
    use rayon::prelude::*;
    if cams.len() < 2 {
        return;
    }
    let images = load_gray(cams);
    let faces: Vec<_> = tris
        .iter()
        .enumerate()
        .filter_map(|(i, t)| wall(dirs[i]).then_some((i, *t)))
        .collect();
    let offsets: Vec<_> = faces
        .par_iter()
        .map(|&(i, t)| {
            let mut cost = [0f32; 21];
            let mut weight = 0.;
            let n = dirs[i].xy().normalize().push(0.);
            let p = (verts[t[0]] + verts[t[1]] + verts[t[2]]) / 3.;
            if strict[i] {
                let tangent = V::new(-n.y, n.x, 0.);
                let views: Vec<_> = choices[i]
                    .0
                    .iter()
                    .filter_map(|&(_, id)| {
                        let c = cams.get(id as usize)?;
                        let im = images[id as usize].as_ref()?;
                        (n.dot(&(c.center - p).normalize()) > 0.13).then_some((c, im))
                    })
                    .take(4)
                    .collect();
                if views.len() >= 2 {
                    let mut valid = true;
                    for (k, e) in cost.iter_mut().enumerate() {
                        let q = p + n * ((k as f64 - 10.) * 0.055);
                        let mut samples = [[0.; 9]; 4];
                        for (j, &(c, img)) in views.iter().enumerate() {
                            let Some(a) = patch(c, img, q, tangent) else {
                                valid = false;
                                break;
                            };
                            samples[j] = a;
                        }
                        if !valid {
                            break;
                        }
                        let mut count = 0;
                        for a in 0..views.len() {
                            for b in 0..a {
                                *e += error(samples[a], samples[b]);
                                count += 1;
                            }
                        }
                        *e /= count as f32;
                    }
                    if valid {
                        weight = 1.;
                    }
                }
            }
            (cost, weight)
        })
        .collect();
    drop(images);
    // Diffuse costs before selecting the displacement. This pools multiple
    // storeys while retaining the shape of connected facade strips.
    let mut ids = vec![usize::MAX; verts.len()];
    let mut count = 0;
    for &(_, t) in &faces {
        for v in t {
            if ids[v] == usize::MAX {
                ids[v] = count;
                count += 1;
            }
        }
    }
    let mut sums = vec![([0f32; 21], 0f32, V::zeros()); count];
    let mut filtered = offsets.clone();
    for _ in 0..12 {
        sums.fill(([0.; 21], 0., V::zeros()));
        for (&(i, t), &(cost, w)) in faces.iter().zip(&filtered) {
            let dir = dirs[i].normalize();
            for v in t {
                let s = &mut sums[ids[v]];
                for k in 0..21 {
                    s.0[k] += cost[k] * w;
                }
                s.1 += w;
                s.2 += dir;
            }
        }
        for (j, &(_, t)) in faces.iter().enumerate() {
            let mut mass = 0.;
            let mut local = [0.; 21];
            for v in t {
                let (cost, w, _) = sums[ids[v]];
                for k in 0..21 {
                    local[k] += cost[k];
                }
                mass += w;
            }
            if mass > 0. {
                for k in 0..21 {
                    local[k] /= mass;
                }
                filtered[j] = (local, (mass / 18f32).min(1.));
            }
        }
    }
    let mut adjusted = 0;
    for (i, &id) in ids.iter().enumerate() {
        if id == usize::MAX || fixed[i] {
            continue;
        }
        let (cost, w, n) = sums[id];
        if w < 0.5 {
            continue;
        }
        let Some(normal) = n.xy().try_normalize(1e-6) else {
            continue;
        };
        let mut shift = 0.;
        let mut mass = 0.;
        for k in 0..21 {
            let delta = k as f64 - 10.;
            let confidence = (-(cost[k] as f64 / w as f64) * 0.8 - 0.035 * delta * delta).exp();
            shift += confidence * delta;
            mass += confidence;
        }
        let d = (0.055 * shift / mass).clamp(-0.32, 0.32);
        if d.abs() > 0.04 {
            adjusted += 1;
        }
        verts[i] += normal.push(0.) * d;
    }
    println!("  facade reprojection: {adjusted} vertices shifted by over 4 cm");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_wall_corrects_an_outlier_without_moving_ends() {
        let mut line: Vec<_> = (-20..=20)
            .map(|i| V::new(i as f64 * 0.15, 0., 0.))
            .collect();
        line[20].y = 0.25;
        fit_columns(&mut line, &[(0., 4.); 41]);
        assert!(line[20].y.abs() < 0.12);
        assert_eq!(line[0], V::new(-3., 0., 0.));
        assert_eq!(line[40], V::new(3., 0., 0.));
    }

    #[test]
    fn stitch_matches_reversed_edges_and_preserves_interiors_and_corners() {
        let mut pixels = vec![100; 16 * 8 * 3];
        for y in 0..8 {
            for x in 0..8 {
                let i = (y * 16 + x) * 3;
                pixels[i..i + 3].fill(x as u8 * 10);
            }
        }
        let original = pixels.clone();
        let join = |pixels: &mut [u8], normal| {
            stitch(
                &[],
                &[[0, 1, 2], [1, 0, 3]],
                &[V::x(), normal],
                &[true; 2],
                &super::super::charts::Layout {
                    owner: vec![usize::MAX; 2],
                    charts: vec![],
                },
                &[0, 8],
                &[0, 0],
                &[8; 2],
                16,
                pixels,
            )
        };
        join(&mut pixels, V::y());
        assert_eq!(pixels, original);
        join(&mut pixels, V::x());
        for x in 0..8 {
            assert_eq!(pixels[x * 3], pixels[(15 - x) * 3]);
        }
        assert!(pixels[3] < pixels[18]);
        assert_eq!(pixels[48 * 6..], original[48 * 6..]);
    }

    #[test]
    fn registration_ignores_small_exposure_changes_but_detects_edges() {
        let p = [10., 10., 10., 100., 100., 100., 100., 100., 100.];
        assert_eq!(error(p, p.map(|x| x + 8.)), 0.);
        assert!(error(p, [100.; 9]) > 10.);
    }
}
