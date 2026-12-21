//! Reconstruction: FFT filtering, parallel/fan FBP, SART iteration.

use crate::{view_geometry, Input, FAN_D, MU_REF, UNIT_CM};
use std::f64::consts::PI;

// ---------------------------------------------------------------------- FFT
fn fft(a: &mut [(f64, f64)], invert: bool) {
    let n = a.len();
    // bit reversal
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j { a.swap(i, j); }
    }
    let mut len = 2;
    while len <= n {
        let ang = 2.0 * PI / len as f64 * if invert { 1.0 } else { -1.0 };
        let wlen = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = (1.0, 0.0);
            for k in 0..len / 2 {
                let u = a[i + k];
                let v0 = a[i + k + len / 2];
                let v = (v0.0 * w.0 - v0.1 * w.1, v0.0 * w.1 + v0.1 * w.0);
                a[i + k] = (u.0 + v.0, u.1 + v.1);
                a[i + k + len / 2] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }
    if invert {
        for v in a.iter_mut() {
            v.0 /= n as f64;
            v.1 /= n as f64;
        }
    }
}

/// Apodisation window at u = |nu| / (nu_nyquist * cutoff), u in [0,1].
pub fn apod(filter: usize, u: f64) -> f64 {
    if u > 1.0 { return 0.0; }
    match filter {
        1 => 1.0, // Ram-Lak
        2 => if u < 1e-9 { 1.0 } else { (PI * u / 2.0).sin() / (PI * u / 2.0) }, // Shepp-Logan
        3 => 0.5 * (1.0 + (PI * u).cos()), // Hann
        4 => (PI * u / 2.0).cos(),          // cosine
        _ => 1.0,
    }
}

/// Filter one projection row. `step` is detector spacing (units or rad).
/// Returns q with the continuous scaling q(s) = ∫ |nu| W(nu) P(nu)
/// e^{2πi nu s} dnu, so back-projection is a plain angular integral.
pub fn filter_row(p: &[f64], step: f64, filter: usize, cutoff: f64) -> Vec<f64> {
    if filter == 0 {
        return p.to_vec(); // plain back-projection
    }
    let n = p.len();
    let mut m = 1usize;
    // 8x zero-padding: the ramp kernel has long 1/s^2 tails, and 2x
    // padding measurably underestimates mu (disk centre 0.94 vs 0.996).
    while m < 8 * n { m <<= 1; }
    let mut a: Vec<(f64, f64)> = (0..m)
        .map(|i| if i < n { (p[i], 0.0) } else { (0.0, 0.0) })
        .collect();
    fft(&mut a, false);
    let nu_nyq = 0.5 / step;
    for k in 0..m {
        let nu = if k <= m / 2 {
            k as f64 / (m as f64 * step)
        } else {
            (k as f64 - m as f64) / (m as f64 * step)
        };
        let u = nu.abs() / (nu_nyq * cutoff);
        let h = nu.abs() * apod(filter, u);
        a[k].0 *= h;
        a[k].1 *= h;
    }
    fft(&mut a, true);
    // Discrete scaling: q_i = IFFT(|nu| FFT(p))_i exactly (see MODEL.md).
    a[..n].iter().map(|v| v.0).collect()
}

/// Fast atan approximation (max error ~1e-4 rad, far below detector
/// angular pitch); atan2 per pixel per view is the FBP hot spot.
#[inline]
fn fast_atan(x: f64) -> f64 {
    // atan(x) = pi/2 - atan(1/x) for x>1, odd symmetry, Taylor/minimax
    // polynomial on [0,1].
    let ax = x.abs();
    let (v, inv) = if ax > 1.0 { (1.0 / ax, true) } else { (ax, false) };
    let v2 = v * v;
    let r = v * (1.0 - v2 * (0.333333333 - v2 * (0.2 - v2 * (0.142857143 - v2 * 0.111111111))));
    let r = if inv { PI / 2.0 - r } else { r };
    if x < 0.0 { -r } else { r }
}

#[inline]
fn interp_pos(row: &[f64], pos: f64) -> f64 {
    let n = row.len();
    if pos <= 0.0 {
        return if pos < -1.0 { 0.0 } else { row[0] };
    }
    if pos >= (n - 1) as f64 {
        return if pos > n as f64 { 0.0 } else { row[n - 1] };
    }
    let i = pos as usize;
    let f = pos - i as f64;
    row[i] * (1.0 - f) + row[i + 1] * f
}

fn interp(row: &[f64], det: &[f64], step: f64, x: f64) -> f64 {
    let n = row.len();
    let pos = (x - det[0]) / step;
    if pos <= 0.0 {
        return if pos < -1.0 { 0.0 } else { row[0] };
    }
    if pos >= (n - 1) as f64 {
        return if pos > n as f64 { 0.0 } else { row[n - 1] };
    }
    let i = pos.floor() as usize;
    let f = pos - i as f64;
    row[i] * (1.0 - f) + row[i + 1] * f
}

/// Redundancy weight for parallel views: a line direction measured from
/// both sides (theta and theta+pi both in range) counts half.
fn parallel_weight(inp: &Input, view: usize) -> f64 {
    let range = inp.range_deg * PI / 180.0;
    if range <= PI + 1e-9 { return 1.0; }
    let theta = -range / 2.0 + range * view as f64 / inp.views as f64;
    let lo = -range / 2.0;
    let hi = lo + range;
    let partner_in = (theta + PI >= lo && theta + PI < hi)
        || (theta - PI >= lo && theta - PI < hi);
    if partner_in { 0.5 } else { 1.0 }
}

/// Filtered (or plain) back-projection. Returns mu_rel image, N*N,
/// row-major with first row at y=+1. `views_used` 0 = all views.
pub fn fbp(inp: &Input, sino: &[f64]) -> Vec<f64> {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let used = if inp.views_used == 0 { inp.views } else { inp.views_used.min(inp.views) };
    let range = inp.range_deg * PI / 180.0;
    let d_ang = range / inp.views as f64;
    let mut img = vec![0.0; n * n];

    for view in 0..used {
        let vg = view_geometry(inp, view);
        let row = &sino[view * inp.rays..(view + 1) * inp.rays];
        // Match filter cutoff to pixel Nyquist: the detector is usually
        // finer than the image grid, and filtering up to detector
        // Nyquist only adds ringing the grid cannot represent.
        let det_pitch = if inp.geometry == 0 { vg.det_step } else { FAN_D * vg.det_step };
        let cutoff_eff = inp.cutoff * (det_pitch / h).min(1.0);
        if inp.geometry == 0 {
            let q = filter_row(row, vg.det_step, inp.filter, cutoff_eff);
            let w = parallel_weight(inp, view) * d_ang;
            let (ct, st) = (vg.angle.cos(), vg.angle.sin());
            let inv_step = 1.0 / vg.det_step;
            let pos_step = h * ct * inv_step;
            for j in 0..n {
                let y = 1.0 - (j as f64 + 0.5) * h;
                let s0 = (-1.0 + 0.5 * h) * ct + y * st;
                let mut pos = (s0 - vg.det[0]) * inv_step;
                for i in 0..n {
                    img[j * n + i] += w * interp_pos(&q, pos);
                    pos += pos_step;
                }
            }
        } else {
            // Equiangular fan FBP (Kak & Slaney): weight by cos(gamma)
            // and Parker redundancy weights, ramp-filter along gamma,
            // back-project with 1/L^2 weighting. Parker weights make
            // short scans (range < 360) work: a ray measured once
            // counts fully, a ray whose conjugate was also measured
            // counts half (full 360 scan: every ray half, which is
            // the usual 1/2 in the fan formula).
            let gamma_max = (1.0 / FAN_D).asin() * 1.03;
            let beta_prime = vg.angle + range / 2.0; // 0..range
            let smooth = |x: f64| -> f64 {
                let t = x.clamp(0.0, 1.0);
                (0.5 * PI * t).sin().powi(2)
            };
            let weighted: Vec<f64> = row.iter().zip(&vg.det)
                .map(|(p, g)| {
                    // Conjugate ray (beta+pi+2g, -g) present in scan?
                    let r_fwd = smooth(0.5 + (range - (beta_prime + PI + 2.0 * g))
                                       / (2.0 * gamma_max));
                    let r_bwd = smooth(0.5 + (beta_prime - (PI - 2.0 * g))
                                       / (2.0 * gamma_max));
                    let w_parker = 1.0 / (1.0 + r_fwd + r_bwd);
                    p * g.cos() * w_parker
                }).collect();
            let q = filter_row(&weighted, vg.det_step, inp.filter, cutoff_eff);
            let (cb, sb) = (vg.angle.cos(), vg.angle.sin());
            // Source at FAN_D*(cb,sb); central direction -(cb,sb).
            // For point x: L = FAN_D - x.u (u = source direction),
            // gamma = atan2( x.v , L ) with v = perpendicular of u.
            let v = (-sb, cb);
            for j in 0..n {
                let y = 1.0 - (j as f64 + 0.5) * h;
                for i in 0..n {
                    let x = -1.0 + (i as f64 + 0.5) * h;
                    let l = FAN_D - (x * cb + y * sb);
                    if l <= 0.1 { continue; }
                    let gamma = fast_atan(-(x * v.0 + y * v.1) / l);
                    img[j * n + i] += d_ang * FAN_D * interp(&q, &vg.det, vg.det_step, gamma)
                        / (l * l);
                }
            }
        }
    }
    // p is dimensionless attenuation over cm; the angular integral of
    // filtered projections yields mu * UNIT_CM (see MODEL.md). Plain
    // back-projection (filter 0) is scaled so a water disk centre reads
    // roughly right; the 1/r blur is the point of the demo.
    let scale = if inp.filter == 0 {
        1.0 / (2.0 * PI * 0.75 * UNIT_CM * MU_REF)
    } else {
        1.0 / (UNIT_CM * MU_REF)
    };
    for v in img.iter_mut() { *v *= scale; }
    img
}

// --------------------------------------------------------------------- SART
/// Bilinear sample of mu_rel image at (x,y); also returns the 4 pixel
/// indices and weights for the adjoint (back-projection) step.
fn bilinear(n: usize, x: f64, y: f64) -> ([usize; 4], [f64; 4]) {
    let h = 2.0 / n as f64;
    bilinear_grid(n, (x + 1.0) / h - 0.5, (1.0 - y) / h - 0.5)
}

fn bilinear_grid(n: usize, gx0: f64, gy0: f64) -> ([usize; 4], [f64; 4]) {
    let gx = gx0.clamp(0.0, n as f64 - 1.001);
    let gy = gy0.clamp(0.0, n as f64 - 1.001);
    let i = gx.floor() as usize;
    let j = gy.floor() as usize;
    let fx = gx - i as f64;
    let fy = gy - j as f64;
    let idx = [j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1];
    let w = [
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    ];
    (idx, w)
}

/// Sample points along a ray through the unit disk: (t_start, count).
fn ray_span(o: (f64, f64), d: (f64, f64), step: f64) -> Option<(f64, usize)> {
    // |o + t d|^2 = 1, d unit
    let b = o.0 * d.0 + o.1 * d.1;
    let c = o.0 * o.0 + o.1 * o.1 - 1.0;
    let disc = b * b - c;
    if disc <= 0.0 { return None; }
    let sq = disc.sqrt();
    let t1 = -b - sq;
    let t2 = -b + sq;
    if t2 <= 0.0 { return None; }
    let count = ((t2 - t1) / step).ceil() as usize;
    Some((t1 + step / 2.0, count.max(1)))
}

pub struct SartResult {
    pub img: Vec<f64>,          // mu_rel
    pub rmse_curve: Vec<f64>,   // HU RMSE vs truth per iteration (if truth given)
    pub residual: f64,          // RMS(p - p_hat) at the end
    pub iterations_done: usize,
}

/// Gradient of isotropic total variation, div(grad x / |grad x|_eps),
/// with Neumann boundaries. eps (mu_rel units) regularises flat areas.
fn tv_gradient(x: &[f64], n: usize) -> Vec<f64> {
    tv_gradient_eps(x, n, 0.005)
}

fn tv_gradient_eps(x: &[f64], n: usize, eps: f64) -> Vec<f64> {
    let mut g = vec![0.0; n * n];
    // Forward differences, then divergence of the normalised field.
    let mut px = vec![0.0; n * n];
    let mut py = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let dx = if i + 1 < n { x[j * n + i + 1] - x[j * n + i] } else { 0.0 };
            let dy = if j + 1 < n { x[(j + 1) * n + i] - x[j * n + i] } else { 0.0 };
            let norm = (dx * dx + dy * dy + eps * eps).sqrt();
            px[j * n + i] = dx / norm;
            py[j * n + i] = dy / norm;
        }
    }
    for j in 0..n {
        for i in 0..n {
            let dpx = px[j * n + i] - if i > 0 { px[j * n + i - 1] } else { 0.0 };
            let dpy = py[j * n + i] - if j > 0 { py[(j - 1) * n + i] } else { 0.0 };
            g[j * n + i] = -(dpx + dpy); // grad TV = -div(grad/|grad|)
        }
    }
    g
}

/// SART: simultaneous algebraic reconstruction, one subset per view,
/// non-negativity, optional smoothing prior (blend with 3x3 blur —
/// a cheap TV-lite). Forward model is a ray-driven bilinear projector,
/// adjoint-matched back-projector.
///
/// method == 2 is ASD-POCS-style TV reconstruction: the same SART
/// data-consistency step, then TV gradient-descent substeps whose
/// total step is `prior` times the RMS change the data step just
/// made (adaptive step size, as in Sidky et al.). TV preserves edges
/// while removing sparse-view streaks/noise — unlike the blur prior.
pub fn sart(inp: &Input, sino: &[f64], truth_hu: Option<&[f64]>) -> SartResult {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let step = h;
    let used = if inp.views_used == 0 { inp.views } else { inp.views_used.min(inp.views) };
    // a_ij scale: p = MU_REF * UNIT_CM * sum(mu_rel * step_units)
    let a_scale = MU_REF * UNIT_CM * step;
    // TV (ASD-POCS) starts from the FBP image, as in clinical
    // implementations; SART starts from blank.
    let mut x = if inp.method == 2 {
        fbp(inp, sino).iter().map(|v| v.clamp(-0.05, 16.0)).collect()
    } else {
        vec![0.0; n * n]
    };
    let mut rmse_curve = Vec::new();
    let mut residual = 0.0;

    // Precompute view geometries once.
    let geoms: Vec<_> = (0..used).map(|v| view_geometry(inp, v)).collect();

    let mut num = vec![0.0; n * n];
    let mut den = vec![0.0; n * n];
    // Per-ray sample buffer: forward projection stores bilinear
    // indices/weights, adjoint reuses them (halves the work).
    let mut buf_idx: Vec<[usize; 4]> = Vec::with_capacity(256);
    let mut buf_w: Vec<[f64; 4]> = Vec::with_capacity(256);
    for _iter in 0..inp.iterations {
        let x_prev = if inp.method == 2 { x.clone() } else { Vec::new() };
        let mut res_sq = 0.0;
        let mut res_n = 0usize;
        for (view, vg) in geoms.iter().enumerate() {
            num.iter_mut().for_each(|v| *v = 0.0);
            den.iter_mut().for_each(|v| *v = 0.0);
            for ray in 0..inp.rays {
                let o = vg.origins[ray];
                let d = vg.dirs[ray];
                let (t0, count) = match ray_span(o, d, step) {
                    Some(v) => v,
                    None => continue,
                };
                // forward projection, buffering bilinear weights
                buf_idx.clear();
                buf_w.clear();
                let mut p_hat = 0.0;
                for k in 0..count {
                    let t = t0 + k as f64 * step;
                    let (idx, w) = bilinear(n, o.0 + d.0 * t, o.1 + d.1 * t);
                    let mut s = 0.0;
                    for m in 0..4 { s += w[m] * x[idx[m]]; }
                    p_hat += s;
                    buf_idx.push(idx);
                    buf_w.push(w);
                }
                p_hat *= a_scale;
                let p = sino[view * inp.rays + ray];
                let r = p - p_hat;
                res_sq += r * r;
                res_n += 1;
                let row_sum = a_scale * count as f64;
                if row_sum <= 0.0 { continue; }
                let corr = a_scale * r / row_sum;
                // adjoint back-projection of the correction
                for k in 0..count {
                    let idx = buf_idx[k];
                    let w = buf_w[k];
                    for m in 0..4 {
                        num[idx[m]] += w[m] * corr;
                        den[idx[m]] += a_scale * w[m];
                    }
                }
            }
            // Classic SART update for this view subset:
            // x_j += lambda * [sum_i a_ij * r_i/row_sum_i] / [sum_i a_ij]
            let lambda = if inp.method == 2 { 0.5 } else { SART_LAMBDA };
            for j in 0..n * n {
                if den[j] > 1e-12 {
                    x[j] += lambda * num[j] / den[j];
                }
            }
            for v in x.iter_mut() {
                *v = v.clamp(-0.05, 16.0);
            }
        }
        if inp.method == 2 && inp.prior > 0.0 {
            // ASD-POCS TV step: descend TV by a total RMS distance of
            // prior * (RMS change from the data step), in substeps.
            let d_rms = (x.iter().zip(&x_prev)
                .map(|(a, b)| (a - b) * (a - b)).sum::<f64>()
                / (n * n) as f64).sqrt()
                // Floor: pure ASD-POCS step decays with the data-step
                // change and TV stops acting just as streaks settle in;
                // a floor (8 HU RMS) keeps it effective.
                .max(0.008);
            let substeps = 25;
            for _ in 0..substeps {
                let g = tv_gradient(&x, n);
                let g_rms = (g.iter().map(|v| v * v).sum::<f64>()
                    / (n * n) as f64).sqrt().max(1e-9);
                let alpha = inp.prior * d_rms / (substeps as f64 * g_rms);
                for j in 0..n * n {
                    x[j] = (x[j] - alpha * g[j]).clamp(-0.05, 16.0);
                }
            }
        } else if inp.prior > 0.0 {
            let blurred = blur3(&x, n);
            let a = inp.prior;
            for j in 0..n * n {
                x[j] = (1.0 - a) * x[j] + a * blurred[j];
            }
        }
        residual = (res_sq / res_n.max(1) as f64).sqrt();
        if let Some(truth) = truth_hu {
            rmse_curve.push(rmse_hu(&x, truth, n));
        }
    }
    SartResult { img: x, rmse_curve, residual,
                 iterations_done: inp.iterations }
}

/// Relaxation; tuned so SART converges in ~10 iterations at 180 views
/// without overshoot (checked by the validation anchors).
const SART_LAMBDA: f64 = 0.8;

// --------------------------------------------------------------------- MBIR
/// Model-based iterative reconstruction (method 3): penalised
/// weighted least squares
///   min_x  sum_i w_i (p_i - [A x]_i)^2 + beta * R(x),
/// R = sum over neighbour pairs sqrt(d^2 + delta^2) (Charbonnier /
/// Huber-like edge-preserving prior, delta = 0.01 mu_rel ~ 10 HU).
/// Statistical weights w_i = exp(-(p_i - 2.2)) are proportional to
/// detected counts (Var(p_i) ~ 1/counts), so photon-starved rays
/// through bone/metal are trusted less — the thing FBP cannot do.
/// A and A^T are the same bilinear projector pair SART uses (matched
/// forward/adjoint); optimisation is ordered-subset gradient descent
/// (6 interleaved subsets) with a diagonal surrogate preconditioner
/// c_j = sum_i w_i a_ij (sum_k a_ik) (separable paraboloidal
/// surrogate curvature), initialised from FBP.
///
/// Note the remaining mismatch: the true acquisition is exact
/// ellipse ray-tracing, A is a bilinear pixel model. MBIR minimises
/// the stated objective; it cannot beat that model error, which is
/// why noiseless full-data RMSE saturates near (not far below) FBP.
pub fn mbir(inp: &Input, sino: &[f64], truth_hu: Option<&[f64]>) -> SartResult {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let step = h;
    let used = if inp.views_used == 0 { inp.views } else { inp.views_used.min(inp.views) };
    let a_scale = MU_REF * UNIT_CM * step;
    // Prior strength mapping: slider 0..0.6 -> beta. Calibrated so
    // prior ~0.15-0.3 is a good low-dose operating point (anchors).
    let beta = inp.prior * 0.02;
    let mut x: Vec<f64> = fbp(inp, sino).iter()
        .map(|v| v.clamp(-0.05, 16.0)).collect();
    let geoms: Vec<_> = (0..used).map(|v| view_geometry(inp, v)).collect();
    let n_sub = 6usize.min(used.max(1));
    // Statistical weights ~ counts, normalised so a typical
    // soft-tissue ray (p~2.2) has w=1. Precomputed once: they do
    // not depend on the iterate.
    let weights: Vec<f64> = sino.iter()
        .map(|p| (-(p - 2.2)).exp().clamp(0.002, 20.0)).collect();
    // Diagonal surrogate curvature per subset, also iterate-
    // independent. Computing it once instead of every subset
    // iteration removes roughly a third of the projector work.
    let mut subset_curv = vec![vec![0.0; n * n]; n_sub];
    for (view, vg) in geoms.iter().enumerate() {
        let curv = &mut subset_curv[view % n_sub];
        for ray in 0..inp.rays {
            let o = vg.origins[ray];
            let d = vg.dirs[ray];
            let (t0, count) = match ray_span(o, d, step) {
                Some(v) => v,
                None => continue,
            };
            let wgt = weights[view * inp.rays + ray];
            let c_ray = a_scale * wgt * (a_scale * count as f64);
            // Incremental bilinear coordinates: step == pixel size,
            // so grid coords advance by exactly (d.0, -d.1) per sample.
            let mut gx = (o.0 + d.0 * t0 + 1.0) / h - 0.5;
            let mut gy = (1.0 - (o.1 + d.1 * t0)) / h - 0.5;
            for _ in 0..count {
                let (idx, w) = bilinear_grid(n, gx, gy);
                for m in 0..4 { curv[idx[m]] += w[m] * c_ray; }
                gx += d.0;
                gy -= d.1;
            }
        }
    }
    let mut grad = vec![0.0; n * n];
    let mut buf_idx: Vec<[usize; 4]> = Vec::with_capacity(256);
    let mut buf_w: Vec<[f64; 4]> = Vec::with_capacity(256);
    let mut rmse_curve = Vec::new();
    let mut residual = 0.0;
    for _iter in 0..inp.iterations {
        let mut res_sq = 0.0;
        let mut res_n = 0usize;
        for sub in 0..n_sub {
            grad.iter_mut().for_each(|v| *v = 0.0);
            for (view, vg) in geoms.iter().enumerate() {
                if view % n_sub != sub { continue; }
                for ray in 0..inp.rays {
                    let o = vg.origins[ray];
                    let d = vg.dirs[ray];
                    let (t0, count) = match ray_span(o, d, step) {
                        Some(v) => v,
                        None => continue,
                    };
                    buf_idx.clear();
                    buf_w.clear();
                    let mut p_hat = 0.0;
                    let mut gx = (o.0 + d.0 * t0 + 1.0) / h - 0.5;
                    let mut gy = (1.0 - (o.1 + d.1 * t0)) / h - 0.5;
                    for _ in 0..count {
                        let (idx, w) = bilinear_grid(n, gx, gy);
                        let mut s = 0.0;
                        for m in 0..4 { s += w[m] * x[idx[m]]; }
                        p_hat += s;
                        buf_idx.push(idx);
                        buf_w.push(w);
                        gx += d.0;
                        gy -= d.1;
                    }
                    p_hat *= a_scale;
                    let p = sino[view * inp.rays + ray];
                    let r = p_hat - p;
                    if sub == 0 {
                        res_sq += r * r;
                        res_n += 1;
                    }
                    let wgt = weights[view * inp.rays + ray];
                    let g_ray = a_scale * wgt * r;
                    for k in 0..count {
                        let idx = buf_idx[k];
                        let w = buf_w[k];
                        for m in 0..4 {
                            grad[idx[m]] += w[m] * g_ray;
                        }
                    }
                }
            }
            // Prior gradient for this subset (scaled so a full
            // iteration applies beta once in total).
            if beta > 0.0 {
                let pg = tv_gradient_eps(&x, n, 0.01);
                let bsub = beta / n_sub as f64;
                for j in 0..n * n {
                    grad[j] += bsub * pg[j];
                }
            }
            // Preconditioned gradient step with the precomputed
            // subset curvature; relaxation 0.4 (tuned, see D22).
            let curv = &subset_curv[sub];
            let alpha = 0.4;
            for j in 0..n * n {
                if curv[j] > 1e-12 {
                    x[j] = (x[j] - alpha * grad[j] / curv[j])
                        .clamp(-0.05, 16.0);
                }
            }
        }
        residual = (res_sq / res_n.max(1) as f64).sqrt();
        if let Some(truth) = truth_hu {
            rmse_curve.push(rmse_hu(&x, truth, n));
        }
    }
    SartResult { img: x, rmse_curve, residual,
                 iterations_done: inp.iterations }
}
pub fn blur3(img: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let mut s = 0.0;
            let mut c = 0.0;
            for dj in -1i32..=1 {
                for di in -1i32..=1 {
                    let ii = i as i32 + di;
                    let jj = j as i32 + dj;
                    if ii >= 0 && jj >= 0 && ii < n as i32 && jj < n as i32 {
                        let w = if di == 0 && dj == 0 { 4.0 } else if di == 0 || dj == 0 { 2.0 } else { 1.0 };
                        s += w * img[jj as usize * n + ii as usize];
                        c += w;
                    }
                }
            }
            out[j * n + i] = s / c;
        }
    }
    out
}

/// HU RMSE of a mu_rel image against HU truth, inside r<0.92, HU clipped
/// to [-1000, 1500] so metal does not dominate the metric.
pub fn rmse_hu(mu: &[f64], truth_hu: &[f64], n: usize) -> f64 {
    let h = 2.0 / n as f64;
    let mut sq = 0.0;
    let mut cnt = 0usize;
    for j in 0..n {
        let y = 1.0 - (j as f64 + 0.5) * h;
        for i in 0..n {
            let x = -1.0 + (i as f64 + 0.5) * h;
            if x * x + y * y > 0.92 * 0.92 { continue; }
            let rec = (1000.0 * (mu[j * n + i] - 1.0)).clamp(-1000.0, 1500.0);
            let tru = truth_hu[j * n + i].clamp(-1000.0, 1500.0);
            sq += (rec - tru) * (rec - tru);
            cnt += 1;
        }
    }
    (sq / cnt.max(1) as f64).sqrt()
}

/// Forward-project a mu_rel image into a sinogram (same ray geometry
/// and bilinear projector as SART). Used by normalized MAR.
pub fn forward_project(inp: &Input, img: &[f64]) -> Vec<f64> {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let a_scale = MU_REF * UNIT_CM * h;
    let mut sino = vec![0.0; inp.views * inp.rays];
    for view in 0..inp.views {
        let vg = view_geometry(inp, view);
        for ray in 0..inp.rays {
            let o = vg.origins[ray];
            let d = vg.dirs[ray];
            let (t0, count) = match ray_span(o, d, h) {
                Some(v) => v,
                None => continue,
            };
            let mut sum = 0.0;
            for k in 0..count {
                let t = t0 + k as f64 * h;
                let (idx, w) = bilinear(n, o.0 + d.0 * t, o.1 + d.1 * t);
                for m in 0..4 { sum += w[m] * img[idx[m]]; }
            }
            sino[view * inp.rays + ray] = a_scale * sum;
        }
    }
    sino
}

// ------------------------------------------------- Learned PnP (method 4)
/// Plug-and-play reconstruction with the learned CNN denoiser
/// (src/cnn.rs, weights trained by `ct train` on synthetic
/// low-dose FBP from this core — see docs/MODEL.md for the exact
/// training distribution and its out-of-distribution failures).
///
/// Alternates, for `rounds` rounds:
///   z = x + alpha * (CNN(x) - x)     (learned prior step)
///   x = one simultaneous data-consistency step from z (except
///       the last round, so the output is the denoised image)
/// starting from the FBP image. Everything runs in calibrated
/// mu_rel units (the denoiser's training units); the data step
/// therefore forward-projects calib * A x against the measured
/// sinogram. `prior` slider = strength: alpha = clamp(prior/0.3)
/// (prior 0.3 = full denoiser, 0 = pure data consistency).
/// `iterations` = rounds, capped at 6: each round costs one CNN
/// pass plus one projector sweep, and returns saturate well
/// before that (measured, docs/MODEL.md).
pub fn pnp(inp: &Input, sino: &[f64], truth_hu: Option<&[f64]>,
           calib: f64) -> SartResult {
    let n = inp.grid;
    let rounds = inp.iterations.clamp(1, 6);
    let alpha = (inp.prior / 0.3).clamp(0.0, 1.0);
    let mut x: Vec<f64> = fbp(inp, sino).iter()
        .map(|v| (v / calib).clamp(-0.05, 16.0)).collect();
    let mut rmse_curve = Vec::new();
    let mut residual = 0.0;
    for round in 0..rounds {
        // Denoise strength decays x0.35 per round: the CNN was
        // trained on raw FBP noise and is not idempotent — applied
        // to an already-clean image it keeps shrinking contrast
        // (measured at constant strength: head low-dose RMSE
        // 37 -> 59 HU over 4 rounds, lesion 57 -> 20 HU). With
        // decay, extra rounds cost a little RMSE at full data
        // (37 -> 42) but buy data consistency where FBP is
        // inconsistent: limited-angle 120 deg RMSE 462 (1 round)
        // -> 352 (4 rounds), residual 0.87 -> 0.37.
        let alpha_r = alpha * 0.35f64.powi(round as i32);
        if alpha_r > 0.0 {
            let denoised = crate::cnn::denoise_mu(&x, n);
            for j in 0..n * n {
                x[j] = (x[j] + alpha_r * (denoised[j] - x[j]))
                    .clamp(-0.05, 16.0);
            }
        }
        if round + 1 < rounds {
            // Gentle data consistency: one simultaneous
            // Landweber step (see dc_sweep), not a sequential
            // SART sweep — the latter is a full data fit and
            // undoes the denoiser (measured, docs/MODEL.md).
            residual = dc_sweep(inp, sino, &mut x, calib, 0.5);
        }
        if let Some(truth) = truth_hu {
            rmse_curve.push(rmse_hu(&x, truth, n));
        }
    }
    if rounds == 1 {
        // Report the data residual of the denoised image itself:
        // how far the prior pulled it from the measurements.
        let synth = forward_project(inp, &x);
        let mut sq = 0.0;
        for i in 0..sino.len().min(synth.len()) {
            let r = sino[i] - calib * synth[i];
            sq += r * r;
        }
        residual = (sq / sino.len().max(1) as f64).sqrt();
    }
    SartResult { img: x, rmse_curve, residual,
                 iterations_done: rounds }
}

/// One simultaneous data-consistency (Landweber) step on a
/// calibrated-mu image: forward-model p_hat = calib * A x,
/// accumulate the SART-normalised correction over ALL views,
/// then update once with relaxation `lambda`. Sequential
/// per-view SART subsets would amount to a full data fit in a
/// single sweep (180 subsets), re-injecting the noise and the
/// monoenergetic-model cupping the denoiser just removed —
/// measured RMSE worsening every PnP round. One simultaneous
/// step is the honest PnP proximal-ish move: toward the data,
/// by a controlled amount. Returns RMS(p - p_hat).
fn dc_sweep(inp: &Input, sino: &[f64], x: &mut [f64], calib: f64,
            lambda: f64) -> f64 {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let step = h;
    let used = if inp.views_used == 0 { inp.views }
               else { inp.views_used.min(inp.views) };
    let a_scale = MU_REF * UNIT_CM * step;
    let mut num = vec![0.0; n * n];
    let mut den = vec![0.0; n * n];
    let mut buf_idx: Vec<[usize; 4]> = Vec::with_capacity(256);
    let mut buf_w: Vec<[f64; 4]> = Vec::with_capacity(256);
    let (mut res_sq, mut res_n) = (0.0f64, 0usize);
    for view in 0..used {
        let vg = view_geometry(inp, view);
        for ray in 0..inp.rays {
            let o = vg.origins[ray];
            let d = vg.dirs[ray];
            let (t0, count) = match ray_span(o, d, step) {
                Some(v) => v,
                None => continue,
            };
            buf_idx.clear();
            buf_w.clear();
            let mut p_hat = 0.0;
            for k in 0..count {
                let t = t0 + k as f64 * step;
                let (idx, w) = bilinear(n, o.0 + d.0 * t, o.1 + d.1 * t);
                let mut s = 0.0;
                for m in 0..4 { s += w[m] * x[idx[m]]; }
                p_hat += s;
                buf_idx.push(idx);
                buf_w.push(w);
            }
            p_hat *= calib * a_scale;
            let r = sino[view * inp.rays + ray] - p_hat;
            res_sq += r * r;
            res_n += 1;
            // SART correction with a_ij = calib*a_scale*w:
            // corr_i = r_i / count_i, den_j = sum_i a_ij.
            let corr = r / count as f64;
            for k in 0..count {
                let idx = buf_idx[k];
                let w = buf_w[k];
                for m in 0..4 {
                    num[idx[m]] += w[m] * corr;
                    den[idx[m]] += calib * a_scale * w[m];
                }
            }
        }
    }
    for j in 0..n * n {
        if den[j] > 1e-12 {
            x[j] = (x[j] + lambda * num[j] / den[j]).clamp(-0.05, 16.0);
        }
    }
    (res_sq / res_n.max(1) as f64).sqrt()
}
