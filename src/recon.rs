//! Reconstruction: FFT filtering, parallel/fan FBP, SART iteration.

use crate::{par_chunks_mut, view_geometry, Input, FAN_D, MU_REF, UNIT_CM};
use std::f64::consts::PI;

// ---------------------------------------------------------------------- FFT
/// In-place radix-2 FFT with a precomputed twiddle table
/// tw[k] = e^{-2 pi i k / n}, k < n/2. Forward transform only: the
/// ramp filter runs its inverse as conj(FFT(conj(x))).
fn fft(a: &mut [(f64, f64)], tw: &[(f64, f64)]) {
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
        let stride = n / len;
        for block in a.chunks_exact_mut(len) {
            let (lo, hi) = block.split_at_mut(len / 2);
            for (k, (u, v)) in lo.iter_mut().zip(hi).enumerate() {
                let w = tw[k * stride];
                let t = (v.0 * w.0 - v.1 * w.1, v.0 * w.1 + v.1 * w.0);
                *v = (u.0 - t.0, u.1 - t.1);
                *u = (u.0 + t.0, u.1 + t.1);
            }
        }
        len <<= 1;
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

/// Detector sampling geometry of the ramp filter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Detector {
    /// Equal spacing in length (parallel beam, flat cone-beam panel).
    Flat,
    /// Equal spacing in fan angle: the ramp kernel carries the extra
    /// (gamma / sin gamma)^2 factor of the equiangular fan formula
    /// (Kak & Slaney, eq. 3.106). Leaving it out biases uniform
    /// water by +10..+30 HU, position-dependent (measured).
    Equiangular,
}

/// Apodised ramp filter for rows of one length. The ramp is the DFT
/// of the band-limited spatial kernel h(0) = 1/(4 d^2), h(odd k) =
/// -1/(pi k d)^2, h(even k) = 0, not a sampled |nu|: sampling |nu|
/// zeroes the DC bin and biases the image low unless rows are
/// padded 8x, while the kernel needs only the 2x that makes the
/// convolution linear. Output is scaled as the continuous
/// q(s) = integral |nu| W(nu) P(nu) e^{2 pi i nu s} dnu, so
/// back-projection is a plain angular integral.
pub struct RowFilter {
    n: usize,
    /// Frequency response including the 1/m inverse-FFT factor;
    /// empty for filter 0 (plain back-projection, identity).
    response: Vec<f64>,
    tw: Vec<(f64, f64)>,
}

impl RowFilter {
    pub fn new(n: usize, step: f64, filter: usize, cutoff: f64,
               detector: Detector) -> Self {
        if filter == 0 {
            return RowFilter { n, response: Vec::new(), tw: Vec::new() };
        }
        let m = (2 * n).next_power_of_two();
        let tw: Vec<(f64, f64)> = (0..m / 2).map(|k| {
            let a = -2.0 * PI * k as f64 / m as f64;
            (a.cos(), a.sin())
        }).collect();
        let mut h = vec![(0.0, 0.0); m];
        h[0].0 = 0.25 / step; // kernel * step (the convolution's ds)
        for k in (1..n).step_by(2) {
            let x = match detector {
                Detector::Flat => k as f64 * step,
                Detector::Equiangular => (k as f64 * step).sin(),
            };
            let v = -step / (PI * PI * x * x);
            h[k].0 = v;
            h[m - k].0 = v;
        }
        fft(&mut h, &tw);
        let response = h.iter().enumerate().map(|(k, v)| {
            // |nu| / nu_nyquist, then relative to the cutoff
            let u = k.min(m - k) as f64 / (m / 2) as f64 / cutoff;
            v.0 * apod(filter, u) / m as f64
        }).collect();
        RowFilter { n, response, tw }
    }

    /// Filter consecutive rows of length n in place. The response is
    /// real and even, so two real rows share one complex FFT.
    pub fn apply(&self, rows: &mut [f64]) {
        if self.response.is_empty() { return; }
        let m = self.response.len();
        let mut a = vec![(0.0, 0.0); m];
        for pair in rows.chunks_mut(2 * self.n) {
            let (r0, r1) = pair.split_at_mut(self.n);
            a.fill((0.0, 0.0));
            for (z, v) in a.iter_mut().zip(r0.iter()) { z.0 = *v; }
            for (z, v) in a.iter_mut().zip(r1.iter()) { z.1 = *v; }
            fft(&mut a, &self.tw);
            // multiply and conjugate: the inverse is conj(FFT(conj))
            for (z, h) in a.iter_mut().zip(&self.response) {
                *z = (z.0 * h, -z.1 * h);
            }
            fft(&mut a, &self.tw);
            for (z, v) in a.iter().zip(r0.iter_mut()) { *v = z.0; }
            for (z, v) in a.iter().zip(r1.iter_mut()) { *v = -z.1; }
        }
    }
}

/// Truncated atan series for fan angles; atan2 per pixel per view is
/// the FBP hot spot. Error is v^11/11: < 1e-5 rad for every pixel in
/// the unit disk (|v| <= 0.354), far below the detector pitch. Not a
/// general atan (0.05 rad off at |v| = 1).
#[inline]
fn fan_atan(x: f64) -> f64 {
    let v2 = x * x;
    x * (1.0 - v2 * (1.0 / 3.0 - v2 * (0.2 - v2 * (1.0 / 7.0 - v2 / 9.0))))
}

#[inline]
pub fn interp_pos(row: &[f64], pos: f64) -> f64 {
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

/// Angular taper of the short-scan weights, radians.
const SHORT_SCAN_TAPER: f64 = 10.0 * PI / 180.0;

/// Fan-beam redundancy weight of ray (beta_prime, gamma), beta_prime
/// in 0..range. The line it measures is also measured by the
/// conjugate ray (beta + pi + 2 gamma, -gamma) when that view is in
/// range; the weights of one line must sum to 1 or the image picks up
/// a smooth bias. w = c(ray) / (c(ray) + c(conjugate)) with a sin^2
/// taper c at both scan ends (Noo et al. 2002) does so exactly for
/// any range; a full scan has no ends and gets 1/2 everywhere.
pub fn fan_weight(range: f64, beta_prime: f64, gamma: f64) -> f64 {
    let turn = 2.0 * PI;
    if range >= turn - 1e-9 { return 0.5; }
    let c = |b: f64| -> f64 {
        if !(0.0..=range).contains(&b) { return 0.0; }
        // the floor keeps once-measured rays at the very ends (c -> 0
        // over c + 0) at weight 1 instead of 0/0
        let t = (b.min(range - b) / SHORT_SCAN_TAPER).min(1.0);
        (0.5 * PI * t).sin().powi(2).max(1e-6)
    };
    let own = c(beta_prime);
    let conj = (beta_prime + PI + 2.0 * gamma).rem_euclid(turn);
    own / (own + c(conj)).max(1e-12)
}

/// Filter cutoff matched to pixel Nyquist: the detector is usually
/// finer than the image grid, and filtering up to detector Nyquist
/// only adds ringing and noise the grid cannot represent.
/// `pitch` is the detector pitch at the isocentre, units.
fn matched_cutoff(inp: &Input, pitch: f64) -> f64 {
    inp.cutoff * (pitch * inp.grid as f64 / 2.0).min(1.0)
}

/// Detector pitch at the isocentre, phantom units.
fn iso_pitch(inp: &Input) -> f64 {
    let step = view_geometry(&Input { views: 1, ..inp.clone() }, 0).det_step;
    if inp.geometry == 0 { step } else { FAN_D * step }
}

/// Filtered (or plain) back-projection. Returns mu_rel image, N*N,
/// row-major with first row at y=+1. `views_used` 0 = all views.
/// Pixels whose centre lies outside the scan field of view (unit
/// disk) are not measured from all sides and are set to air.
pub fn fbp(inp: &Input, sino: &[f64]) -> Vec<f64> {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let rays = inp.rays;
    let used = if inp.views_used == 0 { inp.views } else { inp.views_used.min(inp.views) };
    let range = inp.range_deg * PI / 180.0;
    let d_ang = range / inp.views as f64;
    let fan = inp.geometry != 0;
    let geoms: Vec<_> = (0..used).map(|v| view_geometry(inp, v)).collect();

    // Weight all rows, then ramp-filter them together.
    let mut q = sino[..used * rays].to_vec();
    if fan {
        // Equiangular fan FBP (Kak & Slaney): cos(gamma) and
        // redundancy weights before the filter, 1/L^2 after it.
        for (row, vg) in q.chunks_exact_mut(rays).zip(&geoms) {
            let beta_prime = vg.angle + range / 2.0;
            for (p, g) in row.iter_mut().zip(&vg.det) {
                *p *= g.cos() * fan_weight(range, beta_prime, *g);
            }
        }
    }
    let step = geoms.first().map_or(1.0, |g| g.det_step);
    let det0 = geoms.first().map_or(0.0, |g| g.det[0]);
    let detector = if fan { Detector::Equiangular } else { Detector::Flat };
    let filter = RowFilter::new(rays, step, inp.filter,
                                matched_cutoff(inp, iso_pitch(inp)), detector);
    // an even number of rows per job keeps the row pairing fixed
    par_chunks_mut(&mut q, 16 * rays, |_, rows| filter.apply(rows));

    // p is dimensionless attenuation over cm; the angular integral of
    // filtered projections yields mu * UNIT_CM (see MODEL.md). Plain
    // back-projection (filter 0) is scaled so a water disk centre reads
    // roughly right; the 1/r blur is the point of the demo.
    let scale = if inp.filter == 0 {
        1.0 / (2.0 * PI * 0.75 * UNIT_CM * MU_REF)
    } else {
        1.0 / (UNIT_CM * MU_REF)
    };
    let view_w: Vec<f64> = (0..used).map(|v| {
        scale * d_ang * if fan { FAN_D } else { parallel_weight(inp, v) }
    }).collect();

    let inv_step = 1.0 / step;
    let mut img = vec![0.0; n * n];
    par_chunks_mut(&mut img, n, |j, line| {
        let y = 1.0 - (j as f64 + 0.5) * h;
        let (i0, i1) = fov_span(n, y);
        if i0 >= i1 { return; }
        let x0 = -1.0 + (i0 as f64 + 0.5) * h;
        for (view, vg) in geoms.iter().enumerate() {
            let row = &q[view * rays..(view + 1) * rays];
            let (c, s) = (vg.angle.cos(), vg.angle.sin());
            let w = view_w[view];
            if fan {
                // Source at FAN_D*(c,s). For point x: L = FAN_D - x.u
                // (u = source direction), tan(gamma) = -x.v / L with
                // v = (-s, c) perpendicular to u. The weight is the
                // squared source-to-pixel distance L^2 + (x.v)^2; the
                // axial L alone belongs to the flat-detector formula.
                let mut l = FAN_D - (x0 * c + y * s);
                let mut t = x0 * s - y * c;
                for px in line[i0..i1].iter_mut() {
                    let inv_l = 1.0 / l;
                    let pos = (fan_atan(t * inv_l) - det0) * inv_step;
                    *px += w * interp_pos(row, pos) / (l * l + t * t);
                    l -= h * c;
                    t += h * s;
                }
            } else {
                let mut pos = (x0 * c + y * s - det0) * inv_step;
                let dpos = h * c * inv_step;
                for px in line[i0..i1].iter_mut() {
                    *px += w * interp_pos(row, pos);
                    pos += dpos;
                }
            }
        }
    });
    img
}

/// Pixel columns [i0, i1) of an image row at height y whose centres
/// lie inside the unit-disk field of view.
pub fn fov_span(n: usize, y: f64) -> (usize, usize) {
    let half = (1.0 - y * y).max(0.0).sqrt();
    let i0 = ((1.0 - half) * n as f64 / 2.0 - 0.5).ceil().max(0.0) as usize;
    (i0, n - i0.min(n / 2))
}

/// Predicted FBP noise (HU standard deviation) at image point (x, y)
/// by propagating Poisson statistics through the reconstruction.
/// Var(p) = e^p / I0 per ray; the ramp turns white projection noise
/// into variance pitch * integral |nu|^2 W^2 dnu; linear detector
/// interpolation, averaged over sub-sample position, multiplies the
/// spectrum by (2 + cos(2 pi nu pitch)) / 3; views add in quadrature
/// with their back-projection weights. No fitted constant. `calib` is
/// the water calibration the image was divided by. Returns 0 where
/// the prediction does not apply (no ramp filter, no sinogram).
pub fn fbp_noise_hu(inp: &Input, sino: &[f64], x: f64, y: f64, calib: f64) -> f64 {
    1000.0 / calib * fbp_variance(inp, sino, x, y, |_, n| 1.0 / n).sqrt()
}

/// Expected FBP noise in a circular region for one tube-current curve
/// (mean 1), in arbitrary units: only the ratio between two curves on
/// the same `sino` (noise-free) is used. Unlike a noise measurement it
/// does not depend on the seed, which matters behind metal, where a
/// handful of photons decides the measured value.
pub fn expected_noise(inp: &Input, sino: &[f64], ma: &[f64],
                      roi: (f64, f64, f64)) -> f64 {
    let mut sum = 0.0;
    let mut count = 0.0;
    for j in -3..=3 {
        for i in -3..=3 {
            let (u, v) = (i as f64 / 3.0, j as f64 / 3.0);
            if u * u + v * v > 1.0 { continue; }
            sum += fbp_variance(inp, sino, roi.0 + u * roi.2, roi.1 + v * roi.2,
                                |view, n| log_count_variance(n * ma[view]));
            count += 1.0;
        }
    }
    (sum / count).sqrt()
}

/// Variance of ln(max(N, 0.5)) for a Poisson count N with this mean,
/// the detector model of `acquire`; 1/mean when photons are plenty.
fn log_count_variance(mean: f64) -> f64 {
    if mean > 50.0 { return 1.0 / mean; }
    let mut prob = (-mean).exp();
    let (mut m1, mut m2) = (0.0, 0.0);
    for k in 0..130 {
        if k > 0 { prob *= mean / k as f64; }
        let v = (k as f64).max(0.5).ln();
        m1 += prob * v;
        m2 += prob * v * v;
    }
    m2 - m1 * m1
}

/// Variance of the reconstructed mu (relative to MU_REF) at a point.
/// `var_p(view, n)` is the variance of a reading that expects n photons
/// at unit tube current.
fn fbp_variance(inp: &Input, sino: &[f64], x: f64, y: f64,
                var_p: impl Fn(usize, f64) -> f64) -> f64 {
    if inp.filter == 0 || sino.len() != inp.views * inp.rays { return 0.0; }
    let tau = iso_pitch(inp);
    let nu_c = matched_cutoff(inp, tau) * 0.5 / tau;
    let steps = 200;
    let d_nu = nu_c / steps as f64;
    let band: f64 = (0..steps).map(|k| {
        let nu = (k as f64 + 0.5) * d_nu;
        let ramp = nu * apod(inp.filter, nu / nu_c);
        2.0 * ramp * ramp * (2.0 + (2.0 * PI * nu * tau).cos()) / 3.0 * d_nu
    }).sum();
    let range = inp.range_deg * PI / 180.0;
    let d_ang = range / inp.views as f64;
    let mut sum = 0.0;
    for view in 0..inp.views {
        let vg = view_geometry(inp, view);
        let (c, s) = (vg.angle.cos(), vg.angle.sin());
        let (det, w) = if inp.geometry == 0 {
            (x * c + y * s, parallel_weight(inp, view))
        } else {
            let l = FAN_D - (x * c + y * s);
            let t = x * s - y * c;
            let g = (t / l).atan();
            (g, fan_weight(range, vg.angle + range / 2.0, g)
                * g.cos() * FAN_D * FAN_D / (l * l + t * t))
        };
        let bin = ((det - vg.det[0]) / vg.det_step).round()
            .clamp(0.0, (inp.rays - 1) as f64) as usize;
        let u = vg.det[bin] / -vg.det[0]; // -1..1 across the detector
        let flux = inp.i0() * (1.0 - inp.bowtie * u * u);
        sum += w * w * var_p(view, flux * (-sino[view * inp.rays + bin]).exp());
    }
    let scale = d_ang / (UNIT_CM * MU_REF);
    scale * scale * sum * tau * band
}

// --------------------------------------------------------------------- SART
/// One sample along a ray: index of the upper-left pixel and the
/// bilinear weights of (ul, ur, ll, lr).
type Sample = (usize, [f64; 4]);

#[inline]
fn bilinear_grid(n: usize, gx0: f64, gy0: f64) -> Sample {
    let gx = gx0.clamp(0.0, n as f64 - 1.001);
    let gy = gy0.clamp(0.0, n as f64 - 1.001);
    let i = gx as usize;
    let j = gy as usize;
    let fx = gx - i as f64;
    let fy = gy - j as f64;
    let w = [
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    ];
    (j * n + i, w)
}

/// Bilinear samples at one-pixel spacing along a ray through the unit
/// disk. This buffer is one row of the system matrix A (times the
/// step length): forward projection and its matched adjoint both read
/// it. Empty when the ray misses the field of view.
fn trace_ray(n: usize, o: (f64, f64), d: (f64, f64), buf: &mut Vec<Sample>) {
    buf.clear();
    let h = 2.0 / n as f64;
    if let Some((t0, count)) = ray_span(o, d, h) {
        // step == pixel size, so grid coordinates advance by (d.0, -d.1)
        let gx = (o.0 + d.0 * t0 + 1.0) / h - 0.5;
        let gy = (1.0 - (o.1 + d.1 * t0)) / h - 0.5;
        buf.extend((0..count).map(|k| {
            bilinear_grid(n, gx + k as f64 * d.0, gy - k as f64 * d.1)
        }));
    }
}

/// Sum of image values over a traced ray.
#[inline]
fn ray_sum(x: &[f64], n: usize, buf: &[Sample]) -> f64 {
    buf.iter().map(|&(i, w)| {
        w[0] * x[i] + w[1] * x[i + 1] + w[2] * x[i + n] + w[3] * x[i + n + 1]
    }).sum()
}

/// Adjoint of `ray_sum`: add `v` times the ray's weights to an image.
#[inline]
fn ray_spread(x: &mut [f64], n: usize, buf: &[Sample], v: f64) {
    for &(i, w) in buf {
        x[i] += w[0] * v;
        x[i + 1] += w[1] * v;
        x[i + n] += w[2] * v;
        x[i + n + 1] += w[3] * v;
    }
}

/// SART accumulation: numerator (weights * corr) and denominator
/// (weights) side by side, so each pixel touches one cache line.
#[inline]
fn ray_spread2(acc: &mut [[f64; 2]], n: usize, buf: &[Sample], corr: f64) {
    for &(i, w) in buf {
        for (j, wj) in [(i, w[0]), (i + 1, w[1]), (i + n, w[2]), (i + n + 1, w[3])] {
            let a = &mut acc[j];
            a[0] += wj * corr;
            a[1] += wj;
        }
    }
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
pub fn sart(inp: &Input, sino: &[f64], truth_hu: Option<&[f64]>,
            calib: f64) -> SartResult {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let used = if inp.views_used == 0 { inp.views } else { inp.views_used.min(inp.views) };
    // a_ij scale: p = MU_REF * UNIT_CM * sum(mu_rel * step_units)
    let a_scale = MU_REF * UNIT_CM * h;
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

    let lambda = if inp.method == 2 { 0.5 } else { SART_LAMBDA };
    let mut acc = vec![[0.0f64; 2]; n * n];
    let mut buf: Vec<Sample> = Vec::with_capacity(2 * n);
    for _iter in 0..inp.iterations {
        let x_prev = if inp.method == 2 { x.clone() } else { Vec::new() };
        let mut res_sq = 0.0;
        let mut res_n = 0usize;
        for (view, vg) in geoms.iter().enumerate() {
            acc.fill([0.0; 2]);
            for ray in 0..inp.rays {
                trace_ray(n, vg.origins[ray], vg.dirs[ray], &mut buf);
                if buf.is_empty() { continue; }
                let p_hat = a_scale * ray_sum(&x, n, &buf);
                let r = sino[view * inp.rays + ray] - p_hat;
                res_sq += r * r;
                res_n += 1;
                ray_spread2(&mut acc, n, &buf, r / (a_scale * buf.len() as f64));
            }
            // Classic SART update for this view subset:
            // x_j += lambda * [sum_i a_ij * r_i/row_sum_i] / [sum_i a_ij]
            for (v, a) in x.iter_mut().zip(&acc) {
                if a[1] > 1e-12 {
                    *v = (*v + lambda * a[0] / a[1]).clamp(-0.05, 16.0);
                }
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
            // Same water calibration as the final image, so the last
            // point of the curve is the RMSE that gets reported.
            let img: Vec<f64> = x.iter().map(|v| v / calib).collect();
            rmse_curve.push(rmse_hu(&img, truth, n));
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
pub fn mbir(inp: &Input, sino: &[f64], truth_hu: Option<&[f64]>,
            calib: f64) -> SartResult {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let used = if inp.views_used == 0 { inp.views } else { inp.views_used.min(inp.views) };
    let a_scale = MU_REF * UNIT_CM * h;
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
    let mut buf: Vec<Sample> = Vec::with_capacity(2 * n);
    let mut subset_curv = vec![vec![0.0; n * n]; n_sub];
    for (view, vg) in geoms.iter().enumerate() {
        let curv = &mut subset_curv[view % n_sub];
        for ray in 0..inp.rays {
            trace_ray(n, vg.origins[ray], vg.dirs[ray], &mut buf);
            let wgt = weights[view * inp.rays + ray];
            let c_ray = a_scale * wgt * (a_scale * buf.len() as f64);
            ray_spread(curv, n, &buf, c_ray);
        }
    }
    // Pixels at the rim of the field are crossed by almost no rays.
    // Dividing the prior gradient by their tiny data curvature threw
    // them to 15,000 HU, so the curvature gets a floor.
    for curv in &mut subset_curv {
        let floor = 0.1 * curv.iter().sum::<f64>() / (n * n) as f64;
        for c in curv.iter_mut() {
            if *c > 1e-12 { *c = c.max(floor); }
        }
    }
    let mut grad = vec![0.0; n * n];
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
                    trace_ray(n, vg.origins[ray], vg.dirs[ray], &mut buf);
                    if buf.is_empty() { continue; }
                    let p_hat = a_scale * ray_sum(&x, n, &buf);
                    let r = p_hat - sino[view * inp.rays + ray];
                    if sub == 0 {
                        res_sq += r * r;
                        res_n += 1;
                    }
                    let wgt = weights[view * inp.rays + ray];
                    ray_spread(&mut grad, n, &buf, a_scale * wgt * r);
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
            // Same water calibration as the final image, so the last
            // point of the curve is the RMSE that gets reported.
            let img: Vec<f64> = x.iter().map(|v| v / calib).collect();
            rmse_curve.push(rmse_hu(&img, truth, n));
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
    par_chunks_mut(&mut sino, inp.rays, |view, row| {
        let vg = view_geometry(inp, view);
        let mut buf: Vec<Sample> = Vec::with_capacity(2 * n);
        for (ray, p) in row.iter_mut().enumerate() {
            trace_ray(n, vg.origins[ray], vg.dirs[ray], &mut buf);
            *p = a_scale * ray_sum(img, n, &buf);
        }
    });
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
    let used = if inp.views_used == 0 { inp.views }
               else { inp.views_used.min(inp.views) };
    let a_scale = calib * MU_REF * UNIT_CM * h;
    let mut acc = vec![[0.0f64; 2]; n * n];
    let mut buf: Vec<Sample> = Vec::with_capacity(2 * n);
    let (mut res_sq, mut res_n) = (0.0f64, 0usize);
    for view in 0..used {
        let vg = view_geometry(inp, view);
        for ray in 0..inp.rays {
            trace_ray(n, vg.origins[ray], vg.dirs[ray], &mut buf);
            if buf.is_empty() { continue; }
            let r = sino[view * inp.rays + ray] - a_scale * ray_sum(x, n, &buf);
            res_sq += r * r;
            res_n += 1;
            // SART correction with a_ij = a_scale * w.
            ray_spread2(&mut acc, n, &buf, r / (a_scale * buf.len() as f64));
        }
    }
    for (v, a) in x.iter_mut().zip(&acc) {
        if a[1] > 1e-12 {
            *v = (*v + lambda * a[0] / a[1]).clamp(-0.05, 16.0);
        }
    }
    (res_sq / res_n.max(1) as f64).sqrt()
}
