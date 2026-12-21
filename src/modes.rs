//! v0.2 modes: dual-energy, cone-beam FDK, helical, perfusion.
//! (TV lives in recon.rs; scatter/bowtie in lib.rs acquisition.)
//! Every mode returns the same Output shape as standard 2D; the
//! extra images / curve2 / aux metrics carry mode-specific data
//! (documented in docs/MODEL.md).

use crate::recon::{fbp, filter_row};
use crate::{
    el_pd, interval, motion_at, view_geometry,
    acquire, acquire_ellipses_ma, build_output, build_output_rois,
    material_ratio, mu_water, phantom, pipeline_mu,
    rasterize, rasterize_ellipses, ray_path, roi_stats, scout_centre_p, spectrum,
    spectrum_model, tcm_curve, Ellipse, Input, Output, Phantom, Rng,
    FAN_D, GD_K_EDGE_KEV, MAT_BONE, MAT_FAT, MAT_GADOLINIUM, MAT_IODINE,
    MAT_LUNG, MAT_METAL, MAT_SOFT, MU_REF, UNIT_CM,
};
use std::f64::consts::PI;

pub fn simulate_mode(inp: &Input) -> Output {
    match inp.mode {
        1 => dual_energy(inp),
        2 => cone_beam(inp),
        3 => helical(inp),
        4 => perfusion(inp),
        5 => photon_counting(inp),
        6 => cardiac(inp),
        7 => tcm_mode(inp),
        // 8 is the DICOM-import flat form, not a simulation mode.
        9 => phase_dark(inp),
        10 => four_d_cone(inp),
        _ => {
            let mut std_inp = inp.clone();
            std_inp.mode = 0;
            crate::simulate(&std_inp)
        }
    }
}

/// Spectrum mean energy (energy-fluence weighted), keV.
fn mean_energy(kvp: f64) -> f64 {
    let (e, w) = spectrum(kvp);
    let sw: f64 = w.iter().sum();
    if sw <= 0.0 { return 65.0; }
    e.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() / sw
}

/// Iodine response at energy E relative to water:
/// R(E) = ratio_iodine(E)/ratio_water(E). A pixel with water
/// component w and iodine component i (both mu_rel at 65 keV) in a
/// monoenergetic image at E, water-calibrated, reads w + i*R(E).
fn iodine_response(e_kev: f64) -> f64 {
    material_ratio(MAT_IODINE, e_kev) / (mu_water(e_kev) / MU_REF)
}

/// Decomposition basis coefficients for one tube voltage, calibrated
/// the way real DE systems calibrate: from the spectrum as
/// transmitted through a reference water path (12 cm, matching the
/// water calibration in pipeline_mu), not from the incident spectrum
/// mean. Beam hardening through the patient shifts the effective
/// energy up several keV; using incident-spectrum means underestimates
/// iodine by ~30% in this model (measured). Returns (a, b) with
/// m_measured = a*w + b*i for water/iodine components w, i.
fn de_basis(kvp: f64) -> (f64, f64) {
    let (energies, weights) = spectrum(kvp);
    let l_ref = 12.0;
    let mut t_sum = 0.0;
    let mut a_num = 0.0;
    let mut b_num = 0.0;
    for b in 0..9 {
        if weights[b] <= 0.0 { continue; }
        let t = weights[b] * (-mu_water(energies[b]) * l_ref).exp();
        t_sum += t;
        a_num += t * (mu_water(energies[b]) / MU_REF);
        b_num += t * material_ratio(MAT_IODINE, energies[b]);
    }
    // Water-calibration factor applied by pipeline_mu.
    let calib = (-t_sum.ln()) / (MU_REF * l_ref);
    (a_num / t_sum / calib, b_num / t_sum / calib)
}

/// Iodine concentration scale: 1 mg/mL iodine = +25 HU at the 65 keV
/// reference, so mg/mL = 1000 * i / 25 = 40 i.
const MGML_PER_I: f64 = 40.0;

// ------------------------------------------------------------ dual-energy
/// Two acquisitions (kvp_low / kvp_high) at half flux each — total
/// dose is split, as in dual-source / fast-kVp-switching scanners —
/// FBP each, then image-domain two-material (water/iodine)
/// decomposition per pixel. Outputs: virtual monoenergetic image
/// (VMI, main view), iodine map (mg/mL), water map, low-energy image.
/// Bone is NOT a basis material, so bone/calcium leaks into the
/// iodine map — a real limitation of two-material decomposition,
/// kept visible rather than hidden.
fn dual_energy(inp: &Input) -> Output {
    let ph = phantom(inp.phantom);
    let n = inp.grid;
    let truth_hu = rasterize(&ph, n);

    let mut lo = inp.clone();
    lo.mode = 0;
    lo.kvp = inp.kvp_low;
    lo.mono = false;
    lo.method = 0; // FBP each; iterative DE is out of scope (docs)
    lo.bhc = false; // BHC maps to the 65 keV scale; the DE basis is
                    // calibrated for water-calibrated images
    lo.log10_i0 = inp.log10_i0 - 2.0f64.log10();
    lo.views_used = 0;
    let mut hi = lo.clone();
    hi.kvp = inp.kvp_high;
    hi.seed = inp.seed.wrapping_add(7919);

    let (mu_lo, _, _, _, sino_lo, p_max, min_t, _) =
        pipeline_mu(&lo, acquire(&lo, &ph), None);
    let (mu_hi, _, _, _, _sino_hi, _, _, _) =
        pipeline_mu(&hi, acquire(&hi, &ph), None);

    let e_lo = mean_energy(inp.kvp_low);
    let e_hi = mean_energy(inp.kvp_high);
    let (a_lo, b_lo) = de_basis(inp.kvp_low);
    let (a_hi, b_hi) = de_basis(inp.kvp_high);
    let det = a_lo * b_hi - a_hi * b_lo;
    let dr = (b_lo - b_hi).abs().max(1e-6);
    let r_vmi = iodine_response(inp.vmi_kev);

    let mut iodine = vec![0.0; n * n];   // mg/mL
    let mut water_hu = vec![0.0; n * n];
    let mut vmi_mu = vec![0.0; n * n];   // 1 + VMI_HU/1000
    let mut lo_hu = vec![0.0; n * n];
    for k in 0..n * n {
        // Solve [a_lo b_lo; a_hi b_hi] [w; i] = [mu_lo; mu_hi].
        let w_comp = (mu_lo[k] * b_hi - mu_hi[k] * b_lo) / det;
        let i_comp = (a_lo * mu_hi[k] - a_hi * mu_lo[k]) / det;
        iodine[k] = MGML_PER_I * i_comp;
        water_hu[k] = 1000.0 * (w_comp - 1.0);
        vmi_mu[k] = w_comp + i_comp * r_vmi;
        lo_hu[k] = 1000.0 * (mu_lo[k] - 1.0);
    }

    // Metrics (RMSE/CNR/score) are computed on the VMI.
    let mut out = build_output(inp, &ph, truth_hu, vmi_mu, sino_lo,
                               Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;
    // Dose is the sum of the two half-flux acquisitions.
    out.dose_mgy = lo.dose_mgy() + hi.dose_mgy();
    let quality = 100.0 * (-out.rmse_hu / 120.0).exp()
        * (0.55 + 0.45 * (out.cnr / 4.0).min(1.0));
    out.score = (quality - 12.0 * (1.0 + out.dose_mgy / 15.0).log10())
        .clamp(0.0, 100.0);

    // Iodine-map metrics + decomposition noise amplification.
    let (iod_lesion, _) = roi_stats(&iodine, n, ph.lesion.0, ph.lesion.1, ph.lesion.2);
    let (iod_bg, iod_bg_std) = roi_stats(&iodine, n, ph.background.0,
                                         ph.background.1, ph.background.2);
    let iod_cnr = if iod_bg_std > 0.01 {
        (iod_lesion - iod_bg).abs() / iod_bg_std
    } else { 0.0 };
    let (_, lo_bg_std_hu) = roi_stats(&lo_hu, n, ph.background.0,
                                      ph.background.1, ph.background.2);
    let hi_hu: Vec<f64> = mu_hi.iter().map(|m| 1000.0 * (m - 1.0)).collect();
    let (_, hi_bg_std_hu) = roi_stats(&hi_hu, n, ph.background.0,
                                      ph.background.1, ph.background.2);
    // sigma_i (mu_rel units) vs sigma of the low-energy image.
    let sigma_i = iod_bg_std / MGML_PER_I;
    let sigma_lo = lo_bg_std_hu / 1000.0;
    let sigma_hi = hi_bg_std_hu / 1000.0;
    let amp_measured = if sigma_lo > 1e-9 { sigma_i / sigma_lo } else { 0.0 };
    let amp_theory = if sigma_lo > 1e-9 {
        (1.0 + (sigma_hi / sigma_lo).powi(2)).sqrt() / dr
    } else { 0.0 };

    out.aux = [
        iod_lesion,          // 0 iodine in lesion ROI, mg/mL
        iod_bg,              // 1 iodine in background ROI, mg/mL
        iod_cnr,             // 2 iodine-map CNR
        amp_measured,        // 3 decomposition noise amplification
        amp_theory,          // 4 ... predicted from error propagation
        e_lo,                // 5 effective energy, low spectrum
        e_hi,                // 6 effective energy, high spectrum
        out.lesion_mean_hu,  // 7 VMI lesion HU
    ];
    out.extra1 = iodine;
    out.extra2 = water_hu;
    out.extra3 = lo_hu;
    out.extra_w = [n, n, n];
    // Main view selection.
    match inp.de_view {
        1 => out.recon_img = out.extra1.clone(),
        2 => out.recon_img = out.extra2.clone(),
        _ => {}
    }
    out
}


// ------------------------------------------------------------ 3D phantom
/// Axis-aligned ellipsoid for cone-beam / helical modes. (No rotation
/// in 3D — a documented simplification; the 2D phantoms rotate.)
#[derive(Clone, Copy)]
pub struct Ell3 {
    pub a: f64, pub b: f64, pub c: f64,
    pub x: f64, pub y: f64, pub z: f64,
    pub mu_rel: f64, pub mat: usize, pub base: f64,
}
const fn e3(a: f64, b: f64, c: f64, x: f64, y: f64, z: f64,
            mu_rel: f64, mat: usize) -> Ell3 {
    Ell3 { a, b, c, x, y, z, mu_rel, mat, base: 0.0 }
}
const fn e3b(a: f64, b: f64, c: f64, x: f64, y: f64, z: f64,
             mu_rel: f64, mat: usize, base: f64) -> Ell3 {
    Ell3 { a, b, c, x, y, z, mu_rel, mat, base }
}

/// Head-like 3D phantom with deliberate z structure: an iodine tumour
/// off the central plane, a matched sphere pair (z=0 and z=+0.35,
/// same material — their HU difference is pure Feldkamp artifact),
/// and two Defrise-style discs at z=+/-0.30.
pub const PHANTOM3: &[Ell3] = &[
    e3(0.760, 0.900, 0.620, 0.0, 0.0, 0.0, 0.98, MAT_SOFT),   // scalp
    e3(0.720, 0.860, 0.580, 0.0, 0.0, 0.0, 1.93, MAT_BONE),   // skull
    e3(0.675, 0.815, 0.530, 0.0, 0.0, 0.0, 1.03, MAT_SOFT),   // brain
    e3(0.560, 0.700, 0.440, 0.0, 0.0, 0.0, 1.015, MAT_SOFT),  // white matter
    e3(0.085, 0.240, 0.180, 0.145, 0.040, 0.0, 0.985, MAT_SOFT),
    e3(0.085, 0.240, 0.180, -0.145, 0.040, 0.0, 0.985, MAT_SOFT),
    e3b(0.090, 0.090, 0.090, 0.330, -0.260, 0.050, 1.105, MAT_IODINE, 1.03),
    e3(0.030, 0.030, 0.030, -0.360, 0.300, -0.100, 1.88, MAT_BONE),
    e3(0.070, 0.070, 0.070, -0.350, 0.350, 0.0, 1.35, MAT_SOFT),   // sphere z=0
    e3(0.070, 0.070, 0.070, -0.350, 0.350, 0.350, 1.35, MAT_SOFT), // sphere z=.35
    e3(0.400, 0.400, 0.025, 0.0, 0.0, 0.300, 1.45, MAT_BONE),  // Defrise disc
    e3(0.400, 0.400, 0.025, 0.0, 0.0, -0.300, 1.45, MAT_BONE), // Defrise disc
];

pub fn phantom3_mu(x: f64, y: f64, z: f64) -> f64 {
    phantom3_mu_ell(PHANTOM3, x, y, z)
}

fn phantom3_mu_ell(ells: &[Ell3], x: f64, y: f64, z: f64) -> f64 {
    let mut mu = 0.0;
    for e in ells {
        let u = (x - e.x) / e.a;
        let v = (y - e.y) / e.b;
        let w = (z - e.z) / e.c;
        if u * u + v * v + w * w <= 1.0 { mu = e.mu_rel; }
    }
    mu
}

/// Material path lengths along a 3D ray (painter's algorithm, as 2D).
fn ray_path3(o: (f64, f64, f64), d: (f64, f64, f64)) -> [f64; 7] {
    ray_path3_ell(PHANTOM3, o, d)
}

fn ray_path3_ell(ells: &[Ell3], o: (f64, f64, f64),
                 d: (f64, f64, f64)) -> [f64; 7] {
    let mut hits = [(0.0f64, 0.0f64, 0usize); 24];
    let mut n_hits = 0usize;
    let mut breaks = [0.0f64; 48];
    let mut n_breaks = 0usize;
    for (ei, e) in ells.iter().enumerate() {
        let px = (o.0 - e.x) / e.a;
        let py = (o.1 - e.y) / e.b;
        let pz = (o.2 - e.z) / e.c;
        let dx = d.0 / e.a;
        let dy = d.1 / e.b;
        let dz = d.2 / e.c;
        let a = dx * dx + dy * dy + dz * dz;
        let b = 2.0 * (px * dx + py * dy + pz * dz);
        let cc = px * px + py * py + pz * pz - 1.0;
        let disc = b * b - 4.0 * a * cc;
        if disc <= 0.0 { continue; }
        let sq = disc.sqrt();
        let (t1, t2) = ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a));
        if t2 > t1 && n_hits < hits.len() {
            hits[n_hits] = (t1, t2, ei);
            n_hits += 1;
            breaks[n_breaks] = t1;
            breaks[n_breaks + 1] = t2;
            n_breaks += 2;
        }
    }
    for i in 1..n_breaks {
        let v = breaks[i];
        let mut j = i;
        while j > 0 && breaks[j - 1] > v {
            breaks[j] = breaks[j - 1];
            j -= 1;
        }
        breaks[j] = v;
    }
    let mut path = [0.0; 7];
    for seg in 0..n_breaks.saturating_sub(1) {
        let (t1, t2) = (breaks[seg], breaks[seg + 1]);
        let len = t2 - t1;
        if len < 1e-12 { continue; }
        let tm = 0.5 * (t1 + t2);
        let mut top: Option<&Ell3> = None;
        for (h1, h2, ei) in &hits[..n_hits] {
            if tm >= *h1 && tm <= *h2 { top = Some(&ells[*ei]); }
        }
        if let Some(e) = top {
            if e.mu_rel != 0.0 {
                path[MAT_SOFT] += e.base * len * UNIT_CM;
                path[e.mat] += (e.mu_rel - e.base) * len * UNIT_CM;
            }
        }
    }
    path
}

// ------------------------------------------------------------ cone-beam
/// Circular cone-beam acquisition + Feldkamp (FDK) reconstruction.
/// Flat detector on the iso-centre plane (virtual detector), square
/// pixels, cone half-angle adjustable. FDK is exact only in the
/// central plane; off-plane HU drop / disc artifacts grow with cone
/// angle — that incompleteness is the lesson, and it is quantified
/// in aux/curve2. Motion/MAR/BHC/range do not apply in this mode.
fn cone_beam(inp: &Input) -> Output {
    let n = inp.grid.min(128);
    let nz = (n / 2).max(16);
    let views = inp.views.clamp(36, 360);
    let nu = inp.rays.clamp(64, 192);
    let d_src = crate::FAN_D;
    let u_max = 1.05;
    let du = 2.0 * u_max / nu as f64;
    let v_max = d_src * (inp.cone_deg * PI / 180.0).tan();
    let nv = ((2.0 * v_max / du).ceil() as usize).clamp(8, 128);
    let dv = du;
    let i0 = inp.i0();
    let mut rng = crate::Rng::new(inp.seed);
    let spec = spectrum_model(inp);

    // --- acquire: proj[view][row v][col u]
    let mut proj = vec![0.0; views * nv * nu];
    let mut p_max = 0.0f64;
    let mut min_t = 1.0f64;
    for view in 0..views {
        let beta = 2.0 * PI * view as f64 / views as f64;
        let (cb, sb) = (beta.cos(), beta.sin());
        let src = (d_src * cb, d_src * sb, 0.0);
        let e_u = (-sb, cb);
        for row in 0..nv {
            let v = -v_max + (row as f64 + 0.5) * dv;
            for col in 0..nu {
                let u = -u_max + (col as f64 + 0.5) * du;
                let pnt = (u * e_u.0, u * e_u.1, v);
                let dvec = (pnt.0 - src.0, pnt.1 - src.1, pnt.2 - src.2);
                let dl = (dvec.0 * dvec.0 + dvec.1 * dvec.1
                          + dvec.2 * dvec.2).sqrt();
                let d = (dvec.0 / dl, dvec.1 / dl, dvec.2 / dl);
                let path = ray_path3(src, d);
                let t = spec.transmission(&path);
                let counts = rng.poisson(i0 * t);
                let p = (-((counts.max(0.5)) / i0).ln()).min(14.0);
                proj[(view * nv + row) * nu + col] = p;
                if p > p_max { p_max = p; }
                if t < min_t { min_t = t; }
            }
        }
    }

    // --- FDK: cosine weight, ramp-filter rows, weighted back-projection
    let h = 2.0 / n as f64;
    let cutoff_eff = inp.cutoff * (du / h).min(1.0);
    let filt = if inp.filter == 0 { 2 } else { inp.filter };
    let mut vol = vec![0.0; n * n * nz]; // mu_rel, [z][y][x]
    let d_beta = 2.0 * PI / views as f64;
    let z_of = |k: usize| -0.5 + (k as f64 + 0.5) / nz as f64;
    for view in 0..views {
        let beta = 2.0 * PI * view as f64 / views as f64;
        let (cb, sb) = (beta.cos(), beta.sin());
        // filter this view's rows
        let mut q = vec![0.0; nv * nu];
        for row in 0..nv {
            let v = -v_max + (row as f64 + 0.5) * dv;
            let weighted: Vec<f64> = (0..nu).map(|col| {
                let u = -u_max + (col as f64 + 0.5) * du;
                let w = d_src / (d_src * d_src + u * u + v * v).sqrt();
                proj[(view * nv + row) * nu + col] * w
            }).collect();
            let f = filter_row(&weighted, du, filt, cutoff_eff);
            q[row * nu..(row + 1) * nu].copy_from_slice(&f);
        }
        // back-project
        for j in 0..n {
            let y = 1.0 - (j as f64 + 0.5) * h;
            for i in 0..n {
                let x = -1.0 + (i as f64 + 0.5) * h;
                let s = x * cb + y * sb;         // along source dir
                let denom = d_src - s;
                if denom <= 0.1 { continue; }
                let u = d_src * (-x * sb + y * cb) / denom;
                let pu = (u + u_max) / du - 0.5;
                if pu < -1.0 || pu > nu as f64 { continue; }
                let wgt = 0.5 * d_beta * (d_src / denom).powi(2);
                for k in 0..nz {
                    let v = d_src * z_of(k) / denom;
                    let pv = (v + v_max) / dv - 0.5;
                    if pv < -1.0 || pv > nv as f64 { continue; }
                    // bilinear interp in q
                    let iu = pu.floor();
                    let iv = pv.floor();
                    let fu = pu - iu;
                    let fv = pv - iv;
                    let mut acc = 0.0;
                    for (dj, wj) in [(0i32, 1.0 - fv), (1, fv)] {
                        let r = iv as i32 + dj;
                        if r < 0 || r >= nv as i32 { continue; }
                        for (di, wi) in [(0i32, 1.0 - fu), (1, fu)] {
                            let c = iu as i32 + di;
                            if c < 0 || c >= nu as i32 { continue; }
                            acc += wj * wi * q[r as usize * nu + c as usize];
                        }
                    }
                    vol[(k * n + j) * n + i] += wgt * acc;
                }
            }
        }
    }
    let scale = 1.0 / (UNIT_CM * MU_REF);
    // Water calibration for polychromatic data, as in 2D.
    let calib = if inp.mono {
        mu_water(inp.mono_kev) / MU_REF
    } else {
        let (energies, weights) = spectrum(inp.kvp);
        let l_ref = 12.0;
        let mut t = 0.0;
        for b in 0..9 {
            if weights[b] > 0.0 {
                t += weights[b] * (-mu_water(energies[b]) * l_ref).exp();
            }
        }
        (-t.ln()) / (MU_REF * l_ref)
    };
    for v in vol.iter_mut() { *v *= scale / calib; }

    // --- truth volume + per-slice RMSE
    let mut truth_vol = vec![0.0; n * n * nz]; // HU, 2x2 supersampled
    for k in 0..nz {
        for j in 0..n {
            for i in 0..n {
                let mut mu = 0.0;
                for sj in 0..2 {
                    let y = 1.0 - (j as f64 + (sj as f64 + 0.5) / 2.0) * h;
                    for si in 0..2 {
                        let x = -1.0 + (i as f64 + (si as f64 + 0.5) / 2.0) * h;
                        mu += phantom3_mu(x, y, z_of(k));
                    }
                }
                truth_vol[(k * n + j) * n + i] = 1000.0 * (mu / 4.0 - 1.0);
            }
        }
    }
    let slice_rmse = |k: usize| -> f64 {
        let mut sq = 0.0;
        let mut cnt = 0usize;
        for j in 0..n {
            let y = 1.0 - (j as f64 + 0.5) * h;
            for i in 0..n {
                let x = -1.0 + (i as f64 + 0.5) * h;
                if x * x + y * y > 0.92 * 0.92 { continue; }
                let idx = j * n + i;
                let rec = (1000.0 * (vol[k * n * n + idx] - 1.0)).clamp(-1000.0, 1500.0);
                let tru = truth_vol[k * n * n + idx].clamp(-1000.0, 1500.0);
                sq += (rec - tru) * (rec - tru);
                cnt += 1;
            }
        }
        (sq / cnt as f64).sqrt()
    };
    let k_centre = nz / 2;
    let k_sel = (((inp.slice_z + 0.5) * nz as f64) as usize).min(nz - 1);
    let k_disc = (((0.30 + 0.5) * nz as f64) as usize).min(nz - 1);
    let k_sphere_hi = (((0.35 + 0.5) * nz as f64) as usize).min(nz - 1);

    let axial_hu = |k: usize| -> Vec<f64> {
        vol[k * n * n..(k + 1) * n * n].iter()
            .map(|m| 1000.0 * (m - 1.0)).collect()
    };
    // Metrics on the centre slice (where FDK is exact).
    let ph = phantom(1);
    let mut inp_m = inp.clone();
    inp_m.grid = n;
    inp_m.views = views;
    inp_m.rays = nu;
    // Central-row sinogram for display.
    let sino: Vec<f64> = (0..views).flat_map(|view| {
        let row = nv / 2;
        proj[(view * nv + row) * nu..(view * nv + row + 1) * nu].to_vec()
    }).collect();
    let centre_mu: Vec<f64> = vol[k_centre * n * n..(k_centre + 1) * n * n].to_vec();
    let centre_truth: Vec<f64> =
        truth_vol[k_centre * n * n..(k_centre + 1) * n * n].to_vec();
    let mut out = build_output(&inp_m, &ph, centre_truth, centre_mu, sino,
                               Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;
    out.nz = nz;
    // Display slice follows slice_z.
    out.recon_img = axial_hu(k_sel);
    out.phantom_img = truth_vol[k_sel * n * n..(k_sel + 1) * n * n].to_vec();
    // Coronal (y=0) and sagittal (x=0), row 0 = top (z=+0.5).
    let mut coronal = vec![0.0; n * nz];
    let mut sagittal = vec![0.0; n * nz];
    for k in 0..nz {
        let row = nz - 1 - k;
        for i in 0..n {
            coronal[row * n + i] =
                1000.0 * (vol[(k * n + n / 2) * n + i] - 1.0);
            sagittal[row * n + i] =
                1000.0 * (vol[(k * n + i) * n + n / 2] - 1.0);
        }
    }
    out.extra1 = coronal;
    out.extra2 = sagittal;
    out.extra3 = axial_hu(k_centre);
    out.extra_w = [n, n, n];
    out.curve2 = (0..nz).map(|k| slice_rmse(k)).collect();
    let (disc_hu, _) = roi_stats(&axial_hu(k_disc), n, 0.25, 0.0, 0.10);
    let (sphere_lo, _) = roi_stats(&axial_hu(k_centre), n, -0.35, 0.35, 0.045);
    let (sphere_hi, _) = roi_stats(&axial_hu(k_sphere_hi), n, -0.35, 0.35, 0.045);
    let rmse_centre = slice_rmse(k_centre);
    let rmse_off = slice_rmse(k_sphere_hi);
    out.aux = [
        rmse_centre,                    // 0 centre-slice RMSE (HU)
        slice_rmse(k_sel),              // 1 displayed-slice RMSE
        disc_hu,                        // 2 disc HU at z=+0.30 (truth 450)
        sphere_lo,                      // 3 sphere HU at z=0 (truth 350)
        sphere_hi,                      // 4 sphere HU at z=+0.35 (truth 350)
        inp.cone_deg,                   // 5 cone half-angle
        nv as f64,                      // 6 detector rows
        rmse_off / rmse_centre.max(0.01), // 7 off-centre/centre RMSE
    ];
    out
}



// ------------------------------------------------------------ 4D cone-beam
/// Breathing thorax for mode 10: lung volume with a soft-tissue
/// tumour sphere (r = 0.09 units = 11.25 mm, +50 HU in -700 HU lung)
/// moving sinusoidally, mostly superior-inferior (z) with an
/// anterior-posterior (y) component at 0.35x amplitude, in phase.
/// Amplitude is peak displacement from mid-position, so the
/// peak-to-peak excursion is 2x the slider value.
pub const RESP_TUMOUR_R_MM: f64 = 11.25;
pub const RESP_AP_FRAC: f64 = 0.35;
/// Breathing cycles spanned by one gantry rotation: a slow ~2 min
/// rotation at a 4 s breathing period (respiratory-correlated
/// 4D-CBCT regime; clinical systems run 1-4 min). 29 cycles (not a
/// divisor-friendly number) keeps phase-vs-angle coverage
/// near-uniform inside every bin instead of aliasing into a few
/// angular clusters: at 13 cycles each bin is only ~13 angular
/// clusters and gated HU overshoots ~3x (measured).
const RESP_CYCLES: f64 = 29.0;
const TUMOUR_C: (f64, f64) = (0.40, -0.05); // base centre (x, y), z = 0

fn tumour_centre(amp_mm: f64, phase: f64) -> (f64, f64, f64) {
    let a = amp_mm / (UNIT_CM * 10.0); // mm -> units
    let s = (2.0 * PI * phase).sin();
    (TUMOUR_C.0, TUMOUR_C.1 + RESP_AP_FRAC * a * s, a * s)
}

fn thorax4d_ellipsoids(amp_mm: f64, phase: f64) -> Vec<Ell3> {
    let (tx, ty, tz) = tumour_centre(amp_mm, phase);
    vec![
        e3(0.880, 0.680, 0.500, 0.0, 0.0, 0.0, 0.92, MAT_FAT),   // body
        e3(0.840, 0.640, 0.480, 0.0, 0.0, 0.0, 1.00, MAT_SOFT),  // muscle
        e3(0.300, 0.440, 0.440, 0.380, -0.020, 0.0, 0.30, MAT_LUNG),
        e3(0.300, 0.440, 0.440, -0.380, -0.020, 0.0, 0.30, MAT_LUNG),
        e3(0.270, 0.340, 0.400, -0.020, 0.100, 0.0, 1.04, MAT_SOFT), // heart
        e3(0.120, 0.100, 0.480, 0.0, -0.460, 0.0, 1.90, MAT_BONE),  // spine
        e3(0.160, 0.050, 0.400, 0.0, 0.550, 0.0, 1.60, MAT_BONE),   // sternum
        e3(0.050, 0.140, 0.440, 0.720, 0.300, 0.0, 1.70, MAT_BONE), // ribs
        e3(0.050, 0.140, 0.440, -0.720, 0.300, 0.0, 1.70, MAT_BONE),
        e3(0.050, 0.140, 0.440, 0.720, -0.300, 0.0, 1.70, MAT_BONE),
        e3(0.050, 0.140, 0.440, -0.720, -0.300, 0.0, 1.70, MAT_BONE),
        e3(0.090, 0.090, 0.090, tx, ty, tz, 1.05, MAT_SOFT), // tumour
    ]
}

struct ConeGeom {
    n: usize, nz: usize, nu: usize, nv: usize,
    u_max: f64, v_max: f64, du: f64, dv: f64,
}

/// One FDK back-projection pass (same weights as cone_beam):
/// accumulate filtered projection q at angle beta into vol, with
/// angular step d_beta. roi = (i0,i1,j0,j1,k0,k1) restricts the
/// voxel ranges (used for non-selected phase bins, where only the
/// tumour ROI is needed for centroid/ITV metrics).
#[allow(clippy::too_many_arguments)]
fn fdk_accum(q: &[f64], beta: f64, d_beta: f64, vol: &mut [f64],
             g: &ConeGeom, roi: Option<(usize, usize, usize, usize, usize, usize)>) {
    let d_src = FAN_D;
    let (cb, sb) = (beta.cos(), beta.sin());
    let h = 2.0 / g.n as f64;
    let (i0, i1, j0, j1, k0, k1) = roi.unwrap_or((0, g.n, 0, g.n, 0, g.nz));
    for j in j0..j1 {
        let y = 1.0 - (j as f64 + 0.5) * h;
        for i in i0..i1 {
            let x = -1.0 + (i as f64 + 0.5) * h;
            let s = x * cb + y * sb;
            let denom = d_src - s;
            if denom <= 0.1 { continue; }
            // Outside the body (max extent 0.88) leave mu = 0
            // (air, -1000 HU): full-volume passes skip the corners.
            if roi.is_none() && x * x + y * y > 0.95 * 0.95 { continue; }
            let u = d_src * (-x * sb + y * cb) / denom;
            let pu = (u + g.u_max) / g.du - 0.5;
            if pu < -1.0 || pu > g.nu as f64 { continue; }
            let wgt = 0.5 * d_beta * (d_src / denom).powi(2);
            let iu = pu.floor();
            let fu = pu - iu;
            for k in k0..k1 {
                let z = -0.5 + (k as f64 + 0.5) / g.nz as f64;
                let v = d_src * z / denom;
                let pv = (v + g.v_max) / g.dv - 0.5;
                if pv < -1.0 || pv > g.nv as f64 { continue; }
                let iv = pv.floor();
                let fv = pv - iv;
                let mut acc = 0.0;
                for (dj, wj) in [(0i32, 1.0 - fv), (1, fv)] {
                    let r = iv as i32 + dj;
                    if r < 0 || r >= g.nv as i32 { continue; }
                    for (di, wi) in [(0i32, 1.0 - fu), (1, fu)] {
                        let c = iu as i32 + di;
                        if c < 0 || c >= g.nu as i32 { continue; }
                        acc += wj * wi * q[r as usize * g.nu + c as usize];
                    }
                }
                vol[(k * g.n + j) * g.n + i] += wgt * acc;
            }
        }
    }
}

/// 4D cone-beam + respiratory gating (mode 10). One slow rotation
/// spans RESP_CYCLES breathing cycles; each view's tumour position
/// is exact (analytic ellipsoids moved per view, as cone mode).
/// Views are sorted into respiratory phase bins and FDK is run per
/// bin: each bin gets ~views/bins projections, so gated images are
/// sharp but sparse-view streaky — the honest 4D-CBCT trade-off.
/// The ungated volume (all views) smears the tumour along its path.
/// Dose is counted once for the whole scan (total views across all
/// bins = one acquisition, as in retrospective 4D-CBCT sorting);
/// binning itself costs no extra dose, it costs views per image.
/// Main image: gated axial slice at slice_z; extras: ungated
/// coronal, gated coronal, ITV/MIP coronal (max over bins in the
/// tumour ROI on the ungated background). Curve2: measured vs true
/// tumour centroid z (mm) per bin. nt = views in the selected bin.
/// Motion/MAR/BHC/scatter/bowtie/range controls do not apply (as in
/// cone mode); breathing is this mode's own motion.
fn four_d_cone(inp: &Input) -> Output {
    let n = inp.grid.min(96);
    let nz = (n / 2).max(16);
    let views = inp.views.clamp(60, 360);
    let nu = inp.rays.clamp(64, 192);
    let bins = inp.resp_bins.clamp(4, 10);
    let amp = inp.resp_amp_mm;
    let sel = ((inp.resp_phase * bins as f64) as usize).min(bins - 1);
    let sel_phase = (sel as f64 + 0.5) / bins as f64;
    let d_src = FAN_D;
    let u_max = 1.05;
    let du = 2.0 * u_max / nu as f64;
    let v_max = d_src * (inp.cone_deg * PI / 180.0).tan();
    let nv = ((2.0 * v_max / du).ceil() as usize).clamp(8, 128);
    let geom = ConeGeom { n, nz, nu, nv, u_max, v_max, du, dv: du };
    let i0 = inp.i0();
    let mut rng = Rng::new(inp.seed);
    let spec = spectrum_model(inp);

    // Phase + bin per view. Views inside one bin arrive in short
    // clusters (one cluster per breath, gantry advancing
    // 360/RESP_CYCLES degrees between breaths), so uniform angular
    // weighting would overweight clusters ~3x and overshoot HU.
    // Each bin view instead carries its angular-gap (trapezoid)
    // weight (beta_next - beta_prev)/2 within the bin, as in the
    // cardiac subset FBP; weights sum to 2 pi per bin.
    let mut view_bin = vec![0usize; views];
    let mut counts = vec![0usize; bins];
    for view in 0..views {
        let phase = (RESP_CYCLES * view as f64 / views as f64).fract();
        let b = ((phase * bins as f64) as usize).min(bins - 1);
        view_bin[view] = b;
        counts[b] += 1;
    }
    let mut view_weight = vec![0.0; views];
    for b in 0..bins {
        let members: Vec<usize> = (0..views).filter(|&v| view_bin[v] == b).collect();
        let m = members.len();
        for (idx, &v) in members.iter().enumerate() {
            let prev = members[(idx + m - 1) % m] as f64;
            let next = members[(idx + 1) % m] as f64;
            let mut gap = next - prev;
            if gap <= 0.0 { gap += views as f64; }
            view_weight[v] = PI * gap / views as f64; // (d_next+d_prev)/2
        }
    }

    // Tumour ROI (index ranges) for centroid / volume metrics and
    // for the cheap non-selected-bin reconstructions. The box sits
    // inside the right lung, clear of heart (x <= 0.25) and ribs.
    let h = 2.0 / n as f64;
    let idx_range = |lo: f64, hi: f64, m: usize, z_axis: bool| {
        let mut a = m;
        let mut b = 0usize;
        for t in 0..m {
            let c = if z_axis {
                -0.5 + (t as f64 + 0.5) / m as f64
            } else {
                -1.0 + (t as f64 + 0.5) * h
            };
            // y runs top-down in image rows; handled by caller swap.
            if c >= lo && c <= hi { a = a.min(t); b = b.max(t + 1); }
        }
        if a >= b { (0, m) } else { (a, b) }
    };
    let (ri0, ri1) = idx_range(0.26, 0.54, n, false);
    // y in [-0.30, 0.20]: row j has y = 1-(j+0.5)h, so convert.
    let (rj1r, rj0r) = idx_range(-0.30, 0.20, n, false);
    let (rj0, rj1) = (n - rj0r, n - rj1r);
    let (rk0, rk1) = idx_range(-0.32, 0.32, nz, true);
    let roi = (ri0, ri1, rj0, rj1, rk0, rk1);

    let cutoff_eff = inp.cutoff * (du / h).min(1.0);
    let filt = if inp.filter == 0 { 2 } else { inp.filter };
    let mut vol_ungated = vec![0.0; n * n * nz];
    let mut vol_bins: Vec<Vec<f64>> =
        (0..bins).map(|_| vec![0.0; n * n * nz]).collect();
    let mut sino = vec![0.0; views * nu];
    let mut p_max = 0.0f64;
    let mut min_t = 1.0f64;
    for view in 0..views {
        let beta = 2.0 * PI * view as f64 / views as f64;
        let (cb, sb) = (beta.cos(), beta.sin());
        let src = (d_src * cb, d_src * sb, 0.0);
        let e_u = (-sb, cb);
        let phase = (RESP_CYCLES * view as f64 / views as f64).fract();
        let ells = thorax4d_ellipsoids(amp, phase);
        // Acquire this view (exact ray tracing, tumour moved).
        let mut proj = vec![0.0; nv * nu];
        for row in 0..nv {
            let v = -v_max + (row as f64 + 0.5) * du;
            for col in 0..nu {
                let u = -u_max + (col as f64 + 0.5) * du;
                let pnt = (u * e_u.0, u * e_u.1, v);
                let dvec = (pnt.0 - src.0, pnt.1 - src.1, pnt.2 - src.2);
                let dl = (dvec.0 * dvec.0 + dvec.1 * dvec.1
                          + dvec.2 * dvec.2).sqrt();
                let d = (dvec.0 / dl, dvec.1 / dl, dvec.2 / dl);
                let path = ray_path3_ell(&ells, src, d);
                let t = spec.transmission(&path);
                let counts_ph = rng.poisson(i0 * t);
                let p = (-((counts_ph.max(0.5)) / i0).ln()).min(14.0);
                proj[row * nu + col] = p;
                if p > p_max { p_max = p; }
                if t < min_t { min_t = t; }
            }
        }
        sino[view * nu..(view + 1) * nu]
            .copy_from_slice(&proj[(nv / 2) * nu..(nv / 2 + 1) * nu]);
        // Cosine-weight + ramp-filter rows once, back-project into
        // the ungated volume and this view's phase bin.
        let mut q = vec![0.0; nv * nu];
        for row in 0..nv {
            let v = -v_max + (row as f64 + 0.5) * du;
            let weighted: Vec<f64> = (0..nu).map(|col| {
                let u = -u_max + (col as f64 + 0.5) * du;
                let w = d_src / (d_src * d_src + u * u + v * v).sqrt();
                proj[row * nu + col] * w
            }).collect();
            let f = filter_row(&weighted, du, filt, cutoff_eff);
            q[row * nu..(row + 1) * nu].copy_from_slice(&f);
        }
        fdk_accum(&q, beta, 2.0 * PI / views as f64,
                  &mut vol_ungated, &geom, None);
        let b = view_bin[view];
        let d_beta_bin = view_weight[view];
        if b == sel {
            fdk_accum(&q, beta, d_beta_bin, &mut vol_bins[b], &geom, None);
        } else {
            fdk_accum(&q, beta, d_beta_bin, &mut vol_bins[b], &geom, Some(roi));
        }
    }
    // Scale to mu_rel + water calibration, as in cone mode.
    let calib = if inp.mono {
        mu_water(inp.mono_kev) / MU_REF
    } else {
        let (energies, weights) = spectrum(inp.kvp);
        let l_ref = 12.0;
        let mut t = 0.0;
        for b in 0..9 {
            if weights[b] > 0.0 {
                t += weights[b] * (-mu_water(energies[b]) * l_ref).exp();
            }
        }
        (-t.ln()) / (MU_REF * l_ref)
    };
    let scale = 1.0 / (UNIT_CM * MU_REF) / calib;
    for v in vol_ungated.iter_mut() { *v *= scale; }
    for vol in vol_bins.iter_mut() {
        for v in vol.iter_mut() { *v *= scale; }
    }
    let hu = |vol: &[f64], idx: usize| 1000.0 * (vol[idx] - 1.0);

    // --- tumour metrics in the ROI: centroid, peak, volumes.
    // Threshold midway between lung (-700) and tumour (+50).
    let thr = -325.0;
    let voxel_cm3 = (2.0 * UNIT_CM / n as f64).powi(2)
        * (UNIT_CM / nz as f64);
    let roi_stats3 = |vol: &[f64]| -> ((f64, f64, f64), f64, usize) {
        let (mut sw, mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0, 0.0);
        let mut above = 0usize;
        for k in rk0..rk1 {
            let z = -0.5 + (k as f64 + 0.5) / nz as f64;
            for j in rj0..rj1 {
                let y = 1.0 - (j as f64 + 0.5) * h;
                for i in ri0..ri1 {
                    let x = -1.0 + (i as f64 + 0.5) * h;
                    let v = hu(vol, (k * n + j) * n + i);
                    if v > thr {
                        above += 1;
                        let w = v - thr;
                        sw += w; sx += w * x; sy += w * y; sz += w * z;
                    }
                }
            }
        }
        let centroid = if sw > 0.0 {
            (sx / sw, sy / sw, sz / sw)
        } else { (TUMOUR_C.0, TUMOUR_C.1, 0.0) };
        // Peak = mean HU within 5 mm of the measured centroid
        // (top-voxel peaks catch sparse-view streak spikes).
        let (mut ps, mut pc) = (0.0, 0usize);
        for k in rk0..rk1 {
            let z = -0.5 + (k as f64 + 0.5) / nz as f64;
            for j in rj0..rj1 {
                let y = 1.0 - (j as f64 + 0.5) * h;
                for i in ri0..ri1 {
                    let x = -1.0 + (i as f64 + 0.5) * h;
                    let d2 = (x - centroid.0).powi(2)
                        + (y - centroid.1).powi(2)
                        + (z - centroid.2).powi(2);
                    if d2 <= 0.04 * 0.04 {
                        ps += hu(vol, (k * n + j) * n + i);
                        pc += 1;
                    }
                }
            }
        }
        let peak = if pc > 0 { ps / pc as f64 } else { 0.0 };
        (centroid, peak, above)
    };
    let mut centroids = Vec::with_capacity(bins);
    let mut bin_volumes = Vec::with_capacity(bins);
    let mut union = vec![false; n * n * nz];
    for vol in &vol_bins {
        let (c, _peak, above) = roi_stats3(vol);
        centroids.push(c);
        bin_volumes.push(above as f64 * voxel_cm3);
        for k in rk0..rk1 {
            for j in rj0..rj1 {
                for i in ri0..ri1 {
                    let idx = (k * n + j) * n + i;
                    if hu(vol, idx) > thr { union[idx] = true; }
                }
            }
        }
    }
    let itv_cm3 = union.iter().filter(|&&u| u).count() as f64 * voxel_cm3;
    let gtv_cm3 = bin_volumes.iter().sum::<f64>() / bins as f64;
    let (_cu, peak_ungated, _au) = roi_stats3(&vol_ungated);
    let (centroid_sel, peak_gated, _ag) = roi_stats3(&vol_bins[sel]);
    let truth_c = tumour_centre(amp, sel_phase);
    let mm = UNIT_CM * 10.0;
    let centroid_err_mm = ((centroid_sel.0 - truth_c.0).powi(2)
        + (centroid_sel.1 - truth_c.1).powi(2)
        + (centroid_sel.2 - truth_c.2).powi(2)).sqrt() * mm;
    let z_min = centroids.iter().map(|c| c.2).fold(f64::INFINITY, f64::min);
    let z_max = centroids.iter().map(|c| c.2).fold(f64::NEG_INFINITY, f64::max);
    let excursion_mm = (z_max - z_min) * mm;

    // --- display slices + truth at the selected bin centre phase
    let k_sel = (((inp.slice_z + 0.5) * nz as f64) as usize).min(nz - 1);
    let z_slice = -0.5 + (k_sel as f64 + 0.5) / nz as f64;
    let ells_truth = thorax4d_ellipsoids(amp, sel_phase);
    let mut truth_hu = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let mut mu = 0.0;
            for sj in 0..2 {
                let y = 1.0 - (j as f64 + (sj as f64 + 0.5) / 2.0) * h;
                for si in 0..2 {
                    let x = -1.0 + (i as f64 + (si as f64 + 0.5) / 2.0) * h;
                    mu += phantom3_mu_ell(&ells_truth, x, y, z_slice);
                }
            }
            truth_hu[j * n + i] = 1000.0 * (mu / 4.0 - 1.0);
        }
    }
    let slice_rmse = |vol: &[f64]| -> f64 {
        let mut sq = 0.0;
        let mut cnt = 0usize;
        for j in 0..n {
            let y = 1.0 - (j as f64 + 0.5) * h;
            for i in 0..n {
                let x = -1.0 + (i as f64 + 0.5) * h;
                if x * x + y * y > 0.92 * 0.92 { continue; }
                let rec = hu(vol, (k_sel * n + j) * n + i).clamp(-1000.0, 1500.0);
                let tru = truth_hu[j * n + i].clamp(-1000.0, 1500.0);
                sq += (rec - tru) * (rec - tru);
                cnt += 1;
            }
        }
        (sq / cnt as f64).sqrt()
    };
    let rmse_gated = slice_rmse(&vol_bins[sel]);
    let rmse_ungated = slice_rmse(&vol_ungated);

    let mut ph = phantom(2);
    ph.lesion = (TUMOUR_C.0, TUMOUR_C.1, 0.045);
    ph.background = (-0.380, -0.050, 0.080);
    ph.cup_in = (0.380, 0.250, 0.070);
    ph.cup_out = (-0.380, 0.250, 0.070);
    let mut inp_m = inp.clone();
    inp_m.grid = n;
    inp_m.views = views;
    inp_m.rays = nu;
    inp_m.bowtie = 0.0; // not modelled in cone acquisition (docs)
    let gated_mu: Vec<f64> =
        vol_bins[sel][k_sel * n * n..(k_sel + 1) * n * n].to_vec();
    let mut out = build_output(&inp_m, &ph, truth_hu, gated_mu, sino,
                               Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;
    out.nz = nz;
    out.nt = counts[sel]; // views in the selected phase bin
    // Coronal planes through the tumour base y (motion along z is
    // visible here); row 0 = top (z = +0.5).
    let j_tumour = (((1.0 - TUMOUR_C.1) / h - 0.5).round() as usize).min(n - 1);
    let coronal = |vol: &[f64]| -> Vec<f64> {
        let mut img = vec![0.0; n * nz];
        for k in 0..nz {
            let row = nz - 1 - k;
            for i in 0..n {
                img[row * n + i] = hu(vol, (k * n + j_tumour) * n + i);
            }
        }
        img
    };
    out.extra1 = coronal(&vol_ungated);
    out.extra2 = coronal(&vol_bins[sel]);
    // ITV/MIP coronal: max over phase bins inside the tumour ROI,
    // ungated background elsewhere (non-selected bins are only
    // reconstructed in the ROI — see fdk_accum call).
    let mut mip = out.extra1.clone();
    for k in rk0..rk1 {
        let row = nz - 1 - k;
        for i in ri0..ri1 {
            let mut best = f64::NEG_INFINITY;
            for vol in &vol_bins {
                best = best.max(hu(vol, (k * n + j_tumour) * n + i));
            }
            mip[row * n + i] = best;
        }
    }
    out.extra3 = mip;
    out.extra_w = [n, n, n];
    // Curve2: measured centroid z per bin, then truth z per bin (mm).
    let mut curve2: Vec<f64> = centroids.iter().map(|c| c.2 * mm).collect();
    for b in 0..bins {
        let ph_b = (b as f64 + 0.5) / bins as f64;
        curve2.push(tumour_centre(amp, ph_b).2 * mm);
    }
    out.curve2 = curve2;
    out.aux = [
        centroid_err_mm,                    // 0 gated centroid error, mm
        excursion_mm,                       // 1 measured z excursion, mm
        peak_ungated,                       // 2 ungated tumour peak HU
        peak_gated,                         // 3 gated tumour peak HU
        itv_cm3,                            // 4 ITV volume, cm^3
        gtv_cm3,                            // 5 single-phase GTV, cm^3 (mean bin)
        itv_cm3 / gtv_cm3.max(1e-9),        // 6 ITV / GTV ratio
        rmse_gated / rmse_ungated.max(0.01), // 7 gated/ungated slice RMSE
    ];
    out
}

// ------------------------------------------------------------ helical
/// Slice sensitivity profile: rect(collimation w) convolved with the
/// z-interpolation triangle (half-width pitch*w/2 for 180LI,
/// pitch*w for 360LI). Returns (z/w grid, SSP peak-normalised).
pub fn ssp_curve(pitch: f64, interp: usize) -> (Vec<f64>, Vec<f64>) {
    let half = if interp == 1 { pitch } else { pitch / 2.0 }; // in units of w
    let n = 121usize;
    let zmax = 3.0;
    let dz = 2.0 * zmax / (n - 1) as f64;
    let tri = |z: f64| (1.0 - z.abs() / half).max(0.0);
    let mut ssp = vec![0.0; n];
    for i in 0..n {
        let z = -zmax + i as f64 * dz;
        // convolution with rect width 1 (in w units), numeric
        let mut acc = 0.0;
        let m = 41;
        for k in 0..m {
            let u = -0.5 + k as f64 / (m - 1) as f64;
            acc += tri(z - u);
        }
        ssp[i] = acc / m as f64;
    }
    let peak = ssp.iter().cloned().fold(0.0f64, f64::max);
    for v in ssp.iter_mut() { *v /= peak.max(1e-12); }
    ((0..n).map(|i| -zmax + i as f64 * dz).collect(), ssp)
}

/// SSP full width at half maximum, in units of nominal slice width w.
pub fn ssp_fwhm(pitch: f64, interp: usize) -> f64 {
    let (z, ssp) = ssp_curve(pitch, interp);
    let mut left = z[0];
    let mut right = z[z.len() - 1];
    for i in 1..ssp.len() {
        if ssp[i - 1] < 0.5 && ssp[i] >= 0.5 {
            left = z[i - 1] + (0.5 - ssp[i - 1]) / (ssp[i] - ssp[i - 1])
                * (z[i] - z[i - 1]);
        }
        if ssp[i - 1] >= 0.5 && ssp[i] < 0.5 {
            right = z[i - 1] + (0.5 - ssp[i - 1]) / (ssp[i] - ssp[i - 1])
                * (z[i] - z[i - 1]);
        }
    }
    right - left
}

/// Helical (spiral) acquisition: fan-beam source rotates while the
/// table translates; each view is the phantom cross-section at the
/// source z (cone angle within the collimation neglected — thin-slice
/// approximation, documented). Reconstruction at slice_z by weighted
/// FBP with 180LI/360LI z-interpolation weights. Over-ranging dose
/// and SSP broadening are quantified. Windmill artifacts appear at
/// high pitch near z-varying structures (the discs).
fn helical(inp: &Input) -> Output {
    let n = inp.grid.min(160);
    let views_rot = inp.views.clamp(36, 360);
    let k_views = 2 * views_rot;
    let w = inp.slice_mm / (UNIT_CM * 10.0); // collimation, units
    let feed = inp.pitch * w;                // table feed per rotation
    let z0 = inp.slice_z;
    let spec = spectrum_model(inp);
    let i0 = inp.i0();
    let mut rng = crate::Rng::new(inp.seed);

    // Views beta in [-pi, 3pi]; source z crosses z0 at beta = pi.
    let beta_of = |k: usize| -PI + 4.0 * PI * k as f64 / k_views as f64;
    let z_of_beta = |beta: f64| z0 + (beta - PI) / (2.0 * PI) * feed;
    let d_beta = 4.0 * PI / k_views as f64;

    // --- acquire fan rows at each view's cross-section
    let gamma_max = (1.0 / crate::FAN_D).asin() * 1.03;
    let dg = 2.0 * gamma_max / inp.rays as f64;
    let mut sino = vec![0.0; k_views * inp.rays];
    let mut p_max = 0.0f64;
    let mut min_t = 1.0f64;
    for k in 0..k_views {
        let beta = beta_of(k);
        let z_src = z_of_beta(beta);
        // Cross-section ellipses of the 3D phantom at z_src.
        let mut ellipses: Vec<crate::Ellipse> = Vec::new();
        for e in PHANTOM3 {
            let dz = (z_src - e.z) / e.c;
            if dz.abs() < 1.0 {
                let f = (1.0 - dz * dz).sqrt();
                ellipses.push(crate::Ellipse {
                    a: e.a * f, b: e.b * f, x: e.x, y: e.y, phi: 0.0,
                    mu_rel: e.mu_rel, mat: e.mat, base: e.base,
                    rho_rel: e.mu_rel, epsilon: 0.0, // mode 9 only
                });
            }
        }
        let src = (crate::FAN_D * beta.cos(), crate::FAN_D * beta.sin());
        let d0 = (-beta.cos(), -beta.sin());
        for ray in 0..inp.rays {
            let g = -gamma_max + (ray as f64 + 0.5) * dg;
            let (cg, sg) = (g.cos(), g.sin());
            let d = (d0.0 * cg - d0.1 * sg, d0.0 * sg + d0.1 * cg);
            let (path, _) = crate::ray_path(&ellipses, src, d);
            let t = spec.transmission(&path);
            let bow = if inp.bowtie > 0.0 {
                let u = (g / gamma_max).clamp(-1.0, 1.0);
                1.0 - inp.bowtie * u * u
            } else { 1.0 };
            let counts = rng.poisson(i0 * bow * t);
            let p = (-((counts.max(0.5)) / (i0 * bow)).ln()).min(14.0);
            sino[k * inp.rays + ray] = p;
            if p > p_max { p_max = p; }
            if t < min_t { min_t = t; }
        }
    }

    // --- z-interpolation synthesis + fan FBP.
    // 180LI: each ray is interpolated between its measurement at
    // angle beta and the conjugate ray (beta+pi+2gamma, -gamma),
    // which was acquired half a rotation later at a different z.
    // 360LI: interpolate between the same ray one rotation apart.
    // View-weighting instead would apodise the angular coverage and
    // streak like a limited-angle scan (measured during development).
    let interp_sino = |beta: f64, gamma: f64| -> f64 {
        // Bilinear interpolation in the acquired (beta, gamma) grid.
        let fb = (beta + PI) / d_beta;
        let fg = (gamma + gamma_max) / dg - 0.5;
        let kb = fb.floor();
        let kg = fg.floor();
        let tb = fb - kb;
        let tg = fg - kg;
        let mut acc = 0.0;
        for (dk, wk) in [(0i32, 1.0 - tb), (1, tb)] {
            let k = kb as i32 + dk;
            if k < 0 || k >= k_views as i32 { continue; }
            for (dr, wr) in [(0i32, 1.0 - tg), (1, tg)] {
                let r = kg as i32 + dr;
                if r < 0 || r >= inp.rays as i32 { continue; }
                acc += wk * wr * sino[k as usize * inp.rays + r as usize];
            }
        }
        acc
    };
    let synth = |interp: usize| -> Vec<f64> {
        let mut out_sino = vec![0.0; views_rot * inp.rays];
        for vi in 0..views_rot {
            let beta = 2.0 * PI * vi as f64 / views_rot as f64;
            let z1 = z_of_beta(beta);
            for ray in 0..inp.rays {
                let gamma = -gamma_max + (ray as f64 + 0.5) * dg;
                let (beta2, gamma2) = if interp == 1 {
                    // 360LI: same ray, neighbouring rotation on the
                    // other side of z0.
                    if z1 < z0 { (beta + 2.0 * PI, gamma) }
                    else { (beta - 2.0 * PI, gamma) }
                } else {
                    // 180LI: conjugate ray.
                    (beta + PI + 2.0 * gamma, -gamma)
                };
                let z2 = z_of_beta(beta2);
                let wgt = if (z2 - z1).abs() > 1e-12 {
                    ((z2 - z0) / (z2 - z1)).clamp(0.0, 1.0)
                } else { 1.0 };
                let p1 = interp_sino(beta, gamma);
                let p2 = interp_sino(beta2, gamma2);
                out_sino[vi * inp.rays + ray] = wgt * p1 + (1.0 - wgt) * p2;
            }
        }
        out_sino
    };
    let recon_interp = |interp: usize| -> Vec<f64> {
        let sino_syn = synth(interp);
        let mut inp_f = inp.clone();
        inp_f.mode = 0;
        inp_f.geometry = 1;
        inp_f.method = 0;
        inp_f.views = views_rot;
        inp_f.grid = n;
        inp_f.range_deg = 360.0;
        inp_f.views_used = 0;
        let mut img = crate::recon::fbp(&inp_f, &sino_syn);
        // Water calibration, as in 2D.
        let calib = if inp.mono {
            mu_water(inp.mono_kev) / MU_REF
        } else {
            let (energies, ws) = spectrum(inp.kvp);
            let l_ref = 12.0;
            let mut t = 0.0;
            for b in 0..9 {
                if ws[b] > 0.0 {
                    t += ws[b] * (-mu_water(energies[b]) * l_ref).exp();
                }
            }
            (-t.ln()) / (MU_REF * l_ref)
        };
        for val in img.iter_mut() { *val /= calib; }
        img
    };
    let mu_main = recon_interp(inp.helical_interp);
    let mu_other = recon_interp(1 - inp.helical_interp);

    // Truth slice at z0 (2x2 supersampled).
    let h = 2.0 / n as f64;
    let mut truth = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let mut mu = 0.0;
            for sj in 0..2 {
                let y = 1.0 - (j as f64 + (sj as f64 + 0.5) / 2.0) * h;
                for si in 0..2 {
                    let x = -1.0 + (i as f64 + (si as f64 + 0.5) / 2.0) * h;
                    mu += phantom3_mu(x, y, z0);
                }
            }
            truth[j * n + i] = 1000.0 * (mu / 4.0 - 1.0);
        }
    }

    let ph = phantom(1);
    let mut inp_m = inp.clone();
    inp_m.grid = n;
    inp_m.views = k_views;
    let mut out = build_output(&inp_m, &ph, truth, mu_main, sino,
                               Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;
    // Over-ranging: extra rotations at both ends of a 12.5 cm scan
    // length (z -0.5..0.5) irradiate tissue outside the planned
    // volume. 180LI needs ~1/2 rotation extra, 360LI ~1.
    let scan_len = 1.0;
    let extra_rot = if inp.helical_interp == 1 { 1.0 } else { 0.5 };
    let dose_factor = (scan_len + extra_rot * feed) / scan_len;
    out.dose_mgy = inp.dose_mgy() * dose_factor;
    let quality = 100.0 * (-out.rmse_hu / 120.0).exp()
        * (0.55 + 0.45 * (out.cnr / 4.0).min(1.0));
    out.score = (quality - 12.0 * (1.0 + out.dose_mgy / 15.0).log10())
        .clamp(0.0, 100.0);
    let (_zgrid, ssp) = ssp_curve(inp.pitch, inp.helical_interp);
    out.curve2 = ssp;
    out.extra1 = mu_other.iter().map(|m| 1000.0 * (m - 1.0)).collect();
    out.extra_w = [n, 0, 0];
    let fwhm_w = ssp_fwhm(inp.pitch, inp.helical_interp);
    out.aux = [
        fwhm_w * inp.slice_mm, // 0 SSP FWHM, mm
        fwhm_w,                // 1 SSP FWHM / nominal slice width
        dose_factor,           // 2 over-ranging dose factor vs axial
        out.streak_hu,         // 3 windmill/streak index
        inp.pitch,             // 4 pitch
        inp.helical_interp as f64, // 5 interpolation (0=180LI, 1=360LI)
        out.rmse_hu,           // 6 slice RMSE
        k_views as f64,        // 7 total views acquired
    ];
    out
}


// ------------------------------------------------------------ perfusion
/// Dynamic perfusion CT: repeated low-dose frames of the head during
/// a contrast bolus. Arterial input function (gamma-variate), tissue
/// curves from CBF/CBV/MTT via residue-function convolution
/// (exponential residue, MTT = CBV/CBF), an ischemic territory with
/// penumbra + core and arrival delay, per-frame noise, then
/// Tikhonov-regularised deconvolution per pixel -> CBF/CBV/MTT maps.
/// Frame noise sigma follows the same 1/sqrt(dose) theory as the 2D
/// noise card; total dose is frames x per-frame dose.
fn perfusion(inp: &Input) -> Output {
    let n = inp.grid.min(128);
    let nt = 60usize;
    let dt = 1.0;
    let ph = phantom(1); // head anatomy
    let base_hu = rasterize(&ph, n);
    let h = 2.0 / n as f64;

    // Arterial input function, gamma-variate, peak 250 HU at 12.5 s.
    let aif: Vec<f64> = (0..nt).map(|k| {
        let t = k as f64 * dt;
        let x = t - 8.0;
        if x <= 0.0 { 0.0 } else {
            let shape = x.powi(3) * (-x / 1.5).exp();
            let peak = 4.5f64.powi(3) * (-3.0f64).exp();
            250.0 * shape / peak
        }
    }).collect();

    // Tissue types: (CBF mL/100g/min, CBV mL/100g, delay s)
    // 0 grey matter, 1 white matter, 2 penumbra, 3 core, 4 artery.
    let tissue = [
        (55.0, 4.5, 0.0),
        (25.0, 2.5, 0.0),
        (14.0, 3.4, 2.0),
        (7.0, 1.9, 3.0),
        (0.0, 0.0, 0.0),
    ];
    // Enhancement curve per tissue type: dHU(t) = F * (AIF * R)(t),
    // F = CBF/2000 per second (calibration: normal GM peaks ~20 HU).
    let curves: Vec<Vec<f64>> = tissue.iter().map(|&(cbf, cbv, delay)| {
        if cbf <= 0.0 { return aif.clone(); }
        let mtt = 60.0 * cbv / cbf;
        let f = cbf / 2000.0;
        (0..nt).map(|k| {
            let t = k as f64 * dt;
            let mut acc = 0.0;
            for m in 0..=k {
                let tau = m as f64 * dt;
                let rt = t - tau - delay;
                if rt >= 0.0 {
                    acc += aif[m] * (-rt / mtt).exp();
                }
            }
            f * acc * dt
        }).collect()
    }).collect();

    // Classify pixels; truth CBF/CBV maps.
    let mut region = vec![usize::MAX; n * n];
    let mut truth_cbf = vec![0.0; n * n];
    let mut truth_cbv = vec![0.0; n * n];
    for j in 0..n {
        let y = 1.0 - (j as f64 + 0.5) * h;
        for i in 0..n {
            let x = -1.0 + (i as f64 + 0.5) * h;
            let hu = base_hu[j * n + i];
            if !(-20.0..=80.0).contains(&hu) || x * x + y * y > 0.85 * 0.85 {
                continue;
            }
            let in_ellipse = |cx: f64, cy: f64, a: f64, b: f64| {
                ((x - cx) / a).powi(2) + ((y - cy) / b).powi(2) <= 1.0
            };
            let r = if in_ellipse(0.18, -0.48, 0.04, 0.04) {
                4 // artery
            } else if in_ellipse(-0.42, -0.05, 0.14, 0.20) {
                3 // core
            } else if in_ellipse(-0.35, -0.05, 0.28, 0.38) {
                2 // penumbra
            } else if hu > 22.0 {
                0 // grey matter
            } else {
                1 // white matter
            };
            region[j * n + i] = r;
            truth_cbf[j * n + i] = tissue[r].0;
            truth_cbv[j * n + i] = tissue[r].1;
        }
    }

    // Frame noise sigma from the 2D noise theory, reduced by the
    // spatial smoothing inherent in reconstruction (modelled by
    // blurring the noise field and rescaling).
    let det_pitch_mm = 2.0 * UNIT_CM * 10.0 / inp.rays as f64;
    let sigma_frame = 22000.0 * (2.2f64.exp() / inp.i0()).sqrt()
        / (det_pitch_mm * (inp.views as f64).sqrt()) * 0.30;
    let mut rng = crate::Rng::new(inp.seed);
    // Enhancement time series per pixel (brain only), with noise.
    let mut series = vec![0.0; n * n * nt];
    for k in 0..nt {
        // Correlated noise field for this frame.
        let white: Vec<f64> = (0..n * n).map(|_| rng.gaussian()).collect();
        let blurred = crate::recon::blur3(
            &crate::recon::blur3(&white, n), n);
        // blur3 twice reduces std by ~0.28; rescale to sigma_frame.
        let scale = sigma_frame / 0.28;
        for idx in 0..n * n {
            if region[idx] != usize::MAX {
                series[idx * nt + k] = curves[region[idx]][k]
                    + blurred[idx] * scale;
            }
        }
    }

    // Tikhonov deconvolution: (A^T A + lambda^2 I) r = A^T c,
    // A = AIF Toeplitz * dt. Cholesky factorised once.
    let mut ata = vec![vec![0.0; nt]; nt];
    for a in 0..nt {
        for b in 0..nt {
            let mut acc = 0.0;
            for k in 0..nt {
                let a1 = if k >= a { aif[k - a] } else { 0.0 };
                let a2 = if k >= b { aif[k - b] } else { 0.0 };
                acc += a1 * a2;
            }
            ata[a][b] = acc * dt * dt;
        }
    }
    let lambda = 0.5 * ata[0][0].sqrt();
    for a in 0..nt { ata[a][a] += lambda * lambda; }
    // Cholesky
    let mut chol = vec![vec![0.0; nt]; nt];
    for a in 0..nt {
        for b in 0..=a {
            let mut acc = ata[a][b];
            for m in 0..b { acc -= chol[a][m] * chol[b][m]; }
            chol[a][b] = if a == b {
                acc.max(1e-12).sqrt()
            } else {
                acc / chol[b][b]
            };
        }
    }
    let solve = |rhs: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0; nt];
        for a in 0..nt {
            let mut acc = rhs[a];
            for m in 0..a { acc -= chol[a][m] * y[m]; }
            y[a] = acc / chol[a][a];
        }
        let mut x = vec![0.0; nt];
        for a in (0..nt).rev() {
            let mut acc = y[a];
            for m in a + 1..nt { acc -= chol[m][a] * x[m]; }
            x[a] = acc / chol[a][a];
        }
        x
    };

    // Spatial smoothing of the enhancement series (clinical CTP
    // regularises heavily; per-pixel deconvolution is ill-posed).
    {
        let mut smoothed = vec![0.0; n * n * nt];
        for k in 0..nt {
            let frame_k: Vec<f64> = (0..n * n)
                .map(|idx| series[idx * nt + k]).collect();
            let blurred = crate::recon::blur3(
                &crate::recon::blur3(&frame_k, n), n);
            for idx in 0..n * n {
                smoothed[idx * nt + k] = blurred[idx];
            }
        }
        series = smoothed;
    }
    let mut cbf_map = vec![0.0; n * n];
    let mut cbv_map = vec![0.0; n * n];
    let mut mtt_map = vec![0.0; n * n];
    for idx in 0..n * n {
        if region[idx] == usize::MAX || region[idx] == 4 { continue; }
        // Temporal smoothing (3-tap) before deconvolution, as in
        // clinical CTP post-processing.
        let c_raw = &series[idx * nt..(idx + 1) * nt];
        let mut c = vec![0.0; nt];
        for k in 0..nt {
            let a = c_raw[k.saturating_sub(1)];
            let b = c_raw[k];
            let d = c_raw[(k + 1).min(nt - 1)];
            c[k] = 0.25 * a + 0.5 * b + 0.25 * d;
        }
        // rhs = A^T c
        let mut rhs = vec![0.0; nt];
        for a in 0..nt {
            let mut acc = 0.0;
            for k in a..nt { acc += aif[k - a] * c[k]; }
            rhs[a] = acc * dt;
        }
        let r = solve(&rhs);
        // Smooth the residue estimate before taking its max: the raw
        // max of a noisy deconvolution is strongly upward-biased.
        let mut r_s = r.clone();
        for _ in 0..2 {
            let prev = r_s.clone();
            for k in 0..nt {
                let a = prev[k.saturating_sub(1)];
                let b = prev[k];
                let d = prev[(k + 1).min(nt - 1)];
                r_s[k] = 0.25 * a + 0.5 * b + 0.25 * d;
            }
        }
        let r_max = r_s.iter().cloned().fold(0.0f64, f64::max);
        let r_area: f64 = r.iter().map(|v| v.max(0.0)).sum::<f64>() * dt;
        let cbf = (2000.0 * r_max).clamp(0.0, 150.0);
        let cbv = (2000.0 / 60.0 * r_area).clamp(0.0, 15.0);
        cbf_map[idx] = cbf;
        cbv_map[idx] = cbv;
        mtt_map[idx] = if cbf > 1.0 {
            (60.0 * cbv / cbf).clamp(0.0, 30.0)
        } else { 0.0 };
    }
    // Light spatial smoothing of the parameter maps.
    let cbf_map = crate::recon::blur3(&cbf_map, n);
    let cbv_map = crate::recon::blur3(&cbv_map, n);
    let mtt_map = crate::recon::blur3(&mtt_map, n);

    // Frame image at perf_time.
    let k_frame = (inp.perf_time.round() as usize).min(nt - 1);
    let mut frame = base_hu.clone();
    for idx in 0..n * n {
        if region[idx] != usize::MAX {
            frame[idx] += series[idx * nt + k_frame];
        }
    }

    // ROI metrics: normal mirror vs ischemic territory.
    let (cbf_norm, cbf_norm_std) = roi_stats(&cbf_map, n, 0.38, 0.25, 0.09);
    let (cbf_isch, _) = roi_stats(&cbf_map, n, -0.35, -0.05, 0.10);
    let (cbv_norm, _) = roi_stats(&cbv_map, n, 0.38, 0.25, 0.09);
    let (cbv_isch, _) = roi_stats(&cbv_map, n, -0.35, -0.05, 0.10);
    let (mtt_norm, _) = roi_stats(&mtt_map, n, 0.38, 0.25, 0.09);
    let (mtt_isch, _) = roi_stats(&mtt_map, n, -0.35, -0.05, 0.10);
    // CBF RMSE over brain mask.
    let mut sq = 0.0;
    let mut cnt = 0usize;
    for idx in 0..n * n {
        if region[idx] != usize::MAX && region[idx] != 4 {
            sq += (cbf_map[idx] - truth_cbf[idx]).powi(2);
            cnt += 1;
        }
    }
    let cbf_rmse = (sq / cnt.max(1) as f64).sqrt();

    let mut inp_m = inp.clone();
    inp_m.grid = n;
    let mut out = build_output(&inp_m, &ph, truth_cbf.clone(),
                               cbf_map.iter().map(|v| 1.0 + v / 1000.0).collect(),
                               Vec::new(), Vec::new(), 0.0, 0);
    // Override with perfusion semantics.
    out.phantom_img = truth_cbf;
    out.recon_img = match inp.perf_view {
        1 => cbv_map.clone(),
        2 => mtt_map.clone(),
        3 => frame.clone(),
        _ => cbf_map.clone(),
    };
    out.extra1 = frame;
    out.extra2 = cbv_map;
    out.extra3 = mtt_map;
    out.extra_w = [n, n, n];
    out.nt = nt;
    let mut curve2 = Vec::with_capacity(3 * nt);
    curve2.extend_from_slice(&aif);
    curve2.extend_from_slice(&curves[0]); // grey matter TAC
    curve2.extend_from_slice(&curves[2]); // penumbra TAC
    out.curve2 = curve2;
    out.rmse_hu = cbf_rmse;
    out.noise_hu = sigma_frame;
    out.cnr = if cbf_norm_std > 0.01 {
        (cbf_norm - cbf_isch).abs() / cbf_norm_std
    } else { 0.0 };
    out.lesion_mean_hu = cbf_isch;
    out.background_mean_hu = cbf_norm;
    // Toy dose: each frame is a quarter-dose rotation (low-mA cine),
    // so total = nt/4 single-rotation doses at the same flux.
    out.dose_mgy = nt as f64 * 0.25 * inp.dose_mgy();
    let ratio = cbf_isch / cbf_norm.max(0.01);
    out.score = (100.0 * (-(ratio - 0.3).abs() / 0.25).exp()
        - 12.0 * (1.0 + out.dose_mgy / 60.0).log10()).clamp(0.0, 100.0);
    out.aux = [
        cbf_norm,   // 0 CBF normal ROI
        cbf_isch,   // 1 CBF ischemic ROI
        cbv_norm,   // 2 CBV normal ROI
        cbv_isch,   // 3 CBV ischemic ROI
        mtt_norm,   // 4 MTT normal ROI, s
        mtt_isch,   // 5 MTT ischemic ROI, s
        sigma_frame,// 6 per-frame noise sigma, HU
        ratio,      // 7 CBF ratio ischemic/normal
    ];
    out
}



// ------------------------------------------------------- photon-counting
/// Fine spectrum for photon-counting: photon fluence (not energy
/// fluence — a PCD counts photons, an EID weights by energy, which
/// is the whole point). Kramers photon fluence ~ (kVp - E) with the
/// same aluminium filtration as spectrum(). 2 keV steps so the
/// gadolinium K-edge at 50.2 keV is resolved.
fn fine_spectrum(kvp: f64) -> Vec<(f64, f64)> {
    let mut v = Vec::new();
    let mut sum = 0.0;
    let mut e = 30.0;
    while e <= kvp {
        let filt = 1.0 - (-(e / 48.0).powi(3)).exp();
        let w = (kvp - e).max(0.0) * filt;
        v.push((e, w));
        sum += w;
        e += 2.0;
    }
    if sum > 0.0 {
        for p in v.iter_mut() { p.1 /= sum; }
    }
    v
}

/// Energy-bin edges by bin count. The first threshold above the
/// 25 keV electronic-noise floor is placed at the gadolinium K-edge
/// (50.2 keV) so bin 0 / bin 1 straddle the edge — K-edge imaging.
fn pcd_edges(bins: usize) -> Vec<f64> {
    match bins {
        2 => vec![25.0, GD_K_EDGE_KEV, 200.0],
        3 => vec![25.0, GD_K_EDGE_KEV, 70.0, 200.0],
        _ => vec![25.0, GD_K_EDGE_KEV, 65.0, 80.0, 200.0],
    }
}

/// Photon-counting detector CT: energy-resolving bins over the
/// polychromatic spectrum, per-bin Poisson counts, image-domain
/// three-material (water / iodine / gadolinium) decomposition by
/// least squares, plus a CNR-optimally-weighted bin combination
/// compared against an energy-integrating detector (EID) at matched
/// incident photon fluence (same I0, same dose). Charge sharing
/// (counts recorded one bin low) and pulse pileup (count-rate loss
/// growing with transmitted flux) are phenomenological toggles,
/// deliberately NOT corrected in reconstruction, so their
/// quantification bias is visible. Basis calibrated on the spectrum
/// transmitted through 12 cm water, as in dual-energy (D15).
fn photon_counting(inp: &Input) -> Output {
    let ph = phantom(inp.phantom);
    let n = inp.grid;
    let truth_hu = rasterize(&ph, n);
    let edges = pcd_edges(inp.pcd_bins);
    let nb = edges.len() - 1;
    let fine = fine_spectrum(inp.kvp);
    let i0 = inp.i0();
    let mut rng = Rng::new(inp.seed);

    // Bin incident fractions and decomposition basis.
    // basis[b][m], m = water/iodine/gadolinium components (mu_rel at
    // 65 keV), calibrated so a water pixel reads mu_b = 1 in every bin.
    let mats = [MAT_SOFT, MAT_IODINE, MAT_GADOLINIUM];
    let mut bin_frac = vec![0.0; nb];
    let mut basis = vec![[0.0; 3]; nb];
    let mut calib = vec![1.0; nb];
    for b in 0..nb {
        let mut raw = [0.0; 3];
        let mut den = 0.0;
        for &(e, w) in &fine {
            if e < edges[b] || e >= edges[b + 1] { continue; }
            bin_frac[b] += w;
            let tw = w * (-mu_water(e) * 12.0).exp();
            den += tw;
            for (m, &mat) in mats.iter().enumerate() {
                raw[m] += tw * material_ratio(mat, e);
            }
        }
        if den > 0.0 {
            calib[b] = raw[0] / den;
            for m in 0..3 {
                basis[b][m] = raw[m] / den / calib[b];
            }
        }
    }

    // --- acquire per-bin counts
    let mut sino_bins: Vec<Vec<f64>> = vec![vec![0.0; inp.views * inp.rays]; nb];
    let mut sino_total = vec![0.0; inp.views * inp.rays];
    let mut p_max = 0.0f64;
    let mut min_t = 1.0f64;
    for view in 0..inp.views {
        let vg = view_geometry(inp, view);
        let (mdx, mdy, mrot) = crate::motion_at(inp, view);
        let moved: Vec<Ellipse> = if mdx == 0.0 && mdy == 0.0 && mrot == 0.0 {
            ph.ellipses.to_vec()
        } else {
            let (c, s) = (mrot.cos(), mrot.sin());
            ph.ellipses.iter().map(|e| Ellipse {
                x: e.x * c - e.y * s + mdx,
                y: e.x * s + e.y * c + mdy,
                phi: e.phi + mrot,
                ..*e
            }).collect()
        };
        for ray in 0..inp.rays {
            let (path, _) = ray_path(&moved, vg.origins[ray], vg.dirs[ray]);
            // Expected counts per bin.
            let mut lambda = vec![0.0; nb];
            let mut t_photon = 0.0;
            for &(e, w) in &fine {
                let mut p = 0.0;
                for mat in 0..7 {
                    if path[mat] != 0.0 {
                        p += MU_REF * material_ratio(mat, e) * path[mat];
                    }
                }
                let t = (-p).exp();
                t_photon += w * t;
                for b in 0..nb {
                    if e >= edges[b] && e < edges[b + 1] {
                        lambda[b] += i0 * w * t;
                        break;
                    }
                }
            }
            // Pulse pileup: paralysable-ish count loss, rate
            // proportional to transmitted photon flux. Spectral
            // distortion (two photons counted as one high-energy
            // event) is not modelled — documented simplification.
            if inp.pileup > 0.0 {
                let loss = 1.0 / (1.0 + inp.pileup * t_photon);
                for l in lambda.iter_mut() { *l *= loss; }
            }
            // Charge sharing: fraction cs of each bin's events is
            // recorded one bin lower (split charge cloud).
            if inp.charge_sharing > 0.0 {
                let cs = inp.charge_sharing;
                let orig = lambda.clone();
                for b in 0..nb {
                    lambda[b] = (1.0 - cs) * orig[b]
                        + if b + 1 < nb { cs * orig[b + 1] } else { 0.0 };
                }
                // Events shared below the lowest threshold are lost
                // (electronic-noise floor) — as in real PCDs.
            }
            let idx = view * inp.rays + ray;
            let mut total_counts = 0.0;
            for b in 0..nb {
                let counts = rng.poisson(lambda[b]);
                total_counts += counts;
                let denom = (i0 * bin_frac[b]).max(1e-9);
                sino_bins[b][idx] =
                    (-((counts.max(0.5)) / denom).ln()).min(14.0);
            }
            let t_tot = total_counts / i0;
            sino_total[idx] = (-(t_tot.max(0.5 / i0)).ln()).min(14.0);
            if sino_total[idx] > p_max { p_max = sino_total[idx]; }
            if t_photon < min_t { min_t = t_photon; }
        }
    }

    // --- reconstruct each bin (FBP), water-calibrate per bin
    let mut bin_inp = inp.clone();
    bin_inp.mode = 0;
    bin_inp.method = 0;
    bin_inp.views_used = 0;
    let mut bin_mu: Vec<Vec<f64>> = Vec::new();
    for b in 0..nb {
        let mut img = crate::recon::fbp(&bin_inp, &sino_bins[b]);
        for v in img.iter_mut() { *v /= calib[b]; }
        bin_mu.push(img);
    }

    // --- three-material decomposition (least squares, pinv of basis)
    // Normal equations M^T M (3x3), invert by adjugate.
    let mut mtm = [[0.0; 3]; 3];
    for b in 0..nb {
        for i in 0..3 {
            for j in 0..3 {
                mtm[i][j] += basis[b][i] * basis[b][j];
            }
        }
    }
    let inv3 = |m: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let d = if det.abs() < 1e-18 { 1e-18 } else { det };
        [
            [(m[1][1] * m[2][2] - m[1][2] * m[2][1]) / d,
             (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / d,
             (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / d],
            [(m[1][2] * m[2][0] - m[1][0] * m[2][2]) / d,
             (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / d,
             (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / d],
            [(m[1][0] * m[2][1] - m[1][1] * m[2][0]) / d,
             (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / d,
             (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / d],
        ]
    };
    let mtm_inv = inv3(mtm);
    // pinv[m][b] = sum_k mtm_inv[m][k] * basis[b][k]
    let mut pinv = vec![vec![0.0; nb]; 3];
    for m in 0..3 {
        for b in 0..nb {
            pinv[m][b] = (0..3).map(|k| mtm_inv[m][k] * basis[b][k]).sum();
        }
    }
    let mut iodine = vec![0.0; n * n];   // mg/mL
    let mut gadolinium = vec![0.0; n * n]; // mg/mL
    for k in 0..n * n {
        let mut comp = [0.0; 3];
        for m in 0..3 {
            comp[m] = (0..nb).map(|b| pinv[m][b] * bin_mu[b][k]).sum();
        }
        iodine[k] = MGML_PER_I * comp[1];
        gadolinium[k] = MGML_PER_I * comp[2];
    }

    // --- CNR-optimal bin weighting vs energy-integrating detector.
    // Contrast of iodine vs water per bin from the basis; noise per
    // bin measured in the background ROI. Optimal (matched-filter)
    // weights w_b ~ contrast_b / sigma_b^2.
    let mut weights = vec![0.0; nb];
    for b in 0..nb {
        let hu: Vec<f64> = bin_mu[b].iter().map(|m| 1000.0 * (m - 1.0)).collect();
        let (_, sd) = roi_stats(&hu, n, ph.background.0, ph.background.1,
                                ph.background.2);
        // Lesion = water base + iodine component, so its contrast
        // against water in bin b is proportional to basis[b][1]
        // (not basis[b][1]-1).
        let contrast = basis[b][1];
        weights[b] = contrast / (sd * sd).max(1.0);
    }
    let wsum: f64 = weights.iter().sum();
    if wsum.abs() > 1e-12 {
        for w in weights.iter_mut() { *w /= wsum; }
    }
    // Rescale so the iodine component reads on the 65 keV mu_rel
    // scale (combined water = 1, iodine component gain = 1).
    let gain: f64 = (0..nb).map(|b| weights[b] * basis[b][1]).sum();
    let mut combined_mu = vec![0.0; n * n];
    for b in 0..nb {
        for k in 0..n * n {
            combined_mu[k] += weights[b] * bin_mu[b][k];
        }
    }
    if gain.abs() > 1e-9 {
        for v in combined_mu.iter_mut() {
            *v = 1.0 + (*v - 1.0) / gain;
        }
    }
    let cnr_of = |img_hu: &[f64]| -> f64 {
        let (lm, _) = roi_stats(img_hu, n, ph.lesion.0, ph.lesion.1, ph.lesion.2);
        let (bm, bs) = roi_stats(img_hu, n, ph.background.0, ph.background.1,
                                 ph.background.2);
        if bs > 0.01 { (lm - bm).abs() / bs } else { 0.0 }
    };
    let combined_hu: Vec<f64> = combined_mu.iter()
        .map(|m| 1000.0 * (m - 1.0)).collect();
    let cnr_combined = cnr_of(&combined_hu);

    // EID reference at matched I0/dose: the standard pipeline.
    let mut eid_inp = inp.clone();
    eid_inp.mode = 0;
    eid_inp.method = 0;
    eid_inp.views_used = 0;
    let (mu_eid, _, _, _, _, _, _, _) =
        pipeline_mu(&eid_inp, acquire(&eid_inp, &ph), None);
    let eid_hu: Vec<f64> = mu_eid.iter().map(|m| 1000.0 * (m - 1.0)).collect();
    let cnr_eid = cnr_of(&eid_hu);

    // --- metrics / output (main view = optimally weighted image)
    let mut out = build_output(inp, &ph, truth_hu, combined_mu, sino_total,
                               Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;
    let (iod_lesion, _) = roi_stats(&iodine, n, ph.lesion.0, ph.lesion.1,
                                    ph.lesion.2);
    // Gadolinium insert is mirrored across x in the spectral phantom.
    let (gd_insert, _) = roi_stats(&gadolinium, n, -ph.lesion.0, ph.lesion.1,
                                   ph.lesion.2);
    let (gd_at_iodine, _) = roi_stats(&gadolinium, n, ph.lesion.0, ph.lesion.1,
                                      ph.lesion.2);
    let (iod_at_gd, _) = roi_stats(&iodine, n, -ph.lesion.0, ph.lesion.1,
                                   ph.lesion.2);
    let cnr_map = |img: &[f64], cx: f64, cy: f64| -> f64 {
        let (lm, _) = roi_stats(img, n, cx, cy, ph.lesion.2);
        let (bm, bs) = roi_stats(img, n, ph.background.0, ph.background.1,
                                 ph.background.2);
        if bs > 0.01 { (lm - bm).abs() / bs } else { 0.0 }
    };
    out.aux = [
        iod_lesion,                       // 0 iodine insert, mg/mL
        gd_insert,                        // 1 gadolinium insert, mg/mL
        cnr_combined,                     // 2 optimally-weighted CNR
        cnr_eid,                          // 3 EID CNR at matched dose
        cnr_map(&iodine, ph.lesion.0, ph.lesion.1),      // 4 iodine-map CNR
        cnr_map(&gadolinium, -ph.lesion.0, ph.lesion.1), // 5 Gd-map CNR
        gd_at_iodine,                     // 6 Gd cross-talk at iodine insert
        iod_at_gd,                        // 7 iodine cross-talk at Gd insert
    ];
    out.extra1 = iodine;
    out.extra2 = gadolinium;
    out.extra3 = eid_hu;
    out.extra_w = [n, n, n];
    // curve2: bin edges then incident fractions then optimal weights.
    let mut curve2 = edges.clone();
    curve2.extend_from_slice(&bin_frac);
    curve2.extend_from_slice(&weights);
    out.curve2 = curve2;
    match inp.de_view {
        1 => out.recon_img = out.extra1.clone(),
        2 => out.recon_img = out.extra2.clone(),
        _ => {}
    }
    out
}

// ------------------------------------------------------------ cardiac
/// Contraction curve: 0 in diastasis (quiet), 1 at peak systole.
/// Systole lasts ~0.3 s regardless of heart rate, so at high rates
/// the quiet diastolic window shrinks — the clinical problem.
fn contraction(phase: f64, heart_rate: f64) -> f64 {
    let rr = 60.0 / heart_rate; // s
    let centre = 0.30 / rr;     // peak systole phase
    let width = 0.11 / rr;
    let mut d = (phase - centre).abs();
    d = d.min(1.0 - d);
    (-(d / width).powi(2)).exp()
}

fn ecg_wave(phase: f64) -> f64 {
    let g = |c: f64, w: f64| {
        let mut d = (phase - c).abs();
        d = d.min(1.0 - d);
        (-(d / w).powi(2)).exp()
    };
    g(0.0, 0.012) + 0.18 * g(0.16, 0.03) + 0.32 * g(0.38, 0.05)
        - 0.12 * g(0.965, 0.01)
}

/// Coronary vessel centre at a cardiac phase: displaced by systole.
fn vessel_centre(phase: f64, heart_rate: f64) -> (f64, f64) {
    let c = contraction(phase, heart_rate);
    // ~7 mm systolic excursion (0.056 units), diagonal direction.
    (0.300 + 0.040 * c, 0.270 - 0.040 * c)
}

/// Dynamic cardiac phantom at one phase: thorax outline, contracting
/// LV chamber (contrast), coronary vessel with calcified plaque.
fn cardiac_ellipses(phase: f64, heart_rate: f64) -> Vec<Ellipse> {
    let c = contraction(phase, heart_rate);
    let (vx, vy) = vessel_centre(phase, heart_rate);
    let chamber = 1.0 - 0.28 * c; // LV radius scale in systole
    let mk = |a: f64, b: f64, x: f64, y: f64, mu: f64, mat: usize, base: f64| {
        Ellipse { a, b, x, y, phi: 0.0, mu_rel: mu, mat, base,
                  rho_rel: mu, epsilon: 0.0 } // mode 9 only
    };
    vec![
        mk(0.940, 0.700, 0.0, 0.0, 0.92, crate::MAT_FAT, 0.0),
        mk(0.900, 0.660, 0.0, 0.0, 1.00, MAT_SOFT, 0.0),
        mk(0.330, 0.420, 0.430, 0.020, 0.30, crate::MAT_LUNG, 0.0),
        mk(0.330, 0.420, -0.430, 0.020, 0.30, crate::MAT_LUNG, 0.0),
        // myocardium (wall thickens as chamber shrinks: outer fixed)
        mk(0.300, 0.270, -0.080, 0.130, 1.045, MAT_SOFT, 0.0),
        // LV chamber with contrast
        mk(0.115 * chamber, 0.115 * chamber, -0.130, 0.170, 1.425,
           MAT_IODINE, 1.00),
        mk(0.110, 0.110, 0.0, -0.430, 2.10, MAT_BONE, 0.0), // spine
        // coronary vessel lumen (contrast) + calcified plaque
        mk(0.048, 0.048, vx, vy, 1.50, MAT_IODINE, 1.00),
        mk(0.028, 0.028, vx + 0.018, vy + 0.010, 2.40, MAT_BONE, 0.0),
    ]
}

/// Agatston-like calcium score in an ROI: area of pixels > 130 HU
/// (mm^2) times density weight from peak HU (1: 130-199, 2: 200-299,
/// 3: 300-399, 4: >=400), as in clinical calcium scoring.
fn agatston(img_hu: &[f64], n: usize, cx: f64, cy: f64, r: f64) -> (f64, f64) {
    let h = 2.0 / n as f64;
    let pixel_mm = 2.0 * UNIT_CM * 10.0 / n as f64;
    let mut count = 0usize;
    let mut peak = f64::NEG_INFINITY;
    for j in 0..n {
        let y = 1.0 - (j as f64 + 0.5) * h;
        for i in 0..n {
            let x = -1.0 + (i as f64 + 0.5) * h;
            if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r {
                let hu = img_hu[j * n + i];
                if hu > peak { peak = hu; }
                if hu > 130.0 { count += 1; }
            }
        }
    }
    let weight = if peak >= 400.0 { 4.0 }
        else if peak >= 300.0 { 3.0 }
        else if peak >= 200.0 { 2.0 }
        else if peak >= 130.0 { 1.0 }
        else { 0.0 };
    (count as f64 * pixel_mm * pixel_mm * weight, peak)
}

/// Parallel-beam FBP from an arbitrary subset of views (retrospective
/// gating selects views scattered over many heartbeats). Angles are
/// mapped mod pi (conjugate rows flipped), angular weights from
/// sorted-angle gaps (trapezoid rule on the circle), so the angular
/// integral is exact for uniform coverage and degrades honestly
/// when coverage clusters.
fn subset_fbp(inp: &Input, views_data: &[(f64, Vec<f64>)]) -> Vec<f64> {
    let n = inp.grid;
    let h = 2.0 / n as f64;
    let ds = 2.0 / inp.rays as f64;
    let cutoff_eff = inp.cutoff * (ds / h).min(1.0);
    let filt = if inp.filter == 0 { 2 } else { inp.filter };
    // (angle mod pi, row possibly flipped)
    let mut items: Vec<(f64, Vec<f64>)> = views_data.iter().map(|(ang, row)| {
        let a = ang.rem_euclid(2.0 * PI);
        if a >= PI {
            (a - PI, row.iter().rev().cloned().collect())
        } else {
            (a, row.clone())
        }
    }).collect();
    items.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
    let m = items.len();
    let mut img = vec![0.0; n * n];
    if m == 0 { return img; }
    for k in 0..m {
        let prev = items[(k + m - 1) % m].0;
        let next = items[(k + 1) % m].0;
        let gap_prev = (items[k].0 - prev).rem_euclid(PI);
        let gap_next = (next - items[k].0).rem_euclid(PI);
        let w = 0.5 * (gap_prev + gap_next);
        let theta = items[k].0;
        let q = filter_row(&items[k].1, ds, filt, cutoff_eff);
        let (ct, st) = (theta.cos(), theta.sin());
        for j in 0..n {
            let y = 1.0 - (j as f64 + 0.5) * h;
            for i in 0..n {
                let x = -1.0 + (i as f64 + 0.5) * h;
                let s = x * ct + y * st;
                let pos = (s + 1.0) / ds - 0.5;
                let i0 = pos.floor() as i32;
                let f = pos - i0 as f64;
                let get = |ii: i32| -> f64 {
                    if ii < 0 || ii >= inp.rays as i32 { 0.0 }
                    else { q[ii as usize] }
                };
                img[j * n + i] += w * (get(i0) * (1.0 - f) + get(i0 + 1) * f);
            }
        }
    }
    let scale = 1.0 / (UNIT_CM * MU_REF);
    for v in img.iter_mut() { *v *= scale; }
    img
}

/// Cardiac CT with retrospective ECG gating. Acquisition spans a 5 s
/// scan (gantry rotation 0.35 s, parallel-beam model), each view at
/// its own cardiac phase; reconstruction uses only views inside the
/// gating window (centre phase + width), as in retrospective gating.
/// Dose reported is the full retrospective dose; aux carries the
/// prospective-gating dose fraction (= window width) for comparison.
/// Calcium scoring on the gated image vs truth vs ungated.
fn cardiac(inp: &Input) -> Output {
    let n = inp.grid;
    let scan_s = 5.0;
    let rot_s = 0.35;
    let beats = inp.heart_rate / 60.0 * scan_s;
    let rotations = scan_s / rot_s;
    let spec = spectrum_model(inp);
    let i0 = inp.i0();
    let mut rng = Rng::new(inp.seed);
    let ds = 2.0 / inp.rays as f64;

    // Internal oversampling x3: a real retrospective cardiac scan
    // acquires many rotations at low pitch; views here is the
    // nominal count, the acquisition itself is denser. Dose is
    // reported from the nominal protocol (see below).
    let views_total = inp.views * 3;
    let mut sino = vec![0.0; views_total * inp.rays];
    let mut all_views: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut gated_views: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut ecg = vec![0.0; views_total];
    let mut gate_flag = vec![0.0; views_total];
    let mut p_max = 0.0f64;
    let mut min_t = 1.0f64;
    for view in 0..views_total {
        let f = view as f64 / views_total as f64;
        let angle = 2.0 * PI * rotations * f;
        let phase = (beats * f).rem_euclid(1.0);
        ecg[view] = ecg_wave(phase);
        let mut dphase = (phase - inp.gate_phase).abs();
        dphase = dphase.min(1.0 - dphase);
        let in_gate = dphase <= inp.gate_width / 2.0;
        gate_flag[view] = if in_gate { 1.0 } else { 0.0 };
        let ellipses = cardiac_ellipses(phase, inp.heart_rate);
        let nvec = (angle.cos(), angle.sin());
        let dvec = (-angle.sin(), angle.cos());
        let mut row = vec![0.0; inp.rays];
        for ray in 0..inp.rays {
            let s = -1.0 + (ray as f64 + 0.5) * ds;
            let o = (s * nvec.0 - 1.6 * dvec.0, s * nvec.1 - 1.6 * dvec.1);
            let (path, _) = ray_path(&ellipses, o, dvec);
            let t = spec.transmission(&path);
            let counts = rng.poisson(i0 * t);
            let p = (-((counts.max(0.5)) / i0).ln()).min(14.0);
            row[ray] = p;
            sino[view * inp.rays + ray] = p;
            if p > p_max { p_max = p; }
            if t < min_t { min_t = t; }
        }
        if in_gate {
            gated_views.push((angle, row.clone()));
        }
        all_views.push((angle, row));
    }

    // Water calibration, as in 2D.
    let calib = if inp.mono {
        mu_water(inp.mono_kev) / MU_REF
    } else {
        let (energies, ws) = spectrum(inp.kvp);
        let l_ref = 12.0;
        let mut t = 0.0;
        for b in 0..9 {
            if ws[b] > 0.0 {
                t += ws[b] * (-mu_water(energies[b]) * l_ref).exp();
            }
        }
        (-t.ln()) / (MU_REF * l_ref)
    };
    let mut mu_gated = subset_fbp(inp, &gated_views);
    let mut mu_ungated = subset_fbp(inp, &all_views);
    for v in mu_gated.iter_mut() { *v /= calib; }
    for v in mu_ungated.iter_mut() { *v /= calib; }
    let gated_hu: Vec<f64> = mu_gated.iter().map(|m| 1000.0 * (m - 1.0)).collect();
    let ungated_hu: Vec<f64> = mu_ungated.iter().map(|m| 1000.0 * (m - 1.0)).collect();

    let truth_ellipses = cardiac_ellipses(inp.gate_phase, inp.heart_rate);
    let truth_hu = rasterize_ellipses(&truth_ellipses, n);
    let systole_hu = rasterize_ellipses(
        &cardiac_ellipses(0.30 / (60.0 / inp.heart_rate), inp.heart_rate), n);
    let (vx, vy) = vessel_centre(inp.gate_phase, inp.heart_rate);
    let (score_gated, peak_gated) = agatston(&gated_hu, n, vx, vy, 0.10);
    let (score_truth, _peak_truth) = agatston(&truth_hu, n, vx, vy, 0.10);
    let (score_ungated, peak_ungated) = agatston(&ungated_hu, n, vx, vy, 0.10);

    let ph = Phantom {
        name: "Cardiac (dynamic)",
        ellipses: &[],
        lesion: (vx, vy, 0.05),
        background: (0.62, -0.42, 0.07),
        cup_in: (0.0, -0.10, 0.07),
        cup_out: (0.70, -0.35, 0.07),
    };
    let mut inp_m = inp.clone();
    inp_m.geometry = 0; // parallel-beam model in this mode
    inp_m.views = views_total;
    let mut out = build_output(&inp_m, &ph, truth_hu.clone(), mu_gated, sino,
                               Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;
    // Retrospective dose from the nominal protocol, not the
    // internally oversampled view count.
    out.dose_mgy = inp.dose_mgy();
    let quality = 100.0 * (-out.rmse_hu / 120.0).exp()
        * (0.55 + 0.45 * (out.cnr / 4.0).min(1.0));
    out.score = (quality - 12.0 * (1.0 + out.dose_mgy / 15.0).log10())
        .clamp(0.0, 100.0);
    out.extra1 = ungated_hu;
    out.extra2 = truth_hu;
    out.extra3 = systole_hu;
    out.extra_w = [n, n, n];
    let mut curve2 = ecg;
    curve2.extend_from_slice(&gate_flag);
    out.curve2 = curve2;
    out.nt = views_total;
    out.aux = [
        score_gated,                    // 0 Agatston-like score, gated
        score_truth,                    // 1 ... truth image
        score_ungated,                  // 2 ... ungated
        gated_views.len() as f64,       // 3 views inside gate window
        inp.gate_width,                 // 4 prospective dose fraction
        peak_gated,                     // 5 plaque peak HU, gated
        peak_ungated,                   // 6 plaque peak HU, ungated
        beats,                          // 7 heartbeats in scan
    ];
    out
}

// ------------------------------------------------------------ TCM mode
/// Tube-current modulation mode: same phantom/dose with angular TCM
/// (scout-derived, mean mA = 1) and/or organ-based anterior sparing,
/// compared against fixed-mA at matched dose. Noise measured by
/// seed-difference in the background ROI (deterministic ringing does
/// not floor it). Dose saving at matched noise = 1 - (sigma_tcm /
/// sigma_fixed)^2. Organ dose is the anterior proxy from acquire().
fn tcm_mode(inp: &Input) -> Output {
    if inp.tcm_longitudinal > 0.0 {
        return tcm_stack(inp);
    }
    let ph = phantom(inp.phantom);
    let n = inp.grid;
    let truth_hu = rasterize(&ph, n);
    let mut tcm_inp = inp.clone();
    tcm_inp.mode = 0;
    if tcm_inp.tcm_strength <= 0.0 && tcm_inp.organ_sparing <= 0.0 {
        tcm_inp.tcm_strength = 0.8; // mode preset
    }
    let mut fixed_inp = tcm_inp.clone();
    fixed_inp.tcm_strength = 0.0;
    fixed_inp.organ_sparing = 0.0;

    let run = |base: &Input, seed: u64| -> (Vec<f64>, f64, Vec<f64>, f64, f64) {
        let mut i = base.clone();
        i.seed = seed;
        let acq = acquire(&i, &ph);
        let organ = acq.organ_dose_proxy;
        let (mu, _, _, _, sino, p_max, min_t, _) =
            pipeline_mu(&i, acq, None);
        (mu, organ, sino, p_max, min_t)
    };
    let (mu_tcm, organ_tcm, sino, p_max, min_t) = run(&tcm_inp, inp.seed);
    let (mu_tcm2, _, _, _, _) = run(&tcm_inp, inp.seed.wrapping_add(1000));
    let (mu_fixed, organ_fixed, _, _, _) = run(&fixed_inp, inp.seed);
    let (mu_fixed2, _, _, _, _) = run(&fixed_inp, inp.seed.wrapping_add(1000));

    let noise_of = |a: &[f64], b: &[f64]| -> f64 {
        let diff: Vec<f64> = a.iter().zip(b)
            .map(|(x, y)| 1000.0 * (x - y)).collect();
        let (_, sd) = roi_stats(&diff, n, ph.background.0, ph.background.1,
                                ph.background.2);
        sd / std::f64::consts::SQRT_2
    };
    let noise_tcm = noise_of(&mu_tcm, &mu_tcm2);
    let noise_fixed = noise_of(&mu_fixed, &mu_fixed2);
    let dose_saving = if noise_fixed > 0.01 {
        1.0 - (noise_tcm / noise_fixed).powi(2)
    } else { 0.0 };

    let (ma_curve, p_centre) = tcm_curve(&tcm_inp, &ph);
    let ma_min = ma_curve.iter().cloned().fold(f64::INFINITY, f64::min);
    let ma_max = ma_curve.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let mut out = build_output(inp, &ph, truth_hu, mu_tcm.clone(), sino,
                               Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;
    out.noise_hu = noise_tcm;
    let fixed_hu: Vec<f64> = mu_fixed.iter().map(|m| 1000.0 * (m - 1.0)).collect();
    let tcm_hu: Vec<f64> = mu_tcm.iter().map(|m| 1000.0 * (m - 1.0)).collect();
    out.extra1 = fixed_hu.clone();
    out.extra2 = tcm_hu.iter().zip(&fixed_hu).map(|(a, b)| a - b).collect();
    out.extra_w = [n, n, 0];
    let mut curve2 = ma_curve;
    curve2.extend_from_slice(&p_centre);
    out.curve2 = curve2;
    out.nt = inp.views;
    out.aux = [
        noise_tcm,        // 0 noise with TCM (seed-difference), HU
        noise_fixed,      // 1 noise fixed-mA, HU
        dose_saving,      // 2 dose saving at matched noise, fraction
        organ_tcm,        // 3 anterior organ dose proxy, TCM
        organ_fixed,      // 4 ... fixed-mA
        ma_min,           // 5 mA factor min
        ma_max,           // 6 mA factor max
        out.cnr,          // 7 lesion CNR with TCM
    ];
    out
}

// ------------------------------------------- longitudinal TCM stack
/// Longitudinal (z) tube-current modulation + organ-dose proxies,
/// finishing the v0.3.0 descoped half of TCM. Mode 7 with
/// tcm_longitudinal > 0 scans a 16-slice body stack (head -> neck
/// -> thorax -> abdomen -> pelvis; slice templates scaled per z,
/// pelvis prosthesis replaced by bone so metal streaks do not
/// dominate the noise comparison) under three protocols at matched
/// total dose (mean mA over slices x views = 1 for every protocol):
/// fixed mA, angular-only TCM (renormalised per slice, so no dose
/// moves between slices), and full angular x longitudinal TCM
/// (renormalised jointly over the stack, so dose moves from thin
/// neck/thorax slices to thick abdomen/pelvis/head slices).
///
/// Scout signals: angular factor from the centre-ray attenuation
/// per view (as legacy TCM), longitudinal factor from the
/// angle-averaged centre-ray scout attenuation S(z) = mean over
/// views of p_centre(z, view) (the AP+LAT scout pair of a real
/// scanner, averaged over the rotation here). S(z) tracks the
/// attenuation the central noise ROI actually sees; an AP
/// topogram integral would cut thorax mA for its lungs while
/// mediastinal noise is heart/spine-driven (measured: mean-noise
/// saving went negative, uniformity still improved). Both factors are
/// exp(strength * (signal - mean signal)), capped to [0.25, 3]
/// before renormalisation, as real generators cap mA.
///
/// Organ-dose proxies (NOT dosimetry): lens (head slice 1),
/// thyroid (neck slice 2) and breast (thorax slices 5-6) each
/// accumulate mA weighted by slice proximity
/// exp(-((z-z_organ)/1.1)^2) and by tube-angle proximity to the
/// anterior surface, 0.15 + 0.85*max(0,sin beta)^2 (the legacy
/// anterior weighting, so fixed mA reads 0.363 at full range).
/// Organ sparing cuts anterior current by
/// 1 - 0.65*sparing*g(z)*max(0,sin beta)^4 with g(z) the strongest
/// organ proximity at that slice, before renormalisation.
///
/// Noise per slice is seed-difference over the soft-tissue mask
/// (truth HU in [-150, 150], r < 0.85; two seeds, paired across
/// protocols) — the legacy seed-difference method, but over
/// thousands of voxels instead of one small ROI, whose correlated
/// FBP noise made per-slice estimates erratic (measured). Dose
/// saving at matched mean slice noise = 1 - (mean sigma_protocol /
/// mean sigma_fixed)^2; uniformity is the coefficient of variation
/// of sigma(z). FBP only (filter/cutoff apply): 16 slices x 3
/// protocols x 2 seeds of iterative reconstruction would not stay
/// interactive. Grid/views/rays are capped in Input::clamped.
pub const TCM_STACK_SLICES: usize = 16;
/// Organ centre slices: lens, thyroid, breast.
const TCM_ORGAN_Z: [f64; 3] = [1.0, 2.0, 5.5];

const fn el2(a: f64, b: f64, x: f64, y: f64, phi_deg: f64,
             mu_rel: f64, mat: usize) -> Ellipse {
    // Material-default rho_rel / epsilon, mirroring lib.rs el().
    let rho = match mat {
        MAT_BONE => 1.0 + 0.55 * (mu_rel - 1.0),
        MAT_METAL => 3.0,
        MAT_IODINE | MAT_GADOLINIUM => 0.35 * mu_rel,
        _ => mu_rel,
    };
    let eps = match mat {
        MAT_LUNG => if mu_rel < 0.1 { 0.0 } else { 0.085 },
        MAT_BONE => 0.018,
        MAT_FAT => 0.004,
        MAT_METAL => 0.0,
        _ => 0.0015,
    };
    el_pd(a, b, x, y, phi_deg, mu_rel, mat, 0.0, rho, eps)
}

const NECK: &[Ellipse] = &[
    el2(0.520, 0.460, 0.0, 0.0, 0.0, 0.92, MAT_FAT),      // body / fat
    el2(0.480, 0.420, 0.0, 0.0, 0.0, 1.00, MAT_SOFT),     // muscle
    el2(0.090, 0.110, 0.0, 0.080, 0.0, 0.03, MAT_LUNG),   // airway (air)
    el2(0.070, 0.100, 0.150, 0.180, 0.0, 1.06, MAT_SOFT), // thyroid lobe R
    el2(0.070, 0.100, -0.150, 0.180, 0.0, 1.06, MAT_SOFT),// thyroid lobe L
    el2(0.045, 0.045, 0.280, 0.020, 0.0, 1.05, MAT_SOFT), // carotid/jugular R
    el2(0.045, 0.045, -0.280, 0.020, 0.0, 1.05, MAT_SOFT),// carotid/jugular L
    el2(0.110, 0.090, 0.0, -0.260, 0.0, 2.00, MAT_BONE),  // cervical vertebra
    el2(0.050, 0.050, 0.0, -0.260, 0.0, 0.98, MAT_SOFT),  // spinal cord
    el2(0.040, 0.040, 0.300, -0.180, 0.0, 1.07, MAT_SOFT),// lymph-node lesion
];

const ABDOMEN: &[Ellipse] = &[
    el2(0.940, 0.720, 0.0, 0.0, 0.0, 0.92, MAT_FAT),      // body / fat
    el2(0.900, 0.680, 0.0, 0.0, 0.0, 1.00, MAT_SOFT),     // muscle
    el2(0.420, 0.340, 0.340, 0.100, 0.0, 1.04, MAT_SOFT), // liver
    el2(0.160, 0.240, -0.580, -0.050, 0.0, 1.04, MAT_SOFT),// spleen
    el2(0.140, 0.100, -0.250, 0.280, 0.0, 0.15, MAT_LUNG),// stomach gas
    el2(0.200, 0.120, 0.050, 0.340, 0.0, 0.98, MAT_SOFT), // bowel loops
    el2(0.110, 0.170, 0.420, -0.300, 0.0, 1.05, MAT_SOFT),// kidney R
    el2(0.110, 0.170, -0.420, -0.300, 0.0, 1.05, MAT_SOFT),// kidney L
    el2(0.050, 0.050, -0.070, -0.180, 0.0, 1.35, MAT_IODINE), // aorta
    el2(0.060, 0.060, 0.100, -0.160, 0.0, 1.02, MAT_SOFT),// IVC
    el2(0.130, 0.110, 0.0, -0.420, 0.0, 2.05, MAT_BONE),  // vertebral body
    el2(0.070, 0.035, 0.820, -0.250, -35.0, 1.95, MAT_BONE), // ribs
    el2(0.070, 0.035, -0.820, -0.250, 35.0, 1.95, MAT_BONE),
    el2(0.060, 0.060, 0.480, 0.220, 0.0, 1.10, MAT_SOFT), // liver lesion
];

/// (template, scale_x, scale_y): 0 head, 1 neck, 2 thorax,
/// 3 abdomen, 4 pelvis (metal replaced by bone, see header).
const TCM_STACK: [(usize, f64, f64); TCM_STACK_SLICES] = [
    (0, 0.86, 0.88), // 0 head above eyes
    (0, 0.97, 0.99), // 1 head, lens level
    (1, 0.96, 0.96), // 2 neck, thyroid
    (1, 1.18, 1.08), // 3 neck / shoulders
    (2, 0.88, 0.90), // 4 thorax apex
    (2, 0.97, 0.98), // 5 thorax, breast level
    (2, 1.00, 1.00), // 6 thorax, heart level
    (2, 0.99, 0.97), // 7 thorax base
    (3, 0.94, 0.93), // 8 upper abdomen
    (3, 0.99, 0.99), // 9 abdomen, liver
    (3, 1.00, 1.00), // 10 abdomen, mid
    (3, 0.97, 0.96), // 11 lower abdomen
    (4, 0.95, 0.94), // 12 pelvis inlet
    (4, 1.00, 1.00), // 13 pelvis, mid
    (4, 0.96, 0.94), // 14 pelvis, lower
    (4, 0.88, 0.88), // 15 pelvis, hips
];

fn tcm_stack_slice(z: usize) -> (Vec<Ellipse>, (f64, f64, f64),
                                 (f64, f64, f64), (f64, f64, f64),
                                 (f64, f64, f64)) {
    let (template, sx, sy) = TCM_STACK[z];
    let (base, lesion, background, cup_in, cup_out): (
        &[Ellipse], (f64, f64, f64), (f64, f64, f64),
        (f64, f64, f64), (f64, f64, f64)) = match template {
        0 => { let ph = phantom(1);
               (ph.ellipses, ph.lesion, (-0.250, -0.300, 0.080),
                ph.cup_in, ph.cup_out) }
        1 => (NECK, (0.300, -0.180, 0.035), (0.180, -0.120, 0.060),
              (0.180, -0.120, 0.060), (-0.180, -0.120, 0.060)),
        2 => { let ph = phantom(2);
               // Noise ROI in the heart/mediastinum, not lung.
               (ph.ellipses, ph.lesion, (0.080, -0.020, 0.070),
                ph.cup_in, ph.cup_out) }
        3 => (ABDOMEN, (0.480, 0.220, 0.050), (0.150, 0.000, 0.080),
              (0.150, 0.000, 0.080), (0.600, 0.300, 0.080)),
        _ => { let ph = phantom(4);
               (ph.ellipses, ph.lesion, (0.000, 0.260, 0.070),
                ph.cup_in, ph.cup_out) }
    };
    let ellipses: Vec<Ellipse> = base.iter().map(|e| {
        let mut e = *e;
        e.a *= sx; e.b *= sy; e.x *= sx; e.y *= sy;
        if e.mat == MAT_METAL {
            // No prosthesis in the stack: bone-density hip instead.
            e.mat = MAT_BONE;
            e.mu_rel = 1.90;
            e.base = 0.0;
        }
        e
    }).collect();
    let scale_roi = |r: (f64, f64, f64)|
        (r.0 * sx, r.1 * sy, r.2 * sx.min(sy));
    (ellipses, scale_roi(lesion), scale_roi(background),
     scale_roi(cup_in), scale_roi(cup_out))
}

fn organ_weight(z: usize, organ: usize) -> f64 {
    let dz = (z as f64 - TCM_ORGAN_Z[organ]) / 1.1;
    (-dz * dz).exp()
}

/// Organ-dose proxy for one protocol's mA matrix [slice][view]:
/// slice-proximity x anterior-angle weighted mean mA (see header).
fn organ_proxy(ma: &[Vec<f64>], angles: &[f64], organ: usize) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (z, row) in ma.iter().enumerate() {
        let w = organ_weight(z, organ);
        let mean_v: f64 = row.iter().zip(angles).map(|(m, beta)| {
            let anterior = beta.sin().max(0.0);
            m * (0.15 + 0.85 * anterior * anterior)
        }).sum::<f64>() / row.len().max(1) as f64;
        num += w * mean_v;
        den += w;
    }
    if den > 0.0 { num / den } else { 0.0 }
}

fn tcm_stack(inp: &Input) -> Output {
    let nz = TCM_STACK_SLICES;
    let sel = inp.tcm_slice.min(nz - 1);
    let mut inp_m = inp.clone();
    inp_m.method = 0; // FBP only in stack mode (see header)
    inp_m.views_used = 0;
    let n = inp_m.grid;
    let views = inp_m.views;

    let slices: Vec<_> = (0..nz).map(tcm_stack_slice).collect();
    let p_centre_all: Vec<Vec<f64>> = slices.iter()
        .map(|(ells, ..)| scout_centre_p(&inp_m, ells)).collect();
    let scout: Vec<f64> = p_centre_all.iter()
        .map(|pc| pc.iter().sum::<f64>() / views.max(1) as f64)
        .collect();
    let mean_scout = scout.iter().sum::<f64>() / nz as f64;
    let angles: Vec<f64> = (0..views)
        .map(|v| view_geometry(&inp_m, v).angle).collect();

    // mA matrices [slice][view] for the three protocols.
    let ma_fixed = vec![vec![1.0; views]; nz];
    let mut ma_angular = vec![vec![1.0; views]; nz];
    let mut ma_full = vec![vec![1.0; views]; nz];
    for z in 0..nz {
        let p_centre = &p_centre_all[z];
        let mean_p = p_centre.iter().sum::<f64>() / views.max(1) as f64;
        let long = (inp.tcm_longitudinal * (scout[z] - mean_scout))
            .exp().clamp(0.25, 3.0);
        let g = (0..3).map(|o| organ_weight(z, o))
            .fold(0.0f64, f64::max);
        for v in 0..views {
            let ang = (inp.tcm_strength * (p_centre[v] - mean_p))
                .exp().clamp(0.25, 3.0);
            let anterior = angles[v].sin().max(0.0);
            let spare = 1.0 - 0.65 * inp.organ_sparing * g
                * anterior.powi(4);
            ma_angular[z][v] = ang * spare;
            ma_full[z][v] = ang * long * spare;
        }
        // Angular-only: renormalise per slice (no dose moves in z).
        let mean_z = ma_angular[z].iter().sum::<f64>() / views.max(1) as f64;
        if mean_z > 0.0 {
            for m in ma_angular[z].iter_mut() { *m /= mean_z; }
        }
    }
    // Full: renormalise jointly over slices x views (matched total
    // dose; per-slice mean mA is the longitudinal modulation).
    let mean_full = ma_full.iter().flatten().sum::<f64>()
        / (nz * views).max(1) as f64;
    if mean_full > 0.0 {
        for row in ma_full.iter_mut() {
            for m in row.iter_mut() { *m /= mean_full; }
        }
    }
    let mean_ma_full = ma_full.iter().flatten().sum::<f64>()
        / (nz * views).max(1) as f64;

    // Run one protocol over the stack: per-slice seed-difference
    // noise; keep the selected slice's image/sinogram.
    let run_protocol = |ma: &[Vec<f64>]|
        -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64) {
        let mut noise = vec![0.0; nz];
        let mut sel_mu = Vec::new();
        let mut sel_sino = Vec::new();
        let (mut sel_p_max, mut sel_min_t) = (0.0, 1.0);
        for z in 0..nz {
            let (ells, ..) = &slices[z];
            let truth_z = rasterize_ellipses(ells, n);
            let mut mus = Vec::with_capacity(2);
            for rep in 0..2 {
                let mut i = inp_m.clone();
                i.mode = 0;
                i.tcm_strength = 0.0;
                i.organ_sparing = 0.0;
                i.tcm_longitudinal = 0.0;
                i.seed = inp.seed
                    .wrapping_add(z as u64 * 7919)
                    .wrapping_add(rep as u64 * 1000);
                let acq = acquire_ellipses_ma(&i, ells, Some(&ma[z]));
                let (mu, _, _, _, sino, p_max, min_t, _) =
                    pipeline_mu(&i, acq, None);
                if z == sel && rep == 0 {
                    sel_sino = sino;
                    sel_p_max = p_max;
                    sel_min_t = min_t;
                }
                mus.push(mu);
            }
            // Seed-difference std over soft-tissue mask.
            let h = 2.0 / n as f64;
            let (mut acc, mut cnt) = (0.0, 0usize);
            for j in 0..n {
                let y = 1.0 - (j as f64 + 0.5) * h;
                for i in 0..n {
                    let x = -1.0 + (i as f64 + 0.5) * h;
                    if x * x + y * y > 0.85 * 0.85 { continue; }
                    let tru = truth_z[j * n + i];
                    if (-150.0..=150.0).contains(&tru) {
                        let d = 1000.0 * (mus[0][j * n + i]
                                          - mus[1][j * n + i]);
                        acc += d * d;
                        cnt += 1;
                    }
                }
            }
            noise[z] = (acc / cnt.max(1) as f64).sqrt()
                / std::f64::consts::SQRT_2;
            if z == sel { sel_mu = mus.into_iter().next().unwrap(); }
        }
        (noise, sel_mu, sel_sino, sel_p_max, sel_min_t)
    };
    let (noise_fixed, mu_fixed, _, _, _) = run_protocol(&ma_fixed);
    let (noise_angular, _, _, _, _) = run_protocol(&ma_angular);
    let (noise_full, mu_full, sino, p_max, min_t) = run_protocol(&ma_full);

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let cv = |v: &[f64]| {
        let m = mean(v);
        if m <= 0.0 { return 0.0; }
        let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>()
            / v.len() as f64;
        var.sqrt() / m
    };
    let (mean_fixed, mean_angular, mean_full_noise) =
        (mean(&noise_fixed), mean(&noise_angular), mean(&noise_full));
    let saving = |m: f64| if mean_fixed > 0.01 {
        1.0 - (m / mean_fixed).powi(2)
    } else { 0.0 };
    let (saving_angular, saving_full) =
        (saving(mean_angular), saving(mean_full_noise));
    let organ_full: Vec<f64> = (0..3)
        .map(|o| organ_proxy(&ma_full, &angles, o)).collect();
    let organ_fixed: Vec<f64> = (0..3)
        .map(|o| organ_proxy(&ma_fixed, &angles, o)).collect();
    let organ_angular: Vec<f64> = (0..3)
        .map(|o| organ_proxy(&ma_angular, &angles, o)).collect();
    let ma_z: Vec<f64> = ma_full.iter()
        .map(|row| mean(row)).collect();
    let ma_min = ma_full.iter().flatten().cloned()
        .fold(f64::INFINITY, f64::min);
    let ma_max = ma_full.iter().flatten().cloned()
        .fold(f64::NEG_INFINITY, f64::max);

    let (ells, lesion, background, cup_in, cup_out) = &slices[sel];
    let truth_hu = rasterize_ellipses(ells, n);
    let mut out = build_output_rois(&inp_m, *lesion, *background,
                                    *cup_in, *cup_out, truth_hu,
                                    mu_full.clone(), sino,
                                    Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;
    out.noise_hu = mean_full_noise;
    let fixed_hu: Vec<f64> = mu_fixed.iter()
        .map(|m| 1000.0 * (m - 1.0)).collect();
    let full_hu: Vec<f64> = mu_full.iter()
        .map(|m| 1000.0 * (m - 1.0)).collect();
    out.extra1 = fixed_hu.clone();
    out.extra2 = full_hu.iter().zip(&fixed_hu)
        .map(|(a, b)| a - b).collect();
    // extra3: mA(z, beta) heatmap, nz rows x views cols.
    out.extra3 = ma_full.iter().flatten().cloned().collect();
    out.extra_w = [n, n, views];
    out.nz = nz;
    out.nt = views;
    // curve2: scout S(z), mA(z), noise fixed/angular/full per
    // slice (5 x nz), 16-value summary, organ proxies
    // full/fixed/angular x [lens, thyroid, breast]. MODEL.md.
    let mut curve2 = Vec::new();
    curve2.extend_from_slice(&scout);
    curve2.extend_from_slice(&ma_z);
    curve2.extend_from_slice(&noise_fixed);
    curve2.extend_from_slice(&noise_angular);
    curve2.extend_from_slice(&noise_full);
    curve2.extend_from_slice(&[
        saving_angular, saving_full,
        cv(&noise_fixed), cv(&noise_angular), cv(&noise_full),
        mean_angular, mean_ma_full, sel as f64,
        mean(&organ_full), mean(&organ_fixed),
        out.dose_mgy * nz as f64, // DLP-like total, mGy x slices
        ma_z.iter().cloned().fold(f64::INFINITY, f64::min),
        ma_z.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        scout.iter().cloned().fold(f64::INFINITY, f64::min),
        scout.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        nz as f64,
    ]);
    curve2.extend_from_slice(&organ_full);
    curve2.extend_from_slice(&organ_fixed);
    curve2.extend_from_slice(&organ_angular);
    out.curve2 = curve2;
    out.aux = [
        mean_full_noise,   // 0 mean slice noise, full TCM, HU
        mean_fixed,        // 1 mean slice noise, fixed mA, HU
        saving_full,       // 2 dose saving full vs fixed, matched noise
        mean(&organ_full), // 3 mean organ proxy (lens/thyroid/breast), full
        mean(&organ_fixed),// 4 ... fixed mA
        ma_min,            // 5 mA factor min over slices x views
        ma_max,            // 6 mA factor max
        out.cnr,           // 7 lesion CNR, selected slice, full TCM
    ];
    out
}

// ------------------------------------------- phase-contrast / dark-field
/// Grating-interferometry mode (mode 9; mode 8 is the DICOM-import
/// flat form). One acquisition, three channels, as in a Talbot-Lau
/// system where phase stepping of the analyser grating yields, per
/// ray: mean transmission (absorption), fringe phase shift
/// (differential phase / refraction) and fringe visibility loss
/// (dark-field / small-angle scattering).
///
/// The grating model is phenomenological (labelled as such in the UI
/// and docs): no Talbot carpet, grating periods, phase stepping or
/// phase wrapping — the three retrieved signals are modelled
/// directly, with per-ray noise from the detected photon count N and
/// the reference fringe visibility V0:
///
///   absorption   p = -ln T                       (existing pipeline)
///   diff. phase  alpha(s) = d/ds ∫ rho_e dl      [cm per unit s]
///                sigma_alpha = K_PHASE / (V0 sqrt(N))
///   dark-field   D = -ln(V/V0) = ∫ epsilon dl    [dimensionless]
///                sigma_D = sqrt(2) / (V0 sqrt(N))
///
/// sigma_D's sqrt(2)/(V0 sqrt(N)) is the standard visibility-
/// estimation scaling; K_PHASE folds the grating angular sensitivity
/// (period / Talbot distance / energy) into the alpha units and is
/// calibrated so the soft-tissue CNR advantage is large but finite
/// (measured in the anchors). rho_e is relative electron density,
/// epsilon the dark-field coefficient in cm^-1.
///
/// Reconstruction: the differential-phase sinogram is integrated
/// along the detector (trapezoid, endpoint-detrended — the object
/// sits inside the field of view, so the projected density is zero
/// at both detector edges) to recover the projected density
/// ∫ rho_e dl, then standard FBP. In exact arithmetic this equals
/// Hilbert-filter FBP (ramp x 1/(i nu) ~ sign(nu)); integration is
/// chosen because it reuses the fan-beam Parker-weighted FBP
/// unchanged. The dark-field sinogram D is FBP-reconstructed
/// directly into an epsilon map. Both channels use FBP with the
/// selected apodisation (filter "none" falls back to Shepp-Logan);
/// SART/TV/MBIR apply to the absorption channel only.

/// Healthy-lung dark-field coefficient, cm^-1: ~8 cm of lung gives
/// V/V0 = exp(-0.68) ~ 0.5, the right order for grating dark-field
/// chest imaging. Emphysema (alveolar destruction) scales it down:
/// epsilon_lung = LUNG_EPSILON * (1 - 0.8 * emphysema), so severe
/// emphysema keeps 20% of the healthy signal while the absorption
/// density is held fixed — microstructure isolated from density
/// (real emphysema also lowers HU modestly; see docs).
const LUNG_EPSILON: f64 = 0.085;
/// Cartilage electron-density contrast vs muscle, percent. Its
/// attenuation is near-muscle (+12 HU) but its density is not — the
/// structure absorption CT misses and phase CT sees. The decoupling
/// is exaggerated relative to real cartilage for legibility
/// (phenomenological phantom, documented).
const CARTILAGE_RHO_PCT: f64 = 6.5;
/// Differential-phase noise calibration (see header comment).
const PHASE_NOISE_K: f64 = 120.0; // calibrated: ~0.8% density noise
// at default dose (I0=10^5.3) and V0=0.3, measured in the anchors

/// Thorax-like phantom for mode 9: lungs (strong dark-field), heart,
/// spine/ribs, and a costal-cartilage nodule in the chest-wall
/// muscle at (0.02, 0.47) — mu_rel 1.012 vs muscle 1.000 (+12 HU,
/// buried in absorption noise) but rho_rel 1.065 vs 1.000.
const PHASE_THORAX: &[Ellipse] = &[
    //        a      b      x       y     phi  mu_rel  mat         base  rho_rel  epsilon
    el_pd(0.940, 0.700,  0.0,    0.0,    0.0, 0.920, MAT_FAT,    0.0,  0.920, 0.004), // body / fat
    el_pd(0.900, 0.660,  0.0,    0.0,    0.0, 1.000, MAT_SOFT,   0.0,  1.000, 0.0015), // muscle
    el_pd(0.330, 0.420,  0.430,  0.020, -10.0, 0.300, MAT_LUNG,  0.0,  0.300, LUNG_EPSILON), // lung R
    el_pd(0.330, 0.420, -0.430,  0.020,  10.0, 0.300, MAT_LUNG,  0.0,  0.300, LUNG_EPSILON), // lung L
    el_pd(0.300, 0.260, -0.080,  0.140,  15.0, 1.020, MAT_SOFT,   0.0,  1.010, 0.0015), // heart
    el_pd(0.115, 0.115, -0.130,  0.170,   0.0, 1.425, MAT_IODINE, 1.0,  1.030, 0.0015), // LV, contrast
    el_pd(0.110, 0.110,  0.0,   -0.430,   0.0, 2.100, MAT_BONE,   0.0,  1.600, 0.020), // vertebral body
    el_pd(0.055, 0.055,  0.130, -0.270,   0.0, 1.500, MAT_IODINE, 1.0,  1.030, 0.0015), // aorta
    el_pd(0.075, 0.075,  0.020,  0.470,   0.0, 1.012, MAT_SOFT,   0.0,
          1.0 + CARTILAGE_RHO_PCT / 100.0, 0.002), // cartilage nodule
    el_pd(0.070, 0.035,  0.820, -0.300, -35.0, 1.950, MAT_BONE,   0.0,  1.520, 0.018), // ribs
    el_pd(0.070, 0.035, -0.820, -0.300,  35.0, 1.950, MAT_BONE,   0.0,  1.520, 0.018),
    el_pd(0.070, 0.035,  0.860,  0.120, -65.0, 1.950, MAT_BONE,   0.0,  1.520, 0.018),
    el_pd(0.070, 0.035, -0.860,  0.120,  65.0, 1.950, MAT_BONE,   0.0,  1.520, 0.018),
    el_pd(0.070, 0.035,  0.700,  0.470, -80.0, 1.950, MAT_BONE,   0.0,  1.520, 0.018),
    el_pd(0.070, 0.035, -0.700,  0.470,  80.0, 1.950, MAT_BONE,   0.0,  1.520, 0.018),
];

fn phase_phantom() -> Phantom {
    Phantom {
        name: "Thorax + cartilage (phase / dark-field)",
        ellipses: PHASE_THORAX,
        lesion: (0.02, 0.47, 0.045),       // cartilage nodule
        background: (-0.24, 0.50, 0.055),  // chest-wall muscle
        cup_in: (0.0, -0.10, 0.07),
        cup_out: (0.75, -0.35, 0.07),
    }
}

/// Line integrals (∫ rho_rel dl, ∫ epsilon dl), both over cm, along
/// one ray — painter's algorithm exactly as ray_path, but carrying
/// the phase/dark-field tissue properties. Emphysema scales the
/// lung dark-field coefficient down (alveolar destruction); rho and
/// mu are untouched.
fn ray_rho_eps(ellipses: &[Ellipse], o: (f64, f64), d: (f64, f64),
               emphysema: f64) -> (f64, f64) {
    let mut hits = [(0.0f64, 0.0f64, 0usize); 24];
    let mut n_hits = 0usize;
    let mut breaks = [0.0f64; 48];
    let mut n_breaks = 0usize;
    for (ei, e) in ellipses.iter().enumerate() {
        if let Some((t1, t2)) = interval(e, o, d) {
            if t2 > t1 && n_hits < hits.len() {
                hits[n_hits] = (t1, t2, ei);
                n_hits += 1;
                breaks[n_breaks] = t1;
                breaks[n_breaks + 1] = t2;
                n_breaks += 2;
            }
        }
    }
    for i in 1..n_breaks {
        let v = breaks[i];
        let mut j = i;
        while j > 0 && breaks[j - 1] > v {
            breaks[j] = breaks[j - 1];
            j -= 1;
        }
        breaks[j] = v;
    }
    let lung_eps_scale = 1.0 - 0.8 * emphysema;
    let (mut rho_cm, mut eps_cm) = (0.0, 0.0);
    for seg in 0..n_breaks.saturating_sub(1) {
        let (t1, t2) = (breaks[seg], breaks[seg + 1]);
        let len_cm = (t2 - t1) * UNIT_CM;
        if len_cm < 1e-12 { continue; }
        let tm = 0.5 * (t1 + t2);
        let mut top: Option<&Ellipse> = None;
        for (h1, h2, ei) in &hits[..n_hits] {
            if tm >= *h1 && tm <= *h2 {
                top = Some(&ellipses[*ei]); // topmost wins
            }
        }
        if let Some(e) = top {
            rho_cm += e.rho_rel * len_cm;
            let eps = if e.mat == MAT_LUNG {
                e.epsilon * lung_eps_scale
            } else {
                e.epsilon
            };
            eps_cm += eps * len_cm;
        }
    }
    (rho_cm, eps_cm)
}

fn phase_dark(raw_inp: &Input) -> Output {
    // Parallel-beam model (as in cardiac mode): the lab's fan-beam
    // FBP carries a ~+25 HU uniform-region quantitative bias, which
    // would corrupt the density channel (+2.5% on muscle, measured);
    // parallel FBP recovers cartilage density within ~2%. The
    // geometry control is therefore ignored in this mode and the
    // output header reports parallel.
    let mut owned = raw_inp.clone();
    owned.geometry = 0;
    let inp = &owned;
    let ph = phase_phantom();
    let n = inp.grid;
    let truth_hu = rasterize(&ph, n);

    // Absorption channel: the existing pipeline (spectrum, Poisson
    // noise, motion, scatter/bowtie/TCM, MAR/BHC, FBP/SART/TV/MBIR).
    // Metrics/score/dose in build_output describe this channel; the
    // cartilage lesion/background ROIs make out.cnr the absorption
    // CNR the phase CNR is compared against.
    let mut abs_inp = inp.clone();
    abs_inp.mode = 0;
    let acq = acquire(&abs_inp, &ph);
    let ma_curve = acq.ma_curve.clone();
    let (mu_img, _, _, _, sino_abs, p_max, min_t, _) =
        pipeline_mu(&abs_inp, acq, None);
    let mut out = build_output(inp, &ph, truth_hu, mu_img, sino_abs,
                               Vec::new(), 0.0, 0);
    out.p_max = p_max;
    out.min_transmission = min_t;

    // Grating channels: same geometry and patient motion as the
    // absorption acquisition. Detected counts per ray from the
    // expected transmission (spectrum model), tube-current
    // modulation and bowtie fluence shape; scatter is not modelled
    // in the grating channels (it would add counts but destroy
    // visibility — documented caveat).
    let spec = spectrum_model(inp);
    let mut rng = Rng::new(inp.seed.wrapping_add(0x5048_4153_45));
    let v0 = inp.grating_visibility;
    let gamma_max = (1.0 / FAN_D).asin() * 1.03;
    let mut alpha_sino = vec![0.0; inp.views * inp.rays];
    let mut phase_sino = vec![0.0; inp.views * inp.rays];
    let mut dark_sino = vec![0.0; inp.views * inp.rays];
    for view in 0..inp.views {
        let vg = view_geometry(inp, view);
        let (mdx, mdy, mrot) = motion_at(inp, view);
        let moved: Vec<Ellipse> = if mdx == 0.0 && mdy == 0.0 && mrot == 0.0 {
            ph.ellipses.to_vec()
        } else {
            let (c, s) = (mrot.cos(), mrot.sin());
            ph.ellipses.iter().map(|e| Ellipse {
                x: e.x * c - e.y * s + mdx,
                y: e.x * s + e.y * c + mdy,
                phi: e.phi + mrot,
                ..*e
            }).collect()
        };
        // Detector coordinate in s-equivalent units: parallel s
        // directly; fan gamma scaled by source distance (s ~ D*gamma
        // near the centre), so alpha has the same units/calibration
        // in both geometries.
        let ds_eq = if inp.geometry == 0 {
            vg.det_step
        } else {
            FAN_D * vg.det_step
        };
        let mut a_rho = vec![0.0; inp.rays]; // ∫ rho_rel dl, cm
        let mut d_dark = vec![0.0; inp.rays]; // ∫ epsilon dl
        let mut counts = vec![0.0; inp.rays];
        for ray in 0..inp.rays {
            let (rho_cm, eps_cm) = ray_rho_eps(
                &moved, vg.origins[ray], vg.dirs[ray], inp.emphysema);
            a_rho[ray] = rho_cm;
            d_dark[ray] = eps_cm;
            let (path, _) = ray_path(&moved, vg.origins[ray], vg.dirs[ray]);
            let bow = if inp.bowtie > 0.0 {
                let u = if inp.geometry == 0 {
                    vg.det[ray].clamp(-1.0, 1.0)
                } else {
                    (vg.det[ray] / gamma_max).clamp(-1.0, 1.0)
                };
                1.0 - inp.bowtie * u * u
            } else { 1.0 };
            counts[ray] = (inp.i0() * ma_curve[view] * bow
                * spec.transmission(&path)).max(1.0);
        }
        // Differential phase: derivative of the projected density
        // along the detector, plus visibility/count noise.
        let base = view * inp.rays;
        let mut alpha = vec![0.0; inp.rays];
        for ray in 0..inp.rays {
            let deriv = if ray == 0 {
                (a_rho[1] - a_rho[0]) / ds_eq
            } else if ray + 1 == inp.rays {
                (a_rho[ray] - a_rho[ray - 1]) / ds_eq
            } else {
                (a_rho[ray + 1] - a_rho[ray - 1]) / (2.0 * ds_eq)
            };
            let sigma_alpha = PHASE_NOISE_K / (v0 * counts[ray].sqrt());
            alpha[ray] = deriv + sigma_alpha * rng.gaussian();
            alpha_sino[base + ray] = alpha[ray];
            let sigma_dark = std::f64::consts::SQRT_2
                / (v0 * counts[ray].sqrt());
            // FBP expects p-like data (MU_REF * ∫ f dl_cm); scaling
            // by MU_REF makes the output read epsilon in cm^-1.
            dark_sino[base + ray] = MU_REF
                * (d_dark[ray] + sigma_dark * rng.gaussian());
        }
        // Integrate alpha back to projected density (trapezoid),
        // then detrend: the true projection is zero at both
        // detector edges (object inside the FOV), so subtract the
        // linear ramp between the measured endpoints. This kills
        // the random-walk offset the integration accumulates; the
        // ramp filter would otherwise turn the endpoint step into
        // ringing across the image.
        let mut a_meas = vec![0.0; inp.rays];
        for ray in 1..inp.rays {
            a_meas[ray] = a_meas[ray - 1]
                + 0.5 * (alpha[ray - 1] + alpha[ray]) * ds_eq;
        }
        let end = a_meas[inp.rays - 1];
        for ray in 0..inp.rays {
            let ramp = end * ray as f64 / (inp.rays - 1).max(1) as f64;
            phase_sino[base + ray] = MU_REF * (a_meas[ray] - ramp);
        }
    }

    // FBP both grating channels (apodisation follows the filter
    // control; plain back-projection falls back to Shepp-Logan —
    // the Hilbert-equivalent ramp is not optional here).
    let mut fbp_inp = inp.clone();
    fbp_inp.mode = 0;
    if fbp_inp.filter == 0 { fbp_inp.filter = 2; }
    let rho_img = fbp(&fbp_inp, &phase_sino);
    let phase_pct: Vec<f64> = rho_img.iter()
        .map(|r| 100.0 * (r - 1.0)).collect(); // % density vs water
    let eps_img = fbp(&fbp_inp, &dark_sino); // epsilon, cm^-1

    // Channel metrics on the cartilage / muscle / lung ROIs.
    let (cart_pct, _) = roi_stats(&phase_pct, n,
                                  ph.lesion.0, ph.lesion.1, ph.lesion.2);
    let (bg_pct, bg_pct_std) = roi_stats(&phase_pct, n, ph.background.0,
                                         ph.background.1, ph.background.2);
    let phase_cnr = if bg_pct_std > 1e-6 {
        (cart_pct - bg_pct).abs() / bg_pct_std
    } else { 0.0 };
    let absorption_cnr = out.cnr;
    let (lung_eps, _) = roi_stats(&eps_img, n, 0.43, 0.02, 0.10);
    let (lung_hu, _) = roi_stats(&out.recon_img, n, 0.43, 0.02, 0.10);
    let lung_eps_truth = LUNG_EPSILON * (1.0 - 0.8 * inp.emphysema);

    out.aux = [
        phase_cnr,       // 0 cartilage CNR, phase channel
        absorption_cnr,  // 1 cartilage CNR, absorption channel
        if absorption_cnr > 0.01 { phase_cnr / absorption_cnr } else { 0.0 },
                         // 2 phase/absorption CNR ratio
        lung_eps,        // 3 lung epsilon recovered, cm^-1
        lung_eps_truth,  // 4 lung epsilon truth at this emphysema
        cart_pct,        // 5 cartilage density, % vs water (truth +6.5)
        bg_pct_std,      // 6 phase noise in muscle ROI, % density
        lung_hu,         // 7 lung absorption HU (emphysema-invariant)
    ];
    out.extra1 = phase_pct;  // electron-density image, % vs water
    out.extra2 = eps_img;    // dark-field coefficient, cm^-1
    out.extra3 = alpha_sino; // differential-phase sinogram, cm/unit
    out.extra_w = [n, n, inp.rays];
    out
}
