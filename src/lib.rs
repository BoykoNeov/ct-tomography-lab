//! CT / tomography lab core.
//!
//! One zero-crate Rust core powers the CLI (`ct`), the Windows GUI
//! (`ct-gui`, embedded UI on 127.0.0.1) and the browser build (WASM,
//! hand-written `extern "C"` exports in `wasm.rs`).
//!
//! Model summary (full detail in docs/MODEL.md):
//! - Phantoms are sums of rotated ellipses with a material each, so every
//!   X-ray's chord length through every ellipse is analytic (quadratic
//!   ray/ellipse intersection). The sinogram is exact, not rasterised.
//! - Acquisition: parallel- or fan-beam, monoenergetic or polychromatic
//!   spectrum (beam hardening emerges), Poisson photon noise (dose),
//!   patient motion, limited angular range / sparse views.
//! - Reconstruction: filtered back-projection (Ram-Lak / Shepp-Logan /
//!   Hann / cosine, or plain back-projection) for both geometries, and
//!   SART iterative reconstruction with a smoothing prior. Optional
//!   beam-hardening correction (water polynomial) and metal-artifact
//!   reduction (sinogram trace interpolation).
//! - Validation anchors: closed-form ellipse Radon transform, disk HU
//!   calibration, noise ~ 1/sqrt(dose), cupping/MAR/motion/sparse-view
//!   artifact magnitudes. See `validate()`.

pub mod campaign;
pub mod cnn;
pub mod dicom;
pub mod modes;
pub mod recon;
/// Denoiser training (`ct train`); native only — the browser
/// build ships inference weights (weights.rs), not the trainer.
#[cfg(not(target_arch = "wasm32"))]
pub mod train;
pub mod weights;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

use std::f64::consts::PI;

/// Phantom coordinates live in the unit disk. 1 unit = 12.5 cm, so the
/// field of view is 25 cm across (head / small body section).
pub const UNIT_CM: f64 = 12.5;
/// Linear attenuation of water at the 65 keV reference energy, cm^-1.
/// mu_rel and HU are defined against this; monoenergetic mode runs at
/// 65 keV, and polychromatic reconstructions get a water-calibration
/// factor (as real scanners do) so water reads ~0 HU at any kVp.
pub const MU_REF: f64 = 0.1995;
/// Fan-beam source-to-isocentre distance, in phantom units (37.5 cm).
pub const FAN_D: f64 = 3.0;

// ---------------------------------------------------------------- materials
pub const MAT_SOFT: usize = 0;
pub const MAT_BONE: usize = 1;
pub const MAT_METAL: usize = 2;
pub const MAT_LUNG: usize = 3;
pub const MAT_FAT: usize = 4;
pub const MAT_IODINE: usize = 5;
pub const MAT_GADOLINIUM: usize = 6;
pub const N_MAT: usize = 7;
/// Gadolinium K-absorption edge, keV (iodine's is 33.2 keV, below the
/// filtered spectrum, which is why iodine has no usable edge in CT
/// while gadolinium/gold do).
pub const GD_K_EDGE_KEV: f64 = 50.2;

/// mu_water(E) in cm^-1, interpolated from standard tables.
pub fn mu_water(e_kev: f64) -> f64 {
    const T: [(f64, f64); 10] = [
        (30.0, 0.376), (40.0, 0.268), (50.0, 0.227), (60.0, 0.206),
        (70.0, 0.193), (80.0, 0.184), (90.0, 0.176), (100.0, 0.171),
        (120.0, 0.161), (140.0, 0.154),
    ];
    if e_kev <= T[0].0 { return T[0].1; }
    for w in T.windows(2) {
        if e_kev <= w[1].0 {
            let f = (e_kev - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + f * (w[1].1 - w[0].1);
        }
    }
    T[T.len() - 1].1
}

/// Spectral shape of a material: mu_mat(E) / mu_mat(65 keV).
/// Photoelectric absorption (~E^-3, high-Z) makes bone/metal/iodine
/// much more energy-dependent than water — that is beam hardening.
pub fn material_ratio(mat: usize, e_kev: f64) -> f64 {
    let wr = mu_water(e_kev) / MU_REF;
    let x = 65.0 / e_kev;
    match mat {
        MAT_BONE => 0.50 * x.powf(2.0) + 0.50 * wr,
        MAT_METAL => 0.75 * x.powf(2.0) + 0.25 * wr,
        MAT_IODINE => 0.85 * x.powf(2.4) + 0.15 * wr, // iodine component
        MAT_GADOLINIUM => {
            // Iodine-like photoelectric fall-off, but with the K-edge
            // jump at 50.2 keV: just below the edge the K shell cannot
            // be ionised and attenuation collapses to ~1/3 of the
            // extrapolated curve (jump ratio ~3 in this model; real
            // Gd mass-attenuation jump is larger, ~5). Logistic
            // transition width 0.8 keV. Normalised so ratio(65)=~1
            // (65 keV is above the edge).
            let shape = 0.85 * x.powf(2.4) + 0.15 * wr;
            let jump = 0.32 + 0.68 / (1.0 + (-(e_kev - GD_K_EDGE_KEV) / 0.8).exp());
            shape * jump
        }
        MAT_FAT => 0.15 * x.powf(1.8) + 0.85 * wr,
        _ => wr, // soft tissue, lung: water-like shape
    }
}

/// Polychromatic spectrum: 9 energy bins, Kramers bremsstrahlung shape
/// with aluminium filtration suppressing the soft end. Weights sum to 1.
/// Mean energy lands near 0.42-0.48 * kVp, as in a real tube.
pub fn spectrum(kvp: f64) -> ([f64; 9], [f64; 9]) {
    let energies = [35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0, 110.0, 125.0];
    let mut w = [0.0; 9];
    let mut sum = 0.0;
    for i in 0..9 {
        let e = energies[i];
        if e < kvp {
            // Kramers energy fluence ~ E*(kVp - E) (energy-integrating
            // detector); filtration kills most photons below ~40 keV.
            let filt = 1.0 - (-(e / 48.0).powi(3)).exp();
            w[i] = e * (kvp - e) * filt;
            sum += w[i];
        }
    }
    if sum > 0.0 {
        for v in w.iter_mut() { *v /= sum; }
    }
    (energies, w)
}

// ------------------------------------------------------------------ phantom
#[derive(Clone, Copy, Debug)]
pub struct Ellipse {
    pub a: f64,      // semi-axis along local x
    pub b: f64,      // semi-axis along local y
    pub x: f64,
    pub y: f64,
    pub phi: f64,    // rotation, radians
    pub mu_rel: f64, // absolute mu / mu_water(65 keV)
    pub mat: usize,
    /// Soft-tissue base component of mu_rel (diluted contrast: an
    /// iodine lesion is brain + a little iodine, spectrally). The
    /// remaining mu_rel - base carries the material's own spectrum.
    pub base: f64,
    /// Relative electron density rho_e / rho_e,water — the phase
    /// channel's quantity (mode 9). Defaults from material/mu_rel;
    /// the phase phantom overrides it where density and attenuation
    /// decouple (cartilage).
    pub rho_rel: f64,
    /// Dark-field (small-angle scattering) coefficient epsilon,
    /// cm^-1: visibility V/V0 = exp(-∫ epsilon dl). Lung
    /// microstructure scatters strongly; homogeneous soft tissue
    /// barely at all. Only mode 9 reads it.
    pub epsilon: f64,
}

/// Default electron density for a tissue: soft/fat/lung track mu_rel,
/// bone/metal/contrast are denser than water but far less than their
/// attenuation suggests (photoelectric absorption inflates mu).
const fn default_rho(mu_rel: f64, mat: usize, base: f64) -> f64 {
    match mat {
        MAT_BONE => 1.0 + 0.55 * (mu_rel - 1.0),
        MAT_METAL => 3.0,
        MAT_IODINE | MAT_GADOLINIUM => base + 0.35 * (mu_rel - base),
        _ => mu_rel,
    }
}

/// Default dark-field coefficient by material, cm^-1 (phenomenological,
/// mode 9): aerated lung is the strong scatterer (alveolar walls),
/// homogeneous soft tissue ~0, bone modest.
const fn default_epsilon(mu_rel: f64, mat: usize) -> f64 {
    match mat {
        MAT_LUNG => if mu_rel < 0.1 { 0.0 } else { 0.085 },
        MAT_BONE => 0.018,
        MAT_FAT => 0.004,
        MAT_METAL => 0.0,
        _ => 0.0015,
    }
}

const fn el(a: f64, b: f64, x: f64, y: f64, phi_deg: f64, mu_rel: f64, mat: usize) -> Ellipse {
    Ellipse { a, b, x, y, phi: phi_deg * PI / 180.0, mu_rel, mat, base: 0.0,
              rho_rel: default_rho(mu_rel, mat, 0.0),
              epsilon: default_epsilon(mu_rel, mat) }
}
const fn elb(a: f64, b: f64, x: f64, y: f64, phi_deg: f64, mu_rel: f64, mat: usize, base: f64) -> Ellipse {
    Ellipse { a, b, x, y, phi: phi_deg * PI / 180.0, mu_rel, mat, base,
              rho_rel: default_rho(mu_rel, mat, base),
              epsilon: default_epsilon(mu_rel, mat) }
}

/// Ellipse with explicit phase/dark-field properties (mode 9 phantom):
/// electron density and dark-field coefficient set independently of
/// attenuation — the whole point of grating interferometry.
pub(crate) const fn el_pd(a: f64, b: f64, x: f64, y: f64, phi_deg: f64,
                          mu_rel: f64, mat: usize, base: f64,
                          rho_rel: f64, epsilon: f64) -> Ellipse {
    Ellipse { a, b, x, y, phi: phi_deg * PI / 180.0, mu_rel, mat, base,
              rho_rel, epsilon }
}

pub struct Phantom {
    pub name: &'static str,
    pub ellipses: &'static [Ellipse],
    /// Low-contrast lesion ROI (x, y, r) for CNR.
    pub lesion: (f64, f64, f64),
    /// Background ROI (x, y, r) for noise / CNR denominator.
    pub background: (f64, f64, f64),
    /// Inner / outer soft-tissue ROIs for the cupping metric.
    pub cup_in: (f64, f64, f64),
    pub cup_out: (f64, f64, f64),
}

// Phantoms use painter's algorithm: each ellipse carries an absolute
// mu_rel and material; where ellipses overlap, the last (topmost)
// covering ellipse defines the tissue. That makes spectral
// composition physical (a brain voxel is soft tissue, a skull voxel
// is bone) instead of additive increments with mixed spectra.
const SHEPP_LOGAN: &[Ellipse] = &[
    el(0.690, 0.920, 0.0, 0.0, 0.0, 1.85, MAT_BONE),       // skull
    el(0.662, 0.874, 0.0, -0.018, 0.0, 1.02, MAT_SOFT),    // brain
    el(0.110, 0.310, 0.220, 0.0, -18.0, 0.985, MAT_SOFT),  // ventricle
    el(0.160, 0.410, -0.220, 0.0, 18.0, 0.985, MAT_SOFT),  // ventricle
    elb(0.210, 0.250, 0.0, 0.350, 0.0, 1.075, MAT_IODINE, 1.02),  // tumour-ish
    el(0.046, 0.046, 0.0, 0.100, 0.0, 1.08, MAT_SOFT),
    el(0.046, 0.046, 0.0, -0.100, 0.0, 1.08, MAT_SOFT),
    el(0.046, 0.023, -0.080, -0.605, 0.0, 1.08, MAT_SOFT),
    el(0.023, 0.023, 0.0, -0.606, 0.0, 1.08, MAT_SOFT),
    el(0.023, 0.046, 0.060, -0.605, 0.0, 1.08, MAT_SOFT),
];

const HEAD: &[Ellipse] = &[
    el(0.760, 0.900, 0.0, 0.0, 0.0, 0.98, MAT_SOFT),       // scalp
    el(0.720, 0.860, 0.0, 0.0, 0.0, 1.93, MAT_BONE),       // skull
    el(0.675, 0.815, 0.0, 0.0, 0.0, 1.03, MAT_SOFT),       // brain
    el(0.560, 0.700, 0.0, -0.02, 0.0, 1.015, MAT_SOFT),    // white matter
    el(0.085, 0.240, 0.145, 0.040, -12.0, 0.985, MAT_SOFT), // ventricle R
    el(0.085, 0.240, -0.145, 0.040, 12.0, 0.985, MAT_SOFT), // ventricle L
    elb(0.090, 0.090, 0.330, -0.260, 0.0, 1.105, MAT_IODINE, 1.03), // enhancing tumour
    el(0.030, 0.030, -0.360, 0.300, 0.0, 1.88, MAT_BONE),  // calcification
    el(0.170, 0.095, 0.0, -0.640, 0.0, 0.03, MAT_LUNG),    // frontal sinus (air)
    el(0.055, 0.055, 0.300, -0.700, 0.0, 0.48, MAT_LUNG),  // mastoid air
    el(0.055, 0.055, -0.300, -0.700, 0.0, 0.48, MAT_LUNG),
];

const THORAX: &[Ellipse] = &[
    el(0.940, 0.700, 0.0, 0.0, 0.0, 0.92, MAT_FAT),        // body / fat
    el(0.900, 0.660, 0.0, 0.0, 0.0, 1.00, MAT_SOFT),       // muscle
    el(0.330, 0.420, 0.430, 0.020, -10.0, 0.30, MAT_LUNG), // lung R
    el(0.330, 0.420, -0.430, 0.020, 10.0, 0.30, MAT_LUNG), // lung L
    el(0.300, 0.260, -0.080, 0.140, 15.0, 1.045, MAT_SOFT), // heart
    elb(0.115, 0.115, -0.130, 0.170, 0.0, 1.425, MAT_IODINE, 1.00), // LV chamber, contrast
    el(0.110, 0.110, 0.0, -0.430, 0.0, 2.10, MAT_BONE),    // vertebral body
    elb(0.055, 0.055, 0.130, -0.270, 0.0, 1.50, MAT_IODINE, 1.00), // aorta
    el(0.045, 0.045, 0.500, 0.200, 0.0, 0.58, MAT_SOFT),   // lung nodule
    el(0.070, 0.035, 0.820, -0.300, -35.0, 1.95, MAT_BONE), // ribs
    el(0.070, 0.035, -0.820, -0.300, 35.0, 1.95, MAT_BONE),
    el(0.070, 0.035, 0.860, 0.120, -65.0, 1.95, MAT_BONE),
    el(0.070, 0.035, -0.860, 0.120, 65.0, 1.95, MAT_BONE),
    el(0.070, 0.035, 0.700, 0.470, -80.0, 1.95, MAT_BONE),
    el(0.070, 0.035, -0.700, 0.470, 80.0, 1.95, MAT_BONE),
];

const CALIBRATION: &[Ellipse] = &[
    el(0.780, 0.780, 0.0, 0.0, 0.0, 1.00, MAT_SOFT),       // water disk
    el(0.110, 0.110, 0.450, 0.0, 0.0, 2.20, MAT_BONE),     // bone insert +1200 HU
    elb(0.110, 0.110, 0.225, 0.390, 0.0, 1.45, MAT_IODINE, 1.00), // iodine +450
    el(0.110, 0.110, -0.225, 0.390, 0.0, 1.05, MAT_SOFT),  // low contrast +50
    el(0.110, 0.110, -0.450, 0.0, 0.0, 0.92, MAT_FAT),     // fat -80
    el(0.110, 0.110, -0.225, -0.390, 0.0, 0.25, MAT_LUNG), // lung -750
    el(0.110, 0.110, 0.225, -0.390, 0.0, 0.00, MAT_LUNG),  // air -1000
    el(0.140, 0.140, 0.0, 0.0, 0.0, 1.03, MAT_SOFT),       // centre +30 (cupping probe)
];

const PELVIS_METAL: &[Ellipse] = &[
    el(0.950, 0.720, 0.0, 0.0, 0.0, 0.92, MAT_FAT),
    el(0.910, 0.680, 0.0, 0.0, 0.0, 1.00, MAT_SOFT),       // soft tissue
    el(0.300, 0.110, 0.560, -0.060, -38.0, 2.00, MAT_BONE), // ilium R
    el(0.300, 0.110, -0.560, -0.060, 38.0, 2.00, MAT_BONE), // ilium L
    el(0.200, 0.130, 0.0, -0.460, 0.0, 2.05, MAT_BONE),    // sacrum
    el(0.210, 0.170, 0.0, 0.260, 0.0, 0.98, MAT_SOFT),     // bladder
    el(0.110, 0.090, 0.0, -0.240, 0.0, 0.08, MAT_LUNG),    // rectum (gas)
    el(0.125, 0.125, -0.480, 0.020, 0.0, 1.90, MAT_BONE),  // femoral head L (bone)
    el(0.130, 0.130, 0.480, 0.020, 0.0, 10.00, MAT_METAL), // hip prosthesis head
    el(0.052, 0.230, 0.560, -0.260, 14.0, 10.00, MAT_METAL), // prosthesis stem
    el(0.070, 0.070, 0.170, 0.300, 0.0, 1.065, MAT_SOFT),  // lesion near metal
];

/// Spectral phantom for photon-counting / K-edge imaging: matched
/// iodine and gadolinium inserts (both 18 mg/mL on the lab's scale:
/// component 0.45 mu_rel at 65 keV), a bone insert (the classic
/// confounder), a low-contrast soft insert, in a water disk.
const SPECTRAL: &[Ellipse] = &[
    el(0.780, 0.780, 0.0, 0.0, 0.0, 1.00, MAT_SOFT),       // water disk
    elb(0.110, 0.110, 0.300, 0.300, 0.0, 1.45, MAT_IODINE, 1.00), // iodine 18 mg/mL
    elb(0.110, 0.110, -0.300, 0.300, 0.0, 1.45, MAT_GADOLINIUM, 1.00), // gadolinium 18 mg/mL
    el(0.110, 0.110, -0.420, -0.280, 0.0, 2.20, MAT_BONE), // bone insert
    el(0.110, 0.110, 0.420, -0.280, 0.0, 1.05, MAT_SOFT),  // low contrast +50
    el(0.140, 0.140, 0.0, -0.050, 0.0, 1.03, MAT_SOFT),    // centre +30
];

pub fn phantom(id: usize) -> Phantom {
    match id {
        0 => Phantom { name: "Shepp-Logan", ellipses: SHEPP_LOGAN,
                       lesion: (0.0, 0.35, 0.10), background: (-0.38, 0.42, 0.09),
                       cup_in: (0.0, -0.25, 0.08), cup_out: (0.45, 0.35, 0.08) },
        2 => Phantom { name: "Thorax", ellipses: THORAX,
                       lesion: (0.50, 0.20, 0.035), background: (0.36, -0.16, 0.09),
                       cup_in: (0.0, -0.10, 0.07), cup_out: (0.75, -0.35, 0.07) },
        3 => Phantom { name: "Calibration disk", ellipses: CALIBRATION,
                       lesion: (-0.225, 0.390, 0.07), background: (0.54, -0.31, 0.07),
                       cup_in: (0.0, -0.30, 0.06), cup_out: (0.0, 0.62, 0.06) },
        4 => Phantom { name: "Pelvis + metal hip", ellipses: PELVIS_METAL,
                       lesion: (0.17, 0.30, 0.05), background: (-0.20, 0.30, 0.09),
                       cup_in: (-0.25, 0.35, 0.08), cup_out: (-0.70, 0.30, 0.08) },
        5 => Phantom { name: "Spectral (iodine + gadolinium)", ellipses: SPECTRAL,
                       lesion: (0.30, 0.30, 0.07), background: (0.0, -0.55, 0.07),
                       cup_in: (0.0, -0.30, 0.06), cup_out: (0.0, 0.62, 0.06) },
        _ => Phantom { name: "Head", ellipses: HEAD,
                       lesion: (0.33, -0.26, 0.06), background: (-0.34, -0.34, 0.09),
                       cup_in: (0.0, -0.30, 0.09), cup_out: (-0.45, 0.35, 0.09) },
    }
}

/// Ground-truth mu_rel at a point (topmost covering ellipse wins).
pub fn phantom_mu(ph: &Phantom, x: f64, y: f64) -> f64 {
    let mut mu = 0.0;
    for e in ph.ellipses {
        let (dx, dy) = (x - e.x, y - e.y);
        let (c, s) = (e.phi.cos(), e.phi.sin());
        let u = (dx * c + dy * s) / e.a;
        let v = (-dx * s + dy * c) / e.b;
        if u * u + v * v <= 1.0 { mu = e.mu_rel; }
    }
    mu
}

pub fn rasterize_ellipses(ellipses: &[Ellipse], n: usize) -> Vec<f64> {
    let h = 2.0 / n as f64;
    let mut img = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let mut mu = 0.0;
            for sj in 0..3 {
                let y = 1.0 - (j as f64 + (sj as f64 + 0.5) / 3.0) * h;
                for si in 0..3 {
                    let x = -1.0 + (i as f64 + (si as f64 + 0.5) / 3.0) * h;
                    let mut m = 0.0;
                    for e in ellipses {
                        let (dx, dy) = (x - e.x, y - e.y);
                        let (c, s) = (e.phi.cos(), e.phi.sin());
                        let u = (dx * c + dy * s) / e.a;
                        let v = (-dx * s + dy * c) / e.b;
                        if u * u + v * v <= 1.0 { m = e.mu_rel; }
                    }
                    mu += m;
                }
            }
            img[j * n + i] = 1000.0 * (mu / 9.0 - 1.0);
        }
    }
    img
}

pub fn rasterize(ph: &Phantom, n: usize) -> Vec<f64> {
    // 3x3 supersampling: ground truth is area-averaged like a real
    // voxel, so RMSE does not punish the reconstruction for the
    // truth's own aliasing at sharp boundaries.
    let h = 2.0 / n as f64;
    let mut img = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let mut mu = 0.0;
            for sj in 0..3 {
                let y = 1.0 - (j as f64 + (sj as f64 + 0.5) / 3.0) * h;
                for si in 0..3 {
                    let x = -1.0 + (i as f64 + (si as f64 + 0.5) / 3.0) * h;
                    mu += phantom_mu(ph, x, y);
                }
            }
            img[j * n + i] = 1000.0 * (mu / 9.0 - 1.0);
        }
    }
    img
}

// ---------------------------------------------------------------------- RNG
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed ^ 0x9E3779B97F4A7C15) }
    fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn gaussian(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
    pub fn poisson(&mut self, lambda: f64) -> f64 {
        if lambda <= 0.0 { return 0.0; }
        if lambda > 40.0 {
            return (lambda + lambda.sqrt() * self.gaussian()).max(0.0).round();
        }
        // Knuth
        let l = (-lambda).exp();
        let mut k = 0.0;
        let mut p = 1.0;
        loop {
            p *= self.uniform();
            if p <= l { return k; }
            k += 1.0;
            if k > 10000.0 { return k; }
        }
    }
}

// -------------------------------------------------------------------- input
#[derive(Clone, Debug)]
pub struct Input {
    pub phantom: usize,    // 0 Shepp-Logan 1 Head 2 Thorax 3 Calibration 4 Pelvis+metal
    pub geometry: usize,   // 0 parallel 1 fan
    pub method: usize,     // 0 FBP 1 SART 2 TV 3 MBIR 4 Learned PnP
    pub views: usize,      // 12..360
    pub rays: usize,       // detectors per view 64..320
    pub grid: usize,       // image N x N
    pub filter: usize,     // 0 none 1 Ram-Lak 2 Shepp-Logan 3 Hann 4 cosine
    pub cutoff: f64,       // fraction of Nyquist
    pub iterations: usize, // SART
    pub prior: f64,        // SART smoothing prior strength 0..0.5
    pub log10_i0: f64,     // photons per ray = 10^x
    pub kvp: f64,
    pub mono: bool,        // monoenergetic idealisation
    pub motion_mm: f64,
    pub motion_type: usize, // 0 none 1 drift 2 sudden 3 breathing
    pub range_deg: f64,    // angular range
    pub mar: bool,
    pub bhc: bool,
    pub seed: u64,
    pub views_used: usize, // 0 = all (gantry animation)
    // --- v0.2 expansions ---
    pub mode: usize,       // 0 standard 2D, 1 dual-energy, 2 cone-beam,
                           // 3 helical, 4 perfusion
    pub kvp_low: f64,      // dual-energy low tube voltage
    pub kvp_high: f64,     // dual-energy high tube voltage
    pub vmi_kev: f64,      // virtual monoenergetic energy
    pub de_view: usize,    // 0 VMI, 1 iodine map, 2 water map
    pub cone_deg: f64,     // cone-beam half-angle, degrees
    pub slice_z: f64,      // axial slice position, units (-0.5..0.5)
    pub scatter_frac: f64, // scatter signal fraction (kernel model)
    pub scatter_corr: bool,
    pub bowtie: f64,       // bowtie strength 0..0.9 (edge fluence cut)
    pub pitch: f64,        // helical pitch
    pub helical_interp: usize, // 0 = 180LI, 1 = 360LI
    pub slice_mm: f64,     // nominal slice width / collimation, mm
    pub perf_view: usize,  // 0 CBF, 1 CBV, 2 MTT, 3 frame image
    pub perf_time: f64,    // perfusion frame time, s
    pub mono_kev: f64,     // monoenergetic energy (internal/CLI)
    // --- v0.3 expansions ---
    // mode: 5 photon-counting, 6 cardiac, 7 TCM; method 3 = MBIR
    pub pcd_bins: usize,   // photon-counting energy bins 2..4
    pub charge_sharing: f64, // fraction of counts shifted one bin down
    pub pileup: f64,       // pulse-pileup strength (count-rate loss)
    pub heart_rate: f64,   // cardiac, bpm
    pub gate_phase: f64,   // gating window centre, 0..1 of R-R
    pub gate_width: f64,   // gating window width, fraction of R-R
    pub tcm_strength: f64, // angular tube-current modulation 0..1
    pub organ_sparing: f64, // organ-based TCM (anterior) 0..1
    pub mocomp: bool,      // motion compensation from sinogram COM
    // --- campaign game ---
    pub campaign_case: i32, // -1 = free scan, 0..7 = campaign case
                            // (core forces patient factors + scoring)
    // --- phase-contrast / dark-field (mode 9; mode 8 is the
    // DICOM-import flat form, not a simulation mode) ---
    pub emphysema: f64,    // alveolar destruction 0 healthy .. 1 severe:
                           // lung dark-field coefficient scales down,
                           // absorption density held fixed (docs)
    pub grating_visibility: f64, // reference fringe visibility V0;
                           // phase/dark-field noise ~ 1/(V0 sqrt(N))
    // --- 4D cone-beam / respiratory gating (mode 10) ---
    pub resp_amp_mm: f64,  // breathing amplitude, peak displacement
                           // from mid-position (excursion = 2x), mm;
                           // superior-inferior, AP = 0.35x
    pub resp_bins: usize,  // respiratory phase bins 4..10
    pub resp_phase: f64,   // selected phase 0..1 (bin = floor(ph*bins);
                           // 0.25 = peak inspiration in this model)
    // --- longitudinal TCM + organ dose (mode 7 stack) ---
    pub tcm_longitudinal: f64, // z-modulation strength 0..1; 0 keeps
                           // the legacy single-slice angular TCM
                           // exactly, >0 switches mode 7 to the
                           // 16-slice neck-to-pelvis body stack
                           // (head/neck/thorax/abdomen/pelvis)
    pub tcm_slice: usize,  // selected stack slice 0..15 (display)
}

impl Default for Input {
    fn default() -> Self {
        Input {
            phantom: 1, geometry: 1, method: 0, views: 180, rays: 256,
            grid: 128, filter: 2, cutoff: 1.0, iterations: 15, prior: 0.15,
            log10_i0: 5.3, kvp: 120.0, mono: false, motion_mm: 0.0,
            motion_type: 0, range_deg: 360.0, mar: false, bhc: false,
            seed: 42, views_used: 0,
            mode: 0, kvp_low: 80.0, kvp_high: 140.0, vmi_kev: 70.0,
            de_view: 0, cone_deg: 10.0, slice_z: 0.0,
            scatter_frac: 0.0, scatter_corr: false, bowtie: 0.0,
            pitch: 1.0, helical_interp: 0, slice_mm: 5.0,
            perf_view: 0, perf_time: 20.0, mono_kev: 65.0,
            pcd_bins: 4, charge_sharing: 0.0, pileup: 0.0,
            heart_rate: 70.0, gate_phase: 0.75, gate_width: 0.15,
            tcm_strength: 0.0, organ_sparing: 0.0, mocomp: false,
            campaign_case: -1,
            emphysema: 0.0, grating_visibility: 0.30,
            resp_amp_mm: 10.0, resp_bins: 6, resp_phase: 0.25,
            tcm_longitudinal: 0.0, tcm_slice: 6,
        }
    }
}

impl Input {
    pub fn clamped(mut self) -> Self {
        self.campaign_case = self.campaign_case.clamp(-1, campaign::N_CASES as i32 - 1);
        self.phantom = self.phantom.min(5);
        self.geometry = self.geometry.min(1);
        self.method = self.method.min(4); // 0 FBP, 1 SART, 2 TV, 3 MBIR, 4 Learned PnP
        self.mode = self.mode.min(10); // 8 = DICOM-import flat form only
        self.resp_amp_mm = self.resp_amp_mm.clamp(0.0, 20.0);
        self.resp_bins = self.resp_bins.clamp(4, 10);
        self.resp_phase = self.resp_phase.clamp(0.0, 0.999);
        if self.mode == 10 {
            // 4D FDK reconstructs ungated + selected-bin volumes
            // (plus tumour-ROI bin volumes); cap sizes so the
            // default stays interactive in WASM.
            self.grid = self.grid.min(96);
            self.rays = self.rays.min(192);
        }
        self.emphysema = self.emphysema.clamp(0.0, 1.0);
        self.grating_visibility = self.grating_visibility.clamp(0.05, 0.65);
        self.pcd_bins = self.pcd_bins.clamp(2, 4);
        self.charge_sharing = self.charge_sharing.clamp(0.0, 0.6);
        self.pileup = self.pileup.clamp(0.0, 1.0);
        self.heart_rate = self.heart_rate.clamp(40.0, 120.0);
        self.gate_phase = self.gate_phase.clamp(0.0, 1.0);
        self.gate_width = self.gate_width.clamp(0.03, 1.0);
        self.tcm_strength = self.tcm_strength.clamp(0.0, 1.0);
        self.tcm_longitudinal = self.tcm_longitudinal.clamp(0.0, 1.0);
        self.tcm_slice = self.tcm_slice.min(15);
        if self.mode == 7 && self.tcm_longitudinal > 0.0 {
            // Stack mode reconstructs 16 slices x 3 protocols x
            // 2 seeds; cap sizes so the default stays interactive
            // in WASM (documented in docs/MODEL.md).
            self.grid = self.grid.min(96);
            self.views = self.views.min(180);
            self.rays = self.rays.min(192);
        }
        if self.mode == 6 {
            // Cardiac oversamples views x3 internally; keep the
            // flat layout inside the WASM buffer.
            self.grid = self.grid.min(128);
            self.rays = self.rays.min(256);
        }
        self.organ_sparing = self.organ_sparing.clamp(0.0, 1.0);
        self.kvp_low = self.kvp_low.clamp(60.0, 120.0);
        self.kvp_high = self.kvp_high.clamp(self.kvp_low + 10.0, 150.0);
        self.vmi_kev = self.vmi_kev.clamp(40.0, 140.0);
        self.de_view = self.de_view.min(2);
        self.cone_deg = self.cone_deg.clamp(2.0, 16.0);
        self.slice_z = self.slice_z.clamp(-0.5, 0.5);
        self.scatter_frac = self.scatter_frac.clamp(0.0, 1.0);
        self.bowtie = self.bowtie.clamp(0.0, 0.9);
        self.pitch = self.pitch.clamp(0.3, 2.5);
        self.helical_interp = self.helical_interp.min(1);
        self.slice_mm = self.slice_mm.clamp(1.0, 10.0);
        self.perf_view = self.perf_view.min(3);
        self.perf_time = self.perf_time.clamp(0.0, 59.0);
        self.mono_kev = self.mono_kev.clamp(30.0, 140.0);
        self.views = self.views.clamp(6, 360);
        self.rays = self.rays.clamp(32, 320);
        self.grid = self.grid.clamp(48, 192);
        self.filter = self.filter.min(4);
        self.cutoff = self.cutoff.clamp(0.05, 1.0);
        self.iterations = self.iterations.clamp(1, 60);
        self.prior = self.prior.clamp(0.0, 0.6);
        self.log10_i0 = self.log10_i0.clamp(2.0, 8.0);
        self.kvp = self.kvp.clamp(60.0, 150.0);
        self.motion_mm = self.motion_mm.clamp(0.0, 20.0);
        self.motion_type = self.motion_type.min(3);
        self.range_deg = self.range_deg.clamp(45.0, 360.0);
        if self.views_used > self.views { self.views_used = self.views; }
        self
    }
    pub fn i0(&self) -> f64 { 10f64.powf(self.log10_i0) }
    /// Toy CTDIvol calibration: 2e5 photons/ray, 256 rays, 120 kVp,
    /// 360 views is ~40 mGy (head CT territory). Scales with the total
    /// photon count (per ray x rays x views) and kVp^2.5: the flux
    /// control is per ray, so a finer detector costs dose.
    pub fn dose_mgy(&self) -> f64 {
        // Bowtie: fluence profile 1 - b*u^2 across the detector has
        // mean 1 - b/3, so patient dose drops by that factor at
        // matched centre-ray flux.
        40.0 * (self.i0() / 2.0e5) * (self.views as f64 / 360.0)
            * (self.rays as f64 / 256.0)
            * (self.kvp / 120.0).powf(2.5) * (1.0 - self.bowtie / 3.0)
    }
}

/// Tube position that matters for organ dose: 1 with the X-ray source directly anterior (+y), 0 at the sides and behind.
/// The two geometries place the source differently for the same view
/// angle: fan at FAN_D*(cos, sin), parallel at (sin, -cos).
pub fn anterior_fraction(geometry: usize, angle: f64) -> f64 {
    let y = if geometry == 0 { -angle.cos() } else { angle.sin() };
    y.max(0.0)
}

/// Relative organ dose per unit mA for a surface organ: 0.15 from
/// behind or the side, 1.0 with the source directly in front.
pub fn anterior_dose_weight(geometry: usize, angle: f64) -> f64 {
    let a = anterior_fraction(geometry, angle);
    0.15 + 0.85 * a * a
}

/// Water calibration factor: the attenuation a 12 cm water path shows
/// under this input's spectrum, relative to 65 keV. Reconstructions
/// are divided by it so water reads ~0 HU.
pub fn water_calibration(inp: &Input) -> f64 {
    if inp.mono { return mu_water(inp.mono_kev) / MU_REF; }
    const L_REF: f64 = 12.0;
    let (energies, weights) = spectrum(inp.kvp);
    let t: f64 = energies.iter().zip(&weights)
        .map(|(e, w)| w * (-mu_water(*e) * L_REF).exp()).sum();
    -t.ln() / (MU_REF * L_REF)
}

/// Run `f(chunk_index, chunk)` over consecutive chunks of `data`, on
/// all cores natively and in order in the browser. Each chunk is
/// written by one call only, so results never depend on threading.
pub fn par_chunks_mut<T: Send, F>(data: &mut [T], chunk: usize, f: F)
where F: Fn(usize, &mut [T]) + Sync {
    let chunk = chunk.max(1);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let jobs = data.len().div_ceil(chunk);
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get()).min(jobs);
        if threads > 1 {
            let queue = std::sync::Mutex::new(data.chunks_mut(chunk).enumerate());
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| loop {
                        let next = queue.lock().unwrap().next();
                        match next {
                            Some((i, c)) => f(i, c),
                            None => break,
                        }
                    });
                }
            });
            return;
        }
    }
    for (i, c) in data.chunks_mut(chunk).enumerate() { f(i, c); }
}

// -------------------------------------------------------------- acquisition
/// One view's geometry: ray origins/directions plus the angles the
/// reconstruction needs.
pub struct ViewGeom {
    pub angle: f64,        // theta (parallel) or beta (fan), radians
    pub origins: Vec<(f64, f64)>,
    pub dirs: Vec<(f64, f64)>,
    /// Detector coordinate per ray: s (parallel) or gamma (fan).
    pub det: Vec<f64>,
    pub det_step: f64,
}

pub fn view_geometry(inp: &Input, view: usize) -> ViewGeom {
    let range = inp.range_deg * PI / 180.0;
    let angle = -range / 2.0 + range * view as f64 / inp.views as f64;
    let mut origins = Vec::with_capacity(inp.rays);
    let mut dirs = Vec::with_capacity(inp.rays);
    let mut det = Vec::with_capacity(inp.rays);
    if inp.geometry == 0 {
        // Parallel: detector coordinate s = x . n, rays along d.
        let n = (angle.cos(), angle.sin());
        let d = (-angle.sin(), angle.cos());
        let ds = 2.0 / inp.rays as f64;
        for i in 0..inp.rays {
            let s = -1.0 + (i as f64 + 0.5) * ds;
            det.push(s);
            origins.push((s * n.0 - 1.6 * d.0, s * n.1 - 1.6 * d.1));
            dirs.push(d);
        }
        ViewGeom { angle, origins, dirs, det, det_step: ds }
    } else {
        // Fan: source on circle radius FAN_D, equiangular detector arc.
        let src = (FAN_D * angle.cos(), FAN_D * angle.sin());
        let d0 = (-angle.cos(), -angle.sin()); // central ray direction
        let gamma_max = (1.0 / FAN_D).asin() * 1.03;
        let dg = 2.0 * gamma_max / inp.rays as f64;
        for i in 0..inp.rays {
            let g = -gamma_max + (i as f64 + 0.5) * dg;
            let (c, s) = (g.cos(), g.sin());
            // rotate d0 by g
            let d = (d0.0 * c - d0.1 * s, d0.0 * s + d0.1 * c);
            det.push(g);
            origins.push(src);
            dirs.push(d);
        }
        ViewGeom { angle, origins, dirs, det, det_step: dg }
    }
}

/// Patient motion at a view: (dx, dy, rotation rad) applied to phantom.
pub fn motion_at(inp: &Input, view: usize) -> (f64, f64, f64) {
    if inp.motion_type == 0 || inp.motion_mm <= 0.0 { return (0.0, 0.0, 0.0); }
    let amp = inp.motion_mm / (UNIT_CM * 10.0); // mm -> units
    let f = view as f64 / inp.views.max(1) as f64;
    match inp.motion_type {
        1 => (amp * (f - 0.5), 0.4 * amp * (f - 0.5), 0.02 * (f - 0.5) * inp.motion_mm / 5.0),
        2 => if f < 0.5 { (0.0, 0.0, 0.0) } else { (amp, 0.5 * amp, 0.015 * inp.motion_mm / 5.0) },
        _ => {
            let ph = 2.0 * PI * 3.0 * f;
            (0.35 * amp * (ph + 1.1).sin(), amp * ph.sin(), 0.0)
        }
    }
}

/// Chord length of a unit-direction ray through one ellipse (analytic).
pub fn chord(e: &Ellipse, o: (f64, f64), d: (f64, f64)) -> f64 {
    let (ox, oy) = (o.0 - e.x, o.1 - e.y);
    let (c, s) = (e.phi.cos(), e.phi.sin());
    // into ellipse frame, scaled to unit circle
    let px = (ox * c + oy * s) / e.a;
    let py = (-ox * s + oy * c) / e.b;
    let dx = (d.0 * c + d.1 * s) / e.a;
    let dy = (-d.0 * s + d.1 * c) / e.b;
    let a = dx * dx + dy * dy;
    let b = 2.0 * (px * dx + py * dy);
    let cc = px * px + py * py - 1.0;
    let disc = b * b - 4.0 * a * cc;
    if disc <= 0.0 { return 0.0; }
    let sq = disc.sqrt();
    let t1 = (-b - sq) / (2.0 * a);
    let t2 = (-b + sq) / (2.0 * a);
    (t2 - t1).max(0.0)
}

/// Ray/ellipse intersection interval (t1, t2) along the ray, if any.
pub fn interval(e: &Ellipse, o: (f64, f64), d: (f64, f64)) -> Option<(f64, f64)> {
    let (ox, oy) = (o.0 - e.x, o.1 - e.y);
    let (c, s) = (e.phi.cos(), e.phi.sin());
    let px = (ox * c + oy * s) / e.a;
    let py = (-ox * s + oy * c) / e.b;
    let dx = (d.0 * c + d.1 * s) / e.a;
    let dy = (-d.0 * s + d.1 * c) / e.b;
    let a = dx * dx + dy * dy;
    let b = 2.0 * (px * dx + py * dy);
    let cc = px * px + py * py - 1.0;
    let disc = b * b - 4.0 * a * cc;
    if disc <= 0.0 { return None; }
    let sq = disc.sqrt();
    Some(((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)))
}

/// Closed-form Radon transform of one ellipse (parallel beam), for the
/// validation anchor: p(s,theta) with mu in mu_rel units, s in units.
/// Returns line integral of mu_rel over units (multiply by
/// UNIT_CM * MU_REF for the dimensionless attenuation p).
pub fn radon_ellipse_closed_form(e: &Ellipse, theta: f64, s: f64) -> f64 {
    let s0 = e.x * theta.cos() + e.y * theta.sin();
    let dphi = theta - e.phi;
    let w2 = e.a * e.a * dphi.cos().powi(2) + e.b * e.b * dphi.sin().powi(2);
    let ds = s - s0;
    if ds * ds >= w2 { return 0.0; }
    2.0 * e.mu_rel * e.a * e.b / w2 * (w2 - ds * ds).sqrt()
}

pub struct Acquisition {
    /// Measured (noisy) line integrals p, before corrections.
    pub sino: Vec<f64>,
    /// Rays that crossed metal (for MAR), views*rays.
    pub metal_trace: Vec<bool>,
    pub p_max: f64,
    pub min_transmission: f64,
    /// Tube-current modulation factor per view (mean 1; all 1 when
    /// TCM is off). Dose is unchanged by construction — TCM
    /// redistributes photons between views.
    pub ma_curve: Vec<f64>,
    /// Anterior-organ dose proxy: mean over views of
    /// mA(view) * (0.15 + 0.85*max(0,sin beta)^2), beta = source
    /// angle. Anterior views (source in front, beta ~ +90 deg)
    /// dominate dose to a superficial anterior organ (breast/lens).
    /// A proxy, not dosimetry — see docs/MODEL.md.
    pub organ_dose_proxy: f64,
}

/// Material path lengths (mu_rel * cm per material) along a ray
/// through a 2D ellipse phantom, painter's algorithm: each segment
/// has ONE material and mu_rel, from the topmost covering ellipse.
/// Additive-increment spectral composition would let a negative
/// soft-tissue increment cancel skull bone at high energy —
/// unphysical and it badly exaggerates beam hardening.
/// Returns (path, metal chord in units).
pub fn ray_path(ellipses: &[Ellipse], o: (f64, f64), d: (f64, f64)) -> ([f64; 7], f64) {
    // Stack arrays: this is the hot loop (views x rays).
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
    // insertion sort (n_breaks is small)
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
    let mut metal_chord = 0.0;
    for seg in 0..n_breaks.saturating_sub(1) {
        let (t1, t2) = (breaks[seg], breaks[seg + 1]);
        let len = t2 - t1;
        if len < 1e-12 { continue; }
        let tm = 0.5 * (t1 + t2);
        let mut top: Option<&Ellipse> = None;
        for (h1, h2, ei) in &hits[..n_hits] {
            if tm >= *h1 && tm <= *h2 {
                top = Some(&ellipses[*ei]); // topmost wins
            }
        }
        if let Some(e) = top {
            if e.mu_rel != 0.0 {
                // Soft base + material component (diluted
                // contrast); pure materials have base 0.
                path[MAT_SOFT] += e.base * len * UNIT_CM;
                path[e.mat] += (e.mu_rel - e.base) * len * UNIT_CM;
                if e.mat == MAT_METAL { metal_chord += len; }
            }
        }
    }
    (path, metal_chord)
}

/// Precomputed spectral coefficients: mu_bin[mat][bin] =
/// MU_REF * ratio_mat(E_bin). Building this once per acquisition
/// matters — material_ratio uses powf and transmission is per-ray.
pub struct SpectrumModel {
    mu_bin: [[f64; 9]; 7],
    weights: [f64; 9],
    mono: bool,
}

pub fn spectrum_model(inp: &Input) -> SpectrumModel {
    if inp.mono {
        let mut mu_bin = [[0.0; 9]; 7];
        for mat in 0..7 {
            mu_bin[mat][0] = MU_REF * material_ratio(mat, inp.mono_kev);
        }
        let mut weights = [0.0; 9];
        weights[0] = 1.0;
        return SpectrumModel { mu_bin, weights, mono: true };
    }
    let (energies, weights) = spectrum(inp.kvp);
    let mut mu_bin = [[0.0; 9]; 7];
    for mat in 0..7 {
        for b in 0..9 {
            // mu_mat(E) = mu_rel * mu_water(65) * ratio_mat(E); path[]
            // already carries mu_rel, so the bin coefficient is
            // mu_water(65) * ratio (for soft tissue: mu_water(E)).
            mu_bin[mat][b] = MU_REF * material_ratio(mat, energies[b]);
        }
    }
    SpectrumModel { mu_bin, weights, mono: false }
}

impl SpectrumModel {
    pub fn transmission(&self, path: &[f64; 7]) -> f64 {
        if path.iter().all(|l| *l == 0.0) { return 1.0; } // air
        if self.mono {
            let mut p = 0.0;
            for mat in 0..7 { p += self.mu_bin[mat][0] * path[mat]; }
            return (-p).exp();
        }
        let mut t = 0.0;
        for b in 0..9 {
            if self.weights[b] <= 0.0 { continue; }
            let mut p = 0.0;
            for mat in 0..7 { p += self.mu_bin[mat][b] * path[mat]; }
            t += self.weights[b] * (-p).exp();
        }
        t
    }
}

/// Primary transmission for material path lengths under the input's
/// spectrum (monoenergetic at mono_kev, or polychromatic at kvp).
pub fn transmission_of(inp: &Input, path: &[f64; 7]) -> f64 {
    spectrum_model(inp).transmission(path)
}

/// Gaussian convolution over the detector (scatter kernel), edge
/// renormalised. Sigma in detector elements.
fn detector_conv(v: &[f64], sigma: f64) -> Vec<f64> {
    let n = v.len();
    let radius = (3.0 * sigma).ceil() as i32;
    let mut kernel = Vec::new();
    for k in -radius..=radius {
        kernel.push((-(k as f64 * k as f64) / (2.0 * sigma * sigma)).exp());
    }
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        let mut wsum = 0.0;
        for (ki, k) in (-radius..=radius).enumerate() {
            let j = i as i32 + k;
            if j >= 0 && j < n as i32 {
                sum += kernel[ki] * v[j as usize];
                wsum += kernel[ki];
            }
        }
        out[i] = sum / wsum.max(1e-12);
    }
    out
}

/// Tube-current modulation curve: scout-derived angular modulation.
/// The scout is modelled as the centre-ray attenuation p_c(view)
/// (what a real scout/topogram measures, up to geometry); mA(view)
/// proportional to exp(strength * (p_c - mean p_c)), capped to
/// [0.25, 3] as real generators cap mA, then organ-based sparing
/// cuts current while the source is anterior, and the curve is
/// renormalised to mean 1 (same total dose as fixed-mA; the win is
/// noise uniformity / organ dose, not free photons).
pub fn tcm_curve(inp: &Input, ph: &Phantom) -> (Vec<f64>, Vec<f64>) {
    tcm_curve_ellipses(inp, ph.ellipses)
}

/// Scout centre-ray attenuation p_centre(view) for one slice: the
/// angular-TCM scout signal (see tcm_curve).
pub fn scout_centre_p(inp: &Input, ellipses: &[Ellipse]) -> Vec<f64> {
    let spec = spectrum_model(inp);
    let mut p_centre = vec![0.0; inp.views];
    for view in 0..inp.views {
        let vg = view_geometry(inp, view);
        let mid = inp.rays / 2;
        let (path, _) = ray_path(ellipses, vg.origins[mid], vg.dirs[mid]);
        p_centre[view] = -spec.transmission(&path).max(1e-9).ln();
    }
    p_centre
}

fn tcm_curve_ellipses(inp: &Input, ellipses: &[Ellipse])
    -> (Vec<f64>, Vec<f64>)
{
    let p_centre = scout_centre_p(inp, ellipses);
    let mean_p = p_centre.iter().sum::<f64>() / inp.views.max(1) as f64;
    let mut ma: Vec<f64> = (0..inp.views).map(|view| {
        let mut m = (inp.tcm_strength * (p_centre[view] - mean_p)).exp()
            .clamp(0.25, 3.0);
        if inp.organ_sparing > 0.0 {
            let vg = view_geometry(inp, view);
            let anterior = anterior_fraction(inp.geometry, vg.angle);
            m *= 1.0 - 0.65 * inp.organ_sparing * anterior.powi(4);
        }
        m
    }).collect();
    let mean_ma = ma.iter().sum::<f64>() / inp.views.max(1) as f64;
    if mean_ma > 0.0 {
        for m in ma.iter_mut() { *m /= mean_ma; }
    }
    (ma, p_centre)
}

pub fn acquire(inp: &Input, ph: &Phantom) -> Acquisition {
    acquire_ellipses(inp, ph.ellipses)
}

/// Acquisition for an arbitrary ellipse list (the denoiser
/// trainer's randomised phantoms go through exactly this path).
pub fn acquire_ellipses(inp: &Input, ellipses: &[Ellipse]) -> Acquisition {
    acquire_ellipses_ma(inp, ellipses, None)
}

/// Acquisition with an explicit per-view mA factor curve, used by
/// the longitudinal-TCM stack where the curve is renormalised
/// jointly over slices x views (mean 1 over the whole stack, so
/// one slice's mean mA is generally not 1). With `ma = None` this
/// is exactly the legacy path: the angular TCM curve is derived
/// from tcm_strength / organ_sparing and renormalised per slice.
pub fn acquire_ellipses_ma(inp: &Input, ellipses: &[Ellipse],
                           ma: Option<&[f64]>) -> Acquisition {
    let i0 = inp.i0();
    let spec = spectrum_model(inp);
    let mut rng = Rng::new(inp.seed);
    let mut sino = vec![0.0; inp.views * inp.rays];
    let mut metal_trace = vec![false; inp.views * inp.rays];
    let mut p_max = 0.0f64;
    let mut min_t = 1.0f64;
    let (ma_curve, _p_centre) = if let Some(m) = ma {
        debug_assert_eq!(m.len(), inp.views);
        (m.to_vec(), Vec::new())
    } else if inp.tcm_strength > 0.0 || inp.organ_sparing > 0.0 {
        tcm_curve_ellipses(inp, ellipses)
    } else {
        (vec![1.0; inp.views], Vec::new())
    };
    let organ_dose_proxy = {
        let mut acc = 0.0;
        for view in 0..inp.views {
            let vg = view_geometry(inp, view);
            acc += ma_curve[view] * anterior_dose_weight(inp.geometry, vg.angle);
        }
        acc / inp.views.max(1) as f64
    };

    for view in 0..inp.views {
        let vg = view_geometry(inp, view);
        let (mdx, mdy, mrot) = motion_at(inp, view);
        // Moved copy of the phantom for this view.
        let moved: Vec<Ellipse> = if mdx == 0.0 && mdy == 0.0 && mrot == 0.0 {
            ellipses.to_vec()
        } else {
            let (c, s) = (mrot.cos(), mrot.sin());
            ellipses.iter().map(|e| Ellipse {
                x: e.x * c - e.y * s + mdx,
                y: e.x * s + e.y * c + mdy,
                phi: e.phi + mrot,
                ..*e
            }).collect()
        };
        // Primary transmission per ray, then detector-domain effects:
        // bowtie fluence profile (per-ray I0) and scatter (broad
        // convolution kernel over transmission). With scatter_frac=0
        // and bowtie=0 this reduces exactly to the v0.1 model.
        let gamma_max = (1.0 / FAN_D).asin() * 1.03;
        let mut t_primary = vec![0.0; inp.rays];
        let i0_view = i0 * ma_curve[view];
        let mut i0_ray = vec![i0_view; inp.rays];
        for ray in 0..inp.rays {
            let o = vg.origins[ray];
            let d = vg.dirs[ray];
            let (path, metal_chord) = ray_path(&moved, o, d);
            let transmission = spec.transmission(&path);
            t_primary[ray] = transmission;
            if inp.bowtie > 0.0 {
                let u = if inp.geometry == 0 {
                    vg.det[ray].clamp(-1.0, 1.0)
                } else {
                    (vg.det[ray] / gamma_max).clamp(-1.0, 1.0)
                };
                i0_ray[ray] = i0_view * (1.0 - inp.bowtie * u * u);
            }
            let idx = view * inp.rays + ray;
            if metal_chord > 0.008 { metal_trace[idx] = true; }
            if transmission < min_t { min_t = transmission; }
        }
        // Scatter model: S = frac * conv(T*(1-T)). The source term
        // T*(1-T) is interaction probability x exit probability along
        // the ray; convolving it gives a scatter distribution that is
        // smooth across the shadow edge (as real scatter is) and
        // decays outside the object. SPR at the centre of a
        // head-sized object is then ~frac*2.
        let scatter = if inp.scatter_frac > 0.0 {
            let sigma = inp.rays as f64 / 10.0;
            let source: Vec<f64> = t_primary.iter()
                .map(|t| t * (1.0 - t)).collect();
            detector_conv(&source, sigma)
                .iter().map(|c| inp.scatter_frac * c).collect::<Vec<_>>()
        } else {
            vec![0.0; inp.rays]
        };
        let mut t_meas = vec![0.0; inp.rays];
        for ray in 0..inp.rays {
            let counts = rng.poisson(i0_ray[ray] * (t_primary[ray] + scatter[ray]));
            t_meas[ray] = counts / i0_ray[ray];
        }
        if inp.scatter_corr && inp.scatter_frac > 0.0 {
            // Kernel-based scatter correction: fixed-point iteration
            // of T = T_meas - frac * conv(T), as in clinical
            // kernel scatter correction (one kernel, no Monte Carlo).
            let sigma = inp.rays as f64 / 10.0;
            let mut t_est = t_meas.clone();
            for _ in 0..3 {
                let source: Vec<f64> = t_est.iter()
                    .map(|t| { let t = t.clamp(0.0, 1.0); t * (1.0 - t) })
                    .collect();
                let conv = detector_conv(&source, sigma);
                for ray in 0..inp.rays {
                    t_est[ray] = (t_meas[ray] - inp.scatter_frac * conv[ray])
                        .max(0.5 / i0_ray[ray]);
                }
            }
            t_meas = t_est;
        }
        for ray in 0..inp.rays {
            let p_meas = (-(t_meas[ray].max(0.5 / i0_ray[ray])).ln()).min(14.0);
            let idx = view * inp.rays + ray;
            sino[idx] = p_meas;
            if p_meas > p_max { p_max = p_meas; }
        }
    }

    Acquisition { sino, metal_trace, p_max, min_transmission: min_t,
                  ma_curve, organ_dose_proxy }
}

/// Motion estimation from the sinogram itself (centre-of-mass /
/// Helgason-Ludwig zeroth-moment consistency): for a static object
/// the projection centre of mass follows COM(theta) = x_bar cos
/// theta + y_bar sin theta exactly. Patient translation d(view)
/// adds d(view).n(theta) to it. So: measure COM per view, fit and
/// subtract the static a cos + b sin part, and the residual is the
/// per-view detector-direction shift delta(view) — no knowledge of
/// the motion type is used. Fan-beam gamma is converted to an
/// approximate s = gamma*D (exact at the centre, good near it).
/// Returns (shift per view in phantom units, estimated amplitude mm).
fn com_per_view(inp: &Input, sino: &[f64]) -> Vec<f64> {
    let mut com = vec![0.0; inp.views];
    for view in 0..inp.views {
        let vg = view_geometry(inp, view);
        let mut num = 0.0;
        let mut den = 0.0;
        for ray in 0..inp.rays {
            let p = sino[view * inp.rays + ray].max(0.0);
            // Detector coordinate in s units with the ds Jacobian:
            // parallel s directly; fan s = D sin(gamma),
            // ds/dgamma = D cos(gamma).
            let (s_coord, jac) = if inp.geometry == 0 {
                (vg.det[ray], 1.0)
            } else {
                (FAN_D * vg.det[ray].sin(), FAN_D * vg.det[ray].cos())
            };
            num += s_coord * jac * p;
            den += jac * p;
        }
        com[view] = if den > 1e-9 { num / den } else { 0.0 };
    }
    com
}

fn smooth_shifts(mut shift: Vec<f64>) -> (Vec<f64>, f64) {
    let views = shift.len();
    let med: Vec<f64> = (0..views).map(|v| {
        let mut t = [shift[v.saturating_sub(1)], shift[v],
                     shift[(v + 1).min(views - 1)]];
        t.sort_by(|x, y| x.partial_cmp(y).unwrap());
        t[1]
    }).collect();
    shift = (0..views).map(|v| {
        (med[v.saturating_sub(1)] + med[v] + med[(v + 1).min(views - 1)]) / 3.0
    }).collect();
    let lo = shift.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = shift.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (shift, 0.5 * (hi - lo) * UNIT_CM * 10.0)
}

/// Fan-beam variant: COM(measured) - COM(synthetic from preliminary
/// reconstruction). Static structure/magnification distortion is in
/// both and cancels; the residual is motion about the mean position.
pub fn estimate_motion_shifts_diff(inp: &Input, sino: &[f64],
                                   synth: &[f64]) -> (Vec<f64>, f64) {
    let com_m = com_per_view(inp, sino);
    let com_s = com_per_view(inp, synth);
    let shift: Vec<f64> = com_m.iter().zip(&com_s)
        .map(|(a, b)| a - b).collect();
    smooth_shifts(shift)
}

pub fn estimate_motion_shifts(inp: &Input, sino: &[f64]) -> (Vec<f64>, f64) {
    let com = com_per_view(inp, sino);
    let theta: Vec<f64> = (0..inp.views)
        .map(|v| view_geometry(inp, v).angle).collect();
    // Least squares fit COM ~ a cos(theta) + b sin(theta).
    let (mut scc, mut scs, mut sss, mut scy, mut ssy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for v in 0..inp.views {
        let (c, s) = (theta[v].cos(), theta[v].sin());
        scc += c * c; scs += c * s; sss += s * s;
        scy += c * com[v]; ssy += s * com[v];
    }
    let det = scc * sss - scs * scs;
    let (a, b) = if det.abs() > 1e-12 {
        ((scy * sss - ssy * scs) / det, (ssy * scc - scy * scs) / det)
    } else { (0.0, 0.0) };
    let shift: Vec<f64> = (0..inp.views)
        .map(|v| com[v] - a * theta[v].cos() - b * theta[v].sin())
        .collect();
    // Median-of-3 then box-3 smoothing (in smooth_shifts): COM
    // noise at low dose would otherwise inject jitter; a sudden
    // jump survives median-of-3 (step, not spike), softened by box.
    smooth_shifts(shift)
}

/// Apply per-view detector shifts to a sinogram (and metal trace):
/// measured p_meas(s) = p_true(s - delta), so the corrected row is
/// p_corr(s) = p_meas(s + delta), linear interpolation, zero fill.
pub fn shift_sinogram(inp: &Input, sino: &mut [f64],
                      trace: &mut [bool], shifts: &[f64]) {
    for view in 0..inp.views {
        let vg = view_geometry(inp, view);
        let d = shifts[view];
        if d.abs() < 1e-9 { continue; }
        let row: Vec<f64> = sino[view * inp.rays..(view + 1) * inp.rays].to_vec();
        let trow: Vec<bool> = trace[view * inp.rays..(view + 1) * inp.rays].to_vec();
        for ray in 0..inp.rays {
            // Shift in detector-index coordinates: parallel ds
            // directly; fan dgamma = ds / (D cos gamma) per ray.
            let step_s = if inp.geometry == 0 {
                vg.det_step
            } else {
                FAN_D * vg.det[ray].cos() * vg.det_step
            };
            let pos = ray as f64 + d / step_s;
            let i0 = pos.floor() as i32;
            let f = pos - i0 as f64;
            let get = |i: i32| -> f64 {
                if i < 0 || i >= inp.rays as i32 { 0.0 } else { row[i as usize] }
            };
            sino[view * inp.rays + ray] = get(i0) * (1.0 - f) + get(i0 + 1) * f;
            let ti = pos.round() as i32;
            trace[view * inp.rays + ray] =
                ti >= 0 && ti < inp.rays as i32 && trow[ti as usize];
        }
    }
}

/// Model-based beam-hardening correction. Water-only polynomial BHC
/// cannot fix rays that crossed bone (much stronger hardening), which
/// is what darkens the brain inside the skull. So: reconstruct once,
/// segment bone/metal, forward-project to get each ray's bone path,
/// then solve per ray for the water path that reproduces the measured
/// p under the true spectrum, and rewrite p on the reference scale.
/// (Clinical systems do polynomial BHC + bone correction; this is the
/// same idea with the spectrum model explicit.)
fn apply_bhc(inp: &Input, sino: &mut [f64]) {
    if inp.mono { return; }
    // Prior segmentation from a quick FBP.
    let mut prior_inp = inp.clone();
    prior_inp.method = 0;
    prior_inp.filter = 2;
    prior_inp.views_used = 0;
    let prior = recon::fbp(&prior_inp, sino);
    // Bone mask image: 1.9 (typical bone mu_rel) where bone/metal is,
    // else 0. Forward projection / MU_REF = mu_rel-weighted bone path.
    let bone_img: Vec<f64> = prior.iter()
        .map(|v| if *v > 1.35 { 1.9 } else { 0.0 })
        .collect();
    let bone_img = recon::blur3(&bone_img, inp.grid);
    let bone_sino = recon::forward_project(inp, &bone_img);

    let (energies, weights) = spectrum(inp.kvp);
    let mut mu_w = [0.0; 9];
    let mut mu_b = [0.0; 9];
    for b in 0..9 {
        mu_w[b] = mu_water(energies[b]);
        mu_b[b] = MU_REF * material_ratio(MAT_BONE, energies[b]);
    }
    for idx in 0..sino.len() {
        let p_meas = sino[idx];
        // Metal / photon-starved rays: BHC model does not apply.
        if p_meas <= 0.0 || p_meas > 6.0 { continue; }
        // Cap bone path: metal segmented as bone would otherwise
        // claim an absurd bone thickness.
        let bone_path = (bone_sino[idx] / MU_REF).min(6.0); // mu_rel * cm
        // Solve -ln sum_E w_E exp(-mu_w(E) Lw - mu_b(E) bone_path)
        //       = p_meas   for Lw >= 0 by bisection.
        let p_model = |lw: f64| -> f64 {
            let mut t = 0.0;
            for b in 0..9 {
                if weights[b] > 0.0 {
                    t += weights[b] * (-mu_w[b] * lw - mu_b[b] * bone_path).exp();
                }
            }
            -t.ln()
        };
        if p_model(0.0) >= p_meas {
            // Bone alone over-explains the ray (segmentation error);
            // leave a small water path.
            sino[idx] = MU_REF * bone_path;
            continue;
        }
        let (mut lo, mut hi) = (0.0f64, 40.0f64);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if p_model(mid) < p_meas { lo = mid; } else { hi = mid; }
        }
        let lw = 0.5 * (lo + hi);
        let p_corr = MU_REF * (lw + bone_path);
        sino[idx] = p_meas + 0.9 * (p_corr - p_meas);
    }
}

/// Normalized metal-artifact reduction (NMAR, Meyer et al.):
/// reconstruct once, replace metal/bone voxels by tissue to make a
/// prior image, forward-project it, divide the measured sinogram by
/// the prior sinogram, interpolate the (now flat) normalized data
/// across the metal trace, then multiply back. Much better than plain
/// interpolation when anatomy crosses the trace. The metal trace is
/// known analytically here; clinical MAR segments it from the image.
fn apply_nmar(inp: &Input, sino: &mut [f64], trace: &[bool]) -> Vec<(usize, f64)> {
    if !trace.iter().any(|t| *t) { return Vec::new(); }
    // Prior image from a quick FBP (all views, Shepp-Logan filter).
    let mut prior_inp = inp.clone();
    prior_inp.method = 0;
    prior_inp.filter = 2;
    prior_inp.views_used = 0;
    let mut prior = recon::fbp(&prior_inp, sino);
    // Metal voxels (mu_rel >> bone) are reinserted after the final
    // reconstruction, as in clinical MAR — otherwise the implant
    // itself vanishes from the image.
    let metal_voxels: Vec<(usize, f64)> = prior.iter().enumerate()
        .filter(|(_, v)| **v > 4.5)
        .map(|(i, v)| (i, *v))
        .collect();
    // Segment the prior into nominal tissue classes: the raw recon's
    // streaks must not be baked into the prior sinogram.
    for v in prior.iter_mut() {
        *v = if *v > 4.5 {
            1.0 // metal -> water-equivalent
        } else if *v > 1.35 {
            1.9 // bone
        } else if *v > 0.55 {
            1.0 // soft tissue
        } else if *v > 0.15 {
            0.35 // lung / fat
        } else {
            0.0 // air
        };
    }
    let prior = recon::blur3(&prior, inp.grid);
    let prior_sino = recon::forward_project(inp, &prior);

    let rays = inp.rays;
    for view in 0..inp.views {
        let base = view * rays;
        let mut mask = vec![false; rays];
        for i in 0..rays {
            if trace[base + i] {
                for k in i.saturating_sub(1)..=(i + 1).min(rays - 1) {
                    mask[k] = true;
                }
            }
        }
        // Normalized sinogram outside the trace.
        let norm_row: Vec<f64> = (0..rays).map(|i| {
            let pr = prior_sino[base + i];
            if pr > 0.05 { sino[base + i] / pr } else { 1.0 }
        }).collect();
        let norm = |i: usize| norm_row[i];
        let mut i = 0;
        while i < rays {
            if !mask[i] { i += 1; continue; }
            let start = i;
            while i < rays && mask[i] { i += 1; }
            let end = i;
            let left = if start > 0 { norm(start - 1) } else { 1.0 };
            let right = if end < rays { norm(end) } else { 1.0 };
            let span = (end - start + 1) as f64;
            for k in start..end {
                let f = (k - start + 1) as f64 / span;
                let n_interp = left * (1.0 - f) + right * f;
                sino[base + k] = n_interp * prior_sino[base + k].max(0.0);
            }
        }
    }
    metal_voxels
}

// ------------------------------------------------------------------ output
pub struct Output {
    pub input: Input,
    pub phantom_img: Vec<f64>, // HU, N*N
    pub recon_img: Vec<f64>,   // HU, N*N
    pub sinogram: Vec<f64>,    // p, views*rays (as reconstructed from)
    pub profile_recon: Vec<f64>,
    pub profile_true: Vec<f64>,
    pub spectrum_e: [f64; 9],
    pub spectrum_w: [f64; 9],
    pub filter_response: Vec<f64>, // 64, 0..Nyquist normalised shape
    pub rmse_curve: Vec<f64>,      // 50, -1 padding
    pub rmse_hu: f64,
    pub noise_hu: f64,
    pub cnr: f64,
    pub dose_mgy: f64,
    pub score: f64,
    pub streak_hu: f64,
    pub lesion_mean_hu: f64,
    pub background_mean_hu: f64,
    pub p_max: f64,
    pub min_transmission: f64,
    pub views_used_eff: usize,
    pub iterations_done: usize,
    pub edge_width_mm: f64,
    pub cupping_hu: f64,
    pub data_residual: f64,
    pub recon_min_hu: f64,
    pub recon_max_hu: f64,
    pub noise_theory_hu: f64,
    pub cnr_theory: f64,
    // --- v0.2 mode outputs (empty in standard mode) ---
    pub extra1: Vec<f64>,
    pub extra2: Vec<f64>,
    pub extra3: Vec<f64>,
    pub extra_w: [usize; 3], // widths of extra images (height = len/w)
    pub curve2: Vec<f64>,    // SSP (helical) / TACs (perfusion)
    pub aux: [f64; 8],       // mode-specific metrics (docs/MODEL.md)
    pub nz: usize,           // cone-beam slice count
    pub nt: usize,           // perfusion frame count
    /// Measurement circles of the CNR/noise metrics in image units:
    /// lesion x, y, r then background x, y, r (for UI overlays).
    pub rois: [f64; 6],
    /// Campaign scoring, attached when input.campaign_case >= 0.
    pub campaign: Option<campaign::CampaignResult>,
}

pub fn roi_stats(img_hu: &[f64], n: usize, cx: f64, cy: f64, r: f64) -> (f64, f64) {
    let h = 2.0 / n as f64;
    let mut vals = Vec::new();
    for j in 0..n {
        let y = 1.0 - (j as f64 + 0.5) * h;
        for i in 0..n {
            let x = -1.0 + (i as f64 + 0.5) * h;
            if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r {
                vals.push(img_hu[j * n + i]);
            }
        }
    }
    if vals.is_empty() { return (0.0, 0.0); }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
    (mean, var.sqrt())
}

pub fn simulate(raw: &Input) -> Output {
    let inp = raw.clone().clamped();
    if inp.campaign_case >= 0 {
        // Campaign: core forces the case's patient factors onto the
        // player's protocol, simulates, then scores it. Charged
        // dose (prospective for cardiac) replaces the reported dose
        // so every surface shows what the shift budget is charged.
        let case_id = inp.campaign_case as usize;
        let applied = campaign::apply_case(case_id, &inp);
        let mut out = simulate(&applied);
        let result = campaign::score_case(case_id, &out.input.clone(), &out);
        out.dose_mgy = result.dose_mgy;
        out.input.campaign_case = inp.campaign_case;
        out.campaign = Some(result);
        return out;
    }
    if inp.mode != 0 {
        // Settings a mode does not model must not change its dose:
        // lowering the kVp was a free dose cut in perfusion.
        let mut inp = inp;
        if matches!(inp.mode, 2 | 4 | 6 | 10) { inp.bowtie = 0.0; }
        if inp.mode == 4 { inp.kvp = 120.0; inp.mono = false; }
        return modes::simulate_mode(&inp);
    }
    let ph = phantom(inp.phantom);
    let truth_hu = rasterize(&ph, inp.grid);
    let acq = acquire(&inp, &ph);
    let (mu_img, rmse_curve_raw, residual, iters_done, sino, p_max, min_t,
         mocomp_amp) =
        pipeline_mu(&inp, acq, Some(&truth_hu));
    let mut out = build_output(&inp, &ph, truth_hu, mu_img, sino,
                 rmse_curve_raw, residual, iters_done);
    out.p_max = p_max;
    out.min_transmission = min_t;
    // Standard-mode aux: motion-compensation diagnostics.
    out.aux[0] = mocomp_amp;               // estimated motion amplitude, mm
    out.aux[1] = if inp.mocomp { 1.0 } else { 0.0 };
    out
}

/// Full 2D reconstruction pipeline for one acquisition: MAR, BHC,
/// FBP/SART/TV, water calibration, metal reinsertion. Returns
/// (mu_rel image, rmse curve, residual, iterations, sinogram used).
pub fn pipeline_mu(inp: &Input, mut acq: Acquisition,
                   truth_hu: Option<&[f64]>)
    -> (Vec<f64>, Vec<f64>, f64, usize, Vec<f64>, f64, f64, f64)
{
    // Motion compensation first: estimate per-view shifts from the
    // sinogram centre of mass and resample rows back to a static
    // object, so MAR/BHC/reconstruction see consistent data.
    // Parallel: COM residual vs the exact a cos+b sin law.
    // Fan: COM law is distorted by magnification/structure, so
    // subtract the COM of a forward-projected preliminary
    // reconstruction (static structure cancels, motion remains).
    let mocomp_amp = if inp.mocomp {
        if inp.geometry == 1 {
            // Two passes: after the first correction the preliminary
            // image is sharper, so the second COM difference is a
            // cleaner motion estimate.
            let mut total_amp = 0.0;
            for _ in 0..2 {
                let prelim = recon::fbp(inp, &acq.sino);
                let synth = recon::forward_project(inp, &prelim);
                let (shifts, amp) =
                    estimate_motion_shifts_diff(inp, &acq.sino, &synth);
                shift_sinogram(inp, &mut acq.sino,
                               &mut acq.metal_trace, &shifts);
                total_amp += amp;
            }
            total_amp
        } else {
            let (shifts, amp) = estimate_motion_shifts(inp, &acq.sino);
            shift_sinogram(inp, &mut acq.sino, &mut acq.metal_trace, &shifts);
            amp
        }
    } else {
        0.0
    };
    // MAR first: BHC's bone segmentation is far cleaner once metal
    // streaks are gone.
    let metal_voxels = if inp.mar {
        apply_nmar(inp, &mut acq.sino, &acq.metal_trace)
    } else {
        Vec::new()
    };
    if inp.bhc {
        apply_bhc(inp, &mut acq.sino);
    }
    // Water calibration: polychromatic data reconstructs on the
    // spectrum's effective-mu scale; divide by the factor a 12 cm
    // water path would produce so water reads ~0 HU (BHC already
    // maps onto the reference scale, so it skips this). Mono data
    // at energy E calibrates by mu_water(E)/mu_water(65). Computed
    // before dispatch because method 4 (Learned PnP) denoises in
    // calibrated HU units — the units it was trained in — and
    // returns an already-calibrated image.
    // BHC is a no-op for monoenergetic data, which therefore still
    // needs its mu(E) calibration.
    let calib = if inp.bhc && !inp.mono { 1.0 } else { water_calibration(inp) };
    let (mut mu_img, rmse_curve_raw, residual, iters_done) = if inp.method == 4 {
        let r = recon::pnp(inp, &acq.sino, truth_hu, calib);
        (r.img, r.rmse_curve, r.residual, r.iterations_done)
    } else if inp.method == 3 {
        let r = recon::mbir(inp, &acq.sino, truth_hu, calib);
        (r.img, r.rmse_curve, r.residual, inp.iterations)
    } else if inp.method >= 1 {
        let r = recon::sart(inp, &acq.sino, truth_hu, calib);
        (r.img, r.rmse_curve, r.residual, inp.iterations)
    } else {
        (recon::fbp(inp, &acq.sino), Vec::new(), 0.0, 0)
    };
    if inp.method != 4 && (calib - 1.0).abs() > 1e-9 {
        for v in mu_img.iter_mut() { *v /= calib; }
    }
    for (idx, v) in &metal_voxels {
        if *idx < mu_img.len() { mu_img[*idx] = *v / calib; }
    }
    (mu_img, rmse_curve_raw, residual, iters_done, acq.sino,
     acq.p_max, acq.min_transmission, mocomp_amp)
}

/// Metrics + Output assembly shared by standard mode and the v0.2
/// modes (which then override dose/score/extras as needed).
#[allow(clippy::too_many_arguments)]
pub fn build_output(inp: &Input, ph: &Phantom, truth_hu: Vec<f64>,
                    mu_img: Vec<f64>, sinogram: Vec<f64>,
                    rmse_curve_raw: Vec<f64>, residual: f64,
                    iters_done: usize) -> Output {
    build_output_rois(inp, ph.lesion, ph.background, ph.cup_in,
                      ph.cup_out, truth_hu, mu_img, sinogram,
                      rmse_curve_raw, residual, iters_done)
}

/// build_output with explicit ROIs, for phantoms that are not one
/// of the static templates (the longitudinal-TCM stack slices).
#[allow(clippy::too_many_arguments)]
pub fn build_output_rois(inp: &Input,
                         lesion: (f64, f64, f64),
                         background: (f64, f64, f64),
                         cup_in: (f64, f64, f64),
                         cup_out: (f64, f64, f64),
                         truth_hu: Vec<f64>,
                         mu_img: Vec<f64>, sinogram: Vec<f64>,
                         rmse_curve_raw: Vec<f64>, residual: f64,
                         iters_done: usize) -> Output {
    let inp = inp.clone();
    let n = inp.grid;
    let p_max = sinogram.iter().cloned().fold(0.0f64, f64::max);
    let recon_hu: Vec<f64> = mu_img.iter().map(|m| 1000.0 * (m - 1.0)).collect();

    // Metrics
    let rmse = recon::rmse_hu(&mu_img, &truth_hu, n);
    let (lesion_mean, _ls) = roi_stats(&recon_hu, n, lesion.0, lesion.1, lesion.2);
    let (bg_mean, bg_std) = roi_stats(&recon_hu, n, background.0, background.1, background.2);
    let noise = bg_std;
    let cnr = if bg_std > 0.01 { (lesion_mean - bg_mean).abs() / bg_std } else { 0.0 };
    // Streak / artifact index: RMSE over soft-tissue voxels only
    // (truth HU in [-150, 150]) — where streaks, cupping and motion
    // actually destroy diagnostic value, undiluted by bone/air edges.
    let h = 2.0 / n as f64;
    let mut sq = 0.0;
    let mut cnt = 0usize;
    for j in 0..n {
        let y = 1.0 - (j as f64 + 0.5) * h;
        for i in 0..n {
            let x = -1.0 + (i as f64 + 0.5) * h;
            if x * x + y * y > 0.92 * 0.92 { continue; }
            let tru = truth_hu[j * n + i];
            if (-150.0..=150.0).contains(&tru) {
                let d = (recon_hu[j * n + i] - tru).clamp(-500.0, 500.0);
                sq += d * d;
                cnt += 1;
            }
        }
    }
    let streak = (sq / cnt.max(1) as f64).sqrt();
    // Cupping: inner minus outer soft-tissue ROI (beam hardening
    // makes the centre read low). The true difference is subtracted,
    // so real anatomy in either ROI does not count as cupping.
    let (cup_in_mean, _) = roi_stats(&recon_hu, n, cup_in.0, cup_in.1, cup_in.2);
    let (cup_out_mean, _) = roi_stats(&recon_hu, n, cup_out.0, cup_out.1, cup_out.2);
    let (cup_in_true, _) = roi_stats(&truth_hu, n, cup_in.0, cup_in.1, cup_in.2);
    let (cup_out_true, _) = roi_stats(&truth_hu, n, cup_out.0, cup_out.1, cup_out.2);
    let cupping = (cup_in_mean - cup_in_true) - (cup_out_mean - cup_out_true);
    // Edge width from the centre-row profile: (p95-p5 of the step) /
    // max gradient, in mm. Crude but comparative across filters.
    let mid = n / 2;
    let profile_recon: Vec<f64> = (0..n).map(|i| recon_hu[mid * n + i]).collect();
    let profile_true: Vec<f64> = (0..n).map(|i| truth_hu[mid * n + i]).collect();
    let mut max_grad = 0.0f64;
    for i in 1..n {
        let g = (profile_recon[i] - profile_recon[i - 1]).abs();
        if g > max_grad { max_grad = g; }
    }
    let mut sorted = profile_recon.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let step_hu = sorted[(n as f64 * 0.95) as usize] - sorted[(n as f64 * 0.05) as usize];
    let pixel_mm = 2.0 * UNIT_CM * 10.0 / n as f64;
    let edge_width_mm = if max_grad > 0.01 {
        (step_hu / max_grad * pixel_mm).min(50.0)
    } else { 50.0 };

    let dose = inp.dose_mgy();
    // Game score: image quality (RMSE + lesion CNR) minus dose penalty.
    let quality = 100.0 * (-rmse / 120.0).exp() * (0.55 + 0.45 * (cnr / 4.0).min(1.0));
    let dose_pen = 12.0 * (1.0 + dose / 15.0).log10();
    let score = (quality - dose_pen).clamp(0.0, 100.0);

    // Predicted noise at the background ROI: Poisson error propagation
    // through FBP. Iterative methods have no closed form; for them the
    // value is what FBP (Shepp-Logan, full cutoff) would give on the
    // same data, the yardstick for how much noise they remove.
    let calib = if inp.bhc && !inp.mono { 1.0 } else { water_calibration(&inp) };
    let fbp_inp = if inp.method == 0 { inp.clone() }
                  else { Input { filter: 2, cutoff: 1.0, ..inp.clone() } };
    let noise_theory = recon::fbp_noise_hu(&fbp_inp, &sinogram,
                                           background.0, background.1, calib);
    let (lesion_true, _) = roi_stats(&truth_hu, n, lesion.0, lesion.1, lesion.2);
    let (bg_true, _) = roi_stats(&truth_hu, n, background.0, background.1, background.2);
    let cnr_theory = if noise_theory > 0.01 {
        (lesion_true - bg_true).abs() / noise_theory
    } else { 0.0 };

    let (spectrum_e, spectrum_w) = if inp.mono {
        let mut w = [0.0; 9];
        w[3] = 1.0; // spike at 65 keV bin for display
        ([35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0, 110.0, 125.0], w)
    } else {
        spectrum(inp.kvp)
    };
    let filter_response: Vec<f64> = (0..64).map(|i| {
        let u = i as f64 / 63.0;
        if inp.filter == 0 { 0.0 } else { u * recon::apod(inp.filter, u / inp.cutoff) }
    }).collect();
    let mut rmse_curve = vec![-1.0; 50];
    for (i, v) in rmse_curve_raw.iter().take(50).enumerate() {
        rmse_curve[i] = *v;
    }
    let recon_min = recon_hu.iter().cloned().fold(f64::INFINITY, f64::min);
    let recon_max = recon_hu.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    Output {
        views_used_eff: if inp.views_used == 0 { inp.views } else { inp.views_used },
        input: inp,
        phantom_img: truth_hu,
        recon_img: recon_hu,
        sinogram,
        profile_recon,
        profile_true,
        spectrum_e,
        spectrum_w,
        filter_response,
        rmse_curve,
        rmse_hu: rmse,
        noise_hu: noise,
        cnr,
        dose_mgy: dose,
        score,
        streak_hu: streak,
        lesion_mean_hu: lesion_mean,
        background_mean_hu: bg_mean,
        p_max,
        min_transmission: (-p_max).exp(),
        iterations_done: iters_done,
        edge_width_mm,
        cupping_hu: cupping,
        data_residual: residual,
        recon_min_hu: recon_min,
        recon_max_hu: recon_max,
        noise_theory_hu: noise_theory,
        cnr_theory,
        extra1: Vec::new(), extra2: Vec::new(), extra3: Vec::new(),
        extra_w: [0; 3], curve2: Vec::new(), aux: [0.0; 8],
        nz: 0, nt: 0, campaign: None,
        rois: [lesion.0, lesion.1, lesion.2,
               background.0, background.1, background.2],
    }
}

/// Flat f64 layout shared by WASM and the desktop GUI JSON.
/// Header 64, then phantom, recon, sinogram, profiles, spectrum,
/// filter response, rmse curve. Indices documented in docs/MODEL.md.
pub fn flatten(out: &Output) -> Vec<f64> {
    let inp = &out.input;
    let mut v = vec![0.0; 64];
    v[0] = inp.phantom as f64;
    v[1] = inp.geometry as f64;
    v[2] = inp.method as f64;
    v[3] = inp.views as f64;
    v[4] = inp.rays as f64;
    v[5] = inp.grid as f64;
    v[6] = out.rmse_hu;
    v[7] = out.noise_hu;
    v[8] = out.cnr;
    v[9] = out.dose_mgy;
    v[10] = out.score;
    v[11] = out.streak_hu;
    v[12] = out.lesion_mean_hu;
    v[13] = out.background_mean_hu;
    v[14] = out.p_max;
    v[15] = out.min_transmission;
    v[16] = out.views_used_eff as f64;
    v[17] = out.iterations_done as f64;
    v[18] = inp.filter as f64;
    v[19] = inp.cutoff;
    v[20] = inp.kvp;
    v[21] = inp.log10_i0;
    v[22] = inp.motion_mm;
    v[23] = inp.range_deg;
    v[24] = if inp.mar { 1.0 } else { 0.0 };
    v[25] = if inp.bhc { 1.0 } else { 0.0 };
    v[26] = if inp.mono { 1.0 } else { 0.0 };
    v[27] = out.edge_width_mm;
    v[28] = out.cupping_hu;
    v[29] = out.data_residual;
    v[30] = out.recon_min_hu;
    v[31] = out.recon_max_hu;
    v[32] = inp.phantom as f64;
    v[33] = if out.dose_mgy > 0.01 { out.score / out.dose_mgy } else { 0.0 };
    v[34] = out.noise_theory_hu;
    v[35] = out.cnr_theory;
    // v0.2/v0.3 header extension (slots 36..63 were zero in v0.1)
    v[36] = inp.mode as f64;
    v[37] = out.nz as f64;
    v[38] = out.nt as f64;
    v[39] = out.extra1.len() as f64;
    v[40] = out.extra2.len() as f64;
    v[41] = out.extra3.len() as f64;
    v[42] = out.curve2.len() as f64;
    for k in 0..8 { v[43 + k] = out.aux[k]; }
    v[51] = 3.0; // flat layout version (v0.3: modes 5-7, MBIR, mocomp aux)
    v[52] = out.extra_w[0] as f64;
    v[53] = out.extra_w[1] as f64;
    v[54] = out.extra_w[2] as f64;
    // Campaign header extension (spare slots 55..63; -1 case = free
    // scan). Layout version stays 3: append-only, old readers ignore.
    v[55] = -1.0;
    if let Some(c) = &out.campaign {
        v[55] = c.case_id as f64;
        v[56] = c.grade as f64;
        v[57] = c.metric;
        v[58] = c.gate;
        v[59] = c.quality_ratio;
        v[60] = c.budget_mgy;
        v[61] = campaign::total_budget_mgy();
        v[62] = c.points;
        v[63] = c.metric2;
    }
    v.extend_from_slice(&out.phantom_img);
    v.extend_from_slice(&out.recon_img);
    // Always views * rays, so readers can find what follows it; modes
    // without a sinogram (perfusion) send zeros.
    v.extend_from_slice(&out.sinogram);
    v.resize(64 + out.phantom_img.len() + out.recon_img.len()
             + out.input.views * out.input.rays, 0.0);
    v.extend_from_slice(&out.profile_recon);
    v.extend_from_slice(&out.profile_true);
    v.extend_from_slice(&out.spectrum_e);
    v.extend_from_slice(&out.spectrum_w);
    v.extend_from_slice(&out.filter_response);
    v.extend_from_slice(&out.rmse_curve);
    // v0.2/v0.3 appended sections
    v.extend_from_slice(&out.extra1);
    v.extend_from_slice(&out.extra2);
    v.extend_from_slice(&out.extra3);
    v.extend_from_slice(&out.curve2);
    // v0.5 appended section
    v.extend_from_slice(&out.rois);
    v
}

pub fn to_json(out: &Output) -> String {
    use std::fmt::Write;
    let flat = flatten(out);
    let mut s = String::with_capacity(flat.len() * 8);
    s.push_str("{\"flat\":[");
    for (i, v) in flat.iter().enumerate() {
        if i > 0 { s.push(','); }
        if v.is_finite() {
            // Six significant digits: fixed decimals would quantise
            // small-valued maps (dark-field epsilon ~ 0.085 / cm).
            let a = v.abs();
            let digits = if a >= 1000.0 { 2 } else if a >= 1.0 { 4 } else { 7 };
            let _ = write!(s, "{:.*}", digits, v);
        } else {
            s.push('0');
        }
    }
    s.push_str("]}");
    s
}

// --------------------------------------------------------------- validation
pub struct Anchor {
    pub name: &'static str,
    pub model: f64,
    pub reference: &'static str,
    pub pass: bool,
}

fn anchor(name: &'static str, model: f64, reference: &'static str, pass: bool) -> Anchor {
    Anchor { name, model, reference, pass }
}

fn sim_with(f: impl Fn(&mut Input)) -> Output {
    let mut inp = Input::default();
    f(&mut inp);
    simulate(&inp)
}

/// Validation anchors: exact math first, then artifact magnitudes that
/// any honest CT simulator must reproduce.
pub fn validate() -> Vec<Anchor> {
    let mut out = Vec::new();

    // 1. Ray-tracer vs closed-form ellipse Radon transform, for a
    // single rotated ellipse (phantoms compose by painter's
    // algorithm, so the closed form applies per ellipse).
    let test_e = el(0.62, 0.38, 0.11, -0.07, 24.0, 1.37, MAT_SOFT);
    let mut max_err = 0.0f64;
    for ti in 0..37 {
        let theta = ti as f64 * PI / 37.0;
        let n = (theta.cos(), theta.sin());
        let d = (-theta.sin(), theta.cos());
        for si in 0..81 {
            let s = -1.0 + si as f64 * 0.025;
            let o = (s * n.0 - 1.6 * d.0, s * n.1 - 1.6 * d.1);
            let ray_sum = test_e.mu_rel * chord(&test_e, o, d);
            let closed = radon_ellipse_closed_form(&test_e, theta, s);
            max_err = max_err.max((ray_sum - closed).abs());
        }
    }
    out.push(anchor("ray-tracer vs closed-form Radon, max |err| (mu_rel*units)",
                    max_err, "< 1e-9", max_err < 1e-9));

    // 2. Noiseless mono FBP recovers Shepp-Logan.
    let clean = sim_with(|i| {
        i.phantom = 0; i.geometry = 0; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 320; i.filter = 1;
    });
    out.push(anchor("FBP noiseless mono Shepp-Logan RMSE (HU)",
                    clean.rmse_hu, "< 40 (thin skull ring dominates)",
                    clean.rmse_hu < 40.0));

    // 3. HU calibration on the disk: water ~0, bone insert ~+1200.
    let disk = sim_with(|i| {
        i.phantom = 3; i.geometry = 0; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 320; i.filter = 2;
    });
    let (water, _) = roi_stats(&disk.recon_img, disk.input.grid, 0.0, -0.62, 0.08);
    let (bone, _) = roi_stats(&disk.recon_img, disk.input.grid, 0.45, 0.0, 0.06);
    out.push(anchor("water HU (calibration disk)", water, "0 +/- 20", water.abs() < 20.0));
    out.push(anchor("bone insert HU", bone, "1200 +/- 150", (bone - 1200.0).abs() < 150.0));

    // 4. Fan-beam FBP comparable to parallel.
    let fan = sim_with(|i| {
        i.phantom = 0; i.geometry = 1; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 320; i.filter = 1;
    });
    out.push(anchor("fan FBP noiseless RMSE (HU)", fan.rmse_hu,
                    "< 1.6x parallel", fan.rmse_hu < 1.6 * clean.rmse_hu + 5.0));

    // 4b. Fan short scan (Parker weights): 220 deg ~ full scan.
    let short = sim_with(|i| {
        i.phantom = 1; i.geometry = 1; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 256; i.filter = 2; i.range_deg = 220.0;
    });
    let full360 = sim_with(|i| {
        i.phantom = 1; i.geometry = 1; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 256; i.filter = 2; i.range_deg = 360.0;
    });
    out.push(anchor("fan short-scan 220deg / 360deg RMSE",
                    short.rmse_hu / full360.rmse_hu.max(0.01),
                    "< 1.3", short.rmse_hu < 1.3 * full360.rmse_hu));

    // 5. Plain back-projection is far worse (the ramp filter matters).
    let bp = sim_with(|i| {
        i.phantom = 0; i.geometry = 0; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 320; i.filter = 0;
    });
    out.push(anchor("unfiltered BP RMSE / FBP RMSE", bp.rmse_hu / clean.rmse_hu,
                    "> 3", bp.rmse_hu > 3.0 * clean.rmse_hu));

    // 6. Noise ~ 1/sqrt(dose): I0 x100 -> noise /10. Measured by
    // seed-difference so deterministic ringing does not floor it.
    let noise_by_seed_diff = |log_i0: f64| -> f64 {
        let run = |seed: u64| sim_with(|i| {
            i.phantom = 3; i.geometry = 0; i.mono = true; i.log10_i0 = log_i0;
            i.views = 180; i.rays = 256; i.filter = 1; i.seed = seed;
        });
        let a = run(7);
        let b = run(8);
        let diff: Vec<f64> = a.recon_img.iter().zip(&b.recon_img)
            .map(|(x, y)| x - y).collect();
        let (_m, sd) = roi_stats(&diff, a.input.grid, 0.54, -0.31, 0.07);
        sd / std::f64::consts::SQRT_2
    };
    let ratio = noise_by_seed_diff(4.0) / noise_by_seed_diff(6.0).max(0.01);
    out.push(anchor("noise ratio I0=1e4 vs 1e6 (expect ~10)", ratio,
                    "7..14", (7.0..14.0).contains(&ratio)));

    // 7. Hann filter: less noise, wider edge than Ram-Lak.
    let hann = sim_with(|i| {
        i.phantom = 3; i.geometry = 0; i.mono = true; i.log10_i0 = 5.0;
        i.views = 180; i.rays = 256; i.filter = 3; i.seed = 7;
    });
    let ramlak = sim_with(|i| {
        i.phantom = 3; i.geometry = 0; i.mono = true; i.log10_i0 = 5.0;
        i.views = 180; i.rays = 256; i.filter = 1; i.seed = 7;
    });
    out.push(anchor("Hann/Ram-Lak noise ratio", hann.noise_hu / ramlak.noise_hu.max(0.01),
                    "< 0.8", hann.noise_hu < 0.8 * ramlak.noise_hu));

    // 8. Sparse views streak.
    let sparse = sim_with(|i| {
        i.phantom = 1; i.geometry = 0; i.mono = true; i.log10_i0 = 8.0;
        i.views = 36; i.rays = 256; i.filter = 2;
    });
    let dense = sim_with(|i| {
        i.phantom = 1; i.geometry = 0; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 256; i.filter = 2;
    });
    out.push(anchor("streak index 36 vs 360 views (HU)", sparse.streak_hu,
                    "> 2x dense", sparse.streak_hu > 2.0 * dense.streak_hu));

    // 9. Beam hardening cupping + correction.
    let cup = sim_with(|i| {
        i.phantom = 3; i.geometry = 0; i.mono = false; i.kvp = 100.0;
        i.log10_i0 = 8.0; i.views = 360; i.rays = 320; i.filter = 2;
    });
    let cup_fixed = sim_with(|i| {
        i.phantom = 3; i.geometry = 0; i.mono = false; i.kvp = 100.0;
        i.log10_i0 = 8.0; i.views = 360; i.rays = 320; i.filter = 2; i.bhc = true;
    });
    out.push(anchor("cupping, polychromatic disk (HU)", cup.cupping_hu,
                    "< -8", cup.cupping_hu < -8.0));
    out.push(anchor("cupping after BHC (HU)", cup_fixed.cupping_hu,
                    "|x| < half of uncorrected",
                    cup_fixed.cupping_hu.abs() < 0.5 * cup.cupping_hu.abs()));

    // 10. Metal streaks + MAR.
    let metal = sim_with(|i| {
        i.phantom = 4; i.geometry = 1; i.mono = false; i.log10_i0 = 5.3;
        i.views = 360; i.rays = 256; i.filter = 2;
    });
    let metal_mar = sim_with(|i| {
        i.phantom = 4; i.geometry = 1; i.mono = false; i.log10_i0 = 5.3;
        i.views = 360; i.rays = 256; i.filter = 2; i.mar = true;
    });
    out.push(anchor("metal streak index (HU)", metal.streak_hu, "> 25", metal.streak_hu > 25.0));
    out.push(anchor("streak after MAR / before", metal_mar.streak_hu / metal.streak_hu.max(0.01),
                    "< 0.9", metal_mar.streak_hu < 0.9 * metal.streak_hu));

    // 11. Motion hurts.
    let still = sim_with(|i| {
        i.phantom = 1; i.geometry = 1; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 256; i.filter = 2;
    });
    let moving = sim_with(|i| {
        i.phantom = 1; i.geometry = 1; i.mono = true; i.log10_i0 = 8.0;
        i.views = 360; i.rays = 256; i.filter = 2;
        i.motion_mm = 5.0; i.motion_type = 1;
    });
    out.push(anchor("RMSE 5mm drift / still", moving.rmse_hu / still.rmse_hu.max(0.01),
                    "> 1.5", moving.rmse_hu > 1.5 * still.rmse_hu));

    // 12. Limited angle hurts.
    let limited = sim_with(|i| {
        i.phantom = 1; i.geometry = 0; i.mono = true; i.log10_i0 = 8.0;
        i.views = 180; i.rays = 256; i.filter = 2; i.range_deg = 120.0;
    });
    let full180 = sim_with(|i| {
        i.phantom = 1; i.geometry = 0; i.mono = true; i.log10_i0 = 8.0;
        i.views = 180; i.rays = 256; i.filter = 2; i.range_deg = 180.0;
    });
    out.push(anchor("RMSE 120deg / 180deg range", limited.rmse_hu / full180.rmse_hu.max(0.01),
                    "> 1.4", limited.rmse_hu > 1.4 * full180.rmse_hu));

    // 13. SART beats FBP at low dose / sparse views.
    let sart_low = sim_with(|i| {
        i.phantom = 1; i.geometry = 1; i.mono = false; i.log10_i0 = 4.3;
        i.views = 90; i.rays = 256; i.method = 1; i.iterations = 20; i.prior = 0.35; i.bhc = true;
    });
    let fbp_low = sim_with(|i| {
        i.phantom = 1; i.geometry = 1; i.mono = false; i.log10_i0 = 4.3;
        i.views = 90; i.rays = 256; i.method = 0; i.filter = 2; i.bhc = true;
    });
    out.push(anchor("SART/FBP RMSE at low dose, 90 views",
                    sart_low.rmse_hu / fbp_low.rmse_hu.max(0.01),
                    "< 0.85", sart_low.rmse_hu < 0.85 * fbp_low.rmse_hu));

    // 14. Poisson statistics: mean counts behind water disk ~ I0 e^-p.
    let mut rng = Rng::new(123);
    let lambda = 500.0;
    let mut mean = 0.0;
    for _ in 0..4000 { mean += rng.poisson(lambda); }
    mean /= 4000.0;
    out.push(anchor("Poisson mean (lambda=500)", mean, "500 +/- 4",
                    (mean - 500.0).abs() < 4.0));

    // 16. Dual-energy: iodine quantification, VMI accuracy, noise
    // amplification. (Iodine-map CNR does NOT beat single-energy CNR
    // at split dose in this model — decomposition noise ~2.4x; the
    // win is quantification and VMI contrast. See docs/MODEL.md.)
    let de_disk = sim_with(|i| {
        i.mode = 1; i.phantom = 3; i.log10_i0 = 8.0; i.views = 270;
    });
    let (iod_insert, _) = roi_stats(&de_disk.extra1, de_disk.input.grid,
                                    0.225, 0.390, 0.06);
    out.push(anchor("DE iodine insert recovered (mg/mL, truth 18)",
                    iod_insert, "18 +/- 15%",
                    (iod_insert - 18.0).abs() < 0.15 * 18.0));
    let de_head_clean = sim_with(|i| {
        i.mode = 1; i.phantom = 1; i.log10_i0 = 8.0; i.views = 270;
        i.vmi_kev = 70.0;
    });
    let mono70 = sim_with(|i| {
        i.phantom = 1; i.mono = true; i.mono_kev = 70.0;
        i.log10_i0 = 8.0; i.views = 270;
    });
    out.push(anchor("DE VMI70 lesion HU - mono70 lesion HU",
                    de_head_clean.lesion_mean_hu - mono70.lesion_mean_hu,
                    "|x| < 20 HU",
                    (de_head_clean.lesion_mean_hu - mono70.lesion_mean_hu).abs() < 20.0));
    let de_head = sim_with(|i| { i.mode = 1; i.phantom = 1; });
    out.push(anchor("DE tumour iodine at default dose (mg/mL, truth 3)",
                    de_head.aux[0], "3 +/- 25%",
                    (de_head.aux[0] - 3.0).abs() < 0.25 * 3.0));
    out.push(anchor("DE noise amplification measured / theory",
                    de_head.aux[3] / de_head.aux[4].max(0.01),
                    "1 +/- 0.25",
                    (de_head.aux[3] / de_head.aux[4].max(0.01) - 1.0).abs() < 0.25));
    let de_vmi40 = sim_with(|i| { i.mode = 1; i.phantom = 1; i.vmi_kev = 40.0; });
    out.push(anchor("DE VMI40 / VMI70 lesion HU (iodine boost)",
                    de_vmi40.lesion_mean_hu / de_head.lesion_mean_hu.max(1.0),
                    "> 1.4",
                    de_vmi40.lesion_mean_hu > 1.4 * de_head.lesion_mean_hu));

    // 17. Cone-beam FDK: exact in the central plane, Feldkamp
    // incompleteness off-plane (HU drop grows with |z|).
    let cone = sim_with(|i| {
        i.mode = 2; i.grid = 64; i.views = 120; i.rays = 144;
        i.mono = true; i.log10_i0 = 8.0; i.cone_deg = 10.0;
    });
    out.push(anchor("FDK centre-slice RMSE, noiseless mono (HU)",
                    cone.aux[0], "< 65", cone.aux[0] < 65.0));
    out.push(anchor("FDK sphere HU at z=0 (truth 350)",
                    cone.aux[3], "350 +/- 12%",
                    (cone.aux[3] - 350.0).abs() < 0.12 * 350.0));
    out.push(anchor("FDK sphere HU z=+0.35 / z=0 (off-plane drop)",
                    cone.aux[4] / cone.aux[3].max(1.0), "< 0.96",
                    cone.aux[4] < 0.96 * cone.aux[3]));
    out.push(anchor("FDK disc HU at z=+0.30 (truth 450)",
                    cone.aux[2], "< 0.65 x truth (Defrise artifact)",
                    cone.aux[2] < 0.65 * 450.0));

    // 18. TV (ASD-POCS) vs SART-blur-prior at sparse views, and
    // noiseless full-view behaviour.
    let tv_sparse = sim_with(|i| {
        i.phantom = 2; i.views = 45; i.grid = 96; i.method = 2;
        i.iterations = 15; i.prior = 0.5;
    });
    let sart_sparse = sim_with(|i| {
        i.phantom = 2; i.views = 45; i.grid = 96; i.method = 1;
        i.iterations = 15; i.prior = 0.35;
    });
    out.push(anchor("TV/SART-blur RMSE, thorax 45 views",
                    tv_sparse.rmse_hu / sart_sparse.rmse_hu.max(0.01),
                    "< 0.92",
                    tv_sparse.rmse_hu < 0.92 * sart_sparse.rmse_hu));
    out.push(anchor("TV edge width / SART-blur edge width, thorax 45 views",
                    tv_sparse.edge_width_mm / sart_sparse.edge_width_mm.max(0.01),
                    "< 0.9 (edges preserved)",
                    tv_sparse.edge_width_mm < 0.9 * sart_sparse.edge_width_mm));
    let tv_head45 = sim_with(|i| {
        i.phantom = 1; i.views = 45; i.grid = 96; i.method = 2;
        i.iterations = 15; i.prior = 0.5; i.bhc = true;
    });
    let fbp_head45 = sim_with(|i| {
        i.phantom = 1; i.views = 45; i.grid = 96; i.method = 0; i.bhc = true;
    });
    out.push(anchor("TV/FBP streak index, head 45 views",
                    tv_head45.streak_hu / fbp_head45.streak_hu.max(0.01),
                    "< 0.75",
                    tv_head45.streak_hu < 0.75 * fbp_head45.streak_hu));
    let tv_clean = sim_with(|i| {
        i.phantom = 1; i.mono = true; i.log10_i0 = 8.0; i.views = 360;
        i.grid = 96; i.method = 2; i.iterations = 5; i.prior = 0.3;
    });
    // Absolute limits, not ratios to FBP: a ratio also moves when FBP
    // itself gets better, which says nothing about TV or MBIR.
    out.push(anchor("TV RMSE, noiseless full view (HU, projector mismatch)",
                    tv_clean.rmse_hu, "< 80", tv_clean.rmse_hu < 80.0));

    // 19. Scatter shading + kernel correction; bowtie dose saving
    // at matched centre noise.
    let scat = sim_with(|i| {
        i.phantom = 3; i.mono = true; i.log10_i0 = 8.0; i.views = 270;
        i.scatter_frac = 0.3;
    });
    let scat_corr = sim_with(|i| {
        i.phantom = 3; i.mono = true; i.log10_i0 = 8.0; i.views = 270;
        i.scatter_frac = 0.3; i.scatter_corr = true;
    });
    let no_scat = sim_with(|i| {
        i.phantom = 3; i.mono = true; i.log10_i0 = 8.0; i.views = 270;
    });
    out.push(anchor("scatter RMSE / no-scatter RMSE (disk, frac 0.3)",
                    scat.rmse_hu / no_scat.rmse_hu.max(0.01), "> 1.8",
                    scat.rmse_hu > 1.8 * no_scat.rmse_hu));
    out.push(anchor("scatter-corrected RMSE / no-scatter RMSE",
                    scat_corr.rmse_hu / no_scat.rmse_hu.max(0.01), "< 1.3",
                    scat_corr.rmse_hu < 1.3 * no_scat.rmse_hu));
    let (centre_scat, _) = roi_stats(&scat.recon_img, scat.input.grid,
                                     0.0, 0.0, 0.06);
    let (centre_clean, _) = roi_stats(&no_scat.recon_img, no_scat.input.grid,
                                      0.0, 0.0, 0.06);
    out.push(anchor("scatter centre HU drop (disk)",
                    centre_clean - centre_scat, "> 20 HU",
                    centre_clean - centre_scat > 20.0));
    let bow = Input { bowtie: 0.7, ..Default::default() };
    out.push(anchor("bowtie dose factor at strength 0.7",
                    bow.dose_mgy() / Input::default().dose_mgy(),
                    "1 - 0.7/3 = 0.767",
                    (bow.dose_mgy() / Input::default().dose_mgy()
                        - (1.0 - 0.7 / 3.0)).abs() < 0.01));
    // Centre noise unchanged by bowtie (seed-difference, disk centre).
    let centre_noise = |bowtie: f64| -> f64 {
        let run = |seed: u64| sim_with(|i| {
            i.phantom = 3; i.log10_i0 = 5.0; i.views = 180;
            i.bowtie = bowtie; i.seed = seed;
        });
        let a = run(11);
        let b = run(12);
        let diff: Vec<f64> = a.recon_img.iter().zip(&b.recon_img)
            .map(|(x, y)| x - y).collect();
        let (_m, sd) = roi_stats(&diff, a.input.grid, 0.0, -0.30, 0.06);
        sd / std::f64::consts::SQRT_2
    };
    out.push(anchor("bowtie centre noise ratio (0.7 vs none)",
                    centre_noise(0.7) / centre_noise(0.0).max(0.01),
                    "1 +/- 0.2",
                    (centre_noise(0.7) / centre_noise(0.0).max(0.01) - 1.0).abs() < 0.2));

    // 20. Helical: SSP broadening, windmill vs pitch, over-ranging.
    out.push(anchor("SSP FWHM 180LI pitch 2 / pitch 0.5 (x slice width)",
                    modes::ssp_fwhm(2.0, 0) / modes::ssp_fwhm(0.5, 0),
                    "> 1.15",
                    modes::ssp_fwhm(2.0, 0) > 1.15 * modes::ssp_fwhm(0.5, 0)));
    out.push(anchor("SSP FWHM 360LI / 180LI at pitch 1",
                    modes::ssp_fwhm(1.0, 1) / modes::ssp_fwhm(1.0, 0),
                    "> 1.1",
                    modes::ssp_fwhm(1.0, 1) > 1.1 * modes::ssp_fwhm(1.0, 0)));
    let hel_lo = sim_with(|i| {
        i.mode = 3; i.grid = 96; i.views = 120; i.pitch = 0.5;
        i.slice_z = 0.30;
    });
    let hel_hi = sim_with(|i| {
        i.mode = 3; i.grid = 96; i.views = 120; i.pitch = 2.0;
        i.slice_z = 0.30;
    });
    out.push(anchor("helical windmill streak pitch 2 / 0.5 (disc slice)",
                    hel_hi.streak_hu / hel_lo.streak_hu.max(0.01),
                    "> 1.6",
                    hel_hi.streak_hu > 1.6 * hel_lo.streak_hu));
    out.push(anchor("helical over-ranging dose factor, pitch 2 180LI",
                    hel_hi.aux[2], "> 1.02", hel_hi.aux[2] > 1.02));
    let hel_centre = sim_with(|i| {
        i.mode = 3; i.grid = 96; i.views = 120; i.pitch = 1.0;
    });
    out.push(anchor("helical centre-slice RMSE, pitch 1 (HU)",
                    hel_centre.rmse_hu, "< 85", hel_centre.rmse_hu < 85.0));
    // The 350 HU sphere at (-0.35, 0.35) must be where the truth has
    // it: the slice used to be turned by 180 degrees.
    let (sphere, _) = roi_stats(&hel_centre.recon_img, 96, -0.35, 0.35, 0.045);
    out.push(anchor("helical sphere HU at its true position (truth 350)",
                    sphere, "350 +/- 20%", (sphere - 350.0).abs() < 70.0));

    // 21. Perfusion: deconvolution recovery + noise sensitivity.
    let perf_clean = sim_with(|i| { i.mode = 4; i.log10_i0 = 8.0; });
    let (truth_cbf_norm, _) = roi_stats(&perf_clean.phantom_img,
                                        perf_clean.input.grid,
                                        0.38, 0.25, 0.09);
    out.push(anchor("perfusion CBF normal ROI, noiseless (truth ROI)",
                    perf_clean.aux[0] / truth_cbf_norm.max(0.01),
                    "1 +/- 0.35",
                    (perf_clean.aux[0] / truth_cbf_norm.max(0.01) - 1.0).abs() < 0.35));
    out.push(anchor("perfusion CBF ratio isch/normal, noiseless",
                    perf_clean.aux[7], "< 0.45", perf_clean.aux[7] < 0.45));
    out.push(anchor("perfusion MTT isch / normal, noiseless",
                    perf_clean.aux[5] / perf_clean.aux[4].max(0.01),
                    "> 1.8",
                    perf_clean.aux[5] > 1.8 * perf_clean.aux[4]));
    out.push(anchor("perfusion MTT vs 60*CBV/CBF consistency",
                    perf_clean.aux[4]
                        / (60.0 * perf_clean.aux[2] / perf_clean.aux[0].max(0.01)),
                    "1 +/- 0.15",
                    (perf_clean.aux[4]
                        / (60.0 * perf_clean.aux[2] / perf_clean.aux[0].max(0.01))
                        - 1.0).abs() < 0.15));
    let perf_low = sim_with(|i| { i.mode = 4; i.log10_i0 = 4.3; });
    let perf_std = sim_with(|i| { i.mode = 4; });
    out.push(anchor("perfusion CBF ratio low-dose minus standard dose",
                    perf_low.aux[7] - perf_std.aux[7],
                    "> 0.12 (noise washes out the deficit)",
                    perf_low.aux[7] - perf_std.aux[7] > 0.12));

    // 22. Photon-counting + K-edge: quantification, separation,
    // optimal weighting vs EID, detector-physics degradation.
    let pcd_clean = sim_with(|i| {
        i.mode = 5; i.phantom = 5; i.log10_i0 = 8.0;
    });
    out.push(anchor("PCD gadolinium insert recovered (mg/mL, truth 18)",
                    pcd_clean.aux[1], "18 +/- 15%",
                    (pcd_clean.aux[1] - 18.0).abs() < 0.15 * 18.0));
    out.push(anchor("PCD iodine insert recovered (mg/mL, truth 18)",
                    pcd_clean.aux[0], "18 +/- 20%",
                    (pcd_clean.aux[0] - 18.0).abs() < 0.20 * 18.0));
    out.push(anchor("PCD Gd cross-talk at iodine insert (mg/mL)",
                    pcd_clean.aux[6], "< 2.7 (15% of insert)",
                    pcd_clean.aux[6] < 2.7));
    out.push(anchor("PCD iodine cross-talk at Gd insert (mg/mL)",
                    pcd_clean.aux[7], "< 1.0",
                    pcd_clean.aux[7].abs() < 1.0));
    let pcd_head = sim_with(|i| { i.mode = 5; i.phantom = 1; });
    out.push(anchor("PCD optimal-weighting CNR / EID CNR (head, matched dose)",
                    pcd_head.aux[2] / pcd_head.aux[3].max(0.01),
                    "> 1.05",
                    pcd_head.aux[2] > 1.05 * pcd_head.aux[3]));
    let pcd_cs = sim_with(|i| {
        i.mode = 5; i.phantom = 5; i.charge_sharing = 0.3;
    });
    let pcd_spec = sim_with(|i| { i.mode = 5; i.phantom = 5; });
    out.push(anchor("PCD iodine recovery, charge sharing 0.3 / clean",
                    pcd_cs.aux[0] / pcd_spec.aux[0].max(0.01),
                    "< 0.7 (spectral distortion bias)",
                    pcd_cs.aux[0] < 0.7 * pcd_spec.aux[0]));
    let pcd_pile = sim_with(|i| {
        i.mode = 5; i.phantom = 5; i.pileup = 0.5;
    });
    out.push(anchor("PCD RMSE pileup 0.5 / clean",
                    pcd_pile.rmse_hu / pcd_spec.rmse_hu.max(0.01),
                    "> 1.15",
                    pcd_pile.rmse_hu > 1.15 * pcd_spec.rmse_hu));

    // 23. MBIR: full-data noiseless vs FBP (the TV failure fixed),
    // low-dose sparse vs FBP and TV.
    let mbir_clean = sim_with(|i| {
        i.phantom = 1; i.mono = true; i.log10_i0 = 8.0; i.views = 360;
        i.grid = 96; i.method = 3; i.iterations = 15; i.prior = 0.15;
    });
    out.push(anchor("MBIR RMSE, noiseless full view (HU)",
                    mbir_clean.rmse_hu, "< 50", mbir_clean.rmse_hu < 50.0));
    let mbir_low = sim_with(|i| {
        i.phantom = 1; i.grid = 96; i.log10_i0 = 4.3; i.views = 90;
        i.bhc = true; i.method = 3; i.iterations = 10; i.prior = 0.3;
    });
    let fbp_low96 = sim_with(|i| {
        i.phantom = 1; i.grid = 96; i.log10_i0 = 4.3; i.views = 90;
        i.bhc = true; i.method = 0;
    });
    let tv_low96 = sim_with(|i| {
        i.phantom = 1; i.grid = 96; i.log10_i0 = 4.3; i.views = 90;
        i.bhc = true; i.method = 2; i.iterations = 15; i.prior = 0.5;
    });
    out.push(anchor("MBIR/FBP RMSE, low dose 90 views + BHC",
                    mbir_low.rmse_hu / fbp_low96.rmse_hu.max(0.01),
                    "< 0.85",
                    mbir_low.rmse_hu < 0.85 * fbp_low96.rmse_hu));
    out.push(anchor("MBIR/TV RMSE, low dose 90 views + BHC",
                    mbir_low.rmse_hu / tv_low96.rmse_hu.max(0.01),
                    "< 0.85",
                    mbir_low.rmse_hu < 0.85 * tv_low96.rmse_hu));

    // 24. Cardiac gating + calcium scoring.
    let card = sim_with(|i| { i.mode = 6; i.views = 360; });
    out.push(anchor("cardiac Agatston gated / truth",
                    card.aux[0] / card.aux[1].max(0.01),
                    "1 +/- 0.2",
                    (card.aux[0] / card.aux[1].max(0.01) - 1.0).abs() < 0.2));
    out.push(anchor("cardiac plaque peak HU gated / ungated",
                    card.aux[5] / card.aux[6].max(0.01),
                    "> 1.08 (motion blur removed)",
                    card.aux[5] > 1.08 * card.aux[6]));
    out.push(anchor("cardiac gated view fraction (width 0.15)",
                    card.aux[3] / (3.0 * 360.0),
                    "0.15 +/- 0.03",
                    (card.aux[3] / 1080.0 - 0.15).abs() < 0.03));
    out.push(anchor("cardiac Agatston ungated / gated",
                    card.aux[2] / card.aux[0].max(0.01),
                    "< 0.97 (ungated under-scores)",
                    card.aux[2] < 0.97 * card.aux[0]));

    // 25. Tube-current modulation: dose saving on the elliptical
    // pelvis, organ sparing, mA range.
    let tcm_pelvis = sim_with(|i| {
        i.mode = 7; i.phantom = 4; i.tcm_strength = 0.8;
    });
    out.push(anchor("TCM dose saving at matched noise (pelvis)",
                    tcm_pelvis.aux[2], "> 0.08",
                    tcm_pelvis.aux[2] > 0.08));
    let tcm_organ = sim_with(|i| {
        i.mode = 7; i.phantom = 2; i.tcm_strength = 0.5;
        i.organ_sparing = 1.0;
    });
    out.push(anchor("TCM organ dose proxy, sparing / fixed-mA",
                    tcm_organ.aux[3] / tcm_organ.aux[4].max(0.01),
                    "< 0.9",
                    tcm_organ.aux[3] < 0.9 * tcm_organ.aux[4]));
    out.push(anchor("TCM mA factor range (pelvis, strength 0.8)",
                    tcm_pelvis.aux[6] / tcm_pelvis.aux[5].max(0.01),
                    "> 3",
                    tcm_pelvis.aux[6] > 3.0 * tcm_pelvis.aux[5]));

    // 26. Motion compensation: amplitude estimate + RMSE recovery.
    // (Sudden jump is the documented failure case: fan COM-diff
    // estimate is misled by the double image; not anchored as pass.)
    let breath = sim_with(|i| {
        i.phantom = 1; i.motion_mm = 4.0; i.motion_type = 3;
    });
    let breath_comp = sim_with(|i| {
        i.phantom = 1; i.motion_mm = 4.0; i.motion_type = 3;
        i.mocomp = true;
    });
    let still_head = sim_with(|i| { i.phantom = 1; });
    out.push(anchor("mocomp estimated breathing amplitude (mm, truth 4)",
                    breath_comp.aux[0], "4 +/- 35%",
                    (breath_comp.aux[0] - 4.0).abs() < 0.35 * 4.0));
    let recovery = (breath.rmse_hu - breath_comp.rmse_hu)
        / (breath.rmse_hu - still_head.rmse_hu).max(0.01);
    out.push(anchor("mocomp RMSE recovery fraction (breathing, fan)",
                    recovery, "> 0.45", recovery > 0.45));
    let drift_comp = sim_with(|i| {
        i.phantom = 1; i.motion_mm = 5.0; i.motion_type = 1;
        i.mocomp = true;
    });
    let drift = sim_with(|i| {
        i.phantom = 1; i.motion_mm = 5.0; i.motion_type = 1;
    });
    out.push(anchor("mocomp RMSE drift compensated / uncompensated",
                    drift_comp.rmse_hu / drift.rmse_hu.max(0.01),
                    "< 0.85",
                    drift_comp.rmse_hu < 0.85 * drift.rmse_hu));

    // 27. DICOM round-trip + graceful rejection.
    {
        let n = 32usize;
        let img: Vec<f64> = (0..n * n)
            .map(|k| -1000.0 + (k % 2000) as f64).collect();
        let bytes = dicom::write_dicom(&img, n, 42, 40.0, 400.0, "anchor");
        let parsed = dicom::read_dicom(&bytes)
            .expect("own DICOM must parse");
        let max_err = parsed.hu.iter().zip(&img)
            .map(|(a, b)| (a - b.round()).abs())
            .fold(0.0f64, f64::max);
        out.push(anchor("DICOM round-trip max HU error", max_err,
                        "<= 0.5 (int16 quantisation)", max_err <= 0.5));
        out.push(anchor("DICOM preamble/DICM + rows/cols",
                        if &bytes[128..132] == b"DICM"
                            && parsed.rows == n && parsed.cols == n
                            && parsed.modality == "CT" { 1.0 } else { 0.0 },
                        "1", &bytes[128..132] == b"DICM"
                            && parsed.rows == n && parsed.cols == n));
        // Corrupt the transfer syntax UID to implicit VR
        // (1.2.840.10008.1.2) — reader must reject, not misread.
        let mut bad = bytes.clone();
        let ts = b"1.2.840.10008.1.2.1";
        if let Some(pos) = bad.windows(ts.len())
            .position(|w| w == ts)
        {
            bad[pos + ts.len() - 1] = b'2';
        }
        let rejected = dicom::read_dicom(&bad).is_err();
        out.push(anchor("DICOM non-explicit-LE transfer syntax rejected",
                        if rejected { 1.0 } else { 0.0 }, "1", rejected));
    }

    // 28. Protocol campaign calibration: reference policy passes
    // all 8 cases inside the total dose budget; naive min-dose
    // fails quality on most cases; naive max-dose busts the budget
    // (priced analytically - see campaign::protocol_dose). Both
    // extremes lose. Measured: reference 8/8 at 178.4/207 mGy
    // (min q 1.09), min-dose 0/8, max-dose 33x budget.
    {
        use campaign::Policy;
        let reference = campaign::run_campaign(Policy::Reference);
        let ref_passed = reference.iter().filter(|c| c.passed()).count();
        let ref_dose: f64 = reference.iter().map(|c| c.dose_mgy).sum();
        let ref_min_q = reference.iter().map(|c| c.quality_ratio)
            .fold(f64::INFINITY, f64::min);
        let budget = campaign::total_budget_mgy();
        out.push(anchor("campaign reference policy cases passed (of 8)",
                        ref_passed as f64, "8", ref_passed == 8));
        out.push(anchor("campaign reference dose / total budget",
                        ref_dose / budget, "< 0.95", ref_dose < 0.95 * budget));
        out.push(anchor("campaign reference min quality ratio",
                        ref_min_q, ">= 1.0", ref_min_q >= 1.0));
        let mindose = campaign::run_campaign(Policy::MinDose);
        let min_failed = mindose.iter().filter(|c| !c.passed()).count();
        out.push(anchor("campaign min-dose policy cases failed (of 8)",
                        min_failed as f64, ">= 6", min_failed >= 6));
        let max_dose: f64 = (0..campaign::N_CASES)
            .map(|id| campaign::protocol_dose(
                id, &campaign::policy_input(id, Policy::MaxDose)))
            .sum();
        out.push(anchor("campaign max-dose dose / total budget (analytic)",
                        max_dose / budget, "> 10", max_dose > 10.0 * budget));
        // Patient factors are forced by the core: a player protocol
        // that tries to still the child, slow the heart, swap the
        // phantom, go monoenergetic and re-roll the seed is overridden.
        let cheat = Input { phantom: 0, mono: true, motion_mm: 0.0,
                            motion_type: 0, heart_rate: 50.0, seed: 1,
                            grid: 64, ..Default::default() };
        let child = campaign::apply_case(4, &cheat);
        let heart = campaign::apply_case(2, &cheat);
        let forced = child.motion_mm == 4.0 && child.motion_type == 3
            && child.phantom == 1 && !child.mono && child.seed == 7004
            && child.grid == 128 && heart.heart_rate == 95.0
            && heart.mode == 6;
        out.push(anchor("campaign patient factors forced by core",
                        if forced { 1.0 } else { 0.0 }, "1", forced));
    }

    // 29. Phase-contrast / dark-field (mode 9, grating
    // interferometry, phenomenological): cartilage CNR advantage,
    // quantitative density + dark-field recovery, emphysema
    // microstructure effect at fixed absorption, and the
    // 1/(V0 sqrt(N)) noise scaling. Measured at defaults:
    // phase CNR 4.4 vs absorption 0.33 (ratio ~13), lung epsilon
    // 0.085 recovered, cartilage +6.4% vs +6.5% truth noiseless.
    {
        let phase_def = sim_with(|i| { i.mode = 9; });
        out.push(anchor("phase/absorption cartilage CNR ratio (default dose)",
                        phase_def.aux[2], "> 5",
                        phase_def.aux[2] > 5.0));
        let phase_clean = sim_with(|i| {
            i.mode = 9; i.log10_i0 = 8.0; i.views = 360; i.rays = 320;
        });
        out.push(anchor("dark-field lung epsilon recovered, noiseless (cm^-1)",
                        phase_clean.aux[3], "0.085 +/- 15%",
                        (phase_clean.aux[3] - phase_clean.aux[4]).abs()
                            < 0.15 * phase_clean.aux[4]));
        out.push(anchor("phase cartilage density recovered, noiseless (% vs water)",
                        phase_clean.aux[5], "+6.5 +/- 1.0",
                        (phase_clean.aux[5] - 6.5).abs() < 1.0));
        // Emphysema: alveolar destruction drops the dark-field
        // signal while absorption lung HU stays put (density held
        // fixed by construction; different seed so the HU bound is
        // a measurement, not an identity).
        let emph = sim_with(|i| {
            i.mode = 9; i.emphysema = 0.8; i.seed = 43;
        });
        out.push(anchor("dark-field lung epsilon, emphysema 0.8 / healthy",
                        emph.aux[3] / phase_def.aux[3].max(1e-6),
                        "< 0.55 (microstructure loss)",
                        emph.aux[3] < 0.55 * phase_def.aux[3]));
        out.push(anchor("lung absorption HU change, emphysema 0.8 (HU)",
                        emph.aux[7] - phase_def.aux[7], "|x| < 20 HU",
                        (emph.aux[7] - phase_def.aux[7]).abs() < 20.0));
        // Noise scaling: halving fringe visibility V0 doubles
        // phase and dark-field noise (sigma ~ 1/(V0 sqrt(N))).
        // Seed-difference std over a wide ROI (structure cancels).
        let grating_noise = |v0: f64| -> (f64, f64) {
            let run = |seed: u64| sim_with(|i| {
                i.mode = 9; i.grid = 96; i.grating_visibility = v0;
                i.seed = seed;
            });
            let a = run(101);
            let b = run(202);
            let diff = |x: &[f64], y: &[f64]| -> Vec<f64> {
                x.iter().zip(y).map(|(u, v)| u - v).collect()
            };
            let (_, sd_phase) = roi_stats(
                &diff(&a.extra1, &b.extra1), 96, 0.0, 0.30, 0.18);
            let (_, sd_dark) = roi_stats(
                &diff(&a.extra2, &b.extra2), 96, 0.0, 0.30, 0.18);
            (sd_phase / std::f64::consts::SQRT_2,
             sd_dark / std::f64::consts::SQRT_2)
        };
        let (phase_hi_v, dark_hi_v) = grating_noise(0.4);
        let (phase_lo_v, dark_lo_v) = grating_noise(0.2);
        let ratio_phase = phase_lo_v / phase_hi_v.max(1e-9);
        let ratio_dark = dark_lo_v / dark_hi_v.max(1e-9);
        out.push(anchor("grating noise ratio V0 0.2/0.4, min(phase, dark-field)",
                        ratio_phase.min(ratio_dark),
                        "both in 1.35..3.0 (expect ~2)",
                        (1.35..3.0).contains(&ratio_phase)
                            && (1.35..3.0).contains(&ratio_dark)));
    }


    // 30. Learned plug-and-play denoiser (method 4): in-
    // distribution gain vs FBP and MBIR, data-consistency value
    // where FBP is inconsistent, out-of-distribution failure on
    // metal (never in training), determinism, weights provenance.
    // Measured (head, I0=10^4.3, 180 views, grid 128): FBP RMSE
    // 65.8 / noise 45.6 HU; PnP x3 RMSE 41.3 / noise 6.1; MBIR
    // x10 RMSE 66.2 (53.2 with BHC — still above PnP). Limited
    // angle 120 deg: PnP x1 462 -> x4 352 HU. Pelvis metal ROI
    // 5454 HU (FBP) -> 1514 (PnP x1, input clamp + never trained
    // on metal); near-metal lesion contrast with MAR+BHC
    // 35 HU (FBP) -> 17 HU (PnP x4) even as CNR rises on noise.
    {
        let pnp_low = sim_with(|i| {
            i.phantom = 1; i.log10_i0 = 4.3; i.method = 4;
            i.iterations = 3; i.prior = 0.3;
        });
        let fbp_low = sim_with(|i| {
            i.phantom = 1; i.log10_i0 = 4.3; i.method = 0;
        });
        out.push(anchor("Learned PnP/FBP RMSE, head low dose",
                        pnp_low.rmse_hu / fbp_low.rmse_hu.max(0.01),
                        "< 0.75",
                        pnp_low.rmse_hu < 0.75 * fbp_low.rmse_hu));
        out.push(anchor("Learned PnP/FBP background noise, head low dose",
                        pnp_low.noise_hu / fbp_low.noise_hu.max(0.01),
                        "< 0.3",
                        pnp_low.noise_hu < 0.3 * fbp_low.noise_hu));
        let mbir_low128 = sim_with(|i| {
            i.phantom = 1; i.log10_i0 = 4.3; i.method = 3;
            i.iterations = 10; i.prior = 0.3;
        });
        out.push(anchor("Learned PnP/MBIR RMSE, head low dose matched",
                        pnp_low.rmse_hu / mbir_low128.rmse_hu.max(0.01),
                        "< 0.8 (learned prior wins in-distribution)",
                        pnp_low.rmse_hu < 0.8 * mbir_low128.rmse_hu));
        // Data-consistency rounds earn their keep only where the
        // FBP start is inconsistent with the data (limited angle);
        // at full data 1 round (post-denoise) has the best RMSE.
        let la1 = sim_with(|i| {
            i.phantom = 1; i.range_deg = 120.0; i.views = 90;
            i.method = 4; i.iterations = 1; i.prior = 0.3;
        });
        let la4 = sim_with(|i| {
            i.phantom = 1; i.range_deg = 120.0; i.views = 90;
            i.method = 4; i.iterations = 4; i.prior = 0.3;
        });
        out.push(anchor("Learned PnP x4/x1 RMSE, limited angle 120 deg",
                        la4.rmse_hu / la1.rmse_hu.max(0.01),
                        "< 0.85 (DC rounds fix inconsistency)",
                        la4.rmse_hu < 0.85 * la1.rmse_hu));
        // Out of distribution: metal was never in training and
        // the net input clamps at 1500 HU, so the prosthesis is
        // partly erased toward bone-like values.
        let pelvis_fbp = sim_with(|i| { i.phantom = 4; i.method = 0; });
        let pelvis_pnp = sim_with(|i| {
            i.phantom = 4; i.method = 4; i.iterations = 1;
            i.prior = 0.3;
        });
        let (metal_fbp, _) = roi_stats(&pelvis_fbp.recon_img, 128,
                                       0.48, 0.02, 0.06);
        let (metal_pnp, _) = roi_stats(&pelvis_pnp.recon_img, 128,
                                       0.48, 0.02, 0.06);
        out.push(anchor("OOD metal ROI HU, PnP/FBP (prosthesis erased)",
                        metal_pnp / metal_fbp.max(1.0),
                        "< 0.45 (never trained on metal)",
                        metal_pnp < 0.45 * metal_fbp));
        // Even with MAR reinserting the metal, the near-metal
        // lesion (unseen configuration) loses half its contrast.
        let mar_fbp = sim_with(|i| {
            i.phantom = 4; i.method = 0; i.mar = true; i.bhc = true;
        });
        let mar_pnp = sim_with(|i| {
            i.phantom = 4; i.method = 4; i.iterations = 4;
            i.prior = 0.3; i.mar = true; i.bhc = true;
        });
        let contrast = |o: &Output| o.lesion_mean_hu - o.background_mean_hu;
        out.push(anchor("OOD near-metal lesion contrast, PnP/FBP (MAR+BHC)",
                        contrast(&mar_pnp) / contrast(&mar_fbp).max(0.01),
                        "< 0.7 (contrast erased, CNR still rises)",
                        contrast(&mar_pnp) < 0.7 * contrast(&mar_fbp)));
        // Deterministic inference + trained-weights provenance.
        let probe_mu: Vec<f64> = (0..48 * 48)
            .map(|k| 1.0 + 0.04 * ((k * 29 % 11) as f64 - 5.0)).collect();
        let d1 = cnn::denoise_mu(&probe_mu, 48);
        let d2 = cnn::denoise_mu(&probe_mu, 48);
        out.push(anchor("Learned denoiser deterministic (bit-identical)",
                        if d1 == d2 { 1.0 } else { 0.0 }, "1", d1 == d2));
        let (n_params, w_std) = cnn::weights_stats();
        let provenance = n_params == weights::PARAM_COUNT
            && weights::TRAIN_IMAGES >= 100 && weights::EPOCHS >= 8
            && weights::FINAL_VAL_LOSS < weights::FINAL_TRAIN_LOSS * 2.0
            && w_std > 0.05;
        out.push(anchor("CNN weights provenance (param count + weight std)",
                        w_std, "> 0.05, count/provenance match",
                        provenance));
    }


    // 31. 4D cone-beam + respiratory gating (mode 10): breathing
    // thorax, tumour sphere r = 11.25 mm moving +/-10 mm SI
    // (AP 0.35x), 6 phase bins, monoenergetic noiseless, grid 64
    // (3.9 mm voxels), 180 views (31 in the selected bin).
    // Measured: gated peak 50 HU (truth +50) vs ungated -97
    // (smear), centroid error 0.64 mm, excursion 18.9 mm vs 20
    // peak-to-peak, ITV/GTV 2.45 vs analytic swept-sphere
    // (capsule) ratio 2.41, static gated/ungated slice RMSE 2.26
    // (sparsity cost at matched total views), zero-amplitude
    // excursion 0.16 mm with gated/ungated peak 39/43 HU.
    {
        let resp = |amp: f64| sim_with(|i| {
            i.mode = 10; i.grid = 64; i.views = 180; i.rays = 96;
            i.mono = true; i.log10_i0 = 8.0; i.slice_z = 0.05;
            i.resp_amp_mm = amp; i.resp_bins = 6; i.resp_phase = 0.25;
        });
        let moving = resp(10.0);
        let still = resp(0.0);
        out.push(anchor("4D ungated tumour smear, gated-ungated peak (HU)",
                        moving.aux[3] - moving.aux[2], "> 80",
                        moving.aux[3] - moving.aux[2] > 80.0));
        out.push(anchor("4D measured centroid excursion, amp 10 mm (mm)",
                        moving.aux[1], "20 +/- 20% (peak-to-peak)",
                        (moving.aux[1] - 20.0).abs() < 4.0));
        out.push(anchor("4D gated centroid error vs truth (mm)",
                        moving.aux[0], "< 2 (voxel 3.9 mm)",
                        moving.aux[0] < 2.0));
        // Analytic motion envelope: sphere swept along the
        // peak-to-peak segment L = 2*A*sqrt(1+0.35^2) is a capsule,
        // volume ratio 1 + 3L/(4r) with A = 10, r = 11.25 mm.
        let l_seg = 2.0 * 10.0 * (1.0f64 + 0.35 * 0.35).sqrt();
        let capsule = 1.0 + 3.0 * l_seg / (4.0 * 11.25);
        out.push(anchor("4D ITV/GTV volume ratio vs swept-sphere capsule",
                        moving.aux[6], "capsule 2.41 +/- 25%",
                        (moving.aux[6] - capsule).abs() < 0.25 * capsule));
        out.push(anchor("4D sparsity cost, static gated/ungated RMSE",
                        still.aux[7], "> 1.4 (31 vs 180 views)",
                        still.aux[7] > 1.4));
        out.push(anchor("4D zero-amplitude control, excursion (mm)",
                        still.aux[1],
                        "< 1 and gated/ungated peak in 0.7..1.3",
                        still.aux[1] < 1.0
                            && (0.7..1.3).contains(
                                &(still.aux[3] / still.aux[2].max(1.0)))));
    }

    // 32. Longitudinal TCM + organ dose (mode 7 stack, 16 slices
    // head->pelvis, angular 0.4 / longitudinal 0.5, grid 64,
    // 120 views, 128 rays). Measured: mean slice noise fixed /
    // angular-only / full saving 1.4% / 2.8% at matched mean
    // noise, noise CV(z) 0.268 fixed -> 0.128 full, mA(z)
    // 0.44..1.39 (scout S(z) 1.99 neck .. 4.22 pelvis), organ
    // proxies full/fixed lens 0.365/0.363, thyroid 0.237/0.363,
    // breast 0.312/0.363; sparing 1.0 cuts the mean organ proxy
    // to ~0.80x at matched noise. Longitudinal 0 is the legacy
    // single-slice path exactly (pelvis saving 0.264, section 25).
    {
        let stack = sim_with(|i| {
            i.mode = 7; i.tcm_strength = 0.4; i.tcm_longitudinal = 0.5;
            i.grid = 64; i.views = 120; i.rays = 128;
        });
        let nz = stack.nz;
        let sum = &stack.curve2[5 * nz..5 * nz + 16];
        out.push(anchor("longitudinal TCM saving minus angular-only saving",
                        stack.aux[2] - sum[0], "> 0.005",
                        stack.aux[2] - sum[0] > 0.005));
        out.push(anchor("slice-noise CV(z), full TCM / fixed mA",
                        sum[4] / sum[2].max(0.01), "< 0.65",
                        sum[4] < 0.65 * sum[2]));
        let stack_spare = sim_with(|i| {
            i.mode = 7; i.tcm_strength = 0.4; i.tcm_longitudinal = 0.5;
            i.organ_sparing = 1.0;
            i.grid = 64; i.views = 120; i.rays = 128;
        });
        // Organ proxy at matched mean noise: proxy scales with
        // the dose factor (sigma_protocol/sigma_fixed)^2 needed
        // to match fixed-mA noise.
        let matched = |o: &Output|
            o.aux[3] * (o.aux[0] / o.aux[1].max(0.01)).powi(2);
        out.push(anchor("organ proxy sparing/no-sparing, matched noise",
                        matched(&stack_spare) / matched(&stack).max(0.01),
                        "< 0.9",
                        matched(&stack_spare) < 0.9 * matched(&stack)));
        out.push(anchor("stack mean mA renormalisation |mean-1|",
                        (sum[6] - 1.0).abs(), "< 1e-9",
                        (sum[6] - 1.0).abs() < 1e-9));
        out.push(anchor("longitudinal mA(z) range max/min (scout-driven)",
                        sum[12] / sum[11].max(0.01), "> 2",
                        sum[12] > 2.0 * sum[11]));
        out.push(anchor("longitudinal 0 = legacy angular TCM (pelvis saving)",
                        tcm_pelvis.aux[2], "0.222 +/- 0.02",
                        (tcm_pelvis.aux[2] - 0.222).abs() < 0.02));
    }

    // 15. Dose calibration point.
    let d = Input { log10_i0: (2.0e5f64).log10(), views: 360, kvp: 120.0, ..Default::default() }
        .dose_mgy();
    out.push(anchor("dose at calibration point (mGy)", d, "40", (d - 40.0).abs() < 0.1));

    // Quantitative accuracy and noise theory (v0.5.0). The disk is
    // noiseless, mono and calibrated, so any offset is a formula error.
    let quiet = |geometry: usize, range_deg: f64| sim_with(|i| {
        i.phantom = 3; i.geometry = geometry; i.range_deg = range_deg;
        i.mono = true; i.log10_i0 = 8.0; i.views = 360;
    });
    let worst_water = |o: &Output| [(0.0, -0.25), (0.0, 0.62), (0.62, 0.0),
                                    (0.0, -0.62), (-0.62, 0.0)].iter()
        .map(|&(x, y)| roi_stats(&o.recon_img, 128, x, y, 0.05).0.abs())
        .fold(0.0, f64::max);
    for (name, geometry, range) in [
        ("water error, parallel, worst of 5 ROIs (HU)", 0, 360.0),
        ("water error, fan 360 deg, worst of 5 ROIs (HU)", 1, 360.0),
        ("water error, fan short scan 220 deg, worst of 5 ROIs (HU)", 1, 220.0),
    ] {
        let e = worst_water(&quiet(geometry, range));
        out.push(anchor(name, e, "< 2", e < 2.0));
    }
    let mono_bhc = sim_with(|i| {
        i.phantom = 3; i.mono = true; i.mono_kev = 100.0; i.bhc = true;
        i.log10_i0 = 8.0;
    });
    let e = worst_water(&mono_bhc);
    out.push(anchor("water error, mono 100 keV with BHC on (HU)", e, "< 2", e < 2.0));
    // Predicted vs measured noise (pixel variance over seeds) across
    // geometry, cutoff, filter and detector pitch; nothing is fitted.
    let noise_ratio = |f: &dyn Fn(&mut Input)| -> f64 {
        let runs: Vec<Output> = (0..8).map(|seed| sim_with(|i| {
            i.phantom = 1; i.seed = 500 + seed; f(i);
        })).collect();
        let bg = phantom(1).background;
        let var: f64 = runs.chunks(2).map(|p| {
            let d: Vec<f64> = p[0].recon_img.iter().zip(&p[1].recon_img)
                .map(|(a, b)| a - b).collect();
            let (m, sd) = roi_stats(&d, runs[0].input.grid, bg.0, bg.1, bg.2);
            0.5 * (m * m + sd * sd)
        }).sum::<f64>() / 4.0;
        runs[0].noise_theory_hu / var.sqrt()
    };
    let ratios = [
        noise_ratio(&|i| i.geometry = 0),
        noise_ratio(&|i| i.geometry = 1),
        noise_ratio(&|i| i.cutoff = 0.5),
        noise_ratio(&|i| { i.filter = 3; i.rays = 128; }),
        noise_ratio(&|i| { i.range_deg = 220.0; i.bowtie = 0.7; }),
    ];
    let worst = ratios.iter().copied()
        .max_by(|a, b| a.ln().abs().total_cmp(&b.ln().abs())).unwrap();
    out.push(anchor("FBP noise theory / measured, worst of 5 protocols",
                    worst, "1 +/- 0.2", (worst - 1.0).abs() < 0.2));
    let pcd2 = sim_with(|i| { i.mode = 5; i.phantom = 5; i.pcd_bins = 2; });
    let miss = pcd2.aux[6].abs();
    out.push(anchor("PCD 2 bins, Gd cross-talk at iodine insert (mg/mL)",
                    miss, "3..36 (3 materials need 3 bins)",
                    miss > 3.0 && miss < 36.0));
    let at_pitch = |p: f64| sim_with(|i| { i.mode = 3; i.views = 90; i.pitch = p; });
    let (slow, fast) = (at_pitch(0.5), at_pitch(1.0));
    let r = slow.dose_mgy / fast.dose_mgy;
    out.push(anchor("helical dose pitch 0.5 / 1.0 (CTDIvol ~ 1/pitch)",
                    r, "1.95..2.0", (1.95..2.0).contains(&r)));

    out
}
