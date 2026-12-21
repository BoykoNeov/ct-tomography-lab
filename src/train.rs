//! Training the learned denoiser (method 4) with hand-written
//! backprop + Adam, zero crates. `ct train` regenerates
//! src/weights.rs; the shipped weights are the output of running
//! exactly this code with the default config (provenance header
//! in weights.rs, distribution documented in docs/MODEL.md).
//!
//! Training distribution (precise; this is what the net knows):
//! randomised ellipse phantoms at grid 128 — a body ellipse
//! (a 0.68-0.95, b 0.58-0.90, mu 0.92-1.00), optionally (p=0.35)
//! head-like (bone skull shell mu 1.75-2.05 + brain mu 1.00-1.05),
//! else an inner soft ellipse; optionally (p=0.55, non-head) a
//! lung pair (mu 0.22-0.42); plus 6-14 random blobs: soft
//! (mu 0.94-1.09, half of them low-contrast 1.0 +/- 0.015-0.06),
//! fat (0.87-0.95), bone (1.5-2.3), lung/air (0.0-0.35), semi-axes
//! log-uniform 0.03-0.28, centres within r<0.78. Materials are
//! ONLY soft/fat/bone/lung: NO metal, NO iodine/gadolinium, no
//! enhancing tumour — those are out-of-distribution at inference
//! and the anchors measure what that costs.
//! Acquisition per phantom (through the core's own acquire +
//! pipeline_mu FBP, so noise texture/cupping are the real ones):
//! fan p=0.75 else parallel, views in {60,90,120,180,180,240,360},
//! rays 224, log10 I0 uniform 4.0-5.7, kVp 90-140, mono p=0.15,
//! filter Shepp-Logan p=0.6 / Hann 0.2 / Ram-Lak 0.1 / cosine 0.1,
//! cutoff 0.8-1.0, BHC p=0.25 (polychromatic only). No motion,
//! scatter, bowtie, TCM or MAR. Target: clean phantom HU
//! (supersampled rasterisation), so the net learns denoise +
//! mild deblur toward truth, with the hallucination risk that
//! implies. Patches 48x48 in -> 40x40 residual out, random crop +
//! dihedral augmentation, MSE loss on HU/500.

use crate::cnn::{apply_net, mu_to_norm, Net, CLAMP_HI, CLAMP_LO, HALO};
use crate::{acquire_ellipses, pipeline_mu, rasterize_ellipses, Ellipse,
            Input, Rng, MAT_BONE, MAT_FAT, MAT_LUNG, MAT_SOFT};
use std::f64::consts::PI;
use std::time::Instant;

pub const GRID: usize = 128;
pub const PATCH_OUT: usize = 40;
pub const PATCH_IN: usize = PATCH_OUT + 2 * HALO;

#[derive(Clone)]
pub struct TrainConfig {
    pub seed: u64,
    pub train_images: usize,
    pub val_images: usize,
    pub epochs: usize,
    pub patches_per_epoch: usize,
    pub batch: usize,
    pub lr: f64,
    pub out_path: Option<String>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            seed: 12345,
            train_images: 192,
            val_images: 32,
            epochs: 16,
            patches_per_epoch: 1024,
            batch: 8,
            lr: 2.0e-3,
            out_path: Some("src/weights.rs".to_string()),
        }
    }
}

pub struct TrainReport {
    pub param_count: usize,
    pub gen_seconds: f64,
    pub train_seconds: f64,
    pub final_train_loss: f64, // MSE, (HU/500)^2
    pub final_val_loss: f64,
    pub val_fbp_rmse_hu: f64,
    pub val_denoised_rmse_hu: f64,
    pub epoch_train_loss: Vec<f64>,
    pub epoch_val_rmse_hu: Vec<f64>,
}

fn range(rng: &mut Rng, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * rng.uniform()
}

fn ell(a: f64, b: f64, x: f64, y: f64, phi_deg: f64, mu: f64,
       mat: usize) -> Ellipse {
    Ellipse { a, b, x, y, phi: phi_deg * PI / 180.0, mu_rel: mu, mat,
              base: 0.0, rho_rel: mu, epsilon: 0.0 }
}

/// One randomised training phantom (distribution in module docs).
fn random_phantom(rng: &mut Rng) -> Vec<Ellipse> {
    let mut els = Vec::new();
    let a = range(rng, 0.68, 0.95);
    let b = range(rng, 0.58, 0.90);
    let (cx, cy) = (range(rng, -0.05, 0.05), range(rng, -0.05, 0.05));
    let phi = range(rng, -15.0, 15.0);
    let mu = range(rng, 0.92, 1.00);
    els.push(ell(a, b, cx, cy, phi, mu,
                 if mu < 0.96 { MAT_FAT } else { MAT_SOFT }));
    let head_like = rng.uniform() < 0.35;
    if head_like {
        els.push(ell(a * 0.94, b * 0.94, cx, cy, phi,
                     range(rng, 1.75, 2.05), MAT_BONE));
        els.push(ell(a * 0.86, b * 0.86, cx, cy, phi,
                     range(rng, 1.00, 1.05), MAT_SOFT));
    } else {
        let s = range(rng, 0.80, 0.92);
        els.push(ell(a * s, b * s, cx, cy, phi,
                     range(rng, 0.97, 1.03), MAT_SOFT));
        if rng.uniform() < 0.55 {
            for side in [-1.0, 1.0] {
                let lx = side * range(rng, 0.28, 0.48);
                let ly = range(rng, -0.10, 0.15);
                let la = range(rng, 0.20, 0.34).min(0.92 - lx.abs());
                let lb = range(rng, 0.28, 0.44);
                els.push(ell(la, lb, lx, ly, -side * range(rng, 0.0, 20.0),
                             range(rng, 0.22, 0.42), MAT_LUNG));
            }
        }
    }
    let n_blobs = 6 + (rng.uniform() * 9.0) as usize; // 6..=14
    for _ in 0..n_blobs {
        let u = rng.uniform();
        let (mu, mat) = if u < 0.55 {
            if rng.uniform() < 0.5 {
                // Low-contrast soft blob near water.
                let d = range(rng, 0.015, 0.06)
                    * if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
                (1.0 + d, MAT_SOFT)
            } else {
                (range(rng, 0.94, 1.09), MAT_SOFT)
            }
        } else if u < 0.70 {
            (range(rng, 0.87, 0.95), MAT_FAT)
        } else if u < 0.90 {
            (range(rng, 1.5, 2.3), MAT_BONE)
        } else {
            (range(rng, 0.0, 0.35), MAT_LUNG)
        };
        let ba = (range(rng, 0.03f64.ln(), 0.28f64.ln())).exp();
        let bb = ba * range(rng, 0.45, 1.0);
        // Centre uniform in disk r<0.78.
        let r = 0.78 * rng.uniform().sqrt();
        let th = range(rng, 0.0, 2.0 * PI);
        els.push(ell(ba, bb, r * th.cos(), r * th.sin(),
                     range(rng, 0.0, 180.0), mu, mat));
    }
    els
}

/// One (noisy FBP input, clean target) pair, normalised HU/500,
/// input clamped to the inference clamp.
fn gen_pair(rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
    let els = random_phantom(rng);
    let mut inp = Input::default();
    inp.grid = GRID;
    inp.rays = 224;
    inp.geometry = if rng.uniform() < 0.75 { 1 } else { 0 };
    inp.views = [60usize, 90, 120, 180, 180, 240, 360]
        [(rng.uniform() * 7.0) as usize % 7];
    inp.log10_i0 = range(rng, 4.0, 5.7);
    inp.kvp = range(rng, 90.0, 140.0);
    inp.mono = rng.uniform() < 0.15;
    let fu = rng.uniform();
    inp.filter = if fu < 0.6 { 2 } else if fu < 0.8 { 3 }
                 else if fu < 0.9 { 1 } else { 4 };
    inp.cutoff = range(rng, 0.8, 1.0);
    inp.bhc = !inp.mono && rng.uniform() < 0.25;
    inp.method = 0;
    inp.seed = (rng.uniform() * 1.0e9) as u64 + 1;
    let acq = acquire_ellipses(&inp, &els);
    let (mu_img, ..) = pipeline_mu(&inp, acq, None);
    let input: Vec<f32> = mu_img.iter()
        .map(|&m| mu_to_norm(m).clamp(CLAMP_LO, CLAMP_HI)).collect();
    let clean_hu = rasterize_ellipses(&els, GRID);
    let clean: Vec<f32> = clean_hu.iter()
        .map(|&hu| (hu / 500.0) as f32).collect();
    (input, clean)
}

/// Dihedral transform (8 symmetries) of a square patch.
fn transform(p: &[f32], n: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n];
    for j in 0..n {
        for i in 0..n {
            let (mut a, mut b) = (j, i);
            if t & 1 != 0 { std::mem::swap(&mut a, &mut b); }
            if t & 2 != 0 { a = n - 1 - a; }
            if t & 4 != 0 { b = n - 1 - b; }
            out[j * n + i] = p[a * n + b];
        }
    }
    out
}

fn crop(img: &[f32], n: usize, top: usize, left: usize, size: usize)
    -> Vec<f32>
{
    let mut out = Vec::with_capacity(size * size);
    for j in 0..size {
        out.extend_from_slice(
            &img[(top + j) * n + left..(top + j) * n + left + size]);
    }
    out
}

/// Full-image val RMSE (HU) of input vs denoised, r<0.92 disk.
fn val_rmse(net: &Net, pairs: &[(Vec<f32>, Vec<f32>)]) -> (f64, f64) {
    let n = GRID;
    let h = 2.0 / n as f64;
    let (mut sq_in, mut sq_out, mut cnt) = (0.0f64, 0.0f64, 0usize);
    for (input, clean) in pairs {
        let denoised = apply_net(net, input, n);
        for j in 0..n {
            let y = 1.0 - (j as f64 + 0.5) * h;
            for i in 0..n {
                let x = -1.0 + (i as f64 + 0.5) * h;
                if x * x + y * y > 0.92 * 0.92 { continue; }
                let c = clean[j * n + i] as f64;
                sq_in += (input[j * n + i] as f64 - c).powi(2);
                sq_out += (denoised[j * n + i] as f64 - c).powi(2);
                cnt += 1;
            }
        }
    }
    let rmse = |sq: f64| (sq / cnt as f64).sqrt() * 500.0;
    (rmse(sq_in), rmse(sq_out))
}

struct Adam {
    mw: Vec<Vec<f32>>, vw: Vec<Vec<f32>>,
    mb: Vec<Vec<f32>>, vb: Vec<Vec<f32>>,
    step: usize,
}

impl Adam {
    fn new(net: &Net) -> Adam {
        Adam {
            mw: net.layers.iter().map(|l| vec![0.0; l.w.len()]).collect(),
            vw: net.layers.iter().map(|l| vec![0.0; l.w.len()]).collect(),
            mb: net.layers.iter().map(|l| vec![0.0; l.b.len()]).collect(),
            vb: net.layers.iter().map(|l| vec![0.0; l.b.len()]).collect(),
            step: 0,
        }
    }
    fn update(&mut self, net: &mut Net,
              grads: &[(Vec<f32>, Vec<f32>)], lr: f64) {
        self.step += 1;
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let upd = |param: &mut [f32], grad: &[f32],
                   m: &mut [f32], v: &mut [f32]| {
            for i in 0..param.len() {
                let g = grad[i] as f64;
                m[i] = (b1 * m[i] as f64 + (1.0 - b1) * g) as f32;
                v[i] = (b2 * v[i] as f64 + (1.0 - b2) * g * g) as f32;
                let mh = m[i] as f64 / bc1;
                let vh = v[i] as f64 / bc2;
                param[i] = (param[i] as f64
                    - lr * mh / (vh.sqrt() + eps)) as f32;
            }
        };
        for li in 0..net.layers.len() {
            upd(&mut net.layers[li].w, &grads[li].0,
                &mut self.mw[li], &mut self.vw[li]);
            upd(&mut net.layers[li].b, &grads[li].1,
                &mut self.mb[li], &mut self.vb[li]);
        }
    }
}

pub fn train(cfg: &TrainConfig) -> TrainReport {
    let t0 = Instant::now();
    let mut rng = Rng::new(cfg.seed);
    println!("generating {} train + {} val pairs (grid {}, core FBP)...",
             cfg.train_images, cfg.val_images, GRID);
    let train_pairs: Vec<_> = (0..cfg.train_images)
        .map(|_| gen_pair(&mut rng)).collect();
    // Held-out phantoms AND noise: val drawn after train from the
    // same seeded stream, never trained on.
    let val_pairs: Vec<_> = (0..cfg.val_images)
        .map(|_| gen_pair(&mut rng)).collect();
    let gen_seconds = t0.elapsed().as_secs_f64();
    println!("data generated in {:.1} s", gen_seconds);

    let c = crate::weights::CHANNELS;
    let mut net = Net::random(&[1, c, c, c, 1], &mut rng);
    let mut adam = Adam::new(&net);
    let steps_per_epoch = cfg.patches_per_epoch.div_ceil(cfg.batch);
    let total_steps = steps_per_epoch * cfg.epochs;
    let mut step = 0usize;
    let mut epoch_train_loss = Vec::new();
    let mut epoch_val_rmse = Vec::new();
    let (val_fbp0, val_den0) = val_rmse(&net, &val_pairs);
    println!("epoch 0 (untrained): val FBP RMSE {:.1} HU, denoised {:.1} HU",
             val_fbp0, val_den0);

    let t_train = Instant::now();
    for epoch in 0..cfg.epochs {
        let mut loss_sum = 0.0f64;
        let mut seen = 0usize;
        for _ in 0..steps_per_epoch {
            // Zero batch gradients.
            let mut acc: Vec<(Vec<f32>, Vec<f32>)> = net.layers.iter()
                .map(|l| (vec![0.0; l.w.len()], vec![0.0; l.b.len()]))
                .collect();
            for _ in 0..cfg.batch {
                let idx = (rng.uniform() * train_pairs.len() as f64) as usize
                    % train_pairs.len();
                let (input, clean) = &train_pairs[idx];
                let top = (rng.uniform()
                    * (GRID - PATCH_IN + 1) as f64) as usize;
                let left = (rng.uniform()
                    * (GRID - PATCH_IN + 1) as f64) as usize;
                let t = (rng.uniform() * 8.0) as usize % 8;
                let pin = transform(
                    &crop(input, GRID, top, left, PATCH_IN), PATCH_IN, t);
                let pclean = transform(
                    &crop(clean, GRID, top + HALO, left + HALO, PATCH_OUT),
                    PATCH_OUT, t);
                let pcentre = transform(
                    &crop(input, GRID, top + HALO, left + HALO, PATCH_OUT),
                    PATCH_OUT, t);
                let (residual, cache) =
                    net.forward_train(&pin, PATCH_IN, PATCH_IN);
                let npix = (PATCH_OUT * PATCH_OUT) as f64;
                let mut grad_out = vec![0.0f32; residual.len()];
                let mut loss = 0.0f64;
                for i in 0..residual.len() {
                    let target = pclean[i] - pcentre[i];
                    let d = residual[i] - target;
                    loss += (d as f64) * (d as f64);
                    grad_out[i] = (2.0 * d as f64 / npix) as f32;
                }
                loss_sum += loss / npix;
                seen += 1;
                let grads = net.backward(&cache, &grad_out);
                for li in 0..acc.len() {
                    for i in 0..acc[li].0.len() {
                        acc[li].0[i] += grads[li].0[i] / cfg.batch as f32;
                    }
                    for i in 0..acc[li].1.len() {
                        acc[li].1[i] += grads[li].1[i] / cfg.batch as f32;
                    }
                }
            }
            // Global-norm gradient clipping at 5.
            let norm: f64 = acc.iter()
                .flat_map(|(gw, gb)| gw.iter().chain(gb.iter()))
                .map(|g| (*g as f64).powi(2)).sum::<f64>().sqrt();
            if norm > 5.0 {
                let s = (5.0 / norm) as f32;
                for (gw, gb) in acc.iter_mut() {
                    for g in gw.iter_mut().chain(gb.iter_mut()) { *g *= s; }
                }
            }
            // Cosine LR decay to 10% of initial.
            let progress = step as f64 / total_steps.max(1) as f64;
            let lr = cfg.lr
                * (0.1 + 0.9 * 0.5 * (1.0 + (PI * progress).cos()));
            adam.update(&mut net, &acc, lr);
            step += 1;
        }
        let train_loss = loss_sum / seen.max(1) as f64;
        let (val_fbp, val_den) = val_rmse(&net, &val_pairs);
        epoch_train_loss.push(train_loss);
        epoch_val_rmse.push(val_den);
        println!("epoch {:2}: train loss {:.5} ({:.1} HU RMSE), \
                  val FBP {:.1} -> denoised {:.1} HU, {:.0} s elapsed",
                 epoch + 1, train_loss, train_loss.sqrt() * 500.0,
                 val_fbp, val_den, t_train.elapsed().as_secs_f64());
    }
    let train_seconds = t_train.elapsed().as_secs_f64();
    let (val_fbp_rmse_hu, val_denoised_rmse_hu) = val_rmse(&net, &val_pairs);
    let final_train_loss = *epoch_train_loss.last().unwrap_or(&0.0);
    let final_val_loss = (val_denoised_rmse_hu / 500.0).powi(2);

    if let Some(path) = &cfg.out_path {
        let src = emit_weights(&net, cfg, final_train_loss,
                               final_val_loss, gen_seconds + train_seconds);
        std::fs::write(path, src).expect("write weights.rs");
        println!("wrote {} ({} parameters)", path, net.param_count());
    }
    TrainReport {
        param_count: net.param_count(),
        gen_seconds,
        train_seconds,
        final_train_loss,
        final_val_loss,
        val_fbp_rmse_hu,
        val_denoised_rmse_hu,
        epoch_train_loss,
        epoch_val_rmse_hu: epoch_val_rmse,
    }
}

fn fmt_array(name: &str, vals: &[f32]) -> String {
    let mut s = format!("pub static {}: [f32; {}] = [\n", name, vals.len());
    for chunk in vals.chunks(6) {
        s.push_str("    ");
        for v in chunk {
            s.push_str(&format!("{:.8e}, ", v));
        }
        s.push('\n');
    }
    s.push_str("];\n");
    s
}

fn emit_weights(net: &Net, cfg: &TrainConfig, train_loss: f64,
                val_loss: f64, total_seconds: f64) -> String {
    let c = crate::weights::CHANNELS;
    let mut s = String::new();
    s.push_str(&format!(
"//! GENERATED by `ct train` (src/train.rs) — do not hand-edit.
//! Tiny residual CNN denoiser weights (method 4, Learned PnP).
//! Architecture: 4 valid 3x3 convs, 1->{c}->{c}->{c}->1, ReLU,
//! residual prediction on HU/500 clamped to [-2.5, 3.0].
//! Training: seed {seed}, {ti} train + {vi} held-out val phantom
//! pairs (grid {GRID}, randomised ellipses, soft/fat/bone/lung
//! only — NO metal, NO iodine; acquisition + FBP by this core,
//! log10 I0 4.0-5.7; full distribution in src/train.rs docs and
//! docs/MODEL.md), {ep} epochs x {pp} patches ({pin}x{pin} in,
//! {po}x{po} out) = {samples} patch samples, batch {batch},
//! Adam lr {lr} cosine-decayed, MSE loss.
//! Final train loss {tl:.6} (MSE, (HU/500)^2), val loss {vl:.6}.
//! Generation + training wall time {secs:.0} s on the build VM.
//! Reproduce: ct train (defaults) from the crate root.

pub const CHANNELS: usize = {c};
pub const PARAM_COUNT: usize = {pc};
pub const TRAIN_SEED: u64 = {seed};
pub const TRAIN_IMAGES: usize = {ti};
pub const VAL_IMAGES: usize = {vi};
pub const EPOCHS: usize = {ep};
pub const FINAL_TRAIN_LOSS: f64 = {tl:.8};
pub const FINAL_VAL_LOSS: f64 = {vl:.8};

",
        c = c, seed = cfg.seed, ti = cfg.train_images,
        vi = cfg.val_images, ep = cfg.epochs,
        pp = cfg.patches_per_epoch, pin = PATCH_IN, po = PATCH_OUT,
        samples = cfg.epochs * cfg.patches_per_epoch,
        batch = cfg.batch, lr = cfg.lr, tl = train_loss,
        vl = val_loss, secs = total_seconds, pc = net.param_count(),
    ));
    for (li, layer) in net.layers.iter().enumerate() {
        s.push_str(&fmt_array(&format!("W{}", li + 1), &layer.w));
        s.push_str(&fmt_array(&format!("B{}", li + 1), &layer.b));
    }
    s
}
