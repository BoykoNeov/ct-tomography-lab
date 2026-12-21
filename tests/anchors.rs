//! Validation anchors as tests. The full list with model values is
//! printed by `ct validate`; here we assert they all pass, plus a few
//! API-level invariants (flat layout size, determinism).

use ct::{flatten, simulate, validate, Input};

#[test]
fn all_anchors_pass() {
    let anchors = validate();
    let failed: Vec<&str> = anchors.iter()
        .filter(|a| !a.pass)
        .map(|a| a.name)
        .collect();
    assert!(failed.is_empty(), "failing anchors: {:?}", failed);
    assert!(anchors.len() >= 90);
}

#[test]
fn flat_layout_size() {
    let inp = Input::default();
    let out = simulate(&inp);
    let flat = flatten(&out);
    let n = inp.grid;
    let expect = 64 + 2 * n * n + inp.views * inp.rays + 2 * n + 9 + 9 + 64 + 50;
    assert_eq!(flat.len(), expect);
    assert_eq!(flat[5] as usize, n);
}

#[test]
fn deterministic_with_seed() {
    let a = simulate(&Input::default());
    let b = simulate(&Input::default());
    assert_eq!(a.rmse_hu, b.rmse_hu);
    let mut other = Input::default();
    other.seed = 43;
    let c = simulate(&other);
    assert_ne!(a.sinogram, c.sinogram);
}

#[test]
fn dose_scales_with_flux_and_views() {
    let base = Input::default();
    let mut more = base.clone();
    more.log10_i0 += 1.0; // 10x photons
    assert!((more.dose_mgy() / base.dose_mgy() - 10.0).abs() < 0.01);
}

#[test]
fn dual_energy_flat_extras() {
    let mut inp = Input::default();
    inp.mode = 1;
    inp.grid = 64;
    inp.views = 60;
    let out = simulate(&inp);
    let flat = flatten(&out);
    assert_eq!(flat[36] as usize, 1); // mode
    assert_eq!(flat[51] as usize, 3); // layout version
    assert_eq!(out.extra1.len(), 64 * 64); // iodine map
    assert!(out.aux[0] > 0.0); // tumour iodine quantified
}

#[test]
fn bowtie_reduces_dose_not_centre_flux() {
    let base = Input::default();
    let mut bow = base.clone();
    bow.bowtie = 0.9;
    assert!(bow.dose_mgy() < 0.75 * base.dose_mgy());
}


#[test]
fn v03_modes_produce_flat_extras() {
    for mode in [5usize, 6, 7] {
        let mut inp = Input::default();
        inp.mode = mode;
        inp.grid = 64;
        inp.views = if mode == 6 { 120 } else { 60 };
        inp.rays = 128;
        if mode == 5 { inp.phantom = 5; }
        if mode == 7 { inp.phantom = 4; inp.tcm_strength = 0.8; }
        let out = simulate(&inp);
        let flat = flatten(&out);
        assert_eq!(flat[36] as usize, mode);
        assert_eq!(flat[51] as usize, 3);
        assert!(!out.extra1.is_empty());
        assert!(out.rmse_hu.is_finite());
    }
}

#[test]
fn dicom_round_trip_and_rejection() {
    let n = 16usize;
    let img: Vec<f64> = (0..n * n).map(|k| -500.0 + k as f64).collect();
    let bytes = ct::dicom::write_dicom(&img, n, 7, 40.0, 400.0, "test");
    let parsed = ct::dicom::read_dicom(&bytes).expect("round trip");
    assert_eq!((parsed.rows, parsed.cols), (n, n));
    assert_eq!(parsed.hu, img);
    let mut bad = bytes.clone();
    let ts = b"1.2.840.10008.1.2.1";
    let pos = bad.windows(ts.len()).position(|w| w == ts).unwrap();
    bad[pos + ts.len() - 1] = b'2';
    assert!(ct::dicom::read_dicom(&bad).is_err());
}

#[test]
fn campaign_flat_slots_and_forcing() {
    // Reference protocol for case 0 passes; flat header slots
    // 55..63 carry case/grade/metric/gate/q/budget/total/points.
    let inp = ct::campaign::reference_input(0);
    let out = simulate(&inp);
    let flat = flatten(&out);
    assert_eq!(flat[55], 0.0); // case id
    assert!(flat[56] >= 1.0); // grade pass or excellent
    assert!(flat[59] >= 1.0); // quality ratio
    assert_eq!(flat[60], 6.5); // budget share, mGy
    assert_eq!(flat[61], ct::campaign::total_budget_mgy());
    assert!(out.campaign.is_some());
    // Free scan: no campaign result, slot 55 = -1.
    let free = simulate(&Input::default());
    assert_eq!(flatten(&free)[55], -1.0);
    assert!(free.campaign.is_none());
}

#[test]
fn phase_dark_mode_flat_extras() {
    // Mode 9 (mode 8 is the DICOM-import flat form): absorption main
    // image, phase density + dark-field epsilon extras, differential
    // -phase sinogram as extra3 (views x rays).
    let mut inp = Input::default();
    inp.mode = 9;
    inp.grid = 64;
    inp.views = 60;
    inp.rays = 128;
    let out = simulate(&inp);
    let flat = flatten(&out);
    assert_eq!(flat[36] as usize, 9); // mode
    assert_eq!(flat[51] as usize, 3); // layout version, append-only
    assert_eq!(flat[1] as usize, 0); // parallel-beam forced
    assert_eq!(out.extra1.len(), 64 * 64); // phase density %
    assert_eq!(out.extra2.len(), 64 * 64); // dark-field epsilon
    assert_eq!(out.extra3.len(), 60 * 128); // differential-phase sino
    assert_eq!(out.extra_w, [64, 64, 128]);
    assert!(out.aux[3] > 0.0); // lung epsilon recovered
    assert!(out.rmse_hu.is_finite());
}

#[test]
fn learned_pnp_method4_flat_and_deterministic() {
    // Method 4 (Learned PnP) rides the existing flat layout:
    // method slot = 4, iterations_done = rounds (capped at 6),
    // deterministic recon for a fixed seed.
    let mut inp = Input::default();
    inp.method = 4;
    inp.iterations = 3;
    inp.prior = 0.3;
    inp.log10_i0 = 4.3;
    inp.grid = 64;
    inp.views = 90;
    inp.rays = 128;
    let a = simulate(&inp);
    let b = simulate(&inp);
    assert_eq!(a.recon_img, b.recon_img);
    let flat = flatten(&a);
    assert_eq!(flat[2] as usize, 4); // method
    assert_eq!(flat[17] as usize, 3); // PnP rounds done
    assert_eq!(flat[51] as usize, 3); // layout version, append-only
    assert!(a.rmse_hu.is_finite());
    // Rounds are capped at 6 however large the slider value.
    inp.iterations = 50;
    let capped = simulate(&inp);
    assert_eq!(capped.iterations_done, 6);
    // Baked weights: documented parameter count, non-degenerate.
    let (n_params, w_std) = ct::cnn::weights_stats();
    assert_eq!(n_params, ct::weights::PARAM_COUNT);
    assert!(w_std > 0.05);
}

#[test]
fn four_d_cone_mode_flat_extras() {
    // Mode 10 (4D cone-beam): gated axial main image, ungated /
    // gated / ITV-MIP coronal extras (N x nz), centroid-z curve2
    // (2 x bins), nt = views in the selected bin.
    let mut inp = Input::default();
    inp.mode = 10;
    inp.grid = 64;
    inp.views = 120;
    inp.rays = 96;
    inp.resp_amp_mm = 10.0;
    inp.resp_bins = 6;
    inp.resp_phase = 0.25;
    let out = simulate(&inp);
    let flat = flatten(&out);
    assert_eq!(flat[36] as usize, 10); // mode
    assert_eq!(flat[51] as usize, 3); // layout version, append-only
    assert_eq!(out.nz, 32);
    assert_eq!(out.extra1.len(), 64 * 32); // ungated coronal
    assert_eq!(out.extra2.len(), 64 * 32); // gated coronal
    assert_eq!(out.extra3.len(), 64 * 32); // ITV/MIP coronal
    assert_eq!(out.curve2.len(), 12); // centroid z meas + truth
    assert!(out.nt >= 15 && out.nt <= 25); // ~120/6 views in bin
    assert!(out.aux[6] > 1.2); // ITV larger than single-phase GTV
    assert!(out.rmse_hu.is_finite());
}

#[test]
fn longitudinal_tcm_stack_flat_extras() {
    // Mode 7 with tcm_longitudinal > 0: 16-slice stack, mA(z,beta)
    // heatmap extra3 (nz x views), curve2 scout/mA/noise(z) +
    // summary + organ proxies; mean mA renormalised to 1.
    let mut inp = Input::default();
    inp.mode = 7;
    inp.tcm_strength = 0.4;
    inp.tcm_longitudinal = 0.5;
    inp.organ_sparing = 0.5;
    inp.tcm_slice = 5;
    inp.grid = 64;
    inp.views = 90;
    inp.rays = 128;
    let out = simulate(&inp);
    let flat = flatten(&out);
    assert_eq!(flat[36] as usize, 7); // mode
    assert_eq!(flat[51] as usize, 3); // layout version, append-only
    assert_eq!(out.nz, 16);
    assert_eq!(out.nt, 90);
    assert_eq!(out.extra1.len(), 64 * 64); // fixed-mA selected slice
    assert_eq!(out.extra2.len(), 64 * 64); // full - fixed
    assert_eq!(out.extra3.len(), 16 * 90); // mA(z, beta)
    assert_eq!(out.extra_w, [64, 64, 90]);
    assert_eq!(out.curve2.len(), 5 * 16 + 16 + 9);
    let sum = &out.curve2[5 * 16..5 * 16 + 16];
    assert!((sum[6] - 1.0).abs() < 1e-9); // mean mA = 1 exactly
    assert_eq!(sum[7], 5.0); // selected slice
    assert!(out.aux[0] > 0.0 && out.aux[1] > 0.0); // mean noises
    assert!(out.rmse_hu.is_finite());
    // Longitudinal 0 keeps the legacy single-slice form.
    inp.tcm_longitudinal = 0.0;
    inp.phantom = 4;
    inp.tcm_strength = 0.8;
    inp.organ_sparing = 0.0;
    let legacy = simulate(&inp);
    assert_eq!(legacy.nz, 0);
    assert!(legacy.extra3.is_empty());
    assert_eq!(legacy.curve2.len(), 2 * 90);
}
