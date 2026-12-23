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
    assert!(anchors.len() >= 109);
}

#[test]
fn flat_layout_size() {
    let inp = Input::default();
    let out = simulate(&inp);
    let flat = flatten(&out);
    let n = inp.grid;
    let expect = 64 + 2 * n * n + inp.views * inp.rays + 2 * n + 9 + 9 + 64 + 50
        + 6; // measurement ROIs
    assert_eq!(flat.len(), expect);
    assert_eq!(flat[5] as usize, n);
}

/// The UI finds each block by the header sizes; perfusion used to leave
/// out the sinogram, which shifted every later block.
#[test]
fn flat_layout_matches_header_in_every_mode() {
    for mode in [0usize, 1, 2, 3, 4, 5, 6, 7, 9, 10] {
        let out = simulate(&Input { mode, grid: 48, views: 60, rays: 96,
                                    ..Input::default() });
        let f = flatten(&out);
        let (n, v, r) = (f[5] as usize, f[3] as usize, f[4] as usize);
        let extras: f64 = f[39..43].iter().sum();
        assert_eq!(f.len(), 64 + 2 * n * n + v * r + 2 * n + 18 + 64 + 50
                   + extras as usize + 6, "mode {mode}");
    }
}

/// Settings that a mode ignores must not lower its dose either.
#[test]
fn no_free_dose_cut_from_ignored_settings() {
    for mode in [2usize, 4, 6, 10] {
        let base = Input { mode, grid: 48, views: 60, rays: 96, ..Input::default() };
        let a = simulate(&base);
        let b = simulate(&Input { bowtie: 0.9, ..base.clone() });
        assert_eq!(a.dose_mgy, b.dose_mgy, "bowtie, mode {mode}");
        if mode == 4 {
            let c = simulate(&Input { kvp: 80.0, ..base });
            assert_eq!(a.dose_mgy, c.dose_mgy, "kVp, perfusion");
        }
    }
}

/// The TCM dose saving compares protocols, not noise realisations.
#[test]
fn tcm_saving_does_not_depend_on_seed() {
    let run = |seed| simulate(&Input { mode: 7, phantom: 4, seed, tcm_strength: 0.8,
                                       ..Input::default() }).aux[2];
    assert!((run(1) - run(2)).abs() < 1e-6);
}

/// Nothing in the head phantom is denser than bone (about 1000 HU).
#[test]
fn no_method_produces_rim_spikes() {
    for method in 0..5 {
        for geometry in 0..2 {
            let out = simulate(&Input { method, geometry, iterations: 5, prior: 0.2,
                                        ..Input::default() });
            assert!(out.recon_max_hu < 2000.0,
                    "method {method} geometry {geometry}: {} HU", out.recon_max_hu);
        }
    }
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

#[test]
fn fan_weights_of_conjugate_rays_sum_to_one() {
    use std::f64::consts::PI;
    let gamma_max = (1.0f64 / 3.0).asin();
    for range_deg in [220.0f64, 250.0, 300.0, 345.0, 360.0] {
        let range = range_deg.to_radians();
        for k in 0..200 {
            let beta = range * (k as f64 + 0.5) / 200.0;
            for g in [-0.9, -0.4, 0.0, 0.3, 0.8] {
                let gamma = g * gamma_max;
                let w = ct::recon::fan_weight(range, beta, gamma);
                // the same line seen from the other side
                let conj = (beta + PI + 2.0 * gamma).rem_euclid(2.0 * PI);
                let w2 = if conj <= range {
                    ct::recon::fan_weight(range, conj, -gamma)
                } else { 0.0 };
                assert!((w + w2 - 1.0).abs() < 1e-9,
                        "range {range_deg} beta {beta} gamma {gamma}: {w} + {w2}");
            }
        }
    }
}

#[test]
fn iterative_rmse_curve_ends_at_reported_rmse() {
    for method in [1, 3] {
        let out = simulate(&Input { method, grid: 64, views: 60, iterations: 6,
                                    ..Default::default() });
        assert!((out.rmse_curve[5] - out.rmse_hu).abs() < 1e-9);
    }
}

#[test]
fn dose_counts_every_detector_ray() {
    let coarse = Input { rays: 128, ..Default::default() };
    let fine = Input { rays: 256, ..Default::default() };
    assert!((fine.dose_mgy() / coarse.dose_mgy() - 2.0).abs() < 1e-12);
}

#[test]
fn organ_sparing_acts_from_the_front_in_both_geometries() {
    // The view whose current is cut most must have its source at +y.
    for geometry in [0, 1] {
        let inp = Input { geometry, organ_sparing: 1.0, views: 72,
                          ..Default::default() };
        let (ma, _) = ct::tcm_curve(&inp, &ct::phantom(1));
        let v = (0..72).min_by(|a, b| ma[*a].total_cmp(&ma[*b])).unwrap();
        let vg = ct::view_geometry(&inp, v);
        let (o, d) = (vg.origins[36 * inp.rays / 72], vg.dirs[36 * inp.rays / 72]);
        assert!(o.1 > 1.0 && d.1 < -0.9, "geometry {geometry}: source {o:?}");
    }
}

#[test]
fn dicom_tags_ascend_and_nested_sequences_are_skipped() {
    let img = vec![0.0; 64];
    let bytes = ct::dicom::write_dicom(&img, 8, 1, 40.0, 400.0, "t");
    let long = ["OB", "OW", "SQ", "UN", "UT"];
    let (mut pos, mut last) = (132usize, 0u32);
    while pos < bytes.len() {
        let u16_at = |p: usize| u16::from_le_bytes([bytes[p], bytes[p + 1]]) as u32;
        let tag = u16_at(pos) << 16 | u16_at(pos + 2);
        assert!(tag > last, "tag {tag:08X} after {last:08X}");
        last = tag;
        let vr = std::str::from_utf8(&bytes[pos + 4..pos + 6]).unwrap();
        pos += if long.contains(&vr) {
            12 + (u16_at(pos + 8) | u16_at(pos + 10) << 16) as usize
        } else { 8 + u16_at(pos + 6) as usize };
    }
    // Insert SQ > item > SQ, all of undefined length, before group 0010.
    let hex = |s: &str| (0..s.len()).step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect::<Vec<u8>>();
    let sq = |inner: &str| format!("080040115351{}{}{}{}", "0000FFFFFFFF",
        "FEFF00E0FFFFFFFF", inner, "FEFF0DE000000000FEFFDDE000000000");
    let nested = hex(&sq(&sq("")));
    let at = bytes.windows(6).position(|w| w == b"\x10\x00\x10\x00PN").unwrap();
    let mut with = bytes[..at].to_vec();
    with.extend_from_slice(&nested);
    with.extend_from_slice(&bytes[at..]);
    let parsed = ct::dicom::read_dicom(&with).expect("nested sequences");
    assert_eq!((parsed.rows, parsed.patient_name.as_str()), (8, "CT^LAB"));
    // Truncation at any point is an error, never a panic.
    for end in 0..with.len() {
        assert!(ct::dicom::read_dicom(&with[..end]).is_err());
    }
}
