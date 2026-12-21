//! Desktop CLI for the CT tomography lab.
//! Usage:
//!   ct list
//!   ct sim --phantom head --geometry fan --views 180 --i0 5.3
//!   ct sim --phantom pelvis --mar --bhc --out recon.pgm
//!   ct sweep dose|views|filter|method
//!   ct validate

use ct::campaign::{self, Policy};
use ct::train::{train, TrainConfig};
use ct::{dicom, phantom, roi_stats, simulate, validate, Input};

fn phantom_id(name: &str) -> usize {
    match name.to_ascii_lowercase().as_str() {
        "shepp" | "shepp-logan" | "logan" => 0,
        "head" | "brain" => 1,
        "thorax" | "chest" | "lung" => 2,
        "calibration" | "disk" | "water" => 3,
        "pelvis" | "metal" | "hip" => 4,
        "spectral" | "kedge" | "gadolinium" => 5,
        other => other.parse().unwrap_or(1),
    }
}

fn parse_args(args: &[String]) -> (Input, Option<String>, Option<(f64, f64, f64)>) {
    let mut inp = Input::default();
    let mut out = None;
    let mut probe: Option<(f64, f64, f64)> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let val = args.get(i + 1).cloned().unwrap_or_default();
        let mut consumed = 2;
        match a {
            "--phantom" => inp.phantom = phantom_id(&val),
            "--geometry" => inp.geometry = if val == "fan" { 1 } else { 0 },
            "--method" => inp.method = match val.as_str() {
                "sart" | "iterative" => 1, "tv" => 2, "mbir" => 3,
                "pnp" | "learned" | "cnn" | "denoise" => 4, _ => 0
            },
            "--mode" => inp.mode = match val.as_str() {
                "de" | "dual" | "dual-energy" => 1,
                "cone" | "cone-beam" | "fdk" => 2,
                "helical" => 3,
                "perfusion" | "perf" => 4,
                "pcd" | "photon" | "photon-counting" | "kedge" => 5,
                "cardiac" | "heart" => 6,
                "tcm" => 7,
                "phase" | "darkfield" | "dark-field" | "grating" => 9,
                "4d" | "4d-cone" | "resp" | "respiratory" | "gating" => 10,
                other => other.parse().unwrap_or(0),
            },
            "--kvplow" => inp.kvp_low = val.parse().unwrap_or(80.0),
            "--kvphigh" => inp.kvp_high = val.parse().unwrap_or(140.0),
            "--vmi" => inp.vmi_kev = val.parse().unwrap_or(70.0),
            "--deview" => inp.de_view = match val.as_str() {
                "iodine" => 1, "water" => 2, other => other.parse().unwrap_or(0)
            },
            "--cone" => inp.cone_deg = val.parse().unwrap_or(10.0),
            "--slicez" => inp.slice_z = val.parse().unwrap_or(0.0),
            "--scatter" => inp.scatter_frac = val.parse().unwrap_or(0.0),
            "--bowtie" => inp.bowtie = val.parse().unwrap_or(0.0),
            "--pitch" => inp.pitch = val.parse().unwrap_or(1.0),
            "--hinterp" => inp.helical_interp = if val == "360" { 1 } else { 0 },
            "--slicemm" => inp.slice_mm = val.parse().unwrap_or(5.0),
            "--perfview" => inp.perf_view = match val.as_str() {
                "cbv" => 1, "mtt" => 2, "frame" => 3, other => other.parse().unwrap_or(0)
            },
            "--perftime" => inp.perf_time = val.parse().unwrap_or(20.0),
            "--monokev" => inp.mono_kev = val.parse().unwrap_or(65.0),
            "--pcdbins" => inp.pcd_bins = val.parse().unwrap_or(4),
            "--chargesharing" => inp.charge_sharing = val.parse().unwrap_or(0.0),
            "--pileup" => inp.pileup = val.parse().unwrap_or(0.0),
            "--heartrate" => inp.heart_rate = val.parse().unwrap_or(70.0),
            "--gatephase" => inp.gate_phase = val.parse().unwrap_or(0.75),
            "--gatewidth" => inp.gate_width = val.parse().unwrap_or(0.15),
            "--tcm" => inp.tcm_strength = val.parse().unwrap_or(0.0),
            "--organsparing" => inp.organ_sparing = val.parse().unwrap_or(0.0),
            "--tcmlong" => inp.tcm_longitudinal = val.parse().unwrap_or(0.0),
            "--tcmslice" => inp.tcm_slice = val.parse().unwrap_or(6),
            "--views" => inp.views = val.parse().unwrap_or(180),
            "--rays" => inp.rays = val.parse().unwrap_or(256),
            "--grid" => inp.grid = val.parse().unwrap_or(128),
            "--filter" => inp.filter = match val.as_str() {
                "none" => 0, "ramlak" | "ram-lak" => 1, "shepp" => 2,
                "hann" => 3, "cosine" => 4,
                other => other.parse().unwrap_or(2),
            },
            "--cutoff" => inp.cutoff = val.parse().unwrap_or(1.0),
            "--iter" | "--iterations" => inp.iterations = val.parse().unwrap_or(15),
            "--prior" => inp.prior = val.parse().unwrap_or(0.15),
            "--i0" => inp.log10_i0 = val.parse().unwrap_or(5.3),
            "--kvp" => inp.kvp = val.parse().unwrap_or(120.0),
            "--motion" => inp.motion_mm = val.parse().unwrap_or(0.0),
            "--mtype" => inp.motion_type = match val.as_str() {
                "drift" => 1, "sudden" => 2, "breathing" => 3,
                other => other.parse().unwrap_or(0),
            },
            "--range" => inp.range_deg = val.parse().unwrap_or(360.0),
            "--seed" => inp.seed = val.parse().unwrap_or(42),
            "--campaign" => inp.campaign_case = val.parse().unwrap_or(-1),
            "--emphysema" => inp.emphysema = val.parse().unwrap_or(0.0),
            "--visibility" => inp.grating_visibility = val.parse().unwrap_or(0.30),
            "--respamp" => inp.resp_amp_mm = val.parse().unwrap_or(10.0),
            "--respbins" => inp.resp_bins = val.parse().unwrap_or(6),
            "--respphase" => inp.resp_phase = val.parse().unwrap_or(0.25),
            "--used" => inp.views_used = val.parse().unwrap_or(0),
            "--out" => out = Some(val.clone()),
            "--dicom" => out = Some(val.clone()),
            "--probe" => {
                let parts: Vec<f64> = val.split(',')
                    .filter_map(|v| v.parse().ok()).collect();
                if parts.len() == 3 { probe = Some((parts[0], parts[1], parts[2])); }
            }
            "--mono" => { inp.mono = true; consumed = 1; }
            "--poly" => { inp.mono = false; consumed = 1; }
            "--mar" => { inp.mar = true; consumed = 1; }
            "--scorr" => { inp.scatter_corr = true; consumed = 1; }
            "--bhc" => { inp.bhc = true; consumed = 1; }
            "--mocomp" => { inp.mocomp = true; consumed = 1; }
            _ => { consumed = 1; }
        }
        i += consumed;
    }
    (inp, out, probe)
}

fn print_metrics(inp: &Input) {
    let out = simulate(inp);
    let ph = phantom(out.input.phantom);
    println!("phantom        {} ({})", ph.name,
             if out.input.geometry == 1 { "fan-beam" } else { "parallel" });
    println!("method         {}", if out.input.method >= 1 {
        format!("{} x{} prior {:.2}",
                match out.input.method {
                    2 => "TV", 3 => "MBIR", 4 => "Learned PnP", _ => "SART"
                },
                out.iterations_done, out.input.prior)
    } else {
        format!("FBP filter {} cutoff {:.2}",
                ["none", "Ram-Lak", "Shepp-Logan", "Hann", "cosine"][out.input.filter],
                out.input.cutoff)
    });
    println!("acquisition    {} views x {} rays, {:.0} deg, {:.0} kVp {}, I0=10^{:.1}",
             out.input.views, out.input.rays, out.input.range_deg, out.input.kvp,
             if out.input.mono { "mono" } else { "poly" }, out.input.log10_i0);
    println!("RMSE           {:.1} HU", out.rmse_hu);
    println!("noise (bg ROI) {:.1} HU   (theory {:.1})", out.noise_hu, out.noise_theory_hu);
    println!("lesion CNR     {:.2}  (lesion {:.0} HU, background {:.0} HU)",
             out.cnr, out.lesion_mean_hu, out.background_mean_hu);
    println!("dose           {:.1} mGy (toy CTDIvol)", out.dose_mgy);
    println!("streak index   {:.1} HU", out.streak_hu);
    println!("cupping        {:.1} HU", out.cupping_hu);
    println!("edge width     {:.2} mm", out.edge_width_mm);
    println!("p_max          {:.2}   min transmission {:.2e}", out.p_max, out.min_transmission);
    if out.input.method >= 1 {
        println!("data residual  {:.4}", out.data_residual);
        let curve: Vec<String> = out.rmse_curve.iter()
            .filter(|v| **v >= 0.0).map(|v| format!("{:.0}", v)).collect();
        println!("RMSE/iter      {}", curve.join(" "));
    }
    println!("score          {:.0} / 100", out.score);
    if let Some(c) = &out.campaign {
        println!("campaign case  {} {}", c.case_id, campaign::CASES[c.case_id].name);
        println!("campaign metric {} = {:.3} (gate {:.3}), secondary {:.3}",
                 campaign::CASES[c.case_id].metric_label, c.metric, c.gate, c.metric2);
        println!("campaign grade {} (quality ratio {:.2}, points {:.0}, dose {:.1} / share {:.1} mGy)",
                 ["FAIL", "PASS", "EXCELLENT"][c.grade], c.quality_ratio,
                 c.points, c.dose_mgy, c.budget_mgy);
    }
    if out.input.mode == 10 {
        println!("4D gating      amp {:.1} mm peak, {} bins, phase {:.2} ({} views in bin)",
                 out.input.resp_amp_mm, out.input.resp_bins,
                 out.input.resp_phase, out.nt);
        println!("centroid error {:.2} mm, measured excursion {:.1} mm",
                 out.aux[0], out.aux[1]);
        println!("tumour peak    gated {:.0} HU vs ungated {:.0} HU",
                 out.aux[3], out.aux[2]);
        println!("ITV {:.2} cm^3 vs single-phase GTV {:.2} cm^3 (ratio {:.2})",
                 out.aux[4], out.aux[5], out.aux[6]);
        println!("gated/ungated slice RMSE {:.2} (sparsity cost)",
                 out.aux[7]);
    }
    if out.input.mode == 7 && out.nz > 0 {
        // Longitudinal stack: curve2 summary at offset 5*nz.
        let nz = out.nz;
        let c = &out.curve2;
        let sum = &c[5 * nz..5 * nz + 16];
        println!("TCM stack      {} slices, selected {}, angular {:.2} longitudinal {:.2} sparing {:.2}",
                 nz, out.input.tcm_slice, out.input.tcm_strength,
                 out.input.tcm_longitudinal, out.input.organ_sparing);
        println!("mean noise     fixed {:.1}  angular-only {:.1}  full {:.1} HU",
                 out.aux[1], sum[5], out.aux[0]);
        println!("dose saving    angular-only {:.1}%  full {:.1}% at matched mean noise",
                 sum[0] * 100.0, sum[1] * 100.0);
        println!("noise CV(z)    fixed {:.3}  angular {:.3}  full {:.3}",
                 sum[2], sum[3], sum[4]);
        println!("scout S(z)     {:.2}..{:.2}   mA(z) {:.2}..{:.2} (mean mA {:.6})",
                 sum[13], sum[14], sum[11], sum[12], sum[6]);
        let organ = &c[5 * nz + 16..5 * nz + 25];
        println!("organ proxies  lens {:.3}/{:.3}  thyroid {:.3}/{:.3}  breast {:.3}/{:.3} (full/fixed, not dosimetry)",
                 organ[0], organ[3], organ[1], organ[4], organ[2], organ[5]);
        let fmt_z = |off: usize| (0..nz)
            .map(|z| format!("{:.2}", c[off + z])).collect::<Vec<_>>().join(" ");
        println!("scout(z)       {}", fmt_z(0));
        println!("mA(z)          {}", fmt_z(nz));
        println!("noise fixed(z) {}", (0..nz)
            .map(|z| format!("{:.0}", c[2 * nz + z])).collect::<Vec<_>>().join(" "));
        println!("noise full(z)  {}", (0..nz)
            .map(|z| format!("{:.0}", c[4 * nz + z])).collect::<Vec<_>>().join(" "));
    }
    if out.input.mode == 9 {
        println!("phase CNR      {:.2}  (absorption CNR {:.2}, ratio {:.1}x)",
                 out.aux[0], out.aux[1], out.aux[2]);
        println!("lung dark-field epsilon {:.4} cm^-1 (truth {:.4}), lung {:.0} HU",
                 out.aux[3], out.aux[4], out.aux[7]);
        println!("cartilage density {:+.2}% vs water (truth +6.5%), phase noise {:.2}%",
                 out.aux[5], out.aux[6]);
    }
    if out.input.mode != 0 || out.aux.iter().any(|v| *v != 0.0) {
        let aux: Vec<String> = out.aux.iter().map(|v| format!("{:.3}", v)).collect();
        println!("mode {} aux     [{}]", out.input.mode, aux.join(" "));
    }
}

fn print_probe(inp: &Input, x: f64, y: f64, r: f64) {
    let out = simulate(inp);
    let n = out.input.grid;
    let (m, sd) = roi_stats(&out.recon_img, n, x, y, r);
    println!("probe ({:.3},{:.3},r={:.3}) recon {:.2} +/- {:.2}", x, y, r, m, sd);
    for (name, img, w) in [("extra1", &out.extra1, out.extra_w[0]),
                           ("extra2", &out.extra2, out.extra_w[1]),
                           ("extra3", &out.extra3, out.extra_w[2])] {
        if w == n && img.len() == n * n {
            let (m, sd) = roi_stats(img, n, x, y, r);
            println!("probe {} {:.3} +/- {:.3}", name, m, sd);
        }
    }
}

fn write_output(path: &str, inp: &Input) {
    if path.to_ascii_lowercase().ends_with(".dcm") {
        let out = simulate(inp);
        let bytes = dicom::write_dicom(&out.recon_img, out.input.grid,
            out.input.seed, 40.0, 400.0,
            "CT Tomography Lab reconstruction");
        std::fs::write(path, &bytes).expect("write dicom");
        println!("wrote {} ({} bytes, DICOM Explicit VR LE, {}x{} HU)",
                 path, bytes.len(), out.input.grid, out.input.grid);
        return;
    }
    write_pgm(path, inp);
}

fn write_pgm(path: &str, inp: &Input) {
    let out = simulate(inp);
    let n = out.input.grid;
    // Window W400 L40 for the PGM.
    let mut s = format!("P2\n{} {}\n255\n", n, n);
    for j in 0..n {
        for i in 0..n {
            let hu = out.recon_img[j * n + i];
            let g = ((hu - (40.0 - 200.0)) / 400.0 * 255.0).clamp(0.0, 255.0) as u32;
            s.push_str(&format!("{} ", g));
        }
        s.push('\n');
    }
    std::fs::write(path, s).expect("write pgm");
    println!("wrote {} ({}x{}, window W400 L40)", path, n, n);
}

fn sweep(kind: &str, base: &Input) {
    match kind {
        "dose" => {
            println!("log10(I0)  dose_mGy  RMSE_HU  noise_HU  CNR    score");
            for k in 0..=8 {
                let mut inp = base.clone();
                inp.log10_i0 = 3.5 + 0.5 * k as f64;
                let o = simulate(&inp);
                println!("{:.1}        {:7.1}  {:7.1}  {:8.1}  {:5.2}  {:5.0}",
                         inp.log10_i0, o.dose_mgy, o.rmse_hu, o.noise_hu, o.cnr, o.score);
            }
        }
        "views" => {
            println!("views  dose_mGy  RMSE_HU  streak_HU  CNR    score");
            for v in [18usize, 30, 45, 60, 90, 120, 180, 270, 360] {
                let mut inp = base.clone();
                inp.views = v;
                let o = simulate(&inp);
                println!("{:5}  {:7.1}  {:7.1}  {:9.1}  {:5.2}  {:5.0}",
                         v, o.dose_mgy, o.rmse_hu, o.streak_hu, o.cnr, o.score);
            }
        }
        "filter" => {
            println!("filter        RMSE_HU  noise_HU  edge_mm  CNR");
            for (f, name) in [(0, "none"), (1, "Ram-Lak"), (2, "Shepp-Logan"),
                              (3, "Hann"), (4, "cosine")] {
                let mut inp = base.clone();
                inp.method = 0;
                inp.filter = f;
                let o = simulate(&inp);
                println!("{:12}  {:7.1}  {:8.1}  {:7.2}  {:5.2}",
                         name, o.rmse_hu, o.noise_hu, o.edge_width_mm, o.cnr);
            }
        }
        "method" => {
            println!("method              RMSE_HU  noise_HU  CNR    score");
            for (m, name) in [(0, "FBP Shepp-Logan"), (1, "SART"),
                              (2, "TV"), (3, "MBIR"),
                              (4, "Learned PnP")] {
                let mut inp = base.clone();
                inp.method = m;
                if m == 4 { inp.iterations = 3; inp.prior = 0.3; }
                let o = simulate(&inp);
                println!("{:18}  {:7.1}  {:8.1}  {:5.2}  {:5.0}",
                         name, o.rmse_hu, o.noise_hu, o.cnr, o.score);
            }
        }
        _ => println!("sweep dose|views|filter|method"),
    }
}

fn run_campaign_cli(policy: Policy, label: &str) {
    println!("protocol campaign - {} policy (8 cases, total budget {:.0} mGy)",
             label, campaign::total_budget_mgy());
    println!("{:<4} {:<28} {:>10} {:>8} {:>6} {:>9} {:>8}  {}",
             "case", "name", "metric", "gate", "q", "dose", "share", "grade");
    let results = campaign::run_campaign(policy);
    let (mut dose, mut points, mut passed) = (0.0, 0.0, 0usize);
    for c in &results {
        println!("{:<4} {:<28} {:>10.3} {:>8.3} {:>6.2} {:>9.1} {:>8.1}  {} ({:.0} pts)",
                 c.case_id, campaign::CASES[c.case_id].name, c.metric, c.gate,
                 c.quality_ratio, c.dose_mgy, c.budget_mgy,
                 ["FAIL", "PASS", "EXCELLENT"][c.grade], c.points);
        dose += c.dose_mgy;
        points += c.points;
        if c.passed() { passed += 1; }
    }
    let budget = campaign::total_budget_mgy();
    println!("total: {}/8 cases pass, dose {:.1} / {:.0} mGy budget, {:.0} points - {}",
             passed, dose, budget, points,
             if passed == 8 && dose <= budget { "SHIFT WON" }
             else if dose > budget { "budget busted" }
             else { "quality gates failed" });
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("sim");
    match cmd {
        "list" => {
            println!("phantoms: shepp-logan, head, thorax, calibration, pelvis (metal hip), spectral");
            println!("geometry: parallel | fan      method: fbp | sart | tv | mbir | pnp (learned)");
            println!("modes: de | cone | helical | perfusion | pcd | cardiac | tcm | phase (dark-field) | 4d (respiratory gating)");
            println!("filters:  none, ramlak, shepp, hann, cosine");
            println!("try: ct sim --phantom pelvis --mar --bhc");
            println!("     ct sweep dose --phantom head --method sart");
            println!("     ct validate");
            println!("     ct campaign [reference|mindose|maxdose]");
            println!("     ct dicom --out recon.dcm --phantom head");
            println!("     ct dicom-info recon.dcm");
            println!("     ct train   (retrain the CNN denoiser -> src/weights.rs)");
        }
        "campaign" => {
            let (policy, label) = match args.get(1).map(|s| s.as_str()) {
                Some("mindose") | Some("min") => (Policy::MinDose, "naive min-dose"),
                Some("maxdose") | Some("max") => (Policy::MaxDose, "naive max-dose"),
                _ => (Policy::Reference, "reference"),
            };
            run_campaign_cli(policy, label);
        }
        "train" => {
            // Retrain the learned denoiser from scratch on
            // synthetic data generated by this core; writes
            // src/weights.rs (run from the crate root).
            let mut cfg = TrainConfig::default();
            let mut i = 1;
            while i < args.len() {
                let val = args.get(i + 1).cloned().unwrap_or_default();
                match args[i].as_str() {
                    "--seed" => cfg.seed = val.parse().unwrap_or(cfg.seed),
                    "--images" => cfg.train_images =
                        val.parse().unwrap_or(cfg.train_images),
                    "--val" => cfg.val_images =
                        val.parse().unwrap_or(cfg.val_images),
                    "--epochs" => cfg.epochs =
                        val.parse().unwrap_or(cfg.epochs),
                    "--patches" => cfg.patches_per_epoch =
                        val.parse().unwrap_or(cfg.patches_per_epoch),
                    "--batch" => cfg.batch =
                        val.parse().unwrap_or(cfg.batch),
                    "--lr" => cfg.lr = val.parse().unwrap_or(cfg.lr),
                    "--out" => cfg.out_path = Some(val.clone()),
                    other => {
                        eprintln!("ct train: unknown argument {}", other);
                        std::process::exit(2);
                    }
                }
                i += 2;
            }
            let r = train(&cfg);
            println!("trained {} parameters: data {:.0} s + training {:.0} s",
                     r.param_count, r.gen_seconds, r.train_seconds);
            println!("final train loss {:.5}, val loss {:.5} (MSE (HU/500)^2)",
                     r.final_train_loss, r.final_val_loss);
            println!("held-out val RMSE: FBP {:.1} HU -> denoised {:.1} HU",
                     r.val_fbp_rmse_hu, r.val_denoised_rmse_hu);
        }
        "validate" => {
            let anchors = validate();
            let mut passed = 0;
            for a in &anchors {
                println!("[{}] {:52} model {:>12.4}   ref {}",
                         if a.pass { "PASS" } else { "FAIL" }, a.name, a.model, a.reference);
                if a.pass { passed += 1; }
            }
            println!("{}/{} anchors pass", passed, anchors.len());
            if passed < anchors.len() { std::process::exit(1); }
        }
        "dicom" => {
            // ct dicom --out file.dcm [sim args]
            let (inp, out, _) = parse_args(&args[1..]);
            let path = out.unwrap_or_else(|| "recon.dcm".to_string());
            write_output(&path, &inp);
        }
        "dicom-info" => {
            let path = args.get(1).map(|s| s.as_str()).unwrap_or("");
            match std::fs::read(path) {
                Ok(bytes) => match dicom::read_dicom(&bytes) {
                    Ok(img) => {
                        let n = img.hu.len().max(1) as f64;
                        let mean = img.hu.iter().sum::<f64>() / n;
                        let min = img.hu.iter().cloned()
                            .fold(f64::INFINITY, f64::min);
                        let max = img.hu.iter().cloned()
                            .fold(f64::NEG_INFINITY, f64::max);
                        println!("file           {} ({} bytes)", path, bytes.len());
                        println!("transfer syntax {}", img.transfer_syntax);
                        println!("SOP class      {}", img.sop_class_uid);
                        println!("modality       {}", img.modality);
                        println!("patient        {}", img.patient_name);
                        println!("image          {} rows x {} cols, spacing {:.3} mm, slice {:.1} mm",
                                 img.rows, img.cols, img.pixel_spacing_mm,
                                 img.slice_thickness_mm);
                        println!("window         C {:.0} W {:.0}",
                                 img.window_center, img.window_width);
                        println!("HU             min {:.0}  mean {:.1}  max {:.0}",
                                 min, mean, max);
                    }
                    Err(e) => {
                        eprintln!("dicom-info: {}", e);
                        std::process::exit(1);
                    }
                },
                Err(e) => {
                    eprintln!("dicom-info: cannot read {}: {}", path, e);
                    std::process::exit(1);
                }
            }
        }
        "sweep" => {
            let kind = args.get(1).map(|s| s.as_str()).unwrap_or("dose");
            let (inp, _, _) = parse_args(&args[2.min(args.len())..]);
            sweep(kind, &inp);
        }
        "sim" => {
            let (inp, out, probe) = parse_args(&args[1..]);
            print_metrics(&inp);
            if let Some((x, y, r)) = probe { print_probe(&inp, x, y, r); }
            if let Some(path) = out { write_output(&path, &inp); }
        }
        _ => {
            let (inp, out, probe) = parse_args(&args);
            print_metrics(&inp);
            if let Some((x, y, r)) = probe { print_probe(&inp, x, y, r); }
            if let Some(path) = out { write_output(&path, &inp); }
        }
    }
}
