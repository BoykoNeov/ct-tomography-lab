//! Protocol campaign game: "a shift in the CT suite".
//!
//! Eight cases reuse the existing modes/phantoms. The core owns the
//! case definitions, the forced patient factors (you cannot turn the
//! child's breathing off, slow the heart, or swap the phantom), the
//! quality metric + gate, the dose budget share, and the grade.
//! The UI only holds campaign progression state (which cases are
//! done, cumulative dose/points) and renders core outputs.
//!
//! Scoring: each case computes a quality ratio q from one or more
//! components (each component is metric-vs-gate, capped at 2).
//! q >= 1 passes the quality gate; q >= 1.25 with dose inside the
//! case's budget share is "excellent". Points (0-100) reward quality
//! up to the excellent threshold and dose below twice the share.
//! Winning the shift = pass all 8 cases with cumulative charged
//! dose inside the total budget. Overspending one case can be
//! compensated by underspending another; the per-case share is the
//! guide, the total is the constraint.
//!
//! Charged dose is the mode's reported dose, except cardiac, where
//! the campaign charges prospective triggering: reported dose x
//! gate width (aux[4] in cardiac mode). Narrower gate = less dose,
//! fewer views, more noise - the real trade-off.
//!
//! Calibration (measured, `ct campaign` / `ct campaign mindose` /
//! `ct campaign maxdose`, seeds fixed per case): the reference
//! policy passes all 8 cases inside the total budget; the naive
//! min-dose policy (reference settings at I0=10^3.5) fails the
//! quality gate on most cases; the naive max-dose policy
//! (I0=10^6.5) passes quality but busts the budget many
//! times over. Both extremes lose. See docs/MODEL.md for numbers.

use crate::{simulate, Input, Output};

pub const N_CASES: usize = 8;
/// Quality ratio at/above which a case can be graded excellent.
pub const EXCELLENT_Q: f64 = 1.25;

pub struct Case {
    pub name: &'static str,
    pub brief: &'static str,
    /// Primary metric label (value/gate come from the core output).
    pub metric_label: &'static str,
    pub gate: f64,
    /// Dose budget share, mGy (charged dose).
    pub budget_mgy: f64,
}

pub const CASES: [Case; N_CASES] = [
    Case {
        name: "Low-dose lung screening",
        brief: "Thorax screening scan. Find the nodule without cooking \
                the patient: keep lung-ROI noise low and nodule CNR high \
                on a screening dose.",
        metric_label: "lung noise (HU, lower better)",
        gate: 8.5,
        budget_mgy: 6.5,
    },
    Case {
        name: "Stroke perfusion",
        brief: "Suspected stroke: 60-frame perfusion. The ischemic \
                territory must show as a clear CBF deficit (ratio well \
                below 1) - but every frame costs dose.",
        metric_label: "CBF ratio isch/normal (lower better)",
        gate: 0.58,
        budget_mgy: 135.0,
    },
    Case {
        name: "Calcium score at 95 bpm",
        brief: "Fast heart, coronary calcium to score. Gate on the \
                quiet phase; charged dose is prospective (full dose x \
                gate width). Score must match truth, plaque peak stay \
                sharp, image stay clean.",
        metric_label: "Agatston error % (lower better)",
        gate: 15.0,
        budget_mgy: 7.5,
    },
    Case {
        name: "Metal hip",
        brief: "Pelvis with a metal hip prosthesis. Photon starvation \
                streaks the slice; tame the streak index while keeping \
                soft-tissue CNR readable.",
        metric_label: "streak index (HU, lower better)",
        gate: 82.0,
        budget_mgy: 17.0,
    },
    Case {
        name: "Restless child",
        brief: "Head scan, child breathing at 4 mm and will not stop. \
                Motion is forced; keep RMSE down anyway - the sinogram \
                itself betrays the motion.",
        metric_label: "RMSE (HU, lower better)",
        gate: 115.0,
        budget_mgy: 12.0,
    },
    Case {
        name: "Iodine quantification",
        brief: "Dual-energy head scan: quantify the tumour's iodine \
                (truth 3 mg/mL). Spectral separation and smoothing \
                fight decomposition noise.",
        metric_label: "iodine-map CNR (higher better)",
        gate: 3.0,
        budget_mgy: 9.0,
    },
    Case {
        name: "K-edge separation",
        brief: "Photon-counting spectral phantom: separate matched \
                iodine and gadolinium inserts (18 mg/mL each) with low \
                cross-talk and a readable iodine map.",
        metric_label: "worst insert error % (lower better)",
        gate: 20.0,
        budget_mgy: 8.0,
    },
    Case {
        name: "Dose-capped TCM pelvis",
        brief: "Elliptical pelvis on a dose cap: use angular tube-\
                current modulation + organ sparing to hold noise down \
                and spare the anterior organ proxy.",
        metric_label: "noise with TCM (HU, lower better)",
        gate: 18.0,
        budget_mgy: 12.0,
    },
];

pub fn total_budget_mgy() -> f64 {
    CASES.iter().map(|c| c.budget_mgy).sum()
}

#[derive(Clone, Debug)]
pub struct CampaignResult {
    pub case_id: usize,
    /// Primary metric value (see Case::metric_label).
    pub metric: f64,
    pub gate: f64,
    /// Secondary metric (case-specific; documented in MODEL.md).
    pub metric2: f64,
    /// Quality ratio: >= 1 passes, >= EXCELLENT_Q can be excellent.
    pub quality_ratio: f64,
    /// Charged dose, mGy (prospective for cardiac).
    pub dose_mgy: f64,
    pub budget_mgy: f64,
    /// 0 fail, 1 pass, 2 excellent.
    pub grade: usize,
    /// 0-100 points for this case.
    pub points: f64,
}

impl CampaignResult {
    pub fn passed(&self) -> bool { self.quality_ratio >= 1.0 }
}

/// Force the case's patient/scanner conditions onto a player-chosen
/// protocol. Protocol choices (flux, views, kVp, filter, method,
/// MAR/BHC/motion-compensation, gate, bins, TCM in its case, ...)
/// stay the player's; patient factors do not.
pub fn apply_case(case_id: usize, player: &Input) -> Input {
    let mut inp = player.clone();
    inp.campaign_case = -1; // inner simulate must not recurse
    // Common fairness/interactivity pins: same grid/detectors/seed
    // for every attempt at a case (no noise re-rolls, no smoothing
    // by shrinking the grid), real polychromatic spectrum, no
    // scatter/charge-sharing/pileup confounders, TCM only in the
    // TCM case (it is that case's tool).
    inp.grid = 128;
    inp.rays = 256;
    inp.mono = false;
    inp.views_used = 0;
    inp.seed = 7000 + case_id as u64;
    inp.scatter_frac = 0.0;
    inp.scatter_corr = false;
    inp.charge_sharing = 0.0;
    inp.pileup = 0.0;
    inp.tcm_strength = 0.0;
    inp.organ_sparing = 0.0;
    // The TCM case is the legacy single-slice pelvis; the
    // longitudinal stack is a free-scan mode, not a campaign tool
    // (keeps the calibrated gates exact).
    inp.tcm_longitudinal = 0.0;
    inp.motion_mm = 0.0;
    inp.motion_type = 0;
    match case_id {
        0 => { inp.mode = 0; inp.phantom = 2; }              // thorax
        1 => { inp.mode = 4; inp.phantom = 1; }              // perfusion head
        2 => { inp.mode = 6; inp.phantom = 2;                // cardiac
               inp.heart_rate = 95.0; }
        3 => { inp.mode = 0; inp.phantom = 4; }              // pelvis+metal
        4 => { inp.mode = 0; inp.phantom = 1;                // restless child
               inp.motion_mm = 4.0; inp.motion_type = 3; }
        5 => { inp.mode = 1; inp.phantom = 1; }              // dual-energy head
        6 => { inp.mode = 5; inp.phantom = 5; }              // PCD spectral
        _ => { inp.mode = 7; inp.phantom = 4;                // TCM pelvis
               inp.tcm_strength = player.tcm_strength;
               inp.organ_sparing = player.organ_sparing; }
    }
    inp
}

fn cap2(v: f64) -> f64 { v.clamp(0.0, 2.0) }

/// Score one finished case simulation. `inp` is the applied input
/// (after apply_case), `out` its simulation output.
pub fn score_case(case_id: usize, inp: &Input, out: &Output) -> CampaignResult {
    let case = &CASES[case_id];
    let (metric, metric2, q) = match case_id {
        // Lung: noise gate + nodule CNR floor (anti over-smoothing
        // is partly via CNR; noise alone would reward blur).
        0 => (out.noise_hu, out.cnr,
              cap2(case.gate / out.noise_hu.max(0.01))
                  .min(cap2(out.cnr / 15.0))),
        // Perfusion: CBF deficit ratio.
        1 => (out.aux[7], out.aux[0],
              cap2(case.gate / out.aux[7].max(0.01))),
        // Cardiac: Agatston accuracy + plaque peak + RMSE (peak/RMSE
        // stop noise-boosted or blurred scores passing).
        2 => {
            let err = 100.0 * (out.aux[0] / out.aux[1].max(0.01) - 1.0).abs();
            (err, out.aux[5],
             cap2(case.gate / err.max(0.1))
                 .min(cap2(out.aux[5] / 1100.0))
                 .min(cap2(60.0 / out.rmse_hu.max(0.01))))
        }
        // Metal hip: streak index + soft-tissue CNR floor.
        3 => (out.streak_hu, out.cnr,
              cap2(case.gate / out.streak_hu.max(0.01))
                  .min(cap2(out.cnr / 1.4))),
        // Restless child: RMSE + lesion CNR floor.
        4 => (out.rmse_hu, out.cnr,
              cap2(case.gate / out.rmse_hu.max(0.01))
                  .min(cap2(out.cnr / 2.0))),
        // DE iodine: iodine-map CNR + quantification accuracy
        // (truth 3 mg/mL, gate 30% error).
        5 => {
            let err_frac = (out.aux[0] - 3.0).abs() / 3.0;
            (out.aux[2], out.aux[0],
             cap2(out.aux[2] / case.gate)
                 .min(cap2(0.30 / err_frac.max(0.01))))
        }
        // PCD K-edge: worst insert recovery error (truth 18 mg/mL)
        // + Gd cross-talk at iodine insert + iodine-map CNR floor.
        6 => {
            let err = 100.0 * ((out.aux[0] - 18.0).abs() / 18.0)
                .max((out.aux[1] - 18.0).abs() / 18.0);
            (err, out.aux[6],
             cap2(case.gate / err.max(0.1))
                 .min(cap2(3.0 / out.aux[6].max(0.05)))
                 .min(cap2(out.aux[4] / 3.0)))
        }
        // TCM pelvis: noise + anterior organ proxy + matched-noise
        // dose saving floor.
        _ => (out.aux[0], out.aux[3],
              cap2(case.gate / out.aux[0].max(0.01))
                  .min(cap2(0.30 / out.aux[3].max(0.01)))
                  .min(cap2(out.aux[2] / 0.10))),
    };
    // Charged dose: cardiac is prospective (dose x gate width);
    // every other mode reports its full dose already.
    let dose = if case_id == 2 {
        out.dose_mgy * inp.gate_width
    } else {
        out.dose_mgy
    };
    let grade = if q < 1.0 {
        0
    } else if q >= EXCELLENT_Q && dose <= case.budget_mgy {
        2
    } else {
        1
    };
    let quality_pts = 70.0 * q.min(EXCELLENT_Q) / EXCELLENT_Q;
    let dose_pts = 30.0 * (1.0 - dose / (2.0 * case.budget_mgy)).clamp(0.0, 1.0);
    // A failed case earns only partial credit, scaled by q^2, so
    // cheap-but-useless scans cannot farm dose points.
    let points = (quality_pts + dose_pts) * if q < 1.0 { q * q } else { 1.0 };
    CampaignResult {
        case_id,
        metric,
        gate: case.gate,
        metric2,
        quality_ratio: q,
        dose_mgy: dose,
        budget_mgy: case.budget_mgy,
        grade,
        points,
    }
}

/// Analytic charged dose for a protocol, mirroring each mode's dose
/// reporting (DE: two half-flux acquisitions; perfusion: 60 frames
/// at quarter dose = 15x; cardiac: prospective gate fraction).
/// Used to price the max-dose policy in validate() without running
/// eight very-high-dose simulations; score_case uses the simulated
/// output's dose, and the two agree by construction.
pub fn protocol_dose(case_id: usize, player: &Input) -> f64 {
    let inp = apply_case(case_id, player).clamped();
    match case_id {
        1 => 15.0 * inp.dose_mgy(),
        2 => inp.dose_mgy() * inp.gate_width,
        5 => {
            let mut lo = inp.clone();
            lo.kvp = inp.kvp_low;
            lo.log10_i0 = inp.log10_i0 - 2.0f64.log10();
            let mut hi = lo.clone();
            hi.kvp = inp.kvp_high;
            lo.dose_mgy() + hi.dose_mgy()
        }
        _ => inp.dose_mgy(),
    }
}

/// Sensible per-case protocols (the calibration reference). These
/// are starting points a good radiographer might pick, not optima:
/// several cases have headroom for excellent grades.
pub fn reference_input(case_id: usize) -> Input {
    let mut inp = Input::default();
    inp.campaign_case = case_id as i32;
    inp.geometry = 1;
    inp.method = 0;
    inp.views = 180;
    inp.filter = 2;
    inp.cutoff = 1.0;
    inp.kvp = 120.0;
    inp.mar = false;
    inp.bhc = false;
    inp.mocomp = false;
    inp.bowtie = 0.0;
    match case_id {
        0 => { inp.log10_i0 = 4.7; inp.filter = 3; inp.cutoff = 0.8; }
        1 => { inp.log10_i0 = 4.9; }
        2 => { inp.log10_i0 = 5.3; inp.views = 360;
               inp.gate_phase = 0.75; inp.gate_width = 0.15; }
        3 => { inp.log10_i0 = 5.0; inp.kvp = 140.0; inp.filter = 4;
               inp.mar = true; inp.bhc = true; }
        4 => { inp.log10_i0 = 5.0; inp.mocomp = true; }
        5 => { inp.log10_i0 = 4.9; inp.filter = 3; inp.cutoff = 0.7;
               inp.kvp_low = 80.0; inp.kvp_high = 140.0; inp.de_view = 1; }
        6 => { inp.log10_i0 = 4.8; inp.pcd_bins = 4; }
        _ => { inp.log10_i0 = 5.0; inp.filter = 3; inp.cutoff = 0.8;
               inp.tcm_strength = 0.8; inp.organ_sparing = 0.3; }
    }
    inp
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    Reference,
    /// Reference settings at minimum flux: cheap, fails quality.
    MinDose,
    /// Maximum flux: quality passes, budget busts.
    MaxDose,
}

pub fn policy_input(case_id: usize, policy: Policy) -> Input {
    let mut inp = reference_input(case_id);
    match policy {
        Policy::Reference => {}
        Policy::MinDose => { inp.log10_i0 = 3.5; }
        Policy::MaxDose => { inp.log10_i0 = 6.5; }
    }
    inp
}

/// Run all 8 cases under one policy (full simulations).
pub fn run_campaign(policy: Policy) -> Vec<CampaignResult> {
    (0..N_CASES).map(|id| {
        let out = simulate(&policy_input(id, policy));
        out.campaign.clone()
            .expect("campaign_case set => result attached")
    }).collect()
}
