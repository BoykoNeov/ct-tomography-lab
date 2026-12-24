# Decision log — CT Tomography Lab

- **D1. One zero-crate Rust core** for CLI, Windows GUI (embedded UI on
  127.0.0.1) and browser (WASM, hand-written extern "C", base64-embedded
  single file). Same pattern as the semiconductor / Black Sea labs; no
  parallel JS physics that can drift.
- **D2. Analytic ellipse phantoms, exact ray tracing.** Sinogram from
  quadratic ray/ellipse intervals, never rasterised. Validation anchor:
  closed-form ellipse Radon transform.
- **D3. Painter's-algorithm composition** (topmost ellipse defines
  tissue), superseding additive increments. Additive spectral
  composition let a negative soft-tissue increment cancel skull bone at
  high energy and exaggerated beam hardening ~5× (brain −300 HU).
- **D4. Diluted-contrast spectral model:** iodine ellipses carry a
  soft-tissue base + iodine increment, so enhancement HU rises at low
  kVp, falls at high kVp, never inverts.
- **D5. Reference energy 65 keV + water calibration** per kVp (real
  scanners calibrate water to 0 HU); mono mode runs at 65 keV exactly.
- **D6. Kramers energy-fluence spectrum** w(E) ∝ E·(kVp−E) with Al
  filtration (energy-integrating detector), 9 bins.
- **D7. FBP filter cutoff matched to pixel Nyquist** and 8× FFT
  zero-padding (2× padding underestimates μ ~6% via ramp-kernel tails).
- **D8. Generalized Parker weights** for fan-beam: unique rays 1,
  conjugate pairs ½, smooth transitions — short scans ≥~200° work,
  full scan reduces to the standard ½.
- **D9. SART with blur-blend prior** (TV-lite), monoenergetic forward
  model; BHC precorrection is the intended fix for spectrum mismatch.
- **D10. Model-based BHC** (segment bone, solve per-ray water path
  under the true spectrum) instead of water polynomial — bone rays are
  the ones that darken the brain. Metal/starved rays skipped.
- **D11. NMAR** with segmented prior + metal reinsertion; MAR runs
  before BHC (cleaner bone segmentation). Trace known analytically —
  documented idealisation.
- **D12. Metrics:** soft-tissue RMSE as streak index; cupping from
  per-phantom soft-tissue ROI pair; score rewards CNR/RMSE per dose.
- **D13. Challenge thresholds calibrated to measured metric scales**
  (low-dose CNR≥3 via Hann/cutoff; metal streak ≤80 via MAR; restless
  RMSE ≤175 — motion inconsistency is mostly unfixable, honestly;
  sparse-view RMSE ≤80 via SART).

- **D14. v0.2 modes share the Output/flat layout** (append-only:
  header slots 36–54, extra images + curve2 appended, layout version
  2). Standard-mode flat size is unchanged; UI relabels metric cards
  per mode instead of inventing new surfaces.
- **D15. Dual-energy basis calibrated on the transmitted spectrum**
  through 12 cm water, not incident-spectrum mean energies — the
  latter underestimated iodine ~30% (beam hardening through the
  patient). Dose split half/half between kVp pair; FBP each (no
  iterative DE); BHC forced off (it maps to a different scale).
  Two-material water/iodine only: bone leaks into the iodine map,
  kept visible. Iodine-map CNR does *not* beat single-energy CNR at
  split dose in this model (decomposition noise ~2.4×) — the win is
  quantification + VMI contrast; documented, not hidden.
- **D16. Cone-beam FDK** on a 3D ellipsoid head phantom (axis-aligned,
  no rotation) with matched sphere pair + Defrise discs so Feldkamp
  incompleteness is a measured number, not a vibe. Virtual detector
  at iso-centre, square pixels, grid ≤128, nz=N/2.
- **D17. TV = ASD-POCS** (SART data step λ=0.5 from FBP init, TV
  gradient substeps, step = prior × max(data-step RMS change, 8 HU
  floor), Huber eps 0.005). Pure ASD-POCS step decay let TV stop
  acting; the floor fixes it. TV wins sparse-view, loses to
  SART-blur at full data (projector mismatch) — both measured.
- **D18. Scatter kernel** S = frac·conv(T(1−T)) over the detector
  (smooth across the shadow edge; earlier conv(T)·(1−T) put a step
  at the edge and rang). Correction = fixed-point kernel subtraction.
  Bowtie fluence 1−b·u² per ray; dose factor 1−b/3 exactly.
- **D19. Helical z-interpolation is per-ray** (180LI conjugate ray,
  360LI same ray ±1 rotation), then standard fan FBP. View-weighting
  was tried first and streaked like limited-angle (measured, rejected).
  Thin-slice cross-sections of the 3D phantom; SSP = rect(w) ⊗
  interpolation triangle; over-ranging vs 12.5 cm scan length.
- **D20. Perfusion** gamma-variate AIF, exponential residue,
  Tikhonov deconvolution (λ=0.5·‖A‖) with temporal+spatial smoothing
  and smoothed-residue max (raw max is noise-biased). Frame noise
  from the 2D noise theory ×0.30; total dose = 15× single-rotation
  dose at same flux (quarter-dose frames, toy calibration).

## v0.3.0 decisions

- **D21. Photon-counting uses a fine photon-fluence spectrum** rather
  than reusing the EID energy-fluence bins. Gadolinium (K edge
  50.2 keV, modelled ~3× jump) and a matched iodine/Gd spectral
  phantom were added; the first bin threshold sits at the K edge.
  Basis calibration follows D15 (transmitted spectrum through 12 cm
  water). Optimal weighting is compared with EID at matched incident
  fluence/dose. Charge sharing (one-bin-down fraction) and pileup
  (uniform count loss) are phenomenological and deliberately
  uncorrected, so their quantification bias is visible. Two-bin
  three-material decomposition is underdetermined and left to fail
  visibly in the K-edge challenge.
- **D22. MBIR is PWLS with count-proportional weights**, a
  Charbonnier edge-preserving prior, six ordered subsets, diagonal
  surrogate preconditioning, β=0.02·prior and relaxation 0.4 after
  tuning against semi-convergence. It fixes the TV full-data failure
  in the monoenergetic test and wins the low-dose sparse test, but
  the bilinear/monoenergetic forward model still mismatches exact
  polychromatic acquisition; BHC is the intended precorrection and
  the limitation is documented rather than tuned away.
- **D23. Cardiac mode is retrospective gating on a dynamic phantom**
  with fixed-duration systole in seconds, parallel subset FBP with
  angular-gap weights, internal ×3 view oversampling at nominal
  reported dose, and Agatston-like scoring against known plaque
  truth. Prospective dose fraction is reported as gate width.
  Peak plaque HU/score recovery, not RMSE alone, are the freeze
  metrics because wider gates gain views.
- **D24. TCM is scout-centre-ray angular modulation**, capped and
  renormalised to mean mA=1 so dose comparisons are matched by
  construction. Organ sparing and the anterior organ value are
  explicit proxies. Benefit is reported per phantom: strong on the
  elliptical pelvis, neutral/slightly negative on head/thorax ROIs;
  no universal dose-saving claim.
- **D25. Motion compensation estimates shifts from sinogram COM.**
  Parallel data uses the exact COM sinusoid residual. Fan data
  subtracts COM of a forward-projected preliminary reconstruction
  (two passes), after direct fan COM and fan-to-parallel rebinning
  were measured worse. Breathing/drift recover substantially; the
  sudden-jump fan case worsens and is documented as the failure
  mode. Restless-patient threshold recalibrated 175 → 120 HU.
- **D26. DICOM is a hand-written Explicit VR LE subset**: signed
  16-bit HU, placeholder demographics, private unregistered UID
  root, tolerant tag skipping on import, explicit rejection of
  other transfer syntaxes. Not a PACS; Romexis compatibility is
  untested and is the user's real-world check.
- **D27. Flat layout version 3** keeps the append-only layout but
  marks modes 5–7, MBIR method 3, standard-mode mocomp aux, and the
  separate DICOM-import flat form (mode 8). New `ct_sim` arguments
  and `/api/sim` keys are appended consistently; physics remains
  only in Rust.

- **D28. Protocol campaign scoring lives in the core**
  (`src/campaign.rs`): 8 cases over existing modes, patient factors
  forced by `apply_case` (phantom/mode, breathing, heart rate,
  spectrum, grid/rays, fixed per-case seed; TCM only in its case),
  quality ratio q = min of capped metric-vs-gate components
  (secondary components stop blur/noise-boost gaming: CNR floors,
  plaque peak, quantification accuracy, cross-talk, organ proxy).
  UI holds progression state only; metric/gate/q/grade/points/
  budgets travel in spare flat header slots 55–63 (append-only,
  layout version stays 3), `ct_sim` gains an appended
  `campaign_case` argument, `/api/sim` a `campaign` key, CLI
  `ct campaign` + `ct sim --campaign N`. Cardiac charged dose is
  prospective (dose × gate width) so gate width is a dose choice.
- **D29. Campaign calibration is measured, both extremes lose.**
  Reference policy (sensible per-case protocols): 8/8 pass,
  178.4/207 mGy, 674 pts. Min-dose (I₀=10^3.5): 0/8 pass, 6.9 mGy,
  144 pts (fail points scaled by q²). Max-dose (I₀=10^6.5): 8/8
  quality, 6857.9 mGy = 33× budget, 545 pts. Gates/shares were set
  from measured reference/min/max runs, then asserted by six
  anchors (max-dose priced analytically to keep validate() fast).
  Perfusion's 135 mGy share dominates the 207 mGy total — an
  honest consequence of the 15× frame-dose model, and the main
  place a player can bank dose for other cases.

- **D30. Phase/dark-field is mode 9** (mode 8 stays the DICOM-import
  flat form) with a phenomenological grating model: retrieved
  absorption / differential-phase / visibility-loss signals modelled
  directly, per-ray noise σ ∝ 1/(V₀√N) (dark-field √2/(V₀√N) as in
  visibility estimation; phase K=120 calibrated to ~0.8% density
  noise at default dose, not derived from a grating design).
  Differential phase is integrated along the detector with endpoint
  detrending, then FBP — Hilbert-filter-equivalent in exact
  arithmetic, chosen because it reuses the existing FBP. Ellipses
  gain ρ_rel/ε fields (material defaults; phase phantom overrides).
  Parallel-beam forced (as cardiac): fan FBP's ~+25 HU uniform bias
  measured +2.5% density on muscle, corrupting quantification;
  parallel recovers cartilage +6.38% vs +6.5% truth. Flat layout
  append-only (aux + extra1/2/3 meanings for mode 9, version stays
  3); ct_sim/api/CLI gain emphysema + visibility. Measured default
  cartilage CNR 4.4 phase vs 0.33 absorption (~13×).
- **D31. Emphysema isolates microstructure:** the slider scales lung
  ε by (1−0.8·emphysema) with absorption density held fixed, so the
  dark-field collapse (0.37× at 0.8) at unchanged lung HU (−700) is
  the measured point; the real HU coupling (hyperinflation) is
  documented as switched off, not hidden. Cartilage density/
  attenuation decoupling (+6.5% ρ, +12 HU) is likewise exaggerated
  for legibility and labelled phenomenological in UI + docs.

- **D32. Learned denoiser trained in-repo, distribution stated.**
  Method 4's CNN (4 valid 3×3 convs, 16 channels, 4,945 params,
  residual on HU/500 clamped to HU −1250…1500) is trained by
  `ct train` (hand-written backprop + Adam, zero crates) on
  randomised ellipse phantoms pushed through the core's own
  acquire+FBP — soft/fat/bone/lung only, no metal/iodine/motion/
  scatter, log₁₀I₀ 4.0–5.7, grid 128. Shipped weights are the
  actual output of the default run (seed 12345, 192+32 pairs,
  16×1024 patches, ~4.1 min wall; train loss 0.00670, val
  0.00758, held-out RMSE 75.1→43.5 HU), provenance in the
  generated `src/weights.rs` header; no hand-tuned weights.
  Target is clean phantom HU (denoise + mild deblur, with the
  hallucination caveat documented). Trainer is native-only
  (`#[cfg(not(wasm32))]`); the browser ships inference weights.
- **D33. PnP formulation measured, OOD failure anchored.**
  Alternating denoise + data consistency only works here with
  (a) one simultaneous Landweber DC step (sequential SART subsets
  = full data fit, undoes the denoiser) and (b) denoise strength
  decaying ×0.35/round (net is not idempotent; constant strength
  RMSE 37→59 HU over 4 rounds). Rounds capped at 6, prior slider
  = strength (0.3 = full), no new flat slots/ct_sim args. Head
  low-dose PnP×3 RMSE 41.3 vs FBP 65.8 / MBIR 66.2; DC rounds
  pay at limited angle (462→352 HU). OOD is a feature of the
  lesson, anchored not hidden: metal ROI 5454→1514 HU without
  MAR, near-metal lesion contrast 35→17 HU with MAR+BHC, lesion
  contrast shrink in-distribution documented alongside CNR.

- **D34. 4D cone-beam is mode 10** (8 stays DICOM-import, 9
  phase/dark-field): breathing thorax ellipsoid volume reusing
  cone acquisition/FDK, tumour sphere r = 11.25 mm moving
  sinusoidally (SI amplitude slider = peak displacement, AP
  0.35x in phase), exact per-view ellipsoid ray tracing. One
  rotation spans 29 breathing cycles (~2 min at 4 s period);
  views sorted into 4/6/8/10 phase bins, FDK per bin. Dose is
  counted once on total views (retrospective sorting costs
  views per image, not dose). Only ungated + selected-bin
  volumes are full-size; other bins are ROI-only reconstructions
  for centroid/ITV/MIP, keeping the preset (grid 64, 240 views,
  128 rays) at cone-preset cost. Flat layout append-only (aux +
  extras + curve2 meanings for mode 10, nt = views in bin,
  version stays 3); ct_sim/api/CLI gain resp amp/bins/phase.
  Measured noiseless: centroid error 0.64 mm at 3.9 mm voxels,
  excursion 18.9/20 mm, ITV/GTV 2.45 vs capsule 2.41, gated
  peak 50 HU vs ungated -97 (smear).
- **D35. Bin views carry angular-gap weights.** Views in a bin
  arrive in clusters (one per breath); uniform d-beta weighting
  overweights clusters and gated HU overshot ~3x at 13 cycles
  (peak 242 vs 74 HU ungated static, measured). Trapezoid
  weights (beta_next - beta_prev)/2 within the bin (as cardiac
  subset FBP) plus 29 cycles (near-uniform phase-vs-angle
  coverage) brought the static gated peak to 39 vs 43 HU
  ungated and the moving gated peak to truth. Sparsity cost is
  anchored, not hidden: static gated/ungated slice RMSE 2.26
  at 31 vs 180 views; 10 bins inflates the threshold ITV union
  (ratio 2.80) via streaks, documented in MODEL.md.

- **D36. Longitudinal TCM is a mode-7 stack, gated by strength.**
  `tcm_longitudinal = 0` keeps the legacy single-slice angular
  TCM bit-for-bit (campaign TCM case and challenge unchanged,
  forced in `campaign::apply_case`); > 0 scans a 16-slice
  head→pelvis stack (scaled templates, pelvis metal → bone)
  comparing fixed / angular-only (per-slice renormalised) / full
  angular×longitudinal (jointly renormalised, mean mA = 1 over
  slices×views) at matched total dose. FBP only, grid/views/rays
  capped (96/180/192) for WASM interactivity; flat layout
  append-only (aux/curve2/extra3 meanings for the stack, nz = 16,
  version stays 3); ct_sim/api/CLI gain tcmlong + tcmslice.
- **D37. Longitudinal scout signal is mean centre-ray attenuation
  S(z), not the AP topogram integral.** The integral was
  implemented first and measured worse: it cuts thorax mA for the
  lungs while mediastinal noise is heart/spine-driven, and
  mean-noise saving went negative (−21% at strength 0.6, CV still
  improved 0.26 → 0.10). S(z) (AP+LAT scout analogue) at angular
  0.4 / longitudinal 0.5: saving full 2.8% vs angular-only 1.4%,
  CV(z) 0.268 → 0.128. Per-slice noise is seed-difference over
  the soft-tissue mask, not one ROI (correlated FBP noise made
  ROI estimates erratic slice-to-slice, measured). Headline
  benefit is uniformity + organ proxies; over-modulation
  (angular 0.8 or longitudinal ≥ 0.6) reverses the mean-noise
  saving and is documented, not tuned away.
- **D38. Organ proxies are angle×slice-proximity weighted mA.**
  Lens (slice 1), thyroid (2), breast (5–6):
  exp(−((z−z_organ)/1.1)²) × (0.15 + 0.85·max(0,sin β)²), the
  legacy anterior weighting, so fixed mA = 0.363 per organ.
  Sparing cuts anterior mA on organ slices before joint
  renormalisation (compensation can come from other slices).
  Measured full/fixed: lens 0.365/0.363 (head gains dose),
  thyroid 0.237/0.363, breast 0.312/0.363; sparing 1.0 → mean
  proxy ~0.80× at matched mean noise. Explicitly not dosimetry.

- **D39. v0.4.1 interface regroup + hover/hold help (UI-only).**
  Page organised into six numbered sections (1 Mode · 2 Images ·
  3 Scan protocol · 4 Results · 5 Files, campaign & challenges ·
  6 Explainer) with subheads inside Acquisition (Geometry &
  exposure / Patient, scatter & bowtie) and Reconstruction
  (Algorithm / Corrections / Grid & noise). No control moved
  between panels and no physics/core change, so every calibrated
  challenge/campaign threshold is untouched. Help is a custom
  tooltip (not `title=`, which touch devices never show): hover
  or keyboard focus on desktop, ~0.9 s hold on touch with the
  subsequent click suppressed so exploring help cannot change a
  setting. Coverage: 128 targets (69 by id incl. metric cards and
  stage canvases, 38 segmented buttons, window presets, campaign
  and challenge buttons), each stating what it does and what to
  watch. Defaults audit: every mode-tab preset, all five methods,
  all six phantoms and all eight campaign starting presets run
  through the WASM core — see checkpoint for numbers; no broken
  default found, so no preset/core default was changed.

- **D40. v0.4.2 guided tour (UI-only).** Twelve steps drive the
  real simulator state (reset to documented defaults + step
  preset per step) through the aha moments: 1/r blur → ramp
  filter, dose/noise + Hann trade, sparse-view TV rescue,
  cupping → BHC, metal → NMAR, breathing → motion compensation,
  dual-energy iodine, photon-counting K-edge, perfusion stroke,
  phase-contrast cartilage, campaign invitation. Steps with a
  before/after pair get a toggle button. Every number quoted in
  tour text was measured through the WASM core at exactly that
  preset (seed 1) — e.g. plain BP RMSE 726 → Ram–Lak 51 HU,
  low-dose CNR 0.94 → Hann 3.42, motion RMSE 180 → 93 HU.
  Overlay card + highlighted target scrolled into view, progress
  bar, Next/Back/Skip, arrow keys/Esc, Next disabled while the
  core is busy. Exiting (finish, Skip or Esc) restores the
  pre-tour state snapshot (S + window); campaign/challenge are
  exited on tour start. No physics/core change.

- **D41. v0.5.0 physics corrections.** An audit against closed-form
  cases found and fixed: a water error of up to +31 HU in fan-beam FBP
  (hence no more "+25 HU fan bias", which D30 worked around); wrong
  short-scan weights; a 180LI partner taken from the wrong side of the
  slice; helical slices turned by 180° against the truth image; BHC
  applied on the wrong scale; MBIR rim pixels running away to 15,000 HU;
  PCD weighted images scaled by the iodine gain, so air was not −1000 HU;
  the perfusion result missing its sinogram block, which shifted every
  later array in the interface; dose ignoring detector count and pitch.
  RMSE of the default head scan rises (54 → 68 HU): parallel and fan
  now agree, and the old fan bias had hidden part of the beam hardening.
- **D42. TV and MBIR anchors are absolute limits.** They were ratios to
  FBP. FBP improved, so the ratios failed although TV and MBIR had not
  become worse. Limits: TV < 80 HU, MBIR < 50 HU, noiseless full view.
- **D43. Denoiser retrained on the corrected FBP** with the unchanged
  `ct train` defaults. Over 8 protocols × 4 seeds RMSE is lower in seven
  and higher on the metal pelvis (119 → 126 HU), which is outside its
  training data.
- **D44. TCM saving from expected noise.** See MODEL.md, mode 7. The
  stroke challenge gate moved from 0.55 to 0.60, because at seed 1 the
  only way to pass 0.55 was lowering kVp, which cut the dose without
  affecting the image. Ignored settings no longer change the dose.
- **D45. Interface rebuilt.** Large reconstruction with settings beside
  it; perceptual colour maps for quantities, diverging maps for signed
  data; charts show values on hover; pointing at a pixel draws its curve
  in the sinogram; snapshots compare two scans; the WASM core runs in a
  worker. Controls a mode ignores are greyed. This replaces the page
  layout of D39.
- **D46. NIST attenuation data.** The hand-shaped curves are replaced by
  the NIST tables (Hubbell and Seltzer). The old ones were 21% low for
  bone at 35 keV and 67% high for iodine at 125 keV, and gave fat a
  stronger energy dependence than water; it is weaker. Tables are
  embedded, so builds stay offline and free of crates.
- **D47. Contrast is defined by concentration.** 1 mg/mL used to be
  +25 HU for both agents; at 65 keV NIST gives 30.8 (iodine) and 48.1
  (gadolinium). The 18 and 3 mg/mL inserts keep their concentration and
  change HU. Structures without a stated concentration keep their HU.
- **D48. The metal hip is solid titanium,** μ_rel 14.49 instead of 10,
  which matched no solid implant metal. Streaks are about a third
  stronger. The metal case's reference protocol now uses the cosine
  filter to reach CNR 1.4; no campaign or challenge gate changed.
- **D49. Denoiser retrained on the new physics,** so `ct train` still
  reproduces the shipped weights. Quality is a wash over 8 protocols ×
  4 seeds: thorax and calibration disk 3–10% better, head and pelvis
  1–4% worse.
- **Left as they are:** nine spectrum bins, and perfusion frame noise
  from a simplified formula. Both are approximations, not errors.
