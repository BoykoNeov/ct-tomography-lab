# CT Tomography Lab v0.5.0

Interactive computed-tomography simulator: Radon transform → sinogram →
filtered back-projection / fan-beam / iterative reconstruction, with the
dose-vs-quality-vs-motion game built in. One zero-crate Rust core powers
every surface, so desktop and browser can never drift apart.

## Run it

- **Windows (offline):** double-click `ct-gui.exe` — it serves the lab on
  127.0.0.1 and opens your browser. Close the console window to stop.
  `ct.exe` is the command-line version (`ct.exe list`, `ct.exe validate`).
- **Browser (single file):** open `index.html` — the Rust core is
  embedded as WASM, no server, no network.
- **Build from source:** `cargo build --release` (CLI + GUI),
  `./build-wasm.sh` (browser), `build-windows.bat` on Windows.
  Zero external crates; after installing Rust once, builds are offline.

New here? Press **Guided tour** (top right): twelve steps drive the
scanner through the aha moments — 1/r blur, dose/noise, sparse-view
rescue, cupping, metal, motion, dual-energy, K-edge, perfusion,
phase contrast — with before/after toggles and measured numbers.
Exiting restores your previous settings.

Reading the page: point at any image for its value; pointing at the
reconstruction draws that point's curve in the sinogram, and pointing at
the sinogram draws the ray. Drag on the reconstruction to change the
contrast. **Take snapshot** keeps a scan to compare the next one with.

## What you can do

- **6 phantoms** (Shepp–Logan, head with enhancing tumour, thorax,
  calibration disk with HU inserts, pelvis with metal hip, and a
  spectral disk with matched iodine/gadolinium inserts), each an
  ellipse composition, so every ray's path is analytic — the sinogram
  is exact, not rasterised.
- **Acquisition:** parallel- or fan-beam, views/detectors, angular range
  (limited-angle + Parker short-scan), kVp with a real polychromatic
  spectrum (beam hardening, cupping, iodine kVp trend), photon flux
  (Poisson noise = dose), patient motion (drift / sudden / breathing),
  angular + longitudinal tube-current modulation (16-slice
  head-to-pelvis stack, lens/thyroid/breast organ-dose proxies)
  with anterior organ sparing, and
  sinogram centre-of-mass motion compensation.
- **Reconstruction:** FBP with Ram–Lak / Shepp–Logan / Hann / cosine
  filters (or plain back-projection to see the 1/r blur), SART iterative
  with smoothing prior, **TV (ASD-POCS)** compressed sensing,
  **MBIR** penalised weighted least squares with count-based weights
  and an edge-preserving prior, **Learned PnP** — a tiny residual CNN
  denoiser (4 conv layers, 16 channels, 4,945 parameters) trained
  in-repo by `ct train` on synthetic low-dose FBP from this same
  core (soft/fat/bone/lung only: no metal, no iodine — its
  out-of-distribution erasure of the metal hip is measured by the
  anchors), alternating CNN denoise with data-consistency steps,
  model-based beam-hardening correction, NMAR metal-artifact reduction.
- **Scatter + bowtie:** kernel-model scatter with correction, bowtie
  fluence shaping (dose saving at matched centre noise).
- **Modes:** **dual-energy** (iodine map mg/mL, water map,
  virtual monoenergetic 40–140 keV), **cone-beam 3D + Feldkamp FDK**
  (axial/coronal/sagittal, off-plane HU drop quantified), **helical**
  (pitch, 180LI/360LI, SSP, windmill, over-ranging dose),
  **perfusion** (AIF + residue deconvolution → CBF/CBV/MTT maps,
  ischemic territory), **photon-counting** (2–4 energy bins,
  CNR-optimal weighting vs an energy-integrating detector at matched
  dose, iodine/gadolinium K-edge maps, charge-sharing and pileup
  toggles), **cardiac** (beating-heart phantom, ECG trace,
  retrospective phase gating, Agatston-like calcium score), and
  **tube-current modulation** (scout-derived angular mA curve plus
  a longitudinal head-to-pelvis stack: fixed vs angular-only vs
  full TCM at matched dose, per-slice noise uniformity, and
  lens/thyroid/breast organ-dose proxies), and **phase-contrast /
  dark-field** grating interferometry (absorption + electron-density
  + dark-field ε channels from one acquisition; cartilage nodule
  invisible in absorption at CNR 0.33, clear in phase at 4.4;
  emphysema slider collapses lung dark-field at fixed absorption
  HU; fringe-visibility noise scaling 1/(V₀√N); phenomenological
  grating model, parallel-beam), and **4D cone-beam** (breathing
  lung tumour, respiratory phase-binned FDK vs ungated smear,
  ITV/GTV margin ratio vs the analytic swept-sphere capsule,
  centroid excursion measured per bin; dose counted once for
  the whole rotation).
- **DICOM:** export the reconstruction as an uncompressed Explicit VR
  Little Endian CT image from the CLI or browser/desktop UI, and
  import a compatible single-slice DICOM for HU display. This is a
  deliberately small subset, not a PACS; it has not yet been tested
  against Romexis.
- **The game:** score = image quality (RMSE + lesion CNR) minus dose
  penalty, plus nine challenges (low-dose screening, metal hip,
  restless patient, sparse-view fast scan, dual-energy iodine,
  stroke perfusion, K-edge separation, freeze the heart, and dose
  modulation). Gantry animation shows the image emerging
  view by view.
- **Protocol campaign:** a shift in the CT suite — 8 cases (lung
  screening, stroke perfusion, calcium score at 95 bpm, metal hip,
  restless child, iodine quantification, K-edge separation,
  dose-capped TCM pelvis) under one cumulative 207 mGy dose budget.
  Patient factors are forced by the core; you choose the protocol.
  Tune until the live core-scored grade passes, then Scan to commit;
  pass all 8 inside budget to win the shift. Calibrated so both
  naive extremes lose: min-dose fails every quality gate, max-dose
  busts the budget 33× (`ct campaign [reference|mindose|maxdose]`).

## CLI examples

```
ct sim --phantom head --geometry fan --views 180 --i0 5.3
ct sim --phantom pelvis --mar --bhc --out recon.pgm
ct sim --phantom thorax --views 45 --method tv --prior 0.5
ct sim --mode de --kvplow 80 --kvphigh 140 --vmi 40
ct sim --mode cone --cone 10 --slicez 0.3
ct sim --mode helical --pitch 2 --slicez 0.3
ct sim --mode perfusion --i0 4.7
ct sim --scatter 0.3 --scorr --bowtie 0.7
ct sim --mode pcd --phantom spectral --pcdbins 4
ct sim --phantom head --method mbir --prior 0.15 --iter 15 --bhc
ct sim --phantom head --i0 4.3 --method pnp --iter 3 --prior 0.3
ct train           # retrain the CNN denoiser -> src/weights.rs (~4 min)
ct sim --mode cardiac --views 360 --heartrate 70 --gatephase 0.75 --gatewidth 0.15
ct sim --mode tcm --phantom pelvis --tcm 0.8 --organsparing 0.5
ct sim --mode tcm --tcm 0.4 --tcmlong 0.5 --organsparing 0.5 --tcmslice 5
ct sim --phantom head --motion 4 --mtype breathing --mocomp
ct sim --mode phase --emphysema 0.8 --visibility 0.3
ct sim --mode 4d --respamp 10 --respbins 6 --respphase 0.25
ct dicom --out recon.dcm --phantom head
ct dicom-info recon.dcm
ct sweep dose --phantom head --method sart
ct campaign        # protocol campaign, reference policy (also mindose|maxdose)
ct validate        # 110 validation anchors
```

## Docs

- `docs/MODEL.md` — equations, spectrum/materials, reconstruction math,
  metrics, known limitations.
- `docs/DECISIONS.md` — numbered decision log.

## Verification

`ct validate` (110 anchors) checks the ray tracer against the
closed-form ellipse Radon transform (<1e-9), HU calibration, fan vs
parallel FBP, Parker short-scan, noise ∝ 1/√dose, cupping + BHC,
metal streaks + MAR, SART vs FBP at low dose, dual-energy iodine
recovery (15.5 vs 18 mg/mL insert) and noise amplification vs error
propagation, FDK centre-plane exactness vs off-plane HU drop, TV
beating SART-blur at 45 views with sharper edges, scatter shading and
kernel correction, bowtie dose factor, helical SSP broadening /
windmill / over-ranging, perfusion CBF/CBV/MTT recovery with
noise sensitivity, photon-counting iodine/gadolinium recovery and
cross-talk, optimal-weighting CNR gain over an energy-integrating
detector, charge-sharing/pileup degradation, MBIR against FBP/TV,
cardiac gated calcium-score recovery, TCM matched-noise dose saving
and organ sparing, longitudinal-TCM full-vs-angular saving, slice-
noise uniformity, organ-proxy sparing at matched noise, mean-mA
renormalisation and legacy single-slice regression, motion-amplitude estimation and RMSE recovery,
DICOM round-trip / transfer-syntax rejection, phase/dark-field
cartilage CNR advantage (~12×), electron-density and dark-field ε
recovery, emphysema dark-field collapse at fixed lung HU,
visibility noise scaling, learned-PnP RMSE/noise gain over FBP and
MBIR at low dose, data-consistency rounds at limited angle,
out-of-distribution metal erasure and near-metal lesion contrast
loss, denoiser determinism and weights provenance, 4D gated
centroid/excursion/ITV-vs-capsule recovery, ungated smear peak
collapse, bin sparsity cost and zero-amplitude control, and campaign
calibration (reference policy 8/8 inside budget, min-dose fails
quality, max-dose busts budget, patient factors forced). `cargo test` runs
the same anchors plus API and DICOM invariants.

GitHub Actions (`.github/workflows/ci.yml`) runs the tests on Linux and
Windows for every push, and checks that `index.html` was built from the
current source. After changing `src/`, run `./build-wasm.sh` with the Rust
version named in that file and commit the page. Pushing a tag such as
`v0.5.0` publishes a release with the Windows programs. You can also
publish the release on GitHub's Releases page with a new tag; CI then adds
the files to it. The tag must match the version in `Cargo.toml`.
