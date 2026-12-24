# CT Tomography Lab — model

Figures marked *measured* that `ct validate` also checks are current for
the current source. A few spot measurements (4D and cardiac details, the longitudinal
TCM table) date from v0.4.

## Geometry and units

Phantom coordinates live in the unit disk; 1 unit = 12.5 cm, so the
field of view is 25 cm (head / small body section). μ_rel is attenuation
relative to water at the 65 keV reference energy
(μ_water(65 keV) = 0.1987 cm⁻¹); HU = 1000·(μ_rel − 1).
Fan-beam source–isocentre distance D = 3 units (37.5 cm), equiangular
detector arc, half fan angle ≈ 19.5°.

## Phantoms (painter's algorithm)

Each phantom is a list of rotated ellipses with absolute μ_rel and a
material; where ellipses overlap, the last (topmost) covering ellipse
defines the tissue. Six phantoms: Shepp–Logan, head (scalp/skull/
brain/ventricles/iodine tumour/calcification/sinuses), thorax (lungs/
heart+contrast/spine/ribs/nodule), calibration disk (water + bone/
iodine/low-contrast/fat/lung/air inserts), pelvis with metal hip
prosthesis, and a spectral disk with matched 18 mg/mL iodine and
gadolinium inserts plus bone and low-contrast inserts.

Gadolinium is a seventh material; its K edge at 50.24 keV raises
attenuation 4.9×. The metal hip is solid titanium (μ_rel 14.49 at
65 keV). Contrast inserts are defined by concentration: at 65 keV
1 mg/mL adds 30.8 HU for iodine and 48.1 HU for gadolinium, so the
18 mg/mL inserts are +554 and +865 HU and the 3 mg/mL head tumour is
+92 HU above brain. Diluted contrast: an iodine
or gadolinium ellipse carries a soft-tissue `base`
component; spectrally μ(E)/μ_ref = base·ratio_soft(E) +
(μ_rel − base)·ratio_iodine(E). An enhancing tumour is brain plus a
little iodine, not a blob of pure iodine — this is what makes its HU
rise at low kVp and fall at high kVp without ever going dark.

## Acquisition (exact ray tracing)

For each view/detector ray, ellipse intersection intervals are computed
analytically (quadratic), sorted into segments; each segment contributes
its material's weighted path length. No rasterisation anywhere in the
forward model. The closed-form ellipse Radon transform
p(s,θ) = 2ρab/w²·√(w²−(s−s₀)²), w² = a²cos²(θ−φ)+b²sin²(θ−φ), is the
validation anchor for the ray tracer (agreement < 1e-9).

Spectrum: 9 energy bins (35–125 keV), Kramers energy fluence
w(E) ∝ E·(kVp−E) with aluminium filtration suppressing the soft end;
mean energy ≈ 71 keV at 120 kVp. Materials have spectral shapes
ratio_mat(E) = μ_mat(E)/μ_mat(65 keV) from the NIST mass attenuation
tables of Hubbell and Seltzer (SRD 126, `src/nist.rs`): cortical bone
and adipose tissue (ICRU-44), titanium, iodine, gadolinium, and water,
which soft tissue and lung also use. Cubic log-log interpolation between
the table energies, never across a K edge, agrees with the independent
xraylib library to 0.25% (titanium above 100 keV: 0.4%). Transmission
T = Σ_E w_E exp(−Σ_mat μ_ref·ratio_mat(E)·path_mat); p = −ln T.
Beam hardening (cupping, dark bands, metal streaks) emerges from this,
it is not painted on. Monoenergetic mode runs at 65 keV by default (`mono_kev` adjustable;
water calibration divides by μ_water(E)/μ_water(65)).

Noise/dose: detected counts ~ Poisson(I₀·T), p_meas = −ln(max(c,½)/I₀).
I₀ is photons per ray (10^3.5…10^7 in the UI). Toy CTDIvol calibration:
I₀=2·10⁵, 120 kVp, 360 views, 256 detectors ≈ 40 mGy, scaling with
fluence, views, detector count and kVp^2.5; helical dose also scales
with 1/pitch. Settings a mode does not model do not change its dose. Seeded RNG (splitmix64) — same seed, same scan.

Motion: per-view rigid transform of the phantom (drift, sudden shift,
breathing sinusoid), amplitude in mm. Angular range < 360° gives
limited-angle / short-scan data; views down to 12 give sparse-view
streaks.

Tube-current modulation (TCM): a scout is modelled by the centre-ray
attenuation in each view. The mA factor is proportional to
exp(strength·(p_centre − mean p_centre)), capped before renormalisation
to mean mA = 1, so total dose is unchanged by construction. Optional
organ sparing multiplies anterior views by
1 − 0.65·sparing·max(0,sin β)^4 before the same renormalisation. The
reported anterior organ value is a relative proxy,
mean[mA(β)·(0.15 + 0.85·max(0,sin β)^2)], not dosimetry.
Longitudinal (z) modulation (mode 7 with `tcm_longitudinal > 0`)
scans a 16-slice body stack — head (lens level) → neck (thyroid) →
thorax (breast) → abdomen → pelvis, slice templates scaled per z,
the pelvis prosthesis replaced by bone so metal streaks do not
dominate the noise comparison. The longitudinal scout signal is
S(z) = mean over views of the centre-ray attenuation (the AP+LAT
scout pair of a real scanner, averaged over the rotation here);
the z factor is exp(longitudinal·(S(z) − mean S)), capped to
[0.25, 3] like the angular factor, and the combined
angular×longitudinal×sparing mA(z, β) is renormalised jointly
over slices×views to mean 1 — matched total dose, with dose moved
from thin neck/thorax slices to thick abdomen/pelvis/head slices.
An AP-topogram attenuation integral was tried first and measured
worse: it cuts thorax mA for the lungs while mediastinal noise is
heart/spine-driven, and the mean-noise saving went negative
(uniformity still improved). Organ sparing in stack mode cuts
anterior current by 1 − 0.65·sparing·g(z)·max(0,sin β)^4 with
g(z) the strongest organ slice-proximity at that slice. Organ
proxies for lens (slice 1), thyroid (slice 2) and breast
(slices 5–6) accumulate mA weighted by slice proximity
exp(−((z−z_organ)/1.1)²) and the anterior angle weighting above,
so fixed mA reads 0.363 for every organ at full range. These are
relative proxies, not dosimetry: no depth attenuation, scatter,
or organ mass. `tcm_longitudinal = 0` keeps the legacy
single-slice angular TCM exactly (campaign/challenge unchanged).

Water calibration: reconstructions are divided by the factor a 12 cm
water path produces for that spectrum, so water reads ≈0 HU at any kVp,
as on a real scanner. Noiseless mono water is within 2 HU at five
positions in parallel, 360° fan and 220° short scans (anchored).

## Reconstruction

**FBP, parallel:** each projection is ramp-filtered in the frequency
domain (8× zero-padding — the ramp kernel's 1/s² tails make 2× padding
underestimate μ by ~6%), with Ram–Lak / Shepp–Logan (sinc) / Hann /
cosine apodisation and a cutoff matched to pixel Nyquist. Back-projection
is the angular integral with redundancy weights (directions measured
from both sides count half). Filter = none is plain back-projection,
scaled so a water disk centre reads roughly right; the 1/r blur is the
point.

**FBP, fan:** equiangular Kak–Slaney form — cos γ weighting, Parker
redundancy weights (unique rays count 1, conjugate pairs ½ each, smooth
transitions; full 360° scan reduces to the usual ½), ramp filter along
γ, back-projection with D/L² weighting. The minimum short scan is 180° plus the fan angle, about 219°. Below it
the data are incomplete and limited-angle artefacts appear.

**SART iterative:** ray-driven bilinear forward projector with matched
adjoint, one subset per view, relaxation 0.8, non-negativity clamp,
optional smoothing prior (blend with 3×3 blur each iteration — a cheap
TV-lite). RMSE-vs-iteration is reported. The forward model is
monoenergetic at the reference energy, so polychromatic data has a
model mismatch that BHC precorrection removes — as in practice.

**TV (ASD-POCS, method 2):** initialised from FBP; each iteration is a
SART data-consistency step (λ=0.5) followed by 25 TV gradient-descent
substeps (isotropic TV, Huber eps 0.005 μ_rel). Total TV step per
iteration = prior × max(RMS change from the data step, 0.008 μ_rel
floor) — the floor stops TV switching off as the data step converges.
Measured by the anchors: thorax 45 views TV/SART-blur RMSE 0.84 and
edge width 0.80; head 45 views + BHC streak 0.45× FBP. At full
data/noiseless, TV RMSE is 72.6 HU, about twice FBP (bilinear projector
mismatch);
modest iterations (5–15) and prior 0.3–0.5 work best.

**MBIR (method 3):** penalised weighted least squares,
min_x Σ_i w_i(p_i − [Ax]_i)² + βR(x), using the same bilinear
ray-driven projector/adjoint pair as SART. Statistical weights
w_i = clamp(exp(−(p_i−2.2)), 0.002, 20) are proportional to detected
counts, so photon-starved rays are trusted less. R is a
Charbonnier/Huber-like edge-preserving prior (gradient epsilon
0.01 μ_rel); β = 0.02·prior, relaxation 0.4, six interleaved ordered
subsets, a diagonal surrogate preconditioner whose curvature has a floor (rim
pixels that few rays cross used to run away to 15,000 HU), and FBP
initialisation.
Measured: monoenergetic noiseless head, MBIR RMSE 45.9 HU; low-dose
90-view BHC head (I₀=10^4.3), MBIR 61.5 HU (prior 0.3, 10 iterations)
vs FBP 83.3 and TV 95.7. At the default polychromatic dose it gives
55.4 vs 63.0 HU for FBP, with lower noise and higher CNR.
BHC precorrection remains the spectrum-mismatch fix.

**Learned plug-and-play denoiser (method 4):** a tiny residual CNN
(4 valid 3×3 convolutions, 1→16→16→16→1 channels, ReLU, 4,945
parameters, 9×9 px receptive field) predicting the residual on
HU/500 clamped to [−2.5, 3.0] (HU −1250…1500); inference
replicate-pads by the 4 px halo, f32, deterministic. Weights are
baked into `src/weights.rs`, generated by actually running
`ct train` (`src/train.rs`: hand-written backprop + Adam, zero
crates; provenance header in the generated file). Training data
comes from this core itself: randomised ellipse phantoms at grid
128 — body ellipse (a 0.68–0.95, b 0.58–0.90, μ 0.92–1.00),
head-like skull+brain with p=0.35, lung pair with p=0.55
(non-head), 6–14 blobs (soft μ 0.94–1.09, half low-contrast
1.0±0.015–0.06; fat 0.87–0.95; bone 1.5–2.3; lung/air 0–0.35;
semi-axes log-uniform 0.03–0.28) — materials **only
soft/fat/bone/lung: no metal, no iodine/gadolinium, no enhancing
tumour**. Acquisition per phantom through `acquire` +
`pipeline_mu` FBP: fan p=0.75 else parallel, views
{60,90,120,180,180,240,360}, rays 224, log₁₀I₀ uniform 4.0–5.7,
kVp 90–140, mono p=0.15, filter Shepp–Logan/Hann/Ram–Lak/cosine
0.6/0.2/0.1/0.1, cutoff 0.8–1.0, BHC p=0.25 (polychromatic
only); no motion/scatter/bowtie/TCM/MAR. Target is the clean
phantom HU, so the net learns denoise + mild deblur toward truth.
Shipped run (seed 12345): 192 train + 32 held-out val pairs,
16 epochs × 1024 patches (48×48 in → 40×40 out, dihedral
augmentation, batch 8, Adam lr 2·10⁻³ cosine), 16,384 patch
samples; 135 s in total on four cores. Final train loss 0.00490, val loss
0.00579 (MSE in (HU/500)²); held-out val RMSE FBP 72.8 → denoised
38.0 HU (post-processing only).
Reconstruction alternates denoise and data consistency
(plug-and-play): x ← x + α_r(CNN(x) − x) with α = clamp(prior/0.3)
(prior slider = strength, 0.3 = full) decaying ×0.35 per round,
then one simultaneous Landweber data-consistency step
(λ=0.5, forward model calib·A x in calibrated μ units, the
denoiser's training units); rounds = iterations slider, capped
at 6, final round denoise-only. Two formulation lessons, measured on the first version: sequential per-view SART subsets are a full data fit in
one sweep and undo the denoiser, and the net is not idempotent
(applied to a clean image it keeps shrinking contrast — constant
strength took head low-dose RMSE 37→59 HU over 4 rounds, lesion
57→20 HU), hence the simultaneous step + strength decay.
Measured (head, I₀=10^4.3, 180 views, grid 128): FBP RMSE 74.0 /
noise 45.6 HU; PnP ×1 (post-denoise) 36.7 / 6.6; PnP ×3 35.3 / 4.2;
MBIR ×10 65.4. Extra rounds buy consistency where FBP is
inconsistent: limited-angle 120° RMSE falls to 0.75× from ×1 to ×4.
Lesion contrast is the price even in-distribution: head tumour contrast
80 HU (FBP) → 62 (×1) → 54 (×3) while CNR rises on noise collapse —
check contrast, not just CNR. Out-of-distribution failure, quantified:
the pelvis metal hip (never trained, input-clamped) keeps only 0.25× of
its FBP HU, partly erased toward bone; with MAR+BHC the
near-metal lesion, already faint in FBP, disappears completely. Iodine structures, motion, scatter
and sparse-view streak geometry beyond the training views set
are likewise unseen. The 6-round cap bounds the run time. Method 4
applies wherever `pipeline_mu` runs (standard mode, TCM and
phase-contrast absorption channels); DE/PCD/cardiac force FBP as
before. No new flat-layout slots or `ct_sim` arguments: method=4
in the existing slot, prior/iterations sliders carry
strength/rounds, `/api/sim` keys unchanged.

**Motion compensation:** per-view detector-direction shifts are
estimated from the sinogram centre of mass (COM). For parallel data
the static-object law COM(θ)=a·cosθ+b·sinθ is fitted and the residual
is the shift. Fan COM is distorted by magnification and object
structure, so the COM of a forward-projected preliminary FBP image is
subtracted instead; two estimation/correction passes are used. Rows
are resampled p_corr(s)=p_meas(s+δ) before MAR/BHC/reconstruction.
Measured on the head phantom: parallel monoenergetic breathing
4 mm RMSE 143.6 → 42.5 HU (v0.4); fan polychromatic breathing
181 → 98 HU with estimated amplitude 3.10 mm; fan drift 5 mm falls to
0.75×. A sudden 5 mm jump is the documented failure case: the
preliminary double image misleads the fan estimator and RMSE worsens
(197.7 → 236.4 HU in v0.4). The restless-patient challenge was
therefore recalibrated from RMSE ≤175 to ≤120 HU, making compensation
the intended solution.

**Scatter:** detector-domain kernel model S = frac·conv(T(1−T)),
Gaussian kernel σ = rays/10 elements, added to primary transmission
before Poisson noise. SPR at head centre ≈ 2·frac. Correction is
fixed-point kernel subtraction T ← T_meas − frac·conv(T(1−T)) (3
iterations), as in clinical kernel scatter correction. Measured
(disk, frac 0.3): RMSE 4.1× no-scatter, centre HU drop 40 HU;
corrected RMSE 1.00×.

**Bowtie:** per-ray fluence I₀(u) = I₀(1 − b·u²), u = normalised
detector coordinate. Dose scales by the profile mean 1 − b/3;
centre-ray flux (hence centre noise) is unchanged. Measured: b=0.7
dose ×0.767, centre noise ratio 1.01.

**Beam-hardening correction (model-based):** reconstruct once, segment
bone/metal, forward-project for each ray's bone path, then solve per
ray for the water path that reproduces the measured p under the true
spectrum; rewrite p on the reference scale (0.9 strength, metal/
starved rays skipped). Water-only polynomial BHC cannot fix bone rays;
this can, partially.

**Metal-artifact reduction (NMAR):** prior image from a first FBP,
segmented into nominal tissue classes (air/lung/soft/bone, metal →
water), forward-projected; measured sinogram divided by prior
sinogram, interpolated across the metal trace (known analytically
here; clinical MAR segments it), multiplied back. Metal voxels are
reinserted afterwards, as in clinical MAR. MAR runs before BHC.

## Modes

**Dual-energy (mode 1):** acquisitions at kvp_low/kvp_high, half flux
each (dose split), FBP each, image-domain two-material decomposition.
Basis coefficients are calibrated from the spectrum transmitted
through 12 cm water: m = a·w + b·i per kVp for water/iodine
components (w, i) in μ_rel at 65 keV. Iodine map = 32.5·i mg/mL
(1 mg/mL ≙ +30.8 HU at 65 keV); water map = 1000(w−1) HU; VMI(E) =
1000[(w−1) + i·R(E)], R = ratio_iodine(E)/ratio_water(E). Metrics are
computed on the VMI. Measured: iodine insert 15.5/18 mg/mL noiseless, tumour 2.59/3.0 mg/mL
at default dose, VMI70 lesion within 16 HU of a true monoenergetic
70 keV scan, decomposition noise amplification 0.94× of the error-
propagation theory. The iodine-map CNR (1.7) does not beat the
single-energy CNR (about 5) at split dose — quantification and VMI
contrast are the win. Bone is not a basis material and leaks
into the iodine map (skull/calcification bright), as in real
two-material DE without bone suppression. BHC is forced off in DE
mode (different calibration scale); MAR/motion/scatter/bowtie apply
to both acquisitions.

**Cone-beam (mode 2):** 3D axis-aligned ellipsoid head phantom
(scalp/skull/brain/ventricles/iodine tumour, matched sphere pair at
z=0/+0.35, Defrise discs z=±0.30), circular trajectory, flat virtual
detector at iso-centre, square pixels, cone half-angle adjustable.
FDK: cosine weighting D/√(D²+u²+v²), ramp filter per detector row,
back-projection with (D/(D−s))² weighting, ½ redundancy factor.
Volume N×N×N/2, z ∈ [−0.5, 0.5]. Measured (noiseless mono): centre
slice RMSE 54.9 HU, sphere z=0 357/350 HU, sphere z=0.35 ratio 0.955,
disc HU 221/450 — Feldkamp incompleteness quantified. Motion/MAR/BHC/
scatter/bowtie/range do not apply in this mode.

**Helical (mode 3):** fan-beam source rotates over 2 rotations while
table feed = pitch × slice width w per rotation; each view is the
3D phantom cross-section at the source z (thin-slice approximation).
Slice reconstruction by per-ray z-interpolation — 180LI between
conjugate rays (β±π+2γ, −γ), the sign chosen so the two lie on either
side of the slice, 360LI between the same ray one rotation
apart — then standard fan FBP. SSP = rect(w) ⊗ interpolation triangle
(half-width pitch·w/2 for 180LI, pitch·w for 360LI); FWHM at pitch 1:
1.03w (180LI) vs 1.28w (360LI), pitch 2 180LI 1.28w. Windmill streak at the disc slice (z=0.3): 49 → 118 HU for pitch
0.5 → 2. Over-ranging dose
factor vs axial over a 12.5 cm scan: 1 + extra_rot·pitch·w/1.0
(extra_rot 0.5 for 180LI, 1 for 360LI). Extra view shows the other
interpolation scheme on the same data.

**Perfusion (mode 4):** 60 frames × 1 s, head phantom. Gamma-variate
AIF (peak 250 HU at 12.5 s); tissue enhancement ΔHU = F·(AIF ⊗ R),
F = CBF/2000 s⁻¹, exponential residue R with MTT = 60·CBV/CBF.
Grey matter CBF 55/CBV 4.5, white 25/2.5, penumbra 14/3.4 (delay
2 s), core 7/1.9 (delay 3 s). Per-frame noise σ from the 2D noise
theory ×0.30, spatially correlated; total dose = 15× single-rotation
dose at the same flux (quarter-dose frames). Deconvolution:
Tikhonov (AᵀA + λ²I)r = Aᵀc, λ = 0.5‖A‖, temporal+spatial smoothing,
CBF = 2000·max(smoothed r), CBV = (2000/60)·∫r⁺, MTT = 60·CBV/CBF.
Measured noiseless: CBF normal ROI 0.81× truth, CBF ratio
ischemic/normal 0.32, MTT ratio 2.42; the ratio rises by 0.23 from
standard to low dose (noise washes out the deficit). The enhancement is
modelled directly in HU, so kVp, filter and cutoff have no effect here
and the dose is quoted at 120 kVp.

**Photon-counting (mode 5):** a fine photon-fluence spectrum
(30 keV to kVp in 2 keV steps; unlike the energy-integrating detector,
weights are proportional to (kVp−E)·filtration, not E·(kVp−E)) is
split into 2–4 bins. Bin edges are [25, 50.2, 200], [25, 50.2, 70,
200], or [25, 50.2, 65, 80, 200] keV, so the first threshold sits at
the gadolinium K edge. Exact material paths give per-bin expected
counts and Poisson samples; each bin is FBP-reconstructed. Water /
iodine / gadolinium basis coefficients are calibrated on the spectrum
transmitted through 12 cm water, then least-squares decomposition
gives iodine and gadolinium maps in mg/mL (32.5× and 20.8× the μ_rel components).
The main image can be a CNR-optimal bin combination with weights w_b ∝ contrast_b/σ_b², normalised so water and air read 0 and
−1000 HU; an
energy-integrating reconstruction at the same incident fluence/dose
is shown for comparison. Charge sharing moves a chosen fraction of
each bin's expected counts one bin lower (events below the lowest
threshold are lost) and is deliberately uncorrected. Pileup applies
a uniform count-loss factor 1/(1+pileup·T_photon), also uncorrected;
the spectral distortion from two photons recorded as one higher-energy
event is not modelled. Measured at default dose on the spectral phantom: iodine 16.5/18 and
gadolinium 17.9/18 mg/mL; Gd cross-talk at the iodine insert 0.75 mg/mL
and iodine cross-talk at the Gd insert −0.45 mg/mL. On the head phantom,
optimal-weighting CNR is 1.29× EID. Charge sharing 0.3 cuts the iodine
recovery to 0.57×. With only 2 bins, three-material decomposition is
underdetermined; the fit returns the smallest solution that explains
the data, which puts about 9 mg/mL of gadolinium into the pure iodine
insert. That failure is left visible and is the K-edge challenge's
starting point.

**Cardiac (mode 6):** a dynamic thorax-like phantom is generated at
each view's cardiac phase: LV chamber contraction, coronary vessel
excursion of about 7 mm, and a calcified plaque (μ_rel 2.40) beside
an iodinated lumen. Contraction is Gaussian in time, peaking 0.30 s
after the R wave with 0.11 s width, so systole duration is fixed in
seconds and higher heart rates shrink the quiet diastolic fraction.
The scan lasts 5 s with 0.35 s gantry rotation; views are internally
oversampled ×3 to represent denser multi-rotation retrospective data,
while reported dose remains the nominal protocol dose. This mode uses
parallel-beam geometry. Retrospective gating selects views within
the chosen phase window and reconstructs them with angular-gap-weighted
subset FBP; the ungated image uses all views. Calcium scoring is
Agatston-like: area above 130 HU in a vessel ROI (mm²) times the
standard peak-HU density weight (1–4), computed for gated, truth, and
ungated images. The prospective dose fraction is defined as the gate
width. Measured at 70 bpm, gate 75% ± 7.5%: 167/1080 views selected,
Agatston 351 vs truth 381 (ungated 320), plaque peak 1261 HU gated
vs 1068 HU ungated. A wider gate can lower RMSE simply by using more
views, so peak HU and score recovery are the motion-freeze metrics.
Higher heart rate did not degrade monotonically in spot checks
because more beats also improve phase/view coverage.

**Tube-current modulation (mode 7):** the same phantom is run with
TCM and fixed mA. The ratio of the two noise levels is the expected
one: photon-count variance propagated through FBP to the background ROI
(including the zero-count clamp behind metal); a seed-difference
measurement sets the common HU level. Measuring the ratio from one pair
of seeds, as before, moved the saving by tens of percentage points.
Dose saving at matched noise is 1 − (σ_TCM/σ_fixed)². Benefit is phantom-dependent: the elliptical
pelvis at strength 0.8 saves 33% (organ proxy 0.242 vs 0.363), while head/thorax centre-ray modulation is
neutral to slightly worse on the chosen background ROI. Organ sparing
reliably lowers the anterior proxy (thorax strength 0.5: 0.390 →
0.307) but can hurt noise, especially on the pelvis. If both TCM
controls are zero, mode 7 presets strength 0.8 so the comparison is
not degenerate. **Longitudinal stack** (`tcm_longitudinal > 0`):
fixed mA vs angular-only (renormalised per slice — no dose moves
in z) vs full angular×longitudinal, all at matched total dose;
per-slice noise is seed-difference over the soft-tissue mask
(truth HU in [−150, 150], r < 0.85 — one small ROI made per-slice
estimates erratic through correlated FBP noise, measured), saving
is at matched *mean* slice noise, uniformity is CV of σ(z).
FBP only, grid ≤ 96 / views ≤ 180 / rays ≤ 192 (16 slices × 3
protocols × 2 seeds). Measured at angular 0.4 / longitudinal 0.5
(grid 64, 120 views, 128 rays): scout S(z) 1.99 (neck) … 4.22
(pelvis), mA(z) 0.44…1.40, saving angular-only 1.4% vs full 2.8%,
noise CV(z) 0.270 fixed → 0.128 full, organ proxies full/fixed
lens 0.365/0.363 (head slices gain dose), thyroid 0.237/0.363,
breast 0.312/0.363. The honest headline is uniformity + organ
proxies, with a few percent mean-noise saving: over-modulating
(longitudinal 0.6–1.0, or angular 0.8 as on the metal pelvis)
keeps the uniformity but gives the mean-noise saving back
(angular 0.8/longitudinal 0.5: −4.0%). Organ sparing 1.0 cuts the
mean organ proxy to ~0.80× at matched mean noise; sparing 0.5
costs ~0.3 points of saving. Reported dose stays the per-slice
CTDIvol-like value (mean mA = 1); curve2 carries a DLP-like
total (dose × 16 slices).

**Phase-contrast / dark-field (mode 9; mode 8 is the DICOM-import
flat form):** grating interferometry (Talbot–Lau) with a
*phenomenological* grating model — the three retrieved per-ray
signals are modelled directly, with no Talbot carpet, grating
periods, phase stepping or phase wrapping. Thorax-like phantom
(lungs, heart + contrast, spine, ribs) plus a costal-cartilage
nodule in the chest-wall muscle whose attenuation is near-muscle
(μ_rel 1.012 vs 1.000, +12 HU) but whose relative electron density
is ρ_rel 1.065 vs 1.000 (+6.5%) — the decoupling is exaggerated
relative to real cartilage for legibility. Each ellipse carries
ρ_rel and a dark-field coefficient ε (cm⁻¹) alongside μ_rel
(defaults from material; the phase phantom overrides them). The
three channels from one acquisition:

- Absorption: the existing pipeline (spectrum, Poisson noise,
  motion, scatter/bowtie/TCM, MAR/BHC, FBP/SART/TV/MBIR);
  metrics/score/dose describe this channel, and its cartilage
  CNR is the comparison baseline. Grating absorption of flux is
  not modelled as extra dose.
- Differential phase: α(s) = d/ds ∫ρ_rel dl (cm per detector unit;
  fan γ would be scaled by D, but see geometry below), computed by
  central differences of the exact projected density. Noise
  σ_α = K/(V₀√N) per ray, N = detected counts from the expected
  transmission (× mA curve × bowtie fluence), V₀ the reference
  fringe visibility (slider, default 0.30), K = 120 a calibration
  constant folding grating angular sensitivity (period / Talbot
  distance / energy) into the α units, chosen so phase noise at
  default dose is ~0.8% density. Reconstruction integrates α along
  the detector (trapezoid) with endpoint detrending — the object
  sits inside the FOV, so projected density is zero at both
  detector edges; detrending removes the integration random-walk
  offset — then standard FBP. In exact arithmetic this equals
  Hilbert-filter FBP (ramp × 1/(iν) ∝ sign ν); integration is the
  numerically cleaner route here because it reuses the existing
  FBP unchanged. Output is electron density in % vs water.
- Dark-field: D = −ln(V/V₀) = ∫ε dl, noise σ_D = √2/(V₀√N) (the
  standard visibility-estimation scaling), FBP-reconstructed
  directly into an ε map (cm⁻¹). Healthy lung ε = 0.085 cm⁻¹
  (~8 cm of lung halves visibility); muscle 0.0015, fat 0.004,
  bone 0.018. The emphysema slider (alveolar destruction
  0…1) scales lung ε by (1 − 0.8·emphysema) — severe emphysema
  keeps 20% of the healthy dark-field signal — while absorption
  density is held fixed, isolating microstructure from density
  (real emphysema also lowers lung HU modestly via
  hyperinflation; that coupling is deliberately switched off so
  the dark-field-only effect is measurable).

Parallel-beam only (geometry control ignored, as in cardiac mode): the
differential phase integrates along the detector directly to parallel
projections. Phase/dark-field always
use FBP with the selected apodisation (filter "none" falls back
to Shepp–Logan); iterative methods apply to absorption only.
Scatter is not modelled in the grating channels (it would add
counts but destroy visibility). Measured at defaults (180 views,
I₀=10^5.3, V₀=0.30): cartilage phase CNR 4.4 vs absorption 0.36
(ratio ~12×); noiseless (360 views) cartilage density +6.51% (truth +6.5%), lung ε 0.0849 (truth 0.085); emphysema 0.8 drops
lung ε to 0.031 (0.37× healthy) with lung HU unchanged at
−700 HU. Six anchors assert the CNR ratio (>5), ε and density
recovery, the emphysema ε drop at fixed HU, and the
1/(V₀√N) noise scaling (halving V₀ doubles phase and dark-field
noise, seed-difference).

**4D cone-beam / respiratory gating (mode 10):** breathing thorax
volume (body/fat/muscle, two lungs at −700 HU, heart, spine,
sternum, ribs) with a soft-tissue tumour sphere (r = 11.25 mm,
+50 HU) in the right lung moving sinusoidally: superior–inferior
amplitude A (slider, peak displacement from mid-position, so
peak-to-peak travel is 2A; default 10 mm) with an in-phase
anterior–posterior component at 0.35A. One slow gantry rotation
spans 29 breathing cycles (~2 min at a 4 s period, the
respiratory-correlated 4D-CBCT regime); each view's phase is
fract(29·view/views) and the tumour ellipsoid is moved per view,
so projections are exact analytic ray traces as in cone mode.
Views are sorted into 4/6/8/10 phase bins and FDK is run per bin
with angular-gap (trapezoid) weights — views inside a bin arrive
in short clusters, one per breath, and uniform weighting
overweights clusters (at 13 cycles/bin-clusters gated HU
overshot ~3×; 29 cycles + gap weights fixed it). The ungated
volume uses all views. Only the selected bin and the ungated
volume are reconstructed full-size; other bins are reconstructed
in a tumour ROI box (inside the right lung) for centroid/volume
metrics and the MIP, which keeps the default interactive.
Outputs: gated axial slice at slice_z (main; truth at the bin
centre phase), ungated coronal, gated coronal, ITV/MIP coronal
(max over bins in the ROI on the ungated background), centroid
z per bin vs truth (curve2). Tumour metrics use a −325 HU
threshold (midway lung/tumour) in the ROI: excess-weighted
centroid, peak = mean HU within 5 mm of the measured centroid,
GTV = mean per-bin above-threshold volume, ITV = union over
bins. Dose is counted once for the whole scan (total views
across bins = one acquisition; retrospective sorting costs
views per image, not dose). Motion/MAR/BHC/scatter/bowtie/range
controls do not apply, as in cone mode. Measured (monoenergetic
noiseless, grid 64 = 3.9 mm voxels, 180 views, 6 bins, A = 10 mm,
31 views in the selected bin): gated peak 50 HU (truth +50) vs
ungated −97 HU (smear), centroid error 0.64 mm, measured
excursion 18.9 mm vs 20 peak-to-peak, ITV/GTV 2.45 vs the
analytic swept-sphere capsule ratio 1 + 3L/(4r) = 2.41
(L = 2A√(1+0.35²) = 21.2 mm, r = 11.25 mm); GTV 5.5 cm³ vs true
sphere 6.0 cm³. Sparsity cost at matched total views: static
gated/ungated slice RMSE 2.26 (31 vs 180 views). Zero-amplitude
control: excursion 0.16 mm, gated/ungated peak 39/43 HU. At the
UI preset (polychromatic, grid 64, 240 views, 128 rays):
centroid error 0.62 mm, excursion 19.2 mm, ITV 13.6 vs GTV
5.6 cm³ (ratio 2.46), gated peak −3 vs ungated −120 HU.
10 bins at matched views inflates the ITV union (ratio 2.80,
gated/ungated RMSE 2.90) — sparse-view streaks above threshold
join the union; that failure is left visible.

**Protocol campaign (game):** "a shift in the CT suite" — 8 cases
reusing the modes above, defined and scored in `src/campaign.rs`.
The core forces each case's patient factors onto the player's
protocol (phantom/mode, restless-child breathing 4 mm, cardiac
95 bpm, polychromatic spectrum, grid 128 / rays 256, fixed per-case
seed 7000+id so attempts are comparable and noise cannot be
re-rolled; scatter/charge-sharing/pileup zeroed, TCM only in the
TCM case). Protocol choices — flux, views, kVp, filter/method,
MAR/BHC/motion compensation, gate, bins, TCM strength — stay the
player's. Each case computes a quality ratio q = min of capped
(metric-vs-gate) components; q ≥ 1 passes, q ≥ 1.25 with dose
inside the case's budget share is excellent. Points 0–100 =
70·min(q,1.25)/1.25 + 30·clamp(1 − dose/(2·share)), scaled by q²
on a fail so cheap-but-useless scans cannot farm dose points.
Winning the shift = pass all 8 with cumulative charged dose inside
the total budget (207 mGy); overspending one case can be
compensated by underspending another. Charged dose is the mode's
reported dose except cardiac, charged prospectively as
dose × gate width. The UI holds only progression state; metric,
gate, q, grade, points and budgets come from the core (flat header
slots 55–63). CLI: `ct campaign [reference|mindose|maxdose]`,
`ct sim --campaign N`.

| # | case | primary metric (gate) | secondary components | share |
|---|------|----------------------|----------------------|-------|
| 0 | Low-dose lung screening (thorax) | lung noise ≤ 8.5 HU | nodule CNR ≥ 15 | 6.5 mGy |
| 1 | Stroke perfusion (mode 4) | CBF ratio ≤ 0.58 | — | 135 mGy |
| 2 | Calcium score 95 bpm (mode 6) | Agatston error ≤ 15% | peak ≥ 1100 HU, RMSE ≤ 60 HU | 7.5 mGy |
| 3 | Metal hip (pelvis) | streak ≤ 82 HU | CNR ≥ 1.4 | 17 mGy |
| 4 | Restless child (head, 4 mm breathing) | RMSE ≤ 115 HU | CNR ≥ 2 | 12 mGy |
| 5 | Iodine quantification (mode 1) | iodine-map CNR ≥ 3.0 | iodine within 30% of 3 mg/mL | 9 mGy |
| 6 | K-edge separation (mode 5) | worst insert error ≤ 20% | Gd cross-talk ≤ 3 mg/mL, iodine-map CNR ≥ 3 | 8 mGy |
| 7 | Dose-capped TCM pelvis (mode 7) | TCM noise ≤ 18 HU | organ proxy ≤ 0.30, saving ≥ 10% | 12 mGy |

Calibration (measured with the CLI policies; reference = sensible
per-case protocols in `campaign::reference_input`, min-dose =
reference settings at I₀=10^3.5, max-dose = reference settings at
I₀=10^6.5): reference passes 8/8 (4 excellent, min q 1.04 on the TCM case) at 178.4/207 mGy for 668 points; min-dose fails 8/8
at 6.9 mGy for 195 points; max-dose costs 33× the budget. Both extremes lose, by
construction and by measurement; six validation anchors assert the
reference/min/max properties (max-dose priced analytically via
`campaign::protocol_dose`, which mirrors each mode's dose
reporting, to keep validate() fast). Known quirk inherited from
mode 7: at 360 views the TCM matched-noise saving on the pelvis
background ROI goes negative in this model, so the TCM case's
saving component fails there — 180 views is the intended regime.
Cardiac/PCD case previews cost the same as their mode tabs
(seconds on a throttled CPU).

**DICOM export/import:** export writes one uncompressed Explicit VR
Little Endian CT Image Storage file: 128-byte preamble + `DICM`,
file-meta group, placeholder patient/study/series tags, signed 16-bit
HU PixelData, rescale slope 1/intercept 0, pixel spacing from the
25 cm field of view, and window centre/width. UIDs use the private,
unregistered lab root `1.2.826.0.1.3680043.10.543` with deterministic
seed-derived suffixes. Import is a tolerant Explicit VR LE parser:
unknown elements and undefined-length sequences are skipped; 8/16-bit
signed/unsigned pixels and rescale slope/intercept are supported.
Other transfer syntaxes are rejected with an explicit error rather
than misread. This is a subset implementation, not a PACS, and the
export has not yet been tested against Romexis; opening it there is
the real compatibility test.

## Metrics and score

- RMSE (HU) vs supersampled ground truth, r<0.92, HU clipped
  [−1000, 1500] so metal doesn't dominate.
- Noise: std in a phantom-specific background ROI. The theory value
  propagates Var(p) = e^p/I₀ through the filter, the detector
  interpolation and the back-projection weights at the ROI, with no
  fitted constant (within 9 % of measurement over five protocols).
- Lesion CNR: |lesion − background| / background std, ROIs per phantom.
- Streak/artifact index: RMSE over soft-tissue voxels only.
- Cupping: inner minus outer soft-tissue ROI, less the same difference
  in the true image, so anatomy does not count as cupping.
- Edge width: profile step / max gradient, mm.
- Score: 100·exp(−RMSE/120)·(0.55+0.45·min(CNR/4,1)) − 12·log₁₀(1+dose/15),
  clamped 0–100. Deliberately rewards iterative/low-dose trade-offs.

## Flat layout (WASM + desktop JSON)

Header 64 f64: 0 phantom, 1 geometry, 2 method, 3 views, 4 rays,
5 grid N, 6 RMSE, 7 noise, 8 CNR, 9 dose mGy, 10 score, 11 streak,
12 lesion HU, 13 background HU, 14 p_max, 15 min transmission,
16 views used, 17 iterations, 18 filter, 19 cutoff, 20 kVp,
21 log10 I₀, 22 motion mm, 23 range°, 24 MAR, 25 BHC, 26 mono,
27 edge mm, 28 cupping, 29 residual, 30/31 recon min/max HU,
32 phantom id, 33 score/mGy, 34 noise theory, 35 CNR theory.
Header extension (v0.2/v0.3, layout version 3): 36 mode, 37 nz, 38 nt,
39–41 extra1/2/3 lengths, 42 curve2 length, 43–50 aux metrics
(mode-specific, below), 51 layout version, 52–54 extra image widths,
55–63 campaign (case id or −1, grade, metric, gate, quality ratio,
budget share, total budget, points, secondary metric; zero/−1 on a
free scan).
Then: phantom HU (N²), recon HU (N²), sinogram (views×rays, as
reconstructed from — after MAR/BHC), centre-row profiles (recon, true),
spectrum energies/weights (9+9), filter response (64), RMSE curve (50),
then appended extra1, extra2, extra3, curve2, and last 6 values: the
lesion and background circles (x, y, r each). Every mode fills the
sinogram block, with zeros where there is no sinogram.

Aux metrics by mode — standard: [estimated motion amplitude mm,
mocomp on/off, 0…]; DE: [iodine lesion mg/mL, iodine bg, iodine CNR,
noise amplification measured, theory, E_eff low, E_eff high, VMI
lesion HU]; cone: [centre RMSE, slice RMSE, disc HU, sphere HU z=0,
sphere HU z=0.35, cone°, detector rows, off-centre/centre RMSE];
helical: [SSP FWHM mm, FWHM/w, over-ranging factor, streak, pitch,
interp, slice RMSE, total views]; perfusion: [CBF normal, CBF isch,
CBV normal, CBV isch, MTT normal, MTT isch, frame σ, CBF ratio];
photon-counting: [iodine insert, Gd insert, PCD CNR, EID CNR,
iodine-map CNR, Gd-map CNR, Gd cross-talk at iodine, iodine
cross-talk at Gd]; cardiac: [Agatston gated, truth, ungated, gated
views, prospective dose fraction, plaque peak gated, plaque peak
ungated, beats]; TCM: [noise TCM, noise fixed, dose saving, organ
proxy TCM, organ proxy fixed, mA min, mA max, lesion CNR] (stack:
mean slice noises, full saving, mean organ proxies, mA range over
slices×views, selected-slice CNR);
phase/dark-field (mode 9): [cartilage phase CNR, cartilage
absorption CNR, CNR ratio, lung ε recovered, lung ε truth,
cartilage density % vs water, phase noise % in muscle ROI, lung
absorption HU]; 4D cone-beam (mode 10): [gated centroid error
mm, measured z excursion mm, ungated tumour peak HU, gated peak
HU, ITV cm³, single-phase GTV cm³, ITV/GTV ratio, gated/ungated
slice RMSE]; nt = views in the selected bin, nz = slice count.
Extra images — DE: iodine/water/low-kVp; cone: coronal/sagittal/
centre axial; helical: other-interpolation slice; perfusion: frame/
CBV/MTT; photon-counting: iodine map/Gd map/EID image; cardiac:
ungated/truth at gate phase/truth at systole; TCM: fixed-mA image/
TCM−fixed difference (stack: selected slice, plus extra3 =
mA(z, β) heatmap, nz×views, extra width = views); phase/dark-field: electron-density image
(% vs water) / dark-field ε map (cm⁻¹) / differential-phase
sinogram (views×rays, extra width = rays); 4D cone-beam:
ungated coronal / gated coronal / ITV-MIP coronal (all N×nz). Mode 9 appends no new
header slots and keeps layout version 3 (append-only, as campaign
did); `ct_sim` gains appended `emphysema, grating_visibility`
arguments, `/api/sim` the `emphysema`/`visibility` keys, CLI
`--mode phase --emphysema --visibility`. Curve2 — helical SSP (121 pts, z/w ∈ [−3,3]);
perfusion AIF + grey-matter + penumbra TACs (3×60);
photon-counting bin edges + incident fractions + optimal weights;
cardiac ECG samples + gate flags; TCM mA curve + scout attenuation
(stack: scout S(z), mA(z), noise fixed/angular/full per slice
(5×nz), 16-value summary [saving angular, saving full, CV fixed/
angular/full, mean angular noise, mean mA, selected slice, mean
organ full/fixed, DLP-like total, mA(z) min/max, scout min/max,
nz], then organ proxies full/fixed/angular × [lens, thyroid,
breast]; nz = 16, nt = views);
4D measured centroid z per bin then truth z per bin (mm, 2×bins).
Mode 10 appends no new header slots (layout version stays 3);
`ct_sim` gains appended `resp_amp_mm, resp_bins, resp_phase`
arguments, `/api/sim` the `respamp`/`respbins`/`respphase` keys,
CLI `--mode 4d --respamp --respbins --respphase`. Longitudinal TCM
appends no header slots (version stays 3); `ct_sim` gains appended
`tcm_longitudinal, tcm_slice` arguments, `/api/sim` the
`tcmlong`/`tcmslice` keys, CLI `--mode tcm --tcmlong --tcmslice`.
DICOM import uses a separate flat form: mode 8, grid=columns,
aux[0]=rows, aux[1]=window centre, aux[2]=window width,
aux[3]=pixel spacing mm, followed by HU pixels.

## Known limitations (honest list)

- No focal-spot blur or detector crosstalk. Scatter is a kernel
  model, not Monte Carlo; bowtie is a parabola, not a shaped filter
  with spectral hardening across the fan.
- Attenuation is NIST data, but the tube spectrum is not: nine energy
  bins of a Kramers shape with an approximate filter and no tungsten
  characteristic lines, so absolute HU of bone/iodine vs kVp still
  depends on it. Bone below cortical density keeps cortical bone's
  energy dependence, and the space contrast agent takes up in water
  is ignored.
- Dose is a toy calibration, not a dosimetry model.
- TV is ASD-POCS gradient descent, not a proximal/ADMM solver;
  at full data it loses to FBP (projector mismatch). MBIR uses
  the same bilinear projector, so it semi-converges and remains
  sensitive to polychromatic model mismatch without BHC.
- Cone-beam phantom ellipsoids are axis-aligned (no 3D rotation);
  FDK only (no iterative cone-beam, no scatter correction in 3D).
- Helical uses thin-slice cross-sections (no cone angle within the
  collimation, no multi-row detector modelling).
- Perfusion: single exponential residue, known AIF (no partial-volume
  / delay correction in deconvolution), frame noise is a toy model.
- MAR trace is known analytically; real MAR must segment metal and
  fails differently. BHC bone segmentation likewise idealised.
- Motion is rigid translation only. Compensation estimates a
  detector-direction shift per view, not a full 2D trajectory or
  rotation/deformation; sudden jumps can be made worse in fan-beam.
- Photon-counting charge sharing is a one-bin-down fraction and
  pileup is uniform count loss only; neither is corrected in
  reconstruction, and pileup spectral distortion is omitted.
- Cardiac mode is parallel-beam with a synthetic dynamic phantom;
  no cone-beam cardiac reconstruction, arrhythmia, or real ECG noise.
- TCM is scouted from the centre ray (angular and, averaged over
  views, longitudinal); the stack anatomy is scaled 2D templates
  with abrupt template switches between regions, FBP only, and
  organ dose is a relative angle×slice-proximity proxy rather
  than patient dosimetry (no depth/scatter/mass). Mean-noise
  saving is a few percent at best in this model — uniformity and
  organ proxies are the larger effects, and over-modulation
  reverses the saving.
- Phase/dark-field grating model is phenomenological: retrieved
  signals + 1/(V₀√N) noise, no wave optics, phase wrapping,
  grating absorption/dose overhead, or scatter-induced visibility
  loss; K_PHASE is calibrated, not derived from a grating design,
  and the cartilage density/attenuation decoupling is exaggerated.
  Emphysema holds absorption density fixed (real emphysema also
  lowers HU). Parallel-beam only.
- 4D cone-beam: rigid sinusoidal tumour motion only (no lung
  deformation, hysteresis, or irregular breathing; the rest of
  the thorax is static, so only the tumour is inconsistent in
  the ungated data); phase is known exactly per view (no
  surrogate-signal errors); FDK per bin with angular-gap weights,
  no iterative/prior-image 4D reconstruction as clinical systems
  use; non-selected bins are reconstructed only in the tumour
  ROI, so the MIP is a ROI union on an ungated background, not a
  full-volume MIP; ITV/GTV use a fixed −325 HU threshold in that
  ROI and inflate when sparse-bin streaks cross it (10 bins).
- Campaign cases are scored against this model's own metrics with
  fixed seeds; gates/budgets are calibrated to the reference policy
  above, not to clinical protocol standards. Dose shares inherit
  the toy CTDIvol calibration (perfusion dominates the budget).
- Learned PnP is only as good as its synthetic training
  distribution (soft/fat/bone/lung ellipses, grid 128, no metal/
  iodine/motion/scatter): out-of-distribution structures are
  partly erased toward familiar tissue (metal ROI 0.25×, near-metal
  lesion contrast erased, anchored), lesion contrast
  shrinks even in-distribution while CNR rises, and the target
  being clean phantom HU means mild deblurring/hallucinated
  sharpness is possible. It is a teaching model of learned
  reconstruction risk, not a clinical denoiser.
- DICOM is a single-slice Explicit VR LE subset with placeholder
  demographics and a private UID root; not a PACS and untested
  against Romexis.
- FBP interpolation is linear; grid ≤192, views ≤360, rays ≤320 for
  interactive speed (SART is the slow path: ~seconds at defaults in
  WASM, less natively).
