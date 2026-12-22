# Supplementary Material — Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours

## Section S1. Protocol Preregistration and Timestamped Amendment Trail

All core statistical thresholds, non-pooled cohort boundaries, safety rules, and multiplicity adjustments were preregistered prior to execution at an anonymized open-science registry snapshot. Subsequent timestamped methodological amendments recorded: (1) complete-contour cohort-size shortfall handling in head and neck plans (*n* = 31 primary; *n* = 167 overlapping three-organ sensitivity); (2) source-paper publication-year recovery across 2,568 dated clonogenic survival records (with 285 CLARIFI records held separately as compilation-dated sensitivity); (3) incorporation of 96 aligned real lung CT plans (91 concurrent-CRT feasible subset) and 115 localized prostate CT plans with full DICOM geometry validation (263/263 valid, zero failures); (4) log-space baseline anchoring of the 24 h-referenced G2/M cell-cycle model with hard feasibility enforcement; and (5) closure of the immune-ceiling fallback bypass, hierarchical paper-clustered cross-validation (513 papers, 907 experiments), anatomy-clustered paired inference, and exact six-versus-five-fractions-weekly DAHANCA comparators.

## Section S2. Complete Mathematical Formulations

1. **Exact Bin-Level Markov Lea-Catcheside Incomplete Repair:** Across each 20-bin DVH slice with dose *d*ᵢ, start time *t*ᵢ, active duration τᵢ = *d*ᵢ / *R*ᵢ, and repair rate μ = ln(2) / *T*₁/₂, intra-fraction protraction *G*(μτᵢ) combines with exact recursive inter-fraction carry-over over dark gaps Δ*t*ᵢ to yield *Q*_eff inside the Lyman-Kutcher-Burman normal CDF.
2. **Four-State Tumour Impulse-ODE:** Tracks radiosensitive (*N*_S), radioresistant (*N*_R), and hypoxic (*N*_H) clonogens plus doomed clearing cells (*N*_D) with OER_α, OER_β, dynamic reoxygenation, sublethal repair, and delayed accelerated repopulation beyond *T*_k.
3. **24 h-Anchored 3-Compartment G1/S/G2M Cell-Cycle ODE:** Normalizes phase radiosensitivities to unity equilibrium mean, models transient G2/M arrest (τ_block = 8.0 h) via fourth-order Runge-Kutta (rejecting unsorted schedules), and subtracts exact 24 h cadence log-kill in log surviving-clonogen space.
4. **CT-Grounded Jin Whole-Body EDIC:** EDIC = 0.12 × MLD + 0.08 × MHD + *F*_blood(*n*) × (MBD × BodyVolume_cc / 61,800 cm³), where *F*_blood(*n*) = 0.45 + 0.35 × 0.85 × √(*n* / 45). Note: derived for thoracic RT (≥ 25 fractions); circulating-blood extrapolation to prostate or hypofractionation is explicitly provisional.
5. **Fixed-Total-Dose Convex Quadratic Programme Benchmark:** Minimizes −(Σ*d*ᵢ + Σ*d*ᵢ² / ρ_T) subject to Σ*d*ᵢ = *n*_std × *d*_std, *d*ᵢ ∈ [0.5, 8.0] Gy, and worst-case quadratic OAR BED caps built from exact DVH E[*s*] and E[*s*²] (post-rounding primal violation = 0.000 Gy across all six configurations).

## Section S3. Complete Organ-at-Risk Registry and Provisional Uncertainty Flags

**Supplementary Table S1.** Complete 16-row organ-at-risk complication model registry with untruncated primary citations and explicit uncertainty-source flags (distinguishing published confidence intervals from provisional coefficient-of-variation assumptions).

{{TABLE:supp_table_s1_oar_and_kinetics}}

## Section S4. Multi-Axis Calibration, All-10 Sensitivity, and Look-Ahead Truncation Audit

**Supplementary Table S2.** Full three-axis Bayesian stacking weights, Hamiltonian Monte Carlo diagnostics (all split-R̂ ≤ 1.0051, zero divergences), all-10 joint Sobol total-order sensitivity indices, LQL high-dose guardrails, active dose-rate shifts, and top-64 versus all-2,000 particle look-ahead truncation error audits.

{{TABLE:supp_table_s2_calibration_sensitivity}}

## Section S5. Exhaustive 153,746-Schedule Catalogue Taxonomy

**Supplementary Table S3.** Complete taxonomy summary across repeating weekday profiles, true six-versus-five-fractions-weekly DAHANCA benchmarks, ramps, split breaks, dose-rate sweeps, and block statistics (195 summary rows).

{{TABLE:supp_table_s3_taxonomy}}

## Section S6. Complete Day-by-Day Winning Schedule Calendars

**Supplementary Table S4.** Fraction-by-fraction calendar (fraction index, elapsed day, start time in hours, dose in Gy, active dose rate in Gy/h) for all locked discovery roles across all six configurations (609 fraction rows).

{{TABLE:supp_table_s4_calendars}}

## Section S7. DICOM Geometry Validation and OpenKBP Three-Organ Sensitivity

**Supplementary Table S5.** Summary of 263-DICOM standards-compliant geometry validation (zero failures) and exploratory OpenKBP overlapping three-organ sensitivity (*n* = 167; never pooled with *n* = 31 primary).

{{TABLE:supp_table_s5_dicom_and_n167}}

## Section S8. Supplementary Figures

- **Supplementary Figure S1.** Day-by-day modulated winning schedule calendars contrasted against uniform daily fractionation (dashed line) for head and neck (standard and dysphagia), NSCLC (RT alone), and localized prostate.
- **Supplementary Figure S2.** Exhaustive repeating-weekday composite score ranges (median and maximum *P*+_indep) across half-Gy (9,475) and variable 6–15 Gy/week (11,966) sweeps.
- **Supplementary Figure S3.** Weekly adaptive action mix (**A**) and robustness of adaptive composite toxicity across between-organ event correlations ρ_event ∈ {0.0, 0.25, 0.50} (**B**).
- **Supplementary Figure S4.** Whole-body CT blood-volume scaling comparing CT-grounded EDIC against uncorrected scan mean body dose in real lung NSCLC plans (*n* = 96 RT alone; *n* = 91 CRT subset).
- **Supplementary Figure S5.** OpenKBP overlapping three-organ sensitivity (*n* = 167) (**A**) and fixed-total-dose convex quadratic-programming rounded total doses with zero post-rounding violation (**B**).
