# Supplementary Material — Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours

## Section S1. Protocol Preregistration and Timestamped Amendment Trail

All core statistical thresholds, non-pooled cohort boundaries, safety rules, and multiplicity adjustments were preregistered prior to execution at an anonymized open-science registry snapshot. Subsequent timestamped methodological amendments recorded: (1) complete-contour cohort-size shortfall handling in head and neck plans (*n* = 31 primary; *n* = 167 overlapping three-organ sensitivity); (2) source-paper publication-year recovery across 2,568 dated clonogenic survival records (with 285 CLARIFI records held separately as compilation-dated sensitivity) and component-level chronological splitting over lowercase normalized DOIs/IDs, lowercased experiment keys, and a frozen NCBI PubMed PMID–DOI canonical crosswalk (429/471 Matsui PMIDs resolved; 42 without PubMed-indexed DOIs; 3 cross-registry collisions totaling 51 rows, all inside ≤ 2013 training, leaving the 1,960/608 split unchanged); (3) incorporation of 96 aligned real lung CT plans (91 concurrent-CRT feasible subset) and 115 localized prostate CT plans with fail-closed DICOM geometry validation (263/263 valid with non-empty `FrameOfReferenceUID`, valid units/scaling/orientation/GFOV, and real 3D CT-vs-RTDOSE physical bounding-box overlap [min 88.6%, median 94.1%, 0 missing CT metadata, zero failures]; separately, 211/211 ingested complete-OAR plans [96 NSCLC + 115 prostate] verified for ≥ 99% structure-mask voxel containment [≤ 1.0% out-of-grid voxels across all required target and organ masks]; missing CT UID retained as an explicit provenance limitation; missing-tag, NaN, disjoint-bbox, missing-CT, reversed-slice, legacy-GFOV, and non-identity-orientation rejection paths verified on synthetic DICOM fixtures); (4) log-space baseline anchoring of the 24 h-referenced G2/M cell-cycle model with hard minimum dark-gap (≥ 4.0 h) and duration (≥ 4.0 d) feasibility enforcement; and (5) a hard non-bypassable EDIC `EARLY_STOP` halt, pure anatomy-clustered Holm primary inference and serial veto across the three multi-patient clinical-anatomy cohorts (explicitly separating synthetic glioblastoma *N* = 3 as not cluster-testable), bounded numerical supremum and true Holm FWER audits for the conservative multi-stratum MaxSafe variance heuristic, stratified multi-chunk look-ahead action-agreement and regret audits, and exact six-versus-five-fractions-weekly DAHANCA comparators.

## Section S2. Complete Mathematical Formulations

1. **Exact Bin-Level Markov Lea-Catcheside Incomplete Repair:** Across each 20-bin DVH slice with dose *d*ᵢ, start time *t*ᵢ, active duration τᵢ = *d*ᵢ / *R*ᵢ, and repair rate μ = ln(2) / *T*₁/₂, intra-fraction protraction *G*(μτᵢ) combines with exact recursive inter-fraction carry-over over dark gaps Δ*t*ᵢ to yield *Q*_eff inside the Lyman-Kutcher-Burman normal CDF. Verified independently with zero shared physics code across five real lung plans and two schedules (uniform standard and 29-fraction non-uniform; max |ΔNTCP| = 3.89 × 10⁻¹⁶; contiguous-pulse collapse error = 0.0).
2. **Four-State Tumour Impulse-ODE:** Tracks radiosensitive (*N*_S), radioresistant (*N*_R), and hypoxic (*N*_H) clonogens plus doomed clearing cells (*N*_D) with OER_α, OER_β, dynamic reoxygenation, sublethal repair, and delayed accelerated repopulation beyond *T*_k.
3. **24 h-Anchored 3-Compartment G1/S/G2M Cell-Cycle ODE:** Normalizes phase radiosensitivities to unity equilibrium mean, models transient G2/M arrest (τ_block = 8.0 h) via fourth-order Runge-Kutta (rejecting unsorted schedules), and subtracts exact 24 h cadence log-kill in log surviving-clonogen space.
4. **CT-Grounded Jin Whole-Body EDIC:** EDIC = 0.12 × MLD + 0.08 × MHD + *F*_blood(*n*) × (MBD × BodyVolume_cc / 61,800 cm³), where *F*_blood(*n*) = 0.45 + 0.35 × 0.85 × √(*n* / 45). Note: derived for thoracic RT (≥ 25 fractions); circulating-blood extrapolation to prostate or hypofractionation is explicitly provisional.
5. **Fixed-Total-Dose Convex Quadratic Programme Benchmark:** Minimizes −(Σ*d*ᵢ + Σ*d*ᵢ² / ρ_T) subject to Σ*d*ᵢ = *n*_std × *d*_std, *d*ᵢ ∈ [0.5, 8.0] Gy, and worst-case quadratic OAR BED caps built from exact DVH E[*s*] and E[*s*²] (post-rounding primal violation = 0.000 Gy across all six configurations).

## Section S3. Complete Organ-at-Risk Registry and Provisional Uncertainty Flags

**Supplementary Table S1.** Complete 16-row organ-at-risk complication model registry with untruncated primary citations and explicit uncertainty-source flags (distinguishing published confidence intervals from provisional coefficient-of-variation assumptions).

{{TABLE:supp_table_s1_oar_and_kinetics}}

## Section S4. Multi-Axis Calibration, All-10 Sensitivity, and Multi-Week Look-Ahead Audit

**Supplementary Table S2.** Full three-axis Bayesian stacking weights, Hamiltonian Monte Carlo diagnostics (all split-R̂ ≤ 1.0051, zero divergences), all-10 joint Sobol total-order sensitivity indices, LQL high-dose guardrails, active dose-rate shifts, and stratified 256-decision multi-chunk top-64 versus all-2,000 particle look-ahead audits (action agreement 79.3%–99.6% across 30/31 HNSCC, 25/31 dysphagia-HNSCC, 85/96 NSCLC, 110/115 prostate, and 3/3 GBM unique anatomies; mean regret ≤ 3.2 × 10⁻⁵ [threshold 0.005], max regret ≤ 0.0083 [threshold 0.025], 5/5 passed; concurrent CRT not evaluated due to zero multi-action feasible decision sets).

{{TABLE:supp_table_s2_calibration_sensitivity}}

## Section S5. Exhaustive 153,746-Schedule Catalogue Taxonomy

**Supplementary Table S3.** Complete taxonomy summary across repeating weekday profiles, true six-versus-five-fractions-weekly DAHANCA benchmarks, ramps, split breaks, dose-rate sweeps, and block statistics (195 summary rows).

{{TABLE:supp_table_s3_taxonomy}}

## Section S6. Complete Day-by-Day Winning Schedule Calendars

**Supplementary Table S4.** Fraction-by-fraction calendar (fraction index, elapsed day, start time in hours, dose in Gy, active dose rate in Gy/h) for all locked discovery roles across all six configurations (609 fraction rows).

{{TABLE:supp_table_s4_calendars}}

## Section S7. DICOM Geometry Validation and OpenKBP Three-Organ Sensitivity

**Supplementary Table S5.** Summary of 263-DICOM fail-closed geometry validation (zero failures; all 263 cached clinical grids carried non-empty `FrameOfReferenceUID`, identity axial orientation, and relative frame-offset vectors; real 3D CT-vs-RTDOSE bounding-box overlap verified on 263/263 plans [min 0.886, median 0.941], with missing HDF5 CT UID noted as a provenance limitation) and exploratory OpenKBP overlapping three-organ sensitivity (*n* = 167; never pooled with *n* = 31 primary).

{{TABLE:supp_table_s5_dicom_and_n167}}

## Section S8. Supplementary Figures

- **Supplementary Figure S1.** Day-by-day modulated winning schedule calendars contrasted against uniform daily fractionation (dashed line) for head and neck (standard and dysphagia), NSCLC (RT alone), and localized prostate.
- **Supplementary Figure S2.** Exhaustive repeating-weekday composite score ranges (median and maximum *P*+_indep) across half-Gy (9,475) and variable 6–15 Gy/week (11,966) sweeps.
- **Supplementary Figure S3.** Weekly adaptive action mix (**A**) and robustness of adaptive composite toxicity across between-organ event correlations ρ_event ∈ {0.0, 0.25, 0.50} (**B**).
- **Supplementary Figure S4.** Whole-body CT blood-volume scaling comparing CT-grounded EDIC against uncorrected scan mean body dose in real lung NSCLC plans (*n* = 96 RT alone; *n* = 91 CRT subset).
- **Supplementary Figure S5.** Unit-separated OpenKBP overlapping three-organ sensitivity (*n* = 167) showing percent of patients meeting all three OAR limits (**A-1**, %) and unitless mean 3-OAR independence-based composite score (**A-2**, 0–1), paired with fixed-total-dose convex quadratic-programming rounded total doses with zero post-rounding violation (**B**).

## Section S9. Data Access, Upstream Provenance, and Licensing

| Dataset / Registry | Verified Source / Release | Upstream Provenance | Licence & Redistribution Terms |
| --- | --- | --- | --- |
| PortPy.AI Lung (`NSCLC-Radiomics`) | PortPy.AI dataset (`336b356c`); TCIA DOI `10.7937/K9/TCIA.2015.PF0M9REI` | De-identified TCIA collection `NSCLC-Radiomics` (Aerts et al., 2014) | Aggregate dataset licence CC BY-NC 4.0 (never redistributed); source-level TCIA licence **CC BY-NC 3.0** remains binding; PortPy code is Apache 2.0 + Commons Clause. |
| PortPy.AI Prostate (`Prostate-Anatomical-Edge-Cases`) | PortPy.AI dataset (`336b356c`); TCIA DOI `10.7937/QSTF-ST65` | De-identified TCIA collection `Prostate-Anatomical-Edge-Cases` (Thompson et al., 2023; Kanwar et al., *Phys Imaging Radiat Oncol* 2023;25:100413, `10.1016/j.phro.2023.100413`) | Aggregate dataset licence CC BY-NC 4.0 (never redistributed); source-level TCIA licence **CC BY 4.0** remains binding; PortPy code is Apache 2.0 + Commons Clause. |
| OpenKBP HNSCC Synthetic-Plan Benchmark | Babier et al., *Med Phys* 2021;48:5549–5561 (DOI `10.1002/mp.14845`) | 340-patient synthetic KBP dataset (*n* = 200 training cases with synthetic doses) generated from anonymized TCIA head-and-neck CT/contours with per-patient upstream TCIA collection IDs stripped in public CSVs | Code repository licence is **MIT** (does not establish separate dataset redistribution rights). Reuse follows OpenKBP challenge release and TCIA Data Usage Policy (`https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/`); raw files never redistributed. |
| PIDE Clonogenic Survival Registry | Published photon-reference table (1,219 raw rows; ion columns discarded) | Photon-reference clonogenic assays; 159 unresolved photon-reference rows excluded from primary likelihoods | Consult upstream release terms; not redistributed. |
| STOREDB HRS/IRR | Polgar et al. v2 database (1,017 retained photon direct-SF rows) | CrossRef DOI (1,006) + STOREDB Excel row 4 (11) verified publication years (100% of retained direct-SF rows; zero discrepancies) | Consult upstream STOREDB terms; not redistributed. |
| Matsui 2019 | Published supplement table (1,551 retained photon direct-SF rows) | NCBI PubMed E-summary verified publication years (100% of retained direct-SF rows) | Consult upstream publication supplement terms; not redistributed. |
| CLARIFi Compilation | Zenodo compilation release (285 rows; compilation year 2024) | Compilation-release-dated sensitivity subset only (0% individual source-paper dates; excluded from primary chronological split) | Consult upstream Zenodo terms; not redistributed. |

Note on secondary virtual-patient operating-characteristic verification: the multi-stratum MaxSafe variance used in secondary simulation-conditional checks is a conservative plug-in heuristic corroborated by finite multi-stratum stress tests and bounded numerical constrained-supremum audits (not a uniform analytical supremum proof). Under *M* = 20,000 replicates, true sequential Holm–Bonferroni FWER remained ≤ 2.5% under both global-null (1.58% with veto / 1.835% pure) and mixed-null (2.145%) regimes, separated from Bonferroni (1.58% / 1.835%); the primary safety gate relies strictly on unique-anatomy paired Wilcoxon and Holm step-down tests.
