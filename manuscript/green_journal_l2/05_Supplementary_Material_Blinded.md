# Supplementary Material — Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours

## Section S1. Technical Reproducibility Crosswalk

This crosswalk maps plain clinical cohort and schedule names used in the main manuscript to immutable computational identifiers inside the open-science reproducibility package:

| Clinical manuscript label | Repository identifier | Anatomy source |
| --- | --- | --- |
| Head & neck (standard organs) | `1A_HNSCC_Pure` | OpenKBP synthetic IMRT (n = 31 primary) |
| Head & neck (dysphagia-constrained, expl.) | `1B_HNSCC_Hybrid` | OpenKBP (n = 31) + Christianen logistic |
| Lung NSCLC (radiotherapy alone) | `2A_NSCLC_Belderbos_RT` | MSKCC PortPy.AI real CT (n = 96) |
| Lung NSCLC (concurrent CRT, expl.) | `2B_NSCLC_Huang_CRT` | MSKCC PortPy.AI real CT (n = 91) |
| Localized prostate | `3_PROSTATE` | MSKCC PortPy.AI real CT (n = 115) |
| Glioblastoma (safety-primary, expl.) | `4_GBM` | 3-tier synthetic DVH |

## Section S2. Protocol Preregistration and Timestamped Amendment Trail

All core statistical criteria, non-pooled cohort boundaries, safety thresholds, and multiplicity adjustments were preregistered prior to execution at an anonymized open-science registry snapshot. Subsequent timestamped methodological amendments recorded: (1) complete-contour cohort-size shortfall handling in OpenKBP head and neck plans (n = 31 primary, with n = 167 overlapping three-organ plans retained separately for sensitivity analysis); (2) full publication-year recovery across 2,853 direct surviving-fraction records enabling chronological validation; (3) incorporation of real MSKCC PortPy.AI lung and prostate CT plans with whole-body volume contours for exact blood-pool EDIC calculations; and (4) log-space baseline anchoring of the 24 h-referenced G2/M cell-cycle redistribution extension.

## Section S3. Complete Mathematical Formulations

1. **Exact Bin-Level Markov Lea-Catcheside Incomplete Repair:** Across each 20-bin DVH slice with dose *d*ᵢ, start time *t*ᵢ, active duration τᵢ = *d*ᵢ / *R*ᵢ, and repair rate μ = ln(2) / *T*₁/₂, intra-fraction protraction factor *G*(μτᵢ) = 2(μτᵢ − 1 + exp(−μτᵢ)) / (μτᵢ)² combines with exact recursive inter-fraction carry-over over dark gaps Δ*t*ᵢ to yield *Q*_eff per organ bin inside the Lyman-Kutcher-Burman normal CDF.
2. **Four-State Tumour Impulse-ODE:** Tracks radiosensitive (*N*_S), radioresistant (*N*_R), and hypoxic (*N*_H) clonogens plus doomed clearing cells (*N*_D), incorporating OER_α, OER_β, dynamic reoxygenation half-time *T*_reox, sublethal repair μ_T, and delayed accelerated repopulation beyond *T*_k with effective doubling time *T*_eff.
3. **24 h-Anchored 3-Compartment G1/S/G2M Cell-Cycle ODE:** Normalizes phase radiosensitivities to unity equilibrium mean, models transient radiation-induced G2/M arrest decaying with τ_block = 8.0 h, integrates inter-fraction dark gaps via fourth-order Runge-Kutta, and subtracts the exact 24 h cadence baseline log-kill in log surviving-clonogen space so Δ log-kill(24 h) = 0 identically.
4. **CT-Grounded Jin Whole-Body EDIC:** EDIC_itdv = 0.12 × MLD + 0.08 × MHD + *F*_blood(*n*) × (MBD × BodyVolume_cc / 61,800 cm³), where *F*_blood(*n*) = 0.45 + 0.35 × 0.85 × √(*n* / 45).
5. **Fixed-Total-Dose Convex Quadratic Programme Benchmark:** Minimizes −(Σ*d*ᵢ + Σ*d*ᵢ² / ρ_T) subject to Σ*d*ᵢ = *n*_std × *d*_std, *d*ᵢ ∈ [0.5, 8.0] Gy, and worst-case quadratic OAR BED caps built from exact DVH E[*s*] and E[*s*²], audited strictly after 0.25 Gy rounding (post-rounding primal violation = 0.000 Gy across all six configurations).

## Section S4. Exhaustive 153,742-Schedule Catalogue Summary

**Supplementary Table S1.** Summary of repeating weekday profiles, clinical benchmarks, ramps, split breaks, dose-rate sweeps, and block statistics across all six non-pooled configurations (191 summary rows).

{{TABLE:supp_table_s1_taxonomy}}

## Section S5. Complete Day-by-Day Winning Schedule Calendars

**Supplementary Table S2.** Exact fraction-by-fraction calendar (fraction index, elapsed day, start time in hours, dose in Gy, active dose rate in Gy/h) for all four locked discovery roles across all six configurations (610 fraction rows).

{{TABLE:supp_table_s2_calendars}}

## Section S6. Convergence Diagnostics, Sensitivity Audits, and Supplementary Figures

- **Hamiltonian Monte Carlo Convergence (2,400 draws per independent set):** All four survival models converged with zero divergences: LQ (R̂ 1.0033 / 1.0024, ESS 1,702.5 / 2,029.5), LQL (R̂ 1.0015 / 1.0016, ESS 1,812.9 / 1,942.1), USC (R̂ 1.0041 / 1.0010, ESS 1,964.1 / 2,135.6), and induced repair (R̂ 1.0044 / 1.0051, ESS 1,476.0 / 1,598.5).
- **Supplementary Figure S1.** Exhaustive score ranges (median and maximum *P*+) across half-Gy (9,475) and variable 6–15 Gy/week (11,966) repeating weekday sweeps.
- **Supplementary Figure S2.** Weekly adaptive action mix across all six cohorts (**A**) and robustness of adaptive composite toxicity across between-organ event correlations ρ_event ∈ {0.0, 0.25, 0.50} (**B**).
- **Supplementary Figure S3.** Whole-body CT blood-volume scaling comparing CT-grounded EDIC (ITDV / 61,800) against uncorrected scan mean body dose in real MSKCC lung NSCLC cohorts.
- **Supplementary Figure S4.** OpenKBP overlapping three-OAR sensitivity (*n* = 167; never pooled with *n* = 31 primary) (**A**) and fixed-total-dose convex quadratic-programming rounded total doses with zero post-round primal violation (**B**).
