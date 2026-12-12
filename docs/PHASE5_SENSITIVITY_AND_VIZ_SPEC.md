# Phase 5 Sensitivity Audits, Publication Figures, & Master Ledger (RFIE v3.4.9a)

- **Protocol:** RFIE v3.4.9a
- **Machine-Readable Lock:** [`results/phase5/phase5_input_lock.json`](../results/phase5/phase5_input_lock.json)

## 1. Locked Inputs (Runtime Loader Aborts on Mismatch)

All 13 consumed Phase 3, Phase 4A, Phase 4B, and OpenKBP processed files in `phase5_input_lock.json` are verified by canonical LF SHA-256 before execution.

## 2. Global Sensitivity (`global_sensitivity.py`)

- **Saltelli-Jansen Sobol (`N_sobol = 512`, `512 * (D + 2)` = `5,120` evals/site) & Morris (`R_morris = 40` trajectories):**
  - 8 tumour kinetic + repair parameters: `alpha_s`, `beta_s`, `T_half_T`, `T_k`, `lambda_repop`, `f_h`, `oer_h`, `rho_clon`.
  - Evaluated via GPU-batched `simulate_tumor_ode_batched_params_cuda` on `Delta_P+_indep` (locked `best_h1a` vs `S_std`) and `TCP_EoT` across all 4 cancer sites (`HNSCC`, `NSCLC`, `PROSTATE`, `GBM`), with bootstrap 95% CIs on `S_i` and `S_Ti`.

## 3. Two-Level NTCP Sweeps, LQL High-Dose OAR Audit & `W_95/5` (`ntcp_and_lql_audits.py`)

- **Two-Level NTCP Sweep** (explicitly tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR` & `PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`):
  - Level 1 `4K x 4K` copula scenarios (`zero`, `baseline`, `high_corr`) via `src/rfie/stats/copula.py`.
  - Level 2 inner heterogeneity grid (`sigma_pat in {0.0, 0.08, 0.15}`, `sigma_logit in {0.0, 0.40, 0.80}`, `rho_pat in {0.0, 0.25, 0.50}`).
- **LQL High-Dose OAR Audit:** Compares exact `LQ` vs Guerrero-Li `LQL` (`uses_geff_approximation = True`) OAR `EQD2` and `NTCP_O` across both `primary_le_8Gy` and `exploratory_gt_8Gy` Tier 2 champions on all 6 configs.
- **`W_95/5` Therapeutic Window Ratio Audit:** Evaluates `solve_w95_5_window_cuda` for `S_std`, `h1b_champion`, and `best_h1a` across all 6 configs (emitting `UNATTAINABLE_BASELINE_GT_5PCT` on `2B_NSCLC_Huang_CRT`).

## 4. Geometry Sensitivity (`geometry_sensitivity.py`)

- **Independent-Per-Organ Tier B (`V_geom = 2,000`/site):** Samples each OAR's sparing archetype (`High`, `Moderate`, `Low`) independently on `2A`, `2B`, `3`, `4`.
- **OpenKBP `N = 167` 3-OAR HNSCC Sensitivity:** Evaluates `S_std`, locked `1A` `h1b_champion`, and `best_h1a` on `openkbp_hnscc_phase5_3oar_sensitivity_20bin_dvhs.parquet` (tagged `EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`).

## 5. Publication Figures & Master Summary (`publication_figures.py`, `results_ledger.py`)

- Generates `fig1_pareto_frontiers`, `fig2_lens2_lens3_mechanistic`, `fig3_phase4a_calibration_h1`, `fig4_phase4b_h4_adaptive_mpc`, and `fig5_phase5_sensitivity_suite` (`300 dpi` PNG + vector SVG) and `results/phase5/results_summary.json` strictly from verified artifacts.
