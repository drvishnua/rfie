# Phase 4B H4 Noisy Adaptive MPC Specification (RFIE v3.4.9a)

- **Protocol:** RFIE v3.4.9a
- **Machine-Readable Lock:** [`results/phase4/phase4b_input_lock.json`](../results/phase4/phase4b_input_lock.json)
- **Error-Control Qualification:** `"Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4"`

## 1. Locked Inputs (Runtime Loader Aborts on Mismatch)

All 6 inputs in `phase4b_input_lock.json` are verified by canonical LF SHA-256 before execution:
1. `results/phase4/phase4a_handover_artifact_manifest.json` (`af6b593f...`)
2. `results/phase4/phase4a_locked_setA_candidates.json` (`768c0c51...`)
3. `results/phase4/phase4a_stacking_and_cv_summary.json` (`29ed90a8...`)
4. `manifests/clinical_ntcp_registry.csv` (`02bfdda0...`)
5. `manifests/tumor_kinetics_priors.csv` (`24cf11ae...`)
6. `manifests/tier_b_synthetic_dvhs.json` (`81836260...`)

## 2. Six Non-Pooled H4 Cohort Definitions

- **4 Primary Confirmatory Safety Sites** (Holm one-sided `alpha = 0.025`, steps `0.00625, 0.008333, 0.0125, 0.025`):
  1. `1A_HNSCC_Pure`: Unstratified i.i.d. uniform sampling with replacement from matched `N = 31` OpenKBP (`OSF_Deviation_002`; separate descriptive `N = 47` sensitivity logged without pooling); unstratified Tango 1998 for `C1/C3`; Primary Safety + Efficacy.
  2. `2A_NSCLC_Belderbos_RT`: Tier B fixed `667/668/665` (`V = 2,000`); fixed-stratum MaxSafe Tango for `C1/C3`; tagged `"model_conditional_cross_cohort_extrapolation": true`; Primary Safety + Efficacy.
  3. `3_PROSTATE`: Tier B fixed `667/668/665` (`V = 2,000`); **`M_s` empty** (serial CNS terms strictly omitted); Primary Safety + Efficacy.
  4. `4_GBM`: Tier B fixed `667/668/665` (`V = 2,000`); **Primary SAFETY-ONLY** (efficacy strictly exploratory).
- **3 Confirmatory Efficacy Sites (`1A, 2A, 3`):** Two-sided paired Wilcoxon on model-derived `P+_indep,v` (MPC vs paired `S_std` primary, plus descriptive MPC vs locked open-loop `best_h1a`), Holm two-sided `alpha = 0.05` (`0.01667, 0.025, 0.05`). **Safety failure strictly vetoes efficacy.**
- **2 Parallel Exploratory Cohorts (Never Pooled Into Primary Holm):** `1B_HNSCC_Hybrid` and `2B_NSCLC_Huang_CRT` (with per-stratum breakdown).

## 3. Safety, Sample-Size & Closed-Loop Particle-Filter Rules

- **Primary Confirmatory NTCP:** Published MLE population NTCP + Level 2 patient susceptibility ONLY (`sigma_pat = 0.08` LKB `TD50` multiplier; `sigma_logit = 0.40` logistic random intercept ONLY; `rho_pat = 0.25`).
- **Thresholds & Vetoes:** `C1` (`Delta_NI = +0.02`), `C2` (`Binom(p_0 = 0.12)`), `C3` (`Delta_serial = +0.010`), `C4` (`Binom(p_0 = 0.015)`). Deterministic `I_veto = 1.0` if `hat_p_MPC > 0.10`, `hat_Delta_serial,m > +0.005`, or `hat_p_MPC,serial,m > 0.010`.
- **Blinded Pilot:** `V_pilot = 300` (seed `2026030`, strictly discarded) -> locks `V_site in [2,000, 5,000]` (flags `UNDERPOWERED_AT_VMAX_5000_EXPLORATORY` if required `V > 5,000`).
- **Causal Particle-Filter MPC:** Weekly noisy `V_obs = V_true * exp(N(0, 0.12^2))` (where `V_true` includes doomed cells `N_D`), `N_particles = 256`, systematic resampling (`ESS_pf < 0.5 * N_particles`), discrete multipliers `{0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15}` snapped to `0.25 Gy` in `[0.50, 8.00] Gy/fx`, strictly enforcing population MLE + Level 2 safety quantile guards (`p_OAR_pred <= tau_O`, serial `p_serial_pred <= min(0.005, p_serial_std + 0.002)`, and composite `p_comp_pred <= min(0.085, p_comp_std + 0.005)`, falling back to `argmin(p_comp_pred)` if all actions exceed cap).
- **Secondary Outer Sensitivity (`R = 50`):** Level 1 outer NTCP copula + posterior kinetic replicates (`SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION`).
