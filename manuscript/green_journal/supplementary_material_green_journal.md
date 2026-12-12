# Supplementary Material — Radiobiological Fractionation Intelligence Engine (RFIE v3.4.9a)

*(Anonymized Supplementary Appendix for* Radiotherapy and Oncology*)*

---

## Section S1. Single-Owner Radiobiology Physics Equations

### S1.1 Exact $O(n)$ Markovian Lea–Catcheside Repair Kernel
For a schedule with fraction doses $d_i$ delivered at start times $t_i^{\text{start}}$ with constant dose rate $R_i > 0$ and beam-on duration $\tau_i = d_i / R_i$, the effective quadratic dose factor $G_{\text{eff}}$ is computed in $O(n)$ time via the Markovian repair state $M_i$ with repair rate $\mu = \ln(2) / T_{\text{half}}$. Within each fraction, intra-fraction repair uses the exact Lea–Catcheside factor:

$$g(\tau_i) = \frac{2}{\mu \tau_i} \left[ 1 - \frac{1 - \exp(-\mu \tau_i)}{\mu \tau_i} \right]$$

with a fourth-order Taylor expansion guard for $|\mu \tau_i| < 10^{-4}$ to preserve IEEE-754 `float64` precision. Between consecutive fractions $i-1$ and $i$ separated by inter-fraction gap $\Delta t_i = t_i^{\text{start}} - (t_{i-1}^{\text{start}} + \tau_{i-1}) \ge 0$, the carry-over repair state updates recursively without quadratic $O(n^2)$ summation.

### S1.2 Four-Compartment Hybrid Impulse-ODE Tumour Model
Tumour clonogenic dynamics evolve across normoxic radiosensitive ($N_S$), normoxic radioresistant ($N_R$), hypoxic ($N_H$), and sterilized doomed ($N_D$) compartments under carrying capacity $K_{\text{cap}} = 10 N_0$, event-split at repopulation kick-off time $T_k$, and integrated via fourth-order Runge–Kutta (`dt_sub <= 0.25 h`) in a fused NVRTC FP64 CUDA kernel. Radiation cell kill is applied impulsively at beam-off $t_i^{\text{end}}$, transferring sterilized clonogens into $N_D$, which clears exponentially to drive the synthetic volume observation channel $V_{\text{true}}(t)$.

### S1.3 Non-LQ Survival Kernels (`G_eff` Provenance Flag)
Linear-quadratic (`LQ`), linear-quadratic-linear (`LQL`), universal survival curve (`USC`), and induced repair (`IndRep`) kernels incorporate incomplete repair through the effective quadratic dose $q_{\text{eff}}$ (`uses_geff_approximation = True` for `LQL`, `USC`, and `IndRep`).

---

## Section S2. Phase 3 Multi-Lens Optimization Details (Supplementary Table S2)

Tier 1 template enumeration (`282,320` schedules) seeded Tier 2 NSGA-III (`P = 512`, `5` seeds, `100–400` generations) and MAP-Elites (`800` cells) across both `primary_le_8Gy` and `exploratory_gt_8Gy` domains.

### Supplementary Table S1. Complete 16-Row Clinical NTCP Registry (`6 + 1 + 9 = 16`)

| Site | Mode Scope | OAR | Model | `tau_O` | Outer Source (`6+1+9`) | Source DOI |
| --- | --- | --- | --- | ---: | --- | --- |
| HNSCC | `Pure_OpenKBP_AND_Hybrid` | `spinal_cord` | LKB | 0.01 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/0360-3016(91)90172-Z` |
| HNSCC | `Pure_OpenKBP_AND_Hybrid` | `brainstem` | LKB | 0.01 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/0360-3016(91)90172-Z` |
| HNSCC | `Pure_OpenKBP_AND_Hybrid` | `parotid_contralateral` | LKB | 0.25 | `PUBLISHED_95CI` | `10.1016/j.ijrobp.2009.07.1708` |
| HNSCC | `Pure_OpenKBP_AND_Hybrid` | `larynx` | LKB | 0.25 | `PUBLISHED_SD_1D_68PCT_INTERVAL` | `10.1016/j.ijrobp.2009.03.079` |
| HNSCC | `Hybrid_Dysphagia_Mode_ONLY` | `swallowing_spcm_sgl` | Logistic | 0.35 | `PUBLISHED_95CI` | `10.1016/j.radonc.2011.08.009` |
| NSCLC | `Primary` | `normal_lungs` | LKB | 0.20 | `PUBLISHED_95CI` | `10.1016/S0360-3016(02)03986-X` |
| NSCLC | `Branch_2A_Belderbos_RT` | `esophagus_acute_rt_alone_belderbos2005` | LKB | 0.30 | `PUBLISHED_95CI` | `10.1016/j.radonc.2005.03.021` |
| NSCLC | `Branch_2B_Huang2012_CRT` | `esophagus_acute_crt_huang2012` | Logistic | 0.55 | `PUBLISHED_95CI` | `10.1016/j.ijrobp.2011.02.052` |
| NSCLC | `Primary` | `spinal_cord` | LKB | 0.01 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/0360-3016(91)90172-Z` |
| NSCLC | `Primary` | `pericardium` | LKB | 0.05 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/S0360-3016(97)00584-1` |
| PROSTATE | `Primary` | `rectum` | LKB | 0.15 | `PUBLISHED_95CI` | `10.1016/j.ijrobp.2009.03.078` |
| PROSTATE | `Primary` | `urinary_bladder` | LKB | 0.15 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/0360-3016(91)90172-Z` |
| PROSTATE | `Primary` | `femoral_head_worst` | LKB | 0.05 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/0360-3016(91)90172-Z` |
| GBM | `Primary` | `brainstem` | LKB | 0.01 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/0360-3016(91)90172-Z` |
| GBM | `Primary` | `optic_pathway` | LKB | 0.01 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/0360-3016(91)90172-Z` |
| GBM | `Primary` | `normal_brain` | LKB | 0.05 | `PROVISIONAL_CV_ASSUMPTION` | `10.1016/0360-3016(91)90172-Z` |

### Supplementary Table S2. Phase 3 Multi-Lens Optimization Summary (`primary_le_8Gy`)

| Config | NSGA-III Stop Gen | Pareto Size | Champ `n_fx` | Champ `max_d` (Gy) | Champ `P+_indep` | Lens 3 min `lambda*` | Lens 2 H2b Shift Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1A_HNSCC_Pure` | 400 | 2,557 | 30 | 3.25 | 0.825779 | 0.8726 | `[-197.97%, 114.10%]` |
| `1B_HNSCC_Hybrid` | 286 | 2,556 | 40 | 3.00 | 0.753828 | 0.8485 | `[-197.97%, 114.10%]` |
| `2A_NSCLC_Belderbos_RT` | 400 | 2,555 | 24 | 4.00 | 0.262771 | 0.7607 | `[-197.97%, 114.10%]` |
| `2B_NSCLC_Huang_CRT` | 268 | 2,559 | 23 | 4.50 | 0.102620 | 0.7717 | `[-197.97%, 114.10%]` |
| `3_PROSTATE` | 400 | 2,559 | 9 | 8.00 | 0.716355 | 0.8625 | `[-197.97%, 114.10%]` |
| `4_GBM` | 242 | 2,558 | 30 | 3.25 | 0.004539 | 0.7204 | `[-197.97%, 114.10%]` |

---

## Section S3. Phase 4A Bayesian Calibration & Stacking Diagnostics

- **Evidence-Domain Separation:** Strictly `3,133` photon-confirmed *in vitro* records (`16` unresolved photon-reference rows excluded). Protocol A used `643` dated records (`1972–2022`; `2,490` undated excluded); Protocol C used `5`-fold grouped CV (`C1_C2_EXPERIMENT_AND_DOI_ONLY`, `638` components).
- **Two-Level NTCP Governance:** Outer sensitivity (`PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`) and inner heterogeneity (`PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`) remain strictly decoupled.

### Supplementary Table S3. Phase 4A MCMC Convergence & Model Stacking Summary

| Model / Split | `split_rhat_max` | `ess_min` | Protocol C Mean ELPD | Yao Stacking Weight |
| --- | ---: | ---: | ---: | ---: |
| `LQ` | <= 1.003 | >= 1,825.2 | -0.9005 | 0.00 |
| `LQL` | <= 1.003 | >= 1,825.2 | -0.9019 | 0.00 |
| `USC` | <= 1.003 | >= 1,825.2 | -0.9018 | 0.00 |
| `IndRep` | <= 1.003 | >= 1,825.2 | -0.8976 | 1.00 |

---

## Section S4. Phase 4B Adaptive MPC Statistical Architecture & Pilot Sizing

Blinded pilot runs (`V_pilot = 300` per site, discarded prior to confirmatory execution) sized `V_site` (`2,000–5,000`). Primary H4 error control is `"Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4"`. Secondary `R = 50` replicates carry `SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION`.

### Supplementary Table S4. Phase 4B Blinded Pilot Sizing, IUT Components, and `R = 50` Audit

| Cohort | `V_pilot` | `V_site` | `p_comp (S_std)` | `p_comp (MPC)` | `I_veto` | `log10(p_IUT)` | `R = 50` Pass |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `1A_HNSCC_Pure` | 300 | 2,738 | 0.145362 | 0.067933 | False | -7.1400 | 0.78 |
| `2A_NSCLC_Belderbos_RT` | 300 | 3,809 | 0.158834 | 0.071410 | False | -10.6793 | 0.68 |
| `3_PROSTATE` | 300 | 2,000 | 0.037000 | 0.037500 | False | -9.4137 | 0.94 |
| `4_GBM` | 300 | 2,000 | 0.000000 | 0.000500 | False | -5.4579 | 0.68 |
| `1B_HNSCC_Hybrid` | 300 | 4,404 | 0.224342 | 0.075159 | False | -10.8922 | 0.86 |
| `2B_NSCLC_Huang_CRT` | 300 | 5,000 | 0.528600 | 0.387000 | True | 0.0000 | 0.00 |

---

## Section S5. Phase 5 Sensitivity, Level 1 OpenKBP Disclosure, and Geometry Audits

Level 1 `4K x 4K` copula sweeps in `1A_HNSCC_Pure` and `1B_HNSCC_Hybrid` evaluated locked `best_h1a` across all `N = 78` OpenKBP cases (`mean_comp_ntcp = 0.488995` in `1A`, `0.515638` in `1B` at baseline). The `N = 167` three-OAR cohort (`132/167` feasible for `best_h1a` vs `128/167` for `S_std`) is tagged `EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`.

### Supplementary Table S5. Phase 5 Global Sobol, LQL High-Dose OAR, `W_95/5`, and Geometry Summary

| Config | Top Sobol `S_Ti` (`Delta P+`) | LQL `max|dNTCP|` `<= 8 Gy` | LQL `max|dNTCP|` `> 8 Gy` | `W_95/5` (`best_h1a`) | Indep Tier B `E[P+]` |
| --- | --- | ---: | ---: | --- | ---: |
| `1A_HNSCC_Pure` | `alpha_s` (0.880) | 0.030377 | 0.057254 | 0.64865 | OpenKBP |
| `1B_HNSCC_Hybrid` | N/A | 0.024248 | 0.055821 | 0.622775 | OpenKBP |
| `2A_NSCLC_Belderbos_RT` | `alpha_s` (0.869) | 0.005609 | 0.006313 | 0.632645 | 0.000000 |
| `2B_NSCLC_Huang_CRT` | N/A | 0.006100 | 0.006521 | `UNATTAINABLE_BASELINE_GT_5PCT` (16.38% > 5%) | 0.000000 |
| `3_PROSTATE` | `beta_s` (0.752) | 0.116523 | 0.117318 | 0.897338 | 0.039911 |
| `4_GBM` | `rho_clon` (0.882) | 0.000500 | 0.000776 | 0.930260 | 0.000000 |

---

## Section S6. Software & GPU Reproducibility Checklist

- **Environment:** Python `3.14.3`, PyTorch CUDA (`NVIDIA GeForce RTX 4060 Laptop GPU`, peak VRAM `<= 1.20 GB`), MIT license, external GPL-3.0 `opt_frac` (`2798c60`) strictly isolated via subprocess JSON exchange.
- **Verification Gates:** `scripts/verify_checkpoint_audit.py`, `scripts/verify_release_reproducibility.py`, `scripts/verify_manuscript_numbers.py`, and `scripts/verify_green_journal_bundle.py`.
