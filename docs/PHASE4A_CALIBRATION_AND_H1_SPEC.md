# Phase 4A Calibration, Set A/B Sampling & H1b/H1a Decision Lock (RFIE v3.4.9a)

- **Protocol:** RFIE v3.4.9a
- **Machine-Readable Lock:** [`results/phase4/phase4a_input_lock.json`](../results/phase4/phase4a_input_lock.json)
- **MCMC Sampler Engine:** `rfie_torch_adaptive_hmc_v3 (torch==2.14.1+cu126, scipy==1.18.1)` (`pyro-ppl`, `numpyro`, and `arviz` are absent in Python 3.14; self-contained dense-Laplace + empirical-rewhitened Adaptive HMC implemented in `src/rfie/calibration/hmc_sampler.py`).

## 1. Locked Inputs (Runtime Loader Aborts on Mismatch)

1. **Phase 1 Radiobiology Calibration Table:**
   - `data/processed/radiobio/in_vitro_registry.parquet`: `3,149` rows, `354,574` bytes, SHA-256 `49046af83a46bec87dfa4d767b9753f65312852c541d331217656bf546f2bf8d`, strictly `evidence_domain == "in_vitro"` (`3,133` `strict_photon_confirmed` + `16` `unresolved_photon_reference`).
   - Zero cross-domain pooling (`in_vitro`, `in_vivo`, `human_clinical` never mixed in one likelihood). `experiment_identity_key` and `record_content_hash` are strictly separated.
2. **Phase 3 Candidate Pool Inputs:**
   - `results/phase3/tier1_pareto_seeds.parquet`: `57,855` rows, `3,896,391` bytes, SHA-256 `d55358fe7681bfe5afd5fad2681cb9b2e0a682f9a24ae788b7e623d2b0902e15`.
   - `results/phase3/tier2_nsga3_pareto_fronts.parquet`: `30,662` rows, SHA-256 `c971771cf2770bb4ea499794dcf7a519cd581248d20aeb76c6d5afe23add9c43`.
   - `results/phase3/tier2_map_elites_summary.json`: SHA-256 `66188066d905cc4fb59b4ff24a78e2db775bce7fa952c7687cf6f0862b55b13c`.

## 2. Deterministic Candidate Pool Construction (Pre-Set-A)

- Per configuration (`1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`, `2A_NSCLC_Belderbos_RT`, `2B_NSCLC_Huang_CRT` per stratum, `3_PROSTATE`, `4_GBM`):
  - Primary H1b/H1a pool = deduplicated union (by `schedule_id`) of feasible **`primary_le_8Gy`** (`max(d_i) <= 8.0 Gy`) elites from Tier 1 Pareto seeds + Tier 2 NSGA-III fronts, deterministically ranked pre-Set-A by `(-p_plus_indep, log10_n_surv, schedule_id)`: up to `128` top `tau_O`-feasible elites PLUS up to `128` top strictly non-worsening elites (`all MLE NTCP_O <= min(tau_O, NTCP_O(S_std) + 1e-6)` and `OTT <= OTT_std`), deduplicated to `<= 256` per config.
  - `exploratory_gt_8Gy` (`> 8.0 Gy/fx`) is archived strictly separately and never mixed into primary H1b/H1a.
  - HNSCC `1A`/`1B` primary H1b/H1a runs on matched `N = 31` (`OSF_Deviation_002`); `N = 47` is reported strictly separately.

## 3. Set A / Set B & H1b / H1a Statistical Rules

- **Independent Posterior Draws:** Set A (`seed=4201`, `>= 1,000` ESS, `R-hat <= 1.01`) locks candidate(s); Set B (`seed=4202`, `>= 1,000` ESS, deterministic `1,000 -> 2,000 -> 3,000` expansion if any derived decision indicator `MCSE > 0.010`; `N = 3,000` guarantees worst-case `MCSE <= 0.00913`) performs single-shot confirmatory evaluation. `phase4a_pass` hard-fails if `split_rhat_max > 1.01`, `ess_min < 1,000`, or any Set B `MCSE > 0.010`. Both are independent draws from the same fitted posterior (not external clinical validation).
- **H1b:** Lock single `S*_champ` (`d_i <= 8.0 Gy`) on Set A maximizing `E_SetA[P+_indep]` subject to `tau_O` feasibility and `E_SetA[TCP_EoT] >= E_SetA[TCP_EoT(S_std)] - 0.02`. Empty Set A emits `NO_FEASIBLE_CANDIDATE_FOUND` -> `NOT_CONFIRMED`. Confirmed on Set B iff `P_SetB(Delta_P+_indep > +0.005 AND all NTCP_O <= min(tau_O, NTCP_O(S_std) + 1e-6) AND OTT <= OTT_std | data) > 0.95` with `MCSE <= 0.010` (`1A, 1B, 2A, 2B [per stratum], 3`; `4_GBM` strictly Exploratory). Secondary diagnostic `p_h1b_tau_only` (`NTCP_O <= tau_O` without non-worsening) is also logged without overriding H1b.
- **H1a:** Lock up to `K_cand = 5` Set-A feasible candidates: Slot 1 = `S*_champ`, Slots 2–5 = top `4` distinct Set-A candidates maximizing `P_SetA(D_j)` (ties broken by `E_SetA[Delta_P+_indep]`, then `schedule_id`). Strict multi-objective dominance `D_j`: `Delta_TCP_EoT > +0.005`, `NTCP_O <= min(tau_O, NTCP_O(S_std) + 1e-6)` on all OARs (with `< -0.005` on `>= 1` OAR or non-worsening within `1e-6` on all), and `Delta_OTT <= 0`. Confirmed iff `P_SetB(Union_{j=1..K_eff} D_j | data) > 0.95` with `MCSE <= 0.010`; report every individual `P_SetB(D_j)`.
- **Level 1 Outer NTCP Sensitivity Overlay:** Evaluated for every locked H1b champion and best H1a candidate across all 6 configs using `src/rfie/stats/copula.py` (`16`-row `6+1+9` registry, `1,000` outer draws, tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`), saved to `results/phase4/phase4a_level1_ntcp_sensitivity.json`.

## 4. Six Non-Crossed Operating-Point Scenarios

- **Arm A (`p_base in {0.50, 0.70, 0.85}`):** `N_0_unclipped* = -ln(p_base) / S_surv(S_std)`, `N_0_clipped = clip(N_0_unclipped*, 1e5, 1e10)`. If `f_clip <= 0.05`, exclude clipped draws (supplementing to `>= 1,000` unclipped ESS) + log all-draws sensitivity; if `f_clip > 0.05`, emit `PRIOR_RANGE_CLIPPING_GT_5PCT` and report both clipped-retained and unclipped-conditional summaries.
- **Arm B (`N_0 in {1e6, 1e7, 1e8}`):** Fixed-`N_0` sweep across all 6 configs (primary exploratory arm for `4_GBM`).
