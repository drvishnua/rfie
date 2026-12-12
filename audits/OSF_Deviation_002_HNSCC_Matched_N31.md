# OSF Post-Registration Deviation Addendum #002 (`OSF_Deviation_002`)

- **Protocol:** RFIE v3.4.9a (OSF Registration: https://osf.io/b7nwa/)
- **Lead Investigator:** Dr. Vishnu Alagarsamy (ORCID 0009-0006-1420-9042)
- **Co-Investigator:** Dr. Yuvalakshmi Ilango
- **Effective Date (UTC):** 2026-12-12
- **Producing Clean-Tree Commit (`CODE_SHA`):** `de55a8ce29bc17691bc7bd53c0cd68c9feb39e8f`

## 1. Observed Anatomical Feasibility Structure on OpenKBP (`N = 78`)

Under the `OSF_Deviation_001` complete-contour HNSCC cohort (`N = 78` cases from `open-kbp` `provided-data/train-pats`), evaluating standard-of-care `S_std` (`70 Gy / 35 fx`, `2.0 Gy/fx`, Mon-Fri, `360 Gy/h`) against the locked `clinical_ntcp_registry.csv` caps (`tau_O`: Spinal Cord `0.01`, Brainstem `0.01`, Contralateral Parotid `0.25`, Larynx `0.25`, plus `1B` Dysphagia `0.35`) yields:

1. **Subset Split:** `31 / 78 (39.74%)` anatomies satisfy all `1A` and `1B` OAR caps simultaneously under `S_std`, whereas `47 / 78 (60.26%)` anatomies exceed at least one OAR cap (predominantly larynx/parotid geometric overlap) even under standard-of-care `S_std`.
2. **Median Case Audit (`pt_139` vs. `pt_36`):** The initial parotid-median case `pt_139` had `larynx NTCP = 0.909761 > 0.25` under `S_std` and therefore was not `S_std`-feasible. The true median of the `N = 31` `S_std`-feasible subset (sorted by `max_oar_ntcp` at `S_std`) is **`pt_36`** (`W_95/5 = 0.6841`, `parotid_contralateral`-limited).

## 2. Prespecified Deviation Decision

1. **Primary Matched `N = 31` Feasibility Basis (`1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`):**
   - Primary Tier 1 feasibility is defined as **`is_feasible_n31_matched`**: all configuration OAR caps satisfied simultaneously across all `N = 31` `S_std`-feasible OpenKBP anatomies (`78,274 / 282,320` schedules feasible in both `1A` and `1B`).
   - Multi-objective Pareto sorting (`6` objectives in `1A`, `7` objectives in `1B`) optimizes `min log10(N_surv)`, `N = 31` matched cohort-mean OAR NTCPs, and `min OTT`, ranking `top_p_plus_champion` strictly within `primary_le_8Gy` (`<= 8.0 Gy/fx`) by `(p_plus_indep_n31_mean, -log10_n_surv)`.
2. **Arm 0 HNSCC `W_95/5` Median Case:**
   - Primary Arm 0 HNSCC `w95_5_median_case` is set to **`pt_36`**, while `pt_139` is preserved in `legacy_parotid_median_pt139_infeasible_s_std` for audit continuity.
3. **Full Transparency on `N = 47` and `N = 78`:**
   - Full `N = 47` per-schedule sensitivity fields (`feasible_frac_47`, `p_plus_indep_n47_mean`, `is_feasible_all78`, `is_feasible_cohort_mean`) are preserved in the full transactional `ScheduleVault` (`vault_merkle_sha256: a50f56dd266ebc75e3c338759ddaf5c28970a66085a24bf0b043a095cba28fe6`), whereas `results/phase3/tier1_pareto_seeds.parquet` (`57,855` rows, `12` columns, `SHA-256: d55358fe7681bfe5afd5fad2681cb9b2e0a682f9a24ae788b7e623d2b0902e15`) carries the primary `N = 31` matched selection results, `feasible_frac_78`, and base schedule payloads; all separate `N = 47` sensitivity analyses source from `ScheduleVault` or recompute directly with zero silent exclusion.
4. **Strict Non-Pooling & Untouched Thresholds:**
   - `1A_HNSCC_Pure` (6 objectives) and `1B_HNSCC_Hybrid` (7 objectives) remain strictly non-pooled; `clinical_ntcp_registry.csv`, `tau_O` caps, and all frozen pre-registration manifests remain untouched.

## 3. Clean-Tree Tier 1 Handover Artifact Anchors

- `results/phase3/tier1_pareto_seeds.parquet` (`57,855` rows) SHA-256: `d55358fe7681bfe5afd5fad2681cb9b2e0a682f9a24ae788b7e623d2b0902e15`
- `data/vault/phase3_tier1` (`1,693,920` rows, `34` committed chunks) `vault_merkle_sha256`: `a50f56dd266ebc75e3c338759ddaf5c28970a66085a24bf0b043a095cba28fe6`
