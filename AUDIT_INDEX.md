# RFIE Protocol v3.4.9a — Mid-Project Independent Checkpoint Audit Index

> **CHECKPOINT SCOPE:** This package covers **Phases 0, 1, 2, and Phase 3 Step 1b ONLY**.
> Phases **3 Step 2** (NSGA-III, MAP-Elites, Convex Search, Lens 3), **4** (Calibration/Sensitivity), **5** (Multi-Cohort Sensitivity & Phase 5 `N=167` 3-OAR OpenKBP sensitivity), and **6** have **not yet been executed**.
>
> **NON-CLINICAL RESEARCH DISCLAIMER:** Pure in-silico radiobiological modeling research software; not a medical device and not validated for clinical treatment delivery. Core repository is MIT-licensed with zero GPL-3.0 source/imports (`anqif/opt_frac@2798c60` runs strictly out-of-tree via JSON-over-stdout subprocess in Gate 9).

---

## 1. Checkpoint Audit Artifacts & Commit Lineage

| Audit Artifact | What It Verifies | SHA-256 Hash | Git Commit Lineage |
| :--- | :--- | :--- | :--- |
| [phase0_env_manifest.json](audits/phase0_env_manifest.json) | Python 3.14.3, RTX 4060 GPU + CUDA 12.6, PyTorch 2.14.1+cu126 | `91fa9036e86ad8e1181b000428c2b406cdc5c14b98f8ea4fdda074c88eba6b40` | `43c6ebc` |
| [phase0_schedule_vault_bench.json](audits/phase0_schedule_vault_bench.json) | 250k DuckDB/Parquet ScheduleVault streaming (`232.67 MB < 400 MB` RSS) | `b812f296efd6b033be8fb006f2bf610a4ba37b1b00c6abcfa84df9d37d802c70` | `43c6ebc` |
| [phase0_gate9_fu2026_audit.json](audits/phase0_gate9_fu2026_audit.json) | Out-of-tree GPL-3.0 `opt_frac@2798c60` Fig. 1(c) match (`0.0%` rel err) | `e2aa423f3349319552ff1f06e3c61026c091a680ccba435af2044955f742b076` | `43c6ebc` |
| [OSF_Deviation_001_OpenKBP_Nmin.md](audits/OSF_Deviation_001_OpenKBP_Nmin.md) | Post-reg addendum: OpenKBP `N_min` `100 -> 78`; isolated `N=167` 3-OAR | `7591e0f131122b7b20f25716b0aa2e8bc5c861a2d4ca40cb93997f0ac76d456f` | `43c6ebc` |
| [openkbp_ingestion_audit.json](audits/openkbp_ingestion_audit.json) | Gate 10 OpenKBP (`N=78` primary + `N=167` Phase 5 SHA continuity) | `a94990aa472979270fe210893dd6f7aaf11d55e21eb2999bbe46a05ee78f9816` | `43c6ebc` |
| [radiobio_registry_audit.json](audits/radiobio_registry_audit.json) | PIDE (photon), STOREDB, CLARIFi, Matsui 2019 (`3,149` unique `in_vitro`) | `417ad6cabcc8eb63237468a0b8c7096feba8222f5eedc73b1090cbeb66e11868` | `43c6ebc` |
| [belderbos2005_provenance_audit.json](audits/belderbos2005_provenance_audit.json) | Full-text confirmation: Belderbos (2005) `N=156`, LKB `n=119` (`7x17` bins) | `2c349994c91ee8a236cd85870d01289cc9fab2bc5db2ab1416a6f8e6bed49b3d` | `43c6ebc` |
| [phase2_gate8_gpu_parity.json](audits/phase2_gate8_gpu_parity.json) | Post-hotfix CUDA vs CPU `float64` parity (`0.3846 GB` VRAM, `0` warnings) | `173674c9e8e2d2d1d305282279edb3cf03f37ffebad654350b7f8480e7bce443` | `d513eea` -> `fabdfca` -> checkpoint `HEAD` |
| [phase3_step1_tier1_audit.json](audits/phase3_step1_tier1_audit.json) | Arm 0 baselines, Lens 2 H2b 108-row surface, `1,693,920`-row Tier 1 Vault | `a2e4fa79dff754e851fd5b7730edf590c95c089e9a26e0cfba0a5a4f61a91c1f` | `6e0e61f` -> `af07b2e` |
| [phase3_step1b_remediation_audit.json](audits/phase3_step1b_remediation_audit.json) | `log10(N_surv)` Pareto tie-breaking & `46,286` Pareto seed export | `685a82acfecb06a22283745dae9142e387a9946e907531f68a61f3ff2322c901` | `af07b2e` |
| [phase3_hnscc_apples_to_apples_addendum.json](audits/phase3_hnscc_apples_to_apples_addendum.json) | `pt_139` larynx finding + matched `N=31` baseline-feasible HNSCC parity | `830db7904a44e6b7dcfa7458ccd1031fa21f4e56226b34726f247ea5a3468c21` | checkpoint `HEAD` |
| [investigator_signoff_ledger.json](audits/investigator_signoff_ledger.json) | Formal PI signature & OSF upload status tracker | `c55a81247468c8b5382c134a423bd0f5ab85ed48d2fae4a8bab06fc012445a83` | checkpoint `HEAD` |
| [checkpoint_audit_verification.json](audits/checkpoint_audit_verification.json) | Automated CPU verifier output (`all_checks_pass: true`, `< 0.5s`) | Self-verifying summary | checkpoint `HEAD` |

> **Pre-Commit `git_sha` Stamp Note:** Generation scripts (`scripts/run_phase3_step1_tier1.py`, etc.) invoke `git rev-parse HEAD` while writing JSONs immediately *before* committing. Consequently, files committed in `af07b2e` internally carry `"git_sha": "6e0e61f184242a6dbd6d59323b2afcf9c3f16bc4"` (their parent commit at execution time). Verification hashes above reflect the exact committed bytes.

---

## 2. Independent Reproduction Recipe (4 Commands)

```bash
ruff check src tests scripts
mypy src tests scripts
pytest -v -m "not slow"
python scripts/verify_checkpoint_audit.py
```

---

## 3. Open Investigator Sign-Off Items & HNSCC Feasibility Addendum

1. **Open PI Sign-Off Items** (`audits/investigator_signoff_ledger.json`):
   - `belderbos2005_nonconcurrent_n119`: **`PENDING_PI_SIGNATURE`** — automated full-text verification confirmed `N=156` (`74 + 45 = 119` non-concurrent, `7 x 17` bins, zero exclusions) without mutating `manifests/clinical_ntcp_registry.csv`; awaiting PI review and `signed: true`.
   - `osf_deviation_001_openkbp_nmin`: **`PENDING_OSF_TIMESTAMP`** — `audits/OSF_Deviation_001_OpenKBP_Nmin.md` awaits live upload + timestamp link on `https://osf.io/b7nwa/`.
2. **HNSCC `pt_139` Feasibility Addendum** (`audits/phase3_hnscc_apples_to_apples_addendum.json`):
   - `pt_139` was deterministically chosen in `src/rfie/search/arm0_and_lens2.py` by median contralateral parotid mean dose alone (`parotid NTCP = 0.209832 <= 0.25`), but its `S_std` (`70 Gy/35 fx`) larynx NTCP is **`0.90976 > 0.25`** (top quartile across `N=78`), making `S_std` infeasible on `pt_139` (`W_95/5 = 0.5127`) and on cohort-mean (`larynx = 0.379227`).
   - Across the true **`N = 31`** `S_std`-feasible OpenKBP subset (median case **`pt_36`**, `W_95/5 = 0.6841`), Tier 1's `31/31`-feasible champion (`20 x 4.0 Gy`, `OTT=25.0 d`) achieves `P+_indep = 0.742591` (`1A`) and `0.697775` (`1B`) vs. `S_std`'s `0.438355` (`1A`) and `0.39415` (`1B`).
