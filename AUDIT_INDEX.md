> **HISTORICAL ARCHIVE — SUPERSEDED BY `v2.2.4` (2026-12-23):** This index documents the frozen historical **v1 pilot** (Protocol v3.4.9a, Phases 0–5). Active canonical Level 2 artifacts, checksums, internal Deviation 003 sign-off (`audits/level2/l2_investigator_signoff_addendum.json`), and submission files live under `results/level2/`, `audits/level2/l2_results_freeze_manifest.json`, and `manuscript/green_journal_l2/`.

# RFIE Protocol v3.4.9a — Master Audit & Artifact Index (`as-of 2026-12-14`)

> **LIVE POST-REMEDIATION STATE (`as-of 2026-12-14`):**
> - **Phases 0–3 Step 1b (Immutable Tier 1 Baseline):** Frozen at `de55a8c` (`CODE_SHA`) / `HANDOVER_SHA` (verified by `scripts/verify_checkpoint_audit.py`).
> - **Phase 3 Step 2 (`--reuse-nsga3-me` on `8927995`, NSGA-III/ME on `507e48b`) & Phase 4A (`8927995`):** Sealed in Section 11.
> - **Phases 4B & 5 (R8 — Clean-Tree Production on `4c796f3`):** Sealed below in Section 12 (`REMED_R8_PROD_SHA`).
>
> **NON-CLINICAL RESEARCH DISCLAIMER:** Pure in-silico radiobiological modeling research software; not a medical device and not validated for clinical treatment delivery. Core repository is MIT-licensed with zero GPL-3.0 source/imports (`anqif/opt_frac@2798c60` runs strictly out-of-tree via JSON-over-stdout subprocess in Gate 9).

---

## 1. Checkpoint Audit Artifacts & Commit Lineage (Canonical LF SHA-256)

| Audit Artifact | What It Verifies | Canonical LF SHA-256 | Git Commit Lineage |
| :--- | :--- | :--- | :--- |
| [phase0_env_manifest.json](audits/phase0_env_manifest.json) | Python 3.14.3, RTX 4060 GPU + CUDA 12.6, PyTorch 2.14.1+cu126 | `c38b09d5119771400362fe1bc4a781f095a44749c05313ce7509ec718e2c12a9` | `43c6ebc` |
| [phase0_schedule_vault_bench.json](audits/phase0_schedule_vault_bench.json) | 250k DuckDB/Parquet ScheduleVault streaming (`232.67 MB < 400 MB` RSS) | `ef98c746527f6f21a7f52817f41e230468c9eeec125727c82c62baaa61c7ba` | `43c6ebc` |
| [phase0_gate9_fu2026_audit.json](audits/phase0_gate9_fu2026_audit.json) | Out-of-tree GPL-3.0 `opt_frac@2798c60` Fig. 1(c) match (`0.0%` rel err + indep git check) | `aa280c3f97a8c11741a703c3503e9cf7d2d7ee471c0ecf356b3a71ca04dbb150` | `43c6ebc` -> `443b4ca` |
| [OSF_Deviation_001_OpenKBP_Nmin.md](audits/OSF_Deviation_001_OpenKBP_Nmin.md) | Post-reg addendum: OpenKBP `N_min` `100 -> 78`; isolated `N=167` 3-OAR | `ae66d08d87d4614a04ee4474e772b90d56d9406edd8a3679a4549585020d7814` | `43c6ebc` |
| [openkbp_ingestion_audit.json](audits/openkbp_ingestion_audit.json) | Gate 10 OpenKBP (`N=78` primary + `N=167` Phase 5 SHA continuity) | `c492be4bb2fb56e234457a5ce3afe41cd4e18f928825908d7a4d0af97eb6efd4` | `43c6ebc` |
| [radiobio_registry_audit.json](audits/radiobio_registry_audit.json) | PIDE (`3,133` strict + `159` unresolved), STOREDB, CLARIFi, Matsui 2019 | `2891429b9a0a71a6cc5f7ad6900b0a2b922b7caaecf7ee2c1c2bb8e814bbd1c3` | `43c6ebc` -> `443b4ca` |
| [belderbos2005_provenance_audit.json](audits/belderbos2005_provenance_audit.json) | Full-text confirmation: Belderbos (2005) `N=156`, LKB `n=119` (`7x17` bins) | `b29f2299b1c846bb7929d58ffba5575d47603aee4c5558591b57fa4a23430a1d` | `43c6ebc` |
| [phase2_gate8_gpu_parity.json](audits/phase2_gate8_gpu_parity.json) | Post-Session-A single-owner LKB CUDA vs CPU `float64` parity (`0.3846 GB` VRAM, `0` warnings) | `9ef5b2e4680abb7846619f2f313cea9161c0b4b38f8b2ab47d12adb250784ffd` | `d513eea` -> `66634cb` -> Session B `HEAD` |
| [phase3_step1_tier1_audit.json](audits/phase3_step1_tier1_audit.json) | Arm 0 baselines (`pt_36` `W_95/5=0.6841`), Lens 2 H2b, `1,693,920`-row vault over restricted finite template benchmark set, exhaustively enumerated within the three predefined families (`282,320` schedules) | `88ca7fcfdc3be3a90387046e64b65fcf1317a660de914a7d1e0b3d59e41f7ef2` | `de55a8c` (`CODE_SHA`) |
| [phase3_step1b_remediation_audit.json](audits/phase3_step1b_remediation_audit.json) | `log10(N_surv)` Pareto tie-breaking, primary `<= 8 Gy/fx` champion cap, matched `N=31` HNSCC rule, & `57,855` Pareto seed export | `668230c8b0223eda4b24f7e047155ec1561d6828d200b8a0d9824b1c91975bd9` | `de55a8c` (`CODE_SHA`) |
| [tier1_handover_artifact_manifest.json](results/phase3/tier1_handover_artifact_manifest.json) | Immutable Tier 1 -> Tier 2 handover manifest (`tier1_pareto_seeds.parquet` SHA-256 + `34`-chunk `ScheduleVault` Merkle root) | `73d59e2f8eb28412d86c8fa53363326c9d193f8da7dc278f62d9afccefa3805e` | `de55a8c` (`CODE_SHA`) |
| [OSF_Deviation_002_HNSCC_Matched_N31.md](audits/OSF_Deviation_002_HNSCC_Matched_N31.md) | Post-reg addendum: matched `N=31` HNSCC cohort-feasibility rule & `pt_36` Arm 0 median (`N=47` in `ScheduleVault`) | `767aa28a27478464657c97a221cd6f8b1413b4adf8ee3548f8c9878c75706f10` | `HANDOVER_SHA` -> `TIER2_LOCK_SHA` |
| [tier2_init_lock.json](results/phase3/tier2_init_lock.json) | Frozen Tier 2 seed-consumption & NSGA-III / MAP-Elites initialization lock (`57,855` seeds) | `d1a621a87b65646412b918ba090f1500c3f5a3578d497ae34064db01ff90c824` | `TIER2_LOCK_SHA` |
| [phase3_hnscc_apples_to_apples_addendum.json](audits/phase3_hnscc_apples_to_apples_addendum.json) | `pt_139` larynx finding + matched `N=31` baseline-feasible HNSCC parity | `9fc96a7efa59f9f6a67270629bf2dc7d55aa00e72f862e815d6f1ca668e60527` | `66634cb` |
| [investigator_signoff_ledger.json](audits/investigator_signoff_ledger.json) | Closed PI sign-off ledger (`Belderbos n=119` signed, `OSF_Deviation_001` & `OSF_Deviation_002` `TIMESTAMPED_ON_OSF`) | Updated at `HANDOVER_SHA` | `HANDOVER_SHA` |
| [checkpoint_audit_verification.json](audits/checkpoint_audit_verification.json) | Automated CPU verifier output (`all_checks_pass: true`, `< 0.5s`) | Self-verifying summary | `HANDOVER_SHA` |

> **CRLF vs. LF Manifest Reconciliation:** Five of six manifests in `manifests/` are byte-identical (after `\r\n -> \n` canonical LF normalization) to `preregistration_lock/manifests/`:
> - `clinical_ntcp_registry.csv`: `02bfdda024d17ebf14f7e9b9867daf86f337b102f44acf4a13a4abdda8c55d96` (LF)
> - `fu2026_benchmark_freeze.json`: `416468a59023e3efaf4ea15a98e935ddedd5e23975e1563d97f3c30e185599ff` (LF)
> - `site_tumor_provenance.csv`: `02b9b28027691749f29a54bd4973b7e2aa79cedf6d3074c71de1a4e60d56f06a` (LF) / `b998eef1843c4762e55d95b91894af50fb7d121a8788f8b392a5d715513b4e49` (Windows CRLF)
> - `tier_b_synthetic_dvhs.json`: `818362604edd8f8689e9be1be1aac3eba86cc7bae111ce993d7c2bd4092e85a5` (LF)
> - `tumor_kinetics_priors.csv`: `24cf11aec2e6dc0f3ef69926064fcddbd31ffdec3111e1c3d603298da811b362` (LF) / `47bb61cba64ab3e113ca7c68b507dd378810de4359ce394a83ba564e7a508152` (Windows CRLF)
> - `openkbp_release_manifest.json`: active `OSF_Deviation_001` = `3571a1eba237605fab99284b320e23154d32978357c3c0eac9dede6fdc67a951` (LF) vs. locked pre-deviation = `fce4d181c1234d9737e09e04b3389cea074ad30dc2f86d6508326a05d800f793` (LF).

---

## 2. Independent Reproduction Recipe

```bash
python -m venv .venv
# Activate .venv (Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"

ruff check src tests scripts
mypy src tests scripts
pytest -v -m "not slow"
python scripts/verify_checkpoint_audit.py
```

---

## 3. Closed Investigator Sign-Offs & Matched `N = 31` HNSCC Summary

1. **Closed PI Sign-Off Items** (`audits/investigator_signoff_ledger.json`):
   - `belderbos2005_nonconcurrent_n119`: **`APPROVED_AND_SIGNED`** (`signed: true`, `2026-12-12T06:50:00Z`) by Dr. Vishnu Alagarsamy (ORCID `0009-0006-1420-9042`); full-text locators confirmed (`N=156`: `74` RT-alone + `45` seq CRT = `119` non-concurrent, `7 x 17` bins, `37` conc CRT excluded).
   - `osf_deviation_001_openkbp_nmin`: **`TIMESTAMPED_ON_OSF`** (`signed: true`, live URL `https://osf.io/b7nwa/overview`, update date `2026-12-12`, snapshot `2026-12-12T06:34:53Z`; embargoed until `2027-12-01`).
2. **Matched `N = 31` vs. `N = 47` HNSCC Tier 1 Summary** (descriptive in-cohort Tier 1 benchmark, not external validation):
   - Arm 0 `w95_5_median_case` is **`pt_36`** (`W_95/5 = 0.6841`, `parotid_contralateral`-limited), while `pt_139` (`larynx NTCP = 0.90976 > 0.25`) is preserved under `legacy_parotid_median_pt139_infeasible_s_std`.
   - On the matched **`N = 31`** `S_std`-feasible OpenKBP subset (`78,274` feasible schedules), the Tier 1 champion (`[2.0, 3.0, 3.0, 3.0, 4.0] x 4 = 60.0 Gy / 20 fx`, `OTT = 25.0005 d`) achieves `P+_indep = 0.742591` (`1A`) / `0.697775` (`1B`) vs. `S_std`'s `0.438355` (`1A`) / `0.39415` (`1B`).
   - Separately on the **`N = 47`** `S_std`-infeasible subset, the same champion yields `P+_indep_n47_mean = 0.223906` (`1A`) / `0.210393` (`1B`).

---

## 4. Two-Commit Tier 1 -> Tier 2 Handover Provenance & Companion Artifacts

- **Producing Clean-Tree Commit (`CODE_SHA`):** `de55a8ce29bc17691bc7bd53c0cd68c9feb39e8f` (`de55a8c`, `source_tree_clean: true`)
- **Handover Bundle Commit (`HANDOVER_SHA`):** Zero code/manifest/script diffs relative to `CODE_SHA` (`git diff --name-only de55a8c HEAD -- src/ manifests/ scripts/` is empty)
- **`results/phase3/tier1_pareto_seeds.parquet` (`57,855` rows):** `d55358fe7681bfe5afd5fad2681cb9b2e0a682f9a24ae788b7e623d2b0902e15`
- **`data/vault/phase3_tier1` (`1,693,920` rows, `34` committed chunks):** `vault_merkle_sha256 = a50f56dd266ebc75e3c338759ddaf5c28970a66085a24bf0b043a095cba28fe6`
- **Companion Export Artifacts (outside git):** `../rfie_checkpoint_audit_bundle_v3.zip`, `../rfie_tier1_pareto_seeds_v3.parquet` (exact SHA-256 `d55358fe...`), and `../rfie_tier1_vault_archive_v3.zip`.

---

## 5. Phase 3 Step 2 (`TIER2_CODE_SHA = 80afdcc` -> `TIER2_RESULT_SHA`)

- **Producing Clean-Tree Commit (`TIER2_CODE_SHA`):** `80afdccd2506ae00da96a739fbe868977af40c0d` (`80afdcc`, `source_tree_clean: true`, zero diff against `80afdcc` on `src/`, `manifests/`, `scripts/`)
- **Consumed Tier 1 Seed Input:** `results/phase3/tier1_pareto_seeds.parquet` (`57,855` rows, SHA-256 `d55358fe7681bfe5afd5fad2681cb9b2e0a682f9a24ae788b7e623d2b0902e15`)
- **Tracked Step 2 Audit & Result Artifacts (Canonical LF SHA-256):**
  - [phase3_step2_tier2_audit.json](audits/phase3_step2_tier2_audit.json): `3f29129f910af1e01bdbdaf34bac70fa28bf5c216dc4c0fa65b87feb9575a26f`
  - [tier2_handover_artifact_manifest.json](results/phase3/tier2_handover_artifact_manifest.json): `1c60efb675363475c6b7d7435823e51f80f3510ed8a9c7b93ca6b45442fe785b`
  - [tier2_map_elites_summary.json](results/phase3/tier2_map_elites_summary.json): `66188066d905cc4fb59b4ff24a78e2db775bce7fa952c7687cf6f0862b55b13c`
  - [lens3_dynamic_isotcp_summary.csv](results/phase3/lens3_dynamic_isotcp_summary.csv): `1f1ee8a79f8d72fad4b0ea338db21950fe9bc2036c7593c50f2ca85f2d20820f`
- **Gitignored Binary & Vault Anchors:**
  - `results/phase3/tier2_nsga3_pareto_fronts.parquet`: `30,662` rows, SHA-256 `c971771cf2770bb4ea499794dcf7a519cd581248d20aeb76c6d5afe23add9c43`
  - `data/vault/phase3_tier2`: `11,134,517` total rows (`9,207,833` feasible, `1,926,684` rejected, `11,108,292` unique `schedule_id`s), `vault_merkle_sha256 = e7a4b4cb0c70350c026878b036008f62bd9c18102224b3211ecbb9143827e7a8`
- **Hardware & Runtime:** `NVIDIA GeForce RTX 4060 Laptop GPU`, `5,120.906 s` wall time, `0.347008 GB` peak VRAM, `704.86 MB` peak RSS.

---

## 6. Phase 4A (`PHASE4A_CODE_SHA_v3 = 641f347` -> `PHASE4A_RESULT_SHA_v3`)

- **Producing Clean-Tree Commit (`PHASE4A_CODE_SHA_v3`):** `641f347e6c2ddced163f85f19de30a044b1154b2` (`641f347`, `source_tree_clean: true`, zero diff against `641f347` on `src/`, `manifests/`, `scripts/`)
- **Consumed Inputs:** `data/processed/radiobio/in_vitro_registry.parquet` (`3,133` `strict_photon_confirmed` rows, SHA-256 `49046af83a46bec87dfa4d767b9753f65312852c541d331217656bf546f2bf8d`) + Phase 3 candidate pools (`d55358fe...`, `c971771c...`, `66188066...`).
- **Tracked Phase 4A Audit & Result Artifacts (Canonical LF SHA-256):**
  - [phase4a_calibration_h1_audit.json](audits/phase4a_calibration_h1_audit.json): `1d7d81554e64c729a26a92026c663183d99c8e2422c6fb93eb792d62ec2817a9`
  - [phase4a_input_lock.json](results/phase4/phase4a_input_lock.json): `e7c550907db9a80575bea1650684a40e9858399d0e4a6555eb07276d8a4678df`
  - [phase4a_handover_artifact_manifest.json](results/phase4/phase4a_handover_artifact_manifest.json): `af6b593fa4cabfb66f55a22354be106a0fba8458a8c49091c72fbad038b75f01`
  - [phase4a_stacking_and_cv_summary.json](results/phase4/phase4a_stacking_and_cv_summary.json): `29ed90a84730bd48ab80f018cfa06b567c04f98446a4168ca3b67f1a29a5efdb`
  - [phase4a_locked_setA_candidates.json](results/phase4/phase4a_locked_setA_candidates.json): `768c0c5186e5568b9b20f776d6cd09d27c6a0169ceae62a4b15e11794ddbab39`
  - [phase4a_h1b_h1a_setB_results.json](results/phase4/phase4a_h1b_h1a_setB_results.json): `394ccc7e8a69e066e9a113215841740eeb4a17c951349dbb17d36212b39ee2de`
  - [phase4a_level1_ntcp_sensitivity.json](results/phase4/phase4a_level1_ntcp_sensitivity.json): `631234d0ae0d0c8b403962eb7edff896263d768f3a68f05ce355d2e68785ceb4`
  - [phase4a_operating_point_sensitivity.csv](results/phase4/phase4a_operating_point_sensitivity.csv): `30c45e2d121d388c53b83a61074168edbded84d1d5f8111f3c681da1d9e924b7`
- **Hardware & Runtime:** `NVIDIA GeForce RTX 4060 Laptop GPU`, `240.936 s` wall time, `1.195195 GB` peak VRAM, `1,434.27 MB` peak RSS.

---

## 7. Phase 4B — H4 Noisy Adaptive MPC (`PHASE4B_CODE_SHA_v2 = 526204d` -> `PHASE4B_RESULT_SHA_v2`)

- **Producing Clean-Tree Commit (`PHASE4B_CODE_SHA_v2`):** `526204d4a95dc795889aa3c3a60c3a717ab9c695` (`526204d`, `source_tree_clean: true`, zero diff against `526204d` on `src/`, `manifests/`, `scripts/`)
- **Consumed Inputs:** Phase 4A handover (`af6b593f...`), locked Set A candidates (`768c0c51...`), stacking/CV summary (`29ed90a8...`), and frozen manifests (`02bfdda0...`, `24cf11ae...`, `81836260...`).
- **Tracked Phase 4B Audit & Result Artifacts (Canonical LF SHA-256):**
  - [phase4b_h4_mpc_audit.json](audits/phase4b_h4_mpc_audit.json): `6cfd0ac23bb502d1e41d58892a634b541a86aee20c26ab9d325ee963f4ab3b72`
  - [phase4b_input_lock.json](results/phase4/phase4b_input_lock.json): `03e7e270a8ba7b067fadd877ef97f263d8a9568c0031205145dc5b0e035389c1`
  - [phase4b_handover_artifact_manifest.json](results/phase4/phase4b_handover_artifact_manifest.json): `e64ef1243bc873e28873793cac8979adb4122918db131992447883e54b064276`
  - [phase4b_h4_pilot_sizing.json](results/phase4/phase4b_h4_pilot_sizing.json): `6487ed6848cc84feb60e45b6494aa7b1600a009958968841658617a6a4906f50`
  - [phase4b_h4_primary_safety_efficacy.json](results/phase4/phase4b_h4_primary_safety_efficacy.json): `a575f34b7977dde0893ad423d7403403189a0f1de7e5d9e1a493b20b2309c7b1`
  - [phase4b_h4_secondary_outer_r50.json](results/phase4/phase4b_h4_secondary_outer_r50.json): `a33b2c50c912cbde39b6de1bf69551cf96c8735938aba02d047b655e5232d987`
- **Hardware & Runtime:** `NVIDIA GeForce RTX 4060 Laptop GPU`, `504.169 s` wall time, `0.333466 GB` peak VRAM, `1,308.49 MB` peak RSS.

---

## 8. Phase 5 — Global Sensitivity Audits & Programmatic Publication Figures (`PHASE5_CODE_SHA = ab67af3` -> `PHASE5_RESULT_SHA`)

- **Producing Clean-Tree Commit (`PHASE5_CODE_SHA`):** `ab67af35496cf9283f331be9623fed992383716f` (`ab67af3`, `source_tree_clean: true`, zero diff against `ab67af3` on `src/`, `manifests/`, `scripts/`)
- **Tracked Phase 5 Audit, Result, & Figure Artifacts (Canonical LF SHA-256):**
  - [phase5_sensitivity_viz_audit.json](audits/phase5_sensitivity_viz_audit.json): `f64f75df14b1585c2a9eb7e54fbb7ac27cfdc9bf9779adfd55ed9446f4af5c8a`
  - [phase5_input_lock.json](results/phase5/phase5_input_lock.json): `b0af7e10ebc23d60ff45ebb563ae0387d01c4d3b1219ac0cbc5ba860592aefa1`
  - [phase5_handover_artifact_manifest.json](results/phase5/phase5_handover_artifact_manifest.json): `cf54bdf500e56c44e42bf8535a7414b9da1697f90a9df47d8e45c6b0a9a3f55f`
  - [phase5_global_sensitivity.json](results/phase5/phase5_global_sensitivity.json): `dc4758547b3933f84c5c8e61dc156c9bf0629ec25e97e154d9b45a7056183b11`
  - [phase5_ntcp_lql_w95_5.json](results/phase5/phase5_ntcp_lql_w95_5.json): `f31ce30087bb8eccc6f676a2ac621fe46806533343693dad2649f895cdc04ad1`
  - [phase5_geometry_sensitivity.json](results/phase5/phase5_geometry_sensitivity.json): `a700a3c569f51249c23840d18246e0ce58414ea1448030e3cd0aafcc4aee9131`
  - [results_summary.json](results/phase5/results_summary.json): `fbecf0ef76fa0f24ef317f7f847def981301f6b756e1d498fa0efa1f8a7ccc0a`
  - [fig1_pareto_frontiers.png](results/phase5/figures/fig1_pareto_frontiers.png): `674eccd01eb057fbed447d194b09a11e348a65b11587281405c3009ea7f2feb3`
  - [fig1_pareto_frontiers.svg](results/phase5/figures/fig1_pareto_frontiers.svg): `7750da21331958834f0ecd59501b27e0483a31de9ff43ee454d9af2114b505d6`
  - [fig2_lens2_lens3_mechanistic.png](results/phase5/figures/fig2_lens2_lens3_mechanistic.png): `dd70af0cab3f0c35dace73a7174db73873763f19f757e110776767e514a54e92`
  - [fig2_lens2_lens3_mechanistic.svg](results/phase5/figures/fig2_lens2_lens3_mechanistic.svg): `152fc134a9aa5a5a604ae023072ccc87dade0bdf5ca631c3725cec156aff8829`
  - [fig3_phase4a_calibration_h1.png](results/phase5/figures/fig3_phase4a_calibration_h1.png): `be0b13e4250e8cc7aa8fd83e5825b77c27201a16c71107c5c25b2e7fd37903f5`
  - [fig3_phase4a_calibration_h1.svg](results/phase5/figures/fig3_phase4a_calibration_h1.svg): `2b83bbe8bb675535f67f0cf94a191854dc748a2a5b8495b3da2cf68e87d0d213`
  - [fig4_phase4b_h4_adaptive_mpc.png](results/phase5/figures/fig4_phase4b_h4_adaptive_mpc.png): `fcade99f6b4d6bba7014b0caf2bdf1bf2b270be2909fc284d68f12595843eff5`
  - [fig4_phase4b_h4_adaptive_mpc.svg](results/phase5/figures/fig4_phase4b_h4_adaptive_mpc.svg): `b73a410c80f24795b1cfe2e5284f9e687b0da68a579ea86ece741f54c7dcf7c7`
  - [fig5_phase5_sensitivity_suite.png](results/phase5/figures/fig5_phase5_sensitivity_suite.png): `294b257b1df7c084046f9deb43269514dc8bba975d1a4778c4723e4eff035b1b`
  - [fig5_phase5_sensitivity_suite.svg](results/phase5/figures/fig5_phase5_sensitivity_suite.svg): `71c1c06c44e2cb805f2fecf80e3706ff27f168eb6a7001c0512dafcfa73552f3`
- **Hardware & Runtime:** `NVIDIA GeForce RTX 4060 Laptop GPU`, `213.438 s` wall time, `0.021236 GB` peak VRAM, `1,018.73 MB` peak RSS.

---

## 9. Phase 6 — Reproducibility Freeze & Programmatic Manuscript Audit (`d36003d` -> `PHASE6_PRE_RELEASE_SHA`)

- **Base Commit (`PHASE5_RESULT_SHA`):** `d36003d275ede8b82a11486dbc540973b745c718` (`d36003d`)
- **Tracked Phase 6 Governance, Manuscript, & Audit Artifacts (Canonical LF SHA-256):**
  - [CITATION.cff](CITATION.cff): `71a9f20f8187b94e8947f0b9b7940abfa9edd1a1fdc3beab83c11b6d96cc846e`
  - [.zenodo.json](.zenodo.json): `5c6ac6ad349d297b1015f16a14c23ed068b8bcc88ef1843ec9d57a70aa1cd9e1`
  - [README.md](README.md): `d231187ab589d0bd33bc4544b4e85208a2134474b3e6329b9f0808d93152e8c9`
  - [RFIE_v349a_manuscript.md](manuscript/RFIE_v349a_manuscript.md): `8513a6ecb0a4330a8084fb0a3b44976167a5ab7c1650a6b6ed838701ac69bb5d`
  - [table1_six_configurations_and_ntcp_registry.md](manuscript/tables/table1_six_configurations_and_ntcp_registry.md): `18c3fa96e916a1c622e0a32884fc62c6f4c2f537c40ab19510fb4916841decd3`
  - [table2_phase3_lens1_lens2_lens3_summary.md](manuscript/tables/table2_phase3_lens1_lens2_lens3_summary.md): `91ea29f693a8f6dc413c425734829341f0b95c9b5be6a6dc83691401737f6ec4`
  - [table3_phase4a_calibration_and_h1_verdicts.md](manuscript/tables/table3_phase4a_calibration_and_h1_verdicts.md): `2aed673aede767b5e680f756004fdbf16d67504f9be5dab0479401139613e0c5`
  - [table4_phase4b_h4_adaptive_mpc_results.md](manuscript/tables/table4_phase4b_h4_adaptive_mpc_results.md): `967d70f1fa040b24354b53f095cfd8fe34d6eae6bd418f273c0432367ec8a858`
  - [table5_phase5_sensitivity_audits.md](manuscript/tables/table5_phase5_sensitivity_audits.md): `7d6416ae18bb8262e0ce1accc0868ce0e1a74cd76341f6f795274744f8f551d`
  - [phase6_manuscript_and_release_audit.json](audits/phase6_manuscript_and_release_audit.json): `3477a4cd181541eb08620f9b190d49eac771a5597c83d4cac46d51002e08352e`

---

## 10. Post-Remediation Clean-Tree Production Cascade (`507e48b` & `4ca042e` -> `REMED_PROD_RESULT_SHA`)

- **Phase 3 Step 2 (`507e48b95c56d0bca675e6a7e8692b6765de2a3c`, `3795.341 s`, `1.180902 GB` VRAM):**
  - [phase3_step2_tier2_audit.json](audits/phase3_step2_tier2_audit.json): `d8129737021657cc9e604efb4c834707b35bf33bd04cfb06870fb2bb10ba1a30`
  - [tier2_handover_artifact_manifest.json](results/phase3/tier2_handover_artifact_manifest.json): `45f5f00c029567b4fd73238fa58229d02137ce6bfcf9cb162f90f375499fd523`
  - [tier2_map_elites_summary.json](results/phase3/tier2_map_elites_summary.json): `d1e45caa98a83e9105ff42d76ac71a4bd6a0ce61af8b80af5d5192ad5ab1b393`
  - [lens3_dynamic_isotcp_summary.csv](results/phase3/lens3_dynamic_isotcp_summary.csv): `14e255696178acd2bea0f51ce2621c604d8a5cb05bc6a51866ed7cd738543a2c`
  - `results/phase3/tier2_nsga3_pareto_fronts.parquet` (gitignored): `a5370de8ede2e9453c22f27f4030fb14808ed0bdf03f82e44c0b61d9e745e445`
- **Phase 4A (`4ca042e855f3be47e07c61ec636e38e18305335c`, `262.913 s`, `1.194686 GB` VRAM):**
  - [phase4a_calibration_h1_audit.json](audits/phase4a_calibration_h1_audit.json): `a70890f9caa3a352ac8152f24cd8395b9e669447d32f43626b03c6346c73f244`
  - [phase4a_input_lock.json](results/phase4/phase4a_input_lock.json): `23004f21c4c16cacb3283b3055c3068ed5f0e52ba71fe6498849775d1188b6a0`
  - [phase4a_handover_artifact_manifest.json](results/phase4/phase4a_handover_artifact_manifest.json): `fb31fd36c369dcb168b6d80f2ca745e8249b39f05ac7a464665dbd985828745b`
  - [phase4a_stacking_and_cv_summary.json](results/phase4/phase4a_stacking_and_cv_summary.json): `da4e9bb6b011ca97a4ff629e03a270f02270ef8968cbad93b4e69719d4c1be5f`
  - [phase4a_locked_setA_candidates.json](results/phase4/phase4a_locked_setA_candidates.json): `12035c455b35f7cf97a140d90cd47b44d03c419f381166b0622015dce892fdaf`
  - [phase4a_h1b_h1a_setB_results.json](results/phase4/phase4a_h1b_h1a_setB_results.json): `d6c490a598b4233ad6c174192a22dd994d763b5ab59259b118a48800e2b7ea57`
  - [phase4a_operating_point_sensitivity.csv](results/phase4/phase4a_operating_point_sensitivity.csv): `8e651a88feaccd48b8c23f5480790cbe99a0409ad35a80f044a3a30ff1c4b4fe`
- **Phase 4B (`4ca042e855f3be47e07c61ec636e38e18305335c`, `465.723 s`, `2.721780 GB` VRAM):**
  - [phase4b_h4_mpc_audit.json](audits/phase4b_h4_mpc_audit.json): `7cf47d278d2ecd34701c0ccd2a5fb4818c817339eefa858da36c299b45fc3f26`
  - [phase4b_input_lock.json](results/phase4/phase4b_input_lock.json): `e35d880d557138a7c3feca3f4f8537496d9dd6d2773bf8556d09fe06a6cad1d3`
  - [phase4b_handover_artifact_manifest.json](results/phase4/phase4b_handover_artifact_manifest.json): `ac884868d90fcbf130429c622504b7c63365b2e969cf5406104748ba5f2cb1e6`
  - [phase4b_h4_pilot_sizing.json](results/phase4/phase4b_h4_pilot_sizing.json): `2fe015a3bd47d88095d4047f3fc7df4a6ced35890fd6a184aa6d008c3a60e331`
  - [phase4b_h4_primary_safety_efficacy.json](results/phase4/phase4b_h4_primary_safety_efficacy.json): `eceb452c673ec7759b1ae5b02c4290d3d33aee28dc78eaa18b711f97d35f31fb`
  - [phase4b_h4_secondary_outer_r50.json](results/phase4/phase4b_h4_secondary_outer_r50.json): `035001b2745a83bbe0de6754daa8b97bc3f1385fea6ef6c584d8b88005527ab0`
- **Phase 5 (`4ca042e855f3be47e07c61ec636e38e18305335c`, `253.117 s`, `0.513473 GB` VRAM):**
  - [phase5_sensitivity_viz_audit.json](audits/phase5_sensitivity_viz_audit.json): `08a55f085204b16c347c1357ec7a65f4c61ff05ba130a4cf71f48826137f6fd9`
  - [phase5_input_lock.json](results/phase5/phase5_input_lock.json): `ca2cba4d937b77014b8a3a5e789f1ed7eba21f98584c7880e4e425a38a5ef0c1`
  - [phase5_handover_artifact_manifest.json](results/phase5/phase5_handover_artifact_manifest.json): `5710a99d4d373813b8ef36b76bde0a4433879f34d77b8968955760a7e3eda5c6`
  - [phase5_global_sensitivity.json](results/phase5/phase5_global_sensitivity.json): `19167d1953a9641f5a2ff3dddde942a51712774134569472a61bb4b1134e4609`
  - [phase5_ntcp_lql_w95_5.json](results/phase5/phase5_ntcp_lql_w95_5.json): `1db000b3269562f0024070b4e6976410a92ee0750e4aebfea22af721f50dec48`
  - [phase5_geometry_sensitivity.json](results/phase5/phase5_geometry_sensitivity.json): `045d8077e12552c8abebbf5cb0867e12e6dcd7b42ba58c56829a7ff9437d5820`
  - [results_summary.json](results/phase5/results_summary.json): `53e65d70679dabab7a057a71b949db20de616a7fbbc15d30a85e2a8a4b1e697d`
  - [fig1_pareto_frontiers.png](results/phase5/figures/fig1_pareto_frontiers.png): `0e21f3a42e098d8c224a61db749ea6b0536e5081c395b9aa976a67f46f59337b`
  - [fig1_pareto_frontiers.svg](results/phase5/figures/fig1_pareto_frontiers.svg): `86501548b8be3bf062d6bc9818a80bcbbc9138c886788b67bd4afeadc76409b4`
  - [fig2_lens2_lens3_mechanistic.png](results/phase5/figures/fig2_lens2_lens3_mechanistic.png): `8dd435bae7879ac143c73e49e536db0996753028bc3be7363b6949f64259435e`
  - [fig2_lens2_lens3_mechanistic.svg](results/phase5/figures/fig2_lens2_lens3_mechanistic.svg): `e299f803bbc1398310a3a567b61a76d7d70bd154b341bd25b6783825bea93b03`
  - [fig3_phase4a_calibration_h1.png](results/phase5/figures/fig3_phase4a_calibration_h1.png): `e04a815087852a7102a9dec178eb492c2541fdefb4fdffd337828f0416b6d0fe`
  - [fig3_phase4a_calibration_h1.svg](results/phase5/figures/fig3_phase4a_calibration_h1.svg): `654d4309b7af8f25d24143095ef09bccbac06e521153ec6bcacc6fe19edb556f`
  - [fig4_phase4b_h4_adaptive_mpc.png](results/phase5/figures/fig4_phase4b_h4_adaptive_mpc.png): `80d25410838334976e21bf61664ad076ed00a5fbad32d0747322ab603f659d06`
  - [fig4_phase4b_h4_adaptive_mpc.svg](results/phase5/figures/fig4_phase4b_h4_adaptive_mpc.svg): `002282a0660978fdf42aba3b655e8a8707ac0002907529ad4f5975d467de3959`
  - [fig5_phase5_sensitivity_suite.png](results/phase5/figures/fig5_phase5_sensitivity_suite.png): `74edfa0c9388603dfacd607befae038df24ab8ad06e27d9b563776a807736b70`
  - [fig5_phase5_sensitivity_suite.svg](results/phase5/figures/fig5_phase5_sensitivity_suite.svg): `d9e27cfa2c9894c956bf243d8c56cd0eb9212ed73fff179436e2e34b0136e8f8`

---

## 11. Post-R6D Clean-Tree Production Cascade (`507e48b` -> `8927995` -> `3695ddc` -> `REMED_R6_PROD_SHA`)

- **Phase 3 Step 2 (NSGA-III/ME on `507e48b`; Convex QP & Lens 3 on `892799504367b6cccc42a269294213ddd51fb701`, `1864.879 s`, `0.000377 GB` VRAM):**
  - [phase3_step2_tier2_audit.json](audits/phase3_step2_tier2_audit.json): `7bd812ec198ebb6c5fa72d04e57571f3874b2acef35858db33b3cdfc31880807`
  - [tier2_handover_artifact_manifest.json](results/phase3/tier2_handover_artifact_manifest.json): `c401e72f816d6482a86254b1f0339d2fa1f5568fcce97c6dee57e20d93f25d75`
  - [lens3_dynamic_isotcp_summary.csv](results/phase3/lens3_dynamic_isotcp_summary.csv): `1b54f48374001b654d6d2bd09afc4eb06d66dfe3426656e240eed7385830df68`
- **Phase 4A (`892799504367b6cccc42a269294213ddd51fb701`, `271.501 s`, `1.194686 GB` VRAM):**
  - [phase4a_calibration_h1_audit.json](audits/phase4a_calibration_h1_audit.json): `8e8b5f8e4da76440921b82b8226cf189de6a2aa32899231c3ac0d95ea738be8a`
  - [phase4a_handover_artifact_manifest.json](results/phase4/phase4a_handover_artifact_manifest.json): `2a90426d82f98649e44e7130a22fe5766fa086eb2a15a94339bc98bf07567b46`
  - `results/phase4/phase4a_stacked_posterior_draws.npz` (raw-byte SHA-256, gitignored): `7b4c1ccaea8f9101210d61573e0b767f8a74332ec1f15bad81452290237461e5`
- **Phase 4B (`3695ddc5a6940d16d88e994a1aeb2ed4cb3595ae`, `689.428 s`, `0.616952 GB` VRAM):**
  - [phase4b_h4_mpc_audit.json](audits/phase4b_h4_mpc_audit.json): `5e33d93756c6616bfe95075369ecfae32d7c79e8046830f232cd22cdcc1b9b4b`
  - [phase4b_handover_artifact_manifest.json](results/phase4/phase4b_handover_artifact_manifest.json): `16a52d62611d4d600fa234e1ce70f8e986948fb753e51c1db3a75fb42759057b`
  - [phase4b_h4_primary_safety_efficacy.json](results/phase4/phase4b_h4_primary_safety_efficacy.json): `32b11692c62842abb6710641494d1abb504dcbf75327e4571589e4cd8b970154`
- **Phase 5 (`3695ddc5a6940d16d88e994a1aeb2ed4cb3595ae`, `248.961 s`, `0.513473 GB` VRAM):**
  - [phase5_sensitivity_viz_audit.json](audits/phase5_sensitivity_viz_audit.json): `163bd582a2eb413bd3a6cdf9947053f24c5d6464a615cdefd77f024facf078e9`
  - [phase5_handover_artifact_manifest.json](results/phase5/phase5_handover_artifact_manifest.json): `b1a85bf389e321c15e30cac771885beb95c0e6daa0edda90750e826075419684`
  - [results_summary.json](results/phase5/results_summary.json): `16d051f8fe6cbd6db1f3ae02bd7bc9a38d3988a5ccd0f07a1bfc924b59fd7e9a`

---

## 12. Post-R8 Clean-Tree Production Cascade (`507e48b` -> `8927995` -> `4c796f3` -> `REMED_R8_PROD_SHA`)

- **Phase 4B (`4c796f3ce74e19aba67683e6e122ad1030cefca9`, `0.638268 GB` VRAM, `phase4b_pass: true`):**
  - [phase4b_h4_mpc_audit.json](audits/phase4b_h4_mpc_audit.json): `78cc66b27051f149c3ffa0c2c9f94f43e75099983870a9609d1346e8832785c8`
  - [phase4b_handover_artifact_manifest.json](results/phase4/phase4b_handover_artifact_manifest.json): `8a9b8732e02726a4e81038cc65b6ecd9bd1e67c1236f524770a737ea0dbcf0df`
  - [phase4b_h4_primary_safety_efficacy.json](results/phase4/phase4b_h4_primary_safety_efficacy.json): `0bf6ef1eb0eb8ec4123886d285d422463515ff5c023fd37306271234cd992daf`
- **Phase 5 (`4c796f3ce74e19aba67683e6e122ad1030cefca9`, `0.513473 GB` VRAM, `n_boot = 2000`, `phase5_pass: true`):**
  - [phase5_sensitivity_viz_audit.json](audits/phase5_sensitivity_viz_audit.json): `eb75e7a8cc9411ab10a397f45c666698046474fbf3aec9959c84c9610a919669`
  - [phase5_handover_artifact_manifest.json](results/phase5/phase5_handover_artifact_manifest.json): `a694aa956db37963311be05ba379f7e2759c2dc8bf182f7770099b3aaaaccf9d`
  - [phase5_global_sensitivity.json](results/phase5/phase5_global_sensitivity.json): `8bbe8eb81058e6e95afb34ebe5b56aa4669e8b4791e6bc9f544ace61f884e635`
  - [results_summary.json](results/phase5/results_summary.json): `9e52e4591760c7e78c387808fb3b8d5907e567cfdf015676516e9bbf36acf9e0`
