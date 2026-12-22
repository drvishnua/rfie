# Reproducibility Crosswalk (Non-Clinical Repository Mapping)

Maps plain clinical names used in the *Radiotherapy and Oncology* submission package (`manuscript/green_journal_l2/`) to immutable repository identifiers, verified upstream provenance, and verification scripts.

| Clinical manuscript label | Repository identifier | Anatomy & cohort scope |
| --- | --- | --- |
| Head and neck (standard organs) | `1A_HNSCC_Pure` | OpenKBP synthetic IMRT (`n = 31` primary complete-contour feasible; `n = 167` 3-OAR sensitivity) |
| Head and neck (dysphagia-constrained, expl.) | `1B_HNSCC_Hybrid` | OpenKBP (`n = 31`) + Christianen swallowing logistic model |
| NSCLC radiotherapy alone | `2A_NSCLC_Belderbos_RT` | MSKCC PortPy.AI clinical CT (`n = 96` aligned, feasible) |
| NSCLC concurrent chemoradiotherapy (expl.) | `2B_NSCLC_Huang_CRT` | MSKCC PortPy.AI clinical CT (`n = 91` feasible subset of same `96` plans) |
| Localized prostate | `3_PROSTATE` | MSKCC PortPy.AI clinical CT (`n = 115` aligned, feasible) |
| Glioblastoma (safety-primary, expl.) | `4_GBM` | Three-tier synthetic DVH benchmark (`N = 3` archetypes; not cluster-testable) |

## Data Access, Upstream Provenance & Licensing

| Dataset / Registry | Verified Source / Identifier | Upstream Provenance | Licence & Redistribution Terms |
| --- | --- | --- | --- |
| **MSKCC PortPy.AI Lung & Prostate IMRT** | `PortPy-Project/PortPy_Dataset` (commit `336b356c4b3066ece5136ccd099c80f270b4f8c4`) | Institutional MSKCC clinical plans released directly by PortPy.AI (**NOT** derived from TCIA) | Aggregate dataset licence: `CC-BY-NC-4.0` (never redistributed; stays in git-ignored `data/raw/portpy_selected/`). Distinct from PortPy software code licence: Apache-2.0 + Commons Clause (non-commercial). |
| **OpenKBP HNSCC Synthetic-Plan Benchmark** | Babier et al., *Med Phys* 2021 (`10.1002/mp.14845`); `https://github.com/ababier/open-kbp` | Challenge synthetic KBP IMRT plans generated from multi-institutional TCIA HNSCC CT scans. Individual per-patient upstream TCIA collection IDs/DOIs were stripped in the anonymized OpenKBP CSV release; users must consult the OpenKBP release and TCIA Data Usage Policy directly. | Governed by OpenKBP challenge repository terms (`CC-BY-4.0` stated at repo level) and upstream collection-specific TCIA data usage policies (no blanket redistribution claim). |
| **PIDE (Particle Irradiation Data Ensemble)** | `PIDE database.csv` (photon-reference rows retained; ion columns discarded) | Published photon-reference clonogenic survival records (`1,219` raw rows; `159` unresolved photon-reference rows excluded from primary likelihoods) | Consult upstream GSI PIDE release terms; not redistributed in git. |
| **STOREDB HRS/IRR** | `database_v2.xlsx` + `study_and_dataset_description_v2.pdf` (`1,017` photon direct-SF rows) | CrossRef DOI-verified publication years (`100%` of retained direct-SF rows; zero Excel-vs-CrossRef discrepancies) | Consult upstream STOREDB terms; not redistributed in git. |
| **Matsui 2019** | `matsui_2019_s1.xlsx` (`1,551` photon direct-SF rows) | NCBI PubMed E-summary verified publication years (`100%` of retained direct-SF rows) | Consult upstream publication supplement terms; not redistributed in git. |
| **CLARIFi** | `CLARIFi.csv` (`285` rows; Zenodo compilation release year `2024`) | Compilation-release-dated **sensitivity subset only** (`0%` individual source-paper dates; excluded from primary chronological split) | Consult upstream Zenodo release terms; not redistributed in git. |

- **Software stack:** Python 3.14, PyTorch CUDA (`float64` physics), SciPy, NumPy, DuckDB/Parquet, Matplotlib.
- **Frozen ledger & audits:** `results/level2/l2_manuscript_ledger.json`, `audits/level2/l2_results_freeze_manifest.json`, `audits/level2/l2_dicom_geometry_validation_audit.json`, `audits/level2/l2_invitro_year_audit.json`, `scripts/l2_independent_math_crosscheck.py`.
