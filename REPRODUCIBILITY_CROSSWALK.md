# Reproducibility Crosswalk (Non-Clinical Repository Mapping)

Maps plain clinical names used in the *Radiotherapy and Oncology* submission package (`manuscript/green_journal_l2/`) to immutable repository identifiers, verified source-level provenance, and verification scripts.

| Clinical manuscript label | Repository identifier | Anatomy & cohort scope |
| --- | --- | --- |
| Head and neck (standard organs) | `1A_HNSCC_Pure` | OpenKBP synthetic IMRT (`n = 31` primary complete-contour feasible; `n = 167` 3-OAR sensitivity) |
| Head and neck (dysphagia-constrained, expl.) | `1B_HNSCC_Hybrid` | OpenKBP (`n = 31`) + Christianen swallowing logistic model |
| NSCLC radiotherapy alone | `2A_NSCLC_Belderbos_RT` | PortPy.AI / TCIA `NSCLC-Radiomics` (`n = 96` aligned, feasible) |
| NSCLC concurrent chemoradiotherapy (expl.) | `2B_NSCLC_Huang_CRT` | PortPy.AI / TCIA `NSCLC-Radiomics` (`n = 91` feasible subset of same `96` plans) |
| Localized prostate | `3_PROSTATE` | PortPy.AI / TCIA `Prostate-Anatomical-Edge-Cases` (`n = 115` aligned, feasible) |
| Glioblastoma (safety-primary, expl.) | `4_GBM` | Three-tier synthetic DVH benchmark (`N = 3` archetypes; not cluster-testable) |

## Data Access, Upstream Provenance & Licensing

| Dataset / Registry | Verified Source / Identifier | Upstream Provenance | Licence & Redistribution Terms |
| --- | --- | --- | --- |
| **PortPy.AI Lung (`NSCLC-Radiomics`)** | `PortPy-Project/PortPy_Dataset @ 336b356c`; TCIA DOI `10.7937/K9/TCIA.2015.PF0M9REI` | De-identified TCIA collection `NSCLC-Radiomics` (Aerts et al., 2014) | Aggregate PortPy dataset `CC BY-NC 4.0` (never redistributed); source-level TCIA licence **`CC BY-NC 3.0`** remains binding. PortPy code: **Apache 2.0 + Commons Clause**. |
| **PortPy.AI Prostate (`Prostate-Anatomical-Edge-Cases`)** | `PortPy-Project/PortPy_Dataset @ 336b356c`; TCIA DOI `10.7937/QSTF-ST65` | De-identified TCIA collection `Prostate-Anatomical-Edge-Cases` (Thompson et al., 2023; Kanwar et al., *Phys Imaging Radiat Oncol* 2023;25:100413, `10.1016/j.phro.2023.100413`) | Aggregate PortPy dataset `CC BY-NC 4.0` (never redistributed); source-level TCIA licence **`CC BY 4.0`** remains binding. PortPy code: **Apache 2.0 + Commons Clause**. |
| **OpenKBP HNSCC Synthetic-Plan Benchmark** | `github.com/ababier/open-kbp`; Babier et al., *Med Phys* 2021;48:5549–5561 (`10.1002/mp.14845`) | 340-patient synthetic KBP dataset (`n = 200` training cases with synthetic doses) generated from anonymized TCIA head-and-neck CT/contours with per-patient upstream TCIA collection IDs stripped in public CSVs | Repository code licence is **`MIT`** (does NOT establish separate dataset redistribution rights). Dataset reuse follows OpenKBP challenge release and TCIA Data Usage Policy (`https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/`); raw files never redistributed. |
| **PIDE** | `PIDE database.csv` (`1,219` raw rows; ion columns discarded) | Published photon-reference clonogenic survival records (`159` unresolved photon-reference rows excluded from primary likelihoods) | Consult upstream GSI PIDE terms; not redistributed. |
| **STOREDB HRS/IRR** | `database_v2.xlsx` (`1,017` retained photon direct-SF rows) | CrossRef DOI (`1,006`) + STOREDB Excel row 4 (`11`) verified publication years (`100%`; zero Excel-vs-CrossRef discrepancies) | Consult upstream STOREDB terms; not redistributed. |
| **Matsui 2019** | `matsui_2019_s1.xlsx` (`1,551` retained photon direct-SF rows) | NCBI PubMed E-summary verified publication years (`100%`) | Consult upstream publication supplement terms; not redistributed. |
| **CLARIFi** | `CLARIFi.csv` (`285` rows; Zenodo release year `2024`) | Compilation-release-dated **sensitivity subset only** (`0%` individual source-paper dates; excluded from primary chronological split) | Consult upstream Zenodo release terms; not redistributed. |

- **Coordinate-alignment caveat (`M-01`):** PortPy HDF5 `CT_MetaData.json` omits DICOM `FrameOfReferenceUID`; verified across two distinct denominators in `audits/level2/l2_dicom_geometry_validation_audit.json`: **`263/263`** cached clinical RTDOSE grids pass non-empty UID, valid units/scaling/orientation/GFOV, and 3D CT-vs-RTDOSE physical bounding-box overlap (`min = 88.6%`, `median = 94.1%`, `0` missing CT metadata; missing CT metadata fails closed), and **`211/211`** (`96` NSCLC + `115` prostate) ingested complete-OAR plans pass `≥ 99%` structure-mask voxel containment (`≤ 1.0%` out-of-grid voxels). Missing CT UID remains documented as a provenance limitation.
- **PMID↔DOI crosswalk (`M-03`):** `manifests/level2/l2_pmid_doi_canonical_crosswalk.json` (`429/471` Matsui PMIDs resolved to DOI; `42` without PubMed-indexed DOIs; `3` cross-registry collisions totaling `51` rows, all in `TRAIN` `2008–2012`; Protocol A `1,960/608` unchanged; Protocol C frozen run predates merging those 3 pairs).
- **Historical v1 `h4_oc_suite.py` note:** v2.0.4 fixes multi-element NumPy `Sequence` truth checks, separates `four_site_bonferroni_fwer_check` from true sequential global-null (`1.58%` / `1.835%`) and mixed-null (`2.145%`) Holm FWER, and documents multi-stratum MaxSafe variance as a conservative plug-in heuristic corroborated by finite stress tests and bounded numerical supremum audits (`src/rfie/level2/l2_h4_oc_audit.py`), whereas the manuscript's primary safety gate is unique-anatomy paired Wilcoxon + Holm step-down.
- **Config module path:** `src/rfie/config/__init__.py`.
- **Artwork deliverable:** Submission bundle ships publication-grade vector `.pdf` (Type 42 TrueType, zero Type 3 fonts) and `300 dpi` `.png` previews for all 9 figures (`.svg`/`.eps` reproducible via build scripts).
- **Frozen ledger & audits:** `results/level2/l2_manuscript_ledger.json`, `audits/level2/l2_results_freeze_manifest.json`, `audits/level2/l2_dicom_geometry_validation_audit.json`, `audits/level2/l2_invitro_year_audit.json`, `scripts/l2_independent_math_crosscheck.py`.
