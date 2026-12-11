# OSF Post-Registration Deviation Addendum #001 (`OSF_Deviation_001`)

- **Protocol:** RFIE v3.4.9a
- **Lead Investigator:** Dr. Vishnu Alagarsamy (ORCID `0009-0006-1420-9042`)
- **Co-Investigator:** Dr. Yuvalakshmi Ilango
- **Effective Date:** `2026-12-11`
- **Manifest Reference:** `manifests/openkbp_release_manifest.json`

## 1. Upstream Repository & Cohort Provenance

- **Upstream Repository:** `https://github.com/ababier/open-kbp` (CC-BY-4.0)
- **Pinned Commit SHA:** `ce625e62f3b04203f22bd9d1634f3e8fb0245e46`
- **Ingested Partition:** `provided-data/train-pats/pt_1..pt_200` ONLY (`200` training cases; `validation-pats` and `test-pats` remain unaccessed and uncloned).

## 2. Pre-Registered vs. Observed Eligibility Finding

Under the pre-registered RFIE v3.4.9a non-access boundary, `preregistered_min_eligible_required = 100` was specified prior to downloading or inspecting any raw OpenKBP files. Upon executing Phase 1A deterministic completeness auditing across all 200 training cases (`pt_1..pt_200`) with zero imputation:

- **Complete 4-OAR Cohort (`PTV70`, `Brainstem`, `SpinalCord`, `RightParotid`, `LeftParotid`, `Larynx`):** `78 / 200 (39.0%)` cases eligible (`122` excluded).
- **Root Cause:** `Larynx.csv` is present in only `100 / 200` training cases, and `22` of those `100` cases lack at least one other required OAR (`Brainstem.csv`, `SpinalCord.csv`, `RightParotid.csv`, or `LeftParotid.csv`).
- **Pre-Registered Threshold Status:** `preregistered_gate10_pass = false` (`78 < 100`).

## 3. Deviation Decision

1. **(a) Primary Site 1A Cohort (`N = 78`, 4-OAR Complete-Contour):** Lower effective Gate 10 `effective_min_eligible_required` from `100` to `78` (`preregistered_min_eligible_required = 100` preserved intact in `manifests/openkbp_release_manifest.json`), preserving exact 6-objective dimensionality (`TCP_EoT`, Spinal Cord, Brainstem, Contralateral Parotid, Larynx, `OTT`), strict zero imputation, and the frozen `6 + 1 + 9 = 16` NTCP registry untouched.
2. **(b) Secondary Phase 5 Selection-Bias Sensitivity Cohort (`N = 167`, 3-OAR):** Archive a strictly isolated, non-pooled `N = 167 / 200 (83.5%)` 3-OAR cohort requiring `dose.csv`, `voxel_dimensions.csv`, `PTV70.csv`, `Brainstem.csv`, `SpinalCord.csv`, `RightParotid.csv`, and `LeftParotid.csv` (`Larynx` omitted, zero imputation) in `data/processed/openkbp_hnscc_phase5_3oar_sensitivity_20bin_dvhs.parquet`, to be evaluated alongside geometry-cluster bootstrap diagnostics in Phase 5. Pooling between the primary `N = 78` 4-OAR cohort and the secondary `N = 167` 3-OAR cohort is strictly prohibited.

## 4. Timing, Integrity & Frozen Processed Artifact Hashes

This deviation was enacted strictly during Phase 1A data ingestion prior to any Phase 2 GPU physics evaluations, Phase 3 search runs, or Phase 4 calibration / H4 evaluations.

- **Primary Site 1A Parquet (`N = 78`, 4-OAR):** `data/processed/openkbp_hnscc_20bin_dvhs.parquet`
  - **SHA-256:** `b9aa63c7164f3f568005210255540ccd63e8a35220e35a45186b7f1852f20ae5`
- **Phase 5 Sensitivity Parquet (`N = 167`, 3-OAR):** `data/processed/openkbp_hnscc_phase5_3oar_sensitivity_20bin_dvhs.parquet`
  - **SHA-256:** `1e2491c9d917a4fab8f1136690f98daaff378e56f650f7a2fa82b92a3168cde9`
