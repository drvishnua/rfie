# Radiobiological Fractionation Intelligence Engine (RFIE) — v2.2.5

An *in silico* multi-site computational radiobiology framework (software release **v2.2.5**, released 2026-12-23, implementing the Level 2 post-registration redesign documented in `audits/OSF_Deviation_003_Level2_RealCT_AnatomyClustered_Redesign.md` and signed off internally in `audits/level2/l2_investigator_signoff_addendum.json`, descending from historical preregistered protocol **v3.4.9a** at <https://osf.io/b7nwa/>) evaluating non-uniform temporal fractionation (exhaustive within predefined finite schedule families, optimised, and controller-blinded weekly adaptive radiotherapy) across four solid tumours (HNSCC, NSCLC, localised prostate, and a synthetic three-archetype GBM demonstration) and six strictly non-pooled configurations.

> **STRICT NON-CLINICAL RESEARCH-ONLY DISCLAIMER**
> RFIE is a hypothesis-generating computational modelling study. No prospective patient treatment, clinical trial, or identifiable patient data were used. All candidate schedules reuse fixed patient-specific baseline normalised 20-bin OAR DVH shapes without 3D inverse planning or dose recalculation. **Nothing in this repository is validated, approved, or intended for clinical decision-making, treatment planning, or patient care.**

## Key Features (v2.2.5)

- **Cohorts & Data Governance (non-redistributed):**
  - *In vitro* clonogenic survival: `2,568` source-paper-dated direct surviving-fraction records (`1,960` ≤2013 / `608` 2014–2021 chronological split; `510` canonical paper clusters / `513` raw DOIs; `341` cell-line groups) plus `285` compilation-dated CLARIFi sensitivity records.
  - Real clinical CT plans from **PortPy.AI** (`PortPy-Project/PortPy_Dataset @ 336b356c`, aggregate CC BY-NC 4.0; code Apache 2.0 + Commons Clause; derived from TCIA `NSCLC-Radiomics` CC BY-NC 3.0 and `Prostate-Anatomical-Edge-Cases` CC BY 4.0): `96` aligned NSCLC plans (`96` RT-alone feasible; `91` concurrent-CRT feasible subset) and `115` localized prostate plans (`263/263` cached RTDOSE grids verified by 3D CT-vs-RTDOSE bounding-box overlap; `211/211` ingested complete-OAR plans verified at `≥ 99%` ROI voxel containment).
  - **OpenKBP HNSCC** (`340` challenge total: `200` training cases with challenge-generated planning doses over de-identified TCIA CT/contours; `40` validation and `100` test unlabelled): `78` complete 4-OAR cases (`31` baseline-feasible primary; `47` infeasible excluded from primary stratum) plus overlapping `167` 3-OAR sensitivity cohort (`128` baseline-feasible).
  - **GBM:** 3-tier synthetic DVH benchmark (safety-primary, exploratory).
- **Physics & Inference:** Exact per-bin finite-pulse Markov Lea–Catcheside incomplete repair (`O(n)`), 4-state hybrid impulse-ODE tumour kinetics, 24-hour inter-fraction dark-gap-referenced 3-compartment G1/S/G2M cell-cycle ODE, CT-grounded Jin EDIC surrogate guard (with hard non-bypassable `EARLY_STOP`), hierarchical experiment-clustered Bayesian HMC calibration (`LQ`, `LQL`, `USC`, `IndRep`) with Yao (2018) stacking, 2,000-particle Liu–West Student-*t* adaptive MPC, and anatomy-clustered paired Wilcoxon + Holm inference.
- **Raw Datasets Excluded from Git & Public Releases:** Public releases are generated strictly via `git archive` and contain zero raw third-party datasets. Raw OpenKBP, PortPy.AI/TCIA, PIDE, STOREDB, CLARIFi, and Matsui files live strictly in git-ignored `data/raw/` and are never redistributed. Retrieve them from their official upstream repositories/collections listed in `REPRODUCIBILITY_CROSSWALK.md` and `manuscript/green_journal_l2/05_Supplementary_Material_Blinded.md` (Section S9).
- **Canonical Manuscript Package:** `manuscript/green_journal_l2/` is the sole canonical submission bundle; the superseded v1 pilot draft is archived at `archive/v1_superseded_green_journal_draft/`.

## Clean-Room Setup

Verified on **Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.14.3`, PyTorch `2.14.1+cu126`, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, peak VRAM < 4.5 GB)**; `pyproject.toml` declares `requires-python = ">=3.10"` and `torch>=2.2`. `requirements-lock.txt` pins exact non-PyTorch package versions (not cross-platform cryptographic wheel hashes), keeping PyTorch wheel selection explicit so CUDA and CPU installs never overwrite each other:

*CI vs. local frozen-run environment:* GitHub Actions (`.github/workflows/ci.yml`) runs an automated **Ubuntu CPU CI matrix** on Python `3.10` and `3.12` using `.[dev]` (plus `pip check`) on `main`, `master`, `v*-final-closure` branches, and `v*` tags, whereas the canonical frozen Level 2 outputs were produced and verified in the **local Windows 11 / Python `3.14.3` / PyTorch `2.14.1+cu126` / RTX 4060 Laptop GPU** environment pinned in `requirements-lock.txt`.

```bash
python -m venv .venv
# Activate .venv, then:

# Step 1 (CUDA 12.6 GPU — verified environment):
python -m pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126

# Step 1 (CPU-only fallback):
# python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# Step 2 (Both GPU & CPU):
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
```

## Active v2.2.5 Reproducibility Workflow

```bash
# 1. DICOM geometry & bbox audit (requires local data/raw/portpy_selected/)
python -u scripts/l2_rtdose_geometry.py --audit-cache

# 2. Exhaustive screening & multi-objective discovery (153,746 schedules)
python -u scripts/run_l2_phase3_search.py

# 3. Hierarchical Bayesian survival calibration & 3-axis stacking
python -u scripts/run_l2_phase4a_calibration.py

# 4. Blinded weekly adaptive MPC simulation (hard EDIC guard + anatomy-clustered Holm)
python -u scripts/run_l2_phase4b_adaptive_mpc.py

# 5. Global sensitivity, G2/M redistribution, LQL/dose-rate & n=167 audits
python -u scripts/run_l2_phase5_sensitivity.py

# 6. Build frozen ledger, tables, vector PDF + 300-dpi PNG figures, DOCX & verify
python -u scripts/l2_build_manuscript_ledger.py
python -u scripts/l2_build_tables.py
python -u scripts/l2_build_figures_part1.py
python -u scripts/l2_build_figures_part2.py
python -u scripts/l2_export_green_journal_docx.py
python -u scripts/l2_verify_green_journal_bundle.py

# 7. Code hygiene, preregistration parity & tests
python scripts/verify_checkpoint_audit.py
ruff check src tests scripts
mypy src tests scripts
pytest -v tests/test_l2_*.py tests/test_prereg_gates.py
```

## Licence Isolation & Historical Archive

- Core package (`src/rfie/`) is **MIT-licensed** ([`LICENSE`](LICENSE)). Zero GPL-3.0 code from external benchmark harnesses (`anqif/opt_frac @ 2798c60`) is copied, imported, or linked inside `src/rfie/`.
- **Historical Archive:** The superseded Protocol v3.4.9a pilot (prior to the ground-up Level 2 clinical CT and chronological-date upgrade) is preserved read-only at git tag `v1.0-pilot-archive`.
