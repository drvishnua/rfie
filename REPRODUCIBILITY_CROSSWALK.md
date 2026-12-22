# Reproducibility Crosswalk (Non-Clinical Repository Mapping)

Maps plain clinical names used in the *Radiotherapy and Oncology* submission package (`manuscript/green_journal_l2/`) to immutable repository identifiers, datasets, and verification scripts.

| Clinical manuscript label | Repository identifier | Anatomy & licence terms |
| --- | --- | --- |
| Head and neck (standard organs) | `1A_HNSCC_Pure` | OpenKBP synthetic IMRT (`n = 31` primary; challenge repository & upstream TCIA collection terms) |
| Head and neck (dysphagia-constrained, expl.) | `1B_HNSCC_Hybrid` | OpenKBP (`n = 31`) + Christianen swallowing logistic model |
| NSCLC radiotherapy alone | `2A_NSCLC_Belderbos_RT` | MSKCC PortPy.AI clinical CT (`n = 96`; `CC-BY-NC-4.0`, non-redistributed) |
| NSCLC concurrent chemoradiotherapy (expl.) | `2B_NSCLC_Huang_CRT` | MSKCC PortPy.AI clinical CT (`n = 91` feasible subset of same `96` plans; `CC-BY-NC-4.0`) |
| Localized prostate | `3_PROSTATE` | MSKCC PortPy.AI clinical CT (`n = 115`; `CC-BY-NC-4.0`, non-redistributed) |
| Glioblastoma (safety-primary, expl.) | `4_GBM` | Three-tier synthetic DVH benchmark |

- **Software stack:** Python 3.14, PyTorch CUDA (`float64` physics), SciPy, NumPy, DuckDB/Parquet, Matplotlib.
- **Frozen ledger & audits:** `results/level2/l2_manuscript_ledger.json`, `audits/level2/l2_results_freeze_manifest.json`, `audits/level2/l2_dicom_geometry_validation_audit.json`, `scripts/l2_independent_math_crosscheck.py`.
- **PortPy licence separation:** PortPy.AI clinical dataset is `CC-BY-NC-4.0` (never redistributed); PortPy software code is Apache 2.0 + Commons Clause (non-commercial).
