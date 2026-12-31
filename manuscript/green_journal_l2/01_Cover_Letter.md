22 December 2026

Editor-in-Chief  
*Radiotherapy and Oncology*  
Elsevier  

Dear Editor,

We are pleased to submit our original modelling manuscript entitled **"Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Multi-Site Radiobiological Modelling Study"** for consideration as a Full Length Original Article in *Radiotherapy and Oncology* (single-anonymised peer review).

Conventional 1.8–2.0 Gy daily fractionation remains the backbone of curative radiotherapy, yet an integrated multi-site evaluation combining incomplete repair, repopulation, reoxygenation, redistribution, calibrated survival uncertainty, organ-at-risk limits, and circulating-blood dose-surrogate constraints alongside blinded weekly adaptation has remained incomplete. Here we evaluate 153,746 exhaustive schedules (including six-versus-five-fractions-per-week DAHANCA comparators) and free-form multi-objective optimisation across four solid tumours, grounded in 2,568 source-paper-dated clonogenic survival records (plus 285 compilation-dated CLARIFi sensitivity records), 211 real clinical treatment plans with patient-planning CT scans including the external body contour from Memorial Sloan Kettering Cancer Center (PortPy.AI; 96 aligned non-small cell lung cancer plans [96 radiotherapy-alone feasible; 91 concurrent-chemoradiotherapy feasible subset] and 115 localised prostate plans), 31 baseline-feasible primary (plus 167 overlapping three-organ sensitivity) OpenKBP head and neck plans pairing de-identified TCIA CT/contours with challenge-generated planning doses, and an exploratory synthetic glioblastoma benchmark.

Three findings may interest readers of *Radiotherapy and Oncology*: (1) 99.9% (975 of 976) of ordered integer 10 Gy/week repeating weekday patterns exceeded modelled head and neck organ limits, driven by quadratic low-α/β penalties in spinal cord and larynx; (2) the preferred survival model varied by validation design (linear-quadratic 95.6% chronologically, universal survival curve 79.8% across 510 canonical paper-level clusters, and linear-quadratic-linear 65.7% across 341 cell-line groups), with wide uncertainty intervals; and (3) simulated adaptive radiotherapy (controller blinded to true underlying tumour radiosensitivity and nominal organ susceptibility) met 3/3 primary anatomy-clustered safety and model-derived composite-benefit criteria across multi-patient CT cohorts (corroborated by exact Sign and permutation tests, plus 4/4 safety and 3/3 composite-benefit secondary simulation-conditional checks) and cut modelled lung EDIC > 4.0 Gy from 20.6% to 12.8% with 0 EDIC breaches, 0 EDIC halts, and 0 baseline-worsening residual breaches across 49,284 weekly decision points (all protective de-escalation fallbacks—9.5% HNSCC, 32.2% dysphagia-HNSCC, 6.8% NSCLC RT-alone, 100.0% vetoed CRT; 0.0% prostate and GBM—were baseline-non-worsening and EDIC-compliant while remaining above the 8.5% nominal composite cap).

We submit under the **hybrid subscription (zero article-processing charge) publishing route** of *Radiotherapy and Oncology* and kindly request no automatic transfer to a paid gold open-access journal without a confirmed 100% fee waiver. Analyses are strictly hypothesis-generating computational simulations reusing fixed baseline normalised DVH shapes (no candidate-specific 3D replanning and no prospective patient treatment), use no identifiable patient data, and follow our post-registration redesign descending from our historical preregistered protocol. Software, analysis code, and audit archive (release v2.2.6; excluding raw/processed third-party datasets): https://doi.org/10.5281/zenodo.25842950 | Parent OSF registration and post-registration Deviation 003 OSF Registration Update (submitted 31 December 2026): https://osf.io/b7nwa/. Public code releases are generated strictly via `git archive` with zero raw third-party datasets, and `manuscript/green_journal_l2/` is the sole canonical submission package. Dataset licensing is strictly separated from software licences: PortPy.AI clinical plans (`CC BY-NC 4.0` aggregate, non-redistributed; PortPy code Apache 2.0 + Commons Clause) derive from de-identified TCIA collections `NSCLC-Radiomics` (`10.7937/K9/TCIA.2015.PF0M9REI`, `CC BY-NC 3.0`) and `Prostate-Anatomical-Edge-Cases` (`10.7937/QSTF-ST65`, `CC BY 4.0`), whose source-level licences and attribution remain binding; OpenKBP repository code is `MIT` (not a dataset redistribution licence) and plan reuse follows the OpenKBP challenge release and TCIA Data Usage Policy. Publication-ready vector PDF (embedded TrueType fonts, zero Type 3 fonts) and 300 dpi PNG review preview figure files are supplied for all nine figures per *Radiotherapy and Oncology* artwork guidelines (with SVG/EPS reproducible via the build scripts). Both authors approve this original submission and declare no competing interests.

Sincerely,

**Dr. Vishnu Alagarsamy, MD** (Corresponding Author)  
Independent Researcher, Chennai, Tamil Nadu, India  
ORCID: https://orcid.org/0009-0006-1420-9042  
Email: drvishnu.a.245@gmail.com  

**Dr. Yuvalakshmi Ilango, MD**  
Independent Researcher, Chennai, Tamil Nadu, India  
ORCID: https://orcid.org/0009-0003-1576-1988  
Email: yuvalakshmi.ilango@gmail.com
