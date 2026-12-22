# Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Multi-Site Radiobiological Modelling Study

## Structured Abstract

**Background and purpose:** Whether non-uniform temporal radiotherapy (RT) outperforms uniform 2 Gy/day delivery under organ-at-risk (OAR) and lymphocyte-preservation limits remains uncertain. We evaluated exhaustive, free-form, and weekly adaptive schedules across four solid tumours.

**Materials and methods:** We combined 2,568 source-paper-dated clonogenic survival records (plus 285 compilation-dated sensitivity records), 96 aligned real computed tomography (CT) non-small cell lung cancer (NSCLC) plans (96 RT alone; 91 concurrent chemoradiotherapy [CRT] feasible subset), 115 localized prostate plans, synthetic head and neck squamous cell carcinoma (HNSCC) plans (31 primary; 167 sensitivity), and synthetic glioblastoma (GBM). We screened 153,746 schedules, calibrated linear-quadratic (LQ), linear-quadratic-linear (LQL), universal survival curve (USC), and induced-repair models across three axes, and simulated blinded weekly adaptive RT with effective dose to circulating immune cells (EDIC) gating.

**Results:** Among 976 integer 10 Gy/week weekday profiles, 99.9% failed HNSCC OAR limits (cord 55.8%, larynx 40.8%). Model weights reversed: LQ 95.6% chronologically, USC 83.5% paper-clustered, LQL 65.7% cell-line grouped. Modulated winners outperformed uniform RT in HNSCC (24–34 fractions), NSCLC (25–29 fractions), and prostate (14–19 fractions; blood dose −30% to −38%). Primary anatomy-clustered Holm tests passed 3/3 safety and 3/3 efficacy gates (+0.200 HNSCC, +0.251 NSCLC, +0.197 prostate), with NSCLC EDIC >4.0 Gy cut from 20.6% to 13.0% (zero EDIC halts).

**Conclusion:** Tailored non-uniform schedules and immune-gated adaptive RT improve predicted therapeutic ratios, warranting physics quality assurance and early-phase trials.

**Keywords:** Radiotherapy fractionation; Adaptive radiotherapy; Radiobiology; Normal tissue complication probability; Tumour control probability; Lymphopenia; Multi-objective optimization

**Abbreviations:** BED, biologically effective dose; CRT, chemoradiotherapy; CT, computed tomography; DVH, dose-volume histogram; EDIC, effective dose to circulating immune cells; EQD2, equivalent dose in 2 Gy fractions; GBM, glioblastoma; HNSCC, head and neck squamous cell carcinoma; IMRT, intensity-modulated radiotherapy; LKB, Lyman-Kutcher-Burman; LQ, linear-quadratic; LQL, linear-quadratic-linear; NSCLC, non-small cell lung cancer; NTCP, normal tissue complication probability; OAR, organ at risk; OTT, overall treatment time; RT, radiotherapy; TCP, tumour control probability; USC, universal survival curve.

---

## 1. Introduction

Since uniform 1.8–2.0 Gy daily radiotherapy (RT) became standard care across most solid tumours [1,2], its rationale has rested on lower α/β ratios in late-responding normal tissues than rapidly proliferating epithelial tumours, permitting preferential inter-fraction repair [1,3]. Clinicians judge any schedule by tumour control probability (TCP), normal tissue complication probability (NTCP), locoregional control, late organ morbidity, overall survival, and circulating-lymphocyte preservation [3–8].

Biologically effective dose (BED), equivalent dose in 2 Gy fractions (EQD2), surviving fraction, and linear-quadratic (LQ) modelling quantify this balance across the classical five Rs of radiobiology (repair, repopulation, reoxygenation, redistribution, intrinsic radiosensitivity), the emerging sixth R of immune preservation and reactivation [8], and three-dimensional organ-at-risk (OAR) dose-volume tolerance [7,9]. Landmark trials—RTOG 9003 [5], GORTEC 2004-01 [4], DAHANCA [10], and CHHiP [6]—tested hyperfractionation, six-fractions-weekly acceleration, concomitant boosts, and moderate hypofractionation, yet general non-uniform temporal fractionation varying daily dose, dark intervals, overall treatment time (OTT), and active dose rate simultaneously remains largely untested [11,12].

Computational modelling grounded in real clinical CT anatomy and dated survival records can falsify weak regimens before prospective trials. We addressed two clinician-facing questions:

1. **Which non-uniform temporal schedules outperform uniform 2 Gy/day delivery—and why do intuitive repeating-weekday patterns fail—when repopulation, incomplete repair, OAR limits, and lymphocyte exposure apply simultaneously?**
2. **With noisy weekly imaging and hypoxia measurements and the adaptive controller blinded to true underlying tumour radiosensitivity, can adaptive temporal adjustment improve control within normal-tissue and immune safety limits?**

---

## 2. Materials and Methods

### 2.1 Clinical Cohorts, Datasets, and Inclusion Criteria

Six non-pooled configurations spanning four solid tumours were assembled (**Figure 1A**). From 4,220 raw *in vitro* survival records across four public repositories, we retained 3,133 photon-confirmed entries and 2,853 direct surviving-fraction measurements. Of these, **2,568 source-paper-dated records** (512 papers; 100% verified publication year) powered a strict chronological split between ≤ 2013 (1,960 rows; 387 papers) and 2014–2021 (608 rows; 125 papers) with zero study or experiment overlap, while **285 compilation-dated CLARIFI records** (Zenodo release 2024) were held exclusively for compilation-sensitivity audits.

Real patient CT plans came from PortPy.AI (CC BY-NC 4.0 dataset, non-redistributed; Apache 2.0 + Commons Clause code) [13], derived from de-identified TCIA collections NSCLC-Radiomics (CC BY-NC 3.0) [14] and Prostate-Anatomical-Edge-Cases (CC BY 4.0) [15,16]. For non-small cell lung cancer (NSCLC), 201 plans yielded **96 aligned plans** (99 complete, 3 failed alignment; all 96 feasible RT alone; **91 feasible concurrent chemoradiotherapy [CRT] subset**). Localized prostate yielded **115/129 complete, aligned plans** (all feasible). All 263 cached dose grids passed fail-closed DICOM validation (non-empty `FrameOfReferenceUID`, Gy units, positive scaling, orientation-aware transforms, relative offsets; zero failures; Supplementary Table S5). Because PortPy HDF5 CT metadata omits `FrameOfReferenceUID`, alignment was verified in two tiers: **263/263** cached RTDOSE grids passed non-empty UID, header, and 3D CT-vs-RTDOSE bounding-box overlap (min 88.6%, median 94.1%, 0 missing CT metadata), and **211/211** ingested complete-OAR plans (96 NSCLC + 115 prostate) passed ≥ 99% structure-mask containment (≤ 1.0% out-of-grid voxels), retaining missing CT UID as a provenance limitation. All 263 cached grids used identity axial orientation and relative offsets; failure modes were verified on synthetic fixtures. Head and neck squamous cell carcinoma (HNSCC) used 200 synthetic intensity-modulated RT (IMRT) plans from OpenKBP [17] (MIT code licence only; stripped TCIA IDs; challenge/TCIA policies govern reuse): 78 had four complete OARs, giving **31 baseline-feasible primary cases** (47 infeasible; 167 three-OAR sensitivity). Glioblastoma (GBM) used a three-tier synthetic dose-volume histogram (DVH) benchmark (safety-primary, exploratory). No patients were prospectively treated.

### 2.2 Radiobiological Parameters and Organ-at-Risk Ceilings

Site-specific tumour kinetics and all 16 OAR models appear in **Table 1** and Supplementary Table S1 (with untruncated citations and explicit flags distinguishing published confidence intervals from nine provisional coefficient-of-variation assumptions). Prostate used α/β = 1.8 Gy and repopulation lag *T*ₖ = 42 d [6,18–20], versus HNSCC (10.0 Gy, 28 d) [2,21], NSCLC (10.0 Gy, 21 d) [22,23], and GBM (8.0 Gy, 14 d) [24,25]. OAR models combined Lyman-Kutcher-Burman (LKB) incomplete-repair formulations [9,26–30] with logistic models for swallowing dysfunction [31] and concurrent-CRT acute oesophagitis [32]. Dose grids were normalized to median planning target volume dose (with 95% coverage audited across all plans).

### 2.3 Computational Framework and Multi-Axis Survival Calibration

A four-state ordinary differential equation tracked radiosensitive, radioresistant, and hypoxic clonogens with sublethal repair, oxygen enhancement, reoxygenation, and delayed repopulation beyond *T*ₖ. Clinically, this captures transient hypoxia resistance, repair between closely spaced doses, and accelerated regrowth past kick-off. Exact per-bin Markov Lea-Catcheside incomplete-repair weighting applied across all 20 DVH bins for every LKB organ.

Four dose-survival models—LQ, linear-quadratic-linear (LQL), universal survival curve (USC), and induced repair—were fitted with Hamiltonian Monte Carlo Bayesian inference (4 chains, 2,400 posterior draws per independent set; all split-R̂ ≤ 1.0051, minimum effective sample size ≥ 1,476, zero divergences). Bayesian model stacking combines competing formulas by out-of-sample predictive accuracy rather than relying on one equation. Weights were evaluated across three axes: chronological (≤ 2013 vs. 2014–2021; *n* = 2,568 source-paper-dated; 509 canonical paper clusters after PubMed PMID–DOI aliasing), **hierarchical paper-and-experiment connected-component five-fold cross-validation** (513 recorded DOI/ID clusters across 907 experiments in the frozen run; 3 cross-registry PMID–DOI collisions noted below), and five-fold cell-line grouping (341 groups). For downstream clinical simulations, a **provisional heuristic parameter ensemble** shifted α using stacked *in vitro* draws while sampling repopulation, repair, hypoxia, and clonogen burden from literature priors.

### 2.4 Exhaustive Schedule Screening and Multi-Objective Discovery

We screened **153,746 exhaustive schedules** (25,623–25,626/configuration), including 976 ordered integer 10 Gy/week weekday profiles (28 multisets), 9,475 half-Gy profiles, 11,966 variable 6–15 Gy/week profiles, ramps, split breaks, spaced hypofractionation, priming-boost pairs (4–24 h), dose rates (60–1,440 Gy/h), and published benchmarks—explicitly including **true six-fractions-per-week DAHANCA** (66 Gy / 33 fx, 37.0 d Mon–Sat) alongside its **five-fractions-per-week comparator** (66 Gy / 33 fx, 44.0 d Mon–Fri) [10]. Warm-started multi-objective optimization then explored free-form schedules (5–50 fractions, 0.5–8.0 Gy/fraction, dark gaps ≥ 4.0 h, OTT ≤ 56 days, dose rates 60–1,440 Gy/h) optimizing TCP, worst-case NTCP, OTT, and immune exposure simultaneously. Locked candidate roles were OAR-sparing (strictly non-worsening across every organ), max-control, immune-sparing, and cell-cycle co-optimized (requiring simultaneous feasibility across all hard constraints with zero fallback bypass).

### 2.5 Weekly Biologically Adaptive Radiotherapy and Statistics

Blind weekly adaptation simulated 2,000–5,000 paired virtual patients per cohort resampling real CT anatomies. The controller remained blinded to each virtual patient's true radiosensitivity, updating posterior beliefs strictly from noisy weekly volume and hypoxia observations (Student-*t* noise, 10% missingness) and selecting remaining-horizon actions via a top-64 weighted particle look-ahead approximation (quantified against all 2,000 particles; Supplementary Table S2). Correlated multi-organ guards (event correlation 0.25) and hard live CT-grounded immune ceilings (effective dose to circulating immune cells [EDIC] ≤ max[4.0 Gy, baseline EDIC]) constrained every candidate and fallback action; if no continuation action satisfied both schedule and EDIC ceilings, the controller halted immediately rather than delivering a dose-adding violating action.

Primary adaptive inference applied **anatomy-clustered Holm–Bonferroni gates** across the three multi-patient clinical-anatomy cohorts (*N* = 31 HNSCC, 96 NSCLC RT alone, 115 prostate), combining one-sided paired anatomy-level Wilcoxon safety non-inferiority (*H*₀: Δcomp ≥ +0.02), absolute cap (*H*₀: *p*_comp ≥ 0.10), serial veto (> 0.005), and one-sided efficacy (*H*₀: Δ*P*+_indep ≤ 0; Holm α = 0.025 safety, α = 0.05 efficacy) alongside 10,000-replicate cluster-bootstrap 95% CIs. Synthetic GBM (*N* = 3 archetypes) cannot undergo non-parametric cluster testing at α = 0.025 and was evaluated solely under **secondary simulation-conditional virtual-patient operating characteristics** using stratified non-inferiority [33] and one-sided exact binomial lower-tail bounds (*p*₀ = 0.12 composite, 0.015 serial; 10% cap veto). Efficacy used the **independence-based composite score** (*P*+_indep = TCP × ∏[1 − NTCP_o]), audited with Fréchet dependence bounds.

### 2.6 Redistribution, Immune Preservation, and Sensitivity Audits

A 24 h-anchored three-compartment G1/S/G2M model quantified redistribution alongside Brenner's analytical term [34]. Real-CT lymphocyte exposure used Jin's whole-body formula (EDIC = 0.12 × mean lung dose + 0.08 × mean heart dose + *F*_blood × integral total dose volume / 61,800 cm³) [35], derived originally for thoracic RT (≥ 25 fractions); circulating-blood extrapolation to prostate or hypofractionation is therefore explicitly provisional. Immunogenic windows flagged cGAS–STING priming (6–10 Gy) versus Trex1 dampening (> 12 Gy) [36]. Joint eight-tumour plus two-OAR Sobol total-order indices (*S*_Ti) and Morris μ* (Spearman ρ) measured parameter dominance—clinically, how much each biological uncertainty drives outcome swings. LQL-versus-LQ divergence, active dose rate (60–1,440 Gy/h), fixed-dose convex quadratic programming, and OpenKBP three-organ sensitivity (*n* = 167) audited robustness.

---

## 3. Results

### 3.1 Exhaustive Weekday Patterns, Benchmarks, and Binding-OAR Failure Modes

Across **153,746 exhaustive schedules**, 23,076 (15.01%) satisfied every OAR limit (**Figure 2A**, Supplementary Table S3). Within the 976 ordered integer 10 Gy/week weekday profiles, **99.9% (975/976) failed HNSCC tolerance** (spinal cord 55.8%, larynx 40.8%, parotid 3.4%; **Figure 2B**). Both front-loaded (4–2–2–1–1 Gy) and back-loaded (1–1–2–2–4 Gy) templates exceeded larynx tolerance (NTCP 0.335 vs. 0.250), and alternating 4–1–4–1–0 Gy reached 0.593 (**Figure 2C**). By contrast, **true six-fractions-per-week DAHANCA** (33 fx, 66.0 Gy, 37.0 d) achieved TCP 0.652 and *P*+_indep 0.588 versus 0.238 and 0.215 for **five-fractions-per-week DAHANCA** (44.0 d) at identical OAR NTCP (0.209)—cleanly reproducing clinical acceleration benefit.

In NSCLC, 51/976 (5.2%) integer profiles passed RT-alone tolerance (111/976 [11.4%] in the CRT subset), with spinal cord driving 95.6–100% of failures and oesophagus 4.4%. In prostate, 51/976 (5.2%) passed (rectum 99.9% of failures); in synthetic GBM, 431/976 (44.2%) passed (brainstem 100%). Vault benchmarks RTOG 9003 hyperfractionation (68 fx, 81.6 Gy; parotid 0.253 vs. 0.250 ceiling), CHART (36 fx, 54.0 Gy; feasible), CHHiP (20 fx, 60.0 Gy; feasible), HYPO-RT-PC (7 fx, 42.7 Gy; 7/7 in 6–10 Gy), and PACE-B (5 fx, 36.25 Gy; 5/5 in 6–10 Gy) all matched expected clinical trade-offs.

### 3.2 Multi-Axis Calibration and Open-Loop Modulated Schedules

Stacking weights reversed decisively across validation axes (**Figure 3A**, Supplementary Table S2): chronological holdout (*n* = 2,568) favoured LQ (95.6%, 95% CI [14.7%, 100%]), **hierarchical paper-clustered CV (513 papers, 907 experiments)** favoured USC (**83.5%, 95% CI [19.0%, 100%]**; IndRep 9.6%, LQ 6.9%, LQL 0.0%), and cell-line grouping (341 groups) favoured LQL (65.7%, 95% CI [17.4%, 100%]). Wide confidence intervals underscore structural uncertainty across extrapolation regimes.

Site-specific free-form winners achieved 100% patient-level OAR feasibility across every cohort (**Table 1**, Supplementary Figure S1), confirmed internally across 2,400 posterior draws:

- **Head and neck (standard; *n* = 31):** OAR-sparing modulation (24 fx, 58.9 Gy, 30.4 d) lifted TCP from 0.503 to 0.683 while lowering worst NTCP (0.240 → 0.223) and blood ratio (0.79×; 99.3% strict non-worsening, Δ*P*+_indep +0.092). Max-control (34 fx, 67.7 Gy, 22.9 d) reached TCP 0.953 (*P*+_indep 0.831 vs. 0.439; 100% dominance).
- **Head and neck (dysphagia, expl.; *n* = 31):** OAR-sparing (23 fx, 59.3 Gy, 29.7 d) achieved 98.4% strict non-worsening (*P*+_indep 0.582 vs. 0.395); max-control (31 fx, 66.7 Gy, 26.6 d) reached 0.760.
- **NSCLC (real CT; *n* = 96 RT alone, *n* = 91 CRT subset):** CHART (36 fx, 54.0 Gy, 11.7 d) anchored strict OAR-sparing (85.6% non-worsening, EDIC 2.03 vs. 2.22 Gy), whereas max-control (29 fx, 61.1 Gy, 19.5 d) raised expected Δ*P*+_indep +0.103 while holding worst oesophageal NTCP ≤ 0.300 (median 0.022). Concurrent CRT remained constrained near its 0.529 ceiling.
- **Localized prostate (real CT; *n* = 115):** Exploiting α/β = 1.8 Gy, 19-fraction OAR-sparing (61.9 Gy, 42.0 d) achieved 99.9% strict non-worsening and cut blood-pool dose 29.8% (1.25 → 0.88 Gy). Max-control / immune-sparing (14 fx, 57.4 Gy, 29.2 d) jumped *P*+_indep to 0.458, cut blood dose 37.6% (0.78 Gy), and placed two fractions inside 6–10 Gy cGAS–STING priming with zero Trex1-range doses.
- **Glioblastoma (synthetic, expl.):** Accelerated 34-fraction escalation (73.2 Gy, 26.6 d) stayed near TCP 0.0003.

**Table 1.** Cohort radiobiology, benchmarks, and winning versus losing schedules across six non-pooled configurations (*P*+_indep = independence-based composite score; 2,400 internal posterior draws).

{{TABLE:table1_cohort_and_winners}}

### 3.3 Weekly Biologically Adaptive Radiotherapy: Anatomy-Clustered Inference

With the hard non-bypassable EDIC stop enforced, weekly adaptive delivery recorded **zero EDIC halts, zero schedule halts, and zero residual guard breaches** across every cohort (**Table 2**, **Figure 3B–C**). Under **primary anatomy-clustered Holm inference** across the three multi-patient clinical-anatomy cohorts (*N* = 31, 96, 115), adaptive RT confirmed **3/3 safety** (α = 0.025: *p*_adj = 5.8 × 10⁻⁴, 8.2 × 10⁻¹⁴, 2.4 × 10⁻¹⁵) and **3/3 efficacy** (α = 0.05: *p*_adj = 8.3 × 10⁻⁴, 4.2 × 10⁻¹⁶, 2.0 × 10⁻²⁰); secondary simulation-conditional virtual-patient checks met 4/4 safety and 3/3 efficacy criteria:

- **HNSCC (standard; *N* = 31, *V* = 2,619):** Anatomy-clustered median Δ*P*+_indep reached **+0.2003** (95% CI [+0.090, +0.368], *p* = 0.0017; simulation-conditional *V* median +0.1152); composite toxicity fell from 13.13% to 6.76% (Δcomp −0.0633 [−0.0875, −0.0402]; 9.5% de-escalation).
- **NSCLC RT alone (*N* = 96, *V* = 3,095):** Anatomy-clustered median Δ*P*+_indep reached **+0.2514** [+0.165, +0.352] (*p* = 4.20 × 10⁻¹⁶; *V* median +0.0870); toxicity dropped 4.94% → 4.01%. Live EDIC gating rejected **2,220 unsafe escalations**, cutting patients with **EDIC > 4.0 Gy from 20.65% to 12.96%** (**Figure 3C1**).
- **Localized prostate (*N* = 115, *V* = 2,000):** Anatomy-clustered median Δ*P*+_indep reached **+0.1971** [+0.188, +0.215] (*p* = 1.33 × 10⁻²⁰; *V* median +0.1783), toxicity stayed 2.05% → 2.35%, and blood-pool dose fell **43.1%** (1.252 → 0.713 Gy; **Figure 3C2**).
- **Exploratory cohorts:** Dysphagia-constrained HNSCC (*N* = 31, *V* = 5,000) dropped toxicity 20.06% → 8.74% at anatomy-level Δ*P*+_indep **−0.1273** [−0.230, −0.048] (32.2% de-escalation). Concurrent-CRT NSCLC (*N* = 91 subset, *V* = 3,571) triggered 100.0% protective de-escalation (1,674 EDIC rejections; EDIC > 4.0 Gy 14.45% → 7.08%) and remained vetoed above the 10% cap (22.65%). Synthetic GBM (*N* = 3 archetypes; not cluster-testable at α = 0.025) stayed safety-clean under secondary virtual-patient checks (0.00% → 0.35%; *p* = 0.25, exact).

Stratified 256-decision look-ahead audits across all chunks/weeks (30/31 HNSCC, 25/31 dysphagia-HNSCC, 85/96 NSCLC, 110/115 prostate, 3/3 GBM anatomies) achieved **79.3%–99.6% action agreement**, with mean E[TCP] regret ≤ 3.2 × 10⁻⁵ (threshold 0.005) and max regret ≤ 0.0083 (threshold 0.025; 5/5 passed; CRT not evaluated, zero multi-action sets; Supplementary Table S2).

**Table 2.** Weekly biologically adaptive outcomes leading with primary anatomy-clustered Holm gates (3/3 multi-patient cohorts; 10,000-replicate bootstrap 95% CIs) alongside secondary simulation-conditional virtual-patient summaries.

{{TABLE:table2_adaptive_outcomes}}

### 3.4 Cell-Cycle Redistribution, All-10 Global Sensitivity, and Guardrails

Anchored at 24 h (**Figure 4A**), G2/M synchronization yielded modest lifts in rapid tumours (HNSCC +0.009 to +0.010, NSCLC +0.012 to +0.015, GBM +0.010) and a −0.024 penalty in compressed 11-fraction prostate. Across **all 10 joint sensitivity parameters** (**Figure 4B**, Supplementary Table S2; Morris–Sobol ρ = 0.899–0.988), α_S and *N*₀ dominated HNSCC (0.949 / 0.139), NSCLC (0.815 / 0.410), and GBM (0.814 / 0.407), while prostate showed strong α/β sensitivity (0.338). High-dose LQL-versus-LQ divergence (**Figure 4C1**) peaked in prostate (12.93%) versus HNSCC (5.91%/5.71%), NSCLC (1.91%/1.77%), and GBM (0.63%). Flattening-filter-free dose rate (1,440 vs. 60 Gy/h; **Figure 4C2**) added +6.5 percentage points to prostate TCP (0.411 → 0.476). OpenKBP three-organ sensitivity (*n* = 167; Supplementary Figure S5A-1/A-2) improved patient feasibility from 76.6% to 80.8% under OAR-sparing modulation. Zero-import finite-pulse Markov Lea–Catcheside, LKB, and Jin EDIC cross-checks matched core calculations to max |diff| = 3.89 × 10⁻¹⁶ (contiguous-pulse collapse error 0.0) across five real PortPy NSCLC plans and two schedules (uniform standard and 29-fraction non-uniform).

---

## 4. Discussion

Integrating 2,568 paper-dated survival records, 211 verified real clinical CT plans, 153,746 exhaustive schedules, and blinded weekly adaptation confirms that **biological context dictates winning fractionation**—extending RTOG 9003 [5], GORTEC 2004-01 [4], DAHANCA [10], CHHiP [6], and KROG 09-03 [37]. Rapidly repopulating high-α/β tumours favour moderately condensed modulation (and DAHANCA six-versus-five-fractions-weekly cleanly recovered a +0.414 TCP acceleration gain), whereas slow-cycling low-α/β prostate adenocarcinoma (1.8 Gy) strongly rewards spaced hypofractionation cutting blood-pool dose 30–43% inside the 6–10 Gy cGAS–STING priming window [36].

Equally instructive are the **mechanistic negative boundaries** within this mechanistic model. First, **99.9% of integer 10 Gy/week weekday patterns fail HNSCC tolerance** because concentrating dose into fewer large weekday fractions triggers a quadratic β*d*² incomplete-repair penalty inside low-α/β serial spinal cord and larynx—overwhelming modest tumour repopulation savings. Second, **adding dysphagia constraints reversed adaptive HNSCC efficacy** (anatomy-level Δ*P*+_indep −0.1273, 32.2% protective de-escalation) not from biological resistance, but because narrow baseline pharyngeal-constrictor and supraglottic-larynx margins forced repeated 0.80× dose reductions. Third, **concurrent-CRT NSCLC remained vetoed above the 10% cap** (24.1% baseline acute oesophagitis) because late weekly adaptation cannot erase an intrinsically unsafe starting prescription.

Methodological candour is essential. Survival-model stacking flipped dramatically across axes (LQ 95.6% chronologically, USC 83.5% paper-clustered, LQL 65.7% cell-line grouped) with wide CIs; a frozen NCBI PubMed PMID–DOI crosswalk (429/471 Matsui PMIDs resolved; 42 without PubMed-indexed DOIs) revealed exactly 3 cross-registry collisions (51/2,853 rows, all in 2008–2012 training, leaving Protocol A unchanged at 1,960/608 rows, though Protocol C folds predated merging those 3 pairs). Nine OAR uncertainty parameters remain provisional coefficient-of-variation assumptions rather than fitted posteriors, and clinical parameter propagation uses a provisional heuristic ensemble anchored to *in vitro* α. Moreover, Jin's EDIC formula [35] derives from thoracic RT (≥ 25 fractions), so circulating-blood extrapolation to prostate or hypofractionation requires prospective validation. Finally, this remains a **hypothesis-generating *in silico* study**: HNSCC and GBM relied on synthetic plans, prostate showed 12.93% LQL high-dose divergence, and real-world translation demands automated fraction-specific quality assurance, documented ≥ 4–6 h inter-fraction gaps, flattening-filter-free dose-rate control, and serial functional imaging.

---

## 5. Conclusion

From this multi-site radiobiological modelling study, site-tailored non-uniform temporally modulated schedules yield higher predicted therapeutic ratios than uniform 2 Gy/day RT:

- **Head and neck cancer:** Moderately condensed **24–34 fraction schedules (58.9–67.7 Gy over 23–30 days)** lower worst-case organ risk and blood ratio by 21% at 24 fractions (99.3% posterior non-worsening) or maximize predicted control at 34 fractions.
- **Non-concurrent lung cancer (NSCLC):** Accelerated **25–29 fraction schedules (60.0–61.1 Gy over 19–24 days)** lift control on real CT anatomy while maintaining median organ risk near 2.2% and staying below the 30% worst-case oesophageal limit across all 96 patients; strict organ-sparing favours CHART-like 36-fraction delivery (54.0 Gy, 11.7 days).
- **Localized prostate cancer (α/β = 1.8 Gy):** Spaced **14–19 fraction schedules (57.4–61.9 Gy over 29–42 days)** exploit low α/β, cut circulating-blood dose by 30–38%, and place two 6–10 Gy fractions inside the immunogenic priming window without Trex1 suppression.
- **Controller-blinded weekly adaptive RT:** Adaptive adjustment passed 3/3 primary anatomy-clustered safety and efficacy Holm gates (+0.200 HNSCC, +0.251 NSCLC, +0.197 prostate; zero EDIC halts or residual breaches; synthetic GBM *N* = 3 evaluated solely under secondary virtual-patient checks), cutting lung EDIC > 4.0 Gy from 20.6% to 13.0%.

By contrast, 99.9% of integer 10 Gy/week weekday patterns fail HNSCC organ tolerance, dysphagia margins drive protective de-escalation, concurrent lung CRT requires upfront oesophageal sparing, and intrinsic radioresistance limits GBM. Physics quality assurance studies, functional-imaging kinetic calibration, and early-phase adaptive trials are the essential next steps.

---

## Acknowledgements

None.

## Declaration of Generative AI and AI-Assisted Technologies in the Manuscript Preparation Process

*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process:* During the preparation of this work the authors used automated coding and editorial assistance to refactor analysis scripts, format reproducible tables and figures, and polish prose clarity. After using these tools, the authors independently audited all numerical outputs against frozen ledgers, reviewed and edited the content, and take full responsibility for the published article.

---

## Figure Legends

- **Figure 1.** Multi-source inclusion funnel showing 2,568 source-paper-dated survival records plus 285 compilation-dated CLARIFI records, 96 aligned real NSCLC CT plans (91 CRT-feasible subset), 115 real prostate plans, and synthetic benchmarks (**A**), paired with the unified radiobiological framework (**B**).
- **Figure 2.** Feasibility rates across 153,746 exhaustive schedules (**A**), binding OAR failure breakdown (**B**), and head-to-head comparison including true DAHANCA 6 versus 5 fractions/week (**C**).
- **Figure 3.** Three-axis survival-model stacking with internal posterior-draw confirmation (**A**), anatomy-clustered weekly adaptive median Δ*P*+_indep with 95% cluster-bootstrap CIs (**B**), and unit-separated immune-preservation panels for NSCLC EDIC > 4.0 Gy (**C1**) and prostate blood-pool dose (**C2**).
- **Figure 4.** Twenty-four-hour-anchored G2/M redistribution lift (**A**), all 10 joint Sobol total-order sensitivity indices (*S*_Ti) with Morris ρ (**B**), and unit-separated high-dose LQL-versus-LQ (**C1**) and active dose-rate (**C2**) guardrails.

---

## References

[1] Thames HD, Hendry JH. Fractionation in Radiotherapy. London: Taylor & Francis; 1987.
[2] Withers HR. Biologic basis for altered fractionation schemes. Cancer 1985;55(9 Suppl):2086-95.
[3] Fowler JF. 21 years of biologically effective dose. Br J Radiol 2010;83:554-68.
[4] Tao Y, Auperin A, Blanchard P, et al. GORTEC 2004-01 randomized phase III trial. Radiother Oncol 2020;150:18-25. https://doi.org/10.1016/j.radonc.2020.05.021
[5] Beitler JJ, Zhang Q, Fu KK, et al. Final results of RTOG 9003. Int J Radiat Oncol Biol Phys 2014;89:13-20.
[6] Dearnaley D, Syndikus I, Mossop H, et al. 5-year outcomes of the CHHiP trial. Lancet Oncol 2016;17:1047-60.
[7] Marks LB, Yorke ED, Jackson A, et al. Use of normal tissue complication probability models in the clinic. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S10-9.
[8] Boustani J, Grapin M, Laurent PA, Apetoh L, Mirjolet C. The 6th R of radiobiology: reactivation of anti-tumor immune response. Cancers 2019;11:860.
[9] Burman C, Kutcher GJ, Emami B, Goitein M. Fitting of normal tissue tolerance data to an analytic function. Int J Radiat Oncol Biol Phys 1991;21:123-35.
[10] Overgaard J, Hansen HS, Specht L, et al. Five compared with six fractions per week of conventional radiotherapy of squamous-cell carcinoma of head and neck (DAHANCA 6&7). Lancet 2003;362:933-40.
[11] Fu A, Ungun B, Xing L, Boyd S. A convex optimization approach to radiation therapy fractionation. SIAM J Optim 2019;29:1495-518.
[12] Saberian F, Ghate A, Kim M. Optimal fractionation in radiotherapy with multiple normal tissues. Math Med Biol 2016;33:211-52.
[13] PortPy-Project. PortPy: Open-source toolkit for radiation therapy planning research [dataset]. Memorial Sloan Kettering Cancer Center; https://github.com/PortPy-Project/PortPy. (Dataset licence: CC-BY-NC-4.0; software code licence: Apache 2.0 + Commons Clause.)
[14] Aerts HJWL, Wee L, Rios Velazquez E, et al. Data from NSCLC-Radiomics [dataset]. The Cancer Imaging Archive; 2014. https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI
[15] Thompson RF, et al. Prostate-Anatomical-Edge-Cases [dataset]. The Cancer Imaging Archive; 2023. https://doi.org/10.7937/QSTF-ST65
[16] Kanwar A, et al. Prostate-Anatomical-Edge-Cases companion report. Phys Imaging Radiat Oncol 2023;25:100413. https://doi.org/10.1016/j.phro.2023.100413
[17] Babier A, Zhang B, Mahmood R, et al. OpenKBP: The open-access knowledge-based planning grand challenge and dataset [dataset]. Med Phys 2021;48:5549-61. https://doi.org/10.1002/mp.14845
[18] Vogelius IR, Bentzen SM. Diminishing returns from dose escalation in prostate cancer: meta-analysis of α/β ratio. Int J Radiat Oncol Biol Phys 2018;100:899-908.
[19] Brenner DJ, Hall EJ. Fractionation and protraction for radiotherapy of prostate carcinoma. Int J Radiat Oncol Biol Phys 1999;43:1095-101.
[20] Miralbell R, Roberts SA, Zubizarreta E, Hendry JH. Dose-fractionation sensitivity of prostate cancer deduced from radiotherapy outcomes. Int J Radiat Oncol Biol Phys 2012;82:e17-24.
[21] Withers HR, Taylor JM, Maciejewski B. The hazard of accelerated tumor clonogen repopulation during radiotherapy. Acta Oncol 1988;27:131-46.
[22] Fowler JF, Chappell R. Non-small cell lung tumors repopulate rapidly during radiation therapy. Int J Radiat Oncol Biol Phys 2000;46:516-7.
[23] Mehta M, Scrimger R, Mackie R, Paliwal B, Chappell R, Fowler J. A new approach to dose escalation in non-small-cell lung cancer. Int J Radiat Oncol Biol Phys 2001;49:23-33.
[24] Qi XS, Schultz CJ, Li XA. An estimation of radiobiologic parameters from clinical outcomes for radiation treatment planning of brain tumor. Int J Radiat Oncol Biol Phys 2006;64:1570-80.
[25] Stupp R, Mason WP, van den Bent MJ, et al. Radiotherapy plus concomitant and adjuvant temozolomide for glioblastoma. N Engl J Med 2005;352:987-96.
[26] Belderbos J, Heemsbergen W, Hoogeman M, Pengel K, Rossi M, Lebesque J. Acute esophageal toxicity in NSCLC after high dose conformal radiotherapy. Radiother Oncol 2005;75:157-64. https://doi.org/10.1016/j.radonc.2005.03.021
[27] Dijkema T, Raaijmakers CP, Ten Haken RK, et al. Parotid gland function after radiotherapy: Michigan and Utrecht experience. Int J Radiat Oncol Biol Phys 2010;78:449-53. https://doi.org/10.1016/j.ijrobp.2009.07.1708
[28] Rancati T, Schwarz M, Allen AM, et al. Radiation dose-volume effects in the larynx and pharynx. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S64-9.
[29] Seppenwoolde Y, Lebesque JV, de Jaeger K, et al. Comparing different NTCP models that predict radiation pneumonitis. Int J Radiat Oncol Biol Phys 2003;55:724-35.
[30] Michalski JM, Gay H, Jackson A, Tucker SL, Deasy JO. Radiation dose-volume effects in radiation-induced rectal injury. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S123-9.
[31] Christianen ME, Schilstra C, Beetz I, et al. Predictive modelling for swallowing dysfunction after primary (chemo)radiation. Radiother Oncol 2012;105:107-14. https://doi.org/10.1016/j.radonc.2011.08.009
[32] Huang EX, Bradley JD, El Naqa I, et al. Modeling radiation-induced acute esophagitis for lung cancer. Int J Radiat Oncol Biol Phys 2012;82:1674-9. https://doi.org/10.1016/j.ijrobp.2011.02.052
[33] Tango T. Equivalence test and confidence interval for the difference in proportions for the paired-sample design. Stat Med 1998;17:891-908.
[34] Brenner DJ, Hlatky LR, Hahnfeldt PJ, Hall EJ, Sachs RK. Extension of the linear-quadratic model to include redistribution and reoxygenation. Int J Radiat Oncol Biol Phys 1995;32:379-90. https://doi.org/10.1016/0360-3016(95)00544-9
[35] Jin JY, Hu C, Xiao Y, et al. Higher radiation dose to the immune cells correlates with worse outcomes in stage III NSCLC (RTOG 0617). Cancers 2021;13:6193. https://doi.org/10.3390/cancers13246193
[36] Vanpouille-Box C, Alard A, Aryankalayil MJ, et al. DNA exonuclease Trex1 regulates radiotherapy-induced tumour immunogenicity. Nat Commun 2017;8:15618. https://doi.org/10.1038/ncomms15618
[37] Kim YH, Ahn SJ, Moon SH, et al. Phase II study of dose-escalated IMRT in stage III NSCLC (KROG 09-03). Int J Radiat Oncol Biol Phys 2023;115:873-85. https://doi.org/10.1016/j.ijrobp.2022.10.014
