# Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Multi-Site Radiobiological Modelling Study

## Structured Abstract

**Background and purpose:** Whether non-uniform temporal radiotherapy (RT) outperforms uniform 2 Gy/day delivery under organ-at-risk (OAR) and blood-dose limits remains uncertain. We modelled exhaustive, optimised, and blinded weekly adaptive schedules *in silico*; no patients were treated.

**Materials and methods:** We combined 2,568 paper-dated survival records (plus 285 compilation-dated), 96 aligned computed tomography (CT) non-small cell lung cancer (NSCLC) plans (91 chemoradiotherapy [CRT] subset), 115 prostate plans, OpenKBP head and neck squamous cell carcinoma (HNSCC) CT/contours with challenge-generated doses (31 primary; 167 sensitivity), and synthetic glioblastoma (GBM). Using fixed dose-volume histogram (DVH) shapes, we screened 153,746 schedules, calibrated linear-quadratic (LQ), linear-quadratic-linear (LQL), universal survival curve (USC), and induced-repair models across three axes, and simulated blinded adaptive RT with effective dose to circulating immune cells (EDIC) guarding.

**Results:** Among 976 integer 10 Gy/week profiles, 99.9% exceeded HNSCC OAR limits (cord 55.8%, larynx 40.8%). Preferred models varied by design (LQ 95.6% chronological, USC 83.5% paper-clustered, LQL 65.7% cell-line). Optimised schedules raised modelled scores in HNSCC (24–34 fractions), NSCLC (25–29), and prostate (14–19; blood dose −30% to −38%). Adaptive RT met 3/3 anatomy-clustered safety and composite-benefit criteria (+0.200 HNSCC, +0.251 NSCLC, +0.197 prostate), cutting modelled NSCLC EDIC >4.0 Gy from 20.6% to 13.0%.

**Conclusion:** Modelled non-uniform and EDIC-constrained adaptive RT yielded higher predicted composite scores; 3D replanning, quality assurance, and feasibility trials are required.

**Keywords:** Radiotherapy fractionation; Adaptive radiotherapy; Radiobiology; Normal tissue complication probability; Tumour control probability; Lymphopenia; Multi-objective optimisation

**Abbreviations:** BED, biologically effective dose; CRT, chemoradiotherapy; CT, computed tomography; DVH, dose-volume histogram; EDIC, effective dose to circulating immune cells; EQD2, equivalent dose in 2 Gy fractions; GBM, glioblastoma; HNSCC, head and neck squamous cell carcinoma; IMRT, intensity-modulated radiotherapy; LKB, Lyman-Kutcher-Burman; LQ, linear-quadratic; LQL, linear-quadratic-linear; NSCLC, non-small cell lung cancer; NTCP, normal tissue complication probability; OAR, organ at risk; OTT, overall treatment time; RT, radiotherapy; TCP, tumour control probability; USC, universal survival curve.

---

## 1. Introduction

Since uniform 1.8–2.0 Gy daily radiotherapy (RT) became standard care across most solid tumours [1,2], its rationale has rested on lower α/β ratios in late-responding normal tissues than rapidly proliferating epithelial tumours, permitting preferential inter-fraction repair [1,3]. Clinicians judge schedules by tumour control probability (TCP), normal tissue complication probability (NTCP), locoregional control, late organ morbidity, overall survival, and circulating-lymphocyte preservation [3–8].

Biologically effective dose (BED), equivalent dose in 2 Gy fractions (EQD2), surviving fraction, and linear-quadratic (LQ) modelling quantify this balance across the five Rs (repair, repopulation, reoxygenation, redistribution, radiosensitivity), the sixth R of immune preservation [8], and 3D OAR tolerance [7,9]. Landmark trials—RTOG 9003 [5], GORTEC 2004-01 [4], DAHANCA 6&7 [10], and CHHiP [6]—tested altered fractionation, while optimisation studies examined convex/dynamic programming [11,12], single-patient prostate *P*+/gEUD optimisation (Pizarro and Hernández [13]), and HNSCC sequential mixed-integer programming (Fu et al. [14]). However, integrating multi-site real CT anatomies, finite-pulse incomplete repair, calibrated survival uncertainty, blood-dose-surrogate limits, and blinded weekly adaptive control in one framework remains unexamined.

We addressed two clinician-facing questions *in silico* (no patients treated):

1. **Which non-uniform schedules outperform uniform 2 Gy/day delivery—and why do repeating weekday patterns fail—under repopulation, incomplete repair, OAR, and blood-dose limits?**
2. **With noisy weekly imaging and hypoxia data and a controller blinded to true radiosensitivity, can adaptation improve modelled composite scores safely?**

---

## 2. Materials and Methods

### 2.1 Clinical Cohorts, Datasets, and Mutually Exclusive Attrition

Six non-pooled configurations spanning four tumours were assembled (**Figure 1A**; mutually exclusive attrition in Supplementary Table S5). From 4,220 *in vitro* records, we retained 3,133 photon-confirmed and 2,853 direct surviving-fraction entries: **2,568 source-paper-dated** (512 papers; 1,960 ≤ 2013 vs. 608 2014–2021, zero study/experiment overlap) and **285 compilation-dated CLARIFi** sensitivity records (Zenodo 2024).

Real patient-planning CT plans (including external body contour) came from PortPy.AI (CC BY-NC 4.0 aggregate, non-redistributed; Apache 2.0 + Commons Clause code) [15], derived from de-identified TCIA NSCLC-Radiomics (CC BY-NC 3.0) [16] and Prostate-Anatomical-Edge-Cases (CC BY 4.0) [17,18]. NSCLC yielded 99 complete of 201 screened (102 missing OARs) and **96 aligned** (3 failed alignment; 96 RT-alone feasible; **91 CRT-feasible subset**, 5 infeasible). Prostate yielded **115/129 complete, aligned** (14 missing OARs). Because HDF5 CT metadata omits `FrameOfReferenceUID`, alignment used two tiers: **263/263** cached RTDOSE grids passed UID, Gy units, scaling, axial orientation, relative offsets, and 3D CT-vs-RTDOSE bbox overlap (min 88.6%, median 94.1%, 0 missing CT metadata; failure modes verified on synthetic fixtures), and **211/211** ingested plans (96 NSCLC + 115 prostate) passed ≥ 99% ROI containment (≤ 1.0% out-of-grid), retaining missing CT UID as a limitation.

HNSCC used OpenKBP [19] (MIT code licence; stripped TCIA IDs; challenge/TCIA policies govern reuse), pairing **de-identified TCIA CT/contours with challenge-generated planning doses** (340 total: 200 training with doses; 40 validation/100 test unlabelled). Of 200 training cases, 122 missed ≥ 1 of 4 OARs (89 larynx only; 33 core OAR), leaving 78 four-OAR-complete plans: **31 baseline-feasible primary** (47 infeasible excluded). An overlapping 167-case three-OAR sensitivity cohort added the 89 larynx-only exclusions (128 feasible; never pooled). GBM used three synthetic DVH tiers (exploratory).

### 2.2 Radiobiological Parameters and Organ-at-Risk Ceilings

Site kinetics and all 16 OAR models appear in **Table 1** and Supplementary Table S1 (flagging published CIs versus nine provisional CV assumptions). Prostate used α/β = 1.8 Gy, *T*ₖ = 42 d [6,20–22]; HNSCC 10.0 Gy, 28 d [2,23]; NSCLC 10.0 Gy, 21 d [24,25]; GBM 8.0 Gy, 14 d [26,27]. Models combined LKB incomplete-repair [9,28–32] with swallowing [33] and CRT-oesophagitis [34] logistics. Grids were normalised to median PTV dose.

**Fixed baseline DVH-shape assumption:** All schedules reuse fixed baseline normalised 20-bin OAR DVH shapes (*s*_bins, *v*_bins) under temporal/dose rescaling. **No candidate-specific 3D inverse planning, fluence re-optimisation, or dose recalculation was performed;** schedules are computational profiles, not deliverable plans.

### 2.3 Computational Framework and Multi-Axis Survival Calibration

Full equations, priors, and pseudocode appear in Supplementary Section S2. A four-state ODE tracked sensitive, resistant, and hypoxic clonogens plus doomed cells with repair, reoxygenation, and delayed repopulation after the onset of accelerated repopulation (*T*ₖ). Because *N*₀ = clip(ρ_clon *V*₀, 10⁶, 10⁹) and Poisson TCP = exp(−*N*_surv) compress high counts toward zero, near-zero baseline NSCLC/prostate TCPs are prior-dependent ranking quantities, not clinical cure rates.

Four models (LQ, LQL, USC, induced repair) were fitted to direct surviving-fraction data via Hamiltonian Monte Carlo (4 chains, 2,400 draws/set; split-R̂ ≤ 1.0051, ESS ≥ 1,476, zero divergences). Bayesian stacking weighted models across three axes: chronological (*n* = 2,568; 509 canonical clusters), **paper-and-experiment five-fold CV** (513 DOI/ID clusters, 907 experiments), and five-fold cell-line grouping (341 groups). Downstream simulations used a **provisional heuristic ensemble** shifting α via *in vitro* draws alongside literature kinetic priors.

### 2.4 Exhaustive Screening and Multi-Objective Optimisation

We screened **153,746 exhaustive schedules** (25,623–25,626/configuration), including 976 ordered integer 10 Gy/week profiles (28 multisets), 9,475 half-Gy profiles, 11,966 variable 6–15 Gy/week profiles, ramps, split breaks, spaced hypofractionation, priming-boost pairs (4–24 h), active dose rates (60–1,440 Gy/h), and published benchmarks—explicitly including **six-fractions-per-week DAHANCA** (66 Gy / 33 fx, 37.0 d Mon–Sat) versus **five-fractions-per-week DAHANCA** (66 Gy / 33 fx, 44.0 d Mon–Fri) [10]. Warm-started multi-objective optimisation explored free-form schedules (5–50 fractions, 0.5–8.0 Gy/fraction, dark gaps ≥ 4.0 h, OTT ≤ 56 d, active dose rates 60–1,440 Gy/h) balancing TCP, worst-case NTCP, OTT, and circulating-blood exposure surrogates. Locked roles were OAR-sparing (strictly non-worsening across every organ), max-control, immune-sparing, and cell-cycle co-optimised (zero fallback bypass).

### 2.5 Weekly Adaptive Radiotherapy and Statistical Inference

Blind weekly adaptation simulated 2,000–5,000 paired virtual patients per cohort, updating beliefs strictly from noisy weekly volume and hypoxia data (Student-*t*, ν = 4, 10% missingness; blinded to true radiosensitivity/*N*₀) with top-64 particle look-ahead (audited vs. 2,000; Supplementary Table S2). Correlated guards (ρ = 0.25) and a hard **EDIC-constrained dose-surrogate guard** (≤ max[4.0 Gy, baseline EDIC]; not immune monitoring) constrained all actions, halting (`EARLY_STOP`) if no non-escalating feasible action existed.

Primary **anatomy-clustered Holm–Bonferroni tests** (*N* = 31, 96, 115) combined one-sided paired Wilcoxon safety non-inferiority (Δcomp ≥ +0.02, 10% cap, +0.005 serial veto) and composite-benefit gain (Δ*P*+_indep ≤ 0; Holm α = 0.025/0.05; 10,000-replicate bootstrap CIs). These test paired **modelled outputs**, not clinical outcomes. Synthetic GBM (*N* = 3; not cluster-testable) used secondary virtual-patient Tango (1998) [35] and exact binomial bounds. Composite benefit used *P*+_indep = TCP × ∏(1 − NTCP_o).

### 2.6 Redistribution, EDIC Surrogate, and Sensitivity Audits

A **24-hour inter-fraction dark-gap-referenced** G1/S/G2M model quantified redistribution alongside Brenner's term [36]. Blood-dose surrogates used Jin's formula (EDIC = 0.12·MLD + 0.08·MHD + *F*_blood·ITDV/61,800 cm³) [37] (thoracic ≥ 25 fx derivation; prostate/hypofractionation provisional). Windows flagged cGAS–STING (6–10 Gy) vs. Trex1 (> 12 Gy) [38]. Joint 8-tumour + 2-OAR Sobol (*S*_Ti) and Morris μ* (ρ) measured dominance. LQL divergence, **modelled active-dose-rate sensitivity** (60–1,440 Gy/h = 1–24 Gy/min average beam-on, distinct from pulse dose/frequency/FLASH; not empirically calibrated), convex QP, and OpenKBP *n* = 167 audited robustness.

---

## 3. Results

### 3.1 Exhaustive Weekday Patterns, Benchmarks, and Modelled Failure Modes

Across **153,746 exhaustive schedules**, 23,076 (15.01%) met every modelled OAR limit (**Figure 2A**, Supplementary Table S3). Within 976 ordered integer 10 Gy/week profiles, **99.9% (975/976) exceeded HNSCC limits** (spinal cord 55.8%, larynx 40.8%, parotid 3.4%; **Figure 2B**). Front-loaded (4–2–2–1–1 Gy) and back-loaded (1–1–2–2–4 Gy) templates exceeded larynx tolerance (NTCP 0.335 vs. 0.250), and alternating 4–1–4–1–0 Gy reached 0.593 (**Figure 2C**). **Six-fractions-per-week DAHANCA** (33 fx, 66.0 Gy, 37.0 d) achieved modelled TCP 0.652 and *P*+_indep 0.588 versus 0.238 and 0.215 for **five-fractions-per-week DAHANCA** (44.0 d) at identical NTCP (0.209)—**reproducing the direction of the clinical acceleration effect in this model benchmark**. In the DAHANCA 6&7 trial, 6 versus 5 fractions/week improved 5-year locoregional control (**70% vs. 60%**, median OTT **39 vs. 46 days**) alongside **higher transient acute mucosal morbidity**; the modelled 0.414 TCP shift is not quantitatively comparable to that clinical endpoint and is not external clinical TCP validation.

In NSCLC, 51/976 (5.2%) integer profiles passed RT-alone limits (111/976 [11.4%] in the CRT subset; cord 95.6–100% of failures). In prostate, 51/976 (5.2%) passed (rectum 99.9%); in synthetic GBM, 431/976 (44.2%) passed (brainstem 100%). Benchmarks RTOG 9003 hyperfractionation (68 fx, 81.6 Gy; parotid 0.253 vs. 0.250), CHART (36 fx, 54.0 Gy; feasible), CHHiP (20 fx, 60.0 Gy; feasible), HYPO-RT-PC (7 fx, 42.7 Gy; 7/7 in 6–10 Gy), and PACE-B (5 fx, 36.25 Gy; 5/5 in 6–10 Gy) aligned directionally with clinical trade-offs. *Clinical takeaway:* simple uneven integer weekday clustering overwhelmingly breaches serial spinal-cord and larynx tolerance in HNSCC.

### 3.2 Multi-Axis Calibration and Optimised Open-Loop Schedules

**Point estimates differed across validation designs, with wide uncertainty intervals** (**Figure 3A**, Supplementary Table S2): chronological holdout (*n* = 2,568) favoured LQ (95.6%, 95% CI [14.7%, 100%]), **hierarchical paper-clustered CV (513 papers, 907 experiments)** favoured USC (**83.5%, 95% CI [19.0%, 100%]**; IndRep 9.6%, LQ 6.9%, LQL 0.0%), and cell-line grouping (341 groups) favoured LQL (65.7%, 95% CI [17.4%, 100%]).

Across every cohort, **all evaluated anatomy-specific rescaled-DVH scenarios met the modelled OAR limits** (**Table 1**, Supplementary Figure S1), confirmed internally across 2,400 posterior draws:

- **HNSCC (standard, baseline-feasible primary; *n* = 31):** OAR-sparing (24 fx, 58.9 Gy, 30.4 d) lifted TCP from 0.503 to 0.683 while lowering worst NTCP (0.240 → 0.223) and blood ratio (0.79×; 99.3% strict non-worsening, Δ*P*+_indep +0.092). Max-control (34 fx, 67.7 Gy, 22.9 d) reached TCP 0.953 (*P*+_indep 0.831 vs. 0.439; 100% dominance).
- **HNSCC (dysphagia, expl.; *n* = 31):** OAR-sparing (23 fx, 59.3 Gy, 29.7 d) reached 98.4% strict non-worsening (*P*+_indep 0.582 vs. 0.395); max-control (31 fx, 66.7 Gy, 26.6 d) reached 0.760.
- **NSCLC (real CT; *n* = 96 RT alone, *n* = 91 CRT subset):** CHART (36 fx, 54.0 Gy, 11.7 d) anchored strict OAR-sparing (85.6% non-worsening, EDIC 2.03 vs. 2.22 Gy), whereas max-control (29 fx, 61.1 Gy, 19.5 d) raised expected Δ*P*+_indep +0.103 with worst oesophageal NTCP ≤ 0.300 (median 0.022). Concurrent CRT stayed constrained near 0.529.
- **Localised prostate (real CT; *n* = 115):** At α/β = 1.8 Gy, 19-fraction OAR-sparing (61.9 Gy, 42.0 d) achieved 99.9% strict non-worsening and cut estimated blood-pool dose 29.8% (1.25 → 0.88 Gy). Max-control / immune-sparing (14 fx, 57.4 Gy, 29.2 d) raised *P*+_indep to 0.458, cut blood dose 37.6% (0.78 Gy), and placed two fractions in 6–10 Gy without Trex1-range doses.
- **GBM (synthetic, expl.):** Accelerated 34-fraction escalation (73.2 Gy, 26.6 d) stayed near TCP 0.0003.

*Clinical takeaway:* under fixed rescaled DVHs, optimal schedule shapes diverge sharply by α/β and repopulation lag—favouring moderately condensed modulation in HNSCC/NSCLC and spaced hypofractionation in prostate.

**Table 1.** Cohort radiobiology, benchmarks, and optimised versus losing schedules across six non-pooled configurations (*P*+_indep = independence-based composite score; 2,400 internal posterior draws; fixed baseline DVH-shape rescaling).

{{TABLE:table1_cohort_and_winners}}

### 3.3 Weekly Adaptive Radiotherapy: Anatomy-Clustered Model Outcomes

With the hard non-bypassable EDIC stop enforced, weekly adaptive simulations recorded **zero EDIC halts, zero schedule halts, and zero residual guard breaches** across every cohort (**Table 2**, **Figure 3B–C**). Under **primary anatomy-clustered Holm tests** (*N* = 31, 96, 115), modelled outputs met **3/3 safety** (α = 0.025: *p*_adj = 5.8 × 10⁻⁴, 8.2 × 10⁻¹⁴, 2.4 × 10⁻¹⁵) and **3/3 composite-benefit** criteria (α = 0.05: *p*_adj = 8.3 × 10⁻⁴, 4.2 × 10⁻¹⁶, 2.0 × 10⁻²⁰); secondary simulation-conditional checks met 4/4 safety and 3/3 composite-benefit criteria:

- **HNSCC (standard; *N* = 31, *V* = 2,619):** Anatomy-clustered median Δ*P*+_indep reached **+0.2003** (95% CI [+0.090, +0.368], *p* = 0.0017; *V* median +0.1152); modelled composite toxicity fell 13.13% → 6.76% (Δcomp −0.0633 [−0.0875, −0.0402]; 9.5% de-escalation).
- **NSCLC RT alone (*N* = 96, *V* = 3,095):** Anatomy-clustered median Δ*P*+_indep reached **+0.2514** [+0.165, +0.352] (*p* = 4.20 × 10⁻¹⁶; *V* median +0.0870); toxicity dropped 4.94% → 4.01%. EDIC-constrained guarding rejected **2,220 unsafe escalations**, cutting modelled **EDIC > 4.0 Gy from 20.65% to 12.96%** (**Figure 3C1**).
- **Localised prostate (*N* = 115, *V* = 2,000):** Anatomy-clustered median Δ*P*+_indep reached **+0.1971** [+0.188, +0.215] (*p* = 1.33 × 10⁻²⁰; *V* median +0.1783), toxicity stayed 2.05% → 2.35%, and estimated blood-pool dose fell **43.1%** (1.252 → 0.713 Gy; **Figure 3C2**).
- **Exploratory cohorts:** Dysphagia-constrained HNSCC (*N* = 31, *V* = 5,000) lowered toxicity 20.06% → 8.74% at Δ*P*+_indep **−0.1273** [−0.230, −0.048] (32.2% de-escalation). Concurrent-CRT NSCLC (*N* = 91 subset, *V* = 3,571) triggered 100.0% protective de-escalation (1,674 EDIC rejections; EDIC > 4.0 Gy 14.45% → 7.08%), remaining vetoed above the 10% cap (22.65%). Synthetic GBM (*N* = 3; not cluster-testable at α = 0.025) stayed 0.00% → 0.35% (*p* = 0.25, exact).

Stratified 256-decision look-ahead audits achieved **79.3%–99.6% action agreement**, mean *E*[TCP] regret ≤ 3.2 × 10⁻⁵ (threshold 0.005), and max regret ≤ 0.0083 (threshold 0.025; 5/5 passed; CRT zero multi-action sets; Supplementary Table S2). *Clinical takeaway:* simulated adaptation primarily rescued baseline-constrained anatomies through de-escalation, whereas tight dysphagia or CRT margins capped predicted benefit.

**Table 2.** Weekly adaptive simulation outcomes leading with primary anatomy-clustered Holm tests (3/3 multi-patient cohorts; 10,000-replicate bootstrap 95% CIs) alongside secondary simulation-conditional virtual-patient summaries.

{{TABLE:table2_adaptive_outcomes}}

### 3.4 Cell-Cycle Redistribution, All-10 Global Sensitivity, and Guardrails

Using the **24-hour inter-fraction dark-gap reference** (**Figure 4A**), G2/M synchronisation yielded modest modelled lifts in rapid tumours (HNSCC +0.009 to +0.010, NSCLC +0.012 to +0.015, GBM +0.010) and −0.024 in compressed 11-fraction prostate. Across **all 10 joint sensitivity parameters** (**Figure 4B**, Supplementary Table S2; Morris–Sobol ρ = 0.899–0.988), α_S and *N*₀ dominated HNSCC (0.949 / 0.139), NSCLC (0.815 / 0.410), and GBM (0.814 / 0.407), while prostate showed strong α/β sensitivity (0.338). High-dose LQL-versus-LQ divergence (**Figure 4C1**) peaked in prostate (12.93%) versus HNSCC (5.91%/5.71%), NSCLC (1.91%/1.77%), and GBM (0.63%). **Modelled active-dose-rate sensitivity** (1,440 vs. 60 Gy/h; **Figure 4C2**) shifted prostate TCP by +6.5 percentage points (0.411 → 0.476). OpenKBP three-organ sensitivity (*n* = 167; 128 baseline-feasible; Supplementary Figure S5A-1/A-2) raised feasibility from 76.6% to 80.8%. Zero-import finite-pulse repair, LKB, and Jin EDIC cross-checks matched core calculations to max |diff| = 3.89 × 10⁻¹⁶ (contiguous-pulse collapse error 0.0). *Clinical takeaway:* intrinsic radiosensitivity and clonogen burden dominate outcome variance, while prostate exhibits heightened high-dose LQL and active-dose-rate sensitivity.

---

## 4. Discussion

Integrating 2,568 paper-dated survival records, 211 real CT plans, 153,746 schedules, and blinded adaptation shows how **biological context shapes modelled fractionation**—complementing RTOG 9003 [5], GORTEC 2004-01 [4], DAHANCA 6&7 [10], CHHiP [6], and KROG 09-03 [39], and extending Pizarro and Hernández [13] and Fu et al. [14] (Supplementary Table S6). High-α/β tumours favoured condensed modulation, whereas prostate (α/β = 1.8 Gy) favoured spaced hypofractionation cutting estimated blood dose 30–43% within 6–10 Gy [38].

Three **modelled failure modes** stood out: (1) **99.9% of integer 10 Gy/week profiles exceeded HNSCC limits** from quadratic β*d*² penalties in cord/larynx; (2) **dysphagia margins reversed HNSCC adaptive gains** (Δ*P*+_indep −0.1273, 32.2% de-escalation); and (3) **CRT NSCLC stayed vetoed above 10%** (24.1% baseline oesophagitis), showing adaptation cannot fix unsafe starting prescriptions.

**What this study establishes and does not:** It establishes reproducible *in silico* comparisons under explicit priors and hard dose-surrogate guards—**not** deliverable 3D plans, clinical TCP/NTCP calibration, lymphocyte preservation, or efficacy (no patients treated).

**Key limitations:** **(1) Fixed DVHs:** no candidate-specific 3D replanning, fluence optimisation, or dose recalculation. **(2) Selection/synthetic plans:** primary HNSCC reflects 31 baseline-feasible cases (47 excluded) from OpenKBP challenge-generated doses; GBM is synthetic. **(3) Model/parameter uncertainty:** preferred models varied with wide CIs; our PubMed crosswalk (429/471 Matsui PMIDs; 42 unindexed) found 3 cross-registry collisions (51/2,853 rows, all in 2008–2012 training; Protocol A unchanged at 1,960/608, Protocol C predated merging those 3 pairs); nine OAR CVs are provisional, α uses a heuristic bridge, and dose-rate shifts are purely modelled. **(4) Surrogate extrapolation:** Jin's EDIC [37] is thoracic (≥ 25 fx). **(5) High-dose divergence:** prostate LQL vs. LQ reached 12.93%.

Translation requires six steps: independent replication → 3D replanning/QA → clinical outcome validation → imaging/hypoxia kinetic calibration → blood/lymphocyte biomarkers → ethics-approved feasibility trial.

---

## 5. Conclusion

Within this hypothesis-generating multi-site radiobiological modelling framework (fixed baseline DVH shapes; no patients treated):

- **HNSCC (*n* = 31 baseline-feasible primary):** Condensed **24–34 fraction profiles (58.9–67.7 Gy, 23–30 d)** lowered modelled organ risk and blood ratio by 21% at 24 fractions (99.3% non-worsening) or maximised modelled control at 34 fractions.
- **NSCLC RT alone (*n* = 96 real CT):** Accelerated **25–29 fraction profiles (60.0–61.1 Gy, 19–24 d)** increased predicted control (median oesophagitis ~2.2%, worst ≤ 30%); strict sparing favoured CHART-like 36-fraction delivery (54.0 Gy, 11.7 d).
- **Localised prostate (*n* = 115 real CT, α/β = 1.8 Gy):** Spaced **14–19 fraction profiles (57.4–61.9 Gy, 29–42 d)** reduced estimated blood-pool dose by 30–38% with two fractions inside 6–10 Gy.
- **Blinded weekly adaptive RT:** Simulations met 3/3 primary anatomy-clustered safety and composite-benefit criteria (+0.200 HNSCC, +0.251 NSCLC, +0.197 prostate; zero EDIC halts/breaches) and cut modelled NSCLC EDIC > 4.0 Gy from 20.6% to 13.0%.

By contrast, 99.9% of integer 10 Gy/week profiles exceeded HNSCC limits, dysphagia margins forced de-escalation, and concurrent lung CRT requires upfront oesophageal sparing. Independent 3D replanning, physics quality assurance, biomarker validation, and early-phase feasibility trials remain essential before any clinical consideration.

---

## Acknowledgements

None.

## Declaration of Generative AI and AI-Assisted Technologies in the Manuscript Preparation Process

*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process:* During the preparation of this work the authors used automated coding and editorial assistance to refactor analysis scripts, format reproducible tables and figures, and polish prose clarity. After using these tools, the authors independently audited all numerical outputs against frozen ledgers, reviewed and edited the content, and take full responsibility for the published article.

---

## Figure Legends

- **Figure 1.** Mutually exclusive cohort attrition funnel (**A**; NSCLC 201→96 [91 CRT feasible], prostate 129→115, OpenKBP 340→200→78→31 primary plus overlapping 167 3-OAR sensitivity, and 2,568 paper-dated + 285 CLARIFi survival records) and unified modelling workflow (**B**).
- **Figure 2.** Feasibility rates across 153,746 exhaustive schedules (**A**), binding OAR failure breakdown (**B**), and head-to-head comparison including DAHANCA 6 versus 5 fractions/week (**C**).
- **Figure 3.** Three-axis survival-model stacking with internal posterior-draw confirmation (**A**), anatomy-clustered weekly adaptive median Δ*P*+_indep with 95% cluster-bootstrap CIs (**B**), and unit-separated dose-surrogate panels for NSCLC EDIC > 4.0 Gy (**C1**) and prostate blood-pool dose (**C2**).
- **Figure 4.** G2/M redistribution lift using the 24-hour inter-fraction dark-gap reference (**A**), all 10 joint Sobol total-order sensitivity indices (*S*_Ti) with Morris ρ (**B**), and unit-separated high-dose LQL-versus-LQ (**C1**) and modelled active-dose-rate sensitivity (**C2**) guardrails.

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
[13] Pizarro F, Hernández A. Optimization of radiotherapy fractionation schedules based on radiobiological functions. Br J Radiol 2017;90:20170400. https://doi.org/10.1259/bjr.20170400
[14] Fu A, Gouw ZAR, Jeong J, Deasy JO. Optimal radiotherapy dose scheduling with variable fraction sizes and breaks via sequential mixed-integer convex programming. Phys Imaging Radiat Oncol 2026;39:101003. https://doi.org/10.1016/j.phro.2026.101003
[15] PortPy-Project. PortPy: Open-source toolkit for radiation therapy planning research [dataset]. Memorial Sloan Kettering Cancer Center; https://github.com/PortPy-Project/PortPy. (Dataset licence: CC-BY-NC-4.0; software code licence: Apache 2.0 + Commons Clause.)
[16] Aerts HJWL, Wee L, Rios Velazquez E, et al. Data from NSCLC-Radiomics [dataset]. The Cancer Imaging Archive; 2014. https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI
[17] Thompson RF, et al. Prostate-Anatomical-Edge-Cases [dataset]. The Cancer Imaging Archive; 2023. https://doi.org/10.7937/QSTF-ST65
[18] Kanwar A, et al. Prostate-Anatomical-Edge-Cases companion report. Phys Imaging Radiat Oncol 2023;25:100413. https://doi.org/10.1016/j.phro.2023.100413
[19] Babier A, Zhang B, Mahmood R, et al. OpenKBP: The open-access knowledge-based planning grand challenge and dataset [dataset]. Med Phys 2021;48:5549-61. https://doi.org/10.1002/mp.14845
[20] Vogelius IR, Bentzen SM. Diminishing returns from dose escalation in prostate cancer: meta-analysis of α/β ratio. Int J Radiat Oncol Biol Phys 2018;100:899-908.
[21] Brenner DJ, Hall EJ. Fractionation and protraction for radiotherapy of prostate carcinoma. Int J Radiat Oncol Biol Phys 1999;43:1095-101.
[22] Miralbell R, Roberts SA, Zubizarreta E, Hendry JH. Dose-fractionation sensitivity of prostate cancer deduced from radiotherapy outcomes. Int J Radiat Oncol Biol Phys 2012;82:e17-24.
[23] Withers HR, Taylor JM, Maciejewski B. The hazard of accelerated tumor clonogen repopulation during radiotherapy. Acta Oncol 1988;27:131-46.
[24] Fowler JF, Chappell R. Non-small cell lung tumors repopulate rapidly during radiation therapy. Int J Radiat Oncol Biol Phys 2000;46:516-7.
[25] Mehta M, Scrimger R, Mackie R, Paliwal B, Chappell R, Fowler J. A new approach to dose escalation in non-small-cell lung cancer. Int J Radiat Oncol Biol Phys 2001;49:23-33.
[26] Qi XS, Schultz CJ, Li XA. An estimation of radiobiologic parameters from clinical outcomes for radiation treatment planning of brain tumor. Int J Radiat Oncol Biol Phys 2006;64:1570-80.
[27] Stupp R, Mason WP, van den Bent MJ, et al. Radiotherapy plus concomitant and adjuvant temozolomide for glioblastoma. N Engl J Med 2005;352:987-96.
[28] Belderbos J, Heemsbergen W, Hoogeman M, Pengel K, Rossi M, Lebesque J. Acute esophageal toxicity in NSCLC after high dose conformal radiotherapy. Radiother Oncol 2005;75:157-64. https://doi.org/10.1016/j.radonc.2005.03.021
[29] Dijkema T, Raaijmakers CP, Ten Haken RK, et al. Parotid gland function after radiotherapy: Michigan and Utrecht experience. Int J Radiat Oncol Biol Phys 2010;78:449-53. https://doi.org/10.1016/j.ijrobp.2009.07.1708
[30] Rancati T, Schwarz M, Allen AM, et al. Radiation dose-volume effects in the larynx and pharynx. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S64-9.
[31] Seppenwoolde Y, Lebesque JV, de Jaeger K, et al. Comparing different NTCP models that predict radiation pneumonitis. Int J Radiat Oncol Biol Phys 2003;55:724-35.
[32] Michalski JM, Gay H, Jackson A, Tucker SL, Deasy JO. Radiation dose-volume effects in radiation-induced rectal injury. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S123-9.
[33] Christianen ME, Schilstra C, Beetz I, et al. Predictive modelling for swallowing dysfunction after primary (chemo)radiation. Radiother Oncol 2012;105:107-14. https://doi.org/10.1016/j.radonc.2011.08.009
[34] Huang EX, Bradley JD, El Naqa I, et al. Modeling radiation-induced acute esophagitis for lung cancer. Int J Radiat Oncol Biol Phys 2012;82:1674-9. https://doi.org/10.1016/j.ijrobp.2011.02.052
[35] Tango T. Equivalence test and confidence interval for the difference in proportions for the paired-sample design. Stat Med 1998;17:891-908.
[36] Brenner DJ, Hlatky LR, Hahnfeldt PJ, Hall EJ, Sachs RK. Extension of the linear-quadratic model to include redistribution and reoxygenation. Int J Radiat Oncol Biol Phys 1995;32:379-90. https://doi.org/10.1016/0360-3016(95)00544-9
[37] Jin JY, Hu C, Xiao Y, et al. Higher radiation dose to the immune cells correlates with worse outcomes in stage III NSCLC (RTOG 0617). Cancers 2021;13:6193. https://doi.org/10.3390/cancers13246193
[38] Vanpouille-Box C, Alard A, Aryankalayil MJ, et al. DNA exonuclease Trex1 regulates radiotherapy-induced tumour immunogenicity. Nat Commun 2017;8:15618. https://doi.org/10.1038/ncomms15618
[39] Kim YH, Ahn SJ, Moon SH, et al. Phase II study of dose-escalated IMRT in stage III NSCLC (KROG 09-03). Int J Radiat Oncol Biol Phys 2023;115:873-85. https://doi.org/10.1016/j.ijrobp.2022.10.014
