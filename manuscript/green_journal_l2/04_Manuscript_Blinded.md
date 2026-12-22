# Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Multi-Site Radiobiological Modelling Study

## Structured Abstract

**Background and purpose:** Whether non-uniform temporal radiotherapy (RT) outperforms uniform 2 Gy/day delivery under organ-at-risk (OAR) and blood-dose limits remains uncertain. We modelled schedules (exhaustive within predefined families, optimised, and controller-blinded adaptive) *in silico*; no patients were treated.

**Materials and methods:** We combined 2,568 paper-dated survival records (plus 285 compilation-dated), 96 aligned computed tomography (CT) non-small cell lung cancer (NSCLC) plans (91 chemoradiotherapy [CRT] subset), 115 prostate plans, OpenKBP head and neck squamous cell carcinoma (HNSCC) CT/contours with challenge-generated doses (31 primary; 167 sensitivity), and synthetic glioblastoma (GBM). Using fixed dose-volume histogram (DVH) shapes, we screened 153,746 schedules, calibrated linear-quadratic (LQ), linear-quadratic-linear (LQL), universal survival curve (USC), and induced-repair models across three axes, and simulated blinded adaptive RT with effective dose to circulating immune cells (EDIC) guarding.

**Results:** Among 976 integer 10 Gy/week profiles, 99.9% exceeded HNSCC OAR limits (cord 55.8%, larynx 40.8%). Preferred models varied by design (LQ 95.6% chronological, USC 79.8% paper-clustered, LQL 65.7% cell-line). Optimised schedules raised modelled scores in HNSCC (24–34 fractions), NSCLC (25–29), and prostate (14–19; blood dose −30% to −38%). Adaptive RT met 3/3 anatomy-clustered nominal-parameter model-based safety and composite-benefit criteria (+0.201 HNSCC, +0.247 NSCLC, +0.200 prostate; post-hoc adverse random-effect exceedances 1.3%–11.5%), cutting modelled NSCLC EDIC >4.0 Gy from 20.6% to 12.8%.

**Conclusion:** Modelled non-uniform and EDIC-constrained adaptive RT yielded higher predicted composite scores; 3D replanning, quality assurance, and feasibility trials are required.

**Keywords:** Radiotherapy fractionation; Adaptive radiotherapy; Radiobiology; Normal tissue complication probability; Tumour control probability; Lymphopenia; Multi-objective optimisation

**Abbreviations:** BED, biologically effective dose; CRT, chemoradiotherapy; CT, computed tomography; DVH, dose-volume histogram; EDIC, effective dose to circulating immune cells; EQD2, equivalent dose in 2 Gy fractions; GBM, glioblastoma; HNSCC, head and neck squamous cell carcinoma; IMRT, intensity-modulated radiotherapy; ITDV, integral total dose volume; LKB, Lyman-Kutcher-Burman; LQ, linear-quadratic; LQL, linear-quadratic-linear; MBD, mean body dose; NSCLC, non-small cell lung cancer; NTCP, normal tissue complication probability; OAR, organ at risk; OTT, overall treatment time; *P*+_indep, independence-based composite therapeutic score; RT, radiotherapy; *S*_Ti, Sobol total-order sensitivity index; TCP, tumour control probability; USC, universal survival curve.

---

## 1. Introduction

Since uniform 1.8–2.0 Gy daily radiotherapy (RT) became standard care across most solid tumours [1,2], its rationale has rested on lower α/β ratios in late-responding normal tissues than rapidly proliferating epithelial tumours, permitting preferential inter-fraction repair [1,3]. Clinicians judge schedules by tumour control probability (TCP), normal tissue complication probability (NTCP), locoregional control, late organ morbidity, overall survival, and circulating-lymphocyte preservation [3–8].

Biologically effective dose (BED), equivalent dose in 2 Gy fractions (EQD2), surviving fraction, and linear-quadratic (LQ) modelling quantify this balance across the five Rs (repair, repopulation, reoxygenation, redistribution, radiosensitivity), the proposed/emerging sixth R of immune preservation [8] (note: immune preservation was not measured here), and 3D OAR tolerance [7,9]. Landmark trials—RTOG 9003 [5], GORTEC 2004-01 [4], DAHANCA 6&7 [10], and CHHiP [6]—tested altered fractionation. Prior optimisation studies examined convex/dynamic programming [11,12], single-patient prostate *P*+/gEUD optimisation (Pizarro and Hernández [13]), primer-shot early-break fractionation in NSCLC (Gouw et al. [14]), sequential mixed-integer programming in HNSCC kinetics (Fu et al. [15]), and self-supervised model predictive control for IMRT plan optimisation (Yang et al. [16]). However, integrating multi-site real CT anatomies, finite-pulse incomplete repair, calibrated survival uncertainty, blood-dose-surrogate limits, and weekly temporal adaptation (controller-blinded to latent tumour radiosensitivity and baseline clonogen burden) in one framework remains unexamined.

We addressed two clinician-facing questions *in silico* (no patients treated):

1. **Which non-uniform schedules outperform uniform 2 Gy/day delivery—and why do repeating weekday patterns fail—under repopulation, incomplete repair, OAR, and blood-dose limits?**
2. **With noisy synthetic weekly imaging and hypoxia data and a controller blinded to true radiosensitivity, can adaptation improve modelled composite scores safely?**

---

## 2. Materials and Methods

### 2.1 Clinical Cohorts, Datasets, and Mutually Exclusive Attrition

Six non-pooled configurations spanning four tumours were assembled (**Figure 1A**; mutually exclusive attrition in Supplementary Table S5). From 4,220 *in vitro* records, we retained 3,133 photon-confirmed and 2,853 direct surviving-fraction entries: **2,568 source-paper-dated** (512 papers; 1,960 ≤ 2013 vs. 608 2014–2021, zero study/experiment overlap) and **285 compilation-dated CLARIFi** sensitivity records (Zenodo 2024).

Real patient-planning CT plans (including external body contour) came from PortPy.AI (CC BY-NC 4.0 aggregate, non-redistributed; Apache 2.0 + Commons Clause code) [17], derived from de-identified TCIA NSCLC-Radiomics (CC BY-NC 3.0) [18] and Prostate-Anatomical-Edge-Cases (CC BY 4.0) [19,20]. NSCLC yielded 99 complete of 201 screened (102 missing OARs) and **96 aligned** (3 failed alignment; 96 RT-alone feasible; **91 CRT-feasible subset**, 5 infeasible). Prostate yielded **115/129 complete, aligned** (14 missing OARs). Because HDF5 CT metadata omits `FrameOfReferenceUID`, alignment used two tiers: **263/263** cached RTDOSE grids passed UID, Gy units, scaling, axial orientation, relative offsets, and 3D CT-vs-RTDOSE bbox overlap (min 88.6%, median 94.1%, 0 missing CT metadata; failure modes verified on synthetic fixtures), and **211/211** ingested plans (96 NSCLC + 115 prostate) passed ≥ 99% ROI containment (≤ 1.0% out-of-grid), retaining missing CT UID as a limitation.

HNSCC used OpenKBP [21] (MIT code licence; stripped TCIA IDs; challenge/TCIA policies govern reuse), pairing **de-identified TCIA CT/contours with challenge-generated planning doses** (340 total: 200 training with doses; 40 validation/100 test unlabelled). Our preregistered eligibility target (*N* ≥ 100 complete 4-OAR plans) failed because 122/200 training cases missed ≥ 1 OAR (89 larynx only; 33 core OAR), leaving 78 four-OAR-complete plans; a formal preregistration amendment lowered the threshold to *N* = 78 (Supplementary Section S1). Primary paired evaluation was further restricted to **31 baseline-feasible cases** (47 baseline-infeasible excluded; primary findings do not claim to rescue those 47 anatomies). An overlapping 167-case three-OAR sensitivity cohort added the 89 larynx-only exclusions (128 feasible; never pooled). GBM used a synthetic three-archetype demonstration (exploratory).

### 2.2 Radiobiological Parameters and Organ-at-Risk Ceilings

Site kinetics and all 16 OAR models appear in **Table 1** and Supplementary Table S1 (flagging published CIs versus nine provisional CV assumptions). Prostate used α/β = 1.8 Gy, *T*ₖ = 42 d [6,22–24]; HNSCC 10.0 Gy, 28 d [2,25]; NSCLC 10.0 Gy, 21 d [26,27]; GBM 8.0 Gy, 14 d [28,29]. Models combined LKB incomplete-repair [9,30–34] with swallowing [35] and CRT-oesophagitis [36] logistics. Grids were normalised to median PTV dose.

**Fixed baseline DVH-shape assumption:** All schedules reuse fixed baseline normalised 20-bin OAR DVH shapes (*s*_bins, *v*_bins) under temporal/dose rescaling. **No candidate-specific 3D inverse planning, fluence re-optimisation, or dose recalculation was performed;** schedules are computational profiles, not deliverable plans.

### 2.3 Computational Framework and Multi-Axis Survival Calibration

Full equations, priors, and pseudocode appear in Supplementary Section S2. A four-state ODE tracked sensitive, resistant, and hypoxic clonogens plus doomed cells with repair, reoxygenation, and delayed repopulation after the onset of accelerated repopulation (*T*ₖ). Because *N*₀ = clip(ρ_clon *V*₀, 10⁶, 10⁹) and Poisson TCP = exp(−*N*_surv) compress high counts toward zero, near-zero baseline NSCLC/prostate TCPs are prior-dependent ranking quantities, not clinical cure rates.

Four models—LQ, LQL, USC, and a phenomenological low-dose hyper-radiosensitivity/induced-radioresistance (HRS/IRR; IndRep) model distinct from mechanistic Lea–Catcheside repair—were fitted to direct surviving-fraction data via Hamiltonian Monte Carlo (4 chains, 2,400 draws/set; split-R̂ ≤ 1.0051, ESS ≥ 1,476, zero divergences). Bayesian stacking weighted models on the merged PubMed PMID–DOI crosswalk: chronological (*n* = 2,568; 509 canonical clusters), **paper-and-experiment five-fold CV** (509 source-paper clusters + 1 CLARIFi compilation cluster = **510 canonical clusters** / 513 raw DOIs across 2,853 rows; 907 experiments), and cell-line grouping (341 groups). Downstream simulations used a **provisional heuristic ensemble** shifting α via *in vitro* draws alongside literature priors.

### 2.4 Exhaustive Screening and Multi-Objective Optimisation

We screened **153,746 schedules** (exhaustive within predefined finite schedule families; 25,623–25,626/configuration), including 976 ordered integer 10 Gy/week profiles (28 multisets), 9,475 half-Gy profiles, 11,966 variable 6–15 Gy/week profiles, ramps, split breaks, spaced hypofractionation, priming-boost pairs (4–24 h), active dose rates (60–1,440 Gy/h), and published benchmarks—explicitly including **six-fractions-per-week DAHANCA** (66 Gy / 33 fx, 37.0 d Mon–Sat) versus **five-fractions-per-week DAHANCA** (66 Gy / 33 fx, 44.0 d Mon–Fri) [10]. Warm-started multi-objective optimisation explored free-form schedules (5–50 fractions, 0.5–8.0 Gy/fraction, dark gaps ≥ 4.0 h, OTT ≤ 56 d, active dose rates 60–1,440 Gy/h) balancing TCP, worst-case NTCP, OTT, and blood-dose surrogates. Locked roles were OAR-sparing (strictly non-worsening across every organ), max-control, EDIC-sparing, and cell-cycle co-optimised (zero fallback bypass).

### 2.5 Weekly Adaptive Radiotherapy and Statistical Inference

Blind weekly adaptation simulated 2,000–5,000 paired virtual patients per cohort, updating beliefs solely from **model-generated synthetic weekly volume and hypoxia observations** from the same tumour-kinetics family (Student-*t*, ν = 4, 10% missingness; blinded to true radiosensitivity/*N*₀) with top-64 particle look-ahead (audited vs. 2,000; Supplementary Table S2). The controller enforced a **blind nominal-OAR-susceptibility correlated-copula guard** (ρ = 0.25; patient-specific OAR random effects hidden) plus a hard **EDIC-constrained dose-surrogate guard** (≤ max[4.0 Gy, baseline EDIC]; not immune monitoring), halting (`EARLY_STOP`) if no non-escalating feasible action existed; final outcomes incorporated individual OAR random effects and underwent a post-hoc adverse-susceptibility stress audit.

Primary **anatomy-clustered Holm–Bonferroni tests** (*N* = 31, 96, 115) combined one-sided paired Wilcoxon signed-rank **location-shift** tests for safety non-inferiority (Δcomp ≥ +0.02, 10% cap, +0.005 serial veto) and composite-benefit gain (Δ*P*+_indep ≤ 0; Holm α = 0.025/0.05; 10,000-replicate bootstrap CIs). Because Wilcoxon assumes symmetry, secondary **exact Sign** (median-direction, outside primary Holm) and **10,000-replicate permutation tests** (null symmetry assumed) plus skewness/zero diagnostics supplemented it. These test paired **modelled outputs**, not clinical outcomes. Synthetic GBM (*N* = 3; not cluster-testable) used Tango (1998) [37] and exact binomial bounds. *P*+_indep = TCP × ∏(1 − NTCP_o).

### 2.6 Redistribution, EDIC Surrogate, and Sensitivity Audits

A **24-hour inter-fraction dark-gap-referenced** G1/S/G2M model quantified redistribution alongside Brenner's term [38]. Blood-dose surrogates used Jin's formula (EDIC = 0.12·MLD + 0.08·MHD + *F*_blood·ITDV/61,800 cm³; mean body dose [MBD] × body volume = ITDV) [39] (thoracic ≥ 25 fx derivation; EDIC/EDRIC definitions are not universally interchangeable, and prostate/hypofractionation use is provisional). Windows flagged cGAS–STING (6–10 Gy) vs. Trex1 (> 12 Gy) [40]. Joint 8-tumour + 2-OAR Sobol total-order (*S*_Ti) and Morris elementary-effect (μ*, Spearman ρ) indices measured dominance. LQL divergence, **modelled active-dose-rate sensitivity** (60–1,440 Gy/h = 1–24 Gy/min average beam-on, distinct from pulse dose/frequency/FLASH; not empirically calibrated), convex QP, and OpenKBP *n* = 167 audited robustness.

---

## 3. Results

### 3.1 Exhaustive Weekday Patterns, Benchmarks, and Modelled Failure Modes

Across **153,746 exhaustive schedules**, 23,076 (15.01%) met every modelled OAR limit (**Figure 2A**, Supplementary Table S3). Within 976 ordered integer 10 Gy/week profiles, **99.9% (975/976) exceeded HNSCC limits** (spinal cord 55.8%, larynx 40.8%, parotid 3.4%; **Figure 2B**). Front-loaded (4–2–2–1–1 Gy) and back-loaded (1–1–2–2–4 Gy) templates exceeded larynx tolerance (NTCP 0.335 vs. 0.250), and alternating 4–1–4–1–0 Gy reached 0.593 (**Figure 2C**). **Six-fractions-per-week DAHANCA** (33 fx, 66.0 Gy, 37.0 d) achieved modelled TCP 0.652 and *P*+_indep 0.588 versus 0.238 and 0.215 for **five-fractions-per-week DAHANCA** (44.0 d) at identical NTCP (0.209)—**reproducing the direction of the clinical acceleration effect in this model benchmark**. In DAHANCA 6&7, 6 vs. 5 fx/week raised 5-year locoregional control (**70% vs. 60%**, OTT **39 vs. 46 d**) with **higher acute morbidity**; the modelled 0.414 TCP shift is not clinically comparable or external validation.

In NSCLC, 51/976 (5.2%) integer profiles passed RT-alone limits (111/976 [11.4%] CRT subset; cord 95.6–100% of failures). In prostate, 51/976 (5.2%) passed (rectum 99.9%); in synthetic GBM, 431/976 (44.2%) passed (brainstem 100%). Benchmarks RTOG 9003 (68 fx, 81.6 Gy; parotid 0.253 vs. 0.250), CHART (36 fx, 54.0 Gy; feasible), CHHiP (20 fx, 60.0 Gy; feasible), HYPO-RT-PC (7 fx, 42.7 Gy; 7/7 in 6–10 Gy), and PACE-B (5 fx, 36.25 Gy; 5/5 in 6–10 Gy) aligned directionally with clinical trade-offs. *Model-based interpretation:* uneven integer weekday clustering overwhelmingly breaches serial cord and larynx tolerance in HNSCC.

### 3.2 Multi-Axis Calibration and Optimised Open-Loop Schedules

**Point estimates differed across validation designs, with wide uncertainty intervals** (**Figure 3A**, Supplementary Table S2): chronological holdout (*n* = 2,568) favoured LQ (95.6%, 95% CI [14.7%, 100%]), **merged paper-clustered CV (509 source-paper + 1 CLARIFi = 510 canonical clusters / 513 raw DOIs, 907 experiments)** favoured USC (**79.8%, 95% CI [18.9%, 100%]**; LQ 16.6%, IndRep 3.5%, LQL 0.0%), and cell-line grouping (341 groups) favoured LQL (65.7%, 95% CI [17.4%, 100%]).

Across every cohort, **all evaluated anatomy-specific rescaled-DVH scenarios met the modelled OAR limits** (**Table 1**, Supplementary Figure S1), confirmed internally across 2,400 posterior draws:

- **HNSCC (standard, baseline-feasible primary; *n* = 31):** OAR-sparing (24 fx, 58.9 Gy, 30.4 d) lifted TCP 0.503 → 0.683 while lowering worst NTCP (0.240 → 0.223) and blood ratio (0.79×; 99.3% non-worsening, Δ*P*+_indep +0.092). Max-control (34 fx, 67.7 Gy, 22.9 d) reached TCP 0.953 (*P*+_indep 0.831 vs. 0.439; 100% dominance).
- **HNSCC (dysphagia, expl.; *n* = 31):** OAR-sparing (23 fx, 59.3 Gy, 29.7 d) reached 98.6% non-worsening (*P*+_indep 0.582 vs. 0.395); max-control (31 fx, 66.7 Gy, 26.6 d) reached 0.760.
- **NSCLC (real CT; *n* = 96 RT alone, *n* = 91 CRT subset):** CHART (36 fx, 54.0 Gy, 11.7 d) anchored strict OAR-sparing (85.6% non-worsening, EDIC 2.03 vs. 2.22 Gy), whereas max-control (29 fx, 61.1 Gy, 19.5 d) raised Δ*P*+_indep +0.103 (worst oesophagus ≤ 0.300, median 0.022). CRT stayed near 0.529.
- **Localised prostate (real CT; *n* = 115):** At α/β = 1.8 Gy, 19-fraction OAR-sparing (61.9 Gy, 42.0 d) hit 99.9% non-worsening and cut estimated blood dose 29.8% (1.25 → 0.88 Gy). Max-control / EDIC-sparing (14 fx, 57.4 Gy, 29.2 d) raised *P*+_indep to 0.458, cut blood dose 37.6% (0.78 Gy), and placed two fractions in 6–10 Gy without Trex1-range doses.
- **GBM (synthetic, expl.):** Accelerated 34-fraction escalation (73.2 Gy, 26.6 d) stayed near TCP 0.0003.

*Model-based interpretation:* under fixed rescaled DVHs, optimal shapes diverge by α/β and repopulation lag—condensed modulation in HNSCC/NSCLC versus spaced hypofractionation in prostate.

**Table 1.** Cohort radiobiology, benchmarks, and optimised versus losing schedules across six non-pooled configurations (fixed baseline DVH-shape rescaling; 2,400 internal posterior draws). *Footnote:* *P*+_indep = TCP × ∏(1 − NTCP_o) assumes independent organ events; denominator `1/976` denotes feasible integer 10 Gy/week profiles; fx = fractions; d = overall treatment time in days; EDIC = effective dose to circulating immune cells (Gy); D_blood = circulating-blood dose surrogate (Gy); R = blood-dose ratio vs. uniform standard; non-worsening/dominance = posterior fraction meeting strict non-worsening/dominance criteria.

{{TABLE:table1_cohort_and_winners}}

### 3.3 Weekly Adaptive Radiotherapy: Anatomy-Clustered Outcomes and Stress Audits

Adaptive simulations recorded **0 EDIC breaches, 0 halts, and 0 baseline-worsening breaches** across 49,284 decisions (**Table 2**, **Figure 3B–C**); fallbacks (9.5% HNSCC, 32.2% dysphagia, 6.8% NSCLC RT, 100.0% CRT; 0.0% prostate/GBM) preserved baseline risk and passed EDIC but exceeded the 8.5% nominal cap. Under **primary anatomy-clustered Holm tests** (*N* = 31, 96, 115), modelled outputs met **3/3 safety** (α = 0.025: Wilcoxon *p*_adj = 5.8 × 10⁻⁴, 8.2 × 10⁻¹⁴, 2.4 × 10⁻¹⁵) and **3/3 composite-benefit** criteria (α = 0.05: *p*_adj = 7.8 × 10⁻⁴, 5.5 × 10⁻¹⁶, 2.0 × 10⁻²⁰). **Exact Sign tests (secondary) and permutation tests (assuming null symmetry; prostate skewness +1.81) corroborated all three cohorts** (Δ*P*+ Sign *p* = 0.0147, 1.27 × 10⁻¹⁵, 2.41 × 10⁻³⁵; permutation *p* = 1.0 × 10⁻³, 1.0 × 10⁻⁴, 1.0 × 10⁻⁴; skewness −0.53, +0.14, +1.81; NI Sign *p* ≤ 1.49 × 10⁻⁸):

- **HNSCC (standard; *N* = 31, *V* = 2,619):** Median Δ*P*+_indep reached **+0.2010** (95% CI [+0.091, +0.371]; *V* +0.1157); composite toxicity fell 13.13% → 6.76% (Δcomp −0.0633 [−0.0875, −0.0402]; 9.5% de-escalation).
- **NSCLC RT alone (*N* = 96, *V* = 3,095):** Median Δ*P*+_indep reached **+0.2467** [+0.161, +0.363] (*V* +0.0845); toxicity dropped 4.94% → 4.01%. EDIC-constrained guarding rejected **2,220 escalations**, cutting modelled **EDIC > 4.0 Gy from 20.65% to 12.83%** (**Figure 3C1**).
- **Localised prostate (*N* = 115, *V* = 2,000):** Median Δ*P*+_indep reached **+0.1997** [+0.182, +0.207] (*V* +0.1691); toxicity rose by **0.29 percentage points from 2.05% to 2.35%, remaining within the prespecified +2.0-percentage-point non-inferiority margin**, while estimated blood dose fell **43.1%** (1.252 → 0.713 Gy; **Figure 3C2**).
- **Exploratory cohorts:** Dysphagia-HNSCC (*N* = 31, *V* = 5,000) lowered toxicity 20.06% → 8.74% at Δ*P*+_indep **−0.1288** [−0.228, −0.048] (32.2% de-escalation). CRT NSCLC (*N* = 91, *V* = 3,571) triggered 100.0% de-escalation (1,674 EDIC rejections; EDIC > 4.0 Gy 14.45% → 7.08%), remaining vetoed (22.65%). Synthetic GBM (*N* = 3) stayed 0.00% → 0.35%.

**Post-hoc adverse OAR-susceptibility stress audit** (bottom-25%/10% `min td50_mult`; Supplementary Table S2): among cleared cases (`no_safe == 0`), realized random-effects composite NTCP exceeded `10%` or `Δ > +2%` in **1.3%–11.5%** (11.45% HNSCC, 5.15% prostate, 2.20% NSCLC, 1.68% dysphagia, 1.30% GBM, 0.00% CRT), with realized `Δ > +2%` in **0.0%–3.1%** and binary toxicity in **0.35%–7.98%**. Stratified 256-decision look-ahead audits achieved **76.2%–99.6% action agreement**, mean regret ≤ 3.3 × 10⁻⁵, max ≤ 0.0085 (5/5 passed; CRT zero multi-action sets). *Model-based interpretation:* adaptation delivered gains within baseline-feasible anatomies—not the 47 baseline-infeasible HNSCC cases—while tight dysphagia or CRT margins capped predicted benefit.

**Table 2.** Weekly adaptive simulation outcomes across primary anatomy-clustered Holm tests (*N* = 31, 96, 115; 10,000-replicate bootstrap CIs) and secondary virtual-patient summaries. *Footnote:* *N* = unique CT anatomies; *V* = paired virtual patients; Wilcoxon = paired location-shift signed-rank test; Sign = exact median test (no symmetry assumption); Perm. = 10,000-replicate paired sign-flip test; Holm α = 0.025 safety (NI margin +2.0 percentage points, 10% cap, +0.005 serial veto) and α = 0.05 composite benefit; EDIC > 4.0 Gy = circulating-blood dose surrogate; de-escalation = protective fallback rate (all above 8.5% nominal cap, 100% baseline-non-worsening & EDIC-compliant); worsening breaches = EDIC or baseline-worsening residual breaches (0 across 49,284 decisions).

{{TABLE:table2_adaptive_outcomes}}

### 3.4 Cell-Cycle Redistribution, All-10 Global Sensitivity, and Guardrails

Using the **24-hour inter-fraction dark-gap reference** (**Figure 4A**), G2/M synchronisation yielded modest lifts in rapid tumours (HNSCC +0.009 to +0.010, NSCLC +0.012 to +0.015, GBM +0.010) and −0.024 in compressed 11-fraction prostate. Across **all 10 joint sensitivity parameters** (**Figure 4B**, Supplementary Table S2; Morris–Sobol ρ = 0.899–0.988), α_S and *N*₀ dominated HNSCC (0.949 / 0.139), NSCLC (0.815 / 0.410), and GBM (0.814 / 0.407); prostate showed strong α/β sensitivity (0.338). High-dose LQL-versus-LQ divergence (**Figure 4C1**) peaked in prostate (12.93%) versus HNSCC (5.69%/5.72%), NSCLC (1.91%/1.77%), and GBM (0.63%). **Modelled active-dose-rate sensitivity** (1,440 vs. 60 Gy/h; **Figure 4C2**) shifted prostate TCP by +6.5 percentage points (0.411 → 0.476). OpenKBP three-organ sensitivity (*n* = 167; 128 feasible; Supplementary Figure S5A-1/A-2) rose from 76.6% to 79.0%. Zero-import repair, LKB, and EDIC cross-checks matched to max |diff| = 3.89 × 10⁻¹⁶ (collapse error 0.0). *Model-based interpretation:* radiosensitivity and clonogen burden dominate variance, while prostate exhibits heightened LQL and active-dose-rate sensitivity.

---

## 4. Discussion

Integrating 2,568 paper-dated survival records, 211 real CT plans, 153,746 schedules, and blinded adaptation shows how **biological context shapes modelled fractionation**—complementing RTOG 9003 [5], GORTEC 2004-01 [4], DAHANCA 6&7 [10], CHHiP [6], and KROG 09-03 [41], and extending Pizarro and Hernández [13], Gouw et al. [14], Fu et al. [15], and Yang et al. [16] (Supplementary Table S6). High-α/β tumours favoured condensed modulation, whereas prostate (α/β = 1.8 Gy) favoured spaced hypofractionation cutting estimated blood dose 30–43% within 6–10 Gy [40].

Three **modelled failure modes** stood out: (1) **99.9% of integer 10 Gy/week profiles exceeded HNSCC limits** from quadratic β*d*² penalties in cord/larynx; (2) **dysphagia margins reversed HNSCC adaptive gains** (Δ*P*+_indep −0.1288, 32.2% de-escalation); and (3) **CRT NSCLC stayed vetoed above 10%** (24.1% baseline oesophagitis), showing adaptation cannot fix unsafe starting prescriptions.

**What this study establishes and does not:** It establishes reproducible *in silico* comparisons under explicit priors and hard dose-surrogate guards—**not** deliverable 3D plans, clinical TCP/NTCP calibration, lymphocyte preservation, or efficacy (no patients treated).

**Key limitations:** **(1) Fixed DVHs:** no candidate-specific 3D replanning, fluence optimisation, or dose recalculation. **(2) Selection/preregistration amendments:** the *N* ≥ 100 HNSCC target failed (`78/200` complete; amended to `78`), and primary inference reflects `31` baseline-feasible cases (`47` infeasible excluded) from OpenKBP challenge-generated doses; GBM is synthetic. **(3) Nominal OAR guard & synthetic observations:** the controller enforces a blind nominal-OAR guard (not patient-specific susceptibility; realized RE exceeded `10%/Δ>2%` in `1.3%–11.5%` of cleared cases), and weekly volume/hypoxia observations are model-generated from the same kinetics family (requiring robustness testing under real-world bias/misspecification). **(4) Model/parameter uncertainty:** preferred models varied with wide CIs on the freshly merged `510`-cluster crosswalk (USC `79.8%`); nine OAR CVs are provisional, α uses a heuristic bridge, and dose-rate shifts are purely modelled. **(5) Surrogate & high-dose limits:** Jin's EDIC [39] is thoracic (≥ 25 fx) and not interchangeable with all EDRIC variants; prostate LQL vs. LQ reached 12.93%.

Translation requires six steps: replication → 3D replanning/QA → outcome validation → kinetic calibration → lymphocyte biomarkers → feasibility trial.

---

## 5. Conclusion

Within this hypothesis-generating multi-site radiobiological modelling framework (fixed baseline DVH shapes; no patients treated):

- **HNSCC (*n* = 31 baseline-feasible primary):** Condensed **24–34 fraction profiles (58.9–67.7 Gy, 23–30 d)** lowered modelled organ risk and blood ratio by 21% at 24 fractions (99.3% non-worsening) or maximised modelled control at 34 fractions.
- **NSCLC RT alone (*n* = 96 real CT):** Accelerated **25–29 fraction profiles (60.0–61.1 Gy, 19–24 d)** increased predicted control (median oesophagitis ~2.2%, worst ≤ 30%); strict sparing favoured CHART-like 36-fraction delivery (54.0 Gy, 11.7 d).
- **Localised prostate (*n* = 115 real CT, α/β = 1.8 Gy):** Spaced **14–19 fraction profiles (57.4–61.9 Gy, 29–42 d)** reduced estimated blood-pool dose by 30–38% with two fractions inside 6–10 Gy.
- **Blinded weekly adaptive RT:** Simulations met 3/3 primary anatomy-clustered nominal-parameter model-based safety and composite-benefit criteria (+0.201 HNSCC, +0.247 NSCLC, +0.200 prostate; 0 EDIC/worsening breaches across 49,284 decisions; fallbacks above 8.5% cap yet baseline-non-worsening; adverse RE exceedances 1.3%–11.5%) and cut modelled NSCLC EDIC > 4.0 Gy from 20.6% to 12.8%.

By contrast, 99.9% of integer 10 Gy/week profiles exceeded HNSCC limits, dysphagia margins forced de-escalation, and CRT requires upfront oesophageal sparing. Independent 3D replanning, QA, biomarker validation, and feasibility trials remain essential before clinical consideration.

---

## Acknowledgements

None.

## Declaration of Generative AI and AI-Assisted Technologies in the Manuscript Preparation Process

*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process:* During the preparation of this work, the authors used Google Gemini and local AI-assisted coding workflows (Antigravity IDE / Ollama) to assist with software code drafting, automated audit checks, and language editing. After using these tools, the authors independently reviewed, verified, and edited all code, analyses, and text as needed and take full responsibility for the content of the publication.

---

## Figure Legends

- **Figure 1.** Mutually exclusive cohort attrition funnel (**A**; NSCLC 201→96 [91 CRT feasible], prostate 129→115, OpenKBP 340→200→78→31 primary plus overlapping 167 3-OAR sensitivity, and 2,568 paper-dated + 285 CLARIFi survival records) and unified modelling workflow (**B**).
- **Figure 2.** Feasibility rates across 153,746 exhaustive schedules (**A**), binding OAR failure breakdown (**B**), and head-to-head comparison including DAHANCA 6 versus 5 fractions/week (**C**).
- **Figure 3.** Three-axis survival-model stacking (`510` canonical paper clusters, USC `79.8%`) (**A**), anatomy-clustered weekly adaptive median Δ*P*+_indep with 95% cluster-bootstrap CIs (**B**), and unit-separated dose-surrogate panels for NSCLC EDIC > 4.0 Gy (`20.6% → 12.8%`) (**C1**) and prostate blood-pool dose (**C2**).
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
[14] Gouw ZAR, Jeong J, Rimner A, et al. "Primer shot" fractionation with an early treatment break is theoretically superior to consecutive weekday fractionation schemes for early-stage non-small cell lung cancer. Radiother Oncol 2024;190:110006. https://doi.org/10.1016/j.radonc.2023.110006
[15] Fu A, Gouw ZAR, Jeong J, Deasy JO. Optimal radiotherapy dose scheduling with variable fraction sizes and breaks via sequential mixed-integer convex programming. Phys Imaging Radiat Oncol 2026;39:101003. https://doi.org/10.1016/j.phro.2026.101003
[16] Yang D, Wu X, Xie Y, et al. Foresight planning: Radiotherapy plan optimization via self-supervised model predictive control. Med Phys 2025;52:e70132. https://doi.org/10.1002/mp.70132
[17] PortPy-Project. PortPy: Open-source toolkit for radiation therapy planning research [dataset]. Memorial Sloan Kettering Cancer Center; https://github.com/PortPy-Project/PortPy. (Dataset licence: CC-BY-NC-4.0; software code licence: Apache 2.0 + Commons Clause.)
[18] Aerts HJWL, Wee L, Rios Velazquez E, et al. Data from NSCLC-Radiomics [dataset]. The Cancer Imaging Archive; 2014. https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI
[19] Thompson RF, et al. Prostate-Anatomical-Edge-Cases [dataset]. The Cancer Imaging Archive; 2023. https://doi.org/10.7937/QSTF-ST65
[20] Kanwar A, et al. Prostate-Anatomical-Edge-Cases companion report. Phys Imaging Radiat Oncol 2023;25:100413. https://doi.org/10.1016/j.phro.2023.100413
[21] Babier A, Zhang B, Mahmood R, et al. OpenKBP: The open-access knowledge-based planning grand challenge and dataset [dataset]. Med Phys 2021;48:5549-61. https://doi.org/10.1002/mp.14845
[22] Vogelius IR, Bentzen SM. Diminishing returns from dose escalation in prostate cancer: meta-analysis of α/β ratio. Int J Radiat Oncol Biol Phys 2018;100:899-908.
[23] Brenner DJ, Hall EJ. Fractionation and protraction for radiotherapy of prostate carcinoma. Int J Radiat Oncol Biol Phys 1999;43:1095-101.
[24] Miralbell R, Roberts SA, Zubizarreta E, Hendry JH. Dose-fractionation sensitivity of prostate cancer deduced from radiotherapy outcomes. Int J Radiat Oncol Biol Phys 2012;82:e17-24.
[25] Withers HR, Taylor JM, Maciejewski B. The hazard of accelerated tumor clonogen repopulation during radiotherapy. Acta Oncol 1988;27:131-46.
[26] Fowler JF, Chappell R. Non-small cell lung tumors repopulate rapidly during radiation therapy. Int J Radiat Oncol Biol Phys 2000;46:516-7.
[27] Mehta M, Scrimger R, Mackie R, Paliwal B, Chappell R, Fowler J. A new approach to dose escalation in non-small-cell lung cancer. Int J Radiat Oncol Biol Phys 2001;49:23-33.
[28] Qi XS, Schultz CJ, Li XA. An estimation of radiobiologic parameters from clinical outcomes for radiation treatment planning of brain tumor. Int J Radiat Oncol Biol Phys 2006;64:1570-80.
[29] Stupp R, Mason WP, van den Bent MJ, et al. Radiotherapy plus concomitant and adjuvant temozolomide for glioblastoma. N Engl J Med 2005;352:987-96.
[30] Belderbos J, Heemsbergen W, Hoogeman M, Pengel K, Rossi M, Lebesque J. Acute esophageal toxicity in NSCLC after high dose conformal radiotherapy. Radiother Oncol 2005;75:157-64. https://doi.org/10.1016/j.radonc.2005.03.021
[31] Dijkema T, Raaijmakers CP, Ten Haken RK, et al. Parotid gland function after radiotherapy: Michigan and Utrecht experience. Int J Radiat Oncol Biol Phys 2010;78:449-53. https://doi.org/10.1016/j.ijrobp.2009.07.1708
[32] Rancati T, Schwarz M, Allen AM, et al. Radiation dose-volume effects in the larynx and pharynx. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S64-9.
[33] Seppenwoolde Y, Lebesque JV, de Jaeger K, et al. Comparing different NTCP models that predict radiation pneumonitis. Int J Radiat Oncol Biol Phys 2003;55:724-35.
[34] Michalski JM, Gay H, Jackson A, Tucker SL, Deasy JO. Radiation dose-volume effects in radiation-induced rectal injury. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S123-9.
[35] Christianen ME, Schilstra C, Beetz I, et al. Predictive modelling for swallowing dysfunction after primary (chemo)radiation. Radiother Oncol 2012;105:107-14. https://doi.org/10.1016/j.radonc.2011.08.009
[36] Huang EX, Bradley JD, El Naqa I, et al. Modeling radiation-induced acute esophagitis for lung cancer. Int J Radiat Oncol Biol Phys 2012;82:1674-9. https://doi.org/10.1016/j.ijrobp.2011.02.052
[37] Tango T. Equivalence test and confidence interval for the difference in proportions for the paired-sample design. Stat Med 1998;17:891-908.
[38] Brenner DJ, Hlatky LR, Hahnfeldt PJ, Hall EJ, Sachs RK. Extension of the linear-quadratic model to include redistribution and reoxygenation. Int J Radiat Oncol Biol Phys 1995;32:379-90. https://doi.org/10.1016/0360-3016(95)00544-9
[39] Jin JY, Hu C, Xiao Y, et al. Higher radiation dose to the immune cells correlates with worse outcomes in stage III NSCLC (RTOG 0617). Cancers 2021;13:6193. https://doi.org/10.3390/cancers13246193
[40] Vanpouille-Box C, Alard A, Aryankalayil MJ, et al. DNA exonuclease Trex1 regulates radiotherapy-induced tumour immunogenicity. Nat Commun 2017;8:15618. https://doi.org/10.1038/ncomms15618
[41] Kim YH, Ahn SJ, Moon SH, et al. Phase II study of dose-escalated IMRT in stage III NSCLC (KROG 09-03). Int J Radiat Oncol Biol Phys 2023;115:873-85. https://doi.org/10.1016/j.ijrobp.2022.10.014
