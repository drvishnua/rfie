# Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Multi-Site Radiobiological Modelling Study

## Structured Abstract

**Background and purpose:** Whether non-uniform temporal radiotherapy (RT) outperforms uniform 2 Gy/day delivery under organ-at-risk (OAR) and lymphocyte-preservation limits remains uncertain. We evaluated exhaustive, free-form, and weekly adaptive schedules across four solid tumours.

**Materials and methods:** We combined 2,853 dated clonogenic survival records, real computed tomography (CT) plans for non-small cell lung cancer (NSCLC) (96 RT alone, 91 concurrent chemoradiotherapy [CRT]) and prostate cancer (115 plans), synthetic head and neck squamous cell carcinoma (HNSCC) (31 primary, 167 sensitivity), and synthetic glioblastoma (GBM). We screened 153,742 schedules, performed multi-objective discovery, calibrated linear-quadratic (LQ), linear-quadratic-linear (LQL), universal survival curve (USC), and induced-repair models across three validation axes, and simulated blinded weekly adaptive RT with effective dose to circulating immune cells (EDIC) gating.

**Results:** Among 976 integer 10 Gy/week weekday profiles, 99.9% failed HNSCC OAR limits (cord 55.8%, larynx 40.8%). Model weights reversed across axes: LQ 95.6% chronologically, USC 80.9% experiment-clustered, LQL 65.7% cell-line grouped. Modulated winners outperformed uniform RT in HNSCC (23–32 fractions, 58.5–67.1 Gy), NSCLC (25–29 fractions, 60.0–61.1 Gy), and prostate (14–19 fractions, 57.4–61.9 Gy; blood dose −30% to −38%). Adaptive RT passed 4/4 safety and 3/3 efficacy gates (median ΔP+ +0.101 HNSCC, +0.085 NSCLC, +0.175 prostate), lowering NSCLC EDIC >4.0 Gy from 20.6% to 12.9%.

**Conclusion:** Tailored non-uniform schedules and weekly adaptive RT with immune gating improve predicted therapeutic ratios, warranting physics QA and early-phase trials.

**Keywords:** Radiotherapy fractionation; Adaptive radiotherapy; Radiobiology; Normal tissue complication probability; Tumour control probability; Lymphopenia; Multi-objective optimization

**Abbreviations:** BED, biologically effective dose; CRT, chemoradiotherapy; CT, computed tomography; DVH, dose-volume histogram; EDIC, effective dose to circulating immune cells; EQD2, equivalent dose in 2 Gy fractions; GBM, glioblastoma; HNSCC, head and neck squamous cell carcinoma; IMRT, intensity-modulated radiotherapy; LKB, Lyman-Kutcher-Burman; LQ, linear-quadratic; LQL, linear-quadratic-linear; NSCLC, non-small cell lung cancer; NTCP, normal tissue complication probability; OAR, organ at risk; OTT, overall treatment time; RT, radiotherapy; TCP, tumour control probability; USC, universal survival curve.

---

## 1. Introduction

Since the empirical establishment of fractionated external-beam radiotherapy (RT), uniform daily prescriptions of 1.8–2.0 Gy have defined curative standard care across most solid tumours [1,2]. That convention arose because late-responding normal tissues typically exhibit a lower α/β ratio than rapidly proliferating epithelial tumours, permitting preferential sublethal damage repair between daily fractions [1,6]. Nevertheless, clinicians judge any schedule not by dose alone, but by the balance between tumour control probability (TCP), normal tissue complication probability (NTCP), locoregional control, late organ morbidity, overall survival, and preservation of circulating lymphocytes [3–7,10].

Classical radiobiological tools—biologically effective dose (BED), equivalent dose in 2 Gy fractions (EQD2), clonogen surviving fraction, and linear-quadratic (LQ) modelling—formalize this trade-off across the five classical Rs of radiobiology (repair, repopulation, reoxygenation, redistribution, and intrinsic radiosensitivity) together with the emerging sixth R of immune preservation and reactivation [10] and three-dimensional organ-at-risk (OAR) dose-volume tolerance [7,12]. Historically, altered fractionation trials such as RTOG 9003 [4], GORTEC 2004-01 [3], and CHHiP [5] tested structured departures from uniform 2 Gy/day delivery, including hyperfractionation, accelerated concomitant boosts, and moderate hypofractionation. While late boosts and weekday patterns have been explored empirically, general non-uniform temporal fractionation—allowing daily fraction size, inter-fraction dark intervals, overall treatment time (OTT), and active dose rate to vary simultaneously—remains largely untested clinically [8,9].

Computational modelling grounded in real clinical CT anatomy and dated experimental survival datasets offers an ethical, rapid sandbox to falsify weak archetypes and prioritize promising regimens before prospective trials. In this hypothesis-generating multi-site study, we addressed two clinician-facing research questions:

1. **Across four biologically distinct solid tumours, which non-uniform temporal fractionation schedules outperform uniform 2 Gy/day delivery—and why do intuitive repeating-weekday patterns fail—when tumour repopulation, incomplete repair, OAR dose-volume limits, and circulating-lymphocyte exposure are enforced simultaneously?**
2. **When weekly imaging and hypoxia measurements are noisy and clinicians remain blinded to each patient's true underlying radiosensitivity, can biologically adaptive temporal adjustment improve tumour control without exceeding normal-tissue or circulating-immune safety limits?**

---

## 2. Materials and Methods

### 2.1 Clinical Cohorts, Datasets, and Inclusion Criteria

Six non-pooled clinical configurations spanning four solid tumours were constructed (Figure 1A). Primary *in vitro* survival calibration drew from 4,220 raw records compiled across four public radiobiology repositories, restricted to 3,133 photon-confirmed entries and 2,853 direct surviving-fraction measurements. Every direct surviving-fraction record carried a verified publication year (100% coverage), spanning 513 experiment clusters and 341 cell-line groups, enabling a strict chronological holdout splitting studies published in or before 2013 (1,960 rows; 387 papers) from those published during 2014–2021 (608 rows; 125 papers) with zero study overlap.

Real clinical patient plans with whole-body CT contours were curated from the Memorial Sloan Kettering Cancer Center PortPy.AI research dataset (CC-BY-NC-4.0; never redistributed). For non-small cell lung cancer (NSCLC), 201 plans were inspected, 99 contained all required OARs plus body contours, and 3 failed voxel-alignment checks, leaving **96 aligned plans** (all 96 baseline-feasible under non-concurrent RT; 91 feasible under concurrent chemoradiotherapy [CRT]). For localized prostate adenocarcinoma, 129 plans were inspected, yielding **115 complete, aligned plans** (all 115 baseline-feasible). Head and neck squamous cell carcinoma (HNSCC) used 200 synthetic intensity-modulated RT (IMRT) plans from OpenKBP [11] (CC-BY-4.0): 78 carried complete four-OAR contours, of which **31 baseline-feasible cases** formed the primary cohort (47 infeasible archived separately; 167 overlapping three-OAR cases reserved for sensitivity analysis). Because no unrestricted public glioblastoma (GBM) clinical dose-grid repository was available, GBM used a three-tier synthetic dose-volume histogram (DVH) benchmark designated strictly safety-primary and exploratory. The study followed a preregistered open-science protocol with timestamped amendments prior to final production analysis.

### 2.2 Radiobiological Parameters and Organ-at-Risk Ceilings

Site-specific tumour kinetics and all 16 OAR complication models are summarized in **Table 1**. Notably, prostate adenocarcinoma used α/β = 1.8 Gy and repopulation lag *T*ₖ = 42 d [5,17], contrasting with HNSCC (α/β = 10.0 Gy, *T*ₖ = 28 d), NSCLC (α/β = 10.0 Gy, *T*ₖ = 21 d), and GBM (α/β = 8.0 Gy, *T*ₖ = 14 d) [6,7]. OAR endpoints combined Lyman-Kutcher-Burman (LKB) models with voxel-level incomplete repair [12,15] and published logistic models for swallowing dysfunction [13] and concurrent-CRT acute oesophagitis [16]. All raw schedules report fraction count, total dose, maximum dose per fraction, OTT, and dark gap alongside summary probabilities.

**Table 1A.** Site-specific tumour kinetics priors (nominal anchor values).

{{TABLE:table1a_tumour_kinetics}}

**Table 1B.** Organ-at-risk complication models and hard cohort feasibility ceilings (τ).

{{TABLE:table1_oar_models}}

### 2.3 Computational Framework and Multi-Axis Survival Calibration

Tumour clonogen dynamics were modelled with a four-state mechanistic ordinary differential equation tracking radiosensitive, radioresistant, and hypoxic subpopulations with sublethal repair (repair half-time 0.75–1.5 h), oxygen enhancement ratios, reoxygenation, and delayed accelerated repopulation beyond *T*ₖ. In plain clinical terms, this tracks how tumour cells become temporarily resistant during hypoxia, recover DNA damage between closely spaced doses, and accelerate regrowth once a treatment stretches past its kick-off day. For every normal-tissue LKB organ, exact per-bin Markov Lea-Catcheside incomplete-repair weighting replaced complete-repair approximations across all 20 DVH bins.

Four dose-survival models—LQ, linear-quadratic-linear (LQL), universal survival curve (USC), and induced repair—were fitted using Hamiltonian Monte Carlo Bayesian inference (4 chains, 2,400 posterior draws per independent set; all split-R̂ ≤ 1.0051, minimum effective sample size ≥ 1,476, zero divergences). Bayesian model stacking combines competing formulas according to out-of-sample predictive accuracy rather than betting on one equation. Stacking weights were evaluated independently along three validation axes: chronological split (≤ 2013 vs. 2014–2021), five-fold experiment-clustered cross-validation, and five-fold cell-line grouped cross-validation across all 341 groups.

### 2.4 Exhaustive Schedule Screening and Multi-Objective Discovery

We first evaluated **153,742 exhaustive schedules** (25,623–25,625 per configuration), encompassing all 976 ordered integer 10 Gy/week repeating weekday profiles (28 multisets across multiple week lengths), 9,475 half-Gy 10 Gy/week profiles, 11,966 variable 6–15 Gy/week profiles, dose ramps, split breaks, spaced hypofractionation, priming-plus-timed-boost pairs (4–24 h gaps), active dose rates (60, 360, and 1,440 Gy/h), and published clinical benchmarks present in the catalogue. Next, warm-started multi-objective optimization explored free-form schedules (5–50 fractions, 0.5–8.0 Gy/fraction, dark gaps ≥ 4.0 h, OTT ≤ 56 days, active dose rates 60–1,440 Gy/h) optimizing four objectives simultaneously: maximizing TCP, minimizing worst-case OAR NTCP, shortening OTT, and reducing circulating-immune exposure. Clinically, multi-objective optimization maps the entire best-possible trade-off curve instead of forcing a single arbitrary weighting. Candidate roles locked before independent posterior confirmation were OAR-sparing (strictly non-worsening across every organ), max-control, immune-sparing, and cell-cycle co-optimized.

### 2.5 Weekly Biologically Adaptive Radiotherapy and Statistics

Weekly adaptive delivery simulated 2,000–5,000 paired virtual patients per cohort (resampling real patient CT anatomies and posterior tumour parameters). Crucially, the controller remained blinded to each virtual patient's true underlying radiosensitivity, relying solely on noisy weekly imaging volume and hypoxia measurements (Student-*t* observation noise with 10% random missingness) to update posterior beliefs and evaluate remaining-horizon action options (standard cadence, accelerated, extended break, fewer-fraction hypofractionation, or early stop). In clinical terms, this mirrors a physician who sees noisy weekly scans rather than hidden tumour genetics and chooses the safest weekly adjustment that preserves control.

Correlated multi-organ toxicity guards (between-organ event correlation 0.25) and live CT-grounded immune ceilings (projected effective dose to circulating immune cells [EDIC] ≤ max[4.0 Gy, baseline patient EDIC]) blocked unsafe escalations, falling back explicitly to protective de-escalation when no safe action existed. Safety was tested via intersection-union non-inferiority across composite and serial-organ endpoints (Holm-adjusted α = 0.025 across four primary cohorts, with a 10% absolute composite cap veto). Efficacy used paired two-sided tie-corrected Wilcoxon signed-rank tests on the composite probability of uncomplicated tumour control (*P*+ = TCP × ∏[1 − NTCP]; Holm-adjusted α = 0.05 across three primary efficacy cohorts). Clinically, *P*+ represents the single-patient chance of curing the tumour without suffering any monitored severe toxicity. All analyses ran in Python 3.14 with PyTorch CUDA (`float64` physics).

### 2.6 Fourth-R Redistribution, Sixth-R Immune Preservation, and Sensitivity Audits

A mechanistic three-compartment G1/S/G2M cell-cycle model anchored strictly to a 24 h inter-fraction baseline (so daily fractionation gives zero artificial drift) quantified redistribution-driven sensitivity changes alongside Brenner's analytical resensitization term [20]. For real MSKCC CT cohorts, sixth-R lymphocyte exposure used Jin's whole-body integral-dose formulation (EDIC = 0.12 × mean lung dose + 0.08 × mean heart dose + *F*_blood × integral total dose volume / 61,800 cm³) [18], where *F*_blood scales with fraction number, contrasted against uncorrected scan mean body dose. Fraction-level immunogenic windows flagged cGAS–STING priming doses (6–10 Gy) versus Trex1-mediated dampening (> 12 Gy) [19]. Joint eight-tumour plus two-OAR global sensitivity computed Sobol total-order indices (*S*_Ti) and Morris μ* concordance (Spearman ρ); Clinically, *S*_Ti measures how much a single biological uncertainty drives outcome swings. Finally, high-dose LQL-versus-LQ divergence, active dose-rate shifts (60 vs. 360 vs. 1,440 Gy/h), fixed-dose convex quadratic-programming checks, and OpenKBP three-organ sensitivity (*n* = 167) audited translational robustness.

---

## 3. Results

### 3.1 Why Intuitive Repeating-Weekday Patterns Fail and Which Schedule Families Win

Across all 153,742 exhaustive schedules, 23,072 (15.01%) met every cohort OAR feasibility ceiling (**Figure 2A**, Supplementary Table S1). Within the 976 ordered integer 10 Gy/week repeating weekday profiles matched to standard treatment length, **99.9% (975/976) failed HNSCC organ tolerance** (0.10% feasible in both standard and dysphagia cohorts). Binding-OAR failure audits (**Figure 2B**) revealed that HNSCC failures were dominated by spinal cord (55.8%) and larynx (40.8%), with parotid accounting for 3.4%. Intuitive front-loaded (4–2–2–1–1 Gy) and back-loaded (1–1–2–2–4 Gy) weekday templates both violated larynx tolerance (NTCP 0.335 vs. 0.250 ceiling), whereas alternating 4–1–4–1–0 Gy reached 0.593 (**Figure 2C**).

In NSCLC, only 51/976 (5.2%) integer weekday profiles passed non-concurrent tolerance (111/976 [11.4%] under concurrent CRT), with spinal cord accounting for 95.6–100% of failures and oesophagus 4.4%. In localized prostate cancer, 51/976 (5.2%) passed (rectum caused 99.91% of failures); front-loaded and back-loaded 10 Gy/week patterns pushed rectal NTCP to 0.210 versus 0.064 for uniform delivery. In synthetic GBM, 431/976 (44.2%) passed (brainstem 100% of failures), reflecting conservative baseline doses. Among published benchmarks present in the catalogue, RTOG 9003 hyperfractionation (68 fx, 81.6 Gy, 33.5 d) achieved high HNSCC TCP (0.990) but slightly exceeded the contralateral parotid ceiling (0.253 vs. 0.250); CHART (36 fx, 54.0 Gy, 11.7 d) passed NSCLC ceilings (oesophagus NTCP 0.186 RT alone; 0.475 concurrent CRT); and CHHiP (20 fx, 60.0 Gy), HYPO-RT-PC (7 fx, 42.7 Gy; 7/7 fractions in 6–10 Gy), and PACE-B (5 fx, 36.25 Gy; 5/5 in 6–10 Gy) all passed localized prostate constraints.

### 3.2 Multi-Axis Calibration and Site-Specific Open-Loop Modulated Schedules

Survival-model stacking diverged sharply across validation axes (**Figure 4A**, **Table 4A**): chronological holdout (≤ 2013 vs. 2014–2021) placed 95.6% weight on LQ (4.4% LQL), experiment-clustered cross-validation placed 80.9% on USC (11.2% induced repair, 8.0% LQ, 0.0% LQL), and cell-line grouped cross-validation across 341 groups placed 65.7% on LQL (28.1% LQ, 6.2% USC). This axis-dependent reversal cautions against relying on any single dose-survival equation across extrapolated fraction sizes.

Multi-objective free-form optimization identified clear, site-specific winners achieving 100% patient-level OAR feasibility across every real and synthetic cohort (**Figure 3**, **Table 2**), confirmed on 2,400 independent posterior draws (**Figure 4B**):

- **Head and neck (standard organs; *n* = 31):** OAR-sparing modulation (23 fx, 58.5 Gy, 28.4 d) raised TCP from 0.503 to 0.721 while lowering worst-case NTCP (0.240 → 0.215) and blood-pool ratio (0.778×; strict non-worsening posterior 98.0%, expected Δ*P*+ = +0.103). Max-control modulation (32 fx, 67.1 Gy, 26.8 d) lifted TCP to 0.944 (*P*+ = 0.825 vs. 0.439; 100% dominance, max NTCP 0.241 vs. 0.240).
- **Head and neck (dysphagia-constrained; *n* = 31):** OAR-sparing (23 fx, 58.5 Gy, 28.4 d) achieved 96.0% strict non-worsening (*P*+ = 0.587 vs. 0.395, Δ*P*+ = +0.087), while max-control (30 fx, 66.3 Gy, 24.3 d) reached *P*+ = 0.756.
- **Lung NSCLC (real MSKCC CT; *n* = 96 RT alone, *n* = 91 CRT):** For RT alone, CHART (36 fx, 54.0 Gy, 11.7 d) anchored strict OAR-sparing (85.5% non-worsening, EDIC 2.03 vs. 2.22 Gy), while max-control (29 fx, 61.1 Gy, 19.5 d) lifted TCP above near-zero baseline (expected Δ*P*+ = +0.103, median OAR NTCP 0.022). Concurrent CRT remained constrained by steep oesophageal tolerance (max NTCP 0.529 vs. 0.517).
- **Localized prostate (real MSKCC CT; *n* = 115):** Exploiting α/β = 1.8 Gy, OAR-sparing (19 fx, 61.9 Gy, 42.0 d) achieved 99.9% strict non-worsening while cutting circulating-blood dose 29.8% (1.250 → 0.878 Gy; Δ*P*+ = +0.059). Max-control / immune-sparing modulation (14 fx, 57.4 Gy, 29.2 d) jumped *P*+ from 0.0004 to 0.458, cut blood-pool dose 37.6% (to 0.780 Gy), and placed two fractions inside the 6–10 Gy cGAS–STING window with zero Trex1-range doses.
- **Glioblastoma (synthetic, exploratory; *n* = 3 tiers):** Accelerated 34-fraction escalation (73.2 Gy, 26.6 d) remained near baseline TCP (0.0003), reflecting intrinsic radioresistance.

**Table 2.** Winning versus losing schedules across all six non-pooled clinical configurations (posterior confirmation: 2,400 independent draws).

{{TABLE:table2_winning_vs_losing}}

### 3.3 Weekly Biologically Adaptive Radiotherapy and Lymphocyte Preservation

In paired blinded simulations (**Figure 5**, **Table 3**), **all four primary cohorts passed Holm-adjusted safety** (α = 0.025) and **all three primary efficacy cohorts passed Holm-adjusted efficacy** (α = 0.05), with **0.0% residual guard breaches and 0 schedule-feasibility halts across every cohort**:

- **HNSCC (standard; *V* = 2,619):** Composite toxicity fell from 13.13% to 7.25% (Δ = −5.88%, log₁₀ *p*_IUT = −6.87), while median Δ*P*+ rose **+0.1009** (*p* = 5.87 × 10⁻¹¹⁶; 12.6% protective de-escalation).
- **NSCLC (RT alone; *V* = 3,095):** Composite toxicity decreased from 4.94% to 4.01% (log₁₀ *p*_IUT = −8.40) and median Δ*P*+ rose **+0.0849** (*p* < 10⁻³⁰⁰; 6.8% de-escalation). Live EDIC gating rejected **2,220 unsafe candidate escalations**, slashing patients exceeding **EDIC > 4.0 Gy from 20.65% to 12.89%**.
- **Localized prostate (*V* = 2,000):** Composite toxicity remained well inside tolerance (2.05% → 2.35%, log₁₀ *p*_IUT = −7.20), median Δ*P*+ rose **+0.1754** (*p* < 10⁻³⁰⁰; 0.0% de-escalation), and median circulating-blood dose dropped **43.1%** (1.252 → 0.713 Gy).
- **Glioblastoma (*V* = 2,000, safety-primary):** Toxicity shifted from 0.00% to 0.40% (log₁₀ *p*_IUT = −4.18; 0.0% de-escalation).
- **Exploratory cohorts:** Dysphagia-constrained HNSCC (*V* = 5,000 vs. 5,357 required) reduced toxicity from 20.06% to 8.68% at a median Δ*P*+ trade-off of −0.0535 (30.1% de-escalation). Concurrent-CRT NSCLC (*V* = 3,571) triggered 100.0% protective de-escalation (1,674 EDIC rejections, cutting EDIC > 4.0 Gy from 14.45% to 7.08%), yet remained vetoed above the 10% cap (22.65% vs. 24.14%).

**Table 3.** Paired weekly biologically adaptive radiotherapy safety, efficacy, and immune-preservation outcomes.

{{TABLE:table3_adaptive_outcomes}}

### 3.4 Cell-Cycle Redistribution, Global Sensitivity, and Translation Guardrails

With strict 24 h baseline anchoring (**Figure 6A**), G2/M synchronization co-optimization produced modest, site-coherent TCP gains in rapid tumours—HNSCC standard (+0.020; 0.941 → 0.961), HNSCC dysphagia (+0.019), NSCLC RT alone (+0.012), NSCLC concurrent CRT (+0.015), and GBM (+0.010)—while honestly imposing a **−0.024 penalty** (0.468 → 0.445) in compressed 11-fraction prostate cancer where short intervals disrupt optimal repair/redistribution balance.

Joint eight-tumour plus two-OAR global sensitivity (**Figure 6B**, **Table 4B**) demonstrated strong Morris–Sobol rank concordance (Spearman ρ = 0.899–0.988). Radiosensitivity (α_S) and initial clonogen burden (*N*₀) dominated HNSCC (*S*_Ti 0.949 / 0.139), NSCLC (0.815 / 0.410), and GBM (0.814 / 0.407), whereas prostate displayed pronounced α/β sensitivity (*S*_Ti = 0.338 alongside α_S = 0.640). High-dose LQL-versus-LQ normal-tissue divergence (**Figure 6C**) peaked in prostate (12.93%), remained moderate in HNSCC (5.91% / 5.71%), and stayed minimal in NSCLC (1.91% / 1.77%) and GBM (0.63%). Raising active dose rate from 60 to 1,440 Gy/h (flattening-filter-free range) improved prostate TCP by **+6.5 percentage points** (0.411 → 0.476) versus < 0.2 points in HNSCC. Across the overlapping 167-case OpenKBP three-OAR sensitivity cohort (Supplementary Figure S4A), 23-fraction OAR-sparing improved individual patient feasibility from 76.6% to 80.8% (mean *P*+ 0.616 vs. 0.421), and 32-fraction max-control raised mean *P*+ to 0.791 (76.6% feasible). Fixed-dose convex quadratic programming verified zero post-rounding primal violation (0.000 Gy) across all six cohorts (Supplementary Figure S4B).

**Table 4A.** Three-axis Bayesian survival-model stacking weights (2,853 direct surviving-fraction rows).

{{TABLE:table4a_model_stacking}}

**Table 4B.** Global sensitivity, high-dose LQL divergence, and active dose-rate guardrails.

{{TABLE:table4_sensitivity_guardrails}}

---

## 4. Discussion

This study unites dated experimental survival data, 211 real clinical CT plans with whole-body dosimetry, exhaustive schedule screening, and blinded weekly adaptive simulation across four solid tumours. Our central clinical message parallels—and extends—classic landmark trials such as RTOG 9003 [4], GORTEC 2004-01 [3], CHHiP [5], and KROG 09-03 [14]: **no single universal fractionation rule works everywhere**. Rapidly repopulating, high-α/β tumours (HNSCC, NSCLC) favour moderately condensed modulation that balances OTT compression against spinal-cord, laryngeal, and oesophageal incomplete repair, whereas slow-cycling, low-α/β prostate adenocarcinoma (1.8 Gy) strongly rewards fewer, wider-spaced fractions that spare rectal late toxicity, cut circulating-blood dose by 30–43%, and enter the 6–10 Gy cGAS–STING priming range [19]. Equally valuable for clinical practice are our **negative boundaries**: 99.9% of intuitive 10 Gy/week repeating weekday patterns fail HNSCC tolerance; concurrent lung CRT remains capped by acute oesophagitis (requiring upfront anatomic sparing rather than late adaptation alone); and GBM remains constrained by intrinsic radioresistance.

Distinct from prior convex-optimization studies [8,9] that emphasized fixed-timing single-equation LQ solutions, our multi-axis validation revealed a striking model-selection flip (LQ 95.6% chronologically vs. USC 80.9% clustered vs. LQL 65.7% cell-line). Explicitly combining competing survival formulations reduces overconfidence when stepping beyond 2 Gy/day. Similarly, whole-body CT scaling demonstrated why scan mean body dose overestimates circulating-lymphocyte exposure compared with Jin's integral-volume formula [18] (Supplementary Figure S3), enabling realistic live EDIC gating that cut lung patients exceeding 4.0 Gy by nearly 40% relatively.

Practical translation demands attention to radiotherapy clinic and medical-physics workflows. Non-uniform schedules require automated fraction-specific MU/plan quality assurance, explicit documentation of inter-fraction dark intervals (≥ 4–6 h for same-day delivery), and awareness of active dose rate—flattening-filter-free (1,440 Gy/h) beams delivered a +6.5-point TCP edge in prostate by minimizing intra-fraction repair. Weekly biological adaptation further depends on accessible volumetric/hypoxia imaging (e.g., MR-linac or serial functional positron emission tomography) and automated blood-pool dosimetry.

Key limitations must be stated candidly. First, this is strictly a **hypothesis-generating *in silico* modelling study**, not a clinical treatment recommendation. Second, while NSCLC and prostate used real clinical CT plans, HNSCC relied on synthetic OpenKBP IMRT plans [11] and GBM relied on synthetic three-tier DVHs. Third, tumour kinetic priors remain provisional literature anchors rather than patient-fitted parameters, and independent posterior draws reflect internal *in vitro* uncertainty rather than external clinical trial validation. Fourth, the dysphagia-constrained adaptive cohort simulated 5,000 virtual patients against an analytical target of 5,357 and remains exploratory. Fifth, prostate high-dose LQL divergence (12.93%) cautions against extrapolating pure LQ predictions to extreme hypofractionation without mechanistic verification.

---

## 5. Conclusion

From this multi-site radiobiological modelling study, specific site-tailored non-uniform temporally modulated fractionation schedules yield a substantially higher predicted therapeutic ratio—combining higher tumour control probability with lower or maintained normal-tissue complication probability and reduced circulating-lymphocyte exposure—than uniform 2 Gy/day radiotherapy:

- **Head and neck cancer:** Moderately condensed non-uniform **23–32 fraction schedules (58.5–67.1 Gy over 24–28 days)** strictly lower organ complication risk and blood-pool exposure by 22% at 23 fractions (98.0% posterior non-worsening), or maximize tumour control without hyperfractionated blood-dose inflation at 30–32 fractions.
- **Non-concurrent lung cancer (NSCLC):** Accelerated moderately modulated **25–29 fraction schedules (60.0–61.1 Gy over 19–24 days)** lift predicted control on real clinical CT anatomy while maintaining median organ risk near 2.2%, whereas strict organ-sparing prioritizes CHART-like 36-fraction delivery (54.0 Gy, 11.7 days).
- **Localized prostate cancer (α/β = 1.8 Gy):** Spaced moderately hypofractionated **14–19 fraction schedules (57.4–61.9 Gy over 29–42 days)** exploit low α/β, cut circulating-blood dose by 30–38%, and place two 6–10 Gy fractions inside the immunogenic priming window without triggering Trex1 suppression.
- **Clinician-blinded weekly adaptive radiotherapy:** Adaptive adjustment improves outcomes in HNSCC (+0.101), non-concurrent NSCLC (+0.085), and prostate (+0.175) with 0.0% residual guard breaches and cuts lung high-risk immune dose (> 4.0 Gy) from 20.6% to 12.9%.

By contrast, **99.9% of integer 10 Gy/week repeating weekday patterns** (including 4–2–2–1–1 Gy) fail HNSCC organ tolerance, acute oesophagitis under concurrent lung CRT forces protective de-escalation above the 10% safety cap, and intrinsic radioresistance limits glioblastoma control. Prospective physics quality-assurance studies, functional-imaging kinetic calibration, and early-phase adaptive trials are the essential next steps toward clinical translation.

---

## Acknowledgements

None.

## Declaration of Generative AI and AI-Assisted Technologies in the Manuscript Preparation Process

*Declaration of generative AI and AI-assisted technologies in the manuscript preparation process:* During the preparation of this work the authors used automated coding and editorial assistance to refactor data-analysis scripts, format reproducible tables and figures, and polish prose clarity. After using these tools, the authors independently audited all numerical results against frozen outputs, reviewed and edited the content as needed, and take full responsibility for the content of the published article.

---

## Figure Legends

- **Figure 1.** Multi-source inclusion and exclusion funnel across experimental survival data, real clinical lung and prostate CT plans, and synthetic benchmarks (**A**), paired with the unified radiobiological framework spanning the classical five Rs, emerging sixth R, and 3D organ-at-risk tolerance (**B**).
- **Figure 2.** Feasibility rates across 153,742 exhaustive schedules (**A**), binding organ-at-risk failure breakdown across all losing schedules (**B**), and head-to-head comparison of failing weekday patterns, uniform delivery, clinical benchmarks, and winning modulated regimens (**C**).
- **Figure 3.** Day-by-day modulated schedule calendars comparing OAR-sparing and max-control winners against uniform daily fractionation (dashed line) for head and neck (standard and dysphagia), lung NSCLC, and localized prostate cancer.
- **Figure 4.** Three-axis Bayesian survival-model stacking weights demonstrating validation-axis divergence (**A**) and independent posterior confirmation probabilities across 2,400 draws (**B**).
- **Figure 5.** Paired weekly adaptive versus standard uniform composite toxicity (**A**), median paired composite score gain (**B**), and real-patient CT-grounded lymphocyte-exposure reductions in lung NSCLC and prostate cancer (**C**).
- **Figure 6.** Twenty-four-hour-anchored G2/M cell-cycle redistribution lift (**A**), joint eight-tumour plus two-OAR Sobol total-order sensitivity heatmap with Morris rank concordance (**B**), and high-dose LQL-versus-LQ and active dose-rate guardrails (**C**).

---

## References

[1] Thames HD, Hendry JH. Fractionation in Radiotherapy. London: Taylor & Francis; 1987.
[2] Withers HR. Biologic basis for altered fractionation schemes. Cancer 1985;55(9 Suppl):2086-95.
[3] Tao Y, Auperin A, Blanchard P, et al. Concurrent cisplatin and dose escalation with intensity-modulated radiotherapy (IMRT) versus conventional radiotherapy for locally advanced head and neck squamous cell carcinomas (HNSCC): GORTEC 2004-01 randomized phase III trial. Radiother Oncol 2020;150:18-25. https://doi.org/10.1016/j.radonc.2020.05.021
[4] Beitler JJ, Zhang Q, Fu KK, et al. Final results of local-regional control and late toxicity of RTOG 9003: a randomized trial of altered fractionation radiation for locally advanced head and neck cancer. Int J Radiat Oncol Biol Phys 2014;89:13-20.
[5] Dearnaley D, Syndikus I, Mossop H, et al. Conventional versus hypofractionated high-dose intensity-modulated radiotherapy for prostate cancer: 5-year outcomes of the randomised, non-inferiority, phase 3 CHHiP trial. Lancet Oncol 2016;17:1047-60.
[6] Fowler JF. 21 years of biologically effective dose. Br J Radiol 2010;83:554-68.
[7] Marks LB, Yorke ED, Jackson A, et al. Use of normal tissue complication probability models in the clinic. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S10-9.
[8] Fu A, Ungun B, Xing L, Boyd S. A convex optimization approach to radiation therapy fractionation. SIAM J Optim 2019;29:1495-518.
[9] Saberian F, Ghate A, Kim M. Optimal fractionation in radiotherapy with multiple normal tissues. Math Med Biol 2016;33:211-52.
[10] Boustani J, Grapin M, Laurent PA, Apetoh L, Mirjolet C. The 6th R of radiobiology: reactivation of anti-tumor immune response. Cancers 2019;11:860.
[11] Babier A, Zhang B, Mahmood R, et al. OpenKBP: The open-access knowledge-based planning grand challenge and dataset [dataset]. Med Phys 2021;48:5549-61. https://doi.org/10.1002/mp.14845
[12] Burman C, Kutcher GJ, Emami B, Goitein M. Fitting of normal tissue tolerance data to an analytic function. Int J Radiat Oncol Biol Phys 1991;21:123-35.
[13] Christianen ME, Schilstra C, Beetz I, et al. Predictive modelling for swallowing dysfunction after primary (chemo)radiation: results of a prospective observational study. Radiother Oncol 2012;105:107-14. https://doi.org/10.1016/j.radonc.2011.08.009
[14] Kim YH, Ahn SJ, Moon SH, et al. Phase II study of dose-escalated intensity-modulated radiotherapy with concurrent chemotherapy in stage III non-small cell lung cancer (KROG 09-03). Int J Radiat Oncol Biol Phys 2023;115:873-85. https://doi.org/10.1016/j.ijrobp.2022.10.014
[15] Belderbos J, Heemsbergen W, Hoogeman M, Pengel K, Rossi M, Lebesque J. Acute esophageal toxicity in non-small cell lung cancer patients after high dose conformal radiotherapy. Radiother Oncol 2005;75:157-64. https://doi.org/10.1016/j.radonc.2005.03.021
[16] Huang EX, Bradley JD, El Naqa I, et al. Modeling the risk of radiation-induced acute esophagitis for combined Washington University and RTOG trial 93-11 lung cancer patients. Int J Radiat Oncol Biol Phys 2012;82:1674-9. https://doi.org/10.1016/j.ijrobp.2011.02.052
[17] Vogelius IR, Bentzen SM. Diminishing returns from dose escalation in prostate cancer: a systematic review and meta-analysis of α/β ratio. Int J Radiat Oncol Biol Phys 2018;100:899-908.
[18] Jin JY, Hu C, Xiao Y, et al. Higher radiation dose to the immune cells correlates with worse tumor control and overall survival in patients with stage III non-small cell lung cancer: a secondary analysis of RTOG 0617. Cancers 2021;13:6193. https://doi.org/10.3390/cancers13246193
[19] Vanpouille-Box C, Alard A, Aryankalayil MJ, et al. DNA exonuclease Trex1 regulates radiotherapy-induced tumour immunogenicity. Nat Commun 2017;8:15618. https://doi.org/10.1038/ncomms15618
[20] Brenner DJ, Hlatky LR, Hahnfeldt PJ, Hall EJ, Sachs RK. A convenient extension of the linear-quadratic model to include redistribution and reoxygenation. Int J Radiat Oncol Biol Phys 1995;32:379-90. https://doi.org/10.1016/0360-3016(95)00544-9
