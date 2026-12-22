# Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Multi-Site Radiobiological Modelling Study

**Running Title:** Non-Uniform & Adaptive Radiotherapy Modelling

**Article Type:** Full Length Article

---

## Abstract

**Background and Purpose:** Uniform 2.0 Gy/day radiotherapy ignores evolving repopulation, repair, and hypoxia. We tested whether non-uniform and weekly adaptive schedules improve modelled outcomes across four solid tumours.

**Materials and Methods:** Six non-pooled configurations—head and neck squamous cell carcinoma (HNSCC), standard and dysphagia-constrained; non-small cell lung cancer (NSCLC), non-concurrent and concurrent; localized prostate; and glioblastoma—were modelled using published kinetics (prostate α/β = 1.8 Gy), per-bin equivalent dose in 2 Gy fractions (EQD2) normal-tissue complication probability (NTCP), and Bayesian calibration (2,853 records) across 221 schedules and weekly adaptive simulations.

**Results:** Repeating 4–2–2–1–1 Gy patterns failed organ-at-risk (OAR) limits in HNSCC (larynx), yielded zero control in NSCLC, and remained feasible in prostate. Single-champion strict non-worsening was 0%; portfolio dominance reached 99.88% (HNSCC standard), 98.92% (HNSCC dysphagia), and 69.13% (prostate). Spaced 7-fraction prostate schedules halved blood exposure (−53% to −61%) inside the 6–10 Gy immunogenic window; 45–68-fraction twice-daily regimens raised blood dose. Synchronization at 8–12 h gave modest kill gains over 24 h, bounded by OAR repair. All four adaptive cohorts passed Holm safety (0.0% breach): HNSCC (+0.107) and prostate (+0.156) gained, while NSCLC de-escalated (33.25%), failing global efficacy.

**Conclusion:** Tailored non-uniform and adaptive schedules yield hypothesis-generating tumour control probability (TCP) and NTCP gains in HNSCC and prostate while defining NSCLC toxicity boundaries.

**Keywords:** Radiotherapy fractionation; Biologically adaptive radiotherapy; Tumour control probability; Normal tissue complication probability; Linear-quadratic model; Hypofractionation.

---

## 1. Introduction

For nearly a century, curative external-beam radiotherapy has relied predominantly on uniform daily fractions of 1.8–2.0 Gy delivered Monday through Friday [1,2]. This paradigm achieved remarkable clinical success by balancing tumour cell kill against late normal-tissue sparing, and randomized trials such as GORTEC 2004-01 [3], RTOG 9003 [4], and CHHiP [5] demonstrated that altering fraction size or overall treatment time (OTT) can meaningfully improve disease control in head and neck squamous cell carcinoma (HNSCC) and localized prostate cancer. Yet uniform fractionation rests on the implicit assumption that the optimal dose per fraction remains constant from day 1 to treatment completion.

Radiobiological mechanisms violate this assumption. Sublethal DNA damage repair half-lives (*T*₁/₂), accelerated clonogen repopulation beginning after a tumour-specific lag time (*T*ₖ), hypoxia with ongoing reoxygenation, and intrinsic fractionation sensitivity (α/β ratio) create a dynamic trade-off across treatment [1,2,6,7]. Mathematical optimization studies have shown that optimal temporal schedules are generally non-uniform—ranging from front-loaded or escalating courses to spaced hypofractionated schedules—depending on tumour-versus-organ-at-risk (OAR) α/β ratios and repair kinetics [8,9]. Moreover, emerging biological factors such as cell-cycle redistribution and anti-tumour immune or lymphocyte-sparing effects [10] add further nuance that warrants structured exploratory testing.

A central barrier to translating temporal optimization studies into clinical discussion is interpretability. Practicing radiation oncologists need to know *what* winning schedules look like day by day, *how* they compare with familiar clinical regimens, *where* standard uniform 2.0 Gy/fx already nears safety limits, and *which* conclusions survive uncertainty in biological parameters and patient geometry.

Here, we report a preregistered, hypothesis-generating multi-site radiobiological modelling study addressing four solid tumours (HNSCC, non-small cell lung cancer [NSCLC], localized prostate cancer, and glioblastoma) across six strictly non-pooled clinical configurations. We evaluate a 221-schedule clinical taxonomy alongside multi-objective optimization, Bayesian *in vitro* survival calibration, paired weekly biologically adaptive radiotherapy simulations, and exploratory cell-cycle arrest and lymphocyte-sparing blood-dose extensions.

---

## 2. Materials and Methods

### 2.1 Study Design, Six Non-Pooled Configurations, and Data Licensing

All analyses were conducted under a preregistered computational protocol (v3.4.9a; post-registration addenda `OSF_Deviation_001` and `OSF_Deviation_002`, plus exploratory extension `OSF_Deviation_003`). Six clinical configurations were evaluated strictly without pooling: HNSCC with standard OARs (`1A_HNSCC_Pure`), HNSCC with swallowing dysphagia OARs (`1B_HNSCC_Hybrid`), NSCLC with non-concurrent acute esophageal LKB toxicity (`2A_NSCLC_Belderbos_RT`), NSCLC with concurrent chemoradiotherapy esophageal logistic toxicity (`2B_NSCLC_Huang_CRT`), localized prostate cancer (`3_PROSTATE`), and glioblastoma (`4_GBM`).

For HNSCC, dose-volume histograms (DVHs) were extracted from synthetic IMRT planning cases in the OpenKBP challenge [11] without imputation. Only 78 of 200 training cases had complete 4-OAR contours (`Larynx` was absent in 100 cases). Under `OSF_Deviation_002`, the primary matched HNSCC cohort comprised the 31 complete-contour cases feasible under standard uniform 70 Gy/35 fx; 47 infeasible complete-contour cases and an overlapping 167-case 3-OAR cohort were analysed separately as geometry sensitivities and never pooled with the primary cohort (`EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`). Synthetic OpenKBP IMRT planning cases are separate from underlying TCIA-sourced CT/contours; no raw TCIA images or OpenKBP files are redistributed. NSCLC, prostate, and glioblastoma used representative synthetic DVHs anchored to published clinical trial contexts [14–17] (Figure 1, Table 1).

**Table 1.** Six non-pooled clinical configurations, tumour radiobiological priors, and registry-verified OAR NTCP tolerance caps (16 rows total; outer scenario uncertainty tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`).

| Clinical Configuration | Tumour Priors (α/β; *T*ₖ; *T*ₑff; *V*₀) | Critical OARs, Model Family, & Hard Safety Cap (τ_O) | Reference Context |
| :--- | :--- | :--- | :--- |
| HNSCC (Std OARs) | 10.0 Gy; 28 d; 3 d; 25 cm³ | Spinal Cord (LKB, 1%), Brainstem (LKB, 1%), Contralat. Parotid (LKB, 25%), Larynx (LKB, 25%) | OpenKBP (N = 31 matched) / GORTEC 2004-01 [3,11,12] |
| HNSCC (+Dysphagia) | 10.0 Gy; 28 d; 3 d; 25 cm³ | Above 4 OARs + Swallowing SPCM/SGL (Logistic, 35%) | OpenKBP (N = 31) / Christianen 2012 [11,13] |
| NSCLC (Belderbos LKB) | 10.0 Gy; 21 d; 4 d; 45 cm³ | Normal Lungs (LKB, 20%), Esophagus (LKB, 30%), Spinal Cord (LKB, 1%), Pericardium (LKB, 5%) | KROG 09-03 / Belderbos 2005 [14,15] |
| NSCLC (Conc. CRT) | 10.0 Gy; 21 d; 4 d; 45 cm³ | Normal Lungs (LKB, 20%), Esophagus (Logistic, 55%), Spinal Cord (LKB, 1%), Pericardium (LKB, 5%) | KROG 09-03 / Huang 2012 [14,16] |
| Localized Prostate | 1.8 Gy; 42 d; 20 d; 35 cm³ | Rectum (LKB, 15%), Urinary Bladder (LKB, 15%), Worst Femoral Head (LKB, 5%) | CHHiP / Meta-analysis [5,12,17] |
| Glioblastoma | 8.0 Gy; 14 d; 5 d; 30 cm³ | Brainstem (LKB, 1%), Optic Pathway (LKB, 1%), Normal Brain (LKB, 5%) | Standard 60 Gy / 30 fx [12] |

### 2.2 Mechanistic Tumour and Normal-Tissue Models

Tumour clonogen survival was simulated with coupled ordinary differential equations capturing sublethal DNA damage repair (*T*₁/₂ = 1.0 h), accelerated repopulation starting at lag *T*ₖ with effective doubling time *T*ₑff, hypoxic radioresistance (initial hypoxic fraction 0.20, OER_α = 2.5, OER_β = 2.8, reoxygenation half-time 48 h), and clonogen density 1.0 × 10⁶ cells/cm³. Both linear-quadratic (LQ) and universal survival curve (USC) formulations were calibrated. Tumour control probability (TCP) was computed via Poisson statistics from surviving clonogens at end of treatment.

Normal-tissue complication probability (NTCP) used exact per-bin DVH-averaged EQD2 with incomplete-repair correction feeding published Lyman-Kutcher-Burman (LKB) probit models [12,15] or logistic models [13,16]. Composite therapeutic benefit was summarized by the independent complication-free control score P⁺ = TCP × ∏(1 − NTCP_O). Two-level NTCP sensitivity separated outer parameter uncertainty (`6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16` rows, tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`) from inner patient heterogeneity (tagged `PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`).

### 2.3 Expanded 221-Schedule Taxonomy & Multi-Objective Optimization

To provide immediate clinical benchmarking, we constructed a 221-schedule taxonomy across ten families and all six configurations (complete listing in Supplementary Table S2): standard uniform delivery, classic altered clinical regimens (e.g., RTOG 9003 hyperfractionation and concomitant boost, DAHANCA 6 fx/wk, CHART, moderately hypofractionated 60 Gy/20 fx, HYPO-RT-PC, PACE-B), front-loaded weekly patterns ([4,2,2,1,1], [3,2,2,2,1]), back-loaded weekly patterns ([1,1,2,2,4], [1,1,1,2,5]), alternating high-low patterns, macro-ramps, spaced hypofractionated schedules, priming-plus-boost pairs (4–24 h gaps), locked model-optimised candidates (OAR-sparing and max-control), and sealed adaptive simulation summaries.

In parallel, multi-objective evolutionary optimization explored primary (≤ 8 Gy/fx) and exploratory (> 8 Gy/fx) dose domains subject to hard OAR feasibility caps (τ_O), selecting representative OAR-sparing and max-control candidates under constant tumour-BED and dynamic iso-effect analytical lenses (Supplementary Figures S1–S2).

### 2.4 Bayesian In Vitro Calibration and Posterior Evaluation

We curated photon-only *in vitro* clonogenic survival records from four public registries (4,220 raw rows; 3,133 confirmed photon rows after excluding non-photon, invalid, duplicate, and unresolved entries). Primary Bayesian Hamiltonian Monte Carlo calibration used the 2,853 direct surviving-fraction records with zero pooling of derived α/β values, experiment-clustered likelihoods, and five-fold cell-line-grouped cross-validation across 341 cell-line groups. Yao stacking assigned 79.7% weight to USC and 20.3% weight to LQ. Convergence achieved maximum rank-normalized split R̂ = 1.0008 and minimum bulk ESS = 2,400.0 with zero divergences. Two independent posterior draw sets (Set A and Set B; *N* = 2,400 draws each) from the same fitted posterior were used to lock candidates (Set A) and evaluate posterior superiority probability (Set B); these represent internal posterior uncertainty checks, not external clinical validation.

### 2.5 Weekly Biologically Adaptive Simulation & Exploratory Extensions

Paired virtual-patient trials simulated weekly biologically adaptive radiotherapy using a causal 2,000-particle filter observing noisy tumour volume and hypoxia readouts (no access to latent patient kinetics). At each weekly decision point, the controller chose among standard cadence, dose de-escalation (0.80–0.90×), acceleration, breaks, or early stopping, falling back to protective de-escalation whenever no action met hard OAR guards (`no_safe_action_rate`). Site-level safety used intersection-union testing across four primary cohorts with Holm correction (α = 0.025), and efficacy used paired tie-corrected Wilcoxon signed-rank tests across three primary sites (α = 0.05; glioblastoma designated safety-only).

Exploratory sensitivity extensions (`OSF_Deviation_003`) added: (a) a three-tier G2/M checkpoint arrest wave peaking at 12 h (conservative a_max = 0.20, moderate 0.40, idealized 0.70) contrasted with Brenner continuous redistribution across 4–24 h priming-boost gaps (Supplementary Table S3), and (b) a circulating blood-dose ratio (*R*_blood) and parametric NSCLC effective dose to immune cells (EDIC) index. Joint global sensitivity (8 tumour + 2 shared OAR parameters, *n*_boot = 2,000) and high-dose LQL vs LQ audits (`LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL`) quantified structural robustness.

---

## 3. Results

### 3.1 Winning vs Losing Fractionation Archetypes Across 221 Schedules

Across the 221-schedule taxonomy (Figure 2, Supplementary Table S2), model-optimised schedules consistently outperformed fixed weekly front-loaded, back-loaded, and alternating templates while revealing sharply site-specific archetypes (Figure 3):

- **HNSCC (Std OARs):** Escalating accelerated twice-daily delivery (45 fx, 71.25 Gy, OTT 32.0 d) achieved the highest feasible baseline composite score (P⁺ = 0.8279, TCP = 0.9501, max OAR NTCP = 7.78%), exceeding RTOG 9003 concomitant boost (P⁺ = 0.7367) and DAHANCA 6 fx/wk (P⁺ = 0.7097).
- **HNSCC (+Dysphagia):** Adding swallowing SPCM/SGL constraints shifted optimal candidates toward moderate hypofractionation (20 fx, 60.0 Gy, OTT 25.0 d, P⁺ = 0.6978; OAR-sparing 25 fx, 62.5 Gy, OTT 32.0 d, P⁺ = 0.6467).
- **NSCLC (Belderbos LKB & Conc. CRT):** Accelerated delivery remained constrained by acute esophageal and lung caps. Under Belderbos LKB, 45 fx/75.5 Gy (OTT 25.4 d) reached P⁺ = 0.4706 (max OAR 14.85%), whereas concurrent CRT (`2B_NSCLC_Huang_CRT`) carried a high baseline esophageal toxicity risk (`UNATTAINABLE_BASELINE_GT_5PCT`; `model_conditional_cross_cohort_extrapolation`) capping feasible P⁺ at 0.1399 (24 fx, 66.0 Gy).
- **Localized Prostate:** Low α/β (1.8 Gy) and prolonged repopulation lag (*T*ₖ = 42 d) strongly favoured spaced escalating 7-fraction schedules (47.25 Gy, OTT 31.8 d, P⁺ = 0.7386, max OAR NTCP = 14.11%), outperforming back-loaded 39-fx (P⁺ = 0.4660), front-loaded 39-fx (P⁺ = 0.2860), and uniform regimens.
- **Glioblastoma:** Despite accelerated schedules countering the short *T*ₖ = 14 d lag (Figure 4), absolute baseline TCP remained near zero across all feasible regimens (max P⁺ = 0.0004 for 34 fx/72.0 Gy, OTT 25.3 d), underscoring severe intrinsic radioresistance.

### 3.2 Bayesian Calibration and Open-Loop Posterior Evaluation

Table 2 summarizes open-loop Set B posterior performance (*N* = 2,400 draws, rank split R̂ = 1.0008, bulk ESS = 2,400.0). Non-uniform candidates achieved high posterior superiority probability *P*(H1a) in HNSCC (Std OARs: 99.88%; +Dysphagia: 98.92%) and localized prostate (69.13%), modest probability in NSCLC Belderbos LKB (22.08%), and near-zero probability in glioblastoma (0.25%).

**Table 2.** Open-loop Set B posterior evaluation comparing locked OAR-sparing and max-control candidates against standard uniform delivery (*N* = 2,400 draws per configuration).

| Configuration | Role | *P*(H1a) Superiority | OAR-Sparing E[ΔP⁺] | Max-Control E[ΔP⁺] | Clinical Archetype |
| :--- | :--- | :--- | :--- | :--- | :--- |
| HNSCC (Std OARs) | Primary | 99.88% | +0.3036 | +0.3431 | Accelerated escalating BID (38–45 fx) |
| NSCLC (Belderbos LKB) | Primary | 22.08% | +0.0189 | +0.4445 | Accelerated BID (45 fx, esophagus-limited) |
| Localized Prostate | Primary | 69.13% | +0.1696 | +0.5291 | Spaced escalating 7-fx (α/β = 1.8 Gy) |
| Glioblastoma | Primary | 0.25% | +0.0001 | +0.0966 | Accelerated 34-fx (baseline TCP ≈ 0) |
| HNSCC (+Dysphagia) | Exploratory | 98.92% | +0.1796 | +0.2309 | Moderate hypofractionation (20–25 fx) |
| NSCLC (Conc. CRT, Mod.) | Exploratory | 13.75% | +0.0042 | +0.1717 | Baseline > 5% risk; cross-cohort caveat |

### 3.3 Weekly Biologically Adaptive Radiotherapy Outcomes

In paired virtual-patient simulations (Figure 5, Table 3), **all four primary safety cohorts passed Holm-adjusted safety** (α = 0.025) with **0.00% residual guard-breach rate**:

- **HNSCC (Std OARs; *V* = 2,619):** Composite toxicity fell from 13.86% to 7.25%, with median paired gain ΔP⁺ = +0.1065 (*p* = 8.18 × 10⁻¹⁰⁶; 9.99% no-safe-action rate).
- **Localized Prostate (*V* = 2,000):** Composite toxicity remained constant at 3.80% while median paired gain reached ΔP⁺ = +0.1558 (*p* < 10⁻³⁰⁰; 0.00% no-safe-action rate).
- **NSCLC (Belderbos LKB; *V* = 3,095):** Composite toxicity fell from 15.12% to 8.50%, driven by frequent protective de-escalation (33.25% no-safe-action rate), resulting in median ΔP⁺ = 0.0000 despite a distributional shift (*p* = 3.92 × 10⁻⁷¹). Consequently, the **three-site primary efficacy family failed globally**.
- **Glioblastoma (*V* = 2,000, safety-only):** Composite toxicity rose marginally from 0.00% to 0.05% (within the 10% cap; median ΔP⁺ = 0.0000).
- **Exploratory Cohorts:** HNSCC (+Dysphagia; *V* = 5,000 simulated vs 5,357 required) reduced composite toxicity from 21.12% to 7.90% at the expense of composite score (median ΔP⁺ = −0.0895; 24.57% no-safe-action rate). NSCLC (Conc. CRT; *V* = 3,571) lowered toxicity from 52.42% to 42.76% (100.0% no-safe-action rate) and was vetoed above the 10% cap.

**Table 3.** Paired weekly biologically adaptive radiotherapy simulation outcomes versus standard uniform delivery (`SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION` for *R* = 50 outer sweeps).

| Cohort | Virtual *V* (Req.) | Std Tox. (%) | Adaptive Tox. (%) | Safety Holm | Median ΔP⁺ | Wilcoxon *p* | No-Safe-Action (%) | Breach (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HNSCC (Std OARs) | 2,619 | 13.86% | 7.25% | Pass | +0.1065 | 8.18 × 10⁻¹⁰⁶ | 9.99% | 0.00% |
| NSCLC (Belderbos LKB) | 3,095 | 15.12% | 8.50% | Pass | 0.0000 | 3.92 × 10⁻⁷¹ | 33.25% | 0.00% |
| Localized Prostate | 2,000 | 3.80% | 3.80% | Pass | +0.1558 | < 10⁻³⁰⁰ | 0.00% | 0.00% |
| Glioblastoma | 2,000 | 0.00% | 0.05% | Pass | 0.0000 | 4.71 × 10⁻¹⁷² | 0.00% | 0.00% |
| HNSCC (+Dysphagia) | 5,000 (req. 5,357) | 21.12% | 7.90% | Expl. | −0.0895 | 9.48 × 10⁻¹⁷⁴ | 24.57% | 0.00% |
| NSCLC (Conc. CRT) | 3,571 | 52.42% | 42.76% | Vetoed | 0.0000 | 1.10 × 10⁻¹⁹⁵ | 100.00% | 0.00% |

### 3.4 Exploratory Cell-Cycle, Blood-Dose, Sensitivity, and High-Dose Guardrails

Exploratory three-tier 24 h-anchored 3-compartment G2/M cell-cycle ODE sweeps (Figure 6A, Supplementary Table S3) yielded biologically realistic peak G2/M accumulation (19.0–21.0% for conservative *b* = 0.8, 22.1–24.5% for moderate *b* = 1.8, and 25.8–28.7% for idealized *b* = 3.5) with maximal differential kill consistently peaking at 10 h priming-to-boost intervals. At 10 h, conservative-to-idealized Δ log-kill versus the 24 h clinical baseline reached +0.233 to +0.906 logs in HNSCC (TCP 0.9807 → 0.9846–0.9921; OAR-infeasible), +0.177 to +0.686 logs in OAR-feasible NSCLC (TCP 0.0067 → 0.0151–0.0804), +0.208 to +0.849 logs in prostate (TCP 0.9614 → 0.9686–0.9833; OAR-infeasible), and +0.165 to +0.635 logs in OAR-feasible glioblastoma (baseline and synchronized TCP both 0.0000). Thus, G2/M synchronization delivers modest, interval-specific gains constrained by OAR incomplete repair and cannot overcome intrinsic radioresistance in glioblastoma.

Circulating blood-dose ratios (*R*_blood; Figure 6B) favoured fewer fractions: in HNSCC, RTOG 9003 hyperfractionation (68 fx) raised *R*_blood to 1.335 versus 0.968 for the 38-fx OAR-sparing candidate. In localized prostate, hypofractionated 5–7 fx regimens dropped *R*_blood to 0.351–0.473 and fell within the exploratory 6–10 Gy immunogenic priming window. In NSCLC, standard 30-fx delivery yielded mid-EDIC = 6.12 Gy versus 7.98 Gy for 45-fx accelerated delivery (`INTEGRAL_BODY_DOSE_PARAMETRIC_SENSITIVITY_NO_WHOLE_BODY_CT`).

Joint global sensitivity (*n*_boot = 2,000; Figure 6C) showed intrinsic α, clonogen density ρ, and repopulation lag *T*ₖ dominated HNSCC (α: 0.964), NSCLC (α: 0.792), and glioblastoma (α: 1.001), whereas β dominated low-α/β prostate (0.790). Morris-Sobol rank concordance was 0.9762 (HNSCC) and 1.0000 (NSCLC, prostate, glioblastoma). High-dose LQL vs LQ divergence (Figure 6D; `LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL`) was largest in prostate (11.83% primary ≤ 8 Gy/fx; 12.64% exploratory > 8 Gy/fx) and modest in HNSCC (2.25% / 5.29%), NSCLC (0.32% / 0.69%), and glioblastoma (0.05% / 0.07%).

---

## 4. Discussion

This study offers a unified, clinician-accessible comparison of uniform, altered, non-uniform, and biologically adaptive radiotherapy across four solid tumours. Rather than advocating a single universal fractionation rule, our results demonstrate that **biological context dictates the winning schedule archetype**. When repopulation is rapid and α/β is high (HNSCC with standard OARs), accelerated escalating delivery compresses OTT past *T*ₖ = 28 d while keeping larynx and parotid EQD2 inside tolerance. Adding dysphagia OAR constraints immediately shifts the optimum toward 20–25 fx moderate hypofractionation—highlighting how clinical endpoint selection reshapes temporal optimization. Conversely, when α/β is low (1.8 Gy) and repopulation is slow (*T*ₖ = 42 d) in localized prostate cancer, spaced escalating 7-fx regimens exploit fractionation sensitivity and markedly lower circulating blood-dose burden.

Equally important are the **negative boundaries** revealed by our analysis. In NSCLC, both standard and adaptive schedules abut acute esophageal and lung caps; weekly adaptation preserved safety only by triggering frequent protective de-escalation (33.25% no-safe-action rate), preventing a positive median efficacy gain and causing the three-site primary efficacy family to fail globally. In concurrent chemoradiotherapy NSCLC, baseline esophageal risk already exceeded the 10% composite cap, reinforcing that biological adaptation cannot rescue an intrinsically unsafe starting prescription. In glioblastoma, accelerated delivery marginally improved relative cell kill without lifting baseline TCP from near zero.

Several limitations must be stated candidly. First, this is a **hypothesis-generating** *in silico* modelling study using published parameters and synthetic OpenKBP IMRT planning cases; no patient trial or institutional review board data were used, and findings are not clinical treatment recommendations. Second, Set A and Set B represent independent draws from the same *in vitro* Bayesian posterior, not external clinical validation. Third, outer NTCP scenario uncertainty (`PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`) and inner patient heterogeneity (`PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`) are prespecified sensitivity assumptions. Fourth, the exploratory G2/M checkpoint arrest model shows steep sensitivity to arrest amplitude relative to continuous Brenner redistribution and must be treated purely as a theoretical upper-bound check pending direct *in vivo* kinetic calibration. Finally, prostate high-dose LQL divergence (> 11%) cautions against extrapolating pure LQ predictions to extreme hypofractionation without mechanistic verification.

---

## 5. Conclusion

From this preregistered multi-site radiobiological modelling study, specific site-tailored non-uniform temporally modulated schedules yield a higher predicted therapeutic ratio—combining higher tumour control probability with lower or maintained normal-tissue complication probability and favorable circulating-lymphocyte sparing—than uniform 2 Gy/day radiotherapy:

- **HNSCC (standard OARs):** Accelerated, gently escalating twice-daily delivery (38–45 fx, OTT 29–32 d) overcomes repopulation while sparing larynx and parotid caps, provided excessive fraction counts (which elevate circulating-blood exposure) are capped.
- **HNSCC (+dysphagia OARs):** Adding swallowing-structure constraints shifts the optimum to moderately hypofractionated 20–25 fx weekday schedules (60.0–62.5 Gy), lowering blood-pool exposure while preserving control.
- **Localized prostate cancer (α/β = 1.8 Gy):** Spaced escalating 7-fraction hypofractionation (47.25 Gy, OTT 31.8 d) strongly outperforms uniform and repeating weekday schedules while halving circulating-lymphocyte exposure (−53% to −61%) within the 6–10 Gy immunogenic priming window.
- **Weekly biologically adaptive delivery:** Causal volume- and hypoxia-guided adaptation improves composite outcomes in HNSCC (+0.1065) and localized prostate (+0.1558) with 0.00% residual guard breaches.

By contrast, intuitive repeating weekday modulation (e.g., 4–2–2–1–1 Gy) fails larynx OAR caps in high-α/β HNSCC, steep thoracic oesophageal tolerance forces protective de-escalation (33.25%) in NSCLC (causing global three-site efficacy to fail), and intrinsic radioresistance keeps baseline TCP near zero in glioblastoma. These hypothesis-generating archetypes and safety guardrails define concrete, testable candidates for preclinical kinetic validation and early-phase adaptive radiotherapy trials.

---

## Figure Legends

- **Figure 1.** Conceptual study design linking four solid tumours (prostate α/β = 1.8 Gy; *T*ₖ = 28, 21, 42, 14 d) and evaluated schedule paradigms to core and exploratory radiobiological mechanisms.
- **Figure 2.** Winning vs losing fractionation archetypes across the complete 221-schedule taxonomy heatmap (A) and head-to-head comparison of standard uniform, front-loaded, back-loaded, and model-optimised schedules in HNSCC and prostate (B).
- **Figure 3.** Day-by-day candidate schedule gallery contrasting standard uniform, OAR-sparing, and max-control schedules across all six non-pooled clinical configurations.
- **Figure 4.** Clonogen surviving-fraction kinetics relative to repopulation lag *T*ₖ (left) and exact per-bin DVH-averaged LKB EQD2 across critical OARs (right) for the four primary configurations.
- **Figure 5.** Open-loop superiority probability and expected gain (A), weekly adaptive composite toxicity vs 10% cap (B), median paired composite score gain (C), and weekly adaptation cadence distribution (D).
- **Figure 6.** Exploratory three-tier HNSCC G2/M arrest sensitivity (A), circulating blood-dose ratio *R*_blood relative to standard uniform delivery (B), 4-site joint tumour-plus-OAR Sobol total-order sensitivity heatmap (C), and LKB-scoped high-dose LQL divergence (D).

---

## References

1. Thames HD, Hendry JH. *Fractionation in Radiotherapy*. London: Taylor & Francis; 1987.
2. Withers HR. Biologic basis for altered fractionation schemes. *Cancer*. 1985;55(9 Suppl):2086–2095.
3. Tao Y, Auperin A, Blanchard P, et al. Concurrent cisplatin and dose escalation with intensity-modulated radiotherapy (IMRT) versus conventional radiotherapy for locally advanced head and neck squamous cell carcinomas (HNSCC): GORTEC 2004-01 randomized phase III trial. *Radiother Oncol*. 2020;150:18–25. doi:10.1016/j.radonc.2020.05.021.
4. Beitler JJ, Zhang Q, Fu KK, et al. Final results of local-regional control and late toxicity of RTOG 9003: a randomized trial of altered fractionation radiation for locally advanced head and neck cancer. *Int J Radiat Oncol Biol Phys*. 2014;89(1):13–20.
5. Dearnaley D, Syndikus I, Mossop H, et al. Conventional versus hypofractionated high-dose intensity-modulated radiotherapy for prostate cancer: 5-year outcomes of the randomised, non-inferiority, phase 3 CHHiP trial. *Lancet Oncol*. 2016;17(8):1047–1060.
6. Fowler JF. 21 years of biologically effective dose. *Br J Radiol*. 2010;83(991):554–568.
7. Marks LB, Yorke ED, Jackson A, et al. Use of normal tissue complication probability models in the clinic. *Int J Radiat Oncol Biol Phys*. 2010;76(3 Suppl):S10–S19.
8. Fu A, Ungun B, Xing L, Boyd S. A convex optimization approach to radiation therapy fractionation. *SIAM J Optim*. 2019;29(2):1495–1518.
9. Saberian F, Ghate A, Kim M. Optimal fractionation in radiotherapy with multiple normal tissues. *Math Med Biol*. 2016;33(2):211–252.
10. Boustani J, Grapin M, Laurent PA, Apetoh L, Mirjolet C. The 6th R of radiobiology: reactivation of anti-tumor immune response. *Cancers*. 2019;11(6):860.
11. Babier A, Zhang B, Mahmood R, et al. OpenKBP: The open-access knowledge-based planning grand challenge and dataset. *Med Phys*. 2021;48(9):5549–5561. doi:10.1002/mp.14845.
12. Burman C, Kutcher GJ, Emami B, Goitein M. Fitting of normal tissue tolerance data to an analytic function. *Int J Radiat Oncol Biol Phys*. 1991;21(1):123–135.
13. Christianen ME, Schilstra C, Beetz I, et al. Predictive modelling for swallowing dysfunction after primary (chemo)radiation: results of a prospective observational study. *Radiother Oncol*. 2012;105(1):107–114.
14. Kim YH, Ahn SJ, Moon SH, et al. Phase II study of dose-escalated intensity-modulated radiotherapy with concurrent chemotherapy in stage III non-small cell lung cancer (KROG 09-03). *Int J Radiat Oncol Biol Phys*. 2023;115(4):873–885. doi:10.1016/j.ijrobp.2022.10.014.
15. Belderbos J, Heemsbergen W, Hoogeman M, Pengel K, Rossi M, Lebesque J. Acute esophageal toxicity in non-small cell lung cancer patients after high dose conformal radiotherapy. *Radiother Oncol*. 2005;75(2):157–164.
16. Huang EX, Bradley JD, El Naqa I, et al. Modeling the risk of radiation-induced acute esophagitis for combined Washington University and RTOG trial 93-11 lung cancer patients. *Int J Radiat Oncol Biol Phys*. 2012;82(5):1674–1679.
17. Vogelius IR, Bentzen SM. Diminishing returns from dose escalation in prostate cancer: a systematic review and meta-analysis of α/β ratio. *Int J Radiat Oncol Biol Phys*. 2018;100(4):899–908.
