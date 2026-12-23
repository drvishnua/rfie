# Supplementary Material — Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours

## Section S1. Protocol Preregistration and Timestamped Amendment Trail

The original registered pilot protocol specified initial safety thresholds, synthetic cohort structures, and original multiplicity families prior to data ingestion. Subsequent changes occurred post-registration and are tracked transparently across Deviations 001 (*N* ≥ 100 to 78 complete 4-OAR cases post-ingestion), 002 (primary HNSCC restriction to 31 baseline-feasible anatomies), and 003 (post-registration real-CT anatomy-clustered redesign replacing the historical synthetic allocation):

| Amendment / Decision | Scope | Key Change / Quantitative Impact |
| --- | --- | --- |
| Amendment 1 (OpenKBP *N*_min shortfall) | HNSCC 4-OAR contour completeness | Preregistered target *N* ≥ 100 failed (`78/200` training cases complete for all 4 OARs without imputation); amended to *N* = 78, with overlapping 3-OAR sensitivity (*n* = 167, `128` baseline-feasible; never pooled). |
| Amendment 2 (Matched feasible primary stratum) | HNSCC primary baseline feasibility | Primary paired evaluation restricted to `31` baseline-feasible 4-OAR cases (`47` baseline-infeasible 4-OAR cases excluded from primary stratum; primary findings do not claim to rescue those `47` anatomies). |
| Amendment 3 (Source-paper dating & PMID–DOI merge) | *In vitro* calibration (2,853 direct SF) | Recovered verified source-paper years for `2,568` rows (`285` CLARIFi held separately as compilation-dated sensitivity). Frozen NCBI PubMed PMID–DOI crosswalk resolved `429/471` Matsui PMIDs (`42` without indexed DOI; `3` cross-registry collisions totalling `51` rows, all in ≤ 2013 training). Protocol A (`1,960/608`, `509` canonical source-paper clusters) unchanged; Protocol C (`509` source-paper clusters + `1` CLARIFi compilation cluster [`285` rows, `10.5281/zenodo.20710748`] = **`510` canonical clusters** / `513` raw DOIs across all `2,853` direct-SF rows) and all downstream Phase 4A/4B/5 runs freshly regenerated on the merged crosswalk. |
| Amendment 4 (Real clinical CT & two-tier DICOM QC) | PortPy.AI / TCIA NSCLC & prostate | Incorporated `96` aligned NSCLC plans (`96` RT feasible; `91` CRT feasible subset, `5` CRT infeasible) and `115` localised prostate plans. Tier 1: `263/263` cached RTDOSE grids passed non-empty UID, header, and 3D CT-vs-RTDOSE bbox overlap (min `88.6%`, median `94.1%`, `0` missing CT metadata). Tier 2: `211/211` ingested complete-OAR plans passed ≥ 99% ROI containment (`≤ 1.0%` out-of-grid voxels). Missing HDF5 CT UID retained as provenance limitation. |
| Amendment 5 (24-h dark-gap ref. & hard EDIC stop) | G2/M ODE, adaptive MPC, & statistics | Log-space anchoring of the 24-hour inter-fraction dark-gap-referenced G2/M ODE (`≥ 4.0 h` gap, `≥ 4.0 d` duration); hard non-bypassable EDIC `EARLY_STOP` halt; blind nominal-OAR-susceptibility correlated-copula guard with post-hoc adverse-RE stress audit; exact Sign & 10,000-rep paired permutation tests supplementing Wilcoxon; pure anatomy-clustered Holm across `3` multi-patient cohorts (`GBM N = 3` separated as not cluster-testable); true six-versus-five-fractions-weekly DAHANCA comparators. |
| Amendment 6 (Post-registration redesign — `OSF_Deviation_003`) | Level-2 real-CT & anatomy-clustered redesign | Formally records this post-registration redesign descending from historical protocol `v3.4.9a` (archived `667/668/665` synthetic Tier-B pilot): replaced Tier-B NSCLC/prostate archetypes with unstratified (`G = 1`) real MSKCC PortPy CT plans (`N = 96` NSCLC, `N = 115` prostate); elevated unique CT anatomy (`N = 31 / 96 / 115`) as primary inferential unit; reclassified variable-`V` (`2,000–5,000`) VP outputs as secondary simulation-conditional operating characteristics (not reproducing `667/668/665`); and explicitly separated controller hard serial guard (`≤ min[0.005, NTCP_std + 0.002]`), primary anatomy-level **absolute `0.5%` (`0.005`) serial-organ event-rate veto**, and historical `v3.4.9a` relative `Δserial` margin (`+0.010` NI / `+0.005` point-estimate). Because the frozen open-science registration snapshot is read-only for file uploads, Deviation 003 is documented internally and submitted externally via a plain-text **OSF Registration Update** referencing the archived Zenodo software release and SHA-256 hashes (not prospectively preregistered). |

## Section S2. Complete Mathematical Formulations and Adaptive Controller Specification

Every equation, unit, prior, and hyperparameter below matches the active implementation verbatim. Zero literal LaTeX markup is used.

### S2.1 Symbol and Units Table

| Symbol | Definition | Units |
| --- | --- | --- |
| *d*ᵢ | Absorbed physical dose delivered in fraction *i* (*i* = 1, …, *n*) | Gy |
| *t*ᵢ | Beam-on start time of fraction *i* (monotonically non-decreasing) | h |
| *Ḋ*ᵢ | Average beam-on active dose rate for fraction *i* (*Ḋ*ᵢ > 0) | Gy/h |
| τᵢ = *d*ᵢ / *Ḋ*ᵢ | Active beam-on duration of fraction *i* | h |
| Δ*t*_gap,*i* = *t*ᵢ − (*t*ᵢ₋₁ + τᵢ₋₁) | End-to-start inter-fraction dark gap (Δ*t*_gap,*i* ≥ 0; ≥ 4.0 h base, ≥ 6.0 h accelerated) | h |
| OTT = (*t*ₙ + τₙ − *t*₁) / 24 | Overall treatment time including weekends, breaks, and final beam-on duration τₙ | d |
| α, β | Linear and quadratic radiosensitivity coefficients (α/β = ρ) | Gy⁻¹, Gy⁻² |
| *T*₁/₂, μ = ln(2) / *T*₁/₂ | Sublethal damage repair half-time and exponential repair rate | h, h⁻¹ |
| *s*_O,*k*, *v*_O,*k* | Baseline normalised 20-bin OAR DVH dose scale (relative to median PTV dose) and volume fraction (Σ*v*_O,*k* = 1) | dimensionless |
| *N*_S, *N*_R, *N*_H, *N*_D | Radiosensitive, radioresistant, hypoxic viable clonogens, and doomed clearing cells | cells |
| *V*_true(*t*) | Decoupled macroscopic tumour volume (stromal + viable + η_D doomed compartments) | cm³ |
| EDIC | Effective dose to circulating immune cells (dose-surrogate exposure metric) | Gy |

### S2.2 Exact Finite-Pulse Markovian Lea–Catcheside Incomplete Repair

For any tissue or tumour compartment with repair rate μ = ln(2)/*T*₁/₂, define the dimensionless beam-on duration *x*ᵢ = μτᵢ. The intra-fraction Lea–Catcheside factor *g*(*x*) and carry-over factor φ(*x*) are evaluated identically in `float64` with Taylor guards preventing catastrophic cancellation:

- φ(*x*) = (1 − *e*⁻ˣ) / *x*, switching for |*x*| < 10⁻³ (`float64`; 0.08 in `float32`) to 1 − *x*/2 + *x*²/6 − *x*³/24 + *x*⁴/120 − *x*⁵/720.
- *g*(*x*) = 2(*x* − 1 + *e*⁻ˣ) / *x*², switching for |*x*| < 0.05 (`float64`; 0.08 in `float32`) to 1 − *x*/3 + *x*²/12 − *x*³/60 + *x*⁴/360 − *x*⁵/2520 + *x*⁶/20160 − *x*⁷/181440.

Maintaining the Markovian pre-fraction unrepaired-damage state *M*_pre,1 = 0, the *O*(*n*) recursion for each active fraction *i* = 1, …, *n* is:

- *M*_pre,*i* = *M*(*t*ᵢ₋₁⁺) · exp(−μ · max(0, *t*ᵢ − [*t*ᵢ₋₁ + τᵢ₋₁]))
- *q*_eff,*i* = *g*(*x*ᵢ) · *d*ᵢ² + 2 *d*ᵢ · φ(*x*ᵢ) · *M*_pre,*i*
- *M*(*t*ᵢ⁺) = *M*_pre,*i* · *e*⁻ˣⁱ + *d*ᵢ · φ(*x*ᵢ)
- *Q*_eff = Σᵢ₌₁ⁿ *q*_eff,*i*   (units: Gy²)
- BED = Σᵢ₌₁ⁿ *d*ᵢ + *Q*_eff / (α/β)   (units: Gy)

Zero-import independent cross-checks across five real lung CT plans and two schedules (uniform standard and 29-fraction non-uniform) matched the core implementation to max |ΔNTCP| = 3.89 × 10⁻¹⁶ with contiguous-pulse collapse error 0.0.

### S2.3 Survival Calibration Models, Priors, Experiment-Clustered Likelihood, and Stacking

All four dose-survival models were fitted exclusively to direct surviving-fraction (SF) measurements (*y* = −ln SF) with parameter vector θ = (ln α, ln β, *z*_extra, ln σ_obs, ln τ_exp), where α = exp(θ₀) (Gy⁻¹), β = exp(θ₁) (Gy⁻²), σ_obs = exp(θ₃), and τ_exp = exp(θ₄):

1. **LQ:** −ln SF(*d*) = α*d* + β*d*²   (*z*_extra inactive).
2. **LQL:** −ln SF(*d*) = α*d* + β · *g*_LQL(δ*d*) · *d*², where δ = exp(*z*_extra) and *g*_LQL(*x*) = 2(*x* − 1 + *e*⁻ˣ)/*x*² (with Taylor expansion 1 − *x*/3 + *x*²/12 for *x* < 10⁻⁴).
3. **USC:** With transition dose *d*_T = 4.0 + 10.0 · σ(*z*_extra) (Gy), sigmoid σ(*u*) = 1/(1 + *e*⁻ᵘ), and tangent slope *s*_T = α + 2β*d*_T: −ln SF(*d*) = α*d* + β*d*² for *d* ≤ *d*_T, and *s*_T(*d* − *d*_T) + α*d*_T + β*d*_T² for *d* > *d*_T.
4. **IndRep (phenomenological low-dose HRS/IRR model):** α_eff(*d*) = α · [1 + *k*_HRS · exp(−*d* / 0.5)], where *k*_HRS = 2.0 · σ(*z*_extra), and −ln SF(*d*) = α_eff(*d*)*d* + β*d*² (distinct from mechanistic Lea–Catcheside sublethal damage repair).

**Weakly informative priors (Gaussian on unconstrained log/logit scale):**
ln α ~ *N*(ln 0.30, 0.70²); ln β ~ *N*(ln 0.035, 0.80²); *z*_extra ~ *N*(ln 0.20, 0.65²) for LQL and *N*(0, 1.2²) for USC/IndRep; ln σ_obs ~ *N*(−0.5, 0.80²); ln τ_exp ~ *N*(−1.0, 0.90²).

**Exact Sherman–Morrison experiment-clustered marginal log-likelihood:** For each experiment cluster *e* with *m*_e residuals *r*_*ej* = *y*_*ej* − ŷ_*ej*, define *S*₁,*e* = Σ*r*_*ej*, *S*₂,*e* = Σ*r*_*ej*², *v*_obs = σ_obs², *v*_exp = τ_exp², and Δ_e = *v*_obs + *m*_e · *v*_exp. Integrating out the cluster random intercept analytically yields:

ln *L*_e = −½ [ *m*_e ln(2π) + (*m*_e − 1) ln *v*_obs + ln Δ_e + (*S*₂,*e* − (*v*_exp / Δ_e) *S*₁,*e*²) / *v*_obs ].

**Bayesian model stacking (Yao et al., 2018):** Over the held-out cluster-level log predictive density matrix *L*_*e,m* = ln (1/*S* Σₛ exp(ln *L*_e(θ_m⁽ˢ⁾))) across *N*_clusters validation clusters and *M* = 4 models, simplex weights **w** (w_m ≥ 0, Σw_m = 1) maximise Σ_e ln (Σ_m *w*_m exp(*L*_*e,m*)) via SLSQP with exact analytical Jacobian; 95% confidence intervals use 500-replicate cluster bootstrap. Note that downstream clinical simulation uses a **heuristic *in vitro*-to-clinical α bridge** (α_S = clip[α_S,prior + 0.25 · clip(α_draw − mean(α_draws), −0.05, +0.05), 0.08, 0.65]) combined with literature-derived tumour kinetic priors (not a joint clinical posterior).

### S2.4 Four-State Hybrid Impulse-ODE Tumour Model

Define total viable clonogens *N*_tot(*t*) = *N*_S(*t*) + *N*_R(*t*) + *N*_H(*t*), carrying capacity *K* = *k*_cap · *N*₀ (*k*_cap = 10), baseline proliferation rate λ_eff = ln(2)/*T*_eff, and piecewise accelerated-repopulation onset indicator *I*_rep(*t*) = **1**{*t* ≥ *T*_k} (evaluated via exact event-splitting into pre-*T*_k and post-*T*_k fourth-order Runge–Kutta segments with Kahan summation, step size Δ*t*_sub ≤ 0.25 h). With logistic crowding *L*(*t*) = max(0, 1 − *N*_tot/*K*), proliferation rates are λ_S(*t*) = *I*_rep(*t*) · λ_eff · *L*(*t*) and λ_R(*t*) = ψ_R · λ_S(*t*) (ψ_R = 0.75). Dynamic reoxygenation rate is *k*_reox(*t*) = [ln(2)/*T*_reox] · [1 + γ_shrink · max(0, 1 − *N*_tot/*N*₀)] (*T*_reox = 48 h, γ_shrink = 1.5, resistant share ρ_R = 0.15). Between fractions:

- d*N*_S/d*t* = λ_S(*t*) *N*_S + (1 − ρ_R) *k*_reox(*t*) *N*_H
- d*N*_R/d*t* = λ_R(*t*) *N*_R + ρ_R *k*_reox(*t*) *N*_H
- d*N*_H/d*t* = −*k*_reox(*t*) *N*_H
- d*N*_D/d*t* = −[ln(2)/*T*_clear] *N*_D   (*T*_clear = 96 h)

**Impulse radiation-kill update (conserving total cell count):** At fraction *i* with *x*ᵢ = μ_T τᵢ (*T*₁/₂,T = 1.0 h) and Δ*q*ᵢ = *g*(*x*ᵢ)*d*ᵢ² + 2*d*ᵢφ(*x*ᵢ)*M*_T,pre,*i*:

- *N*_S⁺ = *N*_S⁻ · exp[−(α_S *d*ᵢ + β_S Δ*q*ᵢ)], where β_S = α_S / ρ_T
- *N*_R⁺ = *N*_R⁻ · exp[−(κ_R α_S *d*ᵢ + κ_R² β_S Δ*q*ᵢ)]   (κ_R = 0.68)
- *N*_H⁺ = *N*_H⁻ · exp[−((α_S / OER_α) *d*ᵢ + (β_S / OER_β²) Δ*q*ᵢ)]   (OER_α = 2.5, OER_β = 2.8)
- *N*_D⁺ = *N*_D⁻ + (*N*_S⁻ − *N*_S⁺) + (*N*_R⁻ − *N*_R⁺) + (*N*_H⁻ − *N*_H⁺)

Thus total mass *N*_S + *N*_R + *N*_H + *N*_D is strictly conserved across every impulse. Macroscopic tumour volume decouples via *V*_true(*t*) = φ_stroma *V*₀ + [(1 − φ_stroma)*V*₀/*N*₀] · (*N*_S + *N*_R + *N*_H + η_D *N*_D) (φ_stroma = 0.10, η_D = 1.0). Initial clonogen count is clipped to *N*₀ = clip(ρ_clon · *V*₀, 10⁶, 10⁹) (ρ_clon = 10⁶ cells/cm³ nominal; sampled across 10⁵–10⁷ cells/cm³ in virtual patients, then clipped to [10⁶, 10⁹]). End-of-treatment Poisson tumour control probability is TCP_EoT = exp(−(*N*_S + *N*_R + *N*_H)). Because *N*₀ clipping and the exponential Poisson link compress high surviving-clonogen counts steeply toward zero, near-zero baseline uniform-schedule TCP estimates in NSCLC and prostate represent prior-dependent relative ranking quantities rather than observed clinical cure rates.

**Nominal site priors:** HNSCC (*V*₀ = 25 cm³, α_S = 0.35 Gy⁻¹, ρ_T = 10.0 Gy, *T*_k = 672 h [28 d], *T*_eff = 72 h); NSCLC (*V*₀ = 45 cm³, α_S = 0.30 Gy⁻¹, ρ_T = 10.0 Gy, *T*_k = 504 h [21 d], *T*_eff = 96 h); Prostate (*V*₀ = 35 cm³, α_S = 0.15 Gy⁻¹, ρ_T = 1.8 Gy, *T*_k = 1,008 h [42 d], *T*_eff = 480 h); GBM (*V*₀ = 30 cm³, α_S = 0.25 Gy⁻¹, ρ_T = 8.0 Gy, *T*_k = 336 h [14 d], *T*_eff = 120 h). Initial compartment simplex: (*f*_S0, *f*_R0, *f*_H0) = (0.65, 0.15, 0.20).

### S2.5 Fixed-DVH-Shape Rescaling, LKB/Logistic NTCP, *P*+_indep, and Jin EDIC

All candidate schedules apply **fixed patient-specific baseline normalised 20-bin OAR DVH shapes** without candidate-specific 3D inverse planning, beam-fluence re-optimisation, or dose recalculation: for organ *O* and bin *k*, *d*_{O,*k*,*i*} = *s*_{O,*k*} · *d*ᵢ. Consequently, *D*_O,*k* = *s*_{O,*k*} · Σ*d*ᵢ and *Q*_eff,O,*k* = *s*_{O,*k*}² · *Q*_eff,O. For LKB organs, nonlinear operations execute in strict order:

- BED_{O,*k*} = *s*_{O,*k*} Σ*d*ᵢ + *s*_{O,*k*}² *Q*_eff,O / (α/β)_O
- EQD2_{O,*k*} = BED_{O,*k*} / [1 + 2 / (α/β)_O]
- gEUD_O = (Σ_*k* *v*_{O,*k*} · max(0, EQD2_{O,*k*})^(1/*n*_O))^*n*_O
- NTCP_O = Φ[(gEUD_O − TD50_O) / (*m*_O · TD50_O)], where Φ is the standard normal CDF.

For **Christianen (2012) dysphagia**, NTCP_dys = σ(−6.09 + 0.057 · *D*_mean,SPCM + 0.037 · *D*_mean,SGL) (raw physical Gy primary). For **Huang (2012) concurrent-CRT acute oesophagitis**, NTCP_esoph = σ(−3.13 + 0.0688 · *D*_mean,esoph + 1.50 · *I*_chemo) (*I*_chemo = 1). The independence-based composite therapeutic score is *P*+_indep = TCP_EoT · ∏_O (1 − NTCP_O), audited separately with Fréchet dependence bounds and Gaussian-copula event correlation ρ_event = 0.25.

**CT-grounded Jin (2021) EDIC dose-surrogate metric:** With integral total dose volume ITDV = MBD × BodyVolume_cc (cm³), standard reference body volume 61,800 cm³, and small-vessel circulating-blood factor *F*_blood(*n*) = 0.45 + 0.35 × 0.85 × √(*n*/45):

- NSCLC: EDIC = 0.12 · MLD + 0.08 · MHD + *F*_blood(*n*) · (ITDV / 61,800)   (Gy)
- Prostate blood-pool surrogate: *D*_blood = *F*_blood(*n*) · (ITDV / 61,800)   (Gy)

Because Jin et al. (2021) derived EDIC for thoracic radiotherapy (≥ 25 fractions), extrapolation to prostate or hypofractionated schedules is explicitly provisional. EDIC is a **dose-surrogate exposure metric**, not direct immune or lymphocyte-count monitoring.

### S2.6 Three-Compartment G2/M Cell-Cycle ODE (24-Hour Inter-Fraction Dark-Gap Reference)

Equilibrium phase occupancy is **f**_eq = (*f*_G1, *f*_S, *f*_G2M) = (0.50, 0.35, 0.15) with raw phase radiosensitivity weights (1.00, 0.70, 1.70) normalised to unity equilibrium mean (**m** = raw / 0.995 = [1.005, 0.704, 1.709]). With cell-cycle time *T*_cycle = 24.0 h, baseline phase exit rates are *k*_p = (1/*T*_cycle) / *f*_eq,*p*. After a previous fraction dose *d*_prev, transient radiation-induced G2/M checkpoint arrest modulates the G2/M exit rate as *k*_2,eff(*t*_loc) = *k*_2 / [1 + *B*(1 − exp(−*d*_prev/2.0)) exp(−*t*_loc/τ_block)] (*B* = 1.8, τ_block = 8.0 h). Over each inter-fraction dark gap Δ*t*_gap (integrated via RK4, Δ*t* ≤ 0.25 h, rejecting unsorted start times):

- d*f*_G1/d*t* = *k*_2,eff *f*_G2M − *k*_0 *f*_G1 + (*f*_eq,0 − *f*_G1)/*T*_cycle
- d*f*_S/d*t* = *k*_0 *f*_G1 − *k*_1 *f*_S + (*f*_eq,1 − *f*_S)/*T*_cycle
- d*f*_G2M/d*t* = *k*_1 *f*_S − *k*_2,eff *f*_G2M + (*f*_eq,2 − *f*_G2M)/*T*_cycle

At fraction *i* with base LQ exponent *L*_base = α*d*ᵢ + β*d*ᵢ², phase survival is *s*_p = exp(−*m*_p *L*_base), surviving mixture SF_cc = Σ*f*_p *s*_p, log-kill increment −ln(SF_cc), and post-fraction redistribution *f*_p⁺ = *f*_p *s*_p / SF_cc. To prevent double-counting baseline asynchronous cell-cycle effects already absorbed into empirical LQ parameters, the **24-hour inter-fraction dark-gap reference** subtracts total log-kill evaluated on the identical doses with constant 24.0-hour end-to-start dark gaps: Δ_kill = *L*_3comp − *L*_24h (identically 0.0 when all gaps equal 24.0 h).

### S2.7 Adaptive Controller Specification, Pseudocode, and Statistical Estimands

- **Observation model (weekly, up to 12 slots, 10% MCAR missingness per channel):** Controller observes noisy macroscopic tumour volume *V*_obs = *V*_true · exp(ε_V) and hypoxic fraction *H*_obs = σ(logit[*H*_true] + ε_H), with independent Student-*t* noise (ν = 4 degrees of freedom; scale *s*_V = 0.12 on log-volume, *s*_H = 0.35 on logit-hypoxia, corresponding to SD = *s* · √[ν/(ν − 2)] = *s*√2). The factorised log-likelihood per particle is −½(ν + 1) ln[1 + (*y*_obs − *y*_pred)² / (ν*s*²)] summed over non-missing channels.
- **Sequential belief filter (2,000 particles, zero oracle leakage):** Particles are sampled strictly independently of hidden virtual-patient radiosensitivity and *N*₀. When effective sample size ESS = 1/Σ*w*_p² < 0.5 × 2,000, systematic resampling and Liu–West (2001) kernel shrinkage (δ = 0.98, *a* = (3δ − 1)/(2δ), *h* = √(1 − *a*²)) rejuvenate the 12-parameter cloud (using ln *N*₀ for scale), followed by post-rejuvenation ODE replay for TCP consistency.
- **Discrete weekly action set (12 actions):** `STD_{0.80, 0.90, 1.00, 1.10}`, `ACCEL_{0.90, 1.00, 1.10}` (requires dark gap ≥ 6.0 h), `BREAK_{0.85, 1.00, 1.10}`, `HYPO_FEWER_FX` (1.20× dose, fewer fractions), and `EARLY_STOP` (0.0×, halt). Base feasibility requires *d*ᵢ ∈ [0.5, 8.0] Gy, dark gap ≥ 4.0 h, and OTT ≤ 56 d.
- **Correlated safety & EDIC guards:** 1,024 scrambled Sobol points mapped through a Gaussian copula (ρ_event = 0.25) evaluate predicted composite toxicity *p*_comp,pred; safe candidates satisfy per-organ caps (serial ≤ min[0.005, NTCP_std + 0.002], parallel ≤ τ_O), composite cap ≤ min[0.085, *p*_comp,std + 0.005], temporal feasibility, and (for NSCLC) live CT-grounded EDIC ≤ max(4.0 Gy, EDIC_std).
- **Remaining-horizon look-ahead:** Top-64 weighted particles approximate posterior-weighted remaining-horizon *E*[TCP] (audited against all 2,000 particles across stratified 256-decision samples; Supplementary Table S2).

**Weekly controller pseudocode:**
1. *Observe:* Receive (*V*_obs,*w*, *H*_obs,*w*) and missingness masks; evaluate particle-cloud predictions up to end of week *w*.
2. *Update posterior:* Add factorised Student-*t* log-likelihoods, normalise weights *w*_p; if ESS < 1,000, apply systematic resampling + Liu–West shrinkage (δ = 0.98) and replay particle ODE TCP.
3. *Mask safe actions:* Generate all 12 remaining-horizon candidates; retain only those passing per-organ caps, 1,024-point Sobol composite guard, temporal feasibility (≥ 4 h / ≥ 6 h ACCEL, ≤ 56 d), and hard CT-grounded EDIC ceiling.
4. *Rank look-ahead:* Score safe candidates by *E*_top64[TCP] × (1 − *p*_comp,pred).
5. *Deliver or halt:* If the safe set is non-empty, deliver the top-ranked action. Otherwise (Tier 1 fallback), deliver the lowest-toxicity non-escalating action (multiplier ≤ 1.0) passing **both** temporal feasibility and the hard EDIC ceiling. If none exists (Tier 2), **halt immediately (`EARLY_STOP`)**—never deliver a dose-adding action violating EDIC.

**Statistical estimands:** Primary inference aggregates outcomes within each unique CT anatomy (*N* = 31 HNSCC, 96 NSCLC RT-alone, 115 prostate) and applies one-sided paired Wilcoxon signed-rank tests (exact when *n*_nz ≤ 25 with no ties; tie-corrected asymptotic normal otherwise) for safety non-inferiority (*H*₀: Δcomp ≥ +0.02, plus 10% absolute cap and **absolute 0.5% [0.005] serial-organ event-rate veto**; distinct from the controller's per-action hard serial guard `≤ min[0.005, NTCP_std + 0.002]` and historical `v3.4.9a` relative `Δserial` margin [`+0.010` NI / `+0.005` point-estimate]) and composite-benefit difference (*H*₀: Δ*P*+_indep ≤ 0), with Holm–Bonferroni step-down α = 0.025 (safety) and α = 0.05 (composite benefit), plus 10,000-replicate cluster-bootstrap 95% CIs. Synthetic GBM (*N* = 3 archetypes) is not cluster-testable at α = 0.025 and uses secondary simulation-conditional virtual-patient Tango (1998) stratified non-inferiority and exact binomial bounds (*p*₀ = 0.12 composite, 0.015 serial; 10% cap veto).

### S2.8 Fixed-Total-Dose Convex Quadratic Programme Benchmark

Minimises −(Σ*d*ᵢ + Σ*d*ᵢ² / ρ_T) subject to Σ*d*ᵢ = *n*_std × *d*_std, *d*ᵢ ∈ [0.5, 8.0] Gy, and worst-case quadratic OAR BED caps constructed from exact DVH *E*[*s*] and *E*[*s*²] (post-rounding primal violation = 0.000 Gy across all six configurations).

### S2.9 Related-Work Comparison (Supplementary Table S6)

| Feature | Pizarro & Hernández (2017) | Gouw et al. (2024) | Yang et al. (2025) | Fu et al. (2026) | Present Integrated Framework |
| --- | --- | --- | --- | --- | --- |
| Primary reference | *Br J Radiol* 2017;90:20170400 | *Radiother Oncol* 2024;190:110006 | *Med Phys* 2025;52:e70132 | *Phys Imaging Radiat Oncol* 2026;39:101003 | Present manuscript |
| Disease sites | Single site (prostate) | Single site (early-stage NSCLC) | Single site (HNSCC IMRT planning) | Single site (HNSCC) | Four sites, six non-pooled configs (HNSCC, NSCLC RT/CRT, prostate, GBM) |
| Anatomy / DVH source | Single clinical prostate DVH | Representative early NSCLC kinetics | Clinical HNSCC TPS planning | Representative HNSCC kinetics/constraints | 211 real MSKCC CT plans (96 NSCLC + 115 prostate) + 31/167 OpenKBP + 3 syn. GBM |
| Core scheduling / control focus | Static LQ *P*+/gEUD prescription | Primer-shot + early break (reoxygenation) | Self-supervised MPC for IMRT fluence/TPS | Variable sizes & breaks via sequential MICP | Exact *O*(*n*) Markov repair + 4-state ODE + 24-h G2/M ODE + weekly temporal MPC |
| Survival-model calibration | None (fixed priors) | None (fixed priors) | None (dosimetric TPS objective) | None (fixed priors) | 2,568 paper-dated + 285 CLARIFi rows; 4-model HMC stacking (3 axes; 510 clusters) |
| EDIC / blood-dose guard | None | None | None | None | CT-grounded Jin EDIC surrogate guard with hard non-bypassable `EARLY_STOP` |
| Inference & blindness | Open-loop only | Open-loop only | Automated TPS plan optimisation | Open-loop optimal scheduling | Blinded 2,000-particle adaptive RT; nominal OAR guard + Wilcoxon/Sign/perm. Holm |

*Note:* EDIC and EDRIC definitions and risk thresholds vary across studies and are not universally interchangeable.

## Section S3. Complete Organ-at-Risk Registry and Provisional Uncertainty Flags

**Supplementary Table S1.** Complete 16-row organ-at-risk complication model registry with untruncated primary citations and explicit uncertainty-source flags (distinguishing published confidence intervals from provisional coefficient-of-variation assumptions).

{{TABLE:supp_table_s1_oar_and_kinetics}}

## Section S4. Multi-Axis Calibration, All-10 Sensitivity, and Multi-Week Look-Ahead Audit

**Supplementary Table S2.** Full three-axis Bayesian stacking weights (`510` canonical paper clusters / `513` raw DOIs; USC `79.82%` [18.9%–100%]), Hamiltonian Monte Carlo diagnostics (all split-R̂ ≤ 1.0051, zero divergences), all-10 joint Sobol total-order sensitivity indices (*S*_Ti), LQL high-dose guardrails, modelled active-dose-rate sensitivity shifts (60–1,440 Gy/h; not empirically estimated from clonogenic calibration), stratified 256-decision multi-chunk top-64 versus all-2,000 particle look-ahead audits (action agreement 76.2%–99.6% across 30/31 HNSCC, 25/31 dysphagia-HNSCC, 85/96 NSCLC, 110/115 prostate, and 3/3 GBM unique anatomies; mean regret ≤ 3.3 × 10⁻⁵ [threshold 0.005], max regret ≤ 0.0085 [threshold 0.025], 5/5 passed; concurrent CRT not evaluated due to zero multi-action feasible decision sets), exact Sign-test, 10,000-replicate paired sign-flip permutation, and skewness diagnostics, and post-hoc adverse OAR-susceptibility stress audits (bottom-25% / bottom-10% `min td50_mult` strata and `nominal_guard_accept_re_exceed_rate`), plus decomposed F-01 fallback telemetry separating 0 EDIC/baseline-worsening residual breaches across 49,284 weekly decision points from protective de-escalation fallbacks remaining above the 8.5% nominal composite cap (9.5% [744/7,857] HNSCC, 32.2% [4,824/15,000] dysphagia-HNSCC, 6.8% [635/9,285] NSCLC RT-alone, 100.0% [7,142/7,142] vetoed CRT, 0.0% prostate, 0.0% GBM; all 100% baseline-non-worsening and EDIC-compliant).

{{TABLE:supp_table_s2_calibration_sensitivity}}

## Section S5. Exhaustive 153,746-Schedule Catalogue Taxonomy

**Supplementary Table S3.** Complete taxonomy summary across repeating weekday profiles, true six-versus-five-fractions-weekly DAHANCA benchmarks, ramps, split breaks, dose-rate sweeps, and block statistics (195 summary rows).

{{TABLE:supp_table_s3_taxonomy}}

## Section S6. Complete Day-by-Day Winning Schedule Calendars

**Supplementary Table S4.** Fraction-by-fraction calendar (fraction index, elapsed day, start time in hours, dose in Gy, active dose rate in Gy/h) for all locked discovery roles across all six configurations (609 fraction rows).

{{TABLE:supp_table_s4_calendars}}

## Section S7. Cohort Attrition, DICOM Geometry Validation, and OpenKBP Three-Organ Sensitivity

**Supplementary Table S5.** Complete mutually exclusive cohort attrition across NSCLC (201 screened → 96 aligned [96 RT feasible; 91 CRT feasible + 5 CRT infeasible]), prostate (129 → 115), and OpenKBP HNSCC (340 challenge total → 200 dose-labelled training → 78 complete 4-OAR → 31 baseline-feasible primary [47 excluded as baseline-infeasible] plus overlapping 167 3-OAR sensitivity [128 baseline-feasible]), two-tier DICOM/bbox (263/263, min 0.886, median 0.941) and ROI containment (211/211 ≥ 99%) audits, and exploratory OpenKBP three-organ sensitivity (*n* = 167; never pooled with *n* = 31 primary).

{{TABLE:supp_table_s5_dicom_and_n167}}

## Section S8. Supplementary Figures

- **Supplementary Figure S1.** Day-by-day modulated winning schedule calendars contrasted against uniform daily fractionation (dashed line) for head and neck (standard and dysphagia), NSCLC (RT alone), and localised prostate.
- **Supplementary Figure S2.** Exhaustive repeating-weekday composite score ranges (median and maximum *P*+_indep) across half-Gy (9,475) and variable 6–15 Gy/week (11,966) sweeps.
- **Supplementary Figure S3.** Weekly adaptive action mix (**A**) and robustness of adaptive composite toxicity across between-organ event correlations ρ_event ∈ {0.0, 0.25, 0.50} (**B**).
- **Supplementary Figure S4.** CT blood-volume scaling comparing CT-grounded EDIC against uncorrected scan mean body dose in real lung NSCLC plans (*n* = 96 RT alone; *n* = 91 CRT subset).
- **Supplementary Figure S5.** Unit-separated OpenKBP overlapping three-organ sensitivity (*n* = 167) showing percent of patients meeting all three OAR limits (**A-1**, %) and unitless mean 3-OAR independence-based composite score (**A-2**, 0–1), paired with fixed-total-dose convex quadratic-programming rounded total doses with zero post-rounding violation (**B**).

## Section S9. Data Access, Upstream Provenance, and Licensing

| Dataset / Registry | Verified Source / Release | Upstream Provenance | Licence & Redistribution Terms |
| --- | --- | --- | --- |
| PortPy.AI Lung (`NSCLC-Radiomics`) | PortPy.AI dataset (`336b356c`); TCIA DOI `10.7937/K9/TCIA.2015.PF0M9REI` | De-identified TCIA collection `NSCLC-Radiomics` (Aerts et al., 2014) | Aggregate dataset licence CC BY-NC 4.0 (never redistributed); source-level TCIA licence **CC BY-NC 3.0** remains binding; PortPy code is Apache 2.0 + Commons Clause. |
| PortPy.AI Prostate (`Prostate-Anatomical-Edge-Cases`) | PortPy.AI dataset (`336b356c`); TCIA DOI `10.7937/QSTF-ST65` | De-identified TCIA collection `Prostate-Anatomical-Edge-Cases` (Thompson et al., 2023; Kanwar et al., *Phys Imaging Radiat Oncol* 2023;25:100413, `10.1016/j.phro.2023.100413`) | Aggregate dataset licence CC BY-NC 4.0 (never redistributed); source-level TCIA licence **CC BY 4.0** remains binding; PortPy code is Apache 2.0 + Commons Clause. |
| OpenKBP HNSCC Challenge Benchmark | Babier et al., *Med Phys* 2021;48:5549–5561 (DOI `10.1002/mp.14845`) | 340-case benchmark (*n* = 200 training cases with challenge-generated planning doses; 40 validation + 100 test without released doses) pairing de-identified TCIA head-and-neck CT/contours with stripped upstream TCIA collection IDs | Code repository licence is **MIT** (does not establish separate dataset redistribution rights). Reuse follows OpenKBP challenge release and TCIA Data Usage Policy (`https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/`); raw files never redistributed. |
| PIDE Clonogenic Survival Registry | Published photon-reference table (1,219 raw rows; ion columns discarded) | Photon-reference clonogenic assays; 159 unresolved photon-reference rows excluded from primary likelihoods | Consult upstream release terms; not redistributed. |
| STOREDB HRS/IRR | Polgar et al. v2 database (1,017 retained photon direct-SF rows) | CrossRef DOI (1,006) + STOREDB Excel row 4 (11) verified publication years (100% of retained direct-SF rows; zero discrepancies) | Consult upstream STOREDB terms; not redistributed. |
| Matsui 2019 | Published supplement table (1,551 retained photon direct-SF rows) | NCBI PubMed E-summary verified publication years (100% of retained direct-SF rows) | Consult upstream publication supplement terms; not redistributed. |
| CLARIFi Compilation | Zenodo compilation release (285 rows; compilation year 2024) | Compilation-release-dated sensitivity subset only (0% individual source-paper dates; excluded from primary chronological split) | Consult upstream Zenodo terms; not redistributed. |

Note on secondary virtual-patient operating-characteristic verification: the multi-stratum MaxSafe variance used in secondary simulation-conditional checks is a conservative plug-in heuristic corroborated by finite multi-stratum stress tests and bounded numerical constrained-supremum audits (not a uniform analytical supremum proof). Under *M* = 20,000 replicates, true sequential Holm–Bonferroni FWER remained ≤ 2.5% under both global-null (1.58% with veto / 1.835% pure) and mixed-null (2.145%) regimes, separated from Bonferroni (1.58% / 1.835%); the primary safety gate relies strictly on unique-anatomy paired Wilcoxon and Holm step-down tests.
