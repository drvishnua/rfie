# Phase 4B H4 Adaptive MPC Specification (RFIE Protocol v3.4.9a — R3 Hardened)

- **Primary Event Estimand (`primary_event_estimand`):** `SIMULATED_CLINICAL_TOXICITY_EVENT_CORRELATED_COPULA`
  - For each virtual patient $v$, a correlated Gaussian-copula uniform threshold vector $U_v = \Phi(W_v)$ is drawn with off-diagonal correlation $\rho_{\text{event}} = 0.25$ and paired via Common Random Numbers across `S_std`, open-loop, and `MPC` arms.
  - Organ event $Y_{o,v} = \mathbb{I}(U_{o,v} < \text{NTCP}_{o,v}(\theta_v, Z_{\text{pat},v}))$, composite toxicity $B_v = \max_o Y_{o,v}$, serial CNS event $B_{m,v} = Y_{m,v}$.
  - Dependence sensitivity is audited across $\rho_{\text{event}} \in \{0.0, 0.25, 0.50\}$ alongside exact multi-organ Fréchet bounds; deterministic model-threshold breach $\mathbb{I}(\max_o \text{NTCP}_{o,v} > \tau_O)$ is logged separately under `secondary_threshold_breach_audit`.
- **Dual-Observation Student-$t$ ($\nu = 4$) + 10% MCAR Particle Filter:**
  - Weekly log-volume ($\sigma_V = 0.12$, Student-$t_4$) and logit-hypoxia ($\sigma_H = 0.35$, Student-$t_4$) channels with independent $10\%$ MCAR missingness.
  - $N_{\text{particles}} = 2{,}000$ with systematic resampling at $\text{ESS}_{\text{pf}} < 0.5 N_{\text{particles}}$ and Liu–West (2001) kernel shrinkage ($\delta = 0.98$).
  - Full-posterior expectation across all $2{,}000$ particles (zero top-$K$ truncation).
- **Joint Temporal + Dose Action Space & Hard Safety Fallback:**
  - `STANDARD_CADENCE`, `ACCELERATED_COMPRESSED`, `EXTENDED_REPAIR_BREAK`, `HYPOFRACT_FEWER_FX`, and `EARLY_STOP` ($d_i \in [0.50, 8.00]\text{ Gy}$ on $0.25\text{ Gy}$ grid, gap $\ge 6.0\text{ h}$, $\text{OTT} \le 56\text{ d}$).
  - Predictive Level 2 uncertainty guard ($Q = 16$ stratified frailty draws) with hard non-worsening / protective fallback whenever zero adaptive actions satisfy all three guards.
- **Error Control Qualification:** `Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4`.
