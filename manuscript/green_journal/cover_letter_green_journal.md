# Cover Letter — *Radiotherapy and Oncology* (The Green Journal)

**To:**  
The Editor-in-Chief  
*Radiotherapy and Oncology* (The Green Journal, Elsevier)  

**Date:** December 13, 2026  

**Subject:** Submission of Full Length Original Article: *"Non-Uniform Temporal Radiotherapy Fractionation and Causal Adaptive Control Across Six Non-Pooled Clinical Configurations: A Preregistered In Silico Study (RFIE v3.4.9a)"*

Dear Editor-in-Chief,

We are pleased to submit our manuscript, *"Non-Uniform Temporal Radiotherapy Fractionation and Causal Adaptive Control Across Six Non-Pooled Clinical Configurations: A Preregistered In Silico Study (RFIE v3.4.9a)"*, for consideration as a Full Length Original Article in *Radiotherapy and Oncology*.

Standard external-beam radiotherapy relies on uniform daily fractionation, yet tumour radiosensitivity, hypoxia-mediated resistance, accelerated repopulation, and normal-tissue sublethal damage repair evolve on distinct timescales. While recent mathematical optimization studies have proposed non-uniform schedules, clinical translation has been hindered by cross-cohort pooling, neglect of finite-duration incomplete repair, absence of organ-at-risk (OAR) parameter uncertainty, and lack of closed-loop adaptation under noisy clinical observations.

In this preregistered *in silico* investigation (Open Science Framework Protocol v3.4.9a), we address these gaps through four contributions tailored to the Green Journal's quantitative radiobiology and adaptive radiotherapy readership:

1. **Strict Non-Pooled Six-Configuration Architecture:** We evaluate head-and-neck (`1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`), non-small-cell lung (`2A_NSCLC_Belderbos_RT`, `2B_NSCLC_Huang_CRT`), prostate (`3_PROSTATE`), and glioblastoma (`4_GBM`) configurations without pooling incompatible cohorts or endpoints.
2. **Unified GPU Physics & Three-Lens Optimization:** We couple an exact $O(n)$ Markovian Lea–Catcheside repair kernel with a four-compartment hybrid impulse-ODE tumour model across exhaustive template enumeration (`282,320` schedules), NSGA-III/MAP-Elites search, finite-duration crossover analysis, and dynamic iso-TCP dose reduction.
3. **Domain-Separated Bayesian Calibration & Causal Adaptive MPC:** Using `3,133` strict photon *in vitro* survival records and weekly noisy volume observations (`sigma_obs = 0.12`), we demonstrate that causal particle-filter model predictive control passes all four primary Holm-adjusted safety gates (`alpha = 0.025`) and significantly improves joint therapeutic-ratio (`P+_indep`) in HNSCC (`+0.063455`) and prostate (`+0.098525`).
4. **Full Preregistered Transparency & Negative-Result Reporting:** We report all confirmatory failures candidly—including `0.0` strict non-worsening for single-champion H1b, non-significant efficacy in `2A_NSCLC_Belderbos_RT` (`p = 0.229`), and baseline-exceeding esophagitis veto (`38.7%`) in `2B_NSCLC_Huang_CRT`—backed by an MIT-licensed, SHA-256-verified reproducibility archive (`v1.0.0`).

We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. Both authors have approved the final manuscript and declare no competing financial interests. Because this is a purely *in silico* computational study using publicly available de-identified datasets, institutional review board approval was not required. For peer-review blinding, an anonymized OSF preregistration (`https://osf.io/b7nwa/overview?view_only=e0613d52f00c48328bf0b72456953c42`) and anonymized code repository (`https://anonymous.4open.science/r/rfie-1473/`) are embedded in the blinded manuscript, while the permanent MIT `v1.0.0` Zenodo archive (`https://doi.org/10.5281/zenodo.25137473`) is disclosed on the Title Page.

Thank you for your time and consideration.

Sincerely,

**Dr. Vishnu Alagarsamy, MD (Radiation Oncology)**  
Independent Researcher, Chennai, Tamil Nadu, India  
ORCID: `0009-0006-1420-9042` | Email: `drvishnu.a.245@gmail.com`  

**Dr. Yuvalakshmi Ilango, MD**  
Independent Researcher, Chennai, Tamil Nadu, India
