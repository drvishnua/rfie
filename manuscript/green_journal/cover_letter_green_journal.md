# Cover Letter

**To:** The Editors-in-Chief  
*Radiotherapy and Oncology* (The Green Journal)  
Elsevier

**Subject:** Submission of Full Length Original Article: *"Exploring Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Preregistered Multi-Site In Silico Study"*

Dear Editors,

For nearly a century, external-beam radiotherapy has defaulted to uniform daily fractions of 2.0 Gy delivered Monday through Friday, despite the fact that tumour radiosensitivity, sublethal damage repair, accelerated repopulation, and hypoxia evolve dynamically over the course of treatment. In this preregistered, hypothesis-generating *in silico* study, we ask when—and why—model-derived non-uniform temporal fractionation and weekly biologically adaptive schedules can outperform standard uniform regimens across four solid tumours (head and neck squamous cell carcinoma [HNSCC], non-small cell lung cancer [NSCLC], localized prostate cancer, and glioblastoma) when evaluated under study-defined organ-at-risk (OAR) caps and multi-model radiobiological uncertainty.

To make our findings directly interpretable for practicing radiation oncologists, we present:
1. A complete **day-by-day candidate schedule gallery** (Figure 2, Table 2) contrasting standard uniform fractionation against model-derived OAR-sparing (`best_h1a`) and maximum-control (`h1b_champion`) schedules—revealing distinct, biologically intelligible archetypes (*accelerated escalating BID* for HNSCC and glioblastoma, *moderately hypofractionated 20–25 fx* when dysphagia OARs constrain HNSCC, and *spaced escalating 7-fx hypofractionation* for low-$\alpha/\beta$ prostate cancer).
2. Classic **clonogen surviving fraction kinetics and exact per-bin DVH LKB EQD2** comparisons (Figure 3), showing how overcoming accelerated repopulation ($T_k$) and exploiting OAR repair half-lives ($T_{1/2}$) drive therapeutic ratio gains.
3. **Weekly biologically adaptive radiotherapy simulations** (Figure 4, Table 3) paired against standard uniform delivery using the fitted experiment-clustered stacked posterior (`808 USC / 192 LQ`), reported with complete candor regarding both gains and negative limits: all four primary safety cohorts (`V = 2,619 / 3,095 / 2,000 / 2,000`) passed Holm-adjusted safety ($\alpha = 0.025$) with `0.0%` residual guard-breach rate, whereas the three-site primary efficacy family failed globally because NSCLC (`V = 3,095`) required protective de-escalation (`33.25%` `NO_SAFE_FEASIBLE_ACTION` rate, median $\Delta P^+_{\mathrm{indep}} = 0.0000$ despite a distributional shift of $p = 3.92 \times 10^{-71}$), while HNSCC (`+0.1065`) and prostate (`+0.1558`) achieved confirmed paired gains.

We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. Both authors have approved the final submission and declare no competing financial interests. Because this is a pure computational modelling study using synthetic OpenKBP IMRT planning cases (with no redistribution of underlying TCIA-sourced CT/contours), published NTCP models, and published *in vitro* survival registries, institutional review board approval was not required.

For double-blind peer review, all author identities, ORCIDs, institutional/repository identifiers, and public OSF links have been removed from the blinded manuscript, supplementary appendix, and DOCX metadata; the full public OSF registration link, ORCID (`0009-0006-1420-9042`), public GitHub link, and Zenodo archive DOI (`https://doi.org/10.5281/zenodo.25137473`) appear solely on the unblinded Title Page.

Thank you for considering our manuscript for publication in *Radiotherapy and Oncology*.

Sincerely,

**Dr. Vishnu Alagarsamy, MD** *(Corresponding Author)*  
Independent Researcher, Chennai, Tamil Nadu, India  
ORCID: `0009-0006-1420-9042` | Email: `drvishnu.a.245@gmail.com`

**Dr. Yuvalakshmi Ilango, MD**  
Independent Researcher, Chennai, Tamil Nadu, India  
Email: `yuvalakshmi.ilango@gmail.com`
