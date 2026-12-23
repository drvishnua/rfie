# OSF Deviation Addendum #003 — Level-2 Real-CT & Anatomy-Clustered Redesign

- **Protocol lineage:** Descending from historical preregistered protocol **RFIE v3.4.9a** (`https://osf.io/b7nwa/`; frozen pilot archive at git tag `v1.0-pilot-archive` and `results/phase4/`).
- **Deviation ID:** `OSF_Deviation_003` (Software Release `v2.2.6`)
- **Date:** 2026-12-23
- **Lead Investigator:** Dr. Vishnu Alagarsamy (`https://orcid.org/0009-0006-1420-9042`)
- **Co-Investigator:** Dr. Yuvalakshmi Ilango (`https://orcid.org/0009-0003-1576-1988`)
- **Classification:** Formal **post-registration redesign** (never misrepresented as pre-registered protocol execution).
- **External registration mechanism:** Because the frozen OSF registration snapshot is read-only for file uploads, Deviation 003 is documented internally here and is prepared for external submission via a plain-text **OSF Registration Update** upon v2.2.6 release archival (internally signed; pending external OSF timestamp; not prospectively preregistered).

## 1. Summary of Post-Registration Design Changes

1. **Replacement of Tier-B synthetic NSCLC and prostate archetypes with real clinical CT plans:**
   - The historical `v3.4.9a` pilot used synthetic Tier-B dose-volume histogram archetypes (`G = 3` sparing strata allocated `667 / 668 / 665` virtual patients per stratum).
   - Level-2 replaces those synthetic archetypes with **real MSKCC PortPy.AI / TCIA CT planning cohorts** (`N = 96` aligned NSCLC plans [`96` RT-alone feasible; `91` concurrent-CRT feasible subset, `5` CRT-infeasible] and `N = 115` localised prostate plans), verified across two tiers (`263/263` DICOM + 3D CT-vs-RTDOSE bbox overlap; `211/211` ingested complete-OAR ROI containment `≥ 99%`) using **unstratified (`G = 1`) real-anatomy sampling**.
2. **Elevation of unique CT anatomy as the primary inferential unit:**
   - Primary inference now aggregates paired outcomes within each unique CT anatomy across the three multi-patient cohorts (**`N = 31` baseline-feasible HNSCC, `N = 96` NSCLC RT-alone, `N = 115` localised prostate**), applying one-sided paired Wilcoxon signed-rank location-shift tests with Holm–Bonferroni step-down (`α = 0.025` safety, `α = 0.05` composite benefit), corroborated by secondary exact Sign tests (outside the primary Holm family), 10,000-replicate paired sign-flip permutation tests (assuming null symmetry), and 10,000-replicate cluster-bootstrap 95% CIs.
3. **Reclassification of variable-`V` virtual-patient outputs:**
   - Variable-`V` (`2,000–5,000` paired virtual patients per site) outputs are reclassified strictly as **secondary simulation-conditional operating characteristics under the revised Level-2 generator** (`G = 1` real CT cohorts; random-resampled `N = 3` synthetic GBM archetypes). They explicitly do **not** reproduce the historical `667 / 668 / 665` synthetic Tier-B allocation.
   - Glioblastoma (`N = 3` synthetic archetypes) is classified as an **exploratory synthetic three-archetype demonstration** (not cluster-testable at `α = 0.025`).
4. **Source-paper publication-year recovery & canonical PMID–DOI crosswalk:**
   - Recovered source-paper years for `2,568` direct-SF records (`509` canonical source-paper clusters; `1,960` ≤ 2013 / `608` 2014–2021) plus `285` CLARIFi records sharing one compilation DOI (`10.5281/zenodo.20710748`) = **`510` canonical clusters** (`513` raw DOIs) across all `2,853` direct-SF records in Protocol C.

## 2. Explicit Distinction of the Three Serial-OAR Safety Objects (`F-07`)

To eliminate any ambiguity across historical and Level-2 documents, three distinct serial-OAR safety mechanisms exist and must never be conflated:

1. **Controller per-action hard serial guard (adaptive MPC loop):** At every weekly decision point, candidate actions must satisfy `NTCP_serial ≤ min(0.005, NTCP_std_serial + 0.002)` on nominal-parameter predictions.
2. **Primary anatomy-clustered absolute serial-organ event-rate veto (Level-2 primary Holm gate):** Across the unique CT anatomies (`N = 31 / 96 / 115`), if the mean per-anatomy realized serial-organ event rate exceeds the **absolute `0.5%` (`0.005`) threshold**, the cohort safety gate is vetoed.
3. **Historical `v3.4.9a` relative `Δserial` margin (archived v1 pilot & secondary VP operating characteristics):** Non-inferiority bound `Δserial ≤ +0.010` (`+1.0 pp`) and point-estimate veto `Δserial > +0.005` (`+0.5 pp`).
