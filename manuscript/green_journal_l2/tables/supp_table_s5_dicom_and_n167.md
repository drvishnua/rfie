| Audit / Cohort / Sensitivity | Primary stat | Secondary stat | Details |
| --- | --- | --- | --- |
| Attrition — NSCLC (PortPy.AI) | 201 screened → 96 aligned | 102 miss OAR; 3 align. fail | 96 RT-alone feasible; 91 concurrent-CRT feasible subset (+5 CRT-infeasible) |
| Attrition — Prostate (PortPy.AI) | 129 screened → 115 aligned | 14 miss required OAR | 115/115 baseline-feasible; patient-planning CT with external body contour |
| Attrition — OpenKBP HNSCC (total) | 340 total → 200 w/ doses | 40 val. + 100 test unlabelled | De-identified TCIA CT/contours paired with challenge-generated planning doses |
| Attrition — OpenKBP 4-OAR primary | 200 train → 78 complete → 31 feas. | 122 excl.; 47 base-infeas. | 122 excl.: 89 larynx only; 8 cord; 7 brainstem+larynx; 5 brainstem; 3 R.parotid; 3 brainstem+cord; 2 BS+Lx+LP+RP; 1 Lx+LP; 1 LP; 1 BS+LP+RP+SC; 1 Lx+LP+RP; 1 LP+RP |
| Attrition — OpenKBP 3-OAR sens. | 200 train → 167 (all 78 + 89 Lx-only) | 33 miss ≥1 core OAR | 128 base-feas. (incl. all 31 primary), 39 infeas.; 33 excl.: 12 BS, 8 SC, 3 RP, 3 BS+SC, 2 LP, 2 LP+RP, 2 BS+LP+RP, 1 BS+LP+RP+SC; never pooled |
| DICOM & Bbox Audit (Tier 1) | 263/263 valid | failures=0; miss CT=0 | bbox min=0.886131, med=0.941176; GFOV={'RELATIVE_OFFSET': 263}; rev=0; non_axial=0 |
| ROI Containment Audit (Tier 2) | 211/211 plans | ≤1.0% out-of-grid voxels | 96 NSCLC + 115 prostate ingested complete-OAR plans; missing CT FrameOfReferenceUID noted as provenance limit |
| OpenKBP n=167 (S_std) | TCP=0.5025 | mean 3-OAR P+=0.4208 | feas=76.65%; worst={'spinal_cord': 0.005647, 'brainstem': 0.000138, 'parotid_contralateral': 0.755748} |
| OpenKBP n=167 (track_a_max_control) | TCP=0.9535 | mean 3-OAR P+=0.7976 | feas=76.65%; worst={'spinal_cord': 0.011458, 'brainstem': 0.000421, 'parotid_contralateral': 0.764783} |
| OpenKBP n=167 (track_a_oar_sparing) | TCP=0.6827 | mean 3-OAR P+=0.5811 | feas=79.04%; worst={'spinal_cord': 0.005774, 'brainstem': 0.000153, 'parotid_contralateral': 0.736143} |
