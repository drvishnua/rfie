| Section / Site | Metric / Weights | Value / 95% CI | Detail / Truncation audit |
| --- | --- | --- | --- |
| Protocol A Chrono (n=2,568) | LQ 0.956, LQL 0.044, USC 0.000, IndRep 0.000 | Dominant CI: [0.146632, 1.0] | HMC R̂ ≤ 1.0051, 0 div. |
| Protocol C Paper-Cluster (510 canonical / 513 DOIs) | LQ 0.166, LQL 0.000, USC 0.798, IndRep 0.035 | Dominant CI: [0.189059, 1.0] | HMC R̂ ≤ 1.0051, 0 div. |
| Cell-Line 5-Fold (341 groups) | LQ 0.281, LQL 0.657, USC 0.062, IndRep 0.000 | Dominant CI: [0.174344, 1.0] | HMC R̂ ≤ 1.0051, 0 div. |
| Head & neck (standard OARs; n=31) | LQL |ΔNTCP|=5.69%; DR 60→1440: 0.9535→0.9543 | n=256 (18 chunks, 30 anatomies), agree=94.92%, regret mean=3.00e-06 / max=0.0002 (PASS) | Sobol S_Ti: α_S=0.936, N₀=0.154, α/β=0.022, T_k=0.003, T₁/₂,T=0.000, T_eff=0.000, f_H0=0.000, OER_α=0.000, OAR TD50=0.000, OAR T₁/₂=0.000 |
| Head & neck (dysphagia; n=31, expl.) | LQL |ΔNTCP|=5.72%; DR 60→1440: 0.9446→0.9457 | n=256 (29 chunks, 25 anatomies), agree=99.61%, regret mean=3.30e-05 / max=0.0085 (PASS) | Sobol S_Ti: — |
| NSCLC RT alone (n=96 real CT) | LQL |ΔNTCP|=1.91%; DR 60→1440: 0.0063→0.0068 | n=256 (20 chunks, 85 anatomies), agree=96.48%, regret mean=2.60e-05 / max=0.0065 (PASS) | Sobol S_Ti: α_S=0.815, N₀=0.410, α/β=0.034, T_k=0.011, T_eff=0.000, OER_α=0.000, f_H0=0.000, T₁/₂,T=0.000, OAR TD50=0.000, OAR T₁/₂=0.000 |
| NSCLC conc. CRT (n=91 subset, expl.) | LQL |ΔNTCP|=1.77%; DR 60→1440: 0.0135→0.0147 | Not evaluated (no multi-action feasible set; n=0) | Sobol S_Ti: — |
| Localized prostate (n=115 real CT) | LQL |ΔNTCP|=12.93%; DR 60→1440: 0.4114→0.4760 | n=256 (16 chunks, 110 anatomies), agree=76.17%, regret mean=6.00e-06 / max=0.0004 (PASS) | Sobol S_Ti: α_S=0.640, α/β=0.338, N₀=0.200, OAR TD50=0.001, T₁/₂,T=0.000, T_k=0.000, T_eff=0.000, f_H0=0.000, OER_α=0.000, OAR T₁/₂=0.000 |
| Glioblastoma (3 syn. tiers, expl.) | LQL |ΔNTCP|=0.63%; DR 60→1440: 0.0003→0.0003 | n=256 (4 chunks, 3 anatomies), agree=88.28%, regret mean=2.30e-05 / max=0.0020 (PASS) | Sobol S_Ti: α_S=0.814, N₀=0.407, α/β=0.054, T_k=0.014, T_eff=0.011, f_H0=0.000, OER_α=0.000, T₁/₂,T=0.000, OAR TD50=0.000, OAR T₁/₂=0.000 |
| Sign/Perm/Skew — Head & neck (standard OARs; n=31) | ΔP+ Sign 0.0147 (22/31), Perm 1.00 × 10^-3 | NI Sign 1.49 × 10^-8 (30/31), Perm 1.00 × 10^-4 | skew(ΔP+)=-0.534665, z=0; skew(Δcomp)=-0.446902, z=8 |
| OAR-RE Stress — Head & neck (standard OARs; n=31) | b25% tox 16.79→7.48%, medΔP+=+0.152 | b10% tox 17.94→5.34%, medΔP+=+0.154 | cleared=2125, RE>10%/Δ>2%=11.45% (Δ>2%=0.15%, bin|cl=0.056941) |
| F-01 Fallback — Head & neck (standard OARs; n=31) | cap-unmet (>8.5%): 744/7,857 (9.47%) | baseline non-worsening: 744; EDIC-pass: 744 | true worsening/EDIC breach=0; EDIC halts=0 |
| Sign/Perm/Skew — Head & neck (dysphagia; n=31, expl.) | ΔP+ Sign 0.9983 (8/31), Perm 0.9884 | NI Sign 4.66 × 10^-10 (31/31), Perm 1.00 × 10^-4 | skew(ΔP+)=0.673702, z=0; skew(Δcomp)=-0.522117, z=0 |
| OAR-RE Stress — Head & neck (dysphagia; n=31, expl.) | b25% tox 24.08→10.00%, medΔP+=-0.043 | b10% tox 26.80→11.60%, medΔP+=-0.048 | cleared=2104, RE>10%/Δ>2%=1.68% (Δ>2%=0.00%, bin|cl=0.079848) |
| F-01 Fallback — Head & neck (dysphagia; n=31, expl.) | cap-unmet (>8.5%): 4,824/15,000 (32.16%) | baseline non-worsening: 4,824; EDIC-pass: 4,824 | true worsening/EDIC breach=0; EDIC halts=0 |
| Sign/Perm/Skew — NSCLC RT alone (n=96 real CT) | ΔP+ Sign 1.27 × 10^-15 (85/96), Perm 1.00 × 10^-4 | NI Sign 1.61 × 10^-16 (86/96), Perm 1.00 × 10^-4 | skew(ΔP+)=0.135005, z=0; skew(Δcomp)=-3.308503, z=75 |
| OAR-RE Stress — NSCLC RT alone (n=96 real CT) | b25% tox 5.94→3.88%, medΔP+=+0.083 | b10% tox 5.16→3.55%, medΔP+=+0.098 | cleared=2758, RE>10%/Δ>2%=2.20% (Δ>2%=0.00%, bin|cl=0.033358) |
| F-01 Fallback — NSCLC RT alone (n=96 real CT) | cap-unmet (>8.5%): 635/9,285 (6.84%) | baseline non-worsening: 635; EDIC-pass: 635 | true worsening/EDIC breach=0; EDIC halts=0 |
| Sign/Perm/Skew — NSCLC conc. CRT (n=91 subset, expl.) | ΔP+ Sign 0.4170 (47/91), Perm 0.5443 | NI Sign 4.04 × 10^-28 (91/91), Perm 1.00 × 10^-4 | skew(ΔP+)=0.121619, z=0; skew(Δcomp)=-1.763619, z=63 |
| OAR-RE Stress — NSCLC conc. CRT (n=91 subset, expl.) | b25% tox 23.96→22.62%, medΔP+=+0.000 | b10% tox 21.79→20.67%, medΔP+=+0.000 | cleared=0, RE>10%/Δ>2%=0.00% (Δ>2%=0.00%, bin|cl=None) |
| F-01 Fallback — NSCLC conc. CRT (n=91 subset, expl.) | cap-unmet (>8.5%): 7,142/7,142 (100.00%) | baseline non-worsening: 7,142; EDIC-pass: 7,142 | true worsening/EDIC breach=0; EDIC halts=0 |
| Sign/Perm/Skew — Localized prostate (n=115 real CT) | ΔP+ Sign 2.41 × 10^-35 (115/115), Perm 1.00 × 10^-4 | NI Sign 1.13 × 10^-24 (108/115), Perm 1.00 × 10^-4 | skew(ΔP+)=1.809852, z=0; skew(Δcomp)=1.979182, z=106 |
| OAR-RE Stress — Localized prostate (n=115 real CT) | b25% tox 4.20→4.40%, medΔP+=+0.179 | b10% tox 4.00→4.00%, medΔP+=+0.148 | cleared=2000, RE>10%/Δ>2%=5.15% (Δ>2%=3.10%, bin|cl=0.0235) |
| F-01 Fallback — Localized prostate (n=115 real CT) | cap-unmet (>8.5%): 0/8,000 (0.00%) | baseline non-worsening: 0; EDIC-pass: 0 | true worsening/EDIC breach=0; EDIC halts=0 |
| Sign/Perm/Skew — Glioblastoma (3 syn. tiers, expl.) | ΔP+ Sign 0.1250 (3/3), Perm 0.1220 | NI Sign 0.1250 (3/3), Perm 0.1223 | skew(ΔP+)=-1.594563, z=0; skew(Δcomp)=0.529981, z=1 |
| OAR-RE Stress — Glioblastoma (3 syn. tiers, expl.) | b25% tox 0.00→1.00%, medΔP+=+0.000 | b10% tox 0.00→0.50%, medΔP+=+0.000 | cleared=2000, RE>10%/Δ>2%=1.30% (Δ>2%=1.30%, bin|cl=0.0035) |
| F-01 Fallback — Glioblastoma (3 syn. tiers, expl.) | cap-unmet (>8.5%): 0/2,000 (0.00%) | baseline non-worsening: 0; EDIC-pass: 0 | true worsening/EDIC breach=0; EDIC halts=0 |
