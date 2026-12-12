# Pre-Registration Lock Audit Record (RFIE Protocol v3.4.9a)

## OSF Registration Pointer

- **Protocol Version:** `RFIE_v3.4.9a`
- **OSF Registration URL / Identifier:** <https://osf.io/b7nwa/>
- **Frozen Package Archive Name:** `RFIE_Protocol_v3_4_9a_Complete_Package.zip`
- **Frozen v3.4.9a ZIP SHA-256:** `NOT_PRESENT_ON_DISK` (the standalone `.zip` archive file is not stored in this workspace; the extracted immutable package contents reside in `preregistration_lock/` and are verified below by per-file SHA-256 checksums and the deterministic Tier 1 canonical schedule-set SHA-256).
- **Tier 1 Canonical Schedule Set SHA-256 (282,320 unique schedules):**
  `272c3b719433e19ce6925e6f4591644f3c6b413778af419c921eba2cc3a538af`

## Six Locked Manifests (5 Byte-Identical + 1 `OSF_Deviation_001` Amended)

Five of the six active manifests in `manifests/` are byte-identical (after canonical LF normalization) to `preregistration_lock/manifests/`. `manifests/openkbp_release_manifest.json` preserves `preregistered_min_eligible_required: 100` intact and adds the `OSF_Deviation_001` post-registration amendment (`effective_min_eligible_required: 78`, SHA-256 `3571A1EBA237605FAB99284B320E23154D32978357C3C0EAC9DEDE6FDC67A951` active vs. `FCE4D181C1234D9737E09E04B3389CEA074AD30DC2F86D6508326A05D800F793` locked).

| # | Manifest Filename | SHA-256 (Canonical LF / Locked) |
|---|---|---|
| 1 | `clinical_ntcp_registry.csv` | `02BFDDA024D17EBF14F7E9B9867DAF86F337B102F44ACF4A13A4ABDDA8C55D96` |
| 2 | `fu2026_benchmark_freeze.json` | `416468A59023E3EFAF4EA15A98E935DDEDD5E23975E1563D97F3C30E185599FF` |
| 3 | `openkbp_release_manifest.json` | `FCE4D181C1234D9737E09E04B3389CEA074AD30DC2F86D6508326A05D800F793` (locked) / `3571A1EB...67A951` (active `OSF_Deviation_001`) |
| 4 | `site_tumor_provenance.csv` | `02B9B28027691749F29A54BD4973B7E2AA79CEDF6D3074C71DE1A4E60D56F06A` (LF) / `B998EEF1...513B4E49` (Windows CRLF) |
| 5 | `tier_b_synthetic_dvhs.json` | `818362604EDD8F8689E9BE1BE1AAC3EBA86CC7BAE111CE993D7C2BD4092E85A5` |
| 6 | `tumor_kinetics_priors.csv` | `24CF11AEC2E6DC0F3EF69926064FCDDBD31FFDEC3111E1C3D603298DA811B362` (LF) / `47BB61CB...508152` (Windows CRLF) |

## Frozen Lock Package Artifacts (`preregistration_lock/`)

| Artifact | SHA-256 |
|---|---|
| `RFIE_OSF_Protocol_v3_4_9a.txt` | `9D9802F234004F7B74026A75E3D930A052AE0C64A68CF4047FB640EED4C9FFB4` |
| `RFIE_OSF_Supplementary_Visual_Protocol_v3_4_9a.pdf` | `38A8DFC7A737B7E77B3FE6C8057792D1E5ABE39DDE9BBAD2A05AC84A790CA737` |
| `verify_rfie_v3_4_9a.py` | `B760E7F84DF410C57128BF2126DC0344BE6548C6BCC0A579A1628865548EAA0B` |
| `rfie_v3_4_9a_verification_results.json` | `21A950C62A03D983D1AA65290970C75FC410274633501DD2DF1CE62AC7509EA4` |
| `tier1_benchmark_manifest.json` | `6ACD9C075144CC6FE693CC8969C3C2FEDF454A09D6FD701BEA8BB80FF1A52550` |
| `level1_ntcp_implied_quantiles_16rows.csv` | `9E772AA1E9D287BFF21D95D7D02A56D5F2507703C8FD1E4150FFC52C489DCB4F` |
| `h2b_sensitivity_surface_108rows.csv` | `0B4B4DAFFE6BA33369C29178666D9D8355B6D6AAA94E3AA723E7731D0B04978B` |
| `copula_joint_20x20_audit.json` | `53E7C8CC1FCE6E5D88351CDA7EAD23C35DCE0CAEA3ABD8274C024798231B1A65` |
| `w95_5_verified_curves.json` | `C31C398CABF2B37AC6C5CA7BBE6E24F6013A7756B56C6D20B73427515A3F08E9` |
| `requirements.txt` | `EAB4F913B432FE3B13CAA435BCB0B0A759FC9EBBC80262E37BCBE523D93CE0F3` |

## Immutability Policy

Files inside `preregistration_lock/` and `manifests/` MUST NEVER be modified. All active development occurs in `src/rfie/`, `scripts/`, and `tests/`.
