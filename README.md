# Radiobiological Fractionation Intelligence Engine (RFIE)

**RFIE** is an *in silico* computational radiobiology engine investigating non-uniform temporal radiotherapy fractionation across multi-objective Pareto, constant tumour-BED, dynamic iso-TCP, and closed-loop Bayesian adaptive MPC experimental lenses.

> **STRICT NON-CLINICAL RESEARCH-ONLY DISCLAIMER**
> RFIE is an *in silico* computational research platform. All generated fractionation schedules, NTCP/TCP estimates, and adaptive control outputs are strictly hypothesis-generating computational candidates. **Nothing in this repository is validated, approved, or intended for clinical decision-making, treatment planning, or patient care.**

## Preregistration Lock (OSF Protocol v3.4.9a)

The frozen pre-registration protocol, verification suite, and six canonical manifests are locked at:
- **OSF Registration:** <https://osf.io/b7nwa/>
- **Immutable Lock Directory:** [`preregistration_lock/`](preregistration_lock/)
- **Lock Audit Record:** [`docs/PREREGISTRATION_LOCK.md`](docs/PREREGISTRATION_LOCK.md)

Five of the six active manifests in [`manifests/`](manifests/) are byte-identical (after canonical LF normalization) to [`preregistration_lock/manifests/`](preregistration_lock/manifests/); `manifests/openkbp_release_manifest.json` carries the post-registration [`OSF_Deviation_001`](audits/OSF_Deviation_001_OpenKBP_Nmin.md) amendment (`preregistered_min_eligible_required: 100` preserved intact alongside `effective_min_eligible_required: 78`).

## License & External GPL-3.0 Isolation Policy

- **Core Package (`src/rfie/`):** Developed cleanly from scratch under the **MIT License** (see [`LICENSE`](LICENSE)).
- **GPL-3.0 Isolation Boundary:** **Zero** GPL-3.0 code from `anqif/opt_frac` (`@2798c60`) is copied, ported, imported, or linked inside `src/rfie/`. Any future Phase 0 Gate 9 reference comparison against Fu et al. (2026) executes strictly in an isolated external GPL-3.0 subprocess directory (excluded in `.gitignore`) communicating solely via serialized JSON over CLI.

## Package Architecture (Unidirectional)

Imports strictly follow the unidirectional dependency order:

```text
config -> data -> physics -> ledger -> search -> calibration -> simulation / stats -> viz
```

## Phase 0A Verification Commands

```bash
ruff check src tests scripts
mypy src/rfie
pytest -v -m "not slow"
pytest -v tests/test_schedule_vault_bench.py
python scripts/check_phase0_env.py
```
