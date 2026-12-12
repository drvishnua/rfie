# Tier 2 Input Consumption & Deterministic Initialization Specification

- **Protocol:** RFIE v3.4.9a
- **Machine-Readable Lock:** [`results/phase3/tier2_init_lock.json`](../results/phase3/tier2_init_lock.json)

## 1. Authoritative Seed Input

- **Path:** `results/phase3/tier1_pareto_seeds.parquet`
- **Row Count:** `57,855`
- **Size:** `3,896,391` bytes
- **SHA-256:** `d55358fe7681bfe5afd5fad2681cb9b2e0a682f9a24ae788b7e623d2b0902e15`
- **Schema (12 columns):** `schedule_id (string)`, `site_config (string)`, `domain (string)`, `n_active (int32)`, `ott_days (double)`, `max_dose_gy (double)`, `tcp_eot (double)`, `log10_n_surv (double)`, `p_plus_indep (double)`, `max_oar_ntcp (double)`, `feasible_frac_78 (double)`, `payload_json (string)`.
- Tier 2 MUST abort with `RuntimeError` if the runtime file SHA-256, byte size, row count, or schema mismatches `tier2_init_lock.json`.

## 2. Non-Pooling & Domain Separation

Each `(config_id, domain)` pair is initialized and optimized strictly independently:
- `primary_le_8Gy`: `d_i in {0.50, 0.75, ..., 8.00} Gy`, `max(d_i) <= 8.0 Gy`, filtered strictly to `site_config == config_id` AND `domain == "primary_le_8Gy"`.
- `exploratory_gt_8Gy`: `d_i in {0.50, 0.75, ..., 18.00} Gy` with `max(d_i) > 8.0 Gy`, filtered strictly to `site_config == config_id` AND `domain == "exploratory_gt_8Gy"`.
- `1A_HNSCC_Pure` (6 obj) and `1B_HNSCC_Hybrid` (7 obj) use `is_feasible_n31_matched` for primary Pareto/champion selection; `N = 47` sensitivity analyses source from `ScheduleVault` or direct evaluation, never pooled.

## 3. Deterministic NSGA-III (`P = 512`) Initialization

Per `(config_id, domain, seed in {42, 101, 202, 303, 404})`:
1. Sort filtered Tier 1 seeds by `schedule_id` ascending.
2. **Slot 0 (`primary_le_8Gy` only):** clinical `S_std` (`70/35` HNSCC, `60/30` NSCLC, `78/39` Prostate, `60/30` GBM).
3. **Anchor slots (`<= 4` unique schedules):** extreme-objective anchors from filtered Tier 1 seeds — best `(p_plus_indep, -log10_n_surv)`, min `log10_n_surv`, min `ott_days`, min `max_oar_ntcp` (ties broken by smallest `schedule_id`).
4. **Seeded Tier 1 slots (up to `256` total Tier 1 seeds including anchors):** sampled without replacement from the sorted filtered pool using `np.random.default_rng(seed)`.
5. **Remaining slots (`512 - n_seeded`):** diverse canonical schedules (`front_loaded`, `back_loaded`, `alternating`, `hyperfrac`, `hypofrac`, `weekend_gap`, and random valid `0.25 Gy` grid schedules, `n in [3, 45]`, `D_dot in {60, 180, 360, 720, 1440} Gy/h`, end-to-start gap `>= 4.0 h`, `OTT in [1.0, 56.0] d`) using `np.random.default_rng(seed)`.

## 4. Deterministic 800-Cell MAP-Elites (`seed = 2026`)

- **Grid (`10 x 10 x 8 = 800` cells):** Dose Gini `[0.0, 1.0]` (`10` bins), Front-Loading Index `[0.0, 1.0]` (`10` bins), Max End-to-Start Gap `[4.0, 196.0] h` (`7` uniform bins + Bin 8 overflow `> 196.0 h`).
- **Stage 1 (Seed):** Stream all filtered Tier 1 seeds for `(config_id, domain)` sorted by `schedule_id` ascending, followed by merged feasible NSGA-III Pareto elites for the exact same `(config_id, domain)`.
- **Collision / Tie-Breaking Key (strictly maximize):** `(int(is_feasible), p_plus_indep, -log10_n_surv, -max_oar_ntcp, -ott_days)`, breaking exact float64 ties in favor of lexicographically smaller `schedule_id`.
- **Stage 2 (Search):** `200,000` GPU-batched evaluations (`B = 4,000 x 50` batches, `np.random.default_rng(2026 + config_index)`).
