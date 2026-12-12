"""Tier 3 DuckDB/Parquet ScheduleVault correctness and 250k-row RSS benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from rfie.config import AUDIT_DIR, SCHEDULE_VAULT_SCHEMA, VAULT_PEAK_RSS_LIMIT_MB
from rfie.ledger.schedule_vault import ScheduleRecord, ScheduleVault, canonical_schedule_id


def _rss_mb(proc: psutil.Process) -> float:
    return float(proc.memory_info().rss) / (1024.0 * 1024.0)


def test_canonical_schedule_id_invariants() -> None:
    """Verify deterministic SHA-256 strips 0-Gy days, shifts t_0=0, and tracks D_dot_i."""
    id_base = canonical_schedule_id([2.0, 2.0, 4.0], [0.0, 24.0, 48.0], 360.0)
    id_with_rest = canonical_schedule_id(
        [0.0, 2.0, 0.0, 2.0, 4.0, 0.0],
        [0.0, 24.0, 36.0, 48.0, 72.0, 96.0],
        [360.0, 360.0, 360.0, 360.0, 360.0, 360.0],
    )
    id_diff_dr = canonical_schedule_id(
        [2.0, 2.0, 4.0],
        [0.0, 24.0, 48.0],
        [360.0, 180.0, 360.0],
    )
    assert id_base == id_with_rest
    assert len(id_base) == 64
    assert id_base != id_diff_dr


def test_schedule_vault_250k_streaming_benchmark(tmp_path: Path) -> None:
    """Stream 250,000 schedules in an isolated process and verify < 400 MB peak RSS."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"ScheduleVault 250k benchmark failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _run_250k_bench(tmp_path: Path) -> None:
    n_rows = 250_000
    flush_every = 50_000
    proc = psutil.Process(os.getpid())
    rss_before_mb = _rss_mb(proc)
    peak_rss_mb = rss_before_mb

    site_configs = (
        "Site_1A_HNSCC_Pure",
        "Site_2A_NSCLC_Belderbos",
        "Site_3_Prostate",
        "Site_4_GBM",
    )
    lenses = ("pareto", "constant_bed", "iso_tcp")

    t0 = time.perf_counter()
    vault_dir = tmp_path / "schedule_vault_bench"
    expected_feasible = 0
    expected_rejected = 0

    with ScheduleVault(vault_dir, flush_every=flush_every) as vault:
        for idx in range(n_rows):
            is_feas = (idx % 5) != 0
            if is_feas:
                expected_feasible += 1
                rej_reason = ""
                d_base = 2.0 + (idx % 7) * 0.5
            else:
                expected_rejected += 1
                rej_reason = "OAR_NTCP_CAP_EXCEEDED"
                d_base = 8.5 + (idx % 5) * 0.5

            # Unique deterministic (d_i, t_i, D_dot_i) per index.
            d0 = round(d_base + (idx // 1000) * 0.001, 6)
            d1 = round(1.5 + (idx % 1000) * 0.002, 6)
            t1 = 24.0 + (idx % 3) * 12.0
            dr1 = 360.0 if (idx % 2 == 0) else 240.0

            rec = ScheduleRecord.from_schedule(
                doses=[0.0, d0, 0.0, d1],
                t_starts_h=[0.0, 24.0, 36.0, 24.0 + t1],
                dose_rates_gy_h=[360.0, 360.0, 360.0, dr1],
                site_config=site_configs[idx % len(site_configs)],
                lens=lenses[idx % len(lenses)],
                domain="primary_le_8Gy" if max(d0, d1) <= 8.0 else "exploratory_gt_8Gy",
                is_feasible=is_feas,
                rejection_reason=rej_reason,
                tcp_eot=0.72 if is_feas else 0.81,
                p_plus_indep=0.64 if is_feas else 0.35,
                max_oar_ntcp=0.11 if is_feas else 0.42,
            )
            vault.append(rec)

            if (idx + 1) % 10_000 == 0:
                peak_rss_mb = max(peak_rss_mb, _rss_mb(proc))

        peak_rss_mb = max(peak_rss_mb, _rss_mb(proc))
        summary = vault.query_summary()
        schema = vault.describe_schema()
        peak_rss_mb = max(peak_rss_mb, _rss_mb(proc))

    elapsed_sec = time.perf_counter() - t0
    rss_after_mb = _rss_mb(proc)
    rss_delta_mb = peak_rss_mb - rss_before_mb

    assert summary["total_rows"] == n_rows
    assert summary["feasible_rows"] == expected_feasible
    assert summary["rejected_rows"] == expected_rejected
    assert summary["feasible_rows"] + summary["rejected_rows"] == n_rows
    assert summary["unique_schedule_ids"] == n_rows

    schema_names = [col for col, _ in schema]
    assert schema_names == [name for name, _ in SCHEDULE_VAULT_SCHEMA]

    assert peak_rss_mb < VAULT_PEAK_RSS_LIMIT_MB, (
        f"Peak RSS {peak_rss_mb:.2f} MB exceeded {VAULT_PEAK_RSS_LIMIT_MB} MB"
    )
    assert rss_delta_mb < VAULT_PEAK_RSS_LIMIT_MB

    bench_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": summary["total_rows"],
        "feasible_rows": summary["feasible_rows"],
        "rejected_rows": summary["rejected_rows"],
        "unique_schedule_ids": summary["unique_schedule_ids"],
        "flush_every": flush_every,
        "elapsed_sec": round(elapsed_sec, 3),
        "throughput_rows_per_sec": round(n_rows / max(1e-6, elapsed_sec), 1),
        "rss_before_mb": round(rss_before_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "rss_after_mb": round(rss_after_mb, 2),
        "rss_delta_mb": round(rss_delta_mb, 2),
        "peak_rss_limit_mb": VAULT_PEAK_RSS_LIMIT_MB,
        "peak_rss_within_limit": peak_rss_mb < VAULT_PEAK_RSS_LIMIT_MB,
        "schema_columns": [{"name": name, "type": dtype} for name, dtype in schema],
    }
    if os.environ.get("RFIE_WRITE_BENCH_AUDIT") == "1":
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = AUDIT_DIR / "phase0_schedule_vault_bench.json"
    else:
        out_path = tmp_path / "phase0_schedule_vault_bench.json"
    out_path.write_text(json.dumps(bench_payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _run_250k_bench(Path(sys.argv[1]))
