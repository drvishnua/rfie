"""Durability and rerun-safety unit tests for ScheduleVault."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from rfie.ledger.schedule_vault import ScheduleRecord, ScheduleVault


def _make_record(idx: int, site: str = "1A_HNSCC_Pure") -> ScheduleRecord:
    return ScheduleRecord.from_schedule(
        doses=[2.0 + 0.01 * idx, 2.0],
        t_starts_h=[0.0, 24.0],
        dose_rates_gy_h=[360.0, 360.0],
        site_config=site,
        lens="tier1_exhaustive",
        domain="primary_le_8Gy",
        is_feasible=True,
        rejection_reason="",
        tcp_eot=0.75,
        p_plus_indep=0.65,
        max_oar_ntcp=0.10,
    )


def test_flush_failure_preserves_buffers_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Buffers remain intact on OSError during write_table, and retry flushes all rows."""
    vault = ScheduleVault(tmp_path / "vault_fail", flush_every=100)
    for i in range(5):
        vault.append(_make_record(i))
    assert vault.buffered_rows == 5

    real_write = pq.write_table

    def _failing_write(*args: Any, **kwargs: Any) -> None:
        raise OSError("Simulated disk full")

    monkeypatch.setattr(pq, "write_table", _failing_write)
    with pytest.raises(OSError, match="Simulated disk full"):
        vault.flush()

    assert vault.buffered_rows == 5
    assert list((tmp_path / "vault_fail").rglob("*.tmp")) == []

    monkeypatch.setattr(pq, "write_table", real_write)
    flushed = vault.flush()
    assert flushed == 5
    assert vault.buffered_rows == 0
    summary = vault.query_summary()
    assert summary["total_rows"] == 5
    assert summary["unique_schedule_ids"] == 5
    vault.close()


def test_reopen_vault_preserves_prior_chunks_and_unions_rows(tmp_path: Path) -> None:
    """Reopening an existing vault directory never overwrites prior run chunks."""
    vdir = tmp_path / "vault_rerun"
    with ScheduleVault(vdir, flush_every=10) as v1:
        for i in range(4):
            v1.append(_make_record(i))
    files_after_run1 = sorted(vdir.rglob("*.parquet"))
    assert len(files_after_run1) == 1

    with ScheduleVault(vdir, flush_every=10) as v2:
        for i in range(4, 9):
            v2.append(_make_record(i))
        summary = v2.query_summary()

    files_after_run2 = sorted(vdir.rglob("*.parquet"))
    assert len(files_after_run2) == 2
    assert files_after_run1[0] in files_after_run2
    assert summary["total_rows"] == 9
    assert summary["unique_schedule_ids"] == 9


def test_partial_rename_failure_across_partitions_is_invisible_on_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If 2nd partition os.replace fails, partial chunk is invisible and retry commits all."""
    vdir = tmp_path / "vault_partial_tx"
    vault = ScheduleVault(vdir, flush_every=100)
    vault.append(_make_record(0, site="1A_HNSCC_Pure"))
    vault.append(_make_record(1, site="1B_HNSCC_Hybrid"))
    assert vault.buffered_rows == 2

    real_replace = os.replace
    calls = {"n": 0}

    def _fail_second_replace(src: Any, dst: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("Simulated mid-transaction rename failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second_replace)
    with pytest.raises(OSError, match="Simulated mid-transaction rename failure"):
        vault.flush()

    assert vault.buffered_rows == 2
    reopened = ScheduleVault(vdir, flush_every=100)
    assert reopened.query_summary()["total_rows"] == 0
    reopened.close()

    monkeypatch.setattr(os, "replace", real_replace)
    assert vault.flush() == 2
    assert vault.buffered_rows == 0
    assert vault.query_summary()["total_rows"] == 2
    vault.close()
