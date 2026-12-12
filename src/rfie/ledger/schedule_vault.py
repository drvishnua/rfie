"""RFIE Tier 3 Zero-Loss DuckDB/Parquet ScheduleVault."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from rfie.config import DEFAULT_VAULT_FLUSH_ROWS, SCHEDULE_VAULT_COLUMN_NAMES

ARROW_SCHEDULE_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("schedule_id", pa.string()),
        pa.field("site_config", pa.string()),
        pa.field("lens", pa.string()),
        pa.field("domain", pa.string()),
        pa.field("n_active", pa.int32()),
        pa.field("ott_days", pa.float64()),
        pa.field("max_dose_gy", pa.float64()),
        pa.field("is_feasible", pa.bool_()),
        pa.field("rejection_reason", pa.string()),
        pa.field("tcp_eot", pa.float64()),
        pa.field("p_plus_indep", pa.float64()),
        pa.field("max_oar_ntcp", pa.float64()),
        pa.field("payload_json", pa.string()),
    ]
)
_ARROW_DATA_SCHEMA: pa.Schema = pa.schema(
    [f for f in ARROW_SCHEDULE_SCHEMA if f.name not in ("site_config", "lens")]
)


def canonicalize_schedule(
    doses: Sequence[float],
    t_starts_h: Sequence[float],
    dose_rates_gy_h: float | Sequence[float] = 360.0,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Strip 0-Gy rest days and shift the first active fraction to t_0 = 0.0 h."""
    if len(doses) != len(t_starts_h):
        raise ValueError("doses and t_starts_h must have identical length")
    if isinstance(dose_rates_gy_h, (int, float)):
        dr_seq: Sequence[float] = [float(dose_rates_gy_h)] * len(doses)
    else:
        if len(dose_rates_gy_h) != len(doses):
            raise ValueError("dose_rates_gy_h sequence must match doses length")
        dr_seq = dose_rates_gy_h

    active = [
        (float(d), float(t), float(dr))
        for d, t, dr in zip(doses, t_starts_h, dr_seq, strict=True)
        if float(d) > 0.0
    ]
    if not active:
        return (), (), ()

    active.sort(key=lambda item: item[1])
    t0 = active[0][1]
    d_canon = tuple(item[0] for item in active)
    t_canon = tuple(item[1] - t0 for item in active)
    dr_canon = tuple(item[2] for item in active)
    return d_canon, t_canon, dr_canon


def canonical_schedule_id(
    doses: Sequence[float],
    t_starts_h: Sequence[float],
    dose_rates_gy_h: float | Sequence[float] = 360.0,
) -> str:
    """Compute deterministic SHA-256 over canonical (d_i, t_i, D_dot_i) tuples."""
    d_canon, t_canon, dr_canon = canonicalize_schedule(doses, t_starts_h, dose_rates_gy_h)
    if not d_canon:
        return hashlib.sha256(b"EMPTY_SCHEDULE").hexdigest()
    payload = "|".join(
        f"{d:.6f}@{t:.6f}@{dr:.4f}"
        for d, t, dr in zip(d_canon, t_canon, dr_canon, strict=True)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ScheduleRecord:
    """Single evaluated schedule entry (feasible or rejected) for ScheduleVault."""

    schedule_id: str
    site_config: str
    lens: str
    domain: str
    n_active: int
    ott_days: float
    max_dose_gy: float
    is_feasible: bool
    rejection_reason: str
    tcp_eot: float
    p_plus_indep: float
    max_oar_ntcp: float
    payload_json: str

    @classmethod
    def from_schedule(
        cls,
        *,
        doses: Sequence[float],
        t_starts_h: Sequence[float],
        dose_rates_gy_h: float | Sequence[float] = 360.0,
        site_config: str,
        lens: str,
        domain: str,
        is_feasible: bool,
        rejection_reason: str = "",
        tcp_eot: float = 0.0,
        p_plus_indep: float = 0.0,
        max_oar_ntcp: float = 0.0,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> ScheduleRecord:
        """Build a ScheduleRecord with deterministic canonical SHA-256 ID and metrics."""
        d_c, t_c, dr_c = canonicalize_schedule(doses, t_starts_h, dose_rates_gy_h)
        sid = canonical_schedule_id(d_c, t_c, dr_c)
        n_act = len(d_c)
        if n_act > 0:
            ott_days = (t_c[-1] + d_c[-1] / dr_c[-1] - t_c[0]) / 24.0
            max_dose = max(d_c)
        else:
            ott_days = 0.0
            max_dose = 0.0
        payload: dict[str, Any] = {
            "d": [round(x, 6) for x in d_c],
            "t": [round(x, 6) for x in t_c],
            "dr": [round(x, 4) for x in dr_c],
        }
        if extra_payload:
            payload.update(extra_payload)
        return cls(
            schedule_id=sid,
            site_config=site_config,
            lens=lens,
            domain=domain,
            n_active=n_act,
            ott_days=float(ott_days),
            max_dose_gy=float(max_dose),
            is_feasible=bool(is_feasible),
            rejection_reason=rejection_reason,
            tcp_eot=float(tcp_eot),
            p_plus_indep=float(p_plus_indep),
            max_oar_ntcp=float(max_oar_ntcp),
            payload_json=json.dumps(payload, separators=(",", ":"), sort_keys=True),
        )


class ScheduleVault:
    """Streaming DuckDB + partitioned Parquet ledger for 100% of evaluated schedules."""

    def __init__(
        self,
        vault_dir: Path | str,
        *,
        flush_every: int = DEFAULT_VAULT_FLUSH_ROWS,
        compression: str = "snappy",
    ) -> None:
        if flush_every <= 0:
            raise ValueError("flush_every must be positive")
        self.vault_dir = Path(vault_dir)
        self.parquet_dir = self.vault_dir / "parquet"
        self.db_path = self.vault_dir / "schedule_vault.duckdb"
        self.flush_every = int(flush_every)
        self.compression = compression

        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)

        self._buffers: dict[str, list[Any]] = {col: [] for col in SCHEDULE_VAULT_COLUMN_NAMES}
        self._buffer_len = 0
        self._chunk_idx = 0
        ts_utc = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._run_id = f"{ts_utc}_{uuid.uuid4().hex[:8]}"
        self._total_appended = 0
        self._flushed_rows = 0

    def __enter__(self) -> ScheduleVault:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def buffered_rows(self) -> int:
        """Return number of rows currently buffered in memory."""
        return self._buffer_len

    @property
    def total_appended(self) -> int:
        """Return total rows appended across flushed chunks and active buffer."""
        return self._total_appended

    def append(self, record: ScheduleRecord) -> None:
        """Append one ScheduleRecord and flush automatically every `flush_every` rows."""
        buf = self._buffers
        buf["schedule_id"].append(record.schedule_id)
        buf["site_config"].append(record.site_config)
        buf["lens"].append(record.lens)
        buf["domain"].append(record.domain)
        buf["n_active"].append(record.n_active)
        buf["ott_days"].append(record.ott_days)
        buf["max_dose_gy"].append(record.max_dose_gy)
        buf["is_feasible"].append(record.is_feasible)
        buf["rejection_reason"].append(record.rejection_reason)
        buf["tcp_eot"].append(record.tcp_eot)
        buf["p_plus_indep"].append(record.p_plus_indep)
        buf["max_oar_ntcp"].append(record.max_oar_ntcp)
        buf["payload_json"].append(record.payload_json)

        self._buffer_len += 1
        self._total_appended += 1
        if self._buffer_len >= self.flush_every:
            self.flush()

    def append_many(self, records: Iterable[ScheduleRecord]) -> None:
        """Stream an iterable of ScheduleRecord objects into the vault."""
        for rec in records:
            self.append(rec)

    def flush(self) -> int:
        """Flush buffered rows atomically to partitioned Parquet chunks and free RAM."""
        if self._buffer_len == 0:
            return 0
        rows_to_flush = self._buffer_len
        buf = self._buffers
        groups: dict[tuple[str, str], list[int]] = {}
        for idx, (sc, ln) in enumerate(zip(buf["site_config"], buf["lens"], strict=True)):
            groups.setdefault((str(sc), str(ln)), []).append(idx)

        staged: list[tuple[Path, Path]] = []
        data_cols = _ARROW_DATA_SCHEMA.names
        try:
            for (sc, ln), idxs in groups.items():
                pdir = self.parquet_dir / f"site_config={sc}" / f"lens={ln}"
                pdir.mkdir(parents=True, exist_ok=True)
                fname = f"part_{self._run_id}_{self._chunk_idx:06d}.parquet"
                tmp_path = pdir / f"{fname}.tmp"
                sub_dict = {col: [buf[col][i] for i in idxs] for col in data_cols}
                sub_table = pa.Table.from_pydict(sub_dict, schema=_ARROW_DATA_SCHEMA)
                pq.write_table(sub_table, str(tmp_path), compression=self.compression)
                staged.append((tmp_path, pdir / fname))
                del sub_table, sub_dict
            for tmp_path, final_path in staged:
                os.replace(tmp_path, final_path)
        except Exception:
            for tmp_path, _ in staged:
                if tmp_path.exists():
                    tmp_path.unlink()
            raise

        for col_buf in self._buffers.values():
            col_buf.clear()
        self._buffer_len = 0
        self._chunk_idx += 1
        self._flushed_rows += rows_to_flush

        pa.default_memory_pool().release_unused()
        gc.collect()
        return rows_to_flush

    def close(self) -> None:
        """Flush any remaining buffered rows and register the DuckDB schedules view."""
        self.flush()
        self._register_duckdb_view()

    def _parquet_glob(self) -> str:
        return (self.parquet_dir / "**" / "*.parquet").as_posix()

    def _connect_duckdb(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=str(self.db_path))
        con.execute("PRAGMA memory_limit='160MB'")
        con.execute("PRAGMA threads=2")
        return con

    def _has_parquet_files(self) -> bool:
        return self._flushed_rows > 0 or any(self.parquet_dir.rglob("*.parquet"))

    def _register_duckdb_view(self) -> None:
        if not self._has_parquet_files():
            return
        glob_path = self._parquet_glob()
        cols_sql = ", ".join(SCHEDULE_VAULT_COLUMN_NAMES)
        with self._connect_duckdb() as con:
            con.execute(
                f"CREATE OR REPLACE VIEW schedules AS "
                f"SELECT {cols_sql} FROM read_parquet('{glob_path}', hive_partitioning=true)"
            )

    def query_summary(self) -> dict[str, int]:
        """Query exact total, feasible, rejected, and deduplicated schedule_id counts."""
        self.flush()
        if not self._has_parquet_files():
            return {
                "total_rows": 0,
                "feasible_rows": 0,
                "rejected_rows": 0,
                "unique_schedule_ids": 0,
            }
        self._register_duckdb_view()
        with self._connect_duckdb() as con:
            row = con.execute(
                """
                SELECT
                    COUNT(*)::BIGINT AS total_rows,
                    COALESCE(SUM(CASE WHEN is_feasible THEN 1 ELSE 0 END), 0)::BIGINT
                        AS feasible_rows,
                    COALESCE(SUM(CASE WHEN NOT is_feasible THEN 1 ELSE 0 END), 0)::BIGINT
                        AS rejected_rows,
                    COUNT(DISTINCT schedule_id)::BIGINT AS unique_schedule_ids
                FROM schedules
                """
            ).fetchone()
        assert row is not None
        return {
            "total_rows": int(row[0]),
            "feasible_rows": int(row[1]),
            "rejected_rows": int(row[2]),
            "unique_schedule_ids": int(row[3]),
        }

    def describe_schema(self) -> list[tuple[str, str]]:
        """Return (column_name, duckdb_type) pairs for the registered schedules view."""
        self._register_duckdb_view()
        with self._connect_duckdb() as con:
            rows = con.execute("DESCRIBE schedules").fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]
