"""Deterministic offline unit tests for Phase 1B radiobiology registry & Belderbos audit."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from rfie.config import MANIFEST_DIR, REPO_ROOT
from rfie.data.belderbos_audit import audit_belderbos_provenance
from rfie.data.radiobio_ingest import ingest_radiobio_registries
from rfie.data.radiobio_schema import (
    assert_single_evidence_domain,
    compute_experiment_identity_key,
    compute_record_content_hash,
    normalize_photon_modality,
    validate_radiobio_record,
)


def _load_runner_mod() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_phase1b_radiobio_registry",
        REPO_ROOT / "scripts" / "run_phase1b_radiobio_registry.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_minimal_xlsx(path: Path) -> None:
    """Create minimal valid XLSX matching Matsui 2019 SD1 sheet layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="inlineStr"><is><t>SD1</t></is></c></row>'
        '<row r="2">'
        '<c r="A2" t="inlineStr"><is><t>Cell Line</t></is></c>'
        '<c r="B2" t="inlineStr"><is><t>PMID</t></is></c>'
        '<c r="C2" t="inlineStr"><is><t>Data Source</t></is></c>'
        '<c r="E2" t="inlineStr"><is><t>Radiation Type</t></is></c>'
        '<c r="F2" t="inlineStr"><is><t>Dose Rate (Gy/min)</t></is></c>'
        '<c r="G2" t="inlineStr"><is><t>SF2</t></is></c>'
        '<c r="H2" t="inlineStr"><is><t>SF4</t></is></c>'
        '</row>'
        '<row r="3">'
        '<c r="A3" t="inlineStr"><is><t>A549</t></is></c>'
        '<c r="B3"><v>12345678</v></c>'
        '<c r="C3" t="inlineStr"><is><t>Fig 1</t></is></c>'
        '<c r="E3" t="inlineStr"><is><t>\u03b3-rays</t></is></c>'
        '<c r="F3" t="inlineStr"><is><t>NA</t></is></c>'
        '<c r="G3"><v>0.65</v></c>'
        '<c r="H3"><v>0.28</v></c>'
        '</row>'
        '<row r="4">'
        '<c r="A4" t="inlineStr"><is><t>A549</t></is></c>'
        '<c r="B4"><v>99999999</v></c>'
        '<c r="E4" t="inlineStr"><is><t>Carbon-12 ion</t></is></c>'
        '<c r="G4"><v>0.30</v></c>'
        '</row>'
        "</sheetData></worksheet>"
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheets><sheet name="SD1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def test_photon_only_filter_excludes_ions_and_counts(tmp_path: Path) -> None:
    """PIDE parser keeps photon modalities only and tallies non-photon exclusions."""
    assert normalize_photon_modality("X-rays") == "x-ray"
    assert normalize_photon_modality("\u03b3-rays") == "gamma"
    assert normalize_photon_modality("Carbon-12 ion") is None
    assert normalize_photon_modality("Proton") is None

    pide_csv = tmp_path / "raw" / "pide" / "pide_sample.csv"
    pide_csv.parent.mkdir(parents=True)
    pide_csv.write_text(
        "cell_line,radiation_modality,publication_id,alpha,beta\n"
        "V79,X-rays,PUB1,0.18,0.03\n"
        "V79,\u03b3-rays,PUB2,0.20,0.025\n"
        "V79,Co-60,PUB3,0.19,0.028\n"
        "V79,Carbon-12,PUB4,0.85,0.05\n"
        "V79,Proton,PUB5,0.32,0.04\n"
        "V79,Neutron,PUB6,0.95,0.01\n",
        encoding="utf-8",
    )
    audit = ingest_radiobio_registries(
        raw_root=tmp_path / "raw", processed_root=tmp_path / "proc", allow_network=False
    )
    assert audit["sources"]["pide"]["status"] == "INGESTED"
    assert audit["sources"]["pide"]["raw_rows"] == 6
    assert audit["sources"]["pide"]["non_photon_excluded"] == 3
    assert audit["sources"]["pide"]["accepted_rows"] == 3


def test_schema_validation_errors() -> None:
    """Invalid domains, missing DOIs, NaN/Inf, negative doses, and bad SF raise ValueError."""
    base = {
        "evidence_domain": "in_vitro",
        "source_registry": "pide",
        "source_doi_or_id": "10.1000/xyz",
        "cell_line_or_cohort": "A549",
        "radiation_modality": "x-ray",
        "dose_gy": 2.0,
        "surviving_fraction": 0.55,
    }
    bad_cases = [
        {**base, "evidence_domain": "mouse_unknown"},
        {**base, "evidence_domain": ""},
        {**base, "source_doi_or_id": ""},
        {**base, "dose_gy": -1.0},
        {**base, "time_hours": -0.5},
        {**base, "alpha_gy_inv": float("nan")},
        {**base, "beta_gy_inv2": float("inf")},
        {**base, "surviving_fraction": 0.0},
        {**base, "surviving_fraction": -0.2},
        {**base, "surviving_fraction": 1.6},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            validate_radiobio_record(bad)


def test_cross_domain_pooling_rejected(tmp_path: Path) -> None:
    """Mixing domains raises ValueError; multi-domain inputs emit separate Parquets."""
    r_iv = validate_radiobio_record({
        "evidence_domain": "in_vitro", "source_registry": "clarifi",
        "source_doi_or_id": "D1", "cell_line_or_cohort": "C1",
        "radiation_modality": "x-ray", "dose_gy": 2.0, "surviving_fraction": 0.5,
    })
    r_hc = validate_radiobio_record({
        "evidence_domain": "human_clinical", "source_registry": "clarifi",
        "source_doi_or_id": "D2", "cell_line_or_cohort": "CohortA",
        "radiation_modality": "linac", "dose_gy": 2.0, "surviving_fraction": 0.8,
    })
    with pytest.raises(ValueError, match="Cross-domain pooling prohibited"):
        assert_single_evidence_domain([r_iv, r_hc])

    clar_csv = tmp_path / "raw" / "clarifi" / "clarifi_split.csv"
    clar_csv.parent.mkdir(parents=True)
    clar_csv.write_text(
        "CCLE Name,Depmap ID,mSF2,evidence_domain\n"
        "A549_LUNG,ACH-1,0.62,in_vitro\n"
        "XENO_1,ACH-2,0.58,in_vivo\n",
        encoding="utf-8",
    )
    audit = ingest_radiobio_registries(
        raw_root=tmp_path / "raw", processed_root=tmp_path / "proc", allow_network=False
    )
    assert audit["domains"]["in_vitro"]["unique_records"] == 1
    assert audit["domains"]["in_vivo"]["unique_records"] == 1
    assert audit["domains"]["human_clinical"]["unique_records"] == 0
    assert pq.read_table(tmp_path / "proc" / "in_vitro_registry.parquet").num_rows == 1
    assert pq.read_table(tmp_path / "proc" / "in_vivo_registry.parquet").num_rows == 1


def test_two_tier_dedup_and_matsui_xlsx(tmp_path: Path) -> None:
    """Exact duplicates collapse while distinct doses share experiment_identity_key."""
    _write_minimal_xlsx(tmp_path / "raw" / "matsui_2019" / "matsui_test.xlsx")
    pide_csv = tmp_path / "raw" / "pide" / "dups.csv"
    pide_csv.parent.mkdir(parents=True)
    pide_csv.write_text(
        "cell_line,radiation_modality,publication_id,dose_gy,surviving_fraction\n"
        "HeLa,X-rays,DOI1,2.0,0.50\n"
        "HeLa,X-rays,DOI1,2.0,0.50\n"
        "HeLa,X-rays,DOI1,4.0,0.20\n",
        encoding="utf-8",
    )
    audit = ingest_radiobio_registries(
        raw_root=tmp_path / "raw", processed_root=tmp_path / "proc", allow_network=False
    )
    # Matsui emits 2 photon rows (SF2 & SF4 for A549) sharing 1 key; excludes 1 Carbon-12 row.
    assert audit["sources"]["matsui_2019"]["accepted_rows"] == 2
    assert audit["sources"]["matsui_2019"]["non_photon_excluded"] == 1
    # PIDE has 3 rows -> 1 exact duplicate removed, 2 distinct dose points preserved.
    iv = audit["domains"]["in_vitro"]
    assert iv["exact_content_duplicates_removed"] == 1
    assert iv["unique_records"] == 4
    assert iv["unique_experiment_identity_keys"] == 2

    tbl = pq.read_table(tmp_path / "proc" / "in_vitro_registry.parquet").to_pylist()
    assert len({r["record_content_hash"] for r in tbl}) == 4
    assert compute_experiment_identity_key(tbl[0]) == tbl[0]["experiment_identity_key"]
    assert compute_record_content_hash(tbl[0]) == tbl[0]["record_content_hash"]


def test_missing_upstream_generates_manual_manifest_zero_fabrication(tmp_path: Path) -> None:
    """Missing sources emit MANUAL_DOWNLOAD_MANIFEST.md with zero fabricated rows/Parquets."""
    mod = _load_runner_mod()
    manifest_out = tmp_path / "MANUAL_DOWNLOAD_MANIFEST.md"
    rad, bel, written = mod.run_phase1b_pipeline(
        raw_radiobio_root=tmp_path / "raw",
        processed_radiobio_root=tmp_path / "proc",
        literature_dir=tmp_path / "lit",
        radiobio_audit_path=tmp_path / "rad_audit.json",
        belderbos_audit_path=tmp_path / "bel_audit.json",
        manual_manifest_path=manifest_out,
        allow_network=False,
    )
    assert written == manifest_out and manifest_out.is_file()
    text = manifest_out.read_text(encoding="utf-8")
    for sid in ("pide", "storedb_hrs_irr", "clarifi", "matsui_2019", "belderbos_2005_full_text"):
        assert sid in text
    assert all(s["status"] == "MANUAL_DOWNLOAD_REQUIRED" for s in rad["sources"].values())
    assert all(d["unique_records"] == 0 for d in rad["domains"].values())
    assert not (tmp_path / "proc").exists()
    assert bel["status"] == "PENDING_MANUAL_FULL_TEXT_CHECK"


def test_belderbos_audit_read_only_and_local_text_extraction(tmp_path: Path) -> None:
    """Belderbos audit never mutates clinical_ntcp_registry.csv and extracts local evidence."""
    csv_path = MANIFEST_DIR / "clinical_ntcp_registry.csv"
    before_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    lit_dir = tmp_path / "lit"
    lit_dir.mkdir(parents=True)
    res_missing = audit_belderbos_provenance(literature_dir=lit_dir, allow_network=False)
    assert res_missing["status"] == "PENDING_MANUAL_FULL_TEXT_CHECK"
    assert res_missing["manifest_mutated"] is False
    assert res_missing["manifest_frozen_row"]["expected_total_cohort_N"] == 156
    assert res_missing["manifest_frozen_row"]["expected_nonconcurrent_subgroup_n"] == 119

    (lit_dir / "belderbos_2005.txt").write_text(
        "We analyzed 156 patients (n=74 RT-alone, n=45 sequential CRT, n=37 concurrent CRT). "
        "LKB parameters: TD50=47 Gy (41-60 Gy), n=0.69 (0.18-6.3) and m=0.36 (0.25-0.55). "
        "The data was binned in groups of 17 patients (7 bins = 119 non-concurrent patients).",
        encoding="utf-8",
    )
    res_local = audit_belderbos_provenance(literature_dir=lit_dir, allow_network=False)
    assert res_local["status"] == "VERIFIED_FULL_TEXT_ZERO_EXCLUSIONS_N119"
    assert res_local["local_full_text"]["verified_nonconcurrent_n119_zero_exclusions"] is True
    tokens = res_local["local_full_text"]["tokens_found"]
    assert all(tokens.values())
    assert len(res_local["local_full_text"]["evidence_snippets"]) >= 1
    assert json.loads(json.dumps(res_local))["manifest_frozen_row"]["TD50_Gy"] == 47.0

    after_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert before_sha == after_sha


def test_pide_paired_columns_and_two_tier_dedup(tmp_path: Path) -> None:
    """PIDE parser drops ion columns, collapses replicates, and groups mein19 pairs."""
    pide_csv = tmp_path / "raw" / "pide" / "PIDE database.csv"
    pide_csv.parent.mkdir(parents=True)
    pide_csv.write_text(
        "#Publication,PublicationName,#PhotonExp,Cells,CellClass,CellOrigin,"
        "PhotonRadiation,Ion,Charge,LET,Energy,ai_paper,bi_paper,ax_fit,bx_fit,ax_paper,bx_paper\n"
        "125,mein19,1,Renca,t,r,60Co,12C,6,50,200,0.9,0.01,NA,NA,0.034,0.018\n"
        "125,mein19,1,Renca,t,r,60Co,Proton,1,5,100,0.4,0.02,NA,NA,0.034,0.018\n"
        "125,mein19,1,Renca,t,r,60Co,4He,2,20,150,0.7,0.03,NA,NA,0.050,0.023\n"
        "99,unspec99,2,V79,n,r,N/A,12C,6,60,180,0.8,0.02,0.22,0.02,0.21,0.02\n",
        encoding="utf-8",
    )
    audit = ingest_radiobio_registries(
        raw_root=tmp_path / "raw", processed_root=tmp_path / "proc", allow_network=False
    )
    pide_s = audit["sources"]["pide"]
    assert pide_s["non_photon_columns_discarded"] is True
    assert pide_s["rows_with_ion_columns_stripped"] == 4
    assert pide_s["unresolved_photon_reference_rows"] == 1
    iv = audit["domains"]["in_vitro"]
    assert iv["exact_content_duplicates_removed"] == 1
    assert iv["unique_records"] == 3
    assert iv["unique_experiment_identity_keys"] == 2
    assert iv["strict_photon_confirmed_unique_records"] == 2
    assert iv["unresolved_modality_sensitivity_records"] == 1
    rows = pq.read_table(tmp_path / "proc" / "in_vitro_registry.parquet").to_pylist()
    unres = [r for r in rows if r["radiation_modality"] == "unresolved_photon_reference"]
    conf = [r for r in rows if r["radiation_modality"] != "unresolved_photon_reference"]
    assert len(unres) == 1
    assert unres[0]["strict_photon_confirmed"] is False
    assert unres[0]["modality_uncertainty_sensitivity"] is True
    assert all(r["strict_photon_confirmed"] is True for r in conf)
    assert all(r["modality_uncertainty_sensitivity"] is False for r in conf)
    for r in rows:
        meta = json.loads(r["raw_metadata_json"])
        assert not any(k in meta for k in ("ai_paper", "bi_paper", "LET", "Ion"))


def test_storedb_block_xlsx_and_non_photon_exclusion(tmp_path: Path) -> None:
    """STOREDB block parser accepts photon datasets and rejects ion/beta blocks."""
    rows_xml = [
        '<row r="1"><c r="A1" t="inlineStr"><is><t>Articles</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>D [Gy]</t></is></c>'
        '<c r="C1" t="inlineStr"><is><t>Surviving fraction</t></is></c>'
        '<c r="Z1" t="inlineStr"><is><t>Cell type</t></is></c>'
        '<c r="AA1" t="inlineStr"><is><t>Radiation properties</t></is></c></row>',
        '<row r="2"><c r="A2"><v>1</v></c><c r="B2"><v>0.2</v></c><c r="C2"><v>0.9</v></c>'
        '<c r="Z2" t="inlineStr"><is><t>HT29</t></is></c>'
        '<c r="AA2" t="inlineStr"><is><t>X-ray</t></is></c></row>',
        '<row r="3"><c r="A3"><v>1993</v></c><c r="B3"><v>2.0</v></c><c r="C3"><v>0.65</v></c>'
        '<c r="AA3" t="inlineStr"><is><t>240 kVp</t></is></c></row>',
        '<row r="4"><c r="A4" t="inlineStr"><is><t>https://doi.org/10.1080/ds1</t></is></c></row>',
        '<row r="5"><c r="A5"><v>51</v></c><c r="B5"><v>1.0</v></c><c r="C5"><v>0.8</v></c>'
        '<c r="Z5" t="inlineStr"><is><t>T98G</t></is></c>'
        '<c r="AA5" t="inlineStr"><is><t>60Co \u03b3 radiation</t></is></c></row>',
        '<row r="6"><c r="A6"><v>52</v></c><c r="B6"><v>1.0</v></c><c r="C6"><v>0.4</v></c>'
        '<c r="Z6" t="inlineStr"><is><t>V79</t></is></c>'
        '<c r="AA6" t="inlineStr"><is><t>12C ion radiation</t></is></c></row>',
        '<row r="7"><c r="A7"><v>53</v></c><c r="B7"><v>1.0</v></c><c r="C7"><v>0.3</v></c>'
        '<c r="Z7" t="inlineStr"><is><t>V79</t></is></c>'
        '<c r="AA7" t="inlineStr"><is><t>4He2+</t></is></c></row>',
        '<row r="8"><c r="A8"><v>54</v></c><c r="B8"><v>1.0</v></c><c r="C8"><v>0.5</v></c>'
        '<c r="Z8" t="inlineStr"><is><t>V79</t></is></c>'
        '<c r="AA8" t="inlineStr"><is><t>proton</t></is></c></row>',
        '<row r="9"><c r="A9"><v>55</v></c><c r="B9"><v>1.0</v></c><c r="C9"><v>0.7</v></c>'
        '<c r="Z9" t="inlineStr"><is><t>V79</t></is></c>'
        '<c r="AA9" t="inlineStr"><is><t>32P-\u03b2 radiation</t></is></c></row>',
    ]
    xlsx = tmp_path / "raw" / "storedb_hrs_irr" / "database_v2.xlsx"
    xlsx.parent.mkdir(parents=True)
    with zipfile.ZipFile(xlsx, "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="Database" sheetId="1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{''.join(rows_xml)}</sheetData></worksheet>",
        )
    audit = ingest_radiobio_registries(
        raw_root=tmp_path / "raw", processed_root=tmp_path / "proc", allow_network=False
    )
    st = audit["sources"]["storedb_hrs_irr"]
    assert st["datasets_total"] == 6
    assert (st["datasets_photon"], st["datasets_non_photon_excluded"]) == (2, 4)
    assert (st["non_photon_excluded"], st["accepted_rows"]) == (4, 3)
    pq_rows = pq.read_table(tmp_path / "proc" / "in_vitro_registry.parquet").to_pylist()
    assert any(json.loads(r["raw_metadata_json"]).get("polgar_red_flag") for r in pq_rows)
