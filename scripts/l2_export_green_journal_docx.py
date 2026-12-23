"""Export Level 2 Green Journal Markdown bundle into Elsevier Editorial Manager DOCX files.

Expands {{TABLE:<stem>}} placeholders programmatically from manuscript/green_journal_l2/tables/
to guarantee 100% numeric parity between CSV tables and submission .docx files.
"""

from __future__ import annotations

import re
import sys

from rfie.config import REPO_ROOT

# Reuse verified booktabs, line-number, bold-outer-first, and metadata helpers.

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from export_green_journal_docx import _render_markdown_to_doc

_BUNDLE = REPO_ROOT / "manuscript" / "green_journal_l2"
_TABLES = _BUNDLE / "tables"
_OUT = _BUNDLE / "submission_docx"
_TMP = _BUNDLE / "_expanded_tmp"
_TBL_RE = re.compile(r"^\{\{TABLE:([A-Za-z0-9_]+)\}\}$", re.MULTILINE)


def _expand_tables(md_text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tpath = _TABLES / f"{m.group(1)}.md"
        if not tpath.is_file():
            raise FileNotFoundError(f"Missing table Markdown: {tpath}")
        return tpath.read_text(encoding="utf-8").strip()

    return _TBL_RE.sub(_repl, md_text)


def main() -> int:
    _OUT.mkdir(parents=True, exist_ok=True)
    _TMP.mkdir(parents=True, exist_ok=True)

    specs = (
        ("01_Cover_Letter.md", "01_Cover_Letter.docx", 11.0, 1.15, 0.9, 8.0, False, False, False),
        ("02_Title_Page.md", "02_Title_Page.docx", 9.5, 1.05, 0.55, 7.8, False, False, True),
        ("03_Highlights.md", "03_Highlights.docx", 11.5, 1.35, 1.0, 9.0, True, False, False),
        ("04_Manuscript_Blinded.md", "04_Manuscript_Blinded.docx", 11.0, 1.5, 0.9, 6.8, True, True, True),  # noqa: E501
        ("05_Supplementary_Material_Blinded.md", "05_Supplementary_Material_Blinded.docx", 9.5, 1.15, 0.75, 5.5, True, False, True),  # noqa: E501
    )
    try:
        for src_name, dst_name, fpt, lsp, mgn, tpt, blind, lnum, pnum in specs:
            src_p = _BUNDLE / src_name
            exp_p = _TMP / src_name
            exp_p.write_text(_expand_tables(src_p.read_text(encoding="utf-8")), encoding="utf-8")
            _render_markdown_to_doc(
                exp_p, _OUT / dst_name,
                font_pt=fpt, line_spacing=lsp, margin_in=mgn, table_pt=tpt,
                blinded=blind, line_numbers=lnum, page_numbers=pnum,
            )
            print(f"Exported {_OUT.relative_to(REPO_ROOT) / dst_name}")
    finally:
        for f in _TMP.glob("*.md"):
            f.unlink()
        if _TMP.exists():
            _TMP.rmdir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
