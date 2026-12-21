"""Export Green Journal Markdown bundle into Elsevier Editorial Manager DOCX files."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

from rfie.config import REPO_ROOT

_BOLD_RE = re.compile(r"\*\*([\s\S]+?)\*\*")
_INLINE_RE = re.compile(r"(\*[^*\n]+\*|`[^`\n]+`)")
_MATH_RE = re.compile(r"(\$\$[^$]+\$\$|\$[^$\n]+\$|\\\([^)]+\\\)|\\\[[^\]]+\\\])")
_LATEX_MAP: tuple[tuple[str, str], ...] = (
    (r"\hat{R}", "R\u0302"), (r"\Delta", "\u0394"), (r"\alpha", "\u03b1"), (r"\beta", "\u03b2"),
    (r"\tau", "\u03c4"), (r"\rho", "\u03c1"), (r"\mu", "\u03bc"), (r"\lambda", "\u03bb"), (r"\nu", "\u03bd"),  # noqa: E501
    (r"\log", "log"), (r"\%", "%"), (r"{,}", ","),
    (r"\le", "\u2264"), (r"\ge", "\u2265"), (r"\pm", "\u00b1"), (r"\times", "\u00d7"), (r"\to", "\u2192"),  # noqa: E501
    (r"\prod", "\u220f"), (r"\sum", "\u2211"), (r"\in", "\u2208"), (r"\cdot", "\u00b7"),
    (r"\{", "{"), (r"\}", "}"), (r"\,", " "), (r"\ ", " "),
)


def _strip_core_props(doc: Any) -> None:
    cp = doc.core_properties
    cp.author = ""
    cp.last_modified_by = ""
    cp.comments = ""
    cp.subject = ""
    cp.title = ""
    cp.keywords = ""


def _enable_continuous_line_numbers(doc: Any) -> None:
    for sec in doc.sections:
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1")
        ln.set(qn("w:restart"), "continuous")
        sec._sectPr.append(ln)


def _add_page_number_footer(doc: Any) -> None:
    for sec in doc.sections:
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r1 = p.add_run("Page ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(10)
        fld = parse_xml(
            f'<w:fldSimple {nsdecls("w")} w:instr="PAGE">'
            f'<w:r><w:t>1</w:t></w:r></w:fldSimple>'
        )
        p._p.append(fld)


def _emit_plain_run(
    p: Any, txt: str, font_pt: float, *, bold: bool = False, italic: bool = False,
    sub: bool = False, sup: bool = False,
) -> None:
    if not txt:
        return
    r = p.add_run(txt)
    r.font.name = "Times New Roman"
    r.font.size = Pt(font_pt)
    r.bold = bold
    r.italic = italic
    if sub:
        r.font.subscript = True
    if sup:
        r.font.superscript = True


def _render_math_runs(
    p: Any, expr: str, font_pt: float, base_italic: bool, *, bold: bool = False
) -> None:
    s = re.sub(r"\\(?:mathrm|text)\{([^}]*)\}", r"\1", expr)
    for k, v in _LATEX_MAP:
        s = s.replace(k, v)
    s = re.sub(r"\\[A-Za-z]+", "", re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s))
    i = 0
    while i < len(s):
        if s[i] in ("_", "^") and i + 1 < len(s):
            kind = s[i]
            end = s.find("}", i + 2) if s[i + 1] == "{" else -1
            inner, nxt = (s[i + 2 : end], end + 1) if end != -1 else (s[i + 1], i + 2)
            _emit_plain_run(p, inner, font_pt, bold=bold, italic=base_italic, sub=(kind == "_"), sup=(kind == "^"))  # noqa: E501
            i = nxt
            continue
        j = i
        while j < len(s) and s[j] not in ("_", "^"):
            j += 1
        _emit_plain_run(p, s[i:j], font_pt, bold=bold, italic=base_italic)
        i = j


def _add_inline_runs(
    p: Any, text: str, font_pt: float, base_italic: bool = False, *, base_bold: bool = False
) -> None:
    """Render bold spans outer-first so math/code inside **...** never leaks literal asterisks."""
    pos = 0
    for bm in _BOLD_RE.finditer(text):
        if bm.start() > pos:
            _emit_math_and_inline(p, text[pos : bm.start()], font_pt, base_italic, bold=base_bold)
        _emit_math_and_inline(p, bm.group(1), font_pt, base_italic, bold=True)
        pos = bm.end()
    if pos < len(text):
        _emit_math_and_inline(p, text[pos:], font_pt, base_italic, bold=base_bold)


def _emit_math_and_inline(
    p: Any, text: str, font_pt: float, base_italic: bool, *, bold: bool = False
) -> None:
    pos = 0
    for mm in _MATH_RE.finditer(text):
        if mm.start() > pos:
            _emit_text_only(p, text[pos : mm.start()], font_pt, base_italic, bold=bold)
        tok = mm.group(0)
        inner = tok[2:-2] if (tok.startswith("$$") or tok.startswith("\\")) else tok[1:-1]
        _render_math_runs(p, inner.strip(), font_pt, base_italic, bold=bold)
        pos = mm.end()
    if pos < len(text):
        _emit_text_only(p, text[pos:], font_pt, base_italic, bold=bold)


def _emit_text_only(
    p: Any, clean: str, font_pt: float, base_italic: bool, *, bold: bool = False
) -> None:
    pos = 0
    for m in _INLINE_RE.finditer(clean):
        if m.start() > pos:
            _emit_plain_run(p, clean[pos : m.start()], font_pt, bold=bold, italic=base_italic)
        tok = m.group(0)
        inner = tok[1:-1]
        if tok.startswith("*"):
            _emit_plain_run(p, inner, font_pt, bold=bold, italic=True)
        else:
            _emit_plain_run(p, inner, font_pt, bold=bold, italic=base_italic)
        pos = m.end()
    if pos < len(clean):
        _emit_plain_run(p, clean[pos:], font_pt, bold=bold, italic=base_italic)


def _style_booktabs_table(tbl: Any, ncols: int, width_in: float, cell_pt: float) -> None:
    tbl.autofit = False
    col_w = Inches(width_in / max(1, ncols))
    tbl._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none"/><w:left w:val="none"/>'
        '<w:right w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
    ))
    for r_idx, row in enumerate(tbl.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for cell in row.cells:
            cell.width = col_w
            tc_pr = cell._tc.get_or_add_tcPr()
            if r_idx == 0:
                tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="EAEAEA"/>'))
                tc_pr.append(parse_xml(
                    f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" '
                    'w:space="0" w:color="000000"/></w:tcBorders>'
                ))
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
                for run in p.runs:
                    run.font.name, run.font.size = "Times New Roman", Pt(cell_pt)
                    if r_idx == 0:
                        run.bold = True


def _is_table_sep(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and set(s.replace("|", "").replace("-", "").replace(":", "").strip()) == set()  # noqa: E501


def _parse_pipe_row(line: str) -> list[str]:
    parts = [c.strip() for c in line.strip().strip("|").split("|")]
    return parts


def _render_markdown_to_doc(
    md_path: Path,
    out_path: Path,
    *,
    font_pt: float,
    line_spacing: float,
    margin_in: float,
    table_pt: float,
    blinded: bool,
    line_numbers: bool,
    page_numbers: bool,
) -> None:
    doc = Document()
    doc.core_properties.created = datetime(2026, 12, 21, 12, 0, 0)
    doc.core_properties.modified = datetime(2026, 12, 21, 12, 0, 0)
    for sec in doc.sections:
        sec.top_margin = Inches(margin_in)
        sec.bottom_margin = Inches(margin_in)
        sec.left_margin = Inches(margin_in)
        sec.right_margin = Inches(margin_in)
    if line_numbers:
        _enable_continuous_line_numbers(doc)
    if page_numbers:
        _add_page_number_footer(doc)
    if blinded:
        _strip_core_props(doc)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(font_pt)
    normal.paragraph_format.line_spacing = line_spacing
    normal.paragraph_format.space_after = Pt(4)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    usable_w = 8.5 - 2.0 * margin_in
    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = line_spacing
            _render_math_runs(p, s[2:-2].strip(), font_pt, base_italic=True)
            i += 1
            continue
        if s.startswith("|") and i + 1 < len(lines) and _is_table_sep(lines[i + 1]):
            hdr = _parse_pipe_row(s)
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_parse_pipe_row(lines[i]))
                i += 1
            tbl = doc.add_table(rows=1 + len(rows), cols=len(hdr))
            for c_idx, val in enumerate(hdr):
                _add_inline_runs(tbl.rows[0].cells[c_idx].paragraphs[0], val, table_pt)
            for r_idx, r_vals in enumerate(rows, start=1):
                for c_idx, val in enumerate(r_vals[: len(hdr)]):
                    _add_inline_runs(tbl.rows[r_idx].cells[c_idx].paragraphs[0], val, table_pt)
            _style_booktabs_table(tbl, len(hdr), usable_w, table_pt)
            continue
        if s.startswith("#"):
            lvl = len(s) - len(s.lstrip("#"))
            txt = s[lvl:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = line_spacing
            p.paragraph_format.space_before = Pt(8 if lvl <= 2 else 5)
            p.paragraph_format.space_after = Pt(3)
            _add_inline_runs(p, txt, font_pt + (2.0 if lvl == 1 else 0.5), base_bold=True)
            i += 1
            continue
        if s.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.line_spacing = line_spacing
            _add_inline_runs(p, s[2:].strip(), font_pt, base_italic=True)
            i += 1
            continue
        if s.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.line_spacing = line_spacing
            _add_inline_runs(p, s[2:].strip(), font_pt)
            i += 1
            continue

        # Merge wrapped prose lines within the same paragraph
        buf = [s]
        while (
            i + 1 < len(lines)
            and lines[i + 1].strip()
            and not lines[i + 1].strip().startswith(("#", "|", "> ", "- ", "---", "$$"))
        ):
            i += 1
            buf.append(lines[i].strip())
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = line_spacing
        joined = " ".join(buf)
        if re.match(r"^(?:\*\*)?(?:Supplementary )?Table\s+(?:S?\d+)", joined):
            p.paragraph_format.keep_with_next = True
        _add_inline_runs(p, joined, font_pt)
        i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def export_all_docx() -> list[Path]:
    """Export all 5 Green Journal Markdown documents to Word DOCX."""
    gj = REPO_ROOT / "manuscript" / "green_journal"
    out = gj / "docx"
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("cover_letter_green_journal.md", "01_Cover_Letter.docx",
         dict(font_pt=11.0, line_spacing=1.0, margin_in=1.0, table_pt=9.5, blinded=False, line_numbers=False, page_numbers=False)),  # noqa: E501
        ("title_page.md", "02_Title_Page.docx",
         dict(font_pt=11.0, line_spacing=1.5, margin_in=1.0, table_pt=9.5, blinded=False, line_numbers=False, page_numbers=False)),  # noqa: E501
        ("highlights.md", "03_Highlights.docx",
         dict(font_pt=11.0, line_spacing=1.0, margin_in=1.0, table_pt=9.5, blinded=False, line_numbers=False, page_numbers=False)),  # noqa: E501
        ("manuscript_main_green_journal.md", "04_Manuscript_Blinded.docx",
         dict(font_pt=12.0, line_spacing=2.0, margin_in=1.0, table_pt=9.5, blinded=True, line_numbers=True, page_numbers=True)),  # noqa: E501
        ("supplementary_material_green_journal.md", "05_Supplementary_Material_Blinded.docx",
         dict(font_pt=11.0, line_spacing=1.15, margin_in=0.85, table_pt=9.0, blinded=True, line_numbers=False, page_numbers=True)),  # noqa: E501
    ]
    written: list[Path] = []
    for src_name, dst_name, kw in specs:
        dst = out / dst_name
        _render_markdown_to_doc(gj / src_name, dst, **kw)
        written.append(dst)
    return written


def main() -> int:
    paths = export_all_docx()
    for p in paths:
        print(f"Exported {p.relative_to(REPO_ROOT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
