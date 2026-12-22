"""Deprecated legacy entry point delegating to scripts/l2_verify_green_journal_bundle.py."""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from l2_verify_green_journal_bundle import main as l2_verify_main


def main() -> int:
    print(
        "[DEPRECATED] scripts/verify_manuscript_numbers.py now delegates to "
        "scripts/l2_verify_green_journal_bundle.py (canonical bundle: "
        "manuscript/green_journal_l2/04_Manuscript_Blinded.md).",
        file=sys.stderr,
    )
    return int(l2_verify_main())


if __name__ == "__main__":
    raise SystemExit(main())
