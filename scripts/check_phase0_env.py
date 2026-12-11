"""Phase 0A environment & PyTorch CUDA inspection script for RFIE."""

from __future__ import annotations

import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPO_ROOT / "audits" / "phase0_env_manifest.json"


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def collect_environment_manifest() -> dict[str, Any]:
    """Collect host CPU/RAM, core dependency versions, and PyTorch CUDA availability."""
    vm = psutil.virtual_memory()
    warnings_list: list[str] = []

    torch_info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "devices": [],
        "rtx_4060_detected": False,
    }

    try:
        import torch  # type: ignore[import-not-found]

        torch_info["installed"] = True
        torch_info["version"] = str(torch.__version__)
        torch_info["cuda_version"] = getattr(torch.version, "cuda", None)
        cuda_ok = bool(torch.cuda.is_available())
        torch_info["cuda_available"] = cuda_ok
        if cuda_ok:
            count = int(torch.cuda.device_count())
            torch_info["device_count"] = count
            devices: list[dict[str, Any]] = []
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                name = str(props.name)
                vram_gb = round(float(props.total_memory) / (1024.0**3), 3)
                devices.append({"index": idx, "name": name, "vram_gb": vram_gb})
                if "4060" in name:
                    torch_info["rtx_4060_detected"] = True
            torch_info["devices"] = devices
        else:
            msg = (
                "PyTorch is installed, but torch.cuda.is_available() returned False; "
                "running in CPU fallback mode."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            warnings_list.append(msg)
    except ImportError:
        msg = (
            "PyTorch is not installed; skipping CUDA device inspection "
            "(CPU-only environment)."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        warnings_list.append(msg)

    core_packages = {
        pkg: _pkg_version(pkg)
        for pkg in ("numpy", "scipy", "duckdb", "pyarrow", "psutil", "pytest", "ruff", "mypy")
    }

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_logical_cores": psutil.cpu_count(logical=True),
            "cpu_physical_cores": psutil.cpu_count(logical=False),
            "ram_total_gb": round(float(vm.total) / (1024.0**3), 3),
            "ram_available_gb": round(float(vm.available) / (1024.0**3), 3),
        },
        "core_packages": core_packages,
        "pytorch": torch_info,
        "warnings": warnings_list,
    }


def main() -> int:
    """Write audits/phase0_env_manifest.json and print a concise summary."""
    manifest = collect_environment_manifest()
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {AUDIT_PATH}")
    print(
        f"Python {manifest['python']['version']} | "
        f"RAM {manifest['host']['ram_total_gb']} GB | "
        f"PyTorch installed={manifest['pytorch']['installed']} | "
        f"CUDA available={manifest['pytorch']['cuda_available']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
