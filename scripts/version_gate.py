"""Version gate (runbook §4 "Environment"; smoke test 2). Run before loading any model.

    env -u PYTHONPATH python scripts/version_gate.py --out /tmp/run_out/<run>/version_gate.json
    env -u PYTHONPATH python scripts/version_gate.py --discover   # first session only

Prints GPU name, driver, CUDA (driver and torch build), torch, vllm,
transformers, huggingface-hub and Python, and compares the packages with the
pins in requirements_pinned.txt. Exit code 1 on any mismatch, or when
requirements_pinned.txt does not exist (unless --discover, which prints the
same report, never passes, and exits 0 so the first session can choose
versions).
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GATED = ["torch", "vllm", "transformers", "huggingface-hub"]


def pinned_versions(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s;#]+)", line)
        if m:
            pins[m[1].lower().replace("_", "-")] = m[2]
    return pins


def installed(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def gpu_info() -> dict:
    info = {}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        rows = [r.split(", ") for r in q.stdout.strip().splitlines() if r.strip()]
        info["gpus"] = [{"name": r[0], "driver": r[1], "memory": r[2]} for r in rows]
        v = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r"CUDA Version:\s*([\d.]+)", v)
        info["driver_cuda"] = m[1] if m else None
    except Exception as e:  # noqa: BLE001
        info["error"] = f"nvidia-smi failed: {type(e).__name__}"
    try:
        import torch
        info["torch_cuda_build"] = torch.version.cuda
        info["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["torch_device"] = torch.cuda.get_device_name(0)
            info["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = f"{type(e).__name__}: {e}"
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pins", type=Path, default=REPO_ROOT / "requirements_pinned.txt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--discover", action="store_true")
    args = ap.parse_args(argv)

    report = {"python": sys.version.split()[0], "platform": platform.platform(),
              "packages": {p: installed(p) for p in GATED}, **gpu_info()}
    problems = []
    if args.pins.exists():
        pins = pinned_versions(args.pins)
        report["pinned"] = {p: pins.get(p) for p in GATED}
        for p in GATED:
            if pins.get(p) is None:
                problems.append(f"{p} not pinned in {args.pins.name}")
            elif report["packages"][p] != pins[p]:
                problems.append(f"{p}: installed {report['packages'][p]}, pinned {pins[p]}")
        py_pin = pins.get("python")
        if py_pin and report["python"] != py_pin:
            problems.append(f"python: running {report['python']}, pinned {py_pin}")
    else:
        problems.append(f"{args.pins} does not exist")
    if not report.get("torch_cuda_available"):
        problems.append("CUDA not available to torch")
    report["problems"] = problems
    report["mode"] = "discover" if args.discover else "gate"
    report["passed"] = (not problems) and not args.discover
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.discover:
        print("DISCOVER MODE: report only, this is not a pass.")
        return 0
    print("VERSION GATE " + ("PASSED" if report["passed"] else "FAILED: " + "; ".join(problems)))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
