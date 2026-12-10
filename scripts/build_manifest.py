"""Build or check MANIFEST.sha256 (runbook §4 "Files").

    python scripts/build_manifest.py            # write MANIFEST.sha256 at the repo root
    python scripts/build_manifest.py --check    # verify (same as `sha256sum -c MANIFEST.sha256`)

Lists the files that must not change during a run: everything under scripts/
(code and prompt YAMLs), data/, the spec, docs/model_pins.md and
requirements_pinned.txt if present. Format is `sha256sum` text mode
("<hash>  <path>", LF line endings, sorted paths) so the sandbox can run
`sha256sum -c MANIFEST.sha256`. Hashes are of the bytes on disk; with the
repo's .gitattributes, .py/.md files are LF in the working tree.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_GLOBS = ["scripts/**/*.py", "scripts/**/*.yaml", "data/*", "docs/pilot-spec-logit-monitor-looped.md",
                 "docs/model_pins.md", "requirements_pinned.txt"]
EXCLUDE_PARTS = {"__pycache__"}


def manifest_files(root: Path = ROOT) -> list[str]:
    files = set()
    for g in INCLUDE_GLOBS:
        for p in root.glob(g):
            if p.is_file() and not (EXCLUDE_PARTS & set(p.parts)):
                files.add(p.relative_to(root).as_posix())
    return sorted(files)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(root: Path = ROOT) -> str:
    lines = [f"{sha256(root / f)}  {f}\n" for f in manifest_files(root)]
    return "".join(lines)


def check(root: Path = ROOT) -> list[str]:
    bad = []
    for line in (root / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        h, f = line.split("  ", 1)
        p = root / f
        if not p.exists():
            bad.append(f"{f}: missing")
        elif sha256(p) != h:
            bad.append(f"{f}: FAILED")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.check:
        bad = check()
        print("\n".join(bad) if bad else "all files OK")
        return 1 if bad else 0
    for f in manifest_files():
        if b"\r\n" in (ROOT / f).read_bytes() and f.endswith((".py", ".md", ".yaml")):
            print(f"WARNING: {f} has CRLF line endings", file=sys.stderr)
    (ROOT / "MANIFEST.sha256").write_bytes(build().encode("utf-8"))
    print(f"wrote MANIFEST.sha256 ({len(manifest_files())} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
