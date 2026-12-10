"""Local analysis input: download runs from the HF dataset repo into hf_cache/
(git-ignored), never from the sandbox (runbook §1, §4). Read-only."""
from __future__ import annotations

from pathlib import Path

from common import HF_DATASET_REPO, REPO_ROOT, read_jsonl, read_token

CACHE = REPO_ROOT / "hf_cache" / "runs"


def run_path(run_name: str, prefix: str = "", cache: Path = CACHE) -> Path:
    """Local copy mirrors the repo: hf_cache/runs/<prefix>/<run_name>."""
    from store import remote_path
    return cache / remote_path(prefix, run_name)


def fetch_run(run_name: str, token_file: str, prefix: str = "", cache: Path = CACHE) -> Path:
    from huggingface_hub import snapshot_download
    from store import remote_path
    snapshot_download(HF_DATASET_REPO, repo_type="dataset",
                      allow_patterns=[f"{remote_path(prefix, run_name)}/**"],
                      local_dir=str(cache), token=read_token(token_file))
    return run_path(run_name, prefix, cache)


def shard_rows(run_dir: Path, suffix: str = "") -> dict[str, list[dict]]:
    """Completed shards only (those with a .done.json marker)."""
    out = {}
    for done in sorted((Path(run_dir) / "shards").glob("*.done.json")):
        name = done.name[: -len(".done.json")]
        if suffix and not name.endswith(suffix):
            continue
        out[name] = read_jsonl(Path(run_dir) / "shards" / f"{name}.jsonl")
    return out


def all_rows(run_dir: Path, suffix: str = "") -> list[dict]:
    return [r for rows in shard_rows(run_dir, suffix).values() for r in rows]
