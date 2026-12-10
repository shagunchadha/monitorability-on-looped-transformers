"""Saving and resuming (runbook §4 "Saving" and "Running").

- HFStore: the private HF dataset repo is the only store. `pull` downloads
  <prefix>/<run_name>/ into the local run root as <run_name>/; `start`
  launches huggingface_hub.CommitScheduler(every=5) on /tmp/run_out/<run_name>
  with path_in_repo=<prefix>/<run_name>. The prefix is the notebook's HF folder
  (runbook §1: pilot/, nb1/, nb2/), so two notebooks never write to the same
  path. The local layout does not depend on the prefix.
- LocalStore: the same interface backed by a local folder, used by the CPU
  tests in place of Hugging Face.
- ShardRunner: append-only JSONL shards, one flushed write per chunk of
  FLUSH_EVERY units, a `.done.json` marker per finished shard, and a run
  order file whose hash must match on resume. Finished units are never
  re-processed or overwritten.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from pathlib import Path
from typing import Callable

from common import FLUSH_EVERY, chunks, read_jsonl, read_token, sha256_file


class _LocalSync:
    """Mimics CommitScheduler: lock, trigger(), stop()."""

    def __init__(self, local_dir: Path, remote_dir: Path):
        self.lock = threading.Lock()
        self.local_dir, self.remote_dir = local_dir, remote_dir
        self.n_pushes = 0

    def trigger(self):
        with self.lock:
            self.remote_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.local_dir, self.remote_dir, dirs_exist_ok=True)
            self.n_pushes += 1

    def stop(self):
        self.trigger()


def remote_path(prefix: str, run_name: str) -> str:
    prefix = (prefix or "").strip("/")
    if "/" in run_name or not run_name:
        raise SystemExit(f"run name must be a single folder name, got {run_name!r}")
    return f"{prefix}/{run_name}" if prefix else run_name


class LocalStore:
    def __init__(self, remote_root: str | os.PathLike, prefix: str = ""):
        self.remote_root = Path(remote_root)
        self.prefix = prefix

    def pull(self, run_name: str, local_root: Path) -> int:
        src = self.remote_root / remote_path(self.prefix, run_name)
        if not src.exists():
            return 0
        shutil.copytree(src, local_root / run_name, dirs_exist_ok=True)
        return sum(1 for p in src.rglob("*") if p.is_file())

    def start(self, run_name: str, local_root: Path):
        return _LocalSync(local_root / run_name, self.remote_root / remote_path(self.prefix, run_name))


class _HFSync:
    def __init__(self, scheduler):
        self._s = scheduler
        self.lock = scheduler.lock

    def trigger(self):
        return self._s.trigger()

    def stop(self):
        # CommitScheduler.stop() only stops the thread; push once more first.
        fut = self._s.trigger()
        try:
            fut.result()
        finally:
            self._s.stop()


class HFStore:
    def __init__(self, repo_id: str, token_file: str, prefix: str = ""):
        self.repo_id = repo_id
        self.token_file = token_file
        self.prefix = prefix

    def pull(self, run_name: str, local_root: Path) -> int:
        from huggingface_hub import HfApi, snapshot_download
        token = read_token(self.token_file)
        rpath = remote_path(self.prefix, run_name)
        files = [f for f in HfApi(token=token).list_repo_files(self.repo_id, repo_type="dataset")
                 if f.startswith(rpath + "/")]
        if not files:
            return 0
        staging = Path(local_root) / ".hf_pull"
        snapshot_download(self.repo_id, repo_type="dataset", allow_patterns=[f"{rpath}/**"],
                          local_dir=str(staging), token=token)
        shutil.copytree(staging / rpath, Path(local_root) / run_name, dirs_exist_ok=True)
        shutil.rmtree(staging)
        return len(files)

    def start(self, run_name: str, local_root: Path):
        from huggingface_hub import CommitScheduler
        folder = local_root / run_name
        folder.mkdir(parents=True, exist_ok=True)
        scheduler = CommitScheduler(
            repo_id=self.repo_id, repo_type="dataset", folder_path=str(folder),
            path_in_repo=remote_path(self.prefix, run_name), every=5, token=read_token(self.token_file),
            private=True,
        )
        return _HFSync(scheduler)


def make_store(spec: str, token_file: str | None, prefix: str = ""):
    """'hf' -> HFStore on the project repo; 'local:<dir>' -> LocalStore.
    prefix = the notebook's HF folder (pilot, nb1, nb2; runbook §1)."""
    if spec == "hf":
        from common import HF_DATASET_REPO
        if not token_file:
            raise SystemExit("--token-file is required for the HF store")
        return HFStore(HF_DATASET_REPO, token_file, prefix)
    if spec.startswith("local:"):
        return LocalStore(spec[len("local:"):], prefix)
    raise SystemExit(f"unknown store {spec!r}")


# --------------------------------------------------------------------------
def run_order_hash(order: dict) -> str:
    body = {k: v for k, v in order.items() if k not in ("hash", "created")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class ShardRunner:
    """Process shards of units; each unit yields `group_size` rows."""

    def __init__(self, run_dir: Path, sync, log, chunk_size: int = FLUSH_EVERY):
        self.run_dir = Path(run_dir)
        self.shard_dir = self.run_dir / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.sync, self.log, self.chunk_size = sync, log, chunk_size

    # -- run order ---------------------------------------------------------
    def check_or_write_run_order(self, order: dict) -> None:
        import time
        order = dict(order)
        order["hash"] = run_order_hash(order)
        path = self.run_dir / "run_order.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("hash") != order["hash"]:
                raise SystemExit(
                    "run_order.json on the store differs from the one this command builds "
                    f"(stored {old.get('hash','?')[:12]}, new {order['hash'][:12]}). "
                    "Refusing to resume with a different shard or batch layout.")
            self.log.info("run order matches stored run_order.json (%s)", order["hash"][:12])
            return
        order["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self.sync.lock:
            path.write_text(json.dumps(order, indent=1), encoding="utf-8", newline="\n")
        self.log.info("wrote run_order.json (%s)", order["hash"][:12])

    # -- shard state -------------------------------------------------------
    def shard_path(self, name):
        return self.shard_dir / f"{name}.jsonl"

    def done_path(self, name):
        return self.shard_dir / f"{name}.done.json"

    def repair_tail(self, name) -> None:
        """After a crash mid-write: drop a trailing partial line, then drop the
        rows of any unit that has fewer than group_size rows (a torn chunk).
        Rows of complete units are kept byte-for-byte."""
        p = self.shard_path(name)
        if not p.exists():
            return
        data = p.read_bytes()
        if data and not data.endswith(b"\n"):
            keep = data[: data.rfind(b"\n") + 1]
            with self.sync.lock:
                p.write_bytes(keep)
            self.log.warning("shard %s: dropped a partial trailing line (%d bytes)", name, len(data) - len(keep))
        lines = [l + b"\n" for l in p.read_bytes().split(b"\n") if l.strip()]
        rows = [json.loads(l) for l in lines]
        complete = self.completed_units(name)
        if all(r["unit_id"] in complete for r in rows):
            return
        kept = [l for l, r in zip(lines, rows) if r["unit_id"] in complete]
        with self.sync.lock:
            p.write_bytes(b"".join(kept))
        self.log.warning("shard %s: dropped %d rows of incomplete units", name, len(rows) - len(kept))

    def completed_units(self, name) -> set:
        counts, sizes = {}, {}
        for r in read_jsonl(self.shard_path(name)):
            counts[r["unit_id"]] = counts.get(r["unit_id"], 0) + 1
            sizes[r["unit_id"]] = r["group_size"]
        over = [u for u, c in counts.items() if c > sizes[u]]
        if over:
            raise RuntimeError(f"shard {name}: {len(over)} units have more rows than expected "
                               f"(e.g. {over[0]}); refusing to continue on a corrupted shard")
        return {u for u, c in counts.items() if c == sizes[u]}

    def append(self, name, rows) -> None:
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        with self.sync.lock:
            with open(self.shard_path(name), "ab") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())

    # -- main loop ---------------------------------------------------------
    def run(self, shards: list[dict], process: Callable[[dict, list[str]], list[dict]],
            before_shard: Callable[[dict], None] | None = None) -> dict:
        stats = {"skipped_shards": 0, "done_shards": 0, "rows_written": 0}
        for shard in shards:
            name = shard["name"]
            if self.done_path(name).exists():
                self.log.info("shard %s: complete on store, skipped", name)
                stats["skipped_shards"] += 1
                continue
            self.repair_tail(name)
            done = self.completed_units(name)
            todo_total = [u for u in shard["units"] if u not in done]
            self.log.info("shard %s: %d units, %d already complete, %d to do",
                          name, len(shard["units"]), len(done), len(todo_total))
            if todo_total and before_shard is not None:
                before_shard(shard)
            for ci, chunk in enumerate(chunks(shard["units"], self.chunk_size)):
                todo = [u for u in chunk if u not in done]
                if not todo:
                    continue
                rows = process(shard, todo)
                for r in rows:
                    r.setdefault("chunk", ci)
                self.append(name, rows)
                stats["rows_written"] += len(rows)
                self.log.info("shard %s: chunk %d written (%d rows)", name, ci, len(rows))
            missing = set(shard["units"]) - self.completed_units(name)
            if missing:
                raise RuntimeError(f"shard {name}: {len(missing)} units incomplete after processing")
            marker = {"shard": name, "n_units": len(shard["units"]),
                      "sha256": sha256_file(self.shard_path(name))}
            with self.sync.lock:
                self.done_path(name).write_text(json.dumps(marker), encoding="utf-8", newline="\n")
            self.sync.trigger()
            stats["done_shards"] += 1
            self.log.info("shard %s: done, push triggered", name)
        return stats
