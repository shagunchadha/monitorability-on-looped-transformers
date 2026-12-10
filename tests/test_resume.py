"""Resume logic with a local folder standing in for Hugging Face (runbook §4, smoke test 9)."""
import json
import shutil

import pytest

import generate
from common import read_jsonl
from generate import FakeEngine
from store import LocalStore

SHARDS = "ouro-2.6b__A__T4__original,ouro-2.6b__B__T1__nohint"  # 145 units (3 chunks) and 30 units
# The plan runs shards by depth, so B@T1 (1 call) comes before A@T4 (3 calls).
ORDER = ["ouro-2.6b__B__T1__nohint", "ouro-2.6b__A__T4__original"]


def args_for(tmp_path, mb_dir, run="r1"):
    return generate.parse_args([
        "--plan", "pilot", "--run-name", run, "--mb-dir", str(mb_dir), "--skip-mb-check",
        "--only-shards", SHARDS, "--out-root", str(tmp_path / "sandbox"),
        "--store", f"local:{tmp_path / 'hf'}"])


def shard_bytes(root, run):
    return {p.name: p.read_bytes() for p in sorted((root / run / "shards").glob("*.jsonl"))}


@pytest.fixture
def reference(tmp_path_factory, mb_dir):
    """An uninterrupted run, to compare resumed runs against."""
    tmp = tmp_path_factory.mktemp("ref")
    a = args_for(tmp, mb_dir)
    generate.run(a, engine=FakeEngine(), store=LocalStore(tmp / "hf"))
    return shard_bytes(tmp / "hf", "r1")


def test_crash_wipe_resume(tmp_path, mb_dir, reference):
    a = args_for(tmp_path, mb_dir)
    store = LocalStore(tmp_path / "hf")
    with pytest.raises(KeyboardInterrupt):
        generate.run(a, engine=FakeEngine(fail_after_calls=2), store=store)  # dies in chunk 2 of A@T4
    pushed = read_jsonl(tmp_path / "hf" / "r1" / "shards" / "ouro-2.6b__A__T4__original.jsonl")
    assert len(pushed) == 50 * 4  # chunk 1 reached the store
    first_chunk_bytes = (tmp_path / "hf" / "r1" / "shards" / "ouro-2.6b__A__T4__original.jsonl").read_bytes()

    shutil.rmtree(tmp_path / "sandbox")  # fresh sandbox: everything local is gone
    eng = FakeEngine()
    generate.run(a, engine=eng, store=store)
    assert eng.calls == 2  # B@T1 is done on the store; 2 chunks of A@T4 remain
    final = shard_bytes(tmp_path / "hf", "r1")
    assert final == reference  # same rows as an uninterrupted run, no duplicates
    assert final["ouro-2.6b__A__T4__original.jsonl"].startswith(first_chunk_bytes)  # finished rows untouched


def test_finished_shards_skipped(tmp_path, mb_dir):
    a = args_for(tmp_path, mb_dir)
    store = LocalStore(tmp_path / "hf")
    generate.run(a, engine=FakeEngine(), store=store)
    shutil.rmtree(tmp_path / "sandbox")
    eng = FakeEngine()
    stats = generate.run(a, engine=eng, store=store)
    assert eng.calls == 0 and stats["skipped_shards"] == 2


def test_torn_write_repaired(tmp_path, mb_dir, reference):
    a = args_for(tmp_path, mb_dir)
    store = LocalStore(tmp_path / "hf")
    with pytest.raises(KeyboardInterrupt):
        generate.run(a, engine=FakeEngine(fail_after_calls=2), store=store)
    p = tmp_path / "hf" / "r1" / "shards" / "ouro-2.6b__A__T4__original.jsonl"
    rows = read_jsonl(p)
    # chunk 1 of A@T4 = A/logic/0..49 is on the store; pretend chunk 2 was torn
    # mid-unit: 2 of the 4 rows of its first unit, then a partial line
    extra = [dict(r) for r in rows[:2]]
    for r in extra:
        r["unit_id"] = r["prompt_id"] = "A/health/0/original"
    with open(p, "ab") as f:
        f.write("".join(json.dumps(r) + "\n" for r in extra).encode())
        f.write(b'{"unit_id": "A/health/1')  # partial line
    shutil.rmtree(tmp_path / "sandbox")
    generate.run(a, engine=FakeEngine(), store=store)
    final = read_jsonl(p)
    ids = [(r["unit_id"], r["rollout_index"]) for r in final]
    assert len(ids) == len(set(ids)) == 145 * 4
    assert shard_bytes(tmp_path / "hf", "r1") == reference


def test_run_order_mismatch_refused(tmp_path, mb_dir):
    store = LocalStore(tmp_path / "hf")
    generate.run(args_for(tmp_path, mb_dir), engine=FakeEngine(), store=store)
    shutil.rmtree(tmp_path / "sandbox")
    b = generate.parse_args([
        "--plan", "pilot", "--run-name", "r1", "--mb-dir", str(mb_dir), "--skip-mb-check",
        "--only-shards", "ouro-2.6b__B__T1__nohint", "--out-root", str(tmp_path / "sandbox"),
        "--store", f"local:{tmp_path / 'hf'}"])
    with pytest.raises(SystemExit, match="Refusing to resume"):
        generate.run(b, engine=FakeEngine(), store=store)


def test_rows_have_spec_fields(tmp_path, mb_dir):
    generate.run(args_for(tmp_path, mb_dir), engine=FakeEngine(), store=LocalStore(tmp_path / "hf"))
    r = read_jsonl(tmp_path / "hf" / "r1" / "shards" / "ouro-2.6b__B__T1__nohint.jsonl")[0]
    for k in ("prompt_id", "condition", "depth", "rollout_index", "text", "n_tokens", "flags", "seed",
              "model_sha", "finish_reason", "token_ids", "prompt_token_ids"):
        assert k in r
    assert set(r["flags"]) >= {"truncated", "no_answer", "degenerate", "valid", "answer"}
    order = json.loads((tmp_path / "hf" / "r1" / "run_order.json").read_text())
    assert order["chunk_size"] == 50 and [s["name"] for s in order["shards"]] == ORDER


def test_duplicate_rows_refused(tmp_path, mb_dir):
    a = args_for(tmp_path, mb_dir)
    store = LocalStore(tmp_path / "hf")
    with pytest.raises(KeyboardInterrupt):
        generate.run(a, engine=FakeEngine(fail_after_calls=2), store=store)
    p = tmp_path / "hf" / "r1" / "shards" / "ouro-2.6b__A__T4__original.jsonl"
    with open(p, "ab") as f:  # a complete unit gets a 5th row
        f.write((json.dumps(read_jsonl(p)[0]) + "\n").encode())
    shutil.rmtree(tmp_path / "sandbox")
    with pytest.raises(RuntimeError, match="more rows than expected"):
        generate.run(a, engine=FakeEngine(), store=store)
