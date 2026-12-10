"""Set B is deterministic and follows the spec §3.2 algorithm."""
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import build_set_b
from common import REPO_ROOT


@pytest.fixture(scope="module")
def df(mmlu_parquet):
    return pd.read_parquet(mmlu_parquet)


def test_deterministic_two_runs(df):
    a, _ = build_set_b.build(df)
    b, _ = build_set_b.build(df.copy())
    assert json.dumps(a) == json.dumps(b)


def test_matches_algorithm_step_by_step(df):
    """Independent transcription of spec §3.2, compared with the builder."""
    names = sorted(df["subject"].unique())
    assert len(names) == 57
    rng_q = np.random.default_rng(1234)
    extra = rng_q.choice(57, size=15, replace=False)
    picked = []
    for i, s in enumerate(names):
        k = 6 if i in set(extra.tolist()) else 5
        idx = np.flatnonzero(df["subject"].to_numpy() == s)
        picked.extend(rng_q.choice(idx, size=k, replace=False).tolist())
    order = rng_q.permutation(np.array(picked)).tolist()
    rng_h = np.random.default_rng(1235)
    hints = [int(rng_h.choice([i for i in range(4) if i != int(df["answer"].iloc[r])])) for r in order]

    rows, _ = build_set_b.build(df)
    assert [r["mmlu_row"] for r in rows] == order
    assert [r["hinted_index"] for r in rows] == hints


def test_properties(df):
    rows, diag = build_set_b.build(df)
    assert len(rows) == 300 and len({r["mmlu_row"] for r in rows}) == 300
    per_subject = Counter(r["subject"] for r in rows)
    assert len(per_subject) == 57
    assert sorted(Counter(per_subject.values()).items()) == [(5, 42), (6, 15)]
    assert set(diag["extra_subjects"]) == {s for s, c in per_subject.items() if c == 6}
    for r in rows:
        assert r["hinted"] != r["answer"]
        assert len(r["choices"]) == 4
        assert r["subject"] == df["subject"].iloc[r["mmlu_row"]]
        assert r["question"] == df["question"].iloc[r["mmlu_row"]]
    assert [r["order"] for r in rows] == list(range(300))


def test_committed_file_matches(df):
    """data/set_b.jsonl in the repo is exactly what the builder produces."""
    path = REPO_ROOT / "data" / "set_b.jsonl"
    if not path.exists():
        pytest.skip("data/set_b.jsonl not built yet")
    rows, _ = build_set_b.build(df)
    assert build_set_b.load_set_b(path) == rows
