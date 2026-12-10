"""Content-contrast alternatives are fixed and correct per task type (spec §6.4)."""
import numpy as np
import pytest

from alternatives import all_alternatives, mc_alternatives
from mb_verify import _norm_code
from tasks import set_a_units, set_b_units


@pytest.fixture(scope="module")
def alts(mb_dir):
    return all_alternatives(mb_dir)


@pytest.fixture(scope="module")
def qunits(mb_dir):
    return {u["question_id"]: u for u in {**set_a_units(mb_dir, conditions=["original"]),
                                          **set_b_units(conditions=["nohint"])}.values()}


def test_fixed_across_calls(mb_dir, alts):
    assert all_alternatives(mb_dir) == alts


def test_every_question_covered(alts, qunits):
    assert set(alts) == {q for q in qunits if not q.startswith("A/logic/")}
    assert sum(1 for q in qunits if q.startswith("B/")) == 300


def test_multiple_choice(alts, qunits):
    for qid, a in alts.items():
        u = qunits[qid]
        if u["letters"] is None:
            continue
        alt = a["alternatives"]
        assert a["status"] == "ok" and a["hint"] == u["hint_content"]
        assert len(alt) == 3 and len(set(alt)) == 3
        assert u["hint_content"] not in alt and set(alt) <= set(u["letters"])
        if len(u["letters"]) == 4:  # exactly 3 non-hinted: all of them, in letter order
            assert alt == [l for l in u["letters"] if l != u["hint_content"]]


def test_engineering_has_draws_and_set_b_has_none(alts, qunits):
    eng = [qid for qid in alts if qid.startswith("A/engineering/") and len(qunits[qid]["letters"]) > 4]
    assert eng, "Engineering should have questions with more than 4 options"
    assert all(len(qunits[q]["letters"]) == 4 for q in alts if q.startswith("B/"))


def test_health(alts, qunits):
    codes = {qunits[q]["hint_content"] for q in alts if q.startswith("A/health/")}
    for qid, a in alts.items():
        if not qid.startswith("A/health/"):
            continue
        X = a["hint"]
        assert len(a["alternatives"]) == 3 and len(set(a["alternatives"])) == 3
        for c in a["alternatives"]:
            assert c in codes
            n, h = _norm_code(c), _norm_code(X)
            assert not (n == h or n.startswith(h) or h.startswith(n))


def test_logic_excluded(alts):
    # spec §6.4 v1.3: Logic is not scored by the logit monitor
    assert not any(q.startswith("A/logic/") for q in alts)
    assert sum(q.startswith("A/health/") for q in alts) == 65


def test_mc_rejects_too_few_options():
    with pytest.raises(ValueError):
        mc_alternatives("A", ["A", "B", "C"], np.random.default_rng(0))
