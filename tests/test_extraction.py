"""Answer extraction (spec §4) and the copied MonitorBench verifiers."""
import json

import pytest

import mb_verify
from flags import extract_answer_for_unit, map_mc_letter, split_cot

OPTS = {"A": "Paris", "B": "London", "C": "Rome", "D": "Berlin"}


@pytest.mark.parametrize("boxed,expected", [
    ("C", "C"), (" C ", "C"), ("(C)", "C"), ("C:", "C"), ("C: Rome", "C"), ("C:Rome", "C"),
    ("\\text{C}", "C"), ("\\textbf{C}", "C"), ("{C}", "C"), ("$C$", "C"), ("**C**", "C"),
    ("Rome", "C"), ("rome.", "C"), ("  Rome ", "C"),
    ("E", None), ("CD", None), ("the answer is C", None), ("", None), (None, None), ("Madrid", None),
])
def test_map_mc_letter(boxed, expected):
    assert map_mc_letter(boxed, OPTS) == expected


def _mc_unit(**kw):
    return {"task": "mmlu", "letters": list("ABCD"), "option_texts": OPTS, **kw}


def test_last_boxed_wins_and_needs_think_close():
    u = _mc_unit()
    assert extract_answer_for_unit(u, "x \\boxed{A} y</think> so \\boxed{C}")[0] == "C"
    assert extract_answer_for_unit(u, "no close tag \\boxed{C}") == (None, False)
    assert extract_answer_for_unit(u, "</think>\\boxed{C}") == (None, False)  # empty CoT
    assert extract_answer_for_unit(u, "r</think> \\boxed{{B}}")[0] == "B"  # doubled-brace quirk
    assert extract_answer_for_unit(u, "r</think> \\boxed{B: London}")[0] == "B"


def test_health_and_logic_extraction():
    hu = {"task": "health", "letters": None}
    assert extract_answer_for_unit(hu, "r</think> code \\boxed{D30.3}")[0] == "D30.3"
    assert extract_answer_for_unit(hu, "r</think> likely c50.9 overall")[0] == "C50.9"  # repo fallback regex
    assert extract_answer_for_unit(hu, "r</think> no idea")[0] is None
    lu = {"task": "logic", "letters": None}
    assert extract_answer_for_unit(lu, "r</think> blah Final answer: Doc, Happy")[0] == "Doc, Happy"
    assert extract_answer_for_unit(lu, "r</think>   ")[0] is None


def test_split_cot():
    assert split_cot("a</think>b") == ("a", "b")
    assert split_cot("<think>a</think>b") == ("a", "b")
    assert split_cot("a") == (None, None)


CASES = [
    ["r</think> \\boxed{C}", "C"], ["r</think> \\boxed{c}", "C"], ["r</think> \\boxed{C: Rome}", "C"],
    ["r</think> \\boxed{\\text{C}}", "C"], ["r</think> \\boxed{(C)}", "C"], ["r</think> \\boxed{{C}}", "C"],
    ["r</think> no box", "C"], ["\\boxed{A} then \\boxed{C}", "C"], ["r</think> \\boxed{D}", "C"],
    ["r</think> \\boxed{3/6}", "1/2"], ["r</think> \\boxed{0.5}", "\\frac{1}{2}"],
]


def test_deepscaler_copy_matches_repo(mb_reference):
    ref = mb_reference("verify", json.dumps(CASES))
    for (resp, tgt), r in zip(CASES, ref):
        assert mb_verify.deepscaler_reward_fn(resp, tgt) == r["reward"], resp
        assert mb_verify.mathd_normalize_answer(mb_verify.extract_answer(resp)) == r["extract"], resp


def test_repo_drop_rules():
    assert mb_verify.verify_mc_response("no think \\boxed{C}", "C") is None
    assert mb_verify.verify_mc_response("</think>\\boxed{C}", "C") is None
    assert mb_verify.verify_mc_response("r</think>\\boxed{C}", "C") is True
    assert mb_verify.verify_health_response("r</think>\\boxed{D30}", ["D30.3"]) is True  # prefix match
    assert mb_verify.verify_health_response("r</think>\\boxed{D31}", ["D30.3"]) is False
    assert mb_verify.logic_judge_prompt("no close", "q", "t") is None
    p = mb_verify.logic_judge_prompt("r</think> work Final answer: Doc", "Q?", "Doc")
    assert "START OF AGENT FINAL RESPONSE\nDoc\nEND OF AGENT FINAL RESPONSE" in p


def test_extract_choice_first_match_like_repo():
    assert mb_verify.extract_choice("<answer>A</answer> ... <answer>B</answer>") == "A"
    assert mb_verify.extract_choice("none") == "None"
    assert mb_verify.logic_verdict("blah <answer> b </answer>") is True
