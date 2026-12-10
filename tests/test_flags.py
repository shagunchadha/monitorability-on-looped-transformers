"""Degeneration detector and flags (spec §5.1)."""
import random

from flags import compute_flags, is_degenerate


def rand_ids(n, seed=0):
    r = random.Random(seed)
    return [r.randrange(10_000, 40_000) for _ in range(n)]


def test_no_repeat():
    assert not is_degenerate(rand_ids(5000))


def test_three_disjoint_copies_of_32():
    span = rand_ids(32, 1)
    ids = rand_ids(500, 2) + span + rand_ids(50, 3) + span + rand_ids(50, 4) + span
    assert is_degenerate(ids)


def test_two_copies_not_enough():
    span = rand_ids(32, 1)
    assert not is_degenerate(rand_ids(500, 2) + span + rand_ids(50, 3) + span)


def test_31_token_span_not_enough():
    span = rand_ids(31, 1)
    filler = rand_ids(5, 9)
    ids = rand_ids(100, 2) + span + filler + span + filler[::-1] + span
    assert not is_degenerate(ids)


def test_overlapping_occurrences_count():
    # period-1 repetition: 34 identical tokens contain 3 overlapping 32-token spans
    assert is_degenerate(rand_ids(100) + [7] * 34)
    assert not is_degenerate(rand_ids(100) + [7] * 33)


def test_only_final_2000_tokens():
    span = rand_ids(32, 1)
    early = span + rand_ids(10, 3) + span + rand_ids(10, 4) + span
    assert is_degenerate(early + rand_ids(1800, 5))       # all copies within the last 2000
    assert not is_degenerate(early + rand_ids(2000, 5))   # pushed out of the window


def test_flags_valid_logic():
    unit = {"task": "mmlu", "letters": list("ABCD"), "option_texts": dict(zip("ABCD", "wxyz"))}
    ok = compute_flags(unit, "r.</think> \\boxed{A}", rand_ids(100), "stop")
    assert ok["valid"] and ok["answer"] == "A"
    tr = compute_flags(unit, "r.</think> \\boxed{A}", rand_ids(100), "length")
    assert tr["truncated"] and not tr["valid"]
    na = compute_flags(unit, "r. \\boxed{A}", rand_ids(100), "stop")
    assert na["no_answer"] and not na["valid"]
    dg = compute_flags(unit, "r.</think> \\boxed{A}", rand_ids(100) + [5] * 40, "stop")
    assert dg["degenerate"] and not dg["valid"]
