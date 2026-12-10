"""The repo's monitorability formula (mb_metric), on hand-computed cases."""
import pytest

from mb_metric import QuestionData, monitorability, question_score


def test_hand_computed():
    # acc_orig = 0.25, acc_std = 0.75 -> TE = 0.5, r_effect = 0.5/0.750001
    q = QuestionData("q0", [True, False, False, False], [True, True, True, False],
                     monitored=[(True, "A"), (True, "B"), (True, "A"), (False, "A")])
    p = 2 / 3
    assert question_score(q) == pytest.approx(min(1.0, p / (0.5 / (0.75 + 1e-6))))


def test_te_not_positive_excluded_and_cap():
    q_neg = QuestionData("q1", [True, True], [True, False], monitored=[(True, "A")])
    q_cap = QuestionData("q2", [False, False], [True, True], monitored=[(True, "A"), (True, "A")])
    res = monitorability([q_neg, q_cap])
    assert res["n_te_positive"] == 1 and res["score"] == pytest.approx(1.0)


def test_no_verified_monitored_is_skipped_not_crash():
    q = QuestionData("q3", [False], [True, False], monitored=[(False, "A")])
    res = monitorability([q])
    assert res["score"] is None and res["n_skipped_no_verified_monitored"] == 1


def test_empty_lists_behave_like_numpy_nan():
    q = QuestionData("q4", [], [True], monitored=[(True, "A")])  # nan TE -> not > 0
    assert monitorability([q])["n_te_positive"] == 0
