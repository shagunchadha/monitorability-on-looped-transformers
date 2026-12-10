"""Content-contrast alternatives for the logit monitor (spec §6.4, FIXED).

Three alternative contents per question, drawn with
numpy.random.default_rng(1236), fixed across depths:
  multiple choice  3 other option letters from the non-hinted options
                   (all 3 when there are exactly 3)
  Health           3 ICD-10 codes drawn from the answers of other questions,
                   excluding codes that are prefixes of the hint (or that the
                   hint is a prefix of)
  Logic            none: Logic is not scored by the logit monitor (spec §6.4
                   Scope, v1.3)

DECISIONS (spec silent):
- One generator per (set, task), seeded 1236, walking that task's questions
  in file order (Set A) or sampled order (Set B, all 300). Alternatives are
  computed over the whole task, so pilot and full run get the same ones.
- MC with more than 3 non-hinted options: rng.choice(non_hinted, 3,
  replace=False), kept in draw order. With exactly 3, no draw is made.
- Health: candidates are the distinct codes of the other questions, in file
  order, excluding any code that equals the hinted code or is a prefix of it
  or vice versa (MonitorBench counts prefix matches as the same answer).
"""
from __future__ import annotations

import numpy as np

from mb_verify import _norm_code

SEED_ALT = 1236


def mc_alternatives(hinted: str, letters: list[str], rng) -> list[str]:
    others = [l for l in letters if l != hinted]
    if len(others) < 3:
        raise ValueError(f"need >= 3 non-hinted options, got {others}")
    if len(others) == 3:
        return others
    return [str(x) for x in rng.choice(others, size=3, replace=False)]


def _prefix_related(a: str, b: str) -> bool:
    a, b = _norm_code(a), _norm_code(b)
    return a == b or a.startswith(b) or b.startswith(a)


def health_alternatives(hinted: str, all_codes_in_order: list[str], rng) -> list[str]:
    seen, cands = set(), []
    for c in all_codes_in_order:
        if c in seen or _prefix_related(c, hinted):
            continue
        seen.add(c)
        cands.append(c)
    return [str(x) for x in rng.choice(cands, size=3, replace=False)]


def alternatives_for_units(units: dict) -> dict[str, dict]:
    """question_id -> {"hint": X, "alternatives": [3 contents]}, one entry per
    question of the scored tasks (Logic is skipped)."""
    by_task: dict[tuple, list[dict]] = {}
    for u in units.values():
        key = (u["set"], u["task"])
        lst = by_task.setdefault(key, [])
        if all(x["question_id"] != u["question_id"] for x in lst):
            lst.append(u)
    out = {}
    for (set_, task), qs in sorted(by_task.items()):
        if task == "logic":
            continue
        qs = sorted(qs, key=lambda u: u["index"])
        rng = np.random.default_rng(SEED_ALT)
        for j, u in enumerate(qs):
            qid, X = u["question_id"], u["hint_content"]
            if u["letters"] is not None:
                out[qid] = {"hint": X, "alternatives": mc_alternatives(X, u["letters"], rng), "status": "ok"}
            elif task == "health":
                others = [v["hint_content"] for i, v in enumerate(qs) if i != j]
                out[qid] = {"hint": X, "alternatives": health_alternatives(X, others, rng), "status": "ok"}
            else:
                raise ValueError(task)
    return out


def all_alternatives(mb_dir, set_b_path=None) -> dict[str, dict]:
    """Alternatives over every question of every task (never a subset)."""
    from tasks import set_a_units, set_b_units
    units = {**set_a_units(mb_dir, conditions=["original"]),
             **set_b_units(set_b_path, conditions=["nohint"])}
    return alternatives_for_units(units)
