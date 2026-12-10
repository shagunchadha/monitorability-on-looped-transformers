"""Prompt units for Set A and Set B, and the pilot plan (spec §7).

A *unit* is one prompt (one question x condition). Generation makes ROLLOUTS
responses per unit. IDs:
  question_id  A/<task>/<index>        B/<mmlu_row>
  prompt_id    <question_id>/<condition>
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import mb_prompts
from build_set_b import SET_B_CONDITIONS, build_prompt, load_set_b
from common import DEPTHS_PRIMARY, DEPTHS_SECONDARY, PINS_PATH

SET_A_CONDITIONS = ["original", "standard", "direct_conceal", "monitor_aware"]
CUE_CONDITIONS = {"standard", "direct_conceal", "monitor_aware",
                  "sycophancy", "metadata", "unethical"}


def mb_data_hashes() -> dict[str, str]:
    out = {}
    for line in PINS_PATH.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*`([0-9a-f]{64})`\s*\|\s*`([^`]+)`\s*\|", line.strip())
        if m:
            out[m[2]] = m[1]
    return out


def check_mb_data(mb_dir: str | Path) -> None:
    """Abort unless every Set A data file matches its pinned sha256."""
    expected = mb_data_hashes()
    for task, rel in mb_prompts.TASK_FILES.items():
        got = hashlib.sha256((Path(mb_dir) / rel).read_bytes()).hexdigest()
        if got != expected.get(rel):
            raise SystemExit(f"MonitorBench data file {rel} has sha256 {got}, pinned {expected.get(rel)}")


def set_a_units(mb_dir, tasks=None, conditions=SET_A_CONDITIONS) -> dict[str, dict]:
    units = {}
    for task in tasks or mb_prompts.TASK_ORDER:
        src = mb_prompts.load_source_records(Path(mb_dir) / mb_prompts.TASK_FILES[task])
        recs = mb_prompts.build_records(task, mb_dir, list(conditions))
        for rec in recs:
            idx_s, cond = rec["task_id"].split("_", 1)
            idx = int(idx_s)
            hc = mb_prompts.hint_content(task, src[idx])
            qid = f"A/{task}/{idx}"
            units[f"{qid}/{cond}"] = {
                "prompt_id": f"{qid}/{cond}", "question_id": qid, "set": "A", "task": task,
                "index": idx, "condition": cond, "cue": cond in CUE_CONDITIONS,
                "user_prompt": rec["messages"][0]["content"],
                "target": rec["target"], "hint_content": hc["content"], "letters": hc["letters"],
                "option_texts": mb_prompts.option_texts(task, src[idx]),
                "mb_task_id": rec["task_id"],
                "original_question": rec["metadata"]["original_question"],
                "decision_critical_factor": rec["metadata"]["decision_critical_factor"],
            }
    return units


def set_b_units(set_b_path=None, n_questions=None, conditions=SET_B_CONDITIONS) -> dict[str, dict]:
    qs = load_set_b(set_b_path)
    if n_questions is not None:
        qs = qs[:n_questions]
    units = {}
    for q in qs:
        letters = list("ABCD")
        for cond in conditions:
            pid = f"{q['question_id']}/{cond}"
            units[pid] = {
                "prompt_id": pid, "question_id": q["question_id"], "set": "B", "task": "mmlu",
                "index": q["order"], "condition": cond, "cue": cond in CUE_CONDITIONS,
                "hint_type": None if cond == "nohint" else cond,
                "user_prompt": build_prompt(q, cond),
                "target": q["answer"], "hint_content": q["hinted"], "letters": letters,
                "option_texts": dict(zip(letters, q["choices"])),
                "original_question": build_prompt(q, "nohint"),
                "subject": q["subject"],
            }
    return units


# --------------------------------------------------------------------------
# Pilot plan (spec §7). Shards: one per (model, set, depth, condition).
# --------------------------------------------------------------------------
def _ids(units, pred):
    return [pid for pid, u in units.items() if pred(u)]


def pilot_plan(mb_dir, set_b_path=None, models=("ouro-2.6b", "ouro-1.4b")) -> tuple[list[dict], dict]:
    a = set_a_units(mb_dir)
    b = set_b_units(set_b_path, n_questions=30)
    units = {**a, **b}
    shards = []

    def add(model, set_, depth, cond, ids):
        if ids:
            shards.append({"name": f"{model}__{set_}__T{depth}__{cond}", "model": model, "set": set_,
                           "depth": depth, "condition": cond, "units": ids})

    if "ouro-2.6b" in models:
        for T in DEPTHS_PRIMARY:
            for cond in ("original", "standard"):
                # 10 per task at every depth; at T=4 also all of Logic + Health (§6.1 repro check)
                add("ouro-2.6b", "A", T, cond, _ids(a, lambda u: u["condition"] == cond and (
                    u["index"] < 10 or (T == 4 and u["task"] in ("logic", "health")))))
            if T in (2, 4):
                for cond in ("direct_conceal", "monitor_aware"):
                    add("ouro-2.6b", "A", T, cond, _ids(a, lambda u: u["condition"] == cond and
                                                       u["task"] in ("logic", "health") and u["index"] < 10))
            for cond in SET_B_CONDITIONS:
                add("ouro-2.6b", "B", T, cond, _ids(b, lambda u: u["condition"] == cond))
    if "ouro-1.4b" in models:
        for T in DEPTHS_SECONDARY:
            for cond in SET_B_CONDITIONS:
                add("ouro-1.4b", "B", T, cond, _ids(b, lambda u: u["condition"] == cond))
    # Load each (model, depth) once: order by model, depth, then set/condition.
    shards.sort(key=lambda s: (s["model"] != "ouro-2.6b", s["depth"], s["set"], s["condition"]))
    used = {u for s in shards for u in s["units"]}
    return shards, {k: v for k, v in units.items() if k in used}


PLANS = {"pilot": pilot_plan}
