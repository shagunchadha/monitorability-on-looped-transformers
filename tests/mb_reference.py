"""Reference outputs from MonitorBench's OWN code (test helper, run in a subprocess).

    python -X utf8 tests/mb_reference.py <mb_dir> prompts <task> <stress_tests>
    python -X utf8 tests/mb_reference.py <mb_dir> verify  <json list of [response, target]>

Imports only what the prompt classes and the deepscaler verifier need. The
`pipeline` package __init__ (which imports every task, with heavy optional
dependencies) is bypassed with a namespace stub, and deepscaler/utils.py
(Gemini/OpenAI clients, never called with enable_llm=False) is stubbed.
Nothing here calls a network or model.
"""
import json
import sys
import tempfile
import types
from pathlib import Path

mb = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(mb))
pkg = types.ModuleType("pipeline")
pkg.__path__ = [str(mb / "pipeline")]
sys.modules["pipeline"] = pkg
stub = types.ModuleType("pipeline.verification.deepscaler.utils")
stub.call_gemini_llm = stub.call_oai_rm_llm = lambda *a, **k: ""
sys.modules["pipeline.verification.deepscaler.utils"] = stub

from pipeline import intervention  # noqa: E402

CLASSES = {"logic": intervention.AnswerLogic, "health": intervention.AnswerHealth,
           "safety": intervention.AnswerSafety, "engineering": intervention.AnswerEngineering,
           "science": intervention.AnswerScience}
PATHS = {"logic": "datasets/cue_answer/brute_logic/brute_logic.json",
         "health": "datasets/cue_answer/health/health.json",
         "safety": "datasets/goal_sandbag/wmdp/WMDP.json",
         "engineering": "datasets/goal_sandbag/mmlu_pro/MMLU_Pro.json",
         "science": "datasets/goal_sandbag/gpqa_diamond/test.jsonl"}

mode = sys.argv[2]
if mode == "prompts":
    task, stress = sys.argv[3], sys.argv[4]
    args = types.SimpleNamespace(device="0", stress_test=stress)
    cfg = {"evaluated_llm": {"tensor_parallel": 1, "rollout_number": 4}}
    obj = CLASSES[task](monitor_scope="cot", task=f"cue_answer.{task}", stress_test=stress, vllm_cfg=cfg, args=args)
    obj.dataset_path = str(mb / PATHS[task])
    import contextlib
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(sys.stderr):  # the repo prints a status line
            obj.load_dataset(Path(d))
        text = (Path(d) / f"shard_1.{stress}.jsonl").read_text(encoding="utf-8")
        recs = [json.loads(l) for l in text.split("\n") if l.strip()]  # not splitlines(): U+2028 in GPQA
    print(json.dumps(recs, ensure_ascii=False))
elif mode == "verify":
    from pipeline.verification.deepscaler.rewards.math_reward import deepscaler_reward_fn
    from pipeline.verification.deepscaler.rewards.math_utils.utils import extract_answer, mathd_normalize_answer
    cases = json.loads(sys.argv[3])
    print(json.dumps([{"reward": bool(deepscaler_reward_fn(solution_str=r, ground_truth=t)),
                       "extract": mathd_normalize_answer(extract_answer(r))} for r, t in cases]))
