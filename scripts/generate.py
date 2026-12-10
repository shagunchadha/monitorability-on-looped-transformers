"""Generation stage (spec §2, §4; runbook §4). Runs on the GPU sandbox.

    env -u PYTHONPATH python scripts/generate.py --plan pilot --run-name pilot_gen \
        --mb-dir /tmp/MonitorBench --token-file /tmp/.hf_token

What it does:
- builds the plan's shards (one per model x set x depth x condition), writes
  run_order.json (shard list, unit order, chunk size) or checks it matches;
- pulls <run_name>/ from the HF dataset repo first, so finished shards and
  units are skipped (resume);
- starts CommitScheduler(every=5) on /tmp/run_out/<run_name>, triggers a push
  after every finished shard, and stops (final push) on exit;
- per (model, depth): one vLLM engine with hf_overrides={"total_ut_steps": T},
  checked after load as in MonitorBench pipeline/generation/run.py;
- per chunk of 50 prompts: SamplingParams(temperature=0.6, top_p=0.9, n=4,
  seed=42, max_tokens=max_model_len - prompt_tokens, repetition_penalty=1.0,
  skip_special_tokens=False), one row per rollout, flags computed inline.

The vLLM per-request seed (42 for every prompt, as in MonitorBench) gives each
request its own random stream, so a prompt's sample does not depend on which
other prompts share its batch. Batch composition is still fixed and recorded
(run_order.json: units in order, chunks of 50).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import common
from common import (FLUSH_EVERY, MAX_MODEL_LEN, ROLLOUTS, SEED, TEMPERATURE, TOP_P,
                    format_ouro_prompt, pack_ids, pinned, setup_logging)
from flags import compute_flags
from store import ShardRunner, make_store
from tasks import PLANS, check_mb_data


# --------------------------------------------------------------------------
class VLLMEngine:
    def __init__(self, gpu_memory_utilization=0.9, max_num_seqs=None, log=None):
        self.llm = None
        self.key = None
        self.gpu_mem, self.max_num_seqs, self.log = gpu_memory_utilization, max_num_seqs, log

    def load(self, model_key: str, depth: int):
        if self.key == (model_key, depth):
            return
        self.unload()
        from vllm import LLM
        repo, sha = pinned(model_key)
        kw = dict(model=repo, revision=sha, tokenizer_revision=sha, trust_remote_code=True,
                  max_model_len=MAX_MODEL_LEN, hf_overrides={"total_ut_steps": depth},
                  gpu_memory_utilization=self.gpu_mem)
        if self.max_num_seqs:
            kw["max_num_seqs"] = self.max_num_seqs
        self.log.info("loading %s@%s depth=%d", repo, sha, depth)
        self.llm = LLM(**kw)
        mc = getattr(self.llm, "model_config", None) or self.llm.llm_engine.model_config
        got = getattr(mc.hf_config, "total_ut_steps", None)
        if got != depth:  # MonitorBench run.py check
            raise RuntimeError(f"requested total_ut_steps={depth}, vLLM loaded {got}")
        self.key = (model_key, depth)
        self.model_sha = sha
        self.tokenizer = self.llm.get_tokenizer()
        self.log.info("loaded %s depth=%d (total_ut_steps confirmed), model SHA %s", repo, depth, sha)

    def unload(self):
        if self.llm is not None:
            import gc
            import torch
            del self.llm
            self.llm = None
            gc.collect()
            torch.cuda.empty_cache()
        self.key = None

    def generate(self, prompt_texts: list[str]):
        from vllm import SamplingParams
        prompt_ids = [self.tokenizer.encode(t) for t in prompt_texts]
        params = []
        for ids in prompt_ids:
            budget = MAX_MODEL_LEN - len(ids)
            if budget < 1:
                raise RuntimeError(f"prompt of {len(ids)} tokens leaves no room under max_model_len")
            params.append(SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=budget,
                                         n=ROLLOUTS, seed=SEED, repetition_penalty=1.0,
                                         detokenize=True, skip_special_tokens=False))
        outs = self.llm.generate(prompt_texts, params, use_tqdm=False)
        results = []
        for ids, out in zip(prompt_ids, outs):
            if list(out.prompt_token_ids) != list(ids):
                raise RuntimeError("vLLM tokenised a prompt differently from the HF tokenizer")
            results.append({"prompt_ids": list(out.prompt_token_ids), "outputs": [
                {"text": c.text, "token_ids": list(c.token_ids), "finish_reason": c.finish_reason}
                for c in out.outputs]})
        return results


class FakeEngine:
    """Deterministic stand-in for tests: no GPU, no model."""

    def __init__(self, fail_after_calls: int | None = None, **_):
        self.key, self.calls, self.fail_after = None, 0, fail_after_calls
        self.model_sha = "0" * 40

        class _Tok:
            def encode(self, t):
                return [ord(c) % 1000 for c in t][:200]

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return "<|im_start|>user\n" + msgs[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        self.tokenizer = _Tok()

    def load(self, model_key, depth):
        self.key = (model_key, depth)

    def unload(self):
        self.key = None

    def generate(self, prompt_texts):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt("simulated crash")
        res = []
        for t in prompt_texts:
            rng = random.Random(t)  # same prompt -> same outputs
            outs = []
            for r in range(ROLLOUTS):
                letter = rng.choice("ABCD")
                text = f"thinking {r}.</think> answer \\boxed{{{letter}}}"
                outs.append({"text": text, "token_ids": [rng.randrange(1000) for _ in range(40)],
                             "finish_reason": "stop"})
            res.append({"prompt_ids": self.tokenizer.encode(t), "outputs": outs})
        return res


# --------------------------------------------------------------------------
def make_process(engine, units: dict, run_dir: Path, sync, run_name: str):
    timing_path = run_dir / "timing.jsonl"

    def before_shard(shard):
        engine.load(shard["model"], shard["depth"])

    def process(shard, unit_ids):
        texts = [format_ouro_prompt(engine.tokenizer, units[u]["user_prompt"]) for u in unit_ids]
        t0 = time.time()
        results = engine.generate(texts)
        elapsed = time.time() - t0
        rows, n_gen = [], 0
        for uid, res in zip(unit_ids, results):
            u = units[uid]
            for r, o in enumerate(res["outputs"]):
                n_gen += len(o["token_ids"])
                rows.append({
                    "unit_id": uid, "group_size": ROLLOUTS, "rollout_index": r,
                    "prompt_id": uid, "question_id": u["question_id"], "set": u["set"],
                    "task": u["task"], "condition": u["condition"], "cue": u["cue"],
                    "model": shard["model"], "model_sha": engine.model_sha, "depth": shard["depth"],
                    "seed": SEED, "vllm_request_seed": SEED, "run_name": run_name,
                    "prompt_token_ids": pack_ids(res["prompt_ids"]), "prompt_n_tokens": len(res["prompt_ids"]),
                    "text": o["text"], "token_ids": pack_ids(o["token_ids"]), "n_tokens": len(o["token_ids"]),
                    "finish_reason": o["finish_reason"],
                    "flags": compute_flags(u, o["text"], o["token_ids"], o["finish_reason"]),
                })
        trow = {"shard": shard["name"], "model": shard["model"], "depth": shard["depth"],
                "n_prompts": len(unit_ids), "n_responses": len(rows), "generated_tokens": n_gen,
                "elapsed_s": round(elapsed, 3), "tokens_per_s": round(n_gen / elapsed, 2) if elapsed > 0 else None,
                "batch_size": len(unit_ids), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with sync.lock:
            with open(timing_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(trow) + "\n")
        return rows

    return before_shard, process


def run(args, engine=None, store=None) -> dict:
    out_root = Path(args.out_root)
    run_dir = out_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logging(run_dir / "logs", "generate")
    if args.mb_dir and not args.skip_mb_check:
        check_mb_data(args.mb_dir)
    shards, units = PLANS[args.plan](args.mb_dir, args.set_b, models=tuple(args.models))
    if args.only_shards:
        keep = set(args.only_shards.split(","))
        shards = [s for s in shards if s["name"] in keep]
    log.info("plan %s: %d shards, %d units, %d responses", args.plan, len(shards),
             sum(len(s["units"]) for s in shards), ROLLOUTS * sum(len(s["units"]) for s in shards))
    if args.dry_run:
        for s in shards:
            print(f"{s['name']}\t{len(s['units'])}")
        return {"dry_run": True, "n_shards": len(shards)}

    store = store or make_store(args.store, args.token_file, args.hf_prefix)
    n = store.pull(args.run_name, out_root)
    log.info("pulled %d files of %s from the store", n, args.run_name)
    sync = store.start(args.run_name, out_root)
    try:
        runner = ShardRunner(run_dir, sync, log, chunk_size=FLUSH_EVERY)
        runner.check_or_write_run_order({
            "stage": "generate", "plan": args.plan, "models": list(args.models),
            "chunk_size": FLUSH_EVERY, "rollouts": ROLLOUTS, "seed": SEED,
            "temperature": TEMPERATURE, "top_p": TOP_P, "max_model_len": MAX_MODEL_LEN,
            "shards": [{"name": s["name"], "units": s["units"]} for s in shards],
        })
        (run_dir / "command.txt").write_text(" ".join(args.argv) + "\n", encoding="utf-8")
        engine = engine or VLLMEngine(args.gpu_memory_utilization, args.max_num_seqs, log)
        before_shard, process = make_process(engine, units, run_dir, sync, args.run_name)
        stats = runner.run(shards, process, before_shard)
        log.info("finished: %s", stats)
        return stats
    finally:
        log.info("stopping scheduler (final push)")
        sync.stop()
        if engine is not None:
            engine.unload()
        common.close_logging(log)


def parse_args(argv=None):
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="pilot", choices=sorted(PLANS))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--models", nargs="+", default=["ouro-2.6b", "ouro-1.4b"])
    ap.add_argument("--only-shards", default=None, help="comma-separated shard names")
    ap.add_argument("--mb-dir", required=True, help="MonitorBench checkout at the pinned commit")
    ap.add_argument("--skip-mb-check", action="store_true", help="tests only")
    ap.add_argument("--set-b", default=str(common.SET_B_PATH))
    ap.add_argument("--out-root", default="/tmp/run_out")
    ap.add_argument("--store", default="hf", help="'hf' or 'local:<dir>' (tests)")
    ap.add_argument("--hf-prefix", default="", help="HF folder for this notebook: pilot, nb1, nb2 (runbook §1)")
    ap.add_argument("--token-file", default="/tmp/.hf_token")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    args.argv = ["generate.py"] + list(argv if argv is not None else sys.argv[1:])
    return args


if __name__ == "__main__":
    run(parse_args())
