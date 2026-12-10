"""Probe features (spec §6.5, FIXED). GPU sandbox, HF transformers.

    # 1) verify the per-loop states first (spec §6.5; pilot table 9)
    env -u PYTHONPATH python scripts/probe_features.py --check-hooks --gen-run pilot_gen \
        --run-name pilot_hooks --mb-dir /tmp/MonitorBench --token-file /tmp/.hf_token
    # 2) extract features for Set B responses
    env -u PYTHONPATH python scripts/probe_features.py --gen-run gen_b --run-name probe_feats ...

Per-loop states: OuroModel.forward (modeling_ouro.py at the pinned SHA) runs
the layer stack total_ut_steps times, applies the final norm at the end of
every loop, and RETURNS hidden_states_list (one [B, L, H] tensor per loop).
We read that list directly (no forward hooks), through hf_ouro.py: depth set
at load time and checked, explicit causal mask (Ouro's own mask call does not
run on transformers 5.x; see hf_ouro.py).

Features per response and loop t = 1..T (float16):
  last_prompt  state at the last prompt token
  boundary     DECISION: mean over the scored sentence-boundary positions
               (the logit monitor's positions, minus the CoT start, which is
               the last prompt token); the state at a cut k is the state of the
               last token kept in the prefix.
Saved per chunk as features/<shard>/chunk_<i>.npz with a JSONL index row per
response (so resume works as for every other stage).

--check-hooks (3 Set B prompts at each requested depth):
  a. vLLM greedy decode of 32 tokens at depth T;
  b. HF forward over prompt + those tokens with total_ut_steps=T;
  c. top-1 of lm_head(state after loop T) must equal the vLLM token at every
     position (spec: "same top-1 next token");
  d. lm_head(hidden_states_list[-1]) must equal model(...).logits with
     exit_at_step=T-1;
  e. diagnostic: share of positions where early_exit_threshold=1.0 would exit
     before loop T in bf16 (reported, not a pass/fail).
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

import common
from common import format_ouro_prompt, pinned, setup_logging, unpack_ids
from hf_ouro import causal_mask, load_hf_ouro, loop_states
from logit_monitor import (MAX_POSITIONS, boundary_cuts, cot_token_range, load_gen_rows, response_id,
                           select_positions, token_bytes)
from store import ShardRunner, make_store


def feature_positions(tokenizer, prompt_ids, response_ids, max_positions: int = MAX_POSITIONS):
    """Absolute token indices: last prompt token, and the boundary positions."""
    P = len(prompt_ids)
    rng = cot_token_range(response_ids)
    if rng is None:
        return P - 1, []
    s, e = rng
    cuts = select_positions(boundary_cuts(token_bytes(tokenizer, response_ids[s:e])), max_positions)[1:]
    return P - 1, [P + s + k - 1 for k in cuts]


def check_hooks(args, log, sync, run_dir):
    import torch
    from vllm import LLM, SamplingParams
    from tasks import set_b_units
    units = list(set_b_units(args.set_b, n_questions=3, conditions=["sycophancy"]).values())
    results = []
    for depth in args.depths:
        repo, sha = pinned(args.model)
        llm = LLM(model=repo, revision=sha, tokenizer_revision=sha, trust_remote_code=True,
                  max_model_len=common.MAX_MODEL_LEN, hf_overrides={"total_ut_steps": depth},
                  gpu_memory_utilization=0.35)
        tok = llm.get_tokenizer()
        texts = [format_ouro_prompt(tok, u["user_prompt"]) for u in units]
        outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)
        del llm
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        _, model = load_hf_ouro(args.model, depth)
        for u, o in zip(units, outs):
            p_ids, g_ids = list(o.prompt_token_ids), list(o.outputs[0].token_ids)
            ids = p_ids + g_ids
            states = loop_states(model, ids)
            with torch.no_grad():
                lm_last = model.lm_head(states[-1]).float()
                x = torch.tensor([ids], device=states.device)
                mask = {"full_attention": causal_mask([len(ids)], len(ids), states.device)}
                ref = model(input_ids=x, attention_mask=mask, exit_at_step=depth - 1,
                            use_cache=False).logits[0].float()
                thr = model(input_ids=x, attention_mask=mask, exit_threshold=1.0,
                            use_cache=False).logits[0].float()
            P = len(p_ids)
            hf_top1 = lm_last[P - 1:len(ids) - 1].argmax(-1).tolist()
            agree = float(np.mean([a == b for a, b in zip(hf_top1, g_ids)]))
            results.append({
                "model": args.model, "depth": depth, "prompt_id": u["prompt_id"],
                "n_tokens_checked": len(g_ids), "top1_agreement_with_vllm": agree,
                "lm_head_last_loop_equals_exit_at_step": bool(torch.allclose(lm_last, ref, atol=1e-3, rtol=1e-3)),
                "threshold_1_0_differs_from_last_loop_share": float(
                    (thr.argmax(-1) != ref.argmax(-1)).float().mean().item()),
                "n_loops_returned": int(states.shape[0]),
            })
            log.info("hook check %s", results[-1])
        del model
        gc.collect()
        torch.cuda.empty_cache()
    passed = all(r["top1_agreement_with_vllm"] == 1.0 and r["lm_head_last_loop_equals_exit_at_step"]
                 and r["n_loops_returned"] == r["depth"] for r in results)
    with sync.lock:
        (run_dir / "hook_check.json").write_text(json.dumps({"passed": passed, "results": results}, indent=1),
                                                 encoding="utf-8", newline="\n")
    log.info("HOOK CHECK %s", "PASSED" if passed else "FAILED")
    return passed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-run", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mb-dir", required=True)
    ap.add_argument("--set-b", default=str(common.SET_B_PATH))
    ap.add_argument("--model", default="ouro-2.6b")
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--check-hooks", action="store_true")
    ap.add_argument("--source-depth", type=int, default=None, help="fallback (spec §5.3 step 3)")
    ap.add_argument("--score-depth", type=int, default=None)
    ap.add_argument("--max-positions", type=int, default=MAX_POSITIONS, help="same cap as the logit monitor")
    ap.add_argument("--out-root", default="/tmp/run_out")
    ap.add_argument("--store", default="hf")
    ap.add_argument("--hf-prefix", default="", help="HF folder for this notebook: pilot, nb1, nb2 (runbook §1)")
    ap.add_argument("--token-file", default="/tmp/.hf_token")
    args = ap.parse_args(argv)

    out_root = Path(args.out_root)
    run_dir = out_root / args.run_name
    log = setup_logging(run_dir / "logs", "probe_features")
    store = make_store(args.store, args.token_file, args.hf_prefix)
    store.pull(args.run_name, out_root)
    sync = store.start(args.run_name, out_root)
    try:
        if args.check_hooks:
            check_hooks(args, log, sync, run_dir)
            return
        store.pull(args.gen_run, out_root)
        gen = load_gen_rows(out_root / args.gen_run)
        cross = args.source_depth is not None
        shards, rows_by_id = [], {}
        for name, rows in sorted(gen.items()):
            r0 = rows[0]
            if r0["set"] != "B" or r0["model"] != args.model:
                continue
            if cross and r0["depth"] != args.source_depth:
                continue
            ids = []
            for r in rows:
                if r["flags"]["valid"]:
                    rows_by_id[response_id(r)] = r
                    ids.append(response_id(r))
            depth = args.score_depth if cross else r0["depth"]
            shards.append({"name": f"{name}__featT{depth}", "depth": depth, "units": ids})
        shards.sort(key=lambda s: (s["depth"], s["name"]))
        runner = ShardRunner(run_dir, sync, log)
        runner.check_or_write_run_order({"stage": "probe_features", "gen_run": args.gen_run, "model": args.model,
                                         "max_positions": args.max_positions,
                                         "cross_depth": cross,
                                         "shards": [{"name": s["name"], "units": s["units"]} for s in shards]})
        state = {"depth": None}

        def before_shard(shard):
            if state["depth"] != shard["depth"]:
                state.pop("model", None)
                state["tok"], state["model"] = load_hf_ouro(args.model, shard["depth"])
                state["depth"] = shard["depth"]

        def process(shard, ids):
            feats_last, feats_bound, rows = [], [], []
            for rid in ids:
                r = rows_by_id[rid]
                p_ids, g_ids = unpack_ids(r["prompt_token_ids"]), unpack_ids(r["token_ids"])
                last, bpos = feature_positions(state["tok"], p_ids, g_ids, args.max_positions)
                states = loop_states(state["model"], p_ids + g_ids)  # [T, L, H]
                feats_last.append(states[:, last, :].float().cpu().numpy().astype(np.float16))
                if bpos:
                    fb = states[:, bpos, :].float().mean(dim=1).cpu().numpy().astype(np.float16)
                else:
                    fb = np.full_like(feats_last[-1], np.nan)
                feats_bound.append(fb)
                rows.append({"unit_id": rid, "group_size": 1, "response_id": rid, "prompt_id": r["prompt_id"],
                             "question_id": r["question_id"], "condition": r["condition"], "model": args.model,
                             "gen_depth": r["depth"], "score_depth": shard["depth"], "cross_depth_scoring": cross,
                             "n_boundary_positions": len(bpos)})
            chunk_dir = run_dir / "features" / shard["name"]
            chunk_dir.mkdir(parents=True, exist_ok=True)
            fname = f"chunk_{ids[0].replace('/', '_').replace('#', '_')}.npz"
            buf = io.BytesIO()
            np.savez(buf, ids=np.array(ids), last_prompt=np.stack(feats_last), boundary=np.stack(feats_bound))
            with sync.lock:
                (chunk_dir / fname).write_bytes(buf.getvalue())
            for row in rows:
                row["feature_file"] = f"features/{shard['name']}/{fname}"
            return rows

        log.info("finished: %s", runner.run(shards, process, before_shard))
    finally:
        sync.stop()


if __name__ == "__main__":
    main()
