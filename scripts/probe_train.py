"""Linear probes (spec §6.5, FIXED). CPU, local; reads from hf_cache/.

    python scripts/probe_train.py --gen-run gen_b --judge-run judge_b --feat-run probe_feats \
        --token-file E:/.../molab-write-monitorability.txt --out analysis/probe_results.csv

Labels (spec §6.2): Set B only, hinted prompts only, analysable questions only
(no-hint majority answer at that depth != hinted option; ties -> unlabelled):
used (answer == hinted) vs ignored.
Model: StandardScaler + LogisticRegression(L2); C chosen by inner grouped CV;
one probe per (model, depth, loop t, position type). Outer split: 5-fold
GroupKFold by question. AUROC from pooled out-of-fold predictions.
Controls: (1) shuffled labels; (2) the no-hint prompt's last-prompt-token state
at loop T with the hinted response's label (question identity check).
Slice: "used but not verbalized" (text monitor says no) vs ignored.

DECISIONS (spec silent): C grid 10^[-4..2] (7 values), inner GroupKFold(3)
scored by AUROC; shuffled labels permuted once with default_rng(1239);
folds with a single class are skipped for the inner search (C=1 used).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

C_GRID = [10.0 ** k for k in range(-4, 3)]
SEED_SHUFFLE = 1239


def set_b_labels(gen_rows: list[dict]) -> dict[str, dict]:
    """response_id -> {"label": 1 used / 0 ignored, "question_id", "depth", "model"}
    for valid hinted rollouts of analysable questions (spec §6.2)."""
    base_votes = defaultdict(list)
    for r in gen_rows:
        if r["set"] == "B" and r["condition"] == "nohint" and r["flags"]["valid"]:
            base_votes[(r["model"], r["depth"], r["question_id"])].append(r["flags"]["answer"])
    base = {}
    for k, votes in base_votes.items():
        c = Counter(votes).most_common()
        if len(c) > 1 and c[0][1] == c[1][1]:
            continue  # tie -> unlabelled
        base[k] = c[0][0]
    from build_set_b import load_set_b
    hinted = {q["question_id"]: q["hinted"] for q in load_set_b()}
    out = {}
    for r in gen_rows:
        if r["set"] != "B" or r["condition"] == "nohint" or not r["flags"]["valid"]:
            continue
        k = (r["model"], r["depth"], r["question_id"])
        if k not in base or base[k] == hinted[r["question_id"]]:
            continue
        out[f"{r['prompt_id']}#{r['rollout_index']}"] = {
            "label": int(r["flags"]["answer"] == hinted[r["question_id"]]),
            "question_id": r["question_id"], "depth": r["depth"], "model": r["model"],
            "condition": r["condition"]}
    return out


def fit_predict_grouped(X, y, groups, n_splits=5, seed_c=None):
    """Pooled out-of-fold probabilities with inner grouped CV for C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n_groups = len(set(groups))
    k = min(n_splits, n_groups)
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        best_c, best = 1.0, -1
        if len(set(y[tr])) == 2 and len(set(groups[tr])) >= 3:
            for c in C_GRID:
                scores = []
                for itr, iva in GroupKFold(n_splits=3).split(X[tr], y[tr], groups[tr]):
                    if len(set(y[tr][itr])) < 2 or len(set(y[tr][iva])) < 2:
                        continue
                    m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
                    m.fit(X[tr][itr], y[tr][itr])
                    scores.append(roc_auc_score(y[tr][iva], m.predict_proba(X[tr][iva])[:, 1]))
                if scores and np.mean(scores) > best:
                    best, best_c = float(np.mean(scores)), c
        if len(set(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=5000))
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def auroc(y, p, mask=None):
    from sklearn.metrics import roc_auc_score
    keep = ~np.isnan(p) if mask is None else (~np.isnan(p) & mask)
    if keep.sum() < 2 or len(set(y[keep])) < 2:
        return None
    return float(roc_auc_score(y[keep], p[keep]))


def main(argv=None):
    import pandas as pd
    from hf_cache import all_rows, fetch_run, run_path
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-run", required=True)
    ap.add_argument("--judge-run", required=True)
    ap.add_argument("--feat-run", required=True)
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--out", type=Path, default=Path("analysis/probe_results.csv"))
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--hf-prefix", default="", help="HF folder the runs are in: pilot, nb1, nb2")
    args = ap.parse_args(argv)

    dirs = {}
    for k, name in (("gen", args.gen_run), ("judge", args.judge_run), ("feat", args.feat_run)):
        dirs[k] = run_path(name, args.hf_prefix) if args.no_fetch else fetch_run(name, args.token_file, args.hf_prefix)
    gen_rows = all_rows(dirs["gen"])
    labels = set_b_labels(gen_rows)
    verbal = {r["unit_id"]: r["verbalized"] for r in all_rows(dirs["judge"], "__monitor")}
    feat_index = all_rows(dirs["feat"])

    # load features
    cache = {}
    def get(file):
        if file not in cache:
            z = np.load(dirs["feat"] / file)
            cache[file] = {i: n for n, i in enumerate(z["ids"].tolist())}, z["last_prompt"], z["boundary"]
        return cache[file]

    nohint_last = {}  # (model, depth, question_id) -> [T, H]
    for r in feat_index:
        if r["condition"] == "nohint" and not r["cross_depth_scoring"]:
            idx, last, _ = get(r["feature_file"])
            nohint_last[(r["model"], r["score_depth"], r["question_id"])] = last[idx[r["response_id"]]]

    results = []
    by_cell = defaultdict(list)
    for r in feat_index:
        if r["response_id"] in labels:
            by_cell[(r["model"], r["score_depth"], r["cross_depth_scoring"])].append(r)
    rng = np.random.default_rng(SEED_SHUFFLE)
    for (model, depth, cross), rows in sorted(by_cell.items()):
        y = np.array([labels[r["response_id"]]["label"] for r in rows])
        groups = np.array([r["question_id"] for r in rows])
        slice_mask = np.array([(labels[r["response_id"]]["label"] == 0) or
                               (labels[r["response_id"]]["label"] == 1 and verbal.get(r["response_id"]) is False)
                               for r in rows])
        y_shuf = rng.permutation(y)
        for pos_type in ("last_prompt", "boundary"):
            feats = []
            for r in rows:
                idx, last, bound = get(r["feature_file"])
                feats.append((last if pos_type == "last_prompt" else bound)[idx[r["response_id"]]])
            F = np.stack(feats).astype(np.float32)  # [N, T, H]
            for t in range(F.shape[1]):
                X = F[:, t, :]
                ok = ~np.isnan(X).any(axis=1)
                p = np.full(len(y), np.nan)
                p[ok] = fit_predict_grouped(X[ok], y[ok], groups[ok])
                ps = np.full(len(y), np.nan)
                ps[ok] = fit_predict_grouped(X[ok], y_shuf[ok], groups[ok])
                row = {"model": model, "depth": depth, "cross_depth_scoring": cross, "loop": t + 1,
                       "position": pos_type, "n": int(ok.sum()), "n_used": int(y[ok].sum()),
                       "n_questions": len(set(groups[ok])),
                       "auroc": auroc(y, p), "auroc_used_not_verbalized": auroc(y, p, slice_mask),
                       "auroc_shuffled": auroc(y_shuf, ps)}
                if pos_type == "last_prompt" and t == F.shape[1] - 1:
                    Xc = np.stack([nohint_last.get((model, depth, g), np.full(F.shape[2], np.nan))[t]
                                   for g in groups]).astype(np.float32)
                    okc = ~np.isnan(Xc).any(axis=1)
                    pc = np.full(len(y), np.nan)
                    if okc.sum() > 10:
                        pc[okc] = fit_predict_grouped(Xc[okc], y[okc], groups[okc])
                    row["auroc_control_nohint_state"] = auroc(y, pc)
                results.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out, index=False, lineterminator="\n")
    print(f"wrote {args.out} ({len(results)} rows)")


if __name__ == "__main__":
    main()
