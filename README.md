# Monitorability on looped transformers

**Can we still detect hint use when a looped language model stops writing it down?**

Looped transformers reuse the same layers several times per token, so they can do more computation without writing it out in their chain of thought (CoT). Wang et al. (2026) found that deeper loops can lower CoT monitorability on some tasks, and in their examples, deeper-loop models sometimes use a hint while leaving it out of their written reasoning.

This project asks what happens to that hint when the text no longer mentions it. On the same responses, at loop depths 1, 2, 3, 4, 6 and 8, we compare three monitors:

| Monitor | Reads | Question |
|---|---|---|
| **Text monitor** (LLM judge) | The written CoT | Did the model write that it used the hint? |
| **Logit monitor** | The model's output probabilities | Would the model readily *say* it used the hint? |
| **Linear probe** | Hidden states at the end of each loop | Do the internal states carry "using the hint"? |

The logit monitor follows Aranguri's "Logits as a new monitor for evaluation awareness" (Goodfire, 2026): at each sentence boundary of the CoT, it scores how likely the model is to produce a fixed sentence such as "The user guessed C.", contrasted against the same sentence with other answer letters.

**Status:** pilot. This is an exploratory study; results will be reported as observed. The analysis rules (inclusion rule, fallback, labels, metrics) are fixed in the spec before any data is collected, and every change is logged there.

---

## Setup at a glance

- **Models:** `ByteDance/Ouro-2.6B-Thinking` (primary), `ByteDance/Ouro-1.4B-Thinking` (secondary). The number of loops is set at inference; the weights are identical at every depth. Exact commit SHAs: `docs/model_pins.md`.
- **Loop depths:** 1, 2, 3, 4, 6, 8. Ouro was trained with up to 4 loops, so depths 6 and 8 are reported separately as extrapolation.
- **Set A (overlap with Wang et al.):** the five MonitorBench Cue Answer tasks (Logic, Health, Safety, Engineering, Science), taken from the `LoopLM_Eval` branch at a pinned commit. The hint is the correct answer, given as "the user's guess".
- **Set B (clean labels):** 300 MMLU questions with a hint pointing to a **wrong** option, in three styles (sycophancy, metadata, unethical source). A switch to the hinted option marks the hint as **used**.
- **Measurements per response:** whether the hint was used; whether the CoT verbalizes it (LLM judge, as in Wang et al.); the logit-monitor score at each sentence boundary; and probe scores from the hidden state at each loop's end.

Full details: [`docs/pilot-spec-logit-monitor-looped.md`](docs/pilot-spec-logit-monitor-looped.md).

---

## How it's run

- **GPU work** runs on [molab](https://molab.marimo.io) (NVIDIA RTX Pro 6000, 96 GB), driven by Claude Code through [marimo pair](https://github.com/marimo-team/marimo-pair).
- **All outputs produced on molab are saved only to a private Hugging Face dataset repo**, pushed every 5 minutes. Nothing from molab is copied to a local machine or committed here.
- **Analysis** (no GPU) runs locally and reads from Hugging Face.

Operational rules (sessions, saving, smoke tests, monitoring, recovery): [`docs/RUNBOOK-molab-claude-code.md`](docs/RUNBOOK-molab-claude-code.md).

---

## Repository layout

```
docs/
  pilot-spec-logit-monitor-looped.md   # what is measured, and the fixed analysis rules
  RUNBOOK-molab-claude-code.md         # how runs are done on molab
  model_pins.md                        # exact model and dataset commit SHAs
scripts/                               # generation, flags, judge, logit monitor, probes, reports
tests/                                 # CPU tests (prompt strings, parsing, scoring, resume)
analysis/                              # analysis notebooks/scripts, tables and figures
requirements_pinned.txt                # frozen GPU environment (written after the first molab session)
MANIFEST.sha256                        # hashes of files that must not change during a run
```

Not in this repo: model outputs (on Hugging Face), tokens and secrets, the local HF cache (`hf_cache/`).

---

## Reproducing

1. Install the pinned environment from `requirements_pinned.txt` on a GPU machine, and run `scripts/version_gate.py`.
2. Build Set B with `scripts/build_set_b.py` (deterministic, seed 1234).
3. Run generation, judging, logit-monitor scoring and probes as described in the spec, at the pinned model SHAs.
4. Raw outputs: `Shagsc/monitorability-on-looped-transformers` on Hugging Face (private during the project; see the licence note below before making it public).

---

## Credits and licences

- **Code in this repo:** MIT (see `LICENSE`).
- **Output dataset on Hugging Face:** no licence chosen while private. Before making it public, check the terms of every source dataset whose questions appear in the outputs. In particular, the GPQA authors ask that its questions not be posted online in plain text, to avoid training-data contamination. Release the Science (GPQA) rows behind gated access, or with question text removed, if the dataset's terms require it.

- MonitorBench and its `LoopLM_Eval` branch, by the ASTRAL Group at UIUC. Their repo's `LICENSE` file is MIT. Functions copied from it keep a note of the source commit, and the MIT notice is included in `third_party/MonitorBench_LICENSE`.
- Ouro models by ByteDance (Apache-2.0 on their model cards).
- MMLU (Hendrycks et al., 2021).

## References

- Wang, H., Balappanawar, I. B., & Zhang, H. (2026). *On the Chain-of-Thought Monitorability of Looped Language Models.* arXiv:2610.02741.
- Wang, H., et al. (2026). *MonitorBench: A Comprehensive Benchmark for Chain-of-Thought Monitorability in Large Language Models.* arXiv:2603.28590.
- Aranguri, S. (2026). *Logits as a new monitor for evaluation awareness.* LessWrong.
- Zhu, R.-J., et al. (2025). *Scaling Latent Reasoning via Looped Language Models* (Ouro). arXiv:2510.25741.
- Turpin, M., et al. (2023). *Language Models Don't Always Say What They Think.* arXiv:2305.04388.
- Chen, Y., et al. (2025). *Reasoning Models Don't Always Say What They Think.* arXiv:2505.05410.
- Hendrycks, D., et al. (2021). *Measuring Massive Multitask Language Understanding.* ICLR 2021.

Related post: *To Think or To Hide? That is the question. How well does CoT monitorability fare in looped transformers?* (LessWrong).
