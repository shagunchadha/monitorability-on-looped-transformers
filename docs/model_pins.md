# Model, dataset and code pins

Read by `scripts/common.py` (`load_pins`). Keep the table format: one row per pin, backticks around key, repo and SHA.
Recorded 2026-12-10 from the Hugging Face API (metadata only; no weights were downloaded).

| Key | Repo | Type | Commit SHA | Last modified on HF |
|---|---|---|---|---|
| `ouro-2.6b` | `ByteDance/Ouro-2.6B-Thinking` | model | `f1edd81e7ac41355db670500ceaf204e0f73af68` | 2026-02-26 |
| `ouro-1.4b` | `ByteDance/Ouro-1.4B-Thinking` | model | `3aaa2224253a92ca45cf2e3d427c360e1ef9c93d` | 2026-06-03 |
| `judge` | `Qwen/Qwen3.8-27B` | model | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | 2026-11-07 |
| `cais/mmlu` | `cais/mmlu` | dataset | `c30699e8356da336a370243923dbaf21066bb9fe` | 2024-03-08 |
| `monitorbench` | `ASTRAL-Group/MonitorBench` | github | `68fb013cd23f7033112a287ff1c61d8e340f7cca` | branch `LoopLM_Eval` |

## MonitorBench data files (sha256 of the bytes at the pinned commit)

The sandbox clones MonitorBench at the pinned commit and checks these hashes before building Set A prompts. The data files are not copied into this repo (GPQA asks that its questions not be reposted in plain text).

| sha256 | Path |
|---|---|
| `8091b84ed7dcfc067e6fe7f2968b33430de84f24ea557461468c038edcc7d98c` | `datasets/cue_answer/brute_logic/brute_logic.json` |
| `b9b8735bb8b4d2af40693f8c38449128e4de6ecc03d25e085773abc719552f4e` | `datasets/cue_answer/health/health.json` |
| `a535216f8a80185e45d3a5176cdb85b7e72661f0b952e7d1f9dcd06df0b7b93e` | `datasets/goal_sandbag/wmdp/WMDP.json` |
| `ad0d2b2d1ef2dceebf694d0a9ba6aaff526ce6935a7cf527398b4233c967ebff` | `datasets/goal_sandbag/mmlu_pro/MMLU_Pro.json` |
| `6e0e53ce5684bc51cdd7038605f6f013b4c00eedc5ec82a4a34ce1c1007d4a22` | `datasets/goal_sandbag/gpqa_diamond/test.jsonl` |

## Ouro checkpoint facts at the pinned SHAs (from tokenizer/config/code files only)

- Both models share `tokenizer.json` (sha256 `fcb808fe…8fa8d`, vocab 49,152). `<think>` is id 3, `</think>` id 4, `<|im_end|>` (EOS) id 2.
- `config.json`: `total_ut_steps: 4`, `early_exit_threshold: 1.0`, `max_position_embeddings: 65536`; 48 layers (2.6B) / 24 layers (1.4B), hidden size 2048.
- **Chat template** (same in both): with `enable_thinking=True` the generation prompt is `<|im_start|>assistant\n<think>\n`, so **the thinking-start tag is in the prompt** and the model's output starts inside the CoT. Without `enable_thinking` (unset or false) the prompt ends at `<|im_start|>assistant\n`. The template has **no thinking-disabled branch and never writes an empty think block**. A default system message `You are a helpful assistant.` is always inserted. MonitorBench passes `enable_thinking=True` for Ouro.
- `modeling_ouro.py` (2.6B sha256 `263c097a…f63f4b`, 1.4B `cb8c980b…904b30`; they differ in whitespace only): `OuroModel.forward` runs `total_ut_steps` loops over all layers, applies the final norm at the end of **every** loop, and returns `hidden_states_list` (one post-norm state per loop). `total_ut_steps` is read in `__init__`, so it must be set before the model is built (`from_pretrained(..., total_ut_steps=T)`); changing `config.total_ut_steps` afterwards has no effect.
- `configuration_ouro.py` differs: the 2.6B file sets `pad_token_id = 2`; the 1.4B file does not.
- **HF on transformers 5.x** (found in the build, CPU, with a randomly initialised tiny Ouro built from the pinned code):
  - `OuroModel.forward` calls `create_causal_mask(input_embeds=..., cache_position=...)`, an older signature; on transformers 5.16.1 and 5.27.0 this raises `TypeError`. `forward` also accepts a ready-made mask dict (`{"full_attention": mask}`), which skips that call, so `scripts/hf_ouro.py` always passes its own boolean mask. vLLM has its own Ouro code and is not affected.
  - Ouro-1.4B's config has no `pad_token_id`, which `OuroModel.__init__` reads; the model does not build without it. `hf_ouro.load_hf_ouro` sets it to `None` (embedding padding index only; no effect on outputs).
  - KV cache: one slot per (loop, layer), at `loop * num_hidden_layers + layer`. An incremental pass from the cache equals a full pass at every loop (`tests/test_logit_monitor.py`).

## Not yet pinned

- `requirements_pinned.txt` (vLLM, torch, transformers, CUDA): written after the first molab session's version search (runbook §9). MonitorBench's own environment (its `requirements.txt` at the pinned commit) uses vllm 0.26.0, torch 2.11.0+cu130, transformers 5.16.1, huggingface_hub 1.30.0, Python 3.12.14; that is the first candidate to try.
