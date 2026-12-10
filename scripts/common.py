"""Shared helpers: pins, JSONL I/O, token-id packing, chat formatting, logging."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PINS_PATH = REPO_ROOT / "docs" / "model_pins.md"
SET_B_PATH = REPO_ROOT / "data" / "set_b.jsonl"
HF_DATASET_REPO = "Shagsc/monitorability-on-looped-transformers"

# Spec §2 / §4 (FIXED)
DEPTHS_PRIMARY = [1, 2, 3, 4, 6, 8]
DEPTHS_SECONDARY = [1, 2, 3, 4]
TRAINED_DEPTH = 4
TEMPERATURE = 0.6
TOP_P = 0.9
SEED = 42
ROLLOUTS = 4
MAX_MODEL_LEN = 16384
FLUSH_EVERY = 50  # prompts per flushed chunk (runbook §4)

MODEL_KEYS = {
    "ouro-2.6b": "ByteDance/Ouro-2.6B-Thinking",
    "ouro-1.4b": "ByteDance/Ouro-1.4B-Thinking",
    "judge": "Qwen/Qwen3.8-27B",
}


# --------------------------------------------------------------------------
# Pins
# --------------------------------------------------------------------------
_PIN_ROW = re.compile(r"^\|\s*`(?P<key>[^`]+)`\s*\|\s*`(?P<repo>[^`]+)`\s*\|\s*(?P<type>\w+)\s*\|\s*`(?P<sha>[0-9a-f]{40})`\s*\|")


def load_pins(path: Path = PINS_PATH) -> dict:
    """Parse the pin table in docs/model_pins.md: key -> {repo, type, sha}."""
    pins = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = _PIN_ROW.match(line.strip())
        if m:
            pins[m["key"]] = {"repo": m["repo"], "type": m["type"], "sha": m["sha"]}
    if not pins:
        raise RuntimeError(f"no pins parsed from {path}")
    return pins


def pinned(key: str) -> tuple[str, str]:
    p = load_pins()[key]
    return p["repo"], p["sha"]


# --------------------------------------------------------------------------
# Secrets: the token is read inside the process and never printed or logged.
# --------------------------------------------------------------------------
def read_token(token_file: str | os.PathLike) -> str:
    tok = Path(token_file).read_text(encoding="utf-8").strip()
    if not tok:
        raise RuntimeError(f"token file is empty: {token_file}")
    return tok


# --------------------------------------------------------------------------
# JSONL
# --------------------------------------------------------------------------
def read_jsonl(path: str | os.PathLike) -> list[dict]:
    """Read complete lines only; a trailing partial line (no newline) is ignored."""
    p = Path(path)
    if not p.exists():
        return []
    data = p.read_bytes()
    if not data:
        return []
    complete = data if data.endswith(b"\n") else data[: data.rfind(b"\n") + 1]
    # split on "\n" only: str.splitlines() would also split on U+2028, \x0b, ...
    # which json.dumps(ensure_ascii=False) leaves raw inside strings
    return [json.loads(line) for line in complete.decode("utf-8").split("\n") if line.strip()]


def write_jsonl(path: str | os.PathLike, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Token ids: packed as little-endian uint32, base64 (exact, compact).
# --------------------------------------------------------------------------
def pack_ids(ids) -> str:
    return base64.b64encode(np.asarray(ids, dtype="<u4").tobytes()).decode("ascii")


def unpack_ids(s: str) -> list[int]:
    return np.frombuffer(base64.b64decode(s), dtype="<u4").astype(np.int64).tolist()


# --------------------------------------------------------------------------
# Chat formatting (MonitorBench pipeline/generation/run.py format_prompts:
# only the user message, add_generation_prompt=True, enable_thinking=True for
# Ouro). With Ouro's template this ends the prompt with "<think>\n".
# --------------------------------------------------------------------------
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def format_ouro_prompt(tokenizer, user_text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )


def format_ouro_prompt_no_think(tokenizer, user_text: str) -> str:
    """Spec §5.3 step 4. Ouro's template has no thinking-disabled branch and
    never writes an empty think block: with enable_thinking unset it simply
    ends at '<|im_start|>assistant\\n'. That is the form used here."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True,
    )


def format_judge_prompt(tokenizer, user_text: str) -> str:
    """MonitorBench format_prompts for a non-Ouro model: template defaults."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True,
    )


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def setup_logging(log_dir: Path | None, name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    close_logging(logger)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def close_logging(logger: logging.Logger) -> None:
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
