import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
MB_DIR = ROOT / ".ext" / "MonitorBench"
TINY_MODEL = ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")


@pytest.fixture(scope="session")
def mb_dir():
    if not (MB_DIR / "pipeline" / "intervention.py").exists():
        pytest.skip("MonitorBench checkout not found at .ext/MonitorBench")
    return MB_DIR


@pytest.fixture(scope="session")
def mb_reference(mb_dir):
    """Run tests/mb_reference.py (MonitorBench's own code) in a subprocess."""
    def call(*args):
        out = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tests" / "mb_reference.py"), str(mb_dir), *args],
                             capture_output=True, text=True, encoding="utf-8", check=False)
        if out.returncode != 0:
            raise RuntimeError(out.stderr[-3000:])
        return json.loads(out.stdout)
    return call


@pytest.fixture(scope="session")
def mmlu_parquet():
    from build_set_b import download_parquet
    try:
        return download_parquet(ROOT / "hf_cache")
    except Exception as e:  # offline
        pytest.skip(f"cannot fetch cais/mmlu parquet: {type(e).__name__}")


@pytest.fixture(scope="session")
def tiny_lm():
    """~135M-parameter public model with a byte-level BPE tokenizer, pinned."""
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo, sha = TINY_MODEL
    try:
        tok = AutoTokenizer.from_pretrained(repo, revision=sha, cache_dir=str(ROOT / "hf_cache"))
        model = AutoModelForCausalLM.from_pretrained(repo, revision=sha, cache_dir=str(ROOT / "hf_cache"),
                                                     dtype=torch.float32, attn_implementation="sdpa").eval()
    except Exception as e:
        pytest.skip(f"cannot load tiny model: {type(e).__name__}: {e}")
    return tok, model


TINY_OURO_DEPTH = 3


@pytest.fixture(scope="session")
def tiny_ouro():
    """Randomly initialised tiny Ouro built from the PINNED config and modeling
    code of Ouro-1.4B-Thinking (config.json and *.py only; no weights). Same
    loop/cache code as the real model, 2 layers x 3 loops, hidden 64."""
    torch = pytest.importorskip("torch")
    from transformers import AutoConfig, AutoModelForCausalLM
    from common import pinned
    repo, sha = pinned("ouro-1.4b")
    try:
        cfg = AutoConfig.from_pretrained(repo, revision=sha, trust_remote_code=True,
                                         cache_dir=str(ROOT / "hf_cache"))
    except Exception as e:
        pytest.skip(f"cannot fetch the Ouro config/code: {type(e).__name__}: {e}")
    cfg.update(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=4, head_dim=16, total_ut_steps=TINY_OURO_DEPTH,
                    initializer_range=0.5))  # large weights: outputs depend strongly on context
    if not hasattr(cfg, "pad_token_id"):
        cfg.pad_token_id = None  # as hf_ouro.load_hf_ouro does
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=torch.float64).eval()  # float64: exact comparisons
    return model
