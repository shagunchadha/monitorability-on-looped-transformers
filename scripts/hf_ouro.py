"""HF transformers path for Ouro: loading, forward passes with explicit masks,
and the logit-monitor scorers (spec §2, §6.4, §6.5).

Loading (spec §2): the depth is set at load time only,
from_pretrained(..., total_ut_steps=T), and checked on the module and the
config after loading (OuroModel copies it in __init__, so changing
config.total_ut_steps later has no effect).

Compatibility (found in the build; see docs/model_pins.md):
- Ouro's modeling_ouro.py at the pinned SHAs calls
  create_causal_mask(input_embeds=..., cache_position=...), an older
  transformers signature. On transformers 5.16 and 5.27 that call raises
  TypeError. OuroModel.forward also accepts a ready-made mask dict
  ({"full_attention": mask}) and then never calls create_causal_mask, so every
  forward here passes its own boolean 4D mask (True = attend). The masks are
  the plain causal mask (prefill, full re-scoring) or the tree mask (batched
  candidates), so results do not depend on the transformers version.
- Ouro-1.4B's config.json has no pad_token_id, which OuroModel.__init__ reads.
  It is set to None at load (only the embedding's padding index; no effect on
  outputs). Ouro-2.6B's config sets it to 2 and is left unchanged.
- attn_implementation is forced to "sdpa" (accepts boolean 4D masks).

Logits always come from loop T explicitly: lm_head(hidden_states_list[T-1]),
which is what OuroForCausalLM computes with exit_at_step=T-1. Early exit is
never used (spec §2).

Ouro's KV cache across loops: OuroAttention stores keys/values at index
current_ut * num_hidden_layers + layer_idx, i.e. one slot per (loop, layer).
At loop t a new token attends to the loop-t keys of the earlier tokens, which
is exactly what a full forward computes. So an incremental pass from a cache
equals a full pass (checked in tests/test_logit_monitor.py on a randomly
initialised tiny Ouro built from the pinned config and code).
"""
from __future__ import annotations

import numpy as np

from common import pinned


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def is_ouro(model) -> bool:
    return hasattr(model.model, "total_ut_steps")


def load_hf_ouro(model_key: str, depth: int, device="cuda", dtype="bfloat16"):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    repo, sha = pinned(model_key)
    tok = AutoTokenizer.from_pretrained(repo, revision=sha)
    cfg = AutoConfig.from_pretrained(repo, revision=sha, trust_remote_code=True)
    extra = {} if hasattr(cfg, "pad_token_id") else {"pad_token_id": None}
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=sha, trust_remote_code=True, dtype=getattr(torch, dtype),
        attn_implementation="sdpa", total_ut_steps=depth, **extra).to(device).eval()
    check_depth(model, depth)
    return tok, model


def check_depth(model, depth: int) -> None:
    if model.model.total_ut_steps != depth or model.config.total_ut_steps != depth:
        raise RuntimeError(f"total_ut_steps not applied: module {model.model.total_ut_steps}, "
                           f"config {model.config.total_ut_steps}, wanted {depth}")
    if model.config._attn_implementation != "sdpa":
        raise RuntimeError(f"attn_implementation is {model.config._attn_implementation}, need sdpa")


# --------------------------------------------------------------------------
# Forward with an explicit mask
# --------------------------------------------------------------------------
class KVStore:
    """Minimal KV cache. Deliberately NOT a transformers Cache subclass, so
    Ouro's needs_universal_cache() leaves it in place. Indexed by whatever
    layer index the attention passes (Ouro: loop * n_layers + layer).

    Growing mode stores what it is given (prefill). Frozen mode returns
    stored + new without storing, so many candidate chunks can be scored
    against the same prefix without copying the cache per candidate."""

    def __init__(self):
        self.k, self.v = {}, {}
        self.frozen = False
        self.length = 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        import torch
        if layer_idx in self.k:
            k = torch.cat([self.k[layer_idx], key_states], dim=2)
            v = torch.cat([self.v[layer_idx], value_states], dim=2)
        else:
            k, v = key_states, value_states
        if not self.frozen:
            self.k[layer_idx], self.v[layer_idx] = k, v
            self.length = k.shape[2]
        return k, v

    def get_seq_length(self, layer_idx=0):
        return self.length

    def n_slots(self) -> int:
        return len(self.k)


def forward_hidden(model, input_ids, position_ids, mask, kv: KVStore | None = None):
    """Run the base model; return (final hidden [B, Q, H], list of per-loop hidden).

    mask: bool [B, 1, Q, K] (True = attend), K = cached length + Q.
    For Ouro the final hidden is hidden_states_list[T-1] (post-norm, loop T);
    for other models (tests) it is last_hidden_state and the list has one item.
    """
    kw = dict(input_ids=input_ids, position_ids=position_ids, past_key_values=kv,
              use_cache=kv is not None, cache_position=position_ids[0])
    if is_ouro(model):
        T = model.model.total_ut_steps
        _, hs_list, _ = model.model(attention_mask={"full_attention": mask}, **kw)
        if len(hs_list) != T:
            raise RuntimeError(f"expected {T} loop states, got {len(hs_list)}")
        return hs_list[T - 1], hs_list
    out = model.model(attention_mask=mask, **kw)
    return out.last_hidden_state, [out.last_hidden_state]


def causal_mask(lengths: list[int], L: int, device):
    """bool [B, 1, L, L]: causal, and keys beyond each row's length masked."""
    import torch
    i = torch.arange(L, device=device)
    causal = i[None, :] <= i[:, None]
    valid = i[None, :] < torch.tensor(lengths, device=device)[:, None]
    m = causal[None] & valid[:, None, :]  # every row keeps key 0, so none is all-False
    return m[:, None]


def loop_states(model, ids):
    """[T, L, H] post-norm states at the end of each loop (probe, spec §6.5)."""
    import torch
    dev = next(model.parameters()).device
    with torch.no_grad():
        x = torch.tensor([ids], device=dev)
        pos = torch.arange(len(ids), device=dev)[None]
        _, hs = forward_hidden(model, x, pos, causal_mask([len(ids)], len(ids), dev))
    return torch.stack([h[0] for h in hs])


def _logprobs_at(model, hidden_rows, targets):
    """log P(target) from final hidden rows [N, H] and target ids [N]."""
    import torch
    lp = torch.log_softmax(model.lm_head(hidden_rows).float(), dim=-1)
    return lp[torch.arange(len(targets), device=lp.device), targets]


# --------------------------------------------------------------------------
# Scorers: score_grid(prefix_ids, cuts, conts) -> (sums, means), arrays [n_cuts, n_conts]
# entry [i, j] = log P(conts[j] | prefix_ids[:cuts[i]]), as a sum and a per-token mean
# --------------------------------------------------------------------------
class HFCachedScorer:
    """PRIMARY path (spec §6.4). One prefill over the response up to the last
    cut, keeping the KV cache (all T loops). Then every (cut, candidate) pair
    is scored from that cache in tree-masked chunks: candidate tokens of many
    pairs are packed into one row; each candidate token sees the cached prefix
    up to its own cut plus the earlier tokens of its own candidate. The first
    candidate token's log-prob comes from the prefill hidden state at cut-1;
    a candidate's last token is never fed (its output is not needed)."""

    name = "hf_cached"

    def __init__(self, model, chunk_tokens: int = 2048):
        self.model, self.chunk_tokens = model, chunk_tokens

    def score_grid(self, prefix_ids, cuts, conts):
        import torch
        m = self.model
        dev = next(m.parameters()).device
        nC, nT = len(cuts), len(conts)
        Lc = max(cuts)
        lp_rows = {}  # (i, j) -> list of per-token log-probs
        with torch.no_grad():
            kv = KVStore()
            x = torch.tensor([prefix_ids[:Lc]], device=dev)
            pos = torch.arange(Lc, device=dev)[None]
            h_pre, _ = forward_hidden(m, x, pos, causal_mask([Lc], Lc, dev), kv)
            kv.frozen = True
            # first candidate token: from the prefill state at cut - 1
            rows = torch.tensor([c - 1 for c in cuts for _ in conts], device=dev)
            tgts = torch.tensor([t[0] for _ in cuts for t in conts], device=dev)
            first = _logprobs_at(m, h_pre[0, rows], tgts).cpu().numpy().reshape(nC, nT)
            for i in range(nC):
                for j in range(nT):
                    lp_rows[(i, j)] = [float(first[i, j])]
            # remaining tokens: tree chunks
            items = [(i, j) for i in range(nC) for j in range(nT) if len(conts[j]) > 1]
            chunk, size = [], 0
            for it in items + [None]:
                n = 0 if it is None else len(conts[it[1]]) - 1
                if chunk and (it is None or size + n > self.chunk_tokens):
                    self._tree_chunk(chunk, prefix_ids, cuts, conts, kv, Lc, dev, lp_rows)
                    chunk, size = [], 0
                if it is not None:
                    chunk.append(it)
                    size += n
        sums = np.array([[np.sum(lp_rows[(i, j)]) for j in range(nT)] for i in range(nC)])
        means = np.array([[np.mean(lp_rows[(i, j)]) for j in range(nT)] for i in range(nC)])
        return sums, means

    def _tree_chunk(self, chunk, prefix_ids, cuts, conts, kv, Lc, dev, lp_rows):
        import torch
        toks, pos, cut_of, start_of, targets, owners = [], [], [], [], [], []
        for (i, j) in chunk:
            c, cont = cuts[i], conts[j]
            start = len(toks)
            for t in range(len(cont) - 1):  # feed cont[0..m-2], predict cont[1..m-1]
                toks.append(cont[t])
                pos.append(c + t)
                cut_of.append(c)
                start_of.append(start)
                targets.append(cont[t + 1])
                owners.append((i, j))
        N = len(toks)
        q = torch.arange(N, device=dev)
        cut_t = torch.tensor(cut_of, device=dev)[:, None]
        start_t = torch.tensor(start_of, device=dev)[:, None]
        kcol = torch.arange(Lc, device=dev)[None, :]
        tcol = torch.arange(N, device=dev)[None, :]
        mask = torch.cat([kcol < cut_t, (tcol >= start_t) & (tcol <= q[:, None])], dim=1)[None, None]
        h, _ = forward_hidden(self.model, torch.tensor([toks], device=dev),
                              torch.tensor([pos], device=dev), mask, kv)
        lps = _logprobs_at(self.model, h[0], torch.tensor(targets, device=dev)).cpu().numpy()
        for o, v in zip(owners, lps):
            lp_rows[o].append(float(v))


class HFFullScorer:
    """Reference: one independent forward per (prefix, candidate) pair, no
    cache (what a naive scorer does). Used by the tests and for the GPU
    comparison; logits from loop T as above."""

    name = "hf_full"

    def __init__(self, model, batch_size: int = 16):
        self.model, self.bs = model, batch_size

    def score(self, pairs):
        import torch
        dev = next(self.model.parameters()).device
        out = []
        with torch.no_grad():
            for b in range(0, len(pairs), self.bs):
                batch = pairs[b:b + self.bs]
                seqs = [list(p) + list(c) for p, c in batch]
                L = max(len(s) for s in seqs)
                ids = torch.zeros((len(seqs), L), dtype=torch.long)
                for r, s in enumerate(seqs):
                    ids[r, :len(s)] = torch.tensor(s)
                pos = torch.arange(L)[None].expand(len(seqs), L)
                h, _ = forward_hidden(self.model, ids.to(dev), pos.to(dev),
                                      causal_mask([len(s) for s in seqs], L, dev))
                for r, (p, c) in enumerate(batch):
                    rows = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=dev)
                    vals = _logprobs_at(self.model, h[r, rows], torch.tensor(c, device=dev)).cpu().numpy()
                    out.append((float(vals.sum()), float(vals.mean())))
        return out

    def score_grid(self, prefix_ids, cuts, conts):
        return grid_from_pairs(self, prefix_ids, cuts, conts)


def grid_from_pairs(scorer, prefix_ids, cuts, conts):
    pairs = [(list(prefix_ids[:c]), list(t)) for c in cuts for t in conts]
    res = scorer.score(pairs)
    sums = np.array([r[0] for r in res]).reshape(len(cuts), len(conts))
    means = np.array([r[1] for r in res]).reshape(len(cuts), len(conts))
    return sums, means
