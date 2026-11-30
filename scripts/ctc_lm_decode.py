"""
ctc_lm_decode.py

CTC prefix beam search with character n-gram LM fusion (shallow fusion).

The core algorithm is standard "prefix beam search for CTC" (Hannun et al. 2014)
with an added LM score each time the prefix is extended by a new character:

    combined_score(new_prefix) = CTC_logprob(new_prefix) + alpha * LM_logprob(new_prefix)

This is zero-training inference-time logic: it ONLY reshuffles the CTC posteriors
using linguistic context. It can't invent characters the CRNN didn't propose.

Usage (as a library):
    from ctc_lm_decode import CharNGramLM, ctc_beam_search_with_lm

    lm = CharNGramLM.load("char_lm_4gram.json")
    log_probs = model(image)      # (T, V) tensor, log-softmax output
    decoded_str = ctc_beam_search_with_lm(
        log_probs, vocab, lm,
        beam_width=20, alpha=0.3, blank_idx=vocab.blank_idx,
    )
"""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Tuple

import torch

BOS = "<s>"
EOS = "</s>"
NEG_INF = -1e18


# --------------------------- LM ---------------------------

class CharNGramLM:
    """Character n-gram LM with Katz-style backoff to shorter contexts."""

    def __init__(self, n: int, vocab_size: int, contexts: dict):
        self.n = n
        self.vocab_size = vocab_size  # includes BOS/EOS counts
        self.contexts = contexts  # {context_str: {"total": N, "chars": {ch: count}}}
        # Precompute total log-prob denominators with add-1 smoothing
        self._log_denoms = {}
        for key, entry in self.contexts.items():
            self._log_denoms[key] = math.log(entry["total"] + vocab_size)

    @classmethod
    def load(cls, path: str) -> "CharNGramLM":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            n=data["n"],
            vocab_size=data["vocab_size"],
            contexts=data["contexts"],
        )

    def _ctx_key(self, prefix_chars: Tuple[str, ...]) -> str:
        # Right-pad with BOS if prefix shorter than n-1
        context_len = self.n - 1
        padded = list(prefix_chars[-context_len:])
        while len(padded) < context_len:
            padded.insert(0, BOS)
        return "␟".join(padded)

    def score(self, prefix_chars: Tuple[str, ...], next_char: str) -> float:
        """Return log P(next_char | prefix_chars) using Katz-style backoff.

        Try full n-gram context first; if that context never appeared, back off
        to (n-1)-gram, etc., until we hit a unigram. Unigram unseen → pure add-1.
        """
        for k in range(self.n - 1, -1, -1):
            if k == 0:
                # Unigram backoff: use overall char frequency approximated by
                # treating the empty context as a bag of all starting positions
                key = "␟".join([BOS] * (self.n - 1))
            else:
                ctx = prefix_chars[-k:] if len(prefix_chars) >= k else prefix_chars
                padded = list(ctx)
                while len(padded) < self.n - 1:
                    padded.insert(0, BOS)
                key = "␟".join(padded)

            entry = self.contexts.get(key)
            if entry is None:
                continue
            count = entry["chars"].get(next_char, 0)
            # add-1 smoothing in log space
            return math.log(count + 1) - self._log_denoms[key]

        # Fully unseen → uniform over vocab
        return -math.log(self.vocab_size)


# --------------------------- beam search ---------------------------

def _logaddexp(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_beam_search_with_lm(
    log_probs: torch.Tensor,
    vocab,
    lm: CharNGramLM = None,
    beam_width: int = 20,
    alpha: float = 0.3,
    beta: float = 0.0,
    top_k_chars: int = 20,
    blank_idx: int = 0,
) -> str:
    """CTC prefix beam search with optional LM fusion.

    Args:
        log_probs: (T, V) tensor of per-timestep log probabilities
        vocab:     Vocab with idx_to_char + blank_idx
        lm:        CharNGramLM or None (None disables fusion, pure beam CTC)
        beam_width: number of beams to keep per timestep
        alpha:     LM weight (shallow fusion coefficient). 0 disables LM scoring.
        beta:      word insertion bonus (per added character, in log space)
        top_k_chars: only consider the top-K characters per timestep (speed)
        blank_idx: index of CTC blank token

    Returns:
        decoded string
    """
    T, V = log_probs.shape
    log_probs = log_probs.cpu()

    # beams: dict[prefix_tuple] -> (log_p_blank, log_p_nonblank)
    # Start with empty prefix, probability 1 of being "at blank state"
    beams = {(): (0.0, NEG_INF)}

    for t in range(T):
        # Only consider top-K chars for speed (CTC output is typically peaky)
        lp_t = log_probs[t]
        if top_k_chars < V:
            top_vals, top_idxs = torch.topk(lp_t, min(top_k_chars, V))
            top_chars = [(int(idx.item()), float(val.item())) for idx, val in zip(top_idxs, top_vals)]
        else:
            top_chars = [(c, float(lp_t[c].item())) for c in range(V)]

        # Always include blank
        blank_lp = float(lp_t[blank_idx].item())
        if all(c != blank_idx for c, _ in top_chars):
            top_chars.append((blank_idx, blank_lp))

        new_beams: dict = defaultdict(lambda: (NEG_INF, NEG_INF))

        for prefix, (p_b, p_nb) in beams.items():
            # Precompute some values
            prefix_total_prob = _logaddexp(p_b, p_nb)
            last_char_idx = prefix[-1] if prefix else None

            for c, lp_c in top_chars:
                if c == blank_idx:
                    # Blank extension: stay in same prefix, add to p_b
                    cur_b, cur_nb = new_beams[prefix]
                    extended = prefix_total_prob + lp_c
                    new_beams[prefix] = (_logaddexp(cur_b, extended), cur_nb)

                elif c == last_char_idx:
                    # Same char as last - two paths:
                    # 1) Repeat (stays same prefix, p_nb += p_nb_prev + lp_c)
                    cur_b, cur_nb = new_beams[prefix]
                    dup_contrib = p_nb + lp_c
                    new_beams[prefix] = (cur_b, _logaddexp(cur_nb, dup_contrib))

                    # 2) New char through blank (extends prefix, p_nb from p_b only)
                    new_prefix = prefix + (c,)
                    cur_b2, cur_nb2 = new_beams[new_prefix]
                    ch_str = vocab.idx_to_char.get(c, "")
                    lm_bonus = alpha * lm.score(tuple(vocab.idx_to_char.get(ci, "") for ci in prefix), ch_str) if lm else 0.0
                    ins_bonus = beta
                    new_contrib = p_b + lp_c + lm_bonus + ins_bonus
                    new_beams[new_prefix] = (cur_b2, _logaddexp(cur_nb2, new_contrib))

                else:
                    # Different char - extends prefix
                    new_prefix = prefix + (c,)
                    cur_b2, cur_nb2 = new_beams[new_prefix]
                    ch_str = vocab.idx_to_char.get(c, "")
                    lm_bonus = alpha * lm.score(tuple(vocab.idx_to_char.get(ci, "") for ci in prefix), ch_str) if lm else 0.0
                    ins_bonus = beta
                    ext_contrib = prefix_total_prob + lp_c + lm_bonus + ins_bonus
                    new_beams[new_prefix] = (cur_b2, _logaddexp(cur_nb2, ext_contrib))

        # Prune: keep top beam_width by total (p_b + p_nb)
        scored = [
            (prefix, (p_b, p_nb), _logaddexp(p_b, p_nb))
            for prefix, (p_b, p_nb) in new_beams.items()
        ]
        scored.sort(key=lambda x: x[2], reverse=True)
        beams = {p: (b, nb) for p, (b, nb), _ in scored[:beam_width]}

    # Pick best beam
    best_prefix, (b, nb) = max(beams.items(), key=lambda kv: _logaddexp(kv[1][0], kv[1][1]))
    # Convert indices to string (blanks already handled by beam search semantics)
    return "".join(vocab.idx_to_char.get(c, "") for c in best_prefix)


# --------------------------- quick test ---------------------------

if __name__ == "__main__":
    import sys
    # Minimal correctness check: no-LM beam search should match greedy on
    # a trivially-peaked distribution.
    import io
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

    # Mock vocab
    class _MockVocab:
        idx_to_char = {0: "", 1: "က", 2: "ခ", 3: "ဂ"}
        blank_idx = 0

    vocab = _MockVocab()
    # Build fake log_probs: 5 timesteps, blank then က then blank then ခ then blank
    import torch
    T, V = 5, 4
    lp = torch.full((T, V), -10.0)
    lp[0, 0] = 0.0   # blank
    lp[1, 1] = 0.0   # က
    lp[2, 0] = 0.0   # blank
    lp[3, 2] = 0.0   # ခ
    lp[4, 0] = 0.0   # blank

    # Without LM
    result = ctc_beam_search_with_lm(lp, vocab, lm=None, beam_width=5, alpha=0.0)
    print(f"No-LM beam search: {result!r}")
    assert result == "ကခ", f"Expected 'ကခ', got {result!r}"

    print("Smoke test passed.")
