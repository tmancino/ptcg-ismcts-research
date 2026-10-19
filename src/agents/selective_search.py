"""Selective search — search as an exception handler.

The measured motivation:
  (a) a strong RL net RAW beats itself + naive search (ladder: rlraw 856 > rlprior 796) because
      the noisy heuristic leaf overrides the net's good decisions;
  (b) 'more thinking is worse' at scale (paced 8s/move −6.0pt z=−2.4 vs flat);
  (c) ~40% of decisions are genuine near-ties where search adds nothing;
  (d) the regret map concentrates decision value in a MINORITY of states.

So: play the net's argmax by DEFAULT and invoke the (expensive, noisy-leaf) search ONLY when the
net is genuinely UNCERTAIN. Uncertainty is read from the net's own policy prior over the top-k
candidates: a high normalized policy entropy (many real contenders) OR a small top1-top2 softmax
gap (a genuine near-tie) → fall through to search; otherwise return the argmax (~ms fast path).

This module is PURE (stdlib only): the entropy / gap / trigger helpers are engine-free and
net-free so they unit-test in isolation, and it carries the process-global fast/searched counters
(mirroring agents/strict.py's counter registry) so a run reports the search-invocation rate.
Imports cleanly on the torch-free Kaggle node.
"""
from __future__ import annotations

import math
import os
from collections import Counter

# Defaults (also the champion CLAUDE.md-style env knobs). Trigger fires if entropy >= T OR gap <= G.
DEFAULT_ENTROPY_T = 0.6   # normalized top-k policy entropy in [0,1]; >= this → uncertain → search
DEFAULT_GAP_T = 0.08      # top1-top2 softmax-prob gap; <= this → genuine near-tie → search
DEFAULT_TOPK = 8          # only the top-k candidates count toward entropy/gap (the real contenders)

# Process-global invocation counters (module-level so they aggregate across every pilot decision in
# the process and are readable from a run's PROBE / report line, exactly like agents/strict.py).
_COUNTS: Counter = Counter()


def _softmax_topk(logits, topk: int):
    """Return the softmax probabilities of the ``topk`` highest logits (descending), numerically
    stable. Fewer than ``topk`` options → all of them. PURE; never raises on a well-formed list."""
    if not logits:
        return []
    vals = sorted((float(x) for x in logits), reverse=True)[: max(1, int(topk))]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    z = sum(exps)
    if z <= 0.0:
        return [1.0 / len(exps)] * len(exps)
    return [e / z for e in exps]


def normalized_topk_entropy(logits, topk: int = DEFAULT_TOPK) -> float:
    """Normalized Shannon entropy (base-e / log(k), so in [0,1]) of the softmax over the top-k
    logits. 1.0 = a flat top-k (max uncertainty); 0.0 = one option owns all the mass (or <2
    contenders). The long tail of hopeless options is IGNORED (top-k scoped) so the trigger reasons
    over the REAL contenders, not the padded option list. PURE; degenerate inputs → 0.0."""
    probs = _softmax_topk(logits, topk)
    k = len(probs)
    if k < 2:
        return 0.0
    h = -sum(p * math.log(p) for p in probs if p > 0.0)
    return h / math.log(k)  # log(k) = the entropy of the flat top-k → normalize to [0,1]


def top1_top2_gap(logits) -> float:
    """The softmax-probability gap between the two highest logits (p1 - p2, over the FULL softmax
    of all options). A confident pick → ~1.0; a genuine near-tie → ~0.0. Fewer than 2 options →
    1.0 (no rival → maximally confident → never triggers the gap arm). PURE; never raises."""
    if not logits or len(logits) < 2:
        return 1.0
    vals = [float(x) for x in logits]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    z = sum(exps)
    if z <= 0.0:
        return 0.0
    probs = sorted((e / z for e in exps), reverse=True)
    return probs[0] - probs[1]


def should_search(
    logits,
    entropy_t: float = DEFAULT_ENTROPY_T,
    gap_t: float = DEFAULT_GAP_T,
    topk: int = DEFAULT_TOPK,
) -> bool:
    """The TRIGGER: search iff the net is genuinely uncertain — normalized top-k policy entropy
    ``>= entropy_t`` OR the top1-top2 softmax gap ``<= gap_t``. Otherwise the argmax is confident
    enough to play directly. PURE; a degenerate prior (0/1 option) → confident → False."""
    if not logits or len(logits) < 2:
        return False  # nothing to be uncertain about → play the (forced) option, no search
    if normalized_topk_entropy(logits, topk) >= entropy_t:
        return True
    return top1_top2_gap(logits) <= gap_t


# ── invocation counters (probe-readable; mirrors agents/strict.py) ──────────────────────────────

def record_fast() -> None:
    """A decision that took the argmax fast path (net was confident; no search)."""
    _COUNTS["fast"] += 1


def record_searched() -> None:
    """A decision that TRIGGERED search (net uncertain → fell through to the search dispatch)."""
    _COUNTS["searched"] += 1


def counters() -> dict:
    """``{'fast': n, 'searched': m}`` snapshot (probe-readable). Both keys always present."""
    return {"fast": int(_COUNTS.get("fast", 0)), "searched": int(_COUNTS.get("searched", 0))}


def search_rate() -> float:
    """Fraction of pilot decisions that invoked search (searched / (fast+searched)); 0.0 when no
    decisions were recorded (never divides by zero)."""
    c = counters()
    tot = c["fast"] + c["searched"]
    return (c["searched"] / tot) if tot else 0.0


def reset_counters() -> None:
    """Clear the process counters. For tests + per-run report boundaries."""
    _COUNTS.clear()


def env_thresholds():
    """Resolve (entropy_t, gap_t, topk) from the env knobs, falling back to the defaults. A bad
    value falls to the default (never raises) so the pilot always runs."""
    def _f(name, default):
        try:
            v = os.environ.get(name)
            return float(v) if v not in (None, "") else default
        except (TypeError, ValueError):
            return default

    def _i(name, default):
        try:
            v = os.environ.get(name)
            return int(v) if v not in (None, "") else default
        except (TypeError, ValueError):
            return default

    return (
        _f("GAMBIT_SEL_ENTROPY_T", DEFAULT_ENTROPY_T),
        _f("GAMBIT_SEL_GAP_T", DEFAULT_GAP_T),
        _i("GAMBIT_SEL_TOPK", DEFAULT_TOPK),
    )
