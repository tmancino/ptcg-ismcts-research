"""Anytime PIMC score accumulation (GAMBIT_PIMC_ANYTIME) — the pure, engine-free core.

WHY THIS EXISTS
---------------
The shipped PIMC path (``CynthiaV1.select``) evaluates each of the ``top_actions`` candidates EXACTLY
ONCE — one ``_evaluate`` call = a fixed ``determinizations`` (det=3 shipped) rollout pass — and its only
use of the per-move wall-clock ``deadline`` is to STOP EARLY. Nothing GROWS to fill the budget, so on a
600s bank with a ~12s/decision ceiling we spend a small fraction of the available time and leave the rest
on the table. The det=1→3 bump was worth ~+4pt, i.e. more determinizations demonstrably help — so
spending the *whole* budget on more determinization passes is "the cheapest ELO on the board".

THE ANYTIME CONTRACT
--------------------
``anytime_scores`` keeps adding single-``_evaluate`` passes across all candidates, accumulating a running
MEAN per candidate, until the deadline — instead of returning after one pass. It GUARANTEES one full
sweep (every candidate gets >=1 estimate, so the returned score dict is never sparser than the fixed
path's coverage), then keeps sweeping while budget remains, honouring the deadline mid-sweep thereafter.

PURE / INJECTED SEAMS (so it is unit-testable on arm64 WITHOUT libcg.so — the ismcts.py pattern):
  • ``evaluate_fn(a) -> float`` — one det=D rollout pass for candidate ``a`` (the engine-bound work,
    injected; in the agent it is ``lambda a: self._evaluate(obs, [a], root_index)``). May raise; a raising
    pass is skipped (the candidate simply accrues no sample that pass), never aborting the search.
  • ``deadline_fn() -> bool`` — True when the per-decision wall-clock budget is spent (anytime stop).

This module owns NO engine dependency; the agent gates it behind GAMBIT_PIMC_ANYTIME (default OFF →
the original single-pass loop runs verbatim → byte-identical shipped behaviour).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .imagine_engine import ImagineError


@dataclass(frozen=True)
class EarlyStop:
    """Criticality early-stop policy for :func:`anytime_scores` (gated GAMBIT_ANYTIME_EARLYSTOP).

    WHY: the anytime loop spends the WHOLE per-move budget even when the first couple of passes already
    make the argmax decisive — that wall-clock is wasted on an easy decision and (under the Kaggle 600s
    bank + pacer) is exactly the time a later CRITICAL decision could have used. Stop when decisively
    ahead; keep searching when candidates are close. Closeness is the criticality signal itself: in
    danger states (B16 incoming-KO / B18 losing-race) candidate values cluster and stay high-variance,
    so the gap criterion structurally refuses to stop early there — no engine wiring needed.

    ``min_passes``: no early stop until EVERY candidate has this many successful samples (a candidate
    whose passes keep raising blocks early-stop → falls back to the deadline, conservative).
    ``gap``: leader mean − runner-up mean required to be decisive, in ``evaluate_fn`` value units
    (the shipped ``_evaluate`` blend lives in ~[-1, 1]; 0.15 ≈ a clearly-separated line).
    """

    min_passes: int = 2
    gap: float = 0.15


def earlystop_from_env(environ=None) -> EarlyStop | None:
    """THE single read site for the early-stop gate (default-drift guard): GAMBIT_ANYTIME_EARLYSTOP
    unset/OFF → None (ship default, byte-identical); ON → EarlyStop tuned by GAMBIT_ANYTIME_ES_MIN_PASSES
    (default 2) and GAMBIT_ANYTIME_ES_GAP (default 0.15). Bad numeric values fall back to the defaults
    (never raise — anti-DQ; the gate must not be able to crash agent construction)."""
    if environ is None:
        import os

        environ = os.environ
    if environ.get("GAMBIT_ANYTIME_EARLYSTOP", "") not in ("1", "true", "True"):
        return None
    try:
        min_passes = max(1, int(environ.get("GAMBIT_ANYTIME_ES_MIN_PASSES", "2")))
    except (TypeError, ValueError):
        min_passes = 2
    try:
        gap = float(environ.get("GAMBIT_ANYTIME_ES_GAP", "0.15"))
    except (TypeError, ValueError):
        gap = 0.15
    if not (gap > 0.0):  # 0/negative/NaN gap would stop on ties — refuse, use the default
        gap = 0.15
    return EarlyStop(min_passes=min_passes, gap=gap)


def _decisive(
    cand: list[int], sums: dict[int, float], counts: dict[int, int], es: EarlyStop
) -> bool:
    """True when every candidate has >= es.min_passes samples AND the leader's mean beats the
    runner-up's by >= es.gap (single candidate: sampled enough == decisive; argmax is fixed)."""
    if any(counts[a] < es.min_passes for a in cand):
        return False
    if len(cand) == 1:
        return True
    means = sorted((sums[a] / counts[a] for a in cand), reverse=True)
    return (means[0] - means[1]) >= es.gap


def anytime_scores(
    cand: Sequence[int],
    evaluate_fn: Callable[[int], float],
    deadline_fn: Callable[[], bool],
    early_stop: EarlyStop | None = None,
) -> dict[int, float]:
    """Accumulate a per-candidate mean value over as many det passes as the deadline allows.

    Returns ``{a: mean_value}`` for every candidate that got >=1 successful ``evaluate_fn`` call. Runs
    one DEADLINE-BOUNDED first sweep (parity with the fixed single-pass path, which also truncates at the
    deadline — a real cap fits a full sweep, a too-small cap truncates the tail), then keeps allocating
    passes to the FEWEST-SAMPLED candidate until ``deadline_fn()`` is True. PURE given the two seams (no
    engine, no wall-clock of its own).

    FEWEST-SAMPLES-FIRST (finding S2 fix): the old loop swept in ``cand`` order and broke mid-sweep on the
    deadline, so the low-index / high-prior HEAD candidates systematically accrued MORE passes than the
    tail — a prior-reinforcement bias that skewed the argmax and the distilled ``_emit`` target (and, when
    a head candidate's pass raised, left it under-sampled with no catch-up). Allocating each post-sweep
    pass to the currently least-sampled candidate keeps the sample counts uniform (within 1) regardless of
    deadline phase or which passes raised — the deadline no longer privileges any candidate by position.

    ``early_stop`` (default None → behaviour above verbatim, byte-identical): an :class:`EarlyStop`
    policy that ends the loop BEFORE the deadline once the argmax is decisive — checked after the
    guaranteed first sweep and after every subsequent pass. Time saved returns to the caller's budget
    bank (the pacer spends it on harder decisions)."""
    cand = list(cand)
    sums: dict[int, float] = {a: 0.0 for a in cand}
    counts: dict[int, int] = {a: 0 for a in cand}
    # First sweep is DEADLINE-BOUNDED (hard per-move wall-clock — TRUE parity with the flat single-pass
    # path, which also breaks at the deadline BEFORE each eval). A real cap always fits a full sweep, so
    # the common case is unchanged; only a cap too small for one sweep truncates the tail. That
    # truncation is the fix: the OLD unconditional full sweep ran n_candidates × per_eval REGARDLESS of
    # the cap, so a slow eval blew the per-move budget and could drain the 600s match bank (the anytime
    # runaway, exp-0464). Un-evaluated tail candidates are simply absent from the result, exactly as on
    # the flat path — the pacer floor keeps enough budget that at least the leading candidates are seen.
    for a in cand:
        if deadline_fn():
            break
        try:
            sums[a] += float(evaluate_fn(a))
            counts[a] += 1
        except ImagineError:
            raise  # WORK-OR-FAIL: imagination failures propagate
        except Exception:  # noqa: BLE001 — a failed determinization pass just yields no sample
            continue
    # Then: while budget remains, draw the FEWEST-sampled candidate (ties → earliest in cand order, a
    # stable prior tiebreak). Uniform allocation independent of deadline phase.
    order = {a: i for i, a in enumerate(cand)}
    while not deadline_fn():
        if early_stop is not None and _decisive(cand, sums, counts, early_stop):
            break
        a = min(cand, key=lambda c: (counts[c], order[c]))
        try:
            sums[a] += float(evaluate_fn(a))
            counts[a] += 1
        except ImagineError:
            raise  # WORK-OR-FAIL: imagination failures propagate
        except Exception:  # noqa: BLE001 — a failed pass yields no sample; the retry loop re-selects it
            counts[a] += 0  # no-op: keep it the fewest-sampled so the next iteration re-draws it
            if deadline_fn():
                break
            continue
    return {a: sums[a] / counts[a] for a in cand if counts[a] > 0}


def sh_scores(
    cand: Sequence[int],
    evaluate_fn: Callable[[int], float],
    deadline_fn: Callable[[], bool],
    early_stop: EarlyStop | None = None,
) -> dict[int, float]:
    """Sequential-Halving allocation at the PIMC root (gated GAMBIT_ROOT_SH — P2.1).

    WHY: :func:`anytime_scores` splits the budget UNIFORMLY, so with 8 candidates and ~N passes each
    candidate gets N/8 — most of it spent refining arms the first samples already showed are losers.
    Sequential Halving (Karnin et al.; the allocation inside Gumbel AlphaZero, which shows policy
    improvement at 2–16 sims — exactly our passes-per-decision regime) instead eliminates the bottom
    half each round and DOUBLES the per-survivor sample count, concentrating the budget where the
    argmax is actually decided.

    ANYTIME ADAPTATION (deadline seam, total budget unknown): deadline-bounded first sweep (parity with
    anytime_scores / the flat path — truncates at the deadline) → each round: drop to the top ``ceil(n/2)`` by running mean
    (zero-sample arms eliminated first — a candidate we could not measure cannot be defended), then
    sample survivors fewest-first until each reaches double the previous round's count. Never halves
    below a FINAL PAIR, which soaks all remaining budget (the det=1→3 lesson: more passes on the
    contenders keep paying) — the deadline, not a fixed schedule, ends the loop. Composes with
    ``early_stop``: decisiveness is checked over the CURRENT SURVIVORS after each elimination, so a
    runaway leader still banks the leftover clock. Same contract as anytime_scores: pure, raising
    passes yield no sample, returns ``{a: mean}`` for every candidate with >=1 successful pass."""
    cand = list(cand)
    sums: dict[int, float] = {a: 0.0 for a in cand}
    counts: dict[int, int] = {a: 0 for a in cand}
    order = {a: i for i, a in enumerate(cand)}

    def _pass(a: int) -> None:
        try:
            sums[a] += float(evaluate_fn(a))
            counts[a] += 1
        except ImagineError:
            raise  # WORK-OR-FAIL: imagination failures propagate
        except Exception:  # noqa: BLE001 — a failed determinization pass just yields no sample
            pass

    for a in cand:  # first sweep, DEADLINE-BOUNDED (hard wall-clock parity with the flat path — a real
        if deadline_fn():  # cap fits a full sweep; a too-small cap truncates the tail, never overruns)
            break
        _pass(a)
    survivors = list(cand)
    target = 1  # per-survivor sample count reached by the completed round; doubles each round
    while not deadline_fn():
        if len(survivors) > 2:
            keep = (len(survivors) + 1) // 2
            survivors = sorted(
                survivors,
                key=lambda a: (-(sums[a] / counts[a]) if counts[a] else float("inf"), order[a]),
            )[:keep]
        if early_stop is not None and _decisive(survivors, sums, counts, early_stop):
            break
        target *= 2
        while not deadline_fn() and any(counts[a] < target for a in survivors):
            a = min(
                (x for x in survivors if counts[x] < target),
                key=lambda c: (counts[c], order[c]),
            )
            _pass(a)
    return {a: sums[a] / counts[a] for a in cand if counts[a] > 0}
