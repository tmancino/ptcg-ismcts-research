"""Per-deck custom LEAF EVALUATORS — the Tier-1 expert of the belief-routed matchup MoE.

The matchup-profile router (`agents/matchup_profiles`) can carry a ``leaf = "<name>"`` key per archetype.
When the agent's belief puts the opponent on that deck (best-guess ≥ ``theta``), `CynthiaV1`'s heuristic
leaf value ADDS this deck-specific evaluator's term on top of the generalist value. Off-matchup the key is
absent ⇒ ``val`` untouched (champion byte-identical). Each evaluator is a BOUNDED, develop-safe ADDITIVE
term — the same contract as the built-in leaf terms, never a replacement — so composition stays safe and
the single-matchup gauntlet measures the whole cell. Engine-free, Kaggle-legal (belief is agent-side).

This is the Tier-1 rung of the cost-tiered expert: Tier-0 = composed primitive flags (free), Tier-1 = a
custom leaf evaluator here (small), Tier-2 = a specialist net (the router's ``net=`` seam). A learned
per-deck value head is just another registered evaluator that calls a small head — same seam.

Registry: ``LEAF_EVALUATORS[name](obs, root_index, me, opp, prof) -> float`` value adjustment. ``prof`` is
the resolved profile dict (weights are tunable from the ``.toml``). A missing/bad name contributes 0.0
(the dispatch in `CynthiaV1.value` is try/except-guarded).
"""
from __future__ import annotations


def _powered(pk) -> bool:
    """A powered Pokémon = at least one attached energy (a cheap 'can attack next turn' proxy)."""
    return pk is not None and len(getattr(pk, "energies", None) or []) >= 1


def lucario_raceclock(obs, root_index, me, opp, prof) -> float:
    """Mega Lucario ex is our WORST matchup (~28% field) and we lose by BENCH-OUT even when we bench —
    mined field data: 46% no_active vs Lucario *despite* benching — because it OUT-RACES us. The
    field-average leaf (prize + bench count) doesn't price the race. This deck-specific term values RACE
    SURVIVABILITY, not warm bodies:

      (1) + up to 2 POWERED backups on the bench (each ≥1 energy → a real follow-up attacker). Tied to
          energy on purpose: raw bench DEPTH was neutral (empty bodies don't survive the race); a powered
          backup is what lets us keep KOing after our active falls.
      (2) − feeding a high-prize KO: if the aggro active can KO our active next turn, penalize by the
          prizes we'd surrender (don't expose a Mega/ex into Lucario's KO range → anti-overcommit, the
          decision that walks us toward the bench-out cliff).

    Bounded (~[-0.15, +0.08]); weights tunable from the profile. Develop-safe (no empty-board incentive).
    """
    w_backup = float(prof.get("lucario_backup_w", 0.04))
    w_feed = float(prof.get("lucario_feed_w", 0.05))
    val = 0.0
    # (1) powered backups (saturate at 2 — we want a follow-up attacker, not maximal benching)
    powered_bench = 0
    for pk in (getattr(me, "bench", None) or []):
        if _powered(pk):
            powered_bench += 1
    val += w_backup * min(powered_bench, 2)
    # (2) anti-feed: don't leave a high-prize active in KO range of the aggro attacker
    try:
        from agents.orb_features import _best_hit_for, _prizes_for
        my_act = me.active[0] if getattr(me, "active", None) else None
        opp_act = opp.active[0] if getattr(opp, "active", None) else None
        if my_act is not None and opp_act is not None:
            opp_best, _ = _best_hit_for(opp_act, opp, me)   # opp's best return attack vs our active
            if opp_best >= getattr(my_act, "hp", 0):        # opp can KO our active next turn
                pv = _prizes_for(int(getattr(my_act, "id", -1)))  # prizes we'd surrender
                val -= w_feed * float(pv)
    except Exception:  # noqa: BLE001 — a bad read contributes 0, never crashes the leaf
        pass
    return val


LEAF_EVALUATORS = {
    "lucario_raceclock": lucario_raceclock,
}
