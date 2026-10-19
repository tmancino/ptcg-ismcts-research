"""Full leaf-value fix — the search's leaf is prize-count + bench-count only, so it CANNOT judge the
results of attacks (the real ceiling, per the 2026-06-29 analysis). This adds the three things it's blind to:

  (a) damage-progress — chip already on the opponent's board (KO setup the prize term can't see),
  (b) RETALIATION read — the opponent's best return attack vs OUR active, prize-weighted: a cheap estimate
      of "one ply into the opponent's turn" so the leaf sees that attacking exposed a multi-prize body to a
      return KO (the turn-end horizon never simulates the opponent's turn), and
  (c) status — our active disabled (asleep/paralyzed) is bad; the opponent's active disabled is good.

Pure (no cg import): fed the engine-free numbers it needs. Each term is a small, bounded nudge on the
[-1,1] leaf; the caller weights them. arm64-unit-testable.
"""
from __future__ import annotations

import math

SPREAD_NORM = 300.0
DECKOUT_TAU = 10.0
ENERGY_IDLE_PENALTY = 0.1


def _in_play(side):
    out = []
    for p in list(getattr(side, "active", None) or []) + list(getattr(side, "bench", None) or []):
        if p is not None:
            out.append(p)
    return out


def damage_progress(opp, norm: float = SPREAD_NORM) -> float:
    """Σ damage on the opponent's in-play Pokémon / norm, capped to [0,1]. Offense-only ⇒ develop-safe."""
    dmg = 0.0
    for p in _in_play(opp):
        try:
            d = int(getattr(p, "maxHp", 0) or 0) - int(getattr(p, "hp", 0) or 0)
        except (TypeError, ValueError):
            continue
        if d > 0:
            dmg += d
    return min(1.0, dmg / norm) if norm > 0 else 0.0


def retaliation_threat(my_active_hp, opp_best_damage, my_active_prize) -> float:
    """The leaf's estimate of next turn: NEGATIVE when our active is exposed to a return attack, scaled by
    the prizes we'd surrender. Lethal exposure of a 3-prize Mega ≈ −3 (the caller weights it ~0.1 → ≈ −0.3,
    roughly the 3/6 prize swing it foreshadows). Near-lethal is a partial penalty. 0 when safe. Never raises."""
    try:
        hp = int(my_active_hp or 0)
    except (TypeError, ValueError):
        return 0.0
    if hp <= 0:
        return 0.0
    pv = max(1, int(my_active_prize) if my_active_prize else 1)
    try:
        ob = float(opp_best_damage or 0)
    except (TypeError, ValueError):
        ob = 0.0
    if ob >= hp:                       # exposed to a LETHAL return next turn
        return -float(pv)
    margin = (hp - ob) / hp            # how far from lethal (1.0 = full HP, 0 = at lethal)
    return -0.3 * max(0.0, 1.0 - margin) * pv


def bench_threat(bench, prizes_for) -> float:
    """Bench-exposure penalty vs SPREAD (Dragapult Phantom Dive smears counters across our bench; Dusknoir
    then CONSOLIDATES them into precise multi-KOs). ``retaliation_threat`` is ACTIVE-only and blind to this —
    exactly the structural gap corpus P1 names. This reads our BENCH: each already-DAMAGED benched body is a
    standing liability the spread can finish, weighted by the prizes it surrenders and how chipped it is
    (near-KO = worse). UNDAMAGED bench is 0 (does NOT discourage development — only penalizes exposed chip).

    ``bench`` = our benched Pokémon (each with ``hp`` + ``maxHp``); ``prizes_for(card_id)`` → 1/2/3. Bounded;
    the caller scales by ``GAMBIT_LEAF_BENCH_THREAT_W`` (default 0 → byte-identical). Never raises."""
    total = 0.0
    for pk in (bench or []):
        if pk is None:
            continue
        try:
            hp = int(getattr(pk, "hp", 0) or 0)
            mx = int(getattr(pk, "maxHp", 0) or 0)
        except (TypeError, ValueError):
            continue
        if hp <= 0 or mx <= 0 or hp >= mx:      # KO'd, unknown, or UNDAMAGED → no liability
            continue
        dmg_frac = 1.0 - hp / mx                 # 0 (full) → 1 (near-KO): more chipped = more finishable
        try:
            pv = max(1, int(prizes_for(int(getattr(pk, "id", -1)))))
        except (TypeError, ValueError):
            pv = 1
        total += dmg_frac * pv
    return -total


def spread_bench_penalty(opp_can_spread: bool, bench, prizes_for) -> float:
    """PROPERTY-AWARE bench-exposure: fire the ``bench_threat`` spread penalty ONLY when the opponent can
    actually SPREAD/SNIPE — detected from the opponent's effect TAGS (card_registry), not a hardcoded
    matchup name. This generalizes the Dragapult-specific bench_threat to ANY spreader in ANY card set:
    the leaf reads *what the opponent does* (a property), so a never-seen spread deck is judged correctly.
    0 when the opponent can't spread (develop freely) or the bench is undamaged. Pure; never raises."""
    if not opp_can_spread:
        return 0.0
    return bench_threat(bench, prizes_for)


def status_value(my_active_disabled: bool, opp_active_disabled: bool) -> float:
    """+ when the OPPONENT's active is disabled (asleep/paralyzed — they may lose their turn), − when OURS
    is. A small tempo nudge the damage-only leaf scores at zero."""
    return (0.5 if opp_active_disabled else 0.0) - (0.5 if my_active_disabled else 0.0)


def deckout_pressure(my_deck_count, opp_deck_count, tau: float = DECKOUT_TAU) -> float:
    """The leaf's DECK-OUT read — the win-con the prize-count leaf is blind to. Our shipped leaf value is
    (opp_prize − me_prize)/6: pure prize count. Control decks (Slowking / Zoroark) win ~72% by decking the
    OPPONENT out with their own prizes still on the board, so the prize-only leaf mis-reads every one of
    those states as if WE are winning (or they are losing). This adds a small, bounded deck-out-proximity
    term: reward the OPPONENT being closer to deck-out (low opp deckCount) and penalise OUR own low
    deckCount. proximity(d) = exp(−d/tau) → 1 when a deck is empty, ~0 with a full deck, so the term is
    meaningfully non-zero ONLY in the mill endgame (a full-deck early game reads ~0, never distorting
    normal play). Returns proximity(opp) − proximity(me), bounded in (−1, 1); EXACTLY 0.0 when the two
    deck counts are equal (neutral — byte-identical to no-op at parity). Pure, arm64, never raises."""
    try:
        my_d = max(0, int(my_deck_count if my_deck_count is not None else 0))
        opp_d = max(0, int(opp_deck_count if opp_deck_count is not None else 0))
    except (TypeError, ValueError):
        return 0.0
    if tau <= 0:
        return 0.0
    return math.exp(-opp_d / tau) - math.exp(-my_d / tau)


def energy_development(n_powered_attackers, hand_energy, idle_penalty: float = ENERGY_IDLE_PENALTY,
                       shape: str = "backup") -> float:
    """The leaf's SECOND-ATTACKER read (the 55k energy-curve study). Winning MegaStarmie develops board
    energy to ~2 (active + ONE backup attacker) and holds flat; because its attack costs 1 energy, the
    agent likely stops attaching once the active can attack and NEVER develops a second powered attacker →
    no powered follow-up when the active is KO'd → the prize-race stalls. The count/prize leaf is blind to
    this: it scores a lone-powered-active state the same as a state with a developed backup.

    This rewards having a SECOND powered attacker (a powered attacker = an in-play Pokémon with ≥1 attached
    energy — the cheap "can attack" proxy for this 1-cost deck) and lightly penalises energy sitting IDLE in
    hand (attached-but-undeveloped is what we want, not hoarding). NOT maximal attaching: the backup reward
    saturates at ONE developed backup (min(1, n-1)). Concretely:
        reward = min(1.0, max(0, n_powered_attackers - 1))   # 0 for just the active, +1 once a backup is up
               − ENERGY_IDLE_PENALTY * hand_energy            # small nudge off hoarding energy in hand
    Bounded to [-1, 1]. EXACTLY 0.0 when only the active is powered and no energy sits idle in hand
    (neutral — byte-identical to no-op at the un-developed baseline). Pure, arm64, never raises."""
    try:
        n = max(0, int(n_powered_attackers if n_powered_attackers is not None else 0))
    except (TypeError, ValueError):
        return 0.0
    try:
        he = max(0, int(hand_energy if hand_energy is not None else 0))
    except (TypeError, ValueError):
        he = 0
    # reward shape (our 41 ladder games: LOSSES fail at n_powered 0→1 — a BARE active in 59% of under-developed
    # states — not at 1→2; the corpus "develop to 2 and hold" target is aspirational, our binding constraint is
    # SUSTAINING one powered attacker). Two arms:
    #   "backup"  — original corpus-derived: +1 only for a developed 2nd attacker (0 across the whole 0→1 range).
    #   "sustain" — credit keeping ≥1 powered (0 / 0.5 / 1.0 for n=0 / 1 / 2+): targets our actual bare-active miss.
    if shape == "sustain":
        reward = min(2.0, float(n)) / 2.0        # 0.0 bare, 0.5 one powered attacker, 1.0 a developed backup
    else:
        reward = min(1.0, float(max(0, n - 1)))  # +1 for a developed 2nd attacker, saturates (not maximal)
    # idle_penalty scales the hand-hoard nudge. Our own games show hand reserve is DRY in losses (~0.95 vs wins
    # ~3.9) — we do NOT hoard — so both live arms set idle_penalty=0. A/B decides if the penalty ever helps.
    try:
        ip = float(idle_penalty)
    except (TypeError, ValueError):
        ip = ENERGY_IDLE_PENALTY
    idle = ip * he                               # lightly discourage energy sitting idle in hand (scaled)
    return max(-1.0, min(1.0, reward - idle))


# Our primary 3-cost Mega attackers (both big attacks cost 3): Mega Starmie ex, Mega Froslass ex.
PRIMARY_ATTACKER_IDS = frozenset({1031, 861})
ATTACK_COST = 3  # {C}{C}{C} Nebula Beam / the Froslass 3-cost — the breakpoint we must reach


def energy_commit(me, primary_ids=PRIMARY_ATTACKER_IDS, cost: int = ATTACK_COST,
                  bench_discount: float = 0.25) -> float:
    """Credit energy COMMITTED to our primary Mega attacker toward its 3-cost, weighting the ACTIVE
    position higher than the bench — the exact asset the shipped 2-term (prize+bench count) leaf is blind
    to and that the default-ON retaliation term actively PENALIZES: it prices keeping a 2-prize Mega active
    as return-KO exposure (−0.20, scripts/repro_energy_commit_leaf.py), so the search ranks "switch to a
    fresh body / spread energy" >= "keep building the 2-energy Mega active" and ABANDONS the partial build —
    the #1 loss lever (we reach 3 energy in ~16% of games vs ~52% for the field).

    Score = max over our primary Megas of  min(energy,cost)/cost · (1 if ACTIVE else bench_discount).
    The active weighting is the crux: a 2-energy Mega ACTIVE (about to attack) must outscore that SAME Mega
    benched (energy stranded, one more promote-turn from attacking), or the term can't distinguish committing
    from abandoning. CONCENTRATION on one body (max, not sum) so it can't be gamed by spreading energy across
    Megas — the very misplay it corrects. Saturates at the 3-cost breakpoint. Offense/asset-only ⇒
    develop-safe: an empty board scores 0, never negative → can't incentivise emptying the board.
    ``bench_discount`` < 1 keeps a benched build credited (it IS an asset) but strictly below the active one.
    Pure, arm64, never raises."""
    if cost <= 0:
        return 0.0
    best = 0.0
    try:
        actives = [p for p in (getattr(me, "active", None) or []) if p is not None]
        for p in _in_play(me):
            if int(getattr(p, "id", -1)) in primary_ids:
                n = min(len(getattr(p, "energies", None) or []), cost) / float(cost)
                is_active = any(p is a for a in actives)
                score = n if is_active else n * float(bench_discount)
                if score > best:
                    best = score
    except Exception:  # noqa: BLE001 — a bad read contributes 0, never crashes the leaf
        return 0.0
    return best


def energy_commit_safe(me, opp, prizes_for, best_hit_fn, primary_ids=PRIMARY_ATTACKER_IDS,
                       cost: int = ATTACK_COST, bench_discount: float = 0.25,
                       mode: str = "scale", threshold: float = 0.5) -> float:
    """CONDITIONAL energy-commit: the SAME committed-energy credit as ``energy_commit``, but paid ONLY when
    the built body is NOT return-KO-exposed.

    WHY: the blunt ``energy_commit`` fixed reach-3 behaviorally (24→64%) but LOST win-rate at strongX
    (OFF 70.8% vs w0.45 69.3%), concentrated in prize-trade cells (Alakazam −5.0, Grimmsnarl −2.4,
    Lucario −1.6). Root cause: crediting energy on the ACTIVE 2-prize Mega forces the search to KEEP that
    Mega active to build it, exposing it to a return-KO → prize-trade-down. The default-ON
    ``retaliation_threat``'s "abandon" preference was PARTLY correct HEDGING — the blunt term over-rode it
    unconditionally. This term reuses the exact exposure signal ``retaliation_threat`` prices (the
    opponent's best return damage vs OUR active's HP) and only credits the build when the active body can
    survive the return.

    EXPOSURE is an ACTIVE-body concept: only our ACTIVE Mega can be return-KO'd THIS turn. A BENCHED Mega
    build is the safe hedge itself (out of the line of fire) — it is credited UN-conditionally (that is the
    develop-a-second-attacker-safely line we WANT). So:

      • credited body is the BENCHED Mega  → full credit (safe by construction).
      • credited body is the ACTIVE Mega   → credit scaled/gated by its return-KO exposure:
          exposure_frac = clamp(opp_best_damage / active_hp, 0, 1)   (1.0 = lethal return available)
          mode="scale" (default): credit · (1 − exposure_frac)   — smooth hedge (recommended)
          mode="gate":            credit · 1[exposure_frac < threshold]  — hard cutoff

    ``best_hit_fn(opp_active, opp, me)`` → the opponent's best return damage vs our active (pass the SAME
    callable the retaliation term uses so the exposure read is identical: raw ``_best_hit_for`` or the
    weakness/KO-math-v2-adjusted variant). ``prizes_for`` is accepted for signature-parity / future
    prize-weighting but exposure here is HP-fraction (prize weighting already lives in retaliation_threat,
    which composes additively). Pure, arm64, never raises — a bad read contributes the UN-gated blunt credit
    (fail-safe toward the proven-behavioral term, never a crash)."""
    if cost <= 0:
        return 0.0
    try:
        actives = [p for p in (getattr(me, "active", None) or []) if p is not None]
        # find the winning body EXACTLY as energy_commit does (max score), and whether it is active
        best = 0.0
        best_is_active = False
        for p in _in_play(me):
            if int(getattr(p, "id", -1)) in primary_ids:
                n = min(len(getattr(p, "energies", None) or []), cost) / float(cost)
                is_active = any(p is a for a in actives)
                score = n if is_active else n * float(bench_discount)
                if score > best:
                    best = score
                    best_is_active = is_active
        if best <= 0.0:
            return 0.0
        if not best_is_active:
            return best              # benched build = safe hedge, credit unconditionally
        # active build: price its return-KO exposure
        my_act = actives[0] if actives else None
        opp_actives = [p for p in (getattr(opp, "active", None) or []) if p is not None]
        opp_act = opp_actives[0] if opp_actives else None
        if my_act is None or opp_act is None:
            return best              # no exposure computable → unconditional (fail-safe to blunt term)
        hp = int(getattr(my_act, "hp", 0) or 0)
        if hp <= 0:
            return best
        try:
            res = best_hit_fn(opp_act, opp, me)
            ob = float(res[0] if isinstance(res, tuple) else res)
        except Exception:  # noqa: BLE001
            return best              # exposure read failed → fail-safe to blunt credit
        exposure_frac = max(0.0, min(1.0, ob / hp))
        if mode == "gate":
            return best if exposure_frac < float(threshold) else 0.0
        return best * (1.0 - exposure_frac)          # "scale" (default)
    except Exception:  # noqa: BLE001 — never crash the leaf
        return 0.0


def energy_prize_potential(me, opp, prizes_for, best_hit_fn, primary_ids=PRIMARY_ATTACKER_IDS,
                           cost: int = ATTACK_COST, expose_k: float = 0.5) -> float:
    """Value energy as its expected contribution to the PRIZE RACE — an "efficient powerful attack
    that survives" — WITHOUT the survival-turtle failure that sank ``energy_commit_safe``.

    Motivation (lab lead, 2026-07-12): value each energy by the % of the deck's attack strength it
    unlocks in the prize race, crediting energy on ATTACKING and SURVIVING bodies correctly. The prior
    ``energy_commit_safe`` HARD-discounted an exposed active build (full ``1−exposure_frac``, no
    exemptions) → it (a) can push the search to ABANDON an exposed partial build and (b) TURTLES in
    prize-trade cells (it lost worst on Alakazam −5.0 / Grimmsnarl −2.4 @ strongX). The correction:
    **survival is INSTRUMENTAL to prizes, not terminal** — we must still trade damage early and take
    ready/favorable trades. So the exposure discount is (1) EXEMPTED when the body can swing NOW
    (readiness==1 → let it attack/trade), (2) EXEMPTED on a favorable/even prize trade
    (take ≥ concede), and (3) otherwise only a GENTLE partial nudge toward the safe build location
    (``expose_k`` = 0.5, i.e. half of ``1−exposure_frac``, NOT the full hard discount) so it prefers
    "build on the bench, promote when ready" without refusing to race.

    Score = max over our primary Megas b of:
        readiness_b   = min(energy_b, cost)/cost                 # progress toward a powerful attack
        prize_rate_b  = 1.0                                      # both our Megas ARE the deck's peak
                                                                 # attacker (3-cost ex) → uniform here;
                                                                 # the % differentiation is the OBS's job
        trade_factor  = 1.0                       if benched     (safe, out of the line of fire)
                      = 1.0                       if readiness_b >= 1.0  (can swing NOW — trade freely)
                      = 1.0                       if take >= concede     (favorable/even prize trade)
                      = 1.0 − expose_k·exposure_frac   otherwise  (stranded+exposed+unready — GENTLE)
      where concede = prizes_for(active body), take = prizes_for(opp active) if we could KO it, else 0,
      exposure_frac = clamp(opp_best_return_damage / active_hp, 0, 1)  (the SAME read the retaliation
      term + energy_commit_safe use — pass the identical ``best_hit_fn``).

    CONCENTRATION on one body (max, not sum) — can't be gamed by spreading energy. Offense/asset-only ⇒
    empty board scores 0, never negative (can't incentivise emptying the board). Pure, arm64, never
    raises — a bad read contributes 0 (fail-safe, never a crash). Default weight 0 (unset==ship)."""
    if cost <= 0:
        return 0.0
    try:
        actives = [p for p in (getattr(me, "active", None) or []) if p is not None]
        my_act = actives[0] if actives else None
        # exposure read (active-only concept) computed ONCE — identical to energy_commit_safe.
        exposure_frac = 0.0
        try:
            opp_actives = [p for p in (getattr(opp, "active", None) or []) if p is not None]
            opp_act = opp_actives[0] if opp_actives else None
            hp = int(getattr(my_act, "hp", 0) or 0) if my_act is not None else 0
            if my_act is not None and opp_act is not None and hp > 0:
                res = best_hit_fn(opp_act, opp, me)
                ob = float(res[0] if isinstance(res, tuple) else res)
                exposure_frac = max(0.0, min(1.0, ob / hp))
        except Exception:  # noqa: BLE001 — no exposure computable → treat as unexposed (0.0)
            exposure_frac = 0.0
        # prize-trade balance for the ACTIVE body (only relevant when it's a primary Mega building)
        concede = float(prizes_for(int(getattr(my_act, "id", -1)))) if my_act is not None else 0.0
        take = 0.0
        try:
            opp_actives = [p for p in (getattr(opp, "active", None) or []) if p is not None]
            if opp_actives:
                take = float(prizes_for(int(getattr(opp_actives[0], "id", -1))))
        except Exception:  # noqa: BLE001
            take = 0.0

        best = 0.0
        for p in _in_play(me):
            if int(getattr(p, "id", -1)) in primary_ids:
                readiness = min(len(getattr(p, "energies", None) or []), cost) / float(cost)
                if readiness <= 0.0:
                    continue
                is_active = my_act is not None and p is my_act
                if not is_active:
                    trade_factor = 1.0                     # benched build = safe, full prize-race credit
                elif readiness >= 1.0:
                    trade_factor = 1.0                     # can swing NOW — trade/attack freely
                elif take >= concede:
                    trade_factor = 1.0                     # favorable/even prize trade — don't turtle
                else:
                    # stranded + exposed + not-yet-ready: GENTLE nudge toward the safe build location
                    trade_factor = 1.0 - float(expose_k) * exposure_frac
                score = readiness * trade_factor           # prize_rate_b == 1.0 for our two Megas
                if score > best:
                    best = score
        return best
    except Exception:  # noqa: BLE001 — never crash the leaf
        return 0.0
