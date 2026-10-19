"""Ship-side helpers the tree search needs, VENDORED into the bundle.

WHY VENDORED. `_guessed_world`, `_fit_pick` and `_obs_to_dict` live in `tools/`, which is a lab
directory and is NOT carried in a submission bundle. Importing them at ship time would work on the
dev box and fail on the Kaggle node — the exact class of lab-environment leak that has killed
submissions here before (a bare `tomllib` import floored a whole bundle). So they are copied, and
the copy is the shipped truth.

DRIFT DISCIPLINE, and WHICH WAY IT NOW RUNS (corrected 2026-08-10, census #3). This file began as a
copy of `tools/oracle_label_pairwise.py` and `tools/oracle_label_turnend.py`. It is no longer the
copy: `fit_pick` / `select_bounds` / `obs_to_dict` here are what SHIPS and what plays, so this file
is the authority and the `tools/` labellers are the ones that must follow it. Fixing one and not the
other silently splits label-time legality from play-time legality, which is the same defect in a
different lane.

`guessed_world` is the determinizer THIS LINEAGE ships. An earlier header said it was mirrored from
`Ruby03Agent._begin_search` and that `agent._arch_pool` "does not exist here" — both were true of a
cross-lineage draft and are not true now: the shipped agent does carry `_begin_search` and
`_arch_pool`, and this function reads neither. It reads only `agent.deck_ids`.

Nothing here imports from `tools`, `training` or any lab-only path.
"""
from __future__ import annotations

import csv
import dataclasses
import os
import random
import sys

#: HOW THE DETERMINIZER IS DOING, readable by any caller. A world is either BUILT or REFUSED —
#: there is no third outcome, and in particular there is no repaired one. `refused_own` and
#: `refused_opp` are counted separately BECAUSE THEY MEAN DIFFERENT THINGS:
#:
#:   refused_own  — we know our own 60 EXACTLY, so our hidden zones can always be covered by it.
#:                  A shortfall here is a BUG in the zone accounting (a zone we are not reading),
#:                  never bad luck. It also warns once on stderr.
#:   refused_opp  — the opponent's pool is a GUESS (our own decklist stands in for theirs). If they
#:                  are playing something else, their shown cards need not come out of our 60 and
#:                  the pool can genuinely run short. That is the prior being wrong, not a defect.
#:
#: Read the rate with `world_refusal_rate()`. A high rate is itself a finding: it means most
#: simulations never started, and `TreeStats.health()` will separately report the search as
#: "WORLD BUILDER FAILING".
WORLD_STATS = {"built": 0, "refused_own": 0, "refused_opp": 0}


def world_refusal_rate() -> float:
    """Refused determinizations as a share of all attempts. 0.0 when nothing has been attempted."""
    total = WORLD_STATS["built"] + WORLD_STATS["refused_own"] + WORLD_STATS["refused_opp"]
    return 0.0 if total == 0 else (WORLD_STATS["refused_own"] + WORLD_STATS["refused_opp"]) / total


def _refuse(side: str):
    """REFUSE this determinization. The one and only response to an exhausted pool.

    Returns the same `(world, arch_hit)` shape every caller unpacks, with a `None` world. That is
    a sentinel the existing tree already copes with: `mcts_tree.MCTS.run` subscripts the world
    inside `search_begin(...)`, the resulting TypeError lands in the `except Exception` that
    already guards that call, `begin_failed` is incremented, and the iteration is skipped. A
    persistent refusal therefore trips the existing "WORLD BUILDER FAILING" health line instead of
    killing the search — and it can never be mistaken for a world that was quietly patched up.
    """
    WORLD_STATS["refused_" + side] += 1
    if side == "own" and WORLD_STATS["refused_own"] == 1:
        print("GAMBIT determinizer: OUR OWN hidden zones could not be covered by our own 60-card "
              "decklist. We know our deck exactly, so this is a DEFECT in the zone accounting "
              "(a zone holding physical cards that we are not subtracting), not an unlucky guess. "
              "The world is REFUSED, never repaired.", file=sys.stderr, flush=True)
    return None, False


def _cid(c):
    """The card id out of whatever shape the engine emitted — dict, one-element list, or bare int.

    `None` for a face-down card (the engine serialises those as JSON null) and for anything that
    carries no identity. Hoisted to module level because THREE zone readers need it now: our side,
    the opponent's side, and the global zones that sit on neither player.
    """
    if isinstance(c, dict):
        return c.get("id") or c.get("cardId")
    if isinstance(c, list) and c:
        return _cid(c[0])
    return c if isinstance(c, int) else None


def obs_to_dict(o):
    """SearchState observation (dataclass / LazyView) -> plain dict."""
    def conv(x):
        if hasattr(x, "_d"):                 # LazyView: the decoded dict, verbatim
            return x._d
        if dataclasses.is_dataclass(x):
            return {f: conv(getattr(x, f)) for f in x.__dataclass_fields__}
        if isinstance(x, list):
            return [conv(v) for v in x]
        return x
    return conv(o)


def select_bounds(sel):
    """The (minCount, maxCount) window this menu ACTUALLY declares — the one reader for both files.

    `mcts_tree` imports this rather than keeping its own copy. The tree assembles a set and
    `fit_pick` is the one place allowed to coerce it; if the two disagreed about the window, the
    tree would rank a set that `fit_pick` then quietly rewrote, and a rewritten pick is a move the
    search never ranked. One function means they cannot drift.

    `minCount == 0` IS LEGAL and means "you may choose nothing" — declining is often the correct
    move (not discarding, not attaching, not searching the deck). The previous reading was
    ``max(1, int(sel.minCount or 1))``, which got zero wrong TWICE on one line: ``or 1`` maps a
    real 0 to 1 before ``max(1, ...)`` ever sees it, and ``max(1, ...)`` would have floored it
    anyway. Every optional menu inside the search — and inside the rollout that scores it — was
    therefore played as a mandatory one, and the legal empty set was unreachable.

    A MISSING field still defaults to 1: absent is "the engine did not say", which for this API
    means an ordinary single selection. Only an explicit 0 means "you may decline".
    """
    mn = getattr(sel, "minCount", None)
    lo = 1 if mn is None else max(0, int(mn))
    mx = getattr(sel, "maxCount", None)
    hi = 1 if mx is None else int(mx)
    return lo, max(lo, hi)


def fit_pick(pick, sel, rng):
    """Coerce a pick into contract legality: distinct in-range indices, length within
    [minCount, maxCount]. A hand-rolled fallback that is not contract-legal is just a different
    illegal move — this is the one place that coercion is allowed to happen.

    An EMPTY RESULT IS A REAL ANSWER when `minCount == 0`: it is the legal "choose nothing" pick,
    not a failure. Callers must test the window rather than the truthiness of the list.
    """
    n = len(sel.option or [])
    lo, hi = select_bounds(sel)
    seen = []
    for x in (pick or []):
        x = int(x)
        if 0 <= x < n and x not in seen:
            seen.append(x)
    pool = [i for i in range(n) if i not in seen]
    rng.shuffle(pool)
    while len(seen) < lo and pool:
        seen.append(pool.pop())
    return seen[:hi]


def pilot_pick(order, sel):
    """How many of the net's ranked options the ROLLOUT PILOT should actually play (census #7).

    THE DEFECT. The pilot returned `[order[0]]` — exactly one option — whatever the menu asked for.
    On a menu that demands two or three (a multi-prize take, a two-card discard) the missing
    elements were then invented by `fit_pick`'s RANDOM pad. So the rollout that scores a position
    was piloted by our net for the first choice and by a coin for the rest, and every value backed
    up through that leaf is a blend of the two.

    THE RULE. WHICH options to take comes from the net's ordering; HOW MANY comes from the menu:
    `minCount` when the menu demands a number, one otherwise, never more than `maxCount` and never
    more than the menu offers. `fit_pick` remains the only thing allowed to coerce, and now has
    nothing left to invent on a mandatory menu.

    WHAT THIS DELIBERATELY DOES NOT DO, so nobody reads it as an oversight: on an "up to N" menu it
    still takes ONE. Taking N would be a guess in the other direction — nothing in an ORDERING says
    how many options are worth taking, only which are best, and the pilot has no count head to ask.
    Answering that properly needs per-option scores and a threshold measured against play, which is
    a change to what is played and belongs behind its own A/B.
    """
    if not order:
        return None
    lo, hi = select_bounds(sel)
    n = len(getattr(sel, "option", None) or [])
    k = min(max(lo, 1), hi, n, len(order))
    return list(order[:k])


def guessed_world(agent, obs: dict, yi: int, rng=None):
    """The determinized world THIS LINEAGE ships — the same construction as Ruby03Agent._begin_search.

    An earlier version vendored the 152151 lineage's archetype-pool world and called
    `agent._arch_pool`. That method DOES exist on the shipped agent (the old note here saying it
    does not was written against a repo copy that had neither it nor `_begin_search`); this function
    simply does not use it, and reads nothing off the agent but `deck_ids`.
    This build follows the tree it runs on: our side is KNOWN (real decklist truncated to
    deckCount; prize slots filled from the decklist), the opponent's hidden zones — hand, deck,
    face-down prizes AND a face-down setup active — are dealt from our own decklist standing in
    for theirs, and a fresh shuffle per call is what makes consecutive simulations differ. There
    are no placeholder ids left anywhere in the world. It is still NOT a belief model, exactly as
    the agent's own docstring records — nobody may read these worlds as opponent-aware.

    Returns (world, arch_hit); arch_hit is always False in this lineage — there is no archetype
    model here, and saying so is part of the contract. `world` is `None` when the determinization
    is REFUSED because the pool could not cover the hidden zones — see `_refuse`.
    """
    cur = obs["current"]
    # A FRESH DRAW PER CALL. Was `Random(turn * k1 + yi * k2 + 12345)` — a function of the TURN, so
    # every simulation in a move re-derived the SAME world. `world_sampler()` is called once per
    # simulation; seeding it from the position makes the sampling a no-op and collapses PIMC into a
    # single-world tree search. `_WORLD_N` advances per call so consecutive simulations differ,
    # while the turn still enters the seed to keep a run reproducible from its root seed.
    #
    # WHO OWNS THE SEQUENCE (2026-08-11). `_WORLD_N` is a MODULE-GLOBAL counter, so the worlds one
    # search draws depend on how many worlds every EARLIER search drew. Two searches with the same
    # seed, on the same state, therefore did not draw the same worlds, and a run could not be
    # reproduced from its seed alone — the sampler's stream was a property of the process, not of
    # the decision. Passing `rng` hands the sequence to the CALLER, who can seed it per decision;
    # the module counter remains the default so every existing caller is byte-identical.
    #
    # WHAT THIS DOES NOT FIX, said out loud rather than implied: the ENGINE's own dice. Every
    # `search_begin` / `search_step` consumes the engine's process-global stream, the frozen `cg`
    # bindings expose no seed, save or restore, and nothing on the Python side can detach it. So a
    # search that runs 500 simulations leaves the engine's stream in a different place than one
    # that runs none, and that remains true after this change. Reproducibility here is DETERMINIZER
    # reproducibility, not game reproducibility.
    if rng is None:
        global _WORLD_N
        _WORLD_N += 1
        rng = random.Random(int(cur.get("turn") or 0) * 7919 + yi * 7927
                            + _WORLD_N * 7933 + 12345)
    players = cur["players"]
    me, opp = players[yi], players[1 - yi]
    # ── OUR OWN HIDDEN ZONES ───────────────────────────────────────────────────────────────────
    # THREE DEFECTS, all here, all found 2026-08-10. Determinization over hidden information only
    # works if each simulation solves a DIFFERENT plausible world and the values are averaged. Ours
    # solved the same impossible world every time.
    #
    #   1. `my_prize = [deck_ids[0]] * n` dealt ALL SIX of our prizes as the SAME card — whatever
    #      happened to sort first. Six copies of one card is not a legal 60, and prizes are a
    #      quarter of the deck's information.
    #   2. `my_deck = deck_ids[:deckCount]` took the FIRST N of the decklist and ignored everything
    #      already in hand, on board, in discard or prized. So the imagined deck contained cards we
    #      were holding, and omitted cards still in it.
    #   3. The RNG was seeded from the TURN NUMBER, so every simulation within a move drew the
    #      IDENTICAL world. The tree calls `world_sampler()` once per simulation (mcts_tree.run),
    #      exactly as PIMC requires — and got the same answer 255 times. There was no distribution
    #      to average over, which is why 255 simulations were worth about as much as one.
    #
    # We know our own decklist EXACTLY, so our hidden zones need no belief model at all: take the
    # 60, remove everything visible, shuffle, and deal. The seed now varies per call.
    #
    # FOURTH DEFECT, found 2026-08-10 and the reason for `_global_visible_cards`: the accounting
    # only ever walked `cur["players"]`. Two zones of PHYSICAL CARDS do not live on a player —
    # `State.stadium` and `State.looking` — so a Stadium we played was subtracted from nothing,
    # the pool ran one card long, that same copy was dealt back into our imagined deck, and the
    # hidden zones then came up one short. Measured: 257 of 300 worlds exceeded the decklist's copy
    # counts (five copies of a four-copy card).
    my_seen = _visible_own_cards(me) + _global_visible_cards(cur, yi)
    my_pool = [int(c) for c in agent.deck_ids]
    for c in my_seen:
        if c in my_pool:
            my_pool.remove(c)
    rng.shuffle(my_pool)
    n_deck = int(me.get("deckCount") or 0)

    def _take(n):
        """Deal `n` cards off OUR pool, or `None` if the pool cannot cover them.

        THE WITH-REPLACEMENT FALLBACK IS GONE. It used to be
        `my_pool.pop() if my_pool else deck_ids[rng.randrange(len(deck_ids))]` — when the pool ran
        out it drew from the FULL decklist again, so a four-copy card could be dealt a fifth time.
        That is a repair, and a repair hides the very fault it is repairing: downstream nothing can
        tell that the position being valued cannot occur. Exhaustion is a REJECTED
        determinization, never a patched one.
        """
        n = int(n or 0)
        if len(my_pool) < n:
            return None
        return [my_pool.pop() for _ in range(n)]

    # PRIZES ARE SLOT-WISE, and a REVEALED prize keeps its own identity. `Search.h::begin` writes
    # our prediction into `prize.at(i)` for EVERY slot, revealed or not — so dealing a random card
    # into a slot whose card we can already see does not just double-count that copy, it
    # OVERWRITES a known fact with a guess.
    my_prize = _place_known(me.get("prize") or [], _take)
    my_deck = None if my_prize is None else _take(n_deck)
    if my_prize is None or my_deck is None:
        # OUR OWN SIDE. We know the 60 exactly, so this is always a defect — see `_refuse`.
        return _refuse("own")

    # ── THE OPPONENT'S HIDDEN ZONES ────────────────────────────────────────────────────────────
    # MEASURED 2026-08-08, and it is the reason the search never worked. Filling these with
    # `_PLACEHOLDER` (card id 1, Basic {G} Energy — a card that is not even in our deck) hands the
    # imagined opponent a hand and a deck of cards they cannot play. The consequence, measured on
    # live positions:
    #
    #     PLACEHOLDER (shipped)   mover-favourable playouts   96/96 = 100.0%
    #     REAL cards (mirror)     mover-favourable playouts   59/93 =  63.4%
    #
    # A search whose every leaf returns "I win" cannot rank moves: the visit counts carry no
    # information and PUCT collapses onto the prior. That single fact explains every search anomaly
    # this campaign recorded — 14.9% disagreement with our own net, 18 playouts agreeing with 400
    # on 91.8% of positions, and the null ladder A/B where 2.5 s/move (835.8) and 5.0 s/move
    # (831.0) were indistinguishable. Doubling a constant is a constant.
    #
    # The fix deals the opponent REAL CARDS. `opp_pool` is the honest prior over what they hold:
    # ~30-42% of this ladder plays our exact 60-card list (052153: byte-identical, Jaccard 1.0), so
    # our own decklist is the best-supported guess available without a belief model. This is still
    # NOT opponent-aware — it does not condition on anything they have shown — but it is a world
    # they can actually act in, which is the property the search needs.
    #
    # Cards we have already SEEN them play are excluded, so the same copy is never dealt twice.
    seen = _visible_opponent_cards(opp) + _global_visible_cards(cur, 1 - yi)
    pool = [int(c) for c in agent.deck_ids]
    for c in seen:
        if c in pool:
            pool.remove(c)
    rng.shuffle(pool)

    # THEIR FACE-DOWN ACTIVE IS A CARD, AND IT MUST BE PAID FOR OUT OF THE SAME POOL.
    #
    # Plain English: at the start of a game both players put their first Pokemon down face-down, so
    # we cannot see what the opponent led with. The old code answered that by putting a card that
    # DOES NOT EXIST on their board — `_PLACEHOLDER`, card id 1, a Basic {G} Energy — and taking
    # nothing out of their pool. Two separate faults ride on that one line:
    #
    #   * THE ENGINE REFUSES IT. `Search.h::start` walks every id in `enemyActive` and returns
    #     error 2 unless the card is a Pokemon (or one of the two setup-only flags). A Basic Energy
    #     is neither, so EVERY search from a setup position died at `search_begin` — silently, in
    #     the `except` that already guards that call. The lookahead has never run at setup.
    #   * THE WORLD WAS WRONG EVEN IF IT HAD BEEN ACCEPTED. The card they actually led with is
    #     still sitting in their pool, so it could be dealt into their imagined hand or deck as
    #     well, and the phantom energy on the board is a card they can never play.
    #
    # The fix deals the active like every other hidden card: pop it off the same pool, so it can
    # not also be dealt elsewhere, and the rest of their zones are drawn from what is left.
    #
    # WE SAMPLE ONLY FROM BASIC POKEMON, and that is not fussiness — it is the posterior. A
    # face-down setup active is a Basic Pokemon by the rules of the game (`Card.h::canSetup`), so
    # the cards that could be under there are exactly the Basic Pokemon still unaccounted for.
    # It is also what the engine will accept. `Cinderace` (`toActiveOnlySetup`) is the one legal
    # exception in the whole card pool and is not modelled — stated, not hidden.
    #
    # An EMPTY active list is NOT the same thing as a face-down one and must not be paid for:
    # `Search.h::IsActiveNull` is false when the list is empty, the engine asks for nothing, and
    # taking a card out of their pool there would be a straight over-subtraction. The old
    # `(opp.get("active") or [None])[0]` collapsed both cases into the placeholder.
    opp_active = []
    _slots = opp.get("active") or []
    if _slots and not _cid(_slots[0]):
        _basics = [c for c in pool if c in _basic_pokemon_ids()]
        if not _basics:
            # Their pool — our decklist standing in for theirs — holds no card that could be
            # under a face-down active. That is the stand-in being wrong, exactly like any other
            # opponent-pool shortfall, so it REFUSES and is counted; it is never patched up.
            return _refuse("opp")
        _pick = _basics[rng.randrange(len(_basics))]
        pool.remove(_pick)
        opp_active = [_pick]

    def _deal(n):
        """Deal `n` cards off the OPPONENT's pool, or `None` if it cannot cover them.

        Same no-repair rule as `_take`, but a shortfall MEANS SOMETHING DIFFERENT here. This pool
        is our own decklist standing in for theirs, which is a guess. An opponent playing a
        different 60 shows cards that never came out of ours, so the pool can genuinely run short
        with nothing broken. Refusing is still the only honest answer — a world we cannot fill is a
        world we cannot value — but it is counted apart from our own side and raises no defect
        warning.
        """
        n = int(n or 0)
        if len(pool) < n:
            return None
        return [pool.pop() for _ in range(n)]

    opp_hand = _deal(opp.get("handCount") or 0)
    opp_prize = None if opp_hand is None else _place_known(opp.get("prize") or [], _deal)
    opp_deck = None if opp_prize is None else _deal(opp.get("deckCount") or 0)
    if opp_hand is None or opp_prize is None or opp_deck is None:
        return _refuse("opp")
    WORLD_STATS["built"] += 1
    return dict(my_deck=my_deck, my_prize=my_prize, opp_deck=opp_deck, opp_prize=opp_prize,
                opp_hand=opp_hand, opp_active=opp_active), False


#: id -> True for every Basic Pokemon in the card pool; built once, on first use.
_BASIC_IDS = None


def _basic_pokemon_ids() -> frozenset:
    """The card ids that may legally be a FACE-DOWN SETUP ACTIVE — the Basic Pokemon.

    Read from `EN_Card_Data.csv` through the ONE canonical resolver, `free_ability._card_csv_path`
    (census 2026-08-10, #5). This function used to do its own two-place lookup — `GAMBIT_CARD_CSV`
    then `../sdk/` — where the canonical one checks four, including the bundle ROOT and
    `/kaggle_simulations/agent/`. Today's bundle happens to ship the table in `sdk/`, so both
    agreed; the day a build moves it, the short lookup returns the EMPTY set and every
    setup-position world is refused, which silently turns setup search back off. A second lookup
    that is right by coincidence is the defect, so there is now only one.
    `free_ability` lives in `agents/` and imports stdlib only, so this stays bundle-safe — nothing
    here may reach into `tools/` or `training/`.

    An unreadable table returns the EMPTY set, which makes every face-down-active world a counted
    REFUSAL rather than a guess. It warns once, because a missing card table means the search is
    blind at setup and that must not be discovered from a win-rate.
    """
    global _BASIC_IDS
    if _BASIC_IDS is not None:
        return _BASIC_IDS
    from agents.free_ability import _card_csv_path

    path = _card_csv_path() or os.environ.get("GAMBIT_CARD_CSV") or "EN_Card_Data.csv"
    ids = set()
    try:
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                stage = row.get("Stage (Pokémon)/Type (Energy and Trainer)") or ""
                if stage.strip() == "Basic Pokémon":
                    try:
                        ids.add(int(row["Card ID"]))
                    except (KeyError, TypeError, ValueError):
                        continue
    except OSError as e:
        print(f"GAMBIT determinizer: no card table at {path} ({e}) — the opponent's face-down "
              f"setup active cannot be sampled, so every world from a setup position is REFUSED. "
              f"Ship `EN_Card_Data.csv` or set GAMBIT_CARD_CSV.", file=sys.stderr, flush=True)
    _BASIC_IDS = frozenset(ids)
    return _BASIC_IDS


def _place_known(slots, take):
    """Fill a positional zone slot by slot, keeping every card whose identity we can already SEE.

    Used for both prize lists. A face-down prize is `None` and gets a card off the pool; a revealed
    prize is a real `Card` and keeps its own id at its own index. Returns `None` if the pool ran
    out, propagating the refusal.
    """
    out = []
    for s in slots:
        i = _cid(s)
        if i:
            out.append(int(i))
            continue
        got = take(1)
        if got is None:
            return None
        out.append(got[0])
    return out


def _global_visible_cards(cur, owner: int) -> list:
    """Physical cards that are in play but sit on the GLOBAL state, on NEITHER player.

    This is the zone class `guessed_world` never read, because it only ever indexed
    `cur["players"]`. `cg.api.State` has two of them:

      * `stadium` — the Stadium in play (a list of size 0 or 1). It is one card out of somebody's
        60 and it is in play, so it is not in any hidden zone.
      * `looking` — cards an effect is temporarily showing. The engine MOVES a card into
        `AreaType::Looking` (`State.h`), so a looked-at card has already left `deckCount` /
        `handCount` and must be subtracted exactly once, here.

    OWNERSHIP COMES FROM `Card.playerIndex`, which the engine stamps on every card it serialises
    (`ToJson.h::CardJson`). This matters both ways: a Stadium the OPPONENT played came out of
    THEIR 60, and subtracting it from ours would delete a card we still legitimately hold — an
    over-subtraction that shows up as a spurious refusal. When `playerIndex` is absent (only a
    hand-built observation can do that) the card is unattributable and is subtracted from BOTH
    sides; of the two failure modes, a visible refusal is the honest one.

    RESIDUAL, stated rather than hidden: face-down entries are serialised as `None` and carry no
    identity, so they cannot be subtracted. `looking` is emitted as a list of nulls when we may
    know the COUNT but not the cards; that count is not reconstructible from the observation.
    """
    out = []
    for zone in ("stadium", "looking"):
        v = cur.get(zone)
        if v is None:
            continue
        for c in (v if isinstance(v, list) else [v]):
            if c is None:
                continue
            i = _cid(c)
            if not i:
                continue
            pi = c.get("playerIndex") if isinstance(c, dict) else None
            if pi is None or int(pi) == int(owner):
                out.append(int(i))
    return out


#: advances every determinization so consecutive simulations draw DIFFERENT worlds
_WORLD_N = 0


def _visible_own_cards(me) -> list:
    """OUR cards that are not hidden — everything that must not also be dealt into deck or prizes.

    Our hand IS known to us (unlike the opponent's), so it counts as visible here: dealing a card
    into the imagined deck while we are holding it puts the same copy in two places and can exceed
    the legal count for that card.

    `prize` is in the list for the same reason: a prize we have already REVEALED is a known card,
    it keeps its own slot in the determinized world (`_place_known`), and if it were not subtracted
    here that copy would also be available to deal into the deck.
    """
    out = []
    cid = _cid

    for zone in ("hand", "discard", "bench", "active", "prize"):
        for c in (me.get(zone) or []):
            i = cid(c)
            if i:
                out.append(int(i))
            # ATTACHMENTS AND EVOLUTION STAGES ARE CARDS TOO, and they are the ones this missed.
            # A Pokemon in play carries `energyCards`, `tools` and `preEvolution` — every one a
            # physical card out of the same 60. Counting only the Pokemon itself left them
            # UNACCOUNTED, so the sampler dealt them back into the imagined deck and prizes: the
            # same copy in two places at once, and an imagined deck that cannot be the real one.
            # Measured on a turn-6 board: 47 cards "unaccounted" against the engine's 39 deck + 6
            # prizes = 45. A two-card gap at turn 6, and it widens as attachments accumulate.
            if isinstance(c, dict):
                for att in ("energyCards", "tools", "preEvolution"):
                    v = c.get(att)
                    if v is None:
                        continue
                    for x in (v if isinstance(v, list) else [v]):
                        j = cid(x)
                        if j:
                            out.append(int(j))
    return out


def _visible_opponent_cards(opp) -> list:
    """Opponent cards we have already SEEN — so a determinized world never deals the same copy
    twice. Their discard and board are public; their hand, deck and face-down prizes are not.

    THIS PATH WAS NARROWER THAN OUR OWN and had to be brought level. It walked `discard`, `bench`
    and `active` and counted only the POKEMON, while `_visible_own_cards` already knew that a
    Pokemon in play carries `energyCards`, `tools` and `preEvolution` — every one a separate
    physical card out of the same 60. Their attachments were therefore left in the opponent's pool
    and dealt straight back into their imagined hand, deck and prizes.
    """
    out = []
    cid = _cid

    for zone in ("discard", "bench", "active", "prize"):
        for c in (opp.get(zone) or []):
            i = cid(c)
            if i:
                out.append(int(i))
            if isinstance(c, dict):
                for att in ("energyCards", "tools", "preEvolution"):
                    v = c.get(att)
                    if v is None:
                        continue
                    for x in (v if isinstance(v, list) else [v]):
                        j = cid(x)
                        if j:
                            out.append(int(j))
    return out


def make_rng(seed: int):
    return random.Random(seed)
