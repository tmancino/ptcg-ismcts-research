"""Opponent hand-belief posterior — a per-card LOCATION tracker over the opponent's HIDDEN zones.

THE PROBLEM (charlotte-6, 2026-07-19). The determinizer imagines the opponent's hidden cards so our
search can plan against them. Two "where is the card" questions:
  1. WHICH cards could exist (the support) — fixed by the realfield concrete deck (GAMBIT_DECK_PRIOR).
  2. WHERE each unseen card is — hand vs deck vs unrevealed-prize.
Today (2) is a UNIFORM shuffle (`_partition_unseen`), so the imagined HAND — the thing that threatens
us next turn — is noise, and getting (1) right alone was a measured null. This module answers (2): a
count-conserving posterior refined by everything we can observe, sampled into concrete worlds.

THE MODEL. Hidden copies of each card id are distributed over {hand, deck, prize}. We know the exact
zone sizes every turn (handCount / deckCount / unrevealed-prize count are public). The generative story
we invert:
  • PRIZES were dealt at SETUP — a uniform-random 6 from the deck, BEFORE any play. So P(card ∈ prize)
    is role-INDEPENDENT (uniform over unseen copies).
  • HAND accumulates dynamically: hold-cards (Supporters, Stadiums, Tools, ACE SPEC) sit in hand for
    timing; play-fast cards (Basic Energy, Basics) leave it. So the imagined hand is ROLE-weighted.
  • The event LOG (`obs.logs`, "events since our last selection") pins identities: a card we watched
    move DECK→HAND (tutor/search) is KNOWN in hand until a PLAY moves it out. Opponent draws arrive as
    DRAW_REVERSE (id hidden) — they shift counts, not identity.

So: located (visible) cards leave the hidden pool; known-hand pins fill hand slots first; prizes draw
uniformly; the remaining hand slots draw role-weighted; the rest is deck. Counts are ALWAYS exact.

The role weights are a HEURISTIC prior (card-type based) — deliberately a scaffold a learned hand-belief
head can later swap into (the `comp_*` / DeckTracker pattern). Pure-stdlib + card_registry; engine-free
and unit-testable by feeding synthetic logs. Pilot-seat gated by the caller (#582)."""

from __future__ import annotations

import csv
import os
import random
from collections import Counter

# cg.api AreaType ints (DECK=1, HAND=2, DISCARD=3, ...). Mirrored as literals so this module never
# imports the engine (import-time cg load).
_AREA_DECK, _AREA_HAND = 1, 2
_BASIC_FILLER = 1072           # a basic mono-filler id, matching cynthia_agent's determinizer padding

# Hand-AFFINITY prior: P(a copy sits HELD in hand | it is somewhere hidden), by card role. Higher =
# more likely to be found in the hand rather than the deck. Play-fast cards low, hold-for-timing high.
# A prior only — the log pins + counts dominate once evidence arrives; a learned head can replace this.
# Keyed on the FROZEN card-data "Stage/Type" string (sdk/EN_Card_Data.csv) so it needs no DVC artifact.
_ROLE_AFFINITY = {
    "Basic Energy": 0.15,       # attached ASAP
    "Basic Pokémon": 0.30,      # benched the turn drawn, mostly
    "Item": 0.40,               # played the turn drawn, mostly
    "Special Energy": 0.45,     # attached when useful
    "Pokémon Tool": 0.50,       # attached opportunistically, often held
    "Stage 1 Pokémon": 0.50,    # held until the Basic is down + ready to evolve
    "Stage 2 Pokémon": 0.55,    # held even longer up the evolution chain
    "Supporter": 0.60,          # one/turn — held for the right timing
    "Stadium": 0.60,            # held until the board calls for it
}
_ACE_SPEC_AFFINITY = 0.80       # the single copy is hoarded for its moment (overrides type)
_DEFAULT_AFFINITY = 0.40

# Lazy role table (card_id -> affinity) parsed once from the frozen engine card data. Module-level so
# every OppHandBelief instance shares it. Loaded on first role_affinity() call.
_ROLE_TABLE: dict[int, float] | None = None
_CARD_DATA_CANDIDATES = (
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sdk", "EN_Card_Data.csv"),
    "/kaggle_simulations/agent/EN_Card_Data.csv",
)


def _load_role_table() -> dict[int, float]:
    """Parse the frozen sdk/EN_Card_Data.csv → {card_id: hand-affinity}. FAILS LOUD if the card data
    is absent (it is frozen engine data, always shipped — a miss means a packaging error, not a normal
    fallback): a silently-empty table would collapse the whole lever to uniform, unnoticed."""
    global _ROLE_TABLE
    if _ROLE_TABLE is not None:
        return _ROLE_TABLE
    path = next((p for p in _CARD_DATA_CANDIDATES if os.path.isfile(p)), None)
    if path is None:
        raise FileNotFoundError(
            f"hand_belief: card data not found (looked in {_CARD_DATA_CANDIDATES}); role-weighting "
            "cannot load. This is frozen engine data — a miss is a packaging error, not a fallback.")
    table: dict[int, float] = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        tcol = next(c for c in (reader.fieldnames or []) if c.startswith("Stage"))
        for row in reader:
            try:
                cid = int(row["Card ID"])
            except (KeyError, ValueError, TypeError):
                continue
            if "ACE" in (row.get("Rule") or "").upper():
                table[cid] = _ACE_SPEC_AFFINITY
            else:
                table[cid] = _ROLE_AFFINITY.get((row.get(tcol) or "").strip(), _DEFAULT_AFFINITY)
    _ROLE_TABLE = table
    return table


def role_affinity(card_id: int) -> float:
    """Hand-affinity prior in (0,1] for a card id (higher = more likely held in hand). Unknown → default."""
    return _load_role_table().get(int(card_id), _DEFAULT_AFFINITY)


class OppHandBelief:
    """Location posterior over one opponent's hidden zones. Persist ONE per game on the pilot; call
    ``observe(obs)`` on every REAL decision (never during search rollouts), then ``sample_hidden(rng)``
    per determinization. Never raises — a tracking slip degrades to a weaker (still count-exact) sample."""

    def __init__(self, support, opp_index: int):
        self.opp_index = int(opp_index)
        self.located = Counter()       # copies confirmed in VISIBLE zones (out of the hidden pool)
        self.known_hand = Counter()    # copies KNOWN in hand (seen deck->hand, not yet played)
        self.hand_n = 0
        self.deck_n = 0
        self.prize_n = 0               # UNREVEALED prize slots only
        self._last_decision_key = None  # guards once-per-decision log consumption
        self._last_turn = 0            # game-boundary detector (turn goes backwards → new game)
        self.set_support(support)

    def set_support(self, support) -> None:
        """(Re)set the deck-type support multiset. ``support`` may be a mapping (id->copies, e.g. a
        Counter) OR a flat list of card ids (repeats = copies). Iterating a Counter yields KEYS, silently
        dropping multiplicities — so branch on .items(). Called each decision (the verdict, hence the
        concrete deck, sharpens as reveals accumulate)."""
        if hasattr(support, "items"):
            self.support = Counter({int(k): int(v) for k, v in support.items()})
        else:
            self.support = Counter(int(c) for c in support)

    # ---- observation -------------------------------------------------------------------------
    def observe(self, obs, decision_key=None) -> None:
        """Ingest an obs: refresh counts + located snapshot (idempotent — safe every call), and fold
        the event log (opponent card movements to/from hand) into the known-hand pins EXACTLY ONCE per
        decision. ``obs.logs`` is "events since our last selection", so re-consuming it within the same
        decision (this method is called once per determinization iteration) would double-count pins —
        ``decision_key`` (e.g. (turn, turnActionCount)) gates that. Defensive; never raises."""
        try:
            cur = getattr(obs, "current", None)
            if cur is None:
                return
            opp = cur.players[self.opp_index]
            turn = int(getattr(cur, "turn", 0) or 0)
            if turn and turn < self._last_turn:          # turn went backwards → a new game began
                self.known_hand.clear()
                self._last_decision_key = None
            self._last_turn = turn
            self.hand_n = int(getattr(opp, "handCount", 0) or 0)
            self.deck_n = int(getattr(opp, "deckCount", 0) or 0)
            self.prize_n = sum(1 for c in (getattr(opp, "prize", None) or []) if c is None)
            self.located = self._located_snapshot(opp)
            if decision_key is None or decision_key != self._last_decision_key:
                self._last_decision_key = decision_key
                self._consume_log(getattr(cur, "logs", None) or getattr(obs, "logs", None) or [])
            self._reconcile()
        except Exception:  # noqa: BLE001 — tracking must never break selection
            return

    def _located_snapshot(self, opp) -> Counter:
        """Every opponent card VISIBLE in a public zone (discard + board bodies/attached/pre-evo +
        revealed prizes) — these copies are OUT of the hidden {hand,deck,prize} pool."""
        loc: Counter = Counter()
        for c in (getattr(opp, "discard", None) or []):
            cid = getattr(c, "id", None)
            if cid is not None:
                loc[int(cid)] += 1
        for c in (getattr(opp, "prize", None) or []):
            if c is not None and getattr(c, "id", None) is not None:
                loc[int(c.id)] += 1
        for body in list(getattr(opp, "active", None) or []) + list(getattr(opp, "bench", None) or []):
            if body is None:
                continue
            bid = getattr(body, "id", None)
            if bid is not None:
                loc[int(bid)] += 1
            for attr in ("energyCards", "tools", "preEvolution"):
                for c in (getattr(body, attr, None) or []):
                    cid = getattr(c, "id", None)
                    if cid is not None:
                        loc[int(cid)] += 1
        return loc

    def _consume_log(self, logs) -> None:
        """Fold this decision's new events (they are already the delta since our last selection) into
        the known-hand pins. Only the OPPONENT's card movements matter, and only revealed ids:
          • DECK→HAND (search/tutor)  → +1 known in hand (still hidden — the payoff signal)
          • FROM HAND (play/attach/evolve/discard) → −1 known in hand (it left)
        DRAW_REVERSE (opp draw, id hidden) shifts counts only — handled by handCount/deckCount."""
        for lg in logs:
            if getattr(lg, "playerIndex", None) != self.opp_index:
                continue
            cid = getattr(lg, "cardId", None)
            frm = getattr(lg, "fromArea", None)
            to = getattr(lg, "toArea", None)
            if cid is None:
                continue
            cid = int(cid)
            # a MOVE_CARD with an explicit destination is the reliable signal; PLAY/ATTACH/EVOLVE all
            # leave the hand (type carries no area, but "played a card from hand" always empties a slot).
            ltype = int(getattr(lg, "type", -1))
            if to == _AREA_HAND and frm == _AREA_DECK:
                self.known_hand[cid] += 1
            elif frm == _AREA_HAND:
                if self.known_hand[cid] > 0:
                    self.known_hand[cid] -= 1
            elif ltype == 10:  # PLAY = played a card from hand (no area fields on this log type)
                if self.known_hand[cid] > 0:
                    self.known_hand[cid] -= 1

    def _reconcile(self) -> None:
        """Keep the pins physically consistent: a known-hand copy cannot also be located, cannot exceed
        the support's remaining copies, and the hand pins cannot exceed the hand size."""
        for cid in list(self.known_hand):
            avail = self.support.get(cid, 0) - self.located.get(cid, 0)
            self.known_hand[cid] = max(0, min(self.known_hand[cid], avail))
            if self.known_hand[cid] == 0:
                del self.known_hand[cid]
        # cap total pins at the hand size (drop lowest-affinity pins first if somehow over)
        over = sum(self.known_hand.values()) - self.hand_n
        if over > 0:
            for cid in sorted(self.known_hand, key=role_affinity):
                take = min(over, self.known_hand[cid])
                self.known_hand[cid] -= take
                over -= take
                if self.known_hand[cid] == 0:
                    del self.known_hand[cid]
                if over <= 0:
                    break

    # ---- sampling ----------------------------------------------------------------------------
    def sample_hidden(self, rng: random.Random) -> tuple[list[int], list[int], list[int]]:
        """Draw ONE concrete (deck_ids, hand_ids, prize_ids) world, exact zone counts, respecting the
        generative order: known-hand pins → uniform prizes → role-weighted remaining hand → deck. Pads
        deck with a basic filler if the deck-type estimate under-counts the true hidden pool."""
        unseen = self.support - self.located                     # Counter of hidden copies
        pinned = (self.known_hand & unseen)                      # pins that survive reconcile
        hand_ids: list[int] = list(pinned.elements())[: self.hand_n]

        rest = list((unseen - Counter(hand_ids)).elements())
        rng.shuffle(rest)

        # 1. PRIZES — uniform (dealt at setup, role-independent)
        prize_ids = rest[: self.prize_n]
        rest = rest[self.prize_n:]

        # 2. remaining HAND slots — role-weighted draw without replacement
        need_hand = max(0, self.hand_n - len(hand_ids))
        picks = self._weighted_take(rest, need_hand, rng)
        hand_ids += picks
        consumed = _index_set(rest, picks)                       # which rest slots the hand took
        deck_ids = [c for i, c in enumerate(rest) if i not in consumed]

        # 3. EXACT COUNTS — pad each zone to its public size with a basic filler when the deck-type
        # estimate under-counts the true hidden pool (support ≈ 60 usually matches; a partial/ stale
        # estimate degrades to filler here rather than emitting a wrong-sized world). Trim on overflow.
        hand_ids = _fit(hand_ids, self.hand_n)
        prize_ids = _fit(prize_ids, self.prize_n)
        deck_ids = _fit(deck_ids, self.deck_n)
        return deck_ids, hand_ids, prize_ids

    @staticmethod
    def _weighted_take(pool: list[int], k: int, rng: random.Random) -> list[int]:
        """Take k items from pool without replacement, P ∝ role-affinity. Sequential weighted draw
        (pool is ~≤60, so O(k·n) is trivial). Returns fewer than k only if the pool is short."""
        if k <= 0 or not pool:
            return []
        remaining = list(pool)
        out: list[int] = []
        for _ in range(min(k, len(remaining))):
            weights = [role_affinity(c) for c in remaining]
            tot = sum(weights)
            if tot <= 0:
                pick_i = rng.randrange(len(remaining))
            else:
                r = rng.random() * tot
                acc = 0.0
                pick_i = len(remaining) - 1
                for i, w in enumerate(weights):
                    acc += w
                    if r <= acc:
                        pick_i = i
                        break
            out.append(remaining.pop(pick_i))
        return out


def _fit(zone: list[int], n: int) -> list[int]:
    """Force a zone to exactly n cards: pad short with a basic filler, trim overflow."""
    if len(zone) < n:
        return zone + [_BASIC_FILLER] * (n - len(zone))
    return zone[:n]


def _index_set(pool: list, picks: list) -> set:
    """Indices in ``pool`` consumed by ``picks`` (by first-match, honoring duplicate values)."""
    used: set = set()
    want = Counter(picks)
    for i, c in enumerate(pool):
        if want.get(c, 0) > 0:
            used.add(i)
            want[c] -= 1
    return used
