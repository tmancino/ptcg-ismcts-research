"""MCTS — a real search TREE with PUCT, net priors, and reuse between moves.

WHY THIS REPLACES `mcts_playout.py`. That file is honest about what it is in its own docstring —
"root-level UCB1 over the candidate moves" — and that is a flat bandit, not MCTS. It stores
nothing between iterations, shares nothing between candidates, and throws the whole search away
after every move, so each evaluation pays for a full game from the root. Costed out, a search
worth having came to ~30 hours per game. That number is a property of THAT design, not of MCTS.

The tree fixes it in four places, and they compound:

  1. IT REMEMBERS. Statistics live in nodes. Most iterations walk down what we already know and
     only the frontier does expensive work. The flat version paid full price every iteration.
  2. THE PRIOR PRUNES. PUCT weights exploration by the net's own policy, so rollouts are not spent
     re-discovering that a bad move is bad. The flat version spread visits over every candidate
     from a standing start.
  3. THE TREE SURVIVES THE MOVE. `advance()` keeps the subtree under the move we actually played,
     so the next decision starts with the visits it already earned instead of from zero. Over a
     ~100-decision game this is the single largest saving.
  4. THE LEAF NEED NOT BE A WHOLE GAME. `rollout_depth` truncates and hands the position to the
     value function. A full playout is one setting (rollout_depth=0 → play to terminal), not the
     only one.

OPEN-LOOP, DELIBERATELY. The engine's dice come from an unseeded process-global stream, so
replaying the same action sequence does NOT reproduce the same state — a node cannot BE a state
here. Nodes are therefore ACTION SEQUENCES and their statistics average over chance, which is
standard open-loop MCTS for stochastic games. Each iteration re-descends from a fresh
`search_begin`; engine steps cost ~30 us against ~850 us for a net call, so the replay is noise
against the evaluation it feeds.

VALUES ARE ALWAYS FROM `our_seat`. Backup never flips a sign; selection does, via the seat that
moves at the node. Storing the value from whichever seat happens to be moving is how the advisor
came to read v() from the opponent's chair and lose three A/Bs (board c598468d) — this file keeps
one frame of reference and applies the flip in exactly one place.

EDGES ARE NAMED BY WHAT THE MOVE IS, NEVER BY WHERE IT SAT IN THE MENU. `Node.children` used to be
keyed by the integer option index, and the descent admitted a stored child on `0 <= a < n` — that
the index is IN RANGE in the new world, never that it still denotes the same move. Open-loop means
a NEW shuffle every iteration, so index 2 was a different card, target or effect from one
simulation to the next while inheriting the previous move's N, W, Q and P. Measured: with a
three-option menu whose ACTIONS are constant and whose ORDER alternates per world, index 0
collected 108 of 120 visits while denoting "win" in half the worlds and "lose" in the other half.
A child's statistics were a sum over unlike moves, so "most visited" was the argmax of a quantity
with no single referent. Edges are now keyed by an ACTION FINGERPRINT built from the option's own
payload (`_option_fingerprint`), and fingerprint→index is translated separately for every
determinization. WHERE NO STABLE FINGERPRINT CAN BE BUILT THE NODE IS NOT SHARED AT ALL: it stays
a childless leaf, gets a value, and the count lands in `TreeStats.unfingerprintable_menus`. A
smaller trustworthy tree beats a larger meaningless one, and the size of the gap is a number
someone can read.

SET-VALUED DECISIONS ARE SEARCHED, NOT SURRENDERED. A selection with `maxCount > 1` — "discard 2",
"attach to any", and above all the TURN-0 SETUP BENCH — used to be handed straight to the net with
no search at all, on the grounds that "a combination is not a move list we can enumerate". That
exemption covered ~10% of our decisions per game and they CLUSTER AT TURN 0, where the net's
multi-select head scored every bench option below 0.5 and benched ZERO — this codebase's own name
for the `no_active` root cause, and ruby063 lost 21% of its games to bench-out against a 6.2% meta
rate. A set is now decomposed into a SEQUENCE of single selections: one option per ply, the child
carrying the partial tuple, and the engine stepped ONCE when the set is complete. PUCT, the
backup, the value leaf and the seat convention are untouched. A SET IS UNORDERED, so children are
generated in STRICTLY INCREASING FINGERPRINT ORDER: without that, (a,b) and (b,a) are two paths to
the same move and a k-card set is explored k! times. The order is over FINGERPRINTS rather than
indices precisely because indices do not survive re-determinization. Every ply also carries a
DECLINE/STOP edge whenever the set already satisfies `minCount`, which is what makes "choose
nothing" (`minCount == 0`) and "2 of up to 5" reachable at all.

WHAT IT STILL REFUSES:
  • ONE `search_begin` PER ITERATION, and every descent forks from it — never a begin per branch,
    which would hand each branch a different shuffle and make ORDER part of the answer.
  • DRAWS ARE REAL: result==2 backs up 0.0, never dropped.
  • AN UNRESOLVED, UNEVALUATED LEAF IS MISSING DATA — it is not backed up as a tie.
  • NO PICK WITHOUT EVIDENCE: if the root never got a visit, `best()` returns -1 and says so.
"""
from __future__ import annotations

import math
import random
import time

from agents.search_support import select_bounds

#: THE DECLINE / STOP EDGE. At a set-valued decision every ply that already satisfies `minCount`
#: offers "and that is my whole answer" beside the options it could still add. Without it the tree
#: can only ever assemble the LARGEST legal set: an optional menu could never choose nothing, and
#: "up to 5" could never return 2. The empty tuple is used because a real edge key is always a
#: non-empty tuple, so the sentinel cannot collide with a fingerprint.
_STOP = ()

#: ZONES WHOSE `index` IS A POSITION IN A SHUFFLE WE INVENTED, from `cg.api.AreaType`: DECK (1),
#: PRIZE (6) and LOOKING (12). Every determinization re-deals them, so an index into one of them
#: denotes nothing from one simulation to the next and must never enter a fingerprint. The literal
#: ids are inlined rather than imported so this module stays free of engine imports — the values
#: are frozen with the engine (`sdk/cg/` is FROZEN, verified by `scripts/verify_engine.py`).
_SHUFFLED_AREAS = frozenset((1, 6, 12))

#: The `cg.api.Option` fields that NAME the move rather than locate it. `index` is handled
#: separately (see `_option_fingerprint`) and `serial` is DELIBERATELY EXCLUDED: it identifies a
#: physical card instance, and the engine mints fresh instances for every imagined zone, so
#: including it would make each world's fingerprints disjoint from every other world's — a tree
#: that shares nothing, which is failure dressed as caution.
_OPTION_FIELDS = ("number", "area", "playerIndex", "toolIndex", "energyIndex", "count",
                  "inPlayArea", "inPlayIndex", "attackId", "cardId", "specialConditionType")


def _as_int(v):
    """An enum/int field as an int, with -1 standing for absent. Raises on anything else."""
    return -1 if v is None else int(v)


def _menu_key(sel):
    """WHICH DECISION this is — select type, context, and the card whose effect asked the question.

    It prefixes every edge key at a node so the same option payload appearing under two different
    menus is never merged. Open-loop descent reaches the same node through worlds that have
    genuinely diverged, and "discard a card to pay for Rare Candy" is not the same move as "discard
    a card to Professor's Research" merely because the card is the same.
    """
    try:
        card = getattr(sel, "contextCard", None)
        eff = getattr(sel, "effect", None)
        return (_as_int(getattr(sel, "type", None)),
                _as_int(getattr(sel, "context", None)),
                _as_int(getattr(card, "id", None) if card is not None else None),
                _as_int(getattr(eff, "id", None) if eff is not None else None),
                # THE WINDOW IS PART OF THE QUESTION. "Discard one" and "discard up to three" are
                # different decisions even when the menu and the effect are identical, and a set
                # assembly built under one window must never inherit the other's statistics.
                select_bounds(sel))
    except Exception:                                         # noqa: BLE001
        return None


def _revealed_card_id(sel, idx):
    """The id of the card at `idx` of the menu's REVEALED list (`SelectData.deck`), or None.

    MEASURED ON A REAL GAME, and it is why this function exists. When an effect offers cards out of
    the deck the engine does NOT put a `cardId` on the option at all — a real turn-1 menu reads
    ``{'type': 3, 'area': 1, 'index': 7, 'playerIndex': 0}``. The card identity lives in
    `SelectData.deck`, the revealed list the option's index points into. Without this lookup every
    deck menu was correctly but uselessly judged unnameable, and one real game refused 16 of 65
    searched decisions on that account alone.
    """
    try:
        deck = getattr(sel, "deck", None)
        if not deck or idx is None:
            return None
        i = int(idx)
        if not (0 <= i < len(deck)):
            return None
        cid = getattr(deck[i], "id", None)
        return int(cid) if cid else None
    except Exception:                                         # noqa: BLE001
        return None


def _option_fingerprint(opt, sel=None):
    """A world-independent name for ONE option, or None when no honest one can be built.

    Returning None is not an inconvenience to be papered over — it is the fail-closed signal that
    this menu's edges cannot be shared between determinizations, and the caller must then refuse to
    build a shared subtree rather than fall back on a positional key.

    WHAT GETS A FINGERPRINT:
      • Any `cg.api.Option`: its type plus the payload fields that say what the move DOES
        (`_OPTION_FIELDS`), plus `index` ONLY when the index points into a zone whose order is real
        and public rather than one this determinization invented.
      • An option into a SHUFFLED zone whose card is named — either on the option (`cardId`) or in
        the menu's revealed list (`SelectData.deck`, which is where the engine actually puts it).
        The index is dropped; the card id carries the identity.
      • A plain scalar option (int/str) — its own value is its identity. The engine never emits
        these, but a menu whose options ARE their payload is honestly fingerprinted by that payload.

    WHAT DOES NOT, and is therefore never shared:
      • An option in a shuffled zone (deck / prize / looking) whose card is named NOWHERE — not on
        the option and not in the revealed list. The index is meaningless across worlds, so there
        is no move to point at. Counted in `TreeStats.unfingerprintable_menus`.
      • Any option shape this function does not recognise.
    """
    t = getattr(opt, "type", None)
    if t is None:
        if isinstance(opt, (int, str)) and not isinstance(opt, bool):
            return ("v", opt)
        return None
    try:
        fp = [int(t)] + [_as_int(getattr(opt, f, None)) for f in _OPTION_FIELDS]
        area = getattr(opt, "area", None)
        if area is not None and int(area) in _SHUFFLED_AREAS:
            # The index is a slot in a shuffle we invented, so the CARD has to carry the identity —
            # from the option if it names one, otherwise from the menu's revealed list.
            if not getattr(opt, "cardId", None):
                rid = _revealed_card_id(sel, getattr(opt, "index", None))
                if rid is None:
                    return None                               # FAIL CLOSED
                fp.append(rid)
        else:
            fp.append(_as_int(getattr(opt, "index", None)))
        return tuple(fp)
    except Exception:                                         # noqa: BLE001
        return None


def _blind_payload(opt, sel):
    """The non-index payload of an option that is FACE-DOWN in a shuffled zone, or None.

    "Face-down" here means precisely: the option points into a zone we re-deal every world (deck,
    prize, looking), and the card is named nowhere — not on the option, not in the menu's revealed
    list. Everything EXCEPT the index is returned, because the index is the only part that is a
    fiction of this determinization.
    """
    area = getattr(opt, "area", None)
    if area is None or int(area) not in _SHUFFLED_AREAS:
        return None
    if getattr(opt, "cardId", None):
        return None
    if _revealed_card_id(sel, getattr(opt, "index", None)) is not None:
        return None
    t = getattr(opt, "type", None)
    if t is None:
        return None
    return tuple([int(t)] + [_as_int(getattr(opt, f, None)) for f in _OPTION_FIELDS])


def _blind_uniform_keys(sel, opts):
    """Edge keys for a menu where EVERY option is face-down AND interchangeable, else None.

    PLAIN ENGLISH, and it is the whole justification. "Choose one of your six face-down prizes" is
    a menu in which the options are not merely unnamed — they are THE SAME MOVE. There is nothing to
    tell apart, so there is nothing to search: the honest answer is "any of them", and it is
    available in every world. The tree used to refuse the whole menu (correctly, under the general
    rule that an unnamed shuffled-zone option has no world-independent name) and hand the decision
    back to the declared policy. That cost roughly three decisions a game for no information gained.

    Refusing is still right when the options DIFFER in anything but their slot — then the menu really
    does contain moves we cannot tell apart, and merging them would sum unlike terms, which is the
    defect this file exists to end. So uniformity is checked, not assumed.

    ONE merged edge when the menu takes at most one option — the answer is a single move and there
    is nothing to branch over. When it takes more, the options are named by ORDINAL ("the j-th blind
    option"), which is stable across worlds for the same reason the merge is: every world offers the
    same interchangeable slots, so slot j denotes the same move in all of them, and the set
    decomposition can assemble the window it needs.
    """
    if not opts:
        return None
    first = _blind_payload(opts[0], sel)
    if first is None:
        return None
    for o in opts[1:]:
        if _blind_payload(o, sel) != first:
            return None
    _lo, hi = select_bounds(sel)
    if hi <= 1:
        return [("blind", first)] * len(opts)
    return [("blind", first, j) for j in range(len(opts))]


def edge_keys(sel):
    """(one edge key per option, whether EVERY option got one).

    The key is `(menu, fingerprint)`. `None` marks an option with no honest name; the flag is what
    the expansion tests, because one unnameable option poisons the whole menu — the tree could not
    tell which child it was descending into.

    THE ONE EXCEPTION is a menu whose options are ALL face-down and identical apart from their slot
    — see `_blind_uniform_keys`. Those have no name each, but they are the same move, and "any of
    them" is a real answer rather than a refusal.
    """
    mk = _menu_key(sel)
    opts = list(getattr(sel, "option", None) or [])
    if mk is None:
        return [None] * len(opts), False
    blind = _blind_uniform_keys(sel, opts)
    if blind is not None:
        return [(mk, b) for b in blind], True
    out, ok = [], True
    for o in opts:
        f = _option_fingerprint(o, sel)
        if f is None:
            ok = False
            out.append(None)
        else:
            out.append((mk, f))
    return out, ok


def key_index(keys):
    """key -> the FIRST option index that carries it, for this world's menu.

    First occurrence wins on purpose: two options with the same fingerprint have byte-identical
    payloads and differ only in a position we already judged meaningless, so they are the same move
    and either index plays it.
    """
    m = {}
    for i, k in enumerate(keys):
        if k is not None and k not in m:
            m[k] = i
    return m


def _rank(key):
    """A total, world-independent order over edge keys — the canonical order a set is built in.

    `repr` rather than the tuple itself because a menu may legitimately mix key shapes and Python
    refuses to order an int against a str. Any deterministic total order collapses permutations
    onto one representative, which is the only property the set decomposition needs.
    """
    return repr(key)


class Node:
    """One action sequence. `P` is the net's prior for reaching it from its parent."""

    __slots__ = ("N", "W", "P", "seat", "children", "expanded", "terminal_z", "prior_n",
                 "contrast", "pick", "is_set")

    def __init__(self, prior: float = 0.0, seat: int = 0, pick=None) -> None:
        self.N = 0
        self.W = 0.0            # summed value, ALWAYS from our_seat's point of view
        self.P = prior
        self.seat = seat        # which seat moves HERE — used only to flip selection
        self.children: dict = {}
        self.expanded = False
        self.terminal_z = None  # set once a terminal is seen through this node
        self.prior_n = 0        # determinizations this node's priors are averaged over
        #: PARTIAL SET, in the middle of being assembled — a tuple of the edge keys chosen so far.
        #: `None` means the node stands at a REAL POSITION: the engine has been stepped to get
        #: here. A node with a tuple is pure bookkeeping — one more element has been chosen and
        #: nothing has happened in the game yet — so it SHARES ITS PARENT'S OBSERVATION and must
        #: never be handed to the leaf: evaluating it would value a position in which our partial
        #: pick has not happened, and rolling it out would let the pilot choose its own set.
        self.pick = pick
        #: True when THIS node's children were generated by the set decomposition, so `best()` and
        #: `advance()` know to read a chain of edges as one set-valued move rather than as a move
        #: each. It describes the children, not the node.
        self.is_set = False
        #: SIBLING-CONTRAST score for the state this node was first evaluated at, in our_seat's
        #: frame. None until the node is expanded, and None forever when the feature is off.
        self.contrast = None

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N else 0.0


class TreeStats:
    """What the search did. A search that silently did nothing must not look like one that worked."""

    __slots__ = ("attempts", "iterations", "worlds", "begin_failed", "expansions", "evals_value",
                 "evals_terminal", "evals_none", "rollout_steps", "elapsed_s", "reused_N",
                 "visits", "max_depth", "step_failed", "step_failed_why", "open_loop_miss",
                 "unsearchable", "deadline_aborts", "prior_samples_taken",
                 # THE EVALUATOR THREW. `_expand` catches every exception out of `evaluate` and
                 # returns None, which is correct — one bad net call must not kill a search — but
                 # it was UNCOUNTED, so an evaluator that failed on every node was indistinguishable
                 # from a descent that kept reaching dead ends: both land in `evals_none`. A search
                 # whose net never answered must not read like one that searched.
                 "evals_failed",
                 # ── AUTOPSY (2026-08-10). Three numbers that would have exposed, in one run,
                 # a defect that took six hours of theories to find. A search can report a
                 # healthy `worlds` and `iterations` while being structurally incapable of
                 # ranking anything; these say WHETHER IT COULD HAVE.
                 "distinct_worlds", "_world_sigs",
                 "leaf_v_sum", "leaf_v_n", "leaf_v_pinned",
                 # ── ROOT AUTOPSY. Whether the search had any ROOM to work, and whether it
                 # used it. A peaked prior prunes the alternatives before simulation one, so a
                 # search can run 1,900 sims, agree with the net, and be decorative.
                 "root_priors", "prior_top", "n_children_visited", "changed_move",
                 # ── WHICH CHILD WON, AND ON WHAT EVIDENCE. `visits` and `root_priors` already
                 # carry the whole root, but nothing named the ANSWER or the mean Q behind it, so
                 # a ladder replay could see that a move was played and never see whether the
                 # search had one visit of evidence for it or six hundred. That gap is what made
                 # the ruby072b stall autopsy a six-hour reconstruction: the played move was in
                 # the record, the reason it won was not. Cheap — three scalars, read off the
                 # root once, no per-child dump.
                 "best_index", "best_n", "best_q",
                 # ── THE FAIL-CLOSED GAP. Every menu the tree REFUSED to share because no honest
                 # action fingerprint could be built for it, and how many options were unnameable.
                 # A refusal is correct — a positional key would be a lie — but the size of the
                 # refusal is how much of the game the tree cannot learn anything about, and that
                 # has to be a number someone can read rather than an unmeasured silence.
                 "unfingerprintable_menus", "unfingerprintable_options",
                 # ── SET DECISIONS. `set_menus` counts expansions of a multi-count menu (the
                 # turn-0 setup bench and its kind); `set_refusals` counts the times the tree had
                 # assembled a set it could not translate into THIS world's menu and declined to
                 # play a different move instead.
                 "set_menus", "set_refusals",
                 # ── OUR-TURN-BOUNDARY EVALUATION (GAMBIT_EVAL_BOUNDARY). Where a backed-up
                 # value was actually MEASURED. `graded_cross` is the quantity the whole
                 # seat-frame campaign has been about: a value read at a position where the
                 # OPPONENT moves. Under boundary mode it must be 0, and a counter is the only
                 # thing that can prove that rather than assert it.
                 "graded_our", "graded_cross", "graded_terminal",
                 "boundary_extended", "boundary_steps", "boundary_aborts")

    def __init__(self) -> None:
        # ATTEMPTS is every pass of the loop; ITERATIONS is only the passes that ended in a
        # BACKUP. Conflating them lets an all-failure search report a healthy iteration count and
        # return a uniform policy — the caller cannot tell a working search from a broken one.
        self.attempts = self.iterations = self.worlds = self.begin_failed = self.expansions = 0
        # DISTINCT worlds, not just worlds built. PIMC averages over DIFFERENT plausible worlds;
        # if the sampler is seeded from the position it returns the same one every simulation and
        # 255 iterations are worth one. `worlds` counted 255 and looked perfectly healthy.
        self.distinct_worlds = 0
        self._world_sigs = set()
        # LEAF VALUE SPREAD. A leaf that answers the same thing everywhere gives PUCT a tie at
        # every comparison, so the search collapses onto the prior — measured once by hand as
        # "96/96 = 100.0% mover-favourable playouts" and never logged again.
        self.leaf_v_sum = 0.0
        self.leaf_v_n = 0
        self.leaf_v_pinned = 0
        # Measured 2026-08-10: at two of four sampled positions the top prior was 0.884 and
        # 0.962, with the rest at 0.002-0.017. PUCT explored the alternatives (3-26 visits),
        # found lower Q and correctly stopped. That is not a broken search — it is a search with
        # nothing to decide. None of it was visible without printing the priors by hand.
        self.root_priors: dict = {}
        self.prior_top = 0.0
        self.n_children_visited = 0
        self.changed_move = None
        # None until `run` reads the root out. `best_index` is in the CALLER's vocabulary (an
        # option index, a list for a set, or -1 for a refusal) so a log line and a replay speak
        # the same numbers.
        self.best_index = None
        self.best_n = 0
        self.best_q = None
        self.evals_value = self.evals_terminal = self.evals_none = 0
        self.evals_failed = 0
        self.rollout_steps = self.reused_N = self.max_depth = self.step_failed = 0
        self.open_loop_miss = self.deadline_aborts = self.prior_samples_taken = 0
        self.unfingerprintable_menus = self.unfingerprintable_options = 0
        self.set_menus = self.set_refusals = 0
        self.graded_our = self.graded_cross = self.graded_terminal = 0
        self.boundary_extended = self.boundary_steps = self.boundary_aborts = 0
        self.unsearchable = False
        self.step_failed_why = []
        self.elapsed_s = 0.0
        self.visits: dict = {}

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__ if not k.startswith("_")}

    def health(self) -> str:
        """One line saying whether this search COULD have ranked anything.

        Written 2026-08-10 after six hours of theories about why search lost 16-104 to NO SEARCH.
        The answer was visible in two numbers nobody recorded: the sampler returned the SAME world
        every simulation (seeded from the turn), and a pinned leaf answers the same value
        everywhere. Either one makes a search structurally incapable of ranking moves — while
        `iterations`, `worlds` and `evals_value` all look perfectly healthy.

        A search that silently did nothing must not look like one that worked.
        """
        bad = []
        if self.worlds >= 8 and self.distinct_worlds <= 1:
            bad.append(f"SAMPLER DEAD: {self.worlds} worlds built but {self.distinct_worlds} "
                       f"distinct — every simulation solved the SAME world, so there was no "
                       f"distribution to average over and N simulations are worth one")
        if self.leaf_v_n >= 32:
            pin = self.leaf_v_pinned / self.leaf_v_n
            mean = self.leaf_v_sum / self.leaf_v_n
            if pin > 0.90:
                bad.append(f"LEAF PINNED: {pin:.0%} of {self.leaf_v_n} leaf values are |v|>0.99 "
                           f"(mean {mean:+.3f}) — every sibling comparison is a tie, so PUCT falls "
                           f"back on the prior and the search cannot change the move")
        if self.evals_failed and self.evals_failed >= max(8, self.expansions):
            bad.append(f"EVALUATOR FAILING: {self.evals_failed} expansions threw against "
                       f"{self.expansions} that succeeded — the net is not answering, so the tree "
                       f"has no priors and no values and cannot rank anything")
        if self.boundary_extended and self.boundary_aborts > self.boundary_extended:
            bad.append(f"BOUNDARY EXTENSION FAILING: {self.boundary_aborts} aborts against "
                       f"{self.boundary_extended} completed walks — most simulations that reached "
                       f"an opponent leaf learned NOTHING, so the search is starving itself")
        if self.attempts >= 8 and self.begin_failed / max(self.attempts, 1) > 0.5:
            bad.append(f"WORLD BUILDER FAILING: {self.begin_failed}/{self.attempts} search_begin "
                       f"calls refused — most simulations never started")
        # NOT "unsound" — a saturated prior is a correct search with nothing to decide. Reported
        # separately so it is never mistaken for a defect, and never ignored either: if this fires
        # on most decisions, the search budget is being spent to confirm the net.
        note = ""
        if self.prior_top >= 0.90 and self.iterations >= 64:
            note = (f"  [PRIOR SATURATED: top prior {self.prior_top:.3f}, "
                    f"{self.n_children_visited}/{len(self.root_priors)} children ever visited — "
                    f"the alternatives are pruned before simulation one, so search can only "
                    f"confirm the net here]")
        # THE FAIL-CLOSED GAP, always said out loud. Refusing to share a node the tree cannot name
        # is correct, but a search that refuses most of its menus is a search that learns almost
        # nothing, and that must not read as "search OK".
        if self.unfingerprintable_menus:
            note += (f"  [UNNAMEABLE MENUS: {self.unfingerprintable_menus} expansions refused a "
                     f"shared subtree ({self.unfingerprintable_options} options had no stable "
                     f"action fingerprint) — those nodes were evaluated but never branched]")
        if bad:
            return "SEARCH UNSOUND — " + " | ".join(bad) + note
        pin = (self.leaf_v_pinned / self.leaf_v_n) if self.leaf_v_n else 0.0
        return (f"search OK: {self.iterations} sims, {self.distinct_worlds} distinct worlds, "
                f"leaf |v|>0.99 {pin:.0%}, top prior {self.prior_top:.3f}, "
                f"children visited {self.n_children_visited}/{len(self.root_priors)}, "
                f"move {'CHANGED' if self.changed_move else 'unchanged'}" + note)


class _StepFailed(Exception):
    """The engine refused a step. ONE ITERATION dies, never the run.

    Measured 2026-08-06: a world that `search_begin` ACCEPTS can still yield a state the engine
    will not step, returning an undocumented error code that `api.search_step` re-raises as a bare
    RuntimeError. It happens at the opening setup decision, where a guessed world is least
    constrained. The flat search never saw this because its turn-completion helper bailed out
    silently first; a tree walks states the flat version never reached.
    """


def puct(child: Node, parent_N: int, c_puct: float, flip: bool,
         c_contrast: float = 0.0) -> float:
    """PUCT: exploit the mean, explore in proportion to the prior, decay with visits.

    `flip` negates Q when the OPPONENT moves at the parent — they choose what is worst for us.
    Q is stored from our seat; this is the ONLY place the frame of reference changes.

    `c_contrast` adds the SIBLING-CONTRAST term (default 0.0 = the feature is absent, and the
    expression is then byte-for-byte the old one). The contrast head answers a question no other
    term here answers: among the children of THIS node, which line is better? Q cannot do it early
    — it is an average over few visits and is exactly what the tie-breaker exists to stand in for
    — and P is the policy prior, which ranks moves by how OFTEN they are played, not by how they
    turn out. The term DECAYS as 1/(1+N) like the prior: it is a tie-breaker for the visits before
    Q means anything, and it must not still be steering a node with a real sample behind it.

    IT IS NEGATED WITH THE SAME `flip` AS Q, and for the same reason: the head was trained on
    labels in our_seat's frame, so at a node where the opponent moves, a line that is good for us
    is one they will avoid. Getting this backwards is the exact defect that cost this lineage
    ruby.0.5.2 (half of every value read filed under the wrong seat).
    """
    q = -child.Q if flip else child.Q
    u = c_puct * child.P * math.sqrt(max(1, parent_N)) / (1 + child.N)
    if c_contrast and child.contrast is not None:
        cs = -child.contrast if flip else child.contrast
        u += c_contrast * cs / (1 + child.N)
    return q + u


class MCTS:
    """A search tree that persists across decisions.

    `evaluate(obs) -> (priors, value)` is ONE net call returning both heads — the net already
    emits (v, p) from a single forward, so expansion and evaluation must never cost two.
    `pilot(obs) -> pick` drives the truncated rollout; pass our own policy, never a weaker bot.
    """

    def __init__(self, api, fit_pick, evaluate, pilot=None, *, our_seat: int,
                 c_puct: float = 1.4, rollout_depth: int = 0, step_cap: int = 3000,
                 seed: int = 0, prior_samples: int = 8, leaf_mode: str = "terminal",
                 c_contrast: float = 0.0, search_sets: bool = False,
                 eval_boundary: bool = False, boundary_cap: int = 24) -> None:
        self.api = api
        # EVERY search_step MINTS A NEW STATE ID, and the engine's registry is small and fixed —
        # it aborts the whole PROCESS with `buffer full. capacity:7` when exhausted, and reports
        # an undocumented error code on the way there. The flat version only ever held one id at a
        # time so it never noticed; a tree walks down many per iteration. Track them all, release
        # them all.
        self._sids: list = []
        self._keep: set = set()          # the iteration's root: released once, at the end
        self.fit_pick = fit_pick
        self.evaluate = evaluate
        self.pilot = pilot
        self.our_seat = int(our_seat)
        self.c_puct = float(c_puct)
        #: 0.0 = OFF, and off is the default everywhere. The tie-breaker only fires when an
        #: `evaluate` also RETURNS a contrast score, so a weight set against an evaluator that
        #: does not produce one is inert rather than silently wrong — but it is also then a lie
        #: in the config, which `contrast_seen` exists to expose.
        self.c_contrast = float(c_contrast)
        self.contrast_seen = 0
        self.rollout_depth = int(rollout_depth)   # 0 = play to a real terminal
        # LEAF MODE — how a newly expanded node gets its value.
        #   "terminal" : play the position out with the pilot to a real win/loss (classic UCT, and
        #                what this line has shipped). Truthful, and ~50-200 pilot calls per
        #                simulation.
        #   "value"    : back up the value the expansion ALREADY computed and play nothing
        #                (AlphaZero). One forward per simulation.
        # Default stays "terminal" so this is opt-in: the shipped agent does not change until the
        # value head has been shown to be worth trusting at a leaf, which is the precondition Jang
        # names ("MCTS will fall apart if you don't have a grounding function for the value").
        self.leaf_mode = str(leaf_mode)
        #: SET SEARCH — DEFAULT OFF, and the default is a compatibility boundary, not timidity.
        #: When it is ON, `best()` answers a set-valued decision with a LIST of option indices
        #: (possibly the empty list, the legal "choose nothing"), because that is the shape of the
        #: answer. The shipped entrypoint does `pick = [best]` after testing `best >= 0`, which
        #: raises TypeError on a list — and it ALREADY routes `minCount == 0` menus here, because
        #: its own gate reads them through the same `or 1` that this branch exists to fix. So
        #: turning this on without the caller's one-line change is a forfeited game, measured: a
        #: real game died on turn 1 at an 11-option `min=0 max=1` deck menu.
        #:
        #: OFF IS EXACTLY TODAY'S BEHAVIOUR, deliberately, so this lands inert:
        #:   • a menu that can take at most one option is keyed per option and answered with an
        #:     INT, decline edge absent — byte-identical to the shipped tree;
        #:   • a menu that can take more gets NO children and `best()` reports -1, so the caller
        #:     uses its declared policy — also byte-identical.
        #: The capability is real and tested; it becomes reachable when the reconciled entrypoint
        #: passes `search_sets=True` and handles the list answer.
        self.search_sets = bool(search_sets)
        #: OUR-TURN-BOUNDARY EVALUATION — DEFAULT OFF, and it changes what the search believes.
        #:
        #: PLAIN ENGLISH. Half the positions a simulation stops at are ones where the OPPONENT is
        #: about to move. Grading there asks the net "how good is this?" about a board seen from
        #: the wrong chair — and this lineage has spent a whole campaign on the consequences (the
        #: seat-frame chimera, the cold-leaf regression, actor-warm). Boundary mode stops grading
        #: those positions at all: when a simulation would stop on the opponent's turn it plays
        #: their reply forward with the pilot until the board comes back to US, and grades THERE.
        #:
        #: WHAT IT DELETES, and this is the point: cross-seat LEAF GRADING ceases to exist. The
        #: only cross-seat use of the net left is choosing their reply during the walk, which is a
        #: ranking job the policy head does natively and which never enters a backed-up value.
        #: Whether the leaf adapter is a chimera, cold, or actor-warm stops mattering AT LEAVES.
        #:
        #: WHAT IT DOES NOT CHANGE: the backup. The value still flows up exactly the path the
        #: descent took; it is simply MEASURED at a deeper node in OUR frame. No node is added to
        #: the path, no extra visit is credited, and the seat convention is untouched.
        self.eval_boundary = bool(eval_boundary)
        #: How far the walk may go looking for our turn. A bound, not a tuning knob: an opponent
        #: turn is a handful of plies, and a walk that has not come back by here has almost
        #: certainly wandered into a state the pilot cannot resolve. Exceeding it is an ABORT
        #: (missing data), never a silent fall back to the cross-seat value.
        self.boundary_cap = int(boundary_cap)
        self.step_cap = int(step_cap)
        self.rng = random.Random(seed)
        # ROOT PRIORS ARE AVERAGED OVER THIS MANY DETERMINIZATIONS, not taken from the first one.
        # A node used to accept its priors once and keep them, so whichever world happened to be
        # sampled first steered PUCT for every later iteration — one unlucky deal biased the whole
        # search. Only the ROOT accumulates: its priors direct all the exploration, and re-probing
        # interior nodes would cost a net call per descent step for a fraction of the influence.
        self.prior_samples = int(prior_samples)
        # TWO DEADLINES, and conflating them cost real label quality (measured 2026-08-06).
        #   _deadline      — stop STARTING new iterations.
        #   _hard_deadline — abandon an iteration ALREADY IN FLIGHT.
        # A first attempt used one deadline for both. With a terminal leaf a playout is a whole
        # game, so most playouts were guillotined part-way and returned NOTHING: iterations per
        # label collapsed from ~81 to 16, and terminal leaves to 4. Work in flight is nearly paid
        # for — throwing it away is worse than a small overshoot. The hard stop exists only to
        # bound a pathological playout, so it sits a full budget later.
        self._deadline = None
        self._hard_deadline = None
        self.root = Node(seat=self.our_seat)
        #: THE REAL MENU'S EDGE KEYS, in the real menu's order — set by `run` from the observation
        #: the CALLER handed us, never from a determinized one. Edges inside the tree are named by
        #: fingerprint, and the caller speaks option indices, so this list is the only place the
        #: two vocabularies meet. Empty until `run` has been called: `best()` then has nothing to
        #: translate into and correctly refuses.
        self._root_keys: list = []

    # ---- the tree ----------------------------------------------------------------------------

    def _root_index(self, key):
        """Edge key -> its index in the REAL root menu, or None when it names no option there."""
        for i, k in enumerate(self._root_keys):
            if k is not None and k == key:
                return i
        return None

    def _display_key(self, key):
        """A stats key a human can read: the real option index when there is one, else the edge."""
        if key == _STOP:
            return "decline"
        i = self._root_index(key)
        return i if i is not None else key

    def advance(self, action: int, value_decay: float = 1.0) -> int:
        """Keep the subtree under the move we actually played. Returns the visits inherited.

        WHY `value_decay` EXISTS — measured 2026-08-06, matched seeds, 24 games:
            truncated leaf + full reuse   16.7%
            terminal leaf + full reuse    45.8%
            truncated leaf + NO reuse     45.8%
        Reuse alone is not the fault and truncation alone is not the fault; the COMBINATION is. A
        terminal leaf carries what actually happened, so a stale visit is still true. A truncated
        leaf carries the value head's ESTIMATE, and carrying estimates forward lets their errors
        compound instead of average — PUCT then trusts ~146 inherited guesses over a handful of
        fresh ones and plays confidently from contaminated statistics.

        The structure is still worth keeping: children, their PRIORS, and the expansion flag cost
        a net call each to rebuild, and a prior is the net's opinion of a move rather than an
        accumulated estimate, so it does not rot the same way. So `value_decay` scales the carried
        COUNTS AND VALUES while retaining the shape:
            1.0 = keep everything (correct when the leaf is a real terminal)
            0.0 = keep the tree and its priors, forget every value (correct for an estimate leaf)
        Deleting reuse outright would throw the priors away too, which is why this is the fix and
        `--no-reuse` is only the stopgap that found it.

        `action` IS WHAT `best()` RETURNED, in the caller's vocabulary: an option index for a
        single selection, or a list of option indices for a set. Both are translated through the
        real root menu into edge keys, because that is the only vocabulary the tree stores. A set
        is walked in canonical fingerprint order and finished on the DECLINE edge, which is how it
        was assembled. Anything the walk cannot follow drops to a fresh root — the existing
        behaviour for an unknown move, and the fail-closed answer here.
        """
        steps = list(action) if isinstance(action, (list, tuple)) else [action]
        keys = []
        for a in steps:
            k = self._root_keys[a] if isinstance(a, int) and 0 <= a < len(self._root_keys) else None
            if k is None:
                self.root = Node(seat=self.our_seat)
                return 0
            keys.append(k)
        if self.root.is_set:
            keys.sort(key=_rank)
        child = self.root
        for k in keys:
            child = child.children.get(k) if child.children else None
            if child is None:
                self.root = Node(seat=self.our_seat)
                return 0
        if self.root.is_set and (child is self.root or child.pick is not None):
            child = child.children.get(_STOP) if child.children else None
        if child is None or child is self.root:
            self.root = Node(seat=self.our_seat)
            return 0
        self.root = child
        if value_decay < 1.0:
            stack = [self.root]
            while stack:                       # iterative: a deep tree must not blow the stack
                nd = stack.pop()
                nd.N = int(nd.N * value_decay)
                nd.W *= value_decay
                stack.extend(nd.children.values())
        return self.root.N

    def _completed_sets(self):
        """Every COMPLETED set in the tree, as (chain, node). The readout a set root must use.

        THE DEFECT THIS FIXES, and it is structural rather than a slip. A set is assembled as a
        chain, and to stop {a,b} and {b,a} being two lines, each new edge must come after the last
        in the canonical `_rank` order. That is correct for DEDUPLICATION and catastrophic as a
        READOUT, because the first element of a set is always its lowest-ranked member — so how
        many sets an option can start is decided by where its fingerprint's `repr()` happens to
        sort:

            choose 2 of 5 -> the option ranked 0 can start 4 sets, ranked 3 can start 1,
                             and THE LAST OPTION CAN NEVER BE A FIRST ELEMENT AT ALL.
            choose 3 of 6 -> 10, 6, 3, 1, 0, 0 — TWO options can never be chosen first.

        The root's children ARE first elements, so reading the argmax off root visits tilts the
        move by alphabetical accident and structurally excludes the last option from ever winning.
        `_rank`'s own docstring claims "any deterministic total order ... is the only property the
        set decomposition needs" — true for enumerating, false for a visit-count decision.

        Visits are still accumulated down the chain by PUCT, which is fine: the bias is in the
        MARGINAL, not in the exploration. So the fix is to read the answer off the completed sets,
        where a visit count refers to one whole move and nothing is excluded by its name.
        """
        out = []
        stack = [(self.root, ())]
        while stack:
            node, chain = stack.pop()
            for k, nxt in (node.children or {}).items():
                ch = chain if k is _STOP or k == _STOP else chain + (k,)
                if nxt.pick is None:            # engine stepped: this is a whole move
                    out.append((ch, nxt))
                else:
                    stack.append((nxt, ch))
        return out

    def best(self):
        """The most-VISITED root child — the standard MCTS answer, and the robust one.

        Not the best mean: a child with one lucky rollout can top the means. Visits are what the
        search actually committed to. -1 means nothing was visited, and that is reported rather
        than dressed up as a decision.

        RETURN TYPE FOLLOWS THE DECISION. A single selection returns an INT option index into the
        real menu, exactly as before. A set-valued decision returns the assembled SET as a list of
        option indices, found by walking the visit-argmax down the partial chain — the same "most
        visited" rule at every ply, since each ply is an ordinary PUCT decision. An EMPTY LIST is a
        real answer: it is the legal "choose nothing" pick of an optional menu.

        REFUSAL IS -1, NEVER A PARTIAL SET. If the chain runs out before the set is complete, or an
        edge names no option in the real menu, the search has no legal move to offer and says so; a
        partial or padded set would be an ILLEGAL move, and an illegal move in the live agent is a
        forfeit. -1 rather than [] because every caller already tests `best >= 0`, and [] is a
        legal pick — "refused" must not be indistinguishable from "chose nothing".
        """
        if not self.root.children:
            return -1
        key, child = max(self.root.children.items(), key=lambda kv: kv[1].N)
        if child.N <= 0:
            return -1
        if not self.root.is_set:
            i = self._root_index(key)
            return i if i is not None else -1
        # THE MOST-VISITED COMPLETED SET — not the most-visited first element. Walking the
        # visit-argmax ply by ply reads a marginal that the canonical build order has already
        # skewed (see `_completed_sets`), and under which the last-ranked option can never win.
        done = self._completed_sets()
        if not done:
            return -1                              # FAIL CLOSED: no legal completion was found
        chain, node = max(done, key=lambda cn: cn[1].N)
        if node.N <= 0:
            return -1                              # nothing was visited: no evidence
        out = []
        for k in chain:
            i = self._root_index(k)
            if i is None:
                return -1                          # the edge names no option in the real menu
            out.append(i)
        return sorted(out)                          # a set is unordered; emit a canonical order

    def policy_target(self) -> dict:
        """Visit distribution at the root — THE TRAINING TARGET for the policy head.

        This is why search is worth building even when it does not win at test time: it produces
        labels strictly better than the net that generated them, which is what a teacher is.

        CAUTION AT A SET-VALUED ROOT. The root's children are then the FIRST ELEMENT of the set
        (plus the decline edge), not the set itself, so this is the marginal over "which option the
        search put in the set first" — a real quantity, but NOT a distribution over sets, and not
        the target the multi-select head is trained against. Anything labelling set decisions from
        search must walk the chain rather than read this.
        """
        if self.root.is_set:
            # A DISTRIBUTION OVER SETS. The root's children are first elements, and that marginal
            # is skewed by the canonical build order — teaching a policy head from it would teach
            # the alphabet. Keyed by the sorted tuple of display keys so a set is one label.
            done = self._completed_sets()
            tot = sum(n.N for _c, n in done)
            if not tot:
                return {}
            agg: dict = {}
            for chain, n in done:
                key = tuple(sorted((self._display_key(k) for k in chain), key=repr))
                agg[key] = agg.get(key, 0) + n.N
            return {k: v / tot for k, v in agg.items()}
        tot = sum(c.N for c in self.root.children.values())
        if not tot:
            return {}
        return {self._display_key(a): c.N / tot for a, c in self.root.children.items()}

    def _out_of_time(self) -> bool:
        """HARD stop for work already in flight — bounds a runaway playout, nothing more.

        Not the ordinary budget: an iteration that has already run most of a game is nearly paid
        for, and discarding it wastes the whole cost and yields no label. This fires only well past
        the budget, so a pathological playout cannot run unbounded on a real bank.
        """
        return self._hard_deadline is not None and time.time() >= self._hard_deadline

    def _step(self, sid, pick, phase="?", n_opts=-1, depth=-1):
        """Step the engine and REMEMBER the id it minted, so the iteration can give them back."""
        try:
            nxt = self.api.search_step(sid, pick)
        except Exception as exc:                              # noqa: BLE001
            # NAME THE CONTEXT, not just the exception type. `api.search_step` re-raises an
            # undocumented engine code as a bare RuntimeError with no message, so "RuntimeError"
            # alone sent three hypotheses down blind alleys today.
            raise _StepFailed(f"{phase} depth={depth} n_opts={n_opts} pick={pick} "
                              f"live_sids={len(self._sids)} {type(exc).__name__}") from exc
        # RELEASE THE STATE WE JUST LEFT, IMMEDIATELY. The engine holds live search states in a
        # small fixed registry — it aborts a process outright with `buffer full. capacity:7`. A
        # descent of 13 plies plus a 20-ply rollout wants ~33 live states in one session, so
        # holding them all until the iteration ended made the engine refuse 95% of steps. We only
        # ever move forward, so the state behind us is dead the moment we step off it.
        if sid not in self._keep:
            try:
                self.api.search_release(sid)
            except Exception:                                 # noqa: BLE001
                pass
        return nxt.searchId, nxt.observation

    def _release_all(self) -> None:
        for s in self._sids:
            try:
                self.api.search_release(s)
            except Exception:                                 # noqa: BLE001
                pass
        self._sids.clear()

    # ---- one iteration -----------------------------------------------------------------------

    def _descend(self, sid, obs, stats: TreeStats):
        """Walk down stored statistics, stepping the engine, until an unexpanded node."""
        node, path = self.root, [self.root]
        depth = 0

        def _stop():
            """Hand the current node to the leaf — UNLESS it is a half-built set.

            A bookkeeping node shares its parent's observation: the engine has not been stepped, so
            our partial pick has not happened. Evaluating it would value a position that is not the
            one the path describes, and rolling it out would let the pilot choose its own set. When
            the descent has to give up mid-assembly the honest answer is that this iteration
            learned NOTHING — `run` counts it in `evals_none` and backs nothing up.
            """
            return (sid, obs, path, None) if node.pick is None else (None, None, path, None)

        while True:
            if self._out_of_time():
                stats.deadline_aborts += 1
                return None, None, path, None
            cur, sel = obs.current, obs.select
            if cur is None:
                return None, None, path, None
            if cur.result is not None and int(cur.result) >= 0:
                r = int(cur.result)
                return sid, obs, path, (0.0 if r == 2 else (1.0 if r == self.our_seat else -1.0))
            if sel is None or not sel.option:
                return None, None, path, None
            if not node.expanded or not node.children:
                if node.pick is None:
                    return sid, obs, path, None
                # A HALF-BUILT SET IS NOT A POSITION, so the descent must never stop on one. The
                # engine has not been stepped to get here — this node shares its parent's
                # observation — so handing it to the leaf would evaluate, or worse ROLL OUT, a
                # position in which our partial pick has not happened: the pilot would choose its
                # own set and the value backed up would belong to a different move entirely.
                # Expand in place and keep walking until the set completes and the engine moves.
                if self._expand(node, obs, stats) is None or not node.children:
                    return None, None, path, None   # no legal completion: learn nothing here

            seat = int(cur.yourIndex)
            flip = seat != self.our_seat
            # OPEN-LOOP REALITY CHECK. Every iteration begins a NEW world with a NEW shuffle, so
            # the option list at the same path is NOT the same list — a stored edge can name a move
            # this world does not offer. Descending on it made the engine refuse 31,881 of 32,000
            # steps (measured 2026-08-06), which read as "the search did nothing" rather than as an
            # error. THE CHECK IS NOW SEMANTIC: a stored child is available when its ACTION
            # FINGERPRINT appears in this world's menu, not merely when its old index is in range.
            # An in-range index check admitted a different move under the same key, which is the
            # defect this rewrite exists to end.
            n_now = len(sel.option)
            keys, _ok = edge_keys(sel)
            here = key_index(keys)
            avail = [a for a in node.children if a == _STOP or a in here]
            if not avail:
                stats.open_loop_miss += 1
                return _stop()
            action = max(avail,
                         key=lambda a: puct(node.children[a], node.N, self.c_puct, flip,
                                            self.c_contrast))
            child = node.children[action]
            # THE ENGINE IS STEPPED ONLY WHEN THE MOVE IS COMPLETE. A child that still carries a
            # partial pick is bookkeeping: one more element has been chosen and nothing has
            # happened in the game, so `sid` and `obs` stay exactly where they are. When the child
            # stands at a real position the whole move — the parent's prefix plus this edge, or the
            # prefix alone on the decline edge — is handed to the engine ONCE. For a single
            # selection the prefix is empty and this is the old `fit_pick([action], sel, ...)`.
            if child.pick is None:
                chosen = list(node.pick or ())
                if action != _STOP:
                    chosen.append(action)
                if any(k not in here for k in chosen):
                    # The set we assembled cannot be named in THIS world's menu. Playing a
                    # different set would be playing a move the search never ranked.
                    stats.set_refusals += 1
                    return _stop()
                idxs = [here[k] for k in chosen]
                pick = self.fit_pick(idxs, sel, self.rng)
                if len(pick) != len(idxs) or set(pick) != set(idxs):
                    # `fit_pick` REWROTE the move — it is the one place allowed to coerce, and a
                    # coerced pick is not the move whose statistics we are about to credit.
                    stats.set_refusals += 1
                    return _stop()
                sid, obs = self._step(sid, pick, "descend", n_now, depth)
            node = child
            path.append(node)
            depth += 1
            if depth > stats.max_depth:
                stats.max_depth = depth
            if depth >= self.step_cap:
                return _stop()

    def _to_our_seat(self, obs, value: float) -> float:
        """Rotate a MOVER-perspective value into `our_seat`'s frame — the tree's ONE frame.

        THE DEFECT THIS FIXES, and it is the most expensive one this campaign produced. Every
        `evaluate` in this lineage answers "how good is this position" from the point of view of
        whoever moves NEXT: the net is fed through an adapter built with
        ``seat = obs.current.yourIndex``. This tree, by its own header contract, stores and backs up
        values from `our_seat` ONLY — selection does the flipping, backup never does. Terminal
        leaves have always honoured that (``1.0 if r == self.our_seat else -1.0``). The two sites
        that read the VALUE HEAD did not.

        It stayed invisible because it was inert: at `rollout_depth=0` with a terminal leaf, the
        value returned by `_expand` was discarded, and the shipped evaluator's docstring said so in
        as many words. `leaf_mode="value"` made that sentence false and the value load-bearing in
        the same change, so roughly HALF of every simulation's evidence — every frontier node where
        the opponent is to move — was backed up with its sign inverted. Not noise: evidence pointing
        the wrong way, ~395 times per decision (ruby.0.5.2, 783.0 against ruby.0.4.6's 835.8).

        The rotation lives HERE, at the tree boundary, and deliberately not in the evaluator. This
        file is what defines the frame of reference, so it is what must enforce it; an evaluator
        that returns a mover-perspective value is now CORRECT by contract rather than a latent
        sign error waiting for the next leaf mode to read it.
        """
        return float(value) if int(obs.current.yourIndex) == self.our_seat else -float(value)

    @staticmethod
    def _set_children(node: Node, keys, here, priors, lo: int, hi: int, seat: int):
        """The children of ONE PLY of a set assembly, or None if the set cannot be completed.

        STRICTLY INCREASING FINGERPRINTS. A set is UNORDERED: (a,b) and (b,a) are the same move. If
        both orders are generated the tree grows k! paths to every set and spends the budget
        proving to itself that they score the same. Requiring each new edge to come after the last
        one IN THE CANONICAL FINGERPRINT ORDER collapses every permutation onto one representative.
        The order is over fingerprints and not indices precisely because indices are re-dealt every
        determinization — an index order would make the collapsing itself world-dependent.

        THE DECLINE EDGE (`_STOP`) is offered at every ply that already satisfies `minCount`. It is
        what makes the whole window reachable: without it the tree can only assemble the LARGEST
        legal set, so `minCount == 0` could never choose nothing and "up to 5" could never return
        2. It carries exactly ONE OPTION'S WORTH of prior mass (the mean of the eligible options),
        because the net has no "decline" output at all — neither privileged nor suppressed, and
        said out loud rather than hidden in a constant.

        THE UPPER BOUND IS NOT COSMETIC. After taking an edge, the set still needs `lo - m - 1`
        more and only the edges above it remain, so any edge past that point starts a line that can
        NEVER be completed. Generating those children would put visits into dead ends and make
        `best()` walk a chain that terminates in a refusal.

        Priors are the net's per-option scores restricted to the eligible options and renormalised,
        so PUCT sees a distribution over "which option to add next". They are NOT the net's own
        multi-select decision: that head is what benches zero Pokemon at turn 0, and the point of
        searching this decision is to stop taking its word for it.
        """
        order = sorted(here, key=_rank)             # this world's edges, canonical order
        acc = node.pick or ()
        m = len(acc)
        kmax = min(hi, len(order))
        if kmax < lo or m > kmax:
            return None                             # the window cannot be met from here: REFUSE
        out = {}

        def _p(k):
            try:
                return max(0.0, float(priors[here[k]]))
            except Exception:                       # noqa: BLE001 — a short or odd prior vector
                return 0.0                          # must not kill the expansion
        cand = []
        if m < kmax:
            if acc:
                last = acc[-1]
                if last not in order:
                    return None                     # our prefix is not in THIS world's menu
                start = order.index(last) + 1
            else:
                start = 0
            need_after = max(0, lo - m - 1)
            cand = order[start:len(order) - need_after]
        tot = sum(_p(k) for k in cand)
        mean = (tot / len(cand)) if cand else 0.0
        stop = (m >= lo)
        denom = tot + (mean if stop else 0.0)
        if denom <= 0.0:                            # the net had no opinion: share it out evenly
            share = 1.0 / max(1, len(cand) + (1 if stop else 0))
            if stop:
                out[_STOP] = Node(prior=share, seat=seat, pick=None)
            for k in cand:
                out[k] = Node(prior=share, seat=seat,
                              pick=None if (m + 1 >= kmax) else acc + (k,))
            return out or None
        if stop:
            out[_STOP] = Node(prior=mean / denom, seat=seat, pick=None)
        done = (m + 1 >= kmax)
        for k in cand:
            out[k] = Node(prior=_p(k) / denom, seat=seat, pick=None if done else acc + (k,))
        return out or None

    def _expand(self, node: Node, obs, stats: TreeStats):
        """One net call: priors for the children, value for this position (in `our_seat`'s frame)."""
        sel = obs.select
        n = len(sel.option or [])
        if n == 0:
            return None
        try:
            # THREE-TUPLE IS OPTIONAL. An evaluator that predates the contrast head returns
            # (priors, value) and keeps working unchanged — the feature is absent, not broken.
            out = self.evaluate(obs)
            if len(out) == 3:
                priors, value, contrast = out
            else:
                priors, value = out
                contrast = None
        except Exception:                                     # noqa: BLE001
            stats.evals_failed += 1
            return None
        seat = int(obs.current.yourIndex)
        keys, ok = edge_keys(sel)
        if not ok:
            # FAIL CLOSED. At least one option here cannot be given an honest, world-independent
            # name, so no edge out of this node can be trusted to mean the same thing twice. The
            # node keeps NO children: it is evaluated and rolled out like any leaf, and the descent
            # stops here every iteration. A positional key would paper over it and hand the search
            # a child whose statistics are a sum over unlike moves — which is the whole defect this
            # file was rewritten to end. The gap is counted, never silent.
            stats.unfingerprintable_menus += 1
            stats.unfingerprintable_options += sum(1 for k in keys if k is None)
            node.seat = seat
            node.expanded = True
            stats.expansions += 1
            return self._to_our_seat(obs, value)
        here = key_index(keys)
        lo, hi = select_bounds(sel)
        # WHICH SHAPE IS THIS DECISION? A menu that can take at most one option is answered with an
        # int; only a genuine set — or an OPTIONAL menu once set search is on, because declining is
        # then a move — needs the chain. With `search_sets` off the second clause never fires, so
        # this reads `hi == 1` and the behaviour is the shipped one.
        node.is_set = not (hi == 1 and not (self.search_sets and lo == 0))
        if not node.is_set:
            # THE SINGLE-SELECT PATH, kept as its own branch rather than folded into the general
            # case. A submitted agent runs through exactly these lines; the only change from the
            # shipped version is the key — the child for option i is now named by what option i IS.
            tot = sum(priors[:n]) or 1.0
            fresh = {keys[i]: priors[i] / tot for i in range(n) if keys[i] is not None}
            if not node.children:
                node.children = {k: Node(prior=p, seat=seat) for k, p in fresh.items()}
                node.prior_n = 1
            else:
                # RUNNING MEAN over determinizations. Freezing the first world's opinion let one
                # deal steer every later iteration; averaging costs nothing and removes that bias.
                k = node.prior_n
                for a, child in node.children.items():
                    if a in fresh:
                        child.P = (child.P * k + fresh[a]) / (k + 1)
                node.prior_n = k + 1
        elif not self.search_sets:
            # SET SEARCH IS OFF. The node is EXPANDED with no children, which is a horizon wall —
            # every later descent stops here and re-evaluates the unresolved menu — and it is
            # precisely what the shipped tree does today. Counted so "off" is never mistaken for
            # "there were no set decisions".
            stats.set_menus += 1
        else:
            # SET-VALUED DECISION. This branch used to read "a multi-select is not a branch point
            # we can enumerate — the option set is a combination, not a move list", and left the
            # whole decision to the pilot. The reasoning was sound about COMBINATIONS and wrong
            # about the search: a set is not one atomic choice, it is a SEQUENCE of choices, and
            # each element of the sequence IS an ordinary single selection the tree already knows
            # how to rank. The cost of the old exemption was ~10% of our decisions per game
            # unsearched, clustered at the turn-0 setup bench where the net benches nothing.
            stats.set_menus += 1
            children = self._set_children(node, keys, here, priors, lo, hi, seat)
            # `None` MEANS THE SET CANNOT BE COMPLETED LEGALLY from here — more elements required
            # than there are options, or a prefix that has run past the end of this world's menu.
            # The node then keeps NO children, stays a leaf, and `best()` reports -1 so the caller
            # uses its declared policy. Inventing a short set instead would be an illegal move, and
            # an illegal move in the live agent is a forfeit.
            if children is None:
                pass
            elif not node.children:
                node.children = children
                node.prior_n = 1
            else:
                # SAME RUNNING MEAN, same reason. The keys are the edges still eligible at this
                # ply, so a world offering a shorter menu simply contributes to fewer of them.
                k = node.prior_n
                for a, child in node.children.items():
                    if a in children:
                        child.P = (child.P * k + children[a].P) / (k + 1)
                node.prior_n = k + 1
        if contrast is not None:
            # NOT ROTATED, and that is measured rather than assumed. `_to_our_seat` exists because
            # `evaluate`'s VALUE answers for whoever moves. The contrast head does not: it was
            # trained on labels in the ROOT seat's frame, and it learned to answer in that frame
            # from boards encoded on both sides. Proof, on the held-out split: within-decision
            # ordinal is 0.6533 on states where WE move and 0.6346 where the OPPONENT moves —
            # both well above 0.5, so one consistent frame. Rotating it would have inverted the
            # 57.6% of states that belong to the opponent's turn, which is ruby.0.5.2's defect
            # rebuilt in a new place.
            #
            # Stored ONCE, at the state this node was first evaluated at. Re-scoring on a later
            # determinization would make the tie-breaker jitter with the shuffle rather than
            # describe the line.
            node.contrast = float(contrast)
            self.contrast_seen += 1
        node.seat = seat
        node.expanded = True
        stats.expansions += 1
        return self._to_our_seat(obs, value)

    def _our_turn_value(self, sid, obs, stats: TreeStats):
        """Play the opponent's reply forward until OUR turn (or a terminal) and grade THERE.

        THE DEFECT THIS REMOVES. A simulation stops wherever the descent runs out of tree, and
        about half of those positions are the opponent's to move. Grading one asks the value head
        about a board from the wrong chair — the question the seat-frame chimera, the cold-leaf
        regression and actor-warm have all been different answers to. Boundary mode stops asking
        it: the reply is played out with the pilot (the same policy that already drives every
        rollout) and the value is read at the first position that is OURS again.

        RETURNS a value in `our_seat`'s frame, or `None` meaning WE LEARNED NOTHING HERE.

        `None` IS NOT A FALL BACK TO THE CROSS-SEAT VALUE, deliberately. Backing that up would
        reintroduce exactly the reading this flag exists to delete, on precisely the simulations
        where the extension is hardest — which is the worst possible place to be quietly wrong.
        An unresolved leaf is missing data, as it is everywhere else in this file, and the aborts
        are counted so a search that keeps failing here cannot look like one that worked.

        A TERMINAL ENDS THE WALK EXACTLY, not approximately: the engine's own result is the true
        value of the line and needs no head at all.
        """
        steps = 0
        while steps < self.boundary_cap:
            if self._out_of_time():
                stats.deadline_aborts += 1
                stats.boundary_aborts += 1
                return None
            cur, sel = obs.current, obs.select
            if cur is None:
                stats.boundary_aborts += 1
                return None
            if cur.result is not None and int(cur.result) >= 0:
                r = int(cur.result)
                stats.evals_terminal += 1
                stats.graded_terminal += 1
                stats.boundary_extended += 1
                return 0.0 if r == 2 else (1.0 if r == self.our_seat else -1.0)
            if int(cur.yourIndex) == self.our_seat:
                # THE BOUNDARY. One forward, in our own frame, and the walk is done.
                try:
                    out = self.evaluate(obs)
                except Exception:                                 # noqa: BLE001
                    stats.boundary_aborts += 1
                    return None
                value = out[1]
                stats.evals_value += 1
                stats.graded_our += 1
                stats.boundary_extended += 1
                return self._to_our_seat(obs, value)
            if sel is None or not sel.option or self.pilot is None:
                stats.boundary_aborts += 1
                return None
            try:
                pick = self.pilot(obs)
            except Exception:                                     # noqa: BLE001
                stats.boundary_aborts += 1
                return None
            pick = self.fit_pick(pick, sel, self.rng)
            if not pick and select_bounds(sel)[0] > 0:
                stats.boundary_aborts += 1
                return None
            sid, obs = self._step(sid, pick, "boundary", len(sel.option), steps)
            steps += 1
            stats.boundary_steps += 1
        stats.boundary_aborts += 1        # ran out of walk: missing data, never a guess
        return None

    def _rollout(self, sid, obs, stats: TreeStats):
        """Play forward with OUR OWN policy. Returns a value from our seat, or None.

        `rollout_depth == 0` plays to a real terminal. Otherwise it stops after that many plies
        and reads the value head — which is the whole point of truncation: a full game costs ~1000
        pilot calls, twenty plies costs twenty.

        None means we learned nothing here. It is NOT backed up as a draw; relabelling "unknown"
        as "tied" drags every estimate in the tree toward the middle.
        """
        steps = 0
        limit = self.rollout_depth if self.rollout_depth > 0 else self.step_cap
        while steps < limit:
            if self._out_of_time():
                stats.deadline_aborts += 1
                return None            # out of time is MISSING DATA, never a tie
            cur, sel = obs.current, obs.select
            if cur is None:
                return None
            if cur.result is not None and int(cur.result) >= 0:
                stats.evals_terminal += 1
                r = int(cur.result)
                return 0.0 if r == 2 else (1.0 if r == self.our_seat else -1.0)
            if sel is None or not sel.option:
                return None
            if self.pilot is None:
                break
            try:
                pick = self.pilot(obs)
            except Exception:                                 # noqa: BLE001
                return None
            pick = self.fit_pick(pick, sel, self.rng)
            # AN EMPTY PICK IS ONLY A FAILURE WHEN THE MENU DEMANDS ONE. On an optional menu
            # (`minCount == 0`) it is the legal "choose nothing" move, and treating it as a failure
            # aborted the playout — silently scoring the position as MISSING DATA every time the
            # pilot declined.
            if not pick and select_bounds(sel)[0] > 0:
                return None
            sid, obs = self._step(sid, pick, "rollout", len(sel.option), steps)
            steps += 1
            stats.rollout_steps += 1
        if self.rollout_depth <= 0:
            return None                                       # hit the cap: missing, not a tie
        try:
            _priors, value = self.evaluate(obs)               # truncated: the head finishes the job
        except Exception:                                     # noqa: BLE001
            return None
        stats.evals_value += 1
        _z = self._to_our_seat(obs, value)                    # same rotation as the AlphaZero leaf
        # RECORD THE SPREAD. A leaf answering the same thing everywhere hands PUCT a tie at every
        # comparison and the search collapses onto the prior — indistinguishable, from the outside,
        # from a search that ranked the moves. Measured by hand once ("96/96 mover-favourable") and
        # then never logged, so it stayed invisible for a whole campaign.
        stats.leaf_v_sum += float(_z)
        stats.leaf_v_n += 1
        stats.leaf_v_pinned += int(abs(float(_z)) > 0.99)
        return _z

    @staticmethod
    def _backup(path, z: float) -> None:
        """One frame of reference: z is from our seat at every node. Selection does the flipping."""
        for node in path:
            node.N += 1
            node.W += z

    # ---- the search --------------------------------------------------------------------------

    def run(self, obs_dc, world_sampler, *, time_budget_s: float = 5.0,
            max_iterations: int = 100000, overshoot_grace: float = 1.0) -> tuple:
        stats = TreeStats()
        stats.reused_N = self.root.N                          # what `advance` carried over
        # THE REAL MENU, from the observation the CALLER handed us. Every edge inside the tree is
        # named by fingerprint; the caller speaks option indices. This is the only translation
        # table between the two, and it is taken from the real menu rather than a determinized one
        # because the real menu is the one the returned index has to index into.
        try:
            _rsel = getattr(obs_dc, "select", None)
            self._root_keys = edge_keys(_rsel)[0] if _rsel is not None else []
        except Exception:                                     # noqa: BLE001
            self._root_keys = []
        started = time.time()
        self._deadline = started + time_budget_s
        # one full budget of grace: enough for an in-flight playout to finish, bounded enough that
        # a runaway cannot eat the game bank
        self._hard_deadline = self._deadline + max(1.0, time_budget_s * overshoot_grace)

        # START a new iteration only inside the budget; FINISH one already begun.
        while stats.attempts < max_iterations and time.time() < self._deadline:
            stats.attempts += 1
            world = world_sampler()
            # Cheap signature: the imagined hidden zones. Bounded so a long search cannot grow
            # this without limit — 512 distinct worlds is already proof the sampler varies.
            if len(stats._world_sigs) < 512:
                try:
                    sig = hash((tuple(world["my_deck"][:12]), tuple(world["my_prize"]),
                                tuple(world["opp_hand"])))
                    stats._world_sigs.add(sig)
                    stats.distinct_worlds = len(stats._world_sigs)
                except Exception:                             # noqa: BLE001 — never break a search
                    pass
            try:
                began = self.api.search_begin(obs_dc, world["my_deck"], world["my_prize"],
                                              world["opp_deck"], world["opp_prize"],
                                              world["opp_hand"], world["opp_active"])
            except Exception:                                 # noqa: BLE001
                stats.begin_failed += 1
                if stats.begin_failed > 8 and stats.worlds == 0:
                    break                                     # the world builder is broken: stop loud
                continue
            stats.worlds += 1
            sid, obs = began.searchId, began.observation
            self._keep = {began.searchId}

            # ROOT PRIORS FROM SEVERAL WORLDS, not just the first. This is the only place a node
            # is deliberately re-probed: the root's priors steer every descent, so one sample of
            # them is the single most influential guess in the search.
            if self.root.prior_n < self.prior_samples and obs.select is not None:
                try:
                    self._expand(self.root, obs, stats)
                    stats.prior_samples_taken += 1
                except Exception:                             # noqa: BLE001
                    pass

            try:
                sid, obs, path, z = self._descend(sid, obs, stats)
                if z is not None:
                    # A TERMINAL FOUND BY THE DESCENT ITSELF is a graded value like any other, and
                    # it is exact. Counted here so `graded_our + graded_cross + graded_terminal`
                    # accounts for EVERY backed-up number — an invariant that leaves some values
                    # uncounted cannot be checked.
                    stats.graded_terminal += 1
                if z is None and sid is not None:
                    z = self._expand(path[-1], obs, stats)     # priors + value, one call
                    if self.leaf_mode == "value":
                        # ALPHAZERO LEAF — the whole reason modern MCTS is compute-efficient.
                        # `_expand` already paid for a net call and got BOTH the child priors and a
                        # value for this position; the classic path below then threw that value away
                        # and played an entire game to a terminal to get another one. That is ~50-200
                        # pilot calls (~250 ms) per simulation instead of the ONE forward (~2 ms) we
                        # had already made — which is why we ran ~20 simulations per decision where
                        # AlphaGo ran ~1,600.
                        #
                        # Nothing else changes: selection, backup and the seat convention are
                        # identical. We simply stop discarding the number we already computed.
                        if z is not None:
                            stats.evals_value += 1
                            # ── OUR-TURN BOUNDARY ──────────────────────────────────────────
                            # The value `_expand` just produced was measured AT THIS NODE, which
                            # is the opponent's to move about half the time. Under boundary mode
                            # that reading is discarded and re-taken at the first position that is
                            # ours again. `_expand`'s call is not wasted — it is what produced the
                            # node's child PRIORS, which is the one cross-seat use of the net this
                            # flag deliberately keeps (ranking their reply, never grading it).
                            if self.eval_boundary \
                                    and int(obs.current.yourIndex) != self.our_seat:
                                z = self._our_turn_value(sid, obs, stats)
                            elif int(obs.current.yourIndex) == self.our_seat:
                                stats.graded_our += 1
                            else:
                                stats.graded_cross += 1
                    elif z is None or self.rollout_depth != 0 or self.pilot is not None:
                        r = self._rollout(sid, obs, stats)
                        if r is not None:
                            z = r
                # SOME STATES CANNOT BE SEARCHED AT ALL. Measured 2026-08-06: the opening setup
                # decisions return engine error 99 on every step from every world, while every
                # later decision is clean. Retrying burned 13,233 doomed iterations and the whole
                # budget before falling back. Give up quickly, loudly, and let the caller use the
                # prior — a search that cannot start must not also cost the clock.
            except _StepFailed as exc:
                # COUNTED AND NAMED, never swallowed: if this climbs, the world sampler is
                # producing states the engine cannot play and the search is quietly starving.
                stats.step_failed += 1
                if len(stats.step_failed_why or []) < 6:
                    stats.step_failed_why = (stats.step_failed_why or []) + [str(exc)]
                z, path = None, []
                if stats.step_failed >= 24 and (stats.evals_value + stats.evals_terminal) == 0:
                    stats.unsearchable = True
                    self._keep.discard(began.searchId)
                    self._sids.append(began.searchId)
                    self._release_all()
                    break
            if z is None:
                stats.evals_none += 1
            elif path:
                self._backup(path, z)
                stats.iterations += 1        # only a COMPLETED BACKUP counts as an iteration
            self._keep.discard(began.searchId)
            self._sids.append(began.searchId)
            self._release_all()

        # END THE SEARCH SESSION. `search_begin` opens a session and the engine reuses that
        # memory only after `search_end`; the peer's working tools call it in a `finally` and
        # this one did not. In isolation (32 begins) nothing shows. Across a real game the tree
        # opens tens of thousands, and the engine then refuses ~95% of steps with an undocumented
        # code — a CUMULATIVE fault that looks exactly like "the search does nothing".
        try:
            self.api.search_end()
        except Exception:                                     # noqa: BLE001
            pass

        stats.elapsed_s = time.time() - started
        # THE ROOT PICTURE, recorded every search. `changed_move` is the one that says whether
        # search EARNED its time: if the visit-argmax equals the prior-argmax, the tree confirmed
        # the net and the budget bought nothing on this decision. The comparison is over EDGE KEYS
        # (the tree's own vocabulary); only the reported dicts are translated back into option
        # indices, so the numbers stay as readable as they were before edges were named.
        _vis = {a: c.N for a, c in self.root.children.items()}
        _pri = {a: round(float(c.P), 4) for a, c in self.root.children.items()}
        stats.n_children_visited = sum(1 for c in self.root.children.values() if c.N > 0)
        if _pri:
            stats.prior_top = max(_pri.values())
            _pa = max(_pri, key=lambda k: _pri[k])
            _va = max(_vis, key=lambda k: _vis[k]) if _vis else None
            stats.changed_move = (_va is not None and _va != _pa)
        stats.visits = {self._display_key(a): v for a, v in _vis.items()}
        stats.root_priors = {self._display_key(a): v for a, v in _pri.items()}
        # THE ANSWER AND ITS EVIDENCE, recorded together. Read from the SAME root walk `best()`
        # uses, so the logged N/Q can never describe a different child than the one played.
        answer = self.best()
        stats.best_index = answer
        _win = None
        if self.root.children:
            if self.root.is_set:
                _done = self._completed_sets()
                if _done:
                    _win = max(_done, key=lambda cn: cn[1].N)[1]
            else:
                _win = max(self.root.children.values(), key=lambda c: c.N)
        if _win is not None:
            stats.best_n = _win.N
            stats.best_q = round(_win.Q, 4) if _win.N else None
        return answer, stats
