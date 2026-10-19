"""REAL Information-Set Monte-Carlo Tree Search (IS-MCTS) — the fix for the PIMC defect.

WHY THIS EXISTS (the central defect, per research/CRITICAL-REVIEW-AND-GAPS.md GAP #1)
-------------------------------------------------------------------------------------
``CynthiaV1._evaluate`` (the legacy ``GAMBIT_SEARCH=pimc`` path) is textbook **Perfect-Information
Monte Carlo**: for each candidate action it samples D determinizations of the hidden state, solves
EACH as an independent perfect-information game, and averages the per-action leaf values —
``argmax_a mean_d V(a, det_d)``. There is NO shared information-set tree. PIMC therefore suffers the
two named, proven pathologies (Long, Sturtevant, Buro & Furtak, AAAI 2010; Frank & Basin 1998):

  • **strategy fusion** — PIMC is allowed to play a DIFFERENT move in each sampled world, then fuse the
    per-world optima. At play time you have ONE information set and must commit to ONE move across all
    worlds consistent with your observations. PIMC overvalues actions whose payoff depends on which
    world you're in — it assumes a clairvoyance you will not have (prize reads, opponent-hand reads,
    top-deck-dependent lines).
  • **non-locality** — the value of a node depends on how you reached it (your strategy elsewhere shapes
    the belief), which PIMC's per-world solve ignores.

THE FIX — IS-MCTS (Cowling, Powley & Whitehouse, IEEE TCIAIG 2012)
------------------------------------------------------------------
ONE search tree keyed by INFORMATION SETS, re-determinized every iteration but reusing a SINGLE shared
statistics tree, so the search is FORCED to commit to a single action distribution per infoset. This is
exactly the algorithm that "can be used to solve the two known issues with PIMC, namely strategy fusion
and non-locality" (their abstract). Each iteration:

  1. sample a determinization of the hidden state (the belief-driven determinizer — unchanged),
  2. descend the SHARED tree from the root, at each node UCB-selecting over ONLY the options legal in
     THIS determinization (the SO-ISMCTS "subset-tree" rule — different worlds expose different option
     sets; statistics are shared, availability is per-world),
  3. expand one new node, leaf-evaluate via the NET value (NeuralPriorValue) with the NET prior as a
     PUCT prior,
  4. backpropagate the leaf value into the SHARED node statistics.

Recommended action = the MOST-VISITED root edge (Cowling's robust child). This is the SO-ISMCTS variant
(single observing player; the opponent's hidden cards are determinized each iteration) — the right shape
for a 2-player TCG where we model our own information set and re-sample the opponent.

WHY A WHY-OUR-OWN STATISTICS TREE (verified against sdk/cg)
----------------------------------------------------------
The frozen engine exposes ``search_begin → search_step → search_end/release`` (resume + ADVANCE a
determinized PERFECT-INFO game) but **no tree introspection / no visit counts** — ``search_begin``
returns only ``SearchState{observation, searchId}`` and ``search_step`` advances one selection
(verified in sdk/cg/api.py; node_research._engine_search_fn notes its visit readout is a VM-placeholder).
So the shared infoset statistics MUST be ours: the engine is the world model we descend, the tree is the
statistics we keep. This module owns the tree + UCB + backprop (PURE); the engine drive is INJECTED as
``search_fn`` (the node_research / oracle_eval pattern) so the whole algorithm is unit-testable on arm64
WITHOUT libcg.so — a fake search_fn exercises the tree bookkeeping, determinization sharing, and the
action-divergence-vs-PIMC property.

INFORMATION-SET KEY
-------------------
Within ONE decision the public state + our private state are FIXED; only the engine-selection PATH
varies across determinizations. So a tree node is keyed by the SEQUENCE OF OPTION INDICES chosen from
the root (the observable action path). Two determinizations that reach the same node via the same
action sequence SHARE statistics — exactly the IS-MCTS information-set abstraction for this engine.

ANYTIME / 600s BUDGET
---------------------
Iterations run until a per-decision wall-clock deadline (the same anytime contract ``select`` already
honours), then return best-so-far. ``run_ismcts`` takes a ``deadline_fn`` so the time source is
injected (testable) and the engine stays the only non-pure dependency (behind ``search_fn``).

The engine under ``sdk/cg/`` is FROZEN — this module only CALLS its public search API via the injected
seam, never edits it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# A leaf evaluation budget cap: a single ISMCTS playout descends/expands then leaf-evals once. The
# rollout depth (how far search_step is driven before the net leaf value) is owned by the injected
# search_fn (it mirrors CynthiaV1._rollout); this module is rollout-policy-agnostic.

DEFAULT_C_PUCT = 1.4  # UCB/PUCT exploration constant (sqrt(2)-ish; tuned on the VM A/B)


@dataclass
class ISNode:
    """One information-set node in the SHARED statistics tree.

    Keyed (in the owning dict) by the action PATH from the root. Holds the per-edge statistics that are
    SHARED across determinizations — this sharing is the whole point (it forbids the per-world strategy
    fusion PIMC commits). ``availability`` counts how often each edge was LEGAL (available) in a sampled
    determinization, used by the ISMCTS availability-aware UCB (Cowling §IV: divide exploration by the
    times the PARENT was visited while this child was available, not raw parent visits)."""

    visits: int = 0  # N(node) — times this node was on a descent path
    edge_visits: dict = field(default_factory=dict)  # N(node, a) per option index a
    edge_value: dict = field(default_factory=dict)  # W(node, a) summed leaf value (root-player frame)
    edge_avail: dict = field(default_factory=dict)  # availability count per a (legal-in-determinization)
    prior: dict = field(default_factory=dict)  # P(node, a) net policy prior per option index
    expanded: bool = False  # has this node been expanded (children seen) at least once

    def q(self, a: int) -> float:
        """Mean action value Q(node, a) = W/N in the root player's frame; 0 for an unvisited edge."""
        n = self.edge_visits.get(a, 0)
        return (self.edge_value.get(a, 0.0) / n) if n else 0.0


def ucb_select(node: ISNode, legal: list[int], c_puct: float = DEFAULT_C_PUCT) -> int:
    """Select an option index from ``legal`` by availability-aware PUCT over the SHARED node stats.

    PUCT(a) = Q(a) + c · P(a) · sqrt(ln(avail(a)) / (1 + N(a)))   (Cowling availability-aware UCB,
    blended with an AlphaZero-style net prior P). ``avail(a)`` is the number of descents in which ``a``
    was LEGAL (so an option only occasionally available is not unfairly starved). An edge never tried in
    this determinization-set yet (N(a)==0) is selected first (infinite exploration term) — among several,
    the highest-prior one, then lowest index (deterministic). PURE: only reads the node's dicts.
    """
    if not legal:
        raise ValueError("ucb_select called with no legal options")
    # First-visit rule: any legal-but-untried edge wins (prior-ordered, then index-ordered).
    untried = [a for a in legal if node.edge_visits.get(a, 0) == 0]
    if untried:
        return max(untried, key=lambda a: (node.prior.get(a, 0.0), -a))

    best_a = legal[0]
    best_score = -float("inf")
    for a in legal:
        n_a = node.edge_visits.get(a, 0)
        avail = max(1, node.edge_avail.get(a, 1))
        explore = c_puct * (node.prior.get(a, 0.0) or 1e-3) * math.sqrt(math.log(avail + 1) / (1 + n_a))
        score = node.q(a) + explore
        if score > best_score:
            best_score, best_a = score, a
    return best_a


def backpropagate(tree: dict, path: list[tuple], leaf_value: float) -> None:
    """Backprop a leaf value into the SHARED stats along ``path`` (list of (node_key, action, legal_set)).

    ``leaf_value`` is in the ROOT PLAYER'S frame (the injected leaf-eval returns it that way — the same
    convention CynthiaV1._evaluate/PriorValue.value use, so no per-ply sign flips are needed here for a
    single-observer leaf value). For each (node, a) on the path: bump N(node), N(node,a), W(node,a)+=v,
    and bump availability for EVERY option that was legal at that node on this descent (Cowling: every
    available sibling's availability count increments, not just the chosen one). PURE."""
    for node_key, a, legal in path:
        node = tree[node_key]
        node.visits += 1
        node.edge_visits[a] = node.edge_visits.get(a, 0) + 1
        node.edge_value[a] = node.edge_value.get(a, 0.0) + leaf_value
        for opt in legal:
            node.edge_avail[opt] = node.edge_avail.get(opt, 0) + 1


def recommended_action(root: ISNode, legal: list[int]) -> int:
    """The recommended root action = the MOST-VISITED legal root edge (Cowling's robust child).

    Ties broken by higher mean value Q, then lower index — deterministic. ``legal`` restricts to the
    options legal in the ACTUAL (real) position (the root determinizations all share the real public
    legal set at the root, so this is the candidate set ``select`` passed in)."""
    if not legal:
        raise ValueError("recommended_action called with no legal root options")
    return max(legal, key=lambda a: (root.edge_visits.get(a, 0), root.q(a), -a))


def root_visit_distribution(root: ISNode, legal: list[int]) -> dict:
    """Normalized root visit distribution over ``legal`` — the VALID (non-clairvoyant) distillation
    target IS-MCTS produces (vs PIMC's clairvoyant per-world average). {opt_idx: prob}, sums to 1; an
    all-zero-visit root (no iteration completed) → uniform over legal (never empty)."""
    counts = {a: root.edge_visits.get(a, 0) for a in legal}
    tot = float(sum(counts.values()))
    if tot <= 0:
        n = len(legal) or 1
        return {a: 1.0 / n for a in legal}
    return {a: c / tot for a, c in counts.items()}


# ════════════════════════════════════════════════════════════════════════════════════════════════
#  SEARCH-EFFORT COUNTERS (nondeterminism audit CONC-04)
#
#  Plain English: a gauntlet wants to know "how many search iterations did a move actually get?",
#  because that number is how you tell a fair measurement from one the machine's load decided. The
#  runner used to get it by MONKEYPATCHING ``run_ismcts`` with a counting wrapper — and never putting
#  it back. Pool workers are REUSED, so the second shard on a worker wrapped the first shard's
#  wrapper: one more closure layer, and one more retained list, per shard that worker happened to
#  draw. Per-move Python overhead therefore grew with a scheduler-dependent count, and under a
#  wall-clock search budget that overhead is stolen directly out of search.
#
#  The root-cause fix is that the search core publishes the counter itself. Two integer adds per
#  decision, no wrapper, nothing to restore, and it cannot stack. Process-local by construction (each
#  pool worker is its own process); a reader resets before its shard and reads after.
# ════════════════════════════════════════════════════════════════════════════════════════════════
_ITER_STATS = {"moves": 0, "iters": 0}


def iteration_stats() -> dict:
    """A COPY of this process's search-effort counters: ``moves`` = decisions searched,
    ``iters`` = IS-MCTS iterations completed across them."""
    return dict(_ITER_STATS)


def reset_iteration_stats() -> None:
    """Zero the counters — call at the start of a shard so the readout covers exactly that shard."""
    _ITER_STATS["moves"] = 0
    _ITER_STATS["iters"] = 0


def run_ismcts(
    *,
    root_legal: list[int],
    determinize_fn,
    search_fn,
    deadline_fn,
    max_iterations: int | None = None,
    c_puct: float = DEFAULT_C_PUCT,
) -> dict:
    """Drive REAL IS-MCTS over a SHARED information-set tree until ``deadline_fn()`` is True (anytime).

    This is the core algorithm — PURE given the three injected seams (so it is unit-testable on arm64
    with fakes; the only engine-bound piece is ``search_fn``):

      • ``determinize_fn(iteration) -> world`` — sample a determinization of the hidden state. The
        returned ``world`` is opaque to this module; it is handed straight back to ``search_fn``. In the
        agent this calls the belief determinizer and ``search_begin`` to get a resumed determinized root.
      • ``search_fn(world, path_actions) -> (legal, prior, leaf_value, is_terminal)`` — the engine seam.
        Given a determinized world and the SEQUENCE OF OPTION INDICES chosen so far from the root, it
        ADVANCES the engine (``search_step`` per action), then at the reached node returns:
            legal:       list[int] option indices legal in THIS determinization at this node,
            prior:       {opt_idx: float} net policy prior over those options (PUCT prior),
            leaf_value:  float in [-1,1] in the ROOT player's frame — the NET leaf value at this node
                         (used when we EXPAND here / hit a terminal),
            is_terminal: bool — the position is terminal (or no legal options) → stop descending.
        ``search_fn`` is called once per descent step (it replays ``path_actions`` from the determinized
        root each time — the engine has no cheap node handle across determinizations, so we re-drive
        from search_begin per iteration; cost is bounded by tree depth, which for a single TCG decision
        is shallow). It returns ``None`` to signal a failed/illegal determinization step → the iteration
        is abandoned (a determinization miss never breaks the search).
      • ``deadline_fn() -> bool`` — True when the per-decision wall-clock budget is spent (anytime stop).

    Returns ``{"tree": {path: ISNode}, "root": ISNode, "iterations": int, "policy": {opt: prob},
    "action": int, "value": float}`` — ``action`` is the most-visited root edge (the move to play),
    ``policy`` the root visit distribution (the valid distill target), ``value`` the root's mean value.

    The SHARED tree is the fix: every determinization descends the SAME nodes (keyed by action path),
    so UCB sees pooled statistics and the search commits to ONE action distribution per infoset — no
    strategy fusion. ``max_iterations`` (optional) caps iterations for tests / deterministic budgets.
    """
    if not root_legal:
        raise ValueError("run_ismcts called with empty root_legal")

    tree: dict = {(): ISNode()}  # root keyed by the empty action path
    iterations = 0
    root_leaf_sum = 0.0  # sum of first-probe root-leaf values (degenerate terminal-root iterations)
    root_leaf_n = 0

    while not deadline_fn():
        if max_iterations is not None and iterations >= max_iterations:
            break
        world = determinize_fn(iterations)
        if world is None:
            iterations += 1
            continue
        iterations += 1

        path_actions: list[int] = []  # option indices chosen from the root this descent
        path_stats: list[tuple] = []  # (node_key, action, legal) for backprop
        leaf_value = 0.0
        guard = 0  # depth guard (a TCG decision subtree is shallow; cap to avoid a pathological loop)
        while guard < 256:
            guard += 1
            node_key = tuple(path_actions)
            probe = search_fn(world, list(path_actions))
            if probe is None:  # determinization step failed → abandon this iteration cleanly
                path_stats = []
                break
            legal, prior, leaf_value, is_terminal = probe
            node = tree.get(node_key)
            if node is None:
                node = tree[node_key] = ISNode()
            if not node.prior and prior:
                node.prior = dict(prior)
            if is_terminal or not legal:
                # terminal/leaf reached: leaf_value is the value here (root frame). Stop; backprop it.
                # DEFENSIVE GUARD (fix-loop CYCLE 4, autopsy §28): if this is the FIRST probe — the
                # EMPTY-ROOT probe — the descent has no path_stats to backprop, so without this the
                # root would record ZERO visits. When that first-probe terminal recurs every iteration
                # (a deterministic root leaf), the tree stays permanently empty and recommended_action
                # falls to option index 0 on 100% of moves (the fatal regression: 2843/2843 zero-visit
                # roots). A genuinely terminal/leaf ROOT is a real (if degenerate) search result — count
                # it: record a root visit valued by its own leaf so the root is never starved. (A
                # correctly-abandoning seam returns None instead — handled above — so this fires only
                # for a truly terminal root position, not for a pre-frontier stall.)
                if not path_stats and not node_key:
                    if callable(leaf_value):
                        leaf_value = float(leaf_value())
                    node.visits += 1
                    root_leaf_sum += leaf_value
                    root_leaf_n += 1
                break
            # SELECTION over the SHARED node stats, restricted to options legal in THIS determinization.
            if not node.expanded:
                node.expanded = True
                a = ucb_select(node, legal, c_puct)  # first-visit expands an untried legal edge
                path_stats.append((node_key, a, list(legal)))
                path_actions.append(a)
                # EXPANSION: leaf_value at the CHILD is read on the next loop iteration's search_fn probe
                # of the child path — but to keep playouts O(depth) and value the freshly-expanded node,
                # we take the child's leaf value now via one more probe, then stop (classic expand+eval).
                child = search_fn(world, list(path_actions))
                if child is not None:
                    _clegal, _cprior, leaf_value, _cterm = child
                    ckey = tuple(path_actions)
                    cnode = tree.get(ckey)
                    if cnode is None:
                        cnode = tree[ckey] = ISNode()
                    if not cnode.prior and _cprior:
                        cnode.prior = dict(_cprior)
                break
            a = ucb_select(node, legal, c_puct)
            path_stats.append((node_key, a, list(legal)))
            path_actions.append(a)

        if path_stats:
            # LAZY-LEAF support: a search_fn may return leaf_value as a CALLABLE (a deferred
            # expensive evaluation, e.g. the imagination seam's terminal playout). Exactly ONE leaf
            # value is consumed per iteration — resolving here means only the consumed one runs,
            # never the intermediate probes'. Float-returning search_fns are unaffected.
            if callable(leaf_value):
                leaf_value = float(leaf_value())
            backpropagate(tree, path_stats, leaf_value)

    root = tree[()]
    policy = root_visit_distribution(root, root_legal)
    action = recommended_action(root, root_legal)
    # root mean value = visit-weighted mean Q over the legal root edges (the search's value estimate)
    tot = sum(root.edge_visits.get(a, 0) for a in root_legal)
    if tot:
        value = sum(root.q(a) * root.edge_visits.get(a, 0) for a in root_legal) / tot
    elif root_leaf_n:
        # no root EDGES were ever explored (every iteration was a degenerate terminal-root leaf) —
        # the search's value estimate is the mean of those root-leaf values (autopsy §28 guard).
        value = root_leaf_sum / root_leaf_n
    else:
        value = 0.0
    # CONC-04: publish the search effort here rather than leaving callers to monkeypatch this
    # function to observe it. Two adds; never stacks; nothing to restore.
    _ITER_STATS["moves"] += 1
    _ITER_STATS["iters"] += int(iterations)
    return {
        "tree": tree,
        "root": root,
        "iterations": iterations,
        "policy": policy,
        "action": action,
        "value": float(value),
    }
