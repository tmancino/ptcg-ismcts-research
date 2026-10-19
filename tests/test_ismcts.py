"""Tests for REAL Information-Set MCTS (``agents.ismcts``) — the fix for the PIMC defect (GAP #1).

ALL ENGINE-FREE (no ``cg`` / no ``libcg.so``) — they run on arm64. The engine drive is INJECTED as a
fake ``search_fn`` (the node_research / oracle_eval injection pattern), so the IS-MCTS tree bookkeeping,
the SHARED-statistics-across-determinizations property, the availability-aware UCB, and — the headline —
the **action-divergence-vs-PIMC** demonstration on a constructed strategy-fusion position are all
exercised without the x86-64 engine.

Run:
    cd DIVISIONS/PUZZLES/GAMBIT && PYTHONPATH=sdk:. python3 -m pytest tests/gambit/test_ismcts.py -q
"""

import os
import sys

GAMBIT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if GAMBIT not in sys.path:
    sys.path.insert(0, GAMBIT)

from agents import ismcts as M  # noqa: E402 — pure module, imports without cg/torch

# ════════════════════════════════════════════════════════════════════════════════════════════════
#  ISNode / UCB / backprop — pure bookkeeping
# ════════════════════════════════════════════════════════════════════════════════════════════════


def test_ucb_select_prefers_untried_legal_edge_first():
    node = M.ISNode(prior={0: 0.1, 1: 0.9, 2: 0.5})
    # nothing visited yet → an untried legal edge is selected, highest-prior first
    assert M.ucb_select(node, [0, 1, 2]) == 1
    # mark 1 visited; next untried is the higher-prior of {0,2} → 2
    node.edge_visits[1] = 1
    assert M.ucb_select(node, [0, 1, 2]) == 2


def test_ucb_select_only_ranges_over_legal_in_this_determinization():
    """The SO-ISMCTS subset rule: UCB only considers options LEGAL in the current determinization,
    even though statistics are shared. Option 5 has huge value but is not legal here → never chosen."""
    node = M.ISNode()
    node.edge_visits = {0: 10, 1: 10, 5: 1}
    node.edge_value = {0: 1.0, 1: 9.0, 5: 100.0}  # 5 looks amazing but is illegal this world
    node.edge_avail = {0: 20, 1: 20, 5: 1}
    node.prior = {0: 0.3, 1: 0.3, 5: 0.4}
    chosen = M.ucb_select(node, [0, 1])  # 5 not offered → must pick among the legal pair
    assert chosen in (0, 1)
    # with equal visits/avail, the higher-Q legal edge (1: Q=0.9) beats (0: Q=0.1)
    assert chosen == 1


def test_backpropagate_shares_stats_and_bumps_availability():
    tree = {(): M.ISNode(), (0,): M.ISNode()}
    path = [((), 0, [0, 1, 2]), ((0,), 1, [1, 2])]
    M.backpropagate(tree, path, leaf_value=1.0)
    root = tree[()]
    assert root.visits == 1
    assert root.edge_visits[0] == 1
    assert root.edge_value[0] == 1.0
    # EVERY legal sibling at the root got an availability bump (Cowling), not just the chosen edge
    assert root.edge_avail == {0: 1, 1: 1, 2: 1}
    child = tree[(0,)]
    assert child.edge_visits[1] == 1 and child.edge_avail == {1: 1, 2: 1}


def test_recommended_action_is_most_visited_robust_child():
    root = M.ISNode()
    root.edge_visits = {0: 5, 1: 30, 2: 12}
    root.edge_value = {0: 5.0, 1: 3.0, 2: 12.0}
    # most-visited wins even though edge 2 has higher mean value — robust child, not max-value
    assert M.recommended_action(root, [0, 1, 2]) == 1


def test_root_visit_distribution_normalizes_and_handles_empty():
    root = M.ISNode()
    root.edge_visits = {0: 1, 1: 3}
    dist = M.root_visit_distribution(root, [0, 1])
    assert abs(sum(dist.values()) - 1.0) < 1e-9
    assert dist[1] > dist[0]
    # an un-searched root → uniform over legal (never empty / never crashes)
    empty = M.root_visit_distribution(M.ISNode(), [0, 1, 2, 3])
    assert all(abs(p - 0.25) < 1e-9 for p in empty.values())


# ════════════════════════════════════════════════════════════════════════════════════════════════
#  run_ismcts — the shared-tree driver with an injected fake engine
# ════════════════════════════════════════════════════════════════════════════════════════════════


def _budget(n):
    """A deadline_fn that returns False n times then True forever (deterministic iteration budget)."""
    state = {"i": 0}

    def deadline():
        state["i"] += 1
        return state["i"] > n

    return deadline


def test_run_ismcts_builds_a_shared_tree_and_picks_best():
    """A simple one-ply world: root offers options 0,1,2; option 1 is genuinely best in EVERY
    determinization (value +1), the others 0/−1. Real IS-MCTS should concentrate root visits on 1."""

    def determinize_fn(_it):
        return {"id": _it}

    def search_fn(_world, path):
        # one-ply: at the root (path empty) offer 3 options; after one action it's terminal with a
        # value that depends ONLY on the chosen option (no hidden-info dependence) → IS-MCTS == PIMC here.
        if not path:
            return ([0, 1, 2], {0: 0.33, 1: 0.34, 2: 0.33}, 0.0, False)
        a = path[0]
        val = {0: 0.0, 1: 1.0, 2: -1.0}[a]
        return ([], {}, val, True)

    out = M.run_ismcts(
        root_legal=[0, 1, 2],
        determinize_fn=determinize_fn,
        search_fn=search_fn,
        deadline_fn=_budget(60),
    )
    assert out["action"] == 1  # the universally-best option wins the root visit race
    assert out["policy"][1] == max(out["policy"].values())
    assert abs(sum(out["policy"].values()) - 1.0) < 1e-9
    # the tree is SHARED: the root node accumulated visits across all determinizations
    assert out["root"].visits >= 1
    assert () in out["tree"]


def test_run_ismcts_is_anytime_returns_best_so_far_under_budget():
    """Stopping at the deadline still returns a valid action + normalized policy (anytime contract)."""

    def search_fn(_w, path):
        if not path:
            return ([0, 1], {0: 0.5, 1: 0.5}, 0.0, False)
        return ([], {}, 1.0 if path[0] == 0 else 0.0, True)

    out = M.run_ismcts(
        root_legal=[0, 1],
        determinize_fn=lambda it: {"id": it},
        search_fn=search_fn,
        deadline_fn=_budget(3),  # only a few iterations
    )
    assert out["action"] in (0, 1)
    assert out["iterations"] <= 4
    assert abs(sum(out["policy"].values()) - 1.0) < 1e-9


def test_run_ismcts_survives_determinization_miss():
    """A determinize_fn that sometimes returns None (a belief miss) must not break the search — the
    surviving iterations still build a tree and pick an action."""

    def determinize_fn(it):
        return None if it % 2 == 0 else {"id": it}

    def search_fn(_w, path):
        if not path:
            return ([0, 1], {0: 0.5, 1: 0.5}, 0.0, False)
        return ([], {}, 1.0 if path[0] == 1 else 0.0, True)

    out = M.run_ismcts(
        root_legal=[0, 1],
        determinize_fn=determinize_fn,
        search_fn=search_fn,
        deadline_fn=_budget(40),
    )
    assert out["action"] == 1  # the surviving (odd-iteration) searches still found the best edge


def test_run_ismcts_survives_search_fn_miss():
    """A search_fn that returns None on some determinizations (an engine step miss) abandons THAT
    iteration cleanly and never corrupts the shared tree."""

    def search_fn(world, path):
        if world["id"] % 3 == 0:
            return None  # this determinization's engine step failed
        if not path:
            return ([0, 1], {0: 0.5, 1: 0.5}, 0.0, False)
        return ([], {}, 1.0 if path[0] == 0 else 0.0, True)

    out = M.run_ismcts(
        root_legal=[0, 1],
        determinize_fn=lambda it: {"id": it},
        search_fn=search_fn,
        deadline_fn=_budget(60),
    )
    assert out["action"] == 0
    assert abs(sum(out["policy"].values()) - 1.0) < 1e-9


# ════════════════════════════════════════════════════════════════════════════════════════════════
#  THE HEADLINE: IS-MCTS diverges from PIMC on a constructed STRATEGY-FUSION position
# ════════════════════════════════════════════════════════════════════════════════════════════════


def _pimc_pick(root_legal, determinizations, search_fn):
    """Reference PIMC: for each candidate action, average the leaf value over D determinizations,
    then argmax_a mean_d V(a, det_d). This is EXACTLY what CynthiaV1._evaluate does (sample D worlds,
    perfect-info-solve each independently, average per-action values, pick the best mean) — reproduced
    here engine-free so the test can show IS-MCTS picks a DIFFERENT action on a fusion position."""
    best_a, best_mean = root_legal[0], -float("inf")
    for a in root_legal:
        vals = []
        for d in range(determinizations):
            world = {"id": d}
            # PIMC perfect-info-solves THIS world: it takes action a then plays the rest of the world
            # OPTIMALLY KNOWING the hidden info — modeled by search_fn's terminal value for (a, world).
            probe = search_fn(world, [a])
            if probe is None:
                continue
            _legal, _prior, val, _term = probe
            vals.append(val)
        mean = sum(vals) / len(vals) if vals else -float("inf")
        if mean > best_mean:
            best_mean, best_a = mean, a
    return best_a


def test_ismcts_diverges_from_pimc_on_strategy_fusion_position():
    """THE WHOLE POINT (GAP #1). A constructed hidden-info position with TWO equiprobable worlds:

      • World A (50%): option SAFE → +0.5 ; option GAMBLE → +1.0 ; option OTHER → 0.0
      • World B (50%): option SAFE → +0.5 ; option GAMBLE → −1.0 ; option OTHER → 0.0

    GAMBLE only pays off if you KNOW you are in World A. Its TRUE expected value (what a non-clairvoyant
    player gets, committing one move across both worlds) is (1.0 + −1.0)/2 = 0.0 < SAFE's 0.5 — so the
    correct, non-cheating choice is SAFE. The strategy-fusion pathology (Long 2010): a clairvoyant
    perfect-info solver (PIMC) is allowed to "play GAMBLE in World A and ESCAPE to the fallback in World
    B", then FUSE the best-per-world outcomes — so PIMC scores GAMBLE as (1.0 + 0.6)/2 = 0.8 > SAFE's
    0.5 and is lured onto the info-exploiting line. (The World-B fallback is 0.6 here, a line only a
    clairvoyant could pick.) IS-MCTS shares ONE infoset node for GAMBLE across both worlds, so it cannot
    fuse: its backed-up Q is GAMBLE's TRUE cross-world mean (~0.0) and it stays on SAFE. The two pick
    DIFFERENTLY — that divergence is the whole point of GAP #1.
    """
    SAFE, GAMBLE, OTHER = 0, 1, 2
    root_legal = [SAFE, GAMBLE, OTHER]

    # IS-MCTS search_fn: a single-observer leaf eval. The determinization (world A/B by parity) sets the
    # GAMBLE payoff; SAFE/OTHER are world-independent. Crucially IS-MCTS shares ONE node for GAMBLE
    # across both worlds → its backed-up Q is the TRUE mean over worlds it actually sampled.
    def is_search_fn(world, path):
        world_a = (world["id"] % 2 == 0)
        if not path:
            return (root_legal, {SAFE: 0.34, GAMBLE: 0.33, OTHER: 0.33}, 0.0, False)
        a = path[0]
        if a == SAFE:
            val = 0.5
        elif a == OTHER:
            val = 0.0
        else:  # GAMBLE: +1 in world A, −1 in world B (info-dependent)
            val = 1.0 if world_a else -1.0
        return ([], {}, val, True)

    # PIMC search_fn: the CLAIRVOYANT solve — in each world it returns the value of the line a
    # clairvoyant would take for action a. For GAMBLE that is max(payoff, fallback) per world: in world B
    # the clairvoyant, knowing GAMBLE busts, "wouldn't have committed" → it fuses to the 0.0 fallback.
    # This is the strategy-fusion overvaluation PIMC commits (Long 2010).
    def pimc_search_fn(world, path):
        world_a = (world["id"] % 2 == 0)
        a = path[0]
        if a == SAFE:
            val = 0.5
        elif a == OTHER:
            val = 0.0
        else:  # GAMBLE under clairvoyance: +1 in A, but in B a clairvoyant escapes to 0.6 (FUSION) →
            # fused mean (1.0 + 0.6)/2 = 0.8 > SAFE 0.5, so PIMC is lured onto the info-exploiting line.
            val = 1.0 if world_a else 0.6
        return ([], {}, val, True)

    pimc_action = _pimc_pick(root_legal, determinizations=50, search_fn=pimc_search_fn)

    out = M.run_ismcts(
        root_legal=root_legal,
        determinize_fn=lambda it: {"id": it},
        search_fn=is_search_fn,
        deadline_fn=_budget(400),
    )
    ismcts_action = out["action"]

    # PIMC is lured onto the info-exploiting GAMBLE (clairvoyant fusion overvalues it);
    # IS-MCTS, forbidden to fuse, commits GAMBLE's TRUE cross-world mean and stays on SAFE.
    assert pimc_action == GAMBLE, f"expected PIMC to fuse onto GAMBLE, got {pimc_action}"
    assert ismcts_action == SAFE, f"expected IS-MCTS to avoid the fusion trap, got {ismcts_action}"
    assert ismcts_action != pimc_action  # the headline: info-set sharing CHANGES the chosen action


# ════════════════════════════════════════════════════════════════════════════════════════════════
#  CYCLE-4 REGRESSION GUARD (fix-loop #4, autopsy §28): the FATAL search regression — a first-probe
#  terminal/leaf at the EMPTY ROOT must still record a root visit, so `recommended_action` is not
#  starved down to its tie-break default (option index 0). Root-caused in
#  lines/lk/search_policy.py (the pre-frontier stuck-node leaf fabricated `is_terminal=True` at the
#  root), but the LAST-LINE defensive guard lives HERE: even a legitimately-terminal root must be
#  counted, never leave the tree empty. Pure — engine-free.
# ════════════════════════════════════════════════════════════════════════════════════════════════
def test_first_probe_terminal_at_root_records_a_root_visit():
    """RED before the guard: a search_fn that returns a terminal leaf on the FIRST probe of every
    iteration (the empty-root probe) left the root with ZERO visits — `run_ismcts` broke with empty
    path_stats and never backpropagated — so `recommended_action` fell to the all-zero tie-break
    (option index 0) on 100% of moves (autopsy §28 trace: 2843/2843 zero-visit roots). The guard:
    a first-probe terminal at the root still records a root visit valued by its leaf."""
    def terminal_root_search_fn(world, path):
        # every iteration: the root probe is immediately terminal (the fabricated-terminal shape)
        return ([], {}, 0.5, True)

    out = M.run_ismcts(
        root_legal=[0, 1, 2],
        determinize_fn=lambda it: {"id": it},
        search_fn=terminal_root_search_fn,
        deadline_fn=_budget(50),
    )
    root = out["root"]
    assert root.visits > 0, (
        f"a first-probe terminal at the empty root recorded ZERO visits — the fatal §28 regression "
        f"(tree permanently empty → recommended_action returns index-0 on every move). root={root!r}")
    # its own leaf value is the search's value estimate (nothing else was explored)
    assert abs(out["value"] - 0.5) < 1e-9, f"root value should carry the terminal leaf, got {out['value']}"


def test_abandoning_stall_does_not_starve_root_when_frontier_reachable():
    """The correct seam contract (autopsy §28 fix #1): a PRE-FRONTIER replay stall ABANDONS the
    iteration (`search_fn` returns None) rather than fabricating a terminal. When only SOME
    determinizations stall and the rest reach the real branch frontier, the root must accrue visits
    from the reaching iterations and recommend a searched (non-forced-index-0) move — exactly the
    pre-regression (fix1-era) behavior of 0% zero-visit roots."""
    def stall_then_frontier_search_fn(world, path):
        # odd iterations stall pre-frontier (abandon); even iterations reach a real 3-way branch,
        # where option 2 is the strong line. The root must end up preferring 2, never index-0.
        if world["id"] % 2 == 1:
            return None  # pre-frontier stall → abandon (NOT a fabricated terminal)
        if not path:
            return ([0, 1, 2], {0: 0.1, 1: 0.1, 2: 0.8}, 0.0, False)
        return ([], {}, (1.0 if path[0] == 2 else -0.5), True)

    out = M.run_ismcts(
        root_legal=[0, 1, 2],
        determinize_fn=lambda it: {"id": it},
        search_fn=stall_then_frontier_search_fn,
        deadline_fn=_budget(400),
    )
    root = out["root"]
    assert root.visits > 0, "abandoning the stalled iterations must NOT starve the root of visits"
    assert out["action"] == 2, (
        f"search must recommend the strong searched line (2), not the tie-break index-0 default, "
        f"got {out['action']} with edge_visits={root.edge_visits}")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {e!r}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
