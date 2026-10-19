#!/usr/bin/env python3
"""TREE MCTS vs the policy prior — our own net driving the search, end to end.

WHAT CHANGED FROM `mcts_baseline_ab.py`. That harness drove a flat root bandit whose playouts were
piloted by a rule bot, and it lost 2-10. Two defects, both mine:
  • it was not MCTS — no tree, no reuse, no prior, full price every iteration;
  • the pilot was WEAKER THAN THE THING IT WAS RANKING, so a good move that needs a good follow-up
    was scored by a player who cannot give one.
This harness uses the tree and pilots with OUR NET everywhere.

ONE NET CALL DOES BOTH JOBS. The net already returns (value, policy) from a single forward, so
expansion (priors) and evaluation (value) cost one call, not two. Measured on the pod: the forward
is 0.85 ms of a 5.96 ms `_policy_pick` — the other 5.1 ms is scaffolding rebuilt every call, so
the cheap parts are cached below and the STATEFUL part is not.

WHAT IS CACHED, AND WHY THE REST IS NOT. `default_categories(deck_ids)` is a pure function of the
decklist, so it is computed once. `OwnZoneTracker` is NOT reused: it carries cross-decision state,
and sharing one across hypothetical boards is precisely the contamination the agent's "throwaway
adapter" comment exists to prevent. Saving 3 ms is not worth letting one branch's imagined actions
change what the next branch is scored on.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time

PEER = "<REDACTED_PATH>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gambit-root", default=PEER)
    ap.add_argument("--card", default="ruby03-v1.toml")
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--pair-offset", type=int, default=0)
    ap.add_argument("--budget", type=float, default=5.0, help="seconds per searched decision")
    ap.add_argument("--iterations", type=int, default=100000)
    ap.add_argument("--rollout-depth", type=int, default=0,
                    help="0 = play the leaf to a REAL terminal; >0 = truncate and read the value "
                         "head. Truncation is what makes a net-piloted leaf affordable.")
    ap.add_argument("--c-puct", type=float, default=1.4)
    ap.add_argument("--reuse-decay", type=float, default=1.0,
                    help="Scale the COUNTS AND VALUES carried across a move, keeping the tree's "
                         "structure and priors. 1.0 = keep everything (right for a terminal leaf); "
                         "0.0 = keep the shape, forget every estimate (right for a truncated leaf). "
                         "Measured: truncated+full-reuse 16.7%%, terminal+full-reuse 45.8%%, "
                         "truncated+no-reuse 45.8%% on matched seeds — the COMBINATION is the fault, "
                         "so this decays what rots and keeps what does not.")
    ap.add_argument("--no-reuse", action="store_true",
                    help="Throw the tree away between moves. Nodes store an action INDEX, but every "
                         "search resamples the hidden cards, so the option list at a point in an "
                         "imagined world need not match the real game's list at that same point. "
                         "Carried visits would then be labelled against a DIFFERENT ordering — "
                         "importing wrong knowledge rather than reusing right knowledge. This flag "
                         "measures that instead of assuming it either way.")
    ap.add_argument("--net-dir", default=None,
                    help="Override the card's checkpoint for BOTH arms. 052153's z-trained value "
                         "head ships as a whole net whose TRUNK differs from our card's by up to "
                         "7.4 per weight, so the 1,803 value params cannot be transplanted onto "
                         "our trunk — the head was fit to different features. Running their whole "
                         "checkpoint on both seats keeps the experiment at ONE variable "
                         "(search on/off) instead of silently changing the prior too.")
    ap.add_argument("--out", default="/tmp/mcts_tree_ab.json")
    a = ap.parse_args()

    for p in (a.gambit_root, os.path.join(a.gambit_root, "sdk")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TE_MLFLOW", "off")
    os.environ.setdefault("GAMBIT_FAST_DECODE", "1")

    import tomllib

    import cg.api as A
    import training.features as F
    from agents.own_zone_tracker import OwnZoneTracker, default_categories
    from agents.ruby03_adapter import Ruby03Adapter
    from agents.ruby03_agent import Ruby03Agent
    from agents.ruby03_belief_provider import V2BeliefProvider
    from cg.api import to_observation_class
    from cg.game import battle_select, battle_start
    from cg.utils import to_dataclass
    from tools.oracle_label_turnend import _obs_to_dict

    from tools import oracle_label_pairwise as mod

    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "mcts_tree", os.path.join(os.path.dirname(here), "agents", "mcts_tree.py"))
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)

    card = tomllib.load(open(os.path.join(a.gambit_root, "agents", a.card), "rb"))
    card.setdefault("search", {})["lookahead_k"] = 0
    if a.net_dir:
        card.setdefault("net", {})["checkpoint"] = a.net_dir
        print(f"net (BOTH arms): {a.net_dir}")
    deck_src = (card.get("deck") or {}).get("source") or (card.get("deck") or {}).get("profile")
    path = os.path.join(a.gambit_root, "agents", "decks", "extracted", f"{deck_src}.csv")
    deck = [int(c.strip()) for row in csv.reader(open(path)) for c in row if c.strip().isdigit()]
    if len(deck) != 60:
        raise SystemExit(f"{path}: {len(deck)} cards, not 60 — refusing to substitute another deck")
    print(f"deck (both seats, from the card): {deck_src}")

    agent = Ruby03Agent(card, seed=0)
    agent._load()
    torch = agent._torch
    CATS = default_categories(agent.deck_ids)          # pure function of the decklist: cache it

    counters = {"evals": 0, "eval_fail": 0}

    def evaluate(obs):
        """(priors over the option list, value from the CURRENT MOVER's seat) in ONE forward."""
        sel = obs.select
        opts = list(sel.option or [])
        n = len(opts)
        if n == 0:
            raise ValueError("no options to evaluate")
        seat = int(obs.current.yourIndex or 0)
        probe = Ruby03Adapter(agent.prof, agent.deck_ids,
                              V2BeliefProvider(agent.prof, agent.deck_ids),
                              OwnZoneTracker(agent.deck_ids, categories=CATS, seat=seat))
        dense, words = probe.encode(obs)
        acts = F.enumerate_actions(obs)
        cand = F.encode_actions(obs, acts)
        t = torch.as_tensor
        v, p = agent._net(
            t(list(words.index), dtype=torch.long), t(list(words.value), dtype=torch.float),
            t(list(words.offset), dtype=torch.long),
            t(list(cand.index), dtype=torch.long), t(list(cand.value), dtype=torch.float),
            t(list(cand.offset), dtype=torch.long),
            dense=t([dense], dtype=torch.float),
            rho=t([[agent._rho(obs)]], dtype=torch.float),
            word_card_ids=t([list(getattr(words, "card_ids", None) or [-1] * 26)],
                            dtype=torch.long),
            action_card_ids=t([list(getattr(cand, "card_ids", None) or [-1] * max(1, len(acts)))],
                              dtype=torch.long))
        logits = p.view(-1).tolist()[:n]
        m = max(logits)
        ex = [math.exp(x - m) for x in logits]
        s = sum(ex) or 1.0
        counters["evals"] += 1
        # The value head speaks from the seat that is MOVING. mcts_tree keeps one frame of
        # reference (our seat), so flip it here rather than inside the tree — the seat-inversion
        # defect (board c598468d) came from letting that flip live in two places.
        val = float(v.view(-1)[0])
        return [e / s for e in ex], (val if seat == evaluate.our_seat else -val)

    evaluate.our_seat = 0

    stats_acc = {"iterations": 0, "reused": 0, "expansions": 0, "depth": 0, "searches": 0,
                 "terminal": 0, "value": 0, "none": 0, "step_failed": 0, "why": None}
    fallbacks = {"search": 0}
    decisions = {"search": 0, "prior": 0}
    search_secs: list = []

    def play(search_seat: int, seed_i: int):
        obs, start = battle_start(deck, deck)
        if getattr(start, "errorPlayer", -1) >= 0:
            raise SystemExit(f"deck rejected by the engine (player {start.errorPlayer})")
        rng = random.Random(1234 + seed_i)
        evaluate.our_seat = search_seat
        tree = mt.MCTS(A, mod._fit_pick, evaluate, agent._policy_pick, our_seat=search_seat,
                       c_puct=a.c_puct, rollout_depth=a.rollout_depth, seed=seed_i)
        bank, taken, steps = 600.0, 0, 0
        while steps < 20000:
            if obs["current"]["result"] >= 0:
                return int(obs["current"]["result"])
            seat = int(obs["current"]["yourIndex"])
            view = to_observation_class(obs)
            sel = view.select
            opts = list(getattr(sel, "option", None) or [])
            single = (len(opts) >= 2 and int(getattr(sel, "minCount", 1) or 1) == 1
                      and int(getattr(sel, "maxCount", 1) or 1) == 1)

            t0 = time.time()
            if seat == search_seat and single:
                decisions["search"] += 1
                d = _obs_to_dict(view)
                budget = min(a.budget, max(1.0, bank / max(1, 70 - taken)))

                def sampler(_d=d, _s=seat):
                    w, _hit = mod._guessed_world(agent, _d, _s)
                    return w

                best, st = tree.run(to_dataclass(d, A.Observation), sampler,
                                    time_budget_s=budget, max_iterations=a.iterations)
                search_secs.append(time.time() - t0)
                stats_acc["searches"] += 1
                stats_acc["iterations"] += st.iterations
                stats_acc["reused"] += st.reused_N
                stats_acc["expansions"] += st.expansions
                stats_acc["depth"] = max(stats_acc["depth"], st.max_depth)
                stats_acc["terminal"] += st.evals_terminal
                stats_acc["value"] += st.evals_value
                stats_acc["none"] += st.evals_none
                stats_acc["step_failed"] += st.step_failed
                if not stats_acc["why"]:
                    stats_acc["why"] = st.step_failed_why
                if best < 0:
                    fallbacks["search"] += 1        # COUNTED: a silent fallback measures the control
                    pick = agent._policy_pick(view)
                else:
                    pick = [best]
            else:
                decisions["prior"] += 1
                pick = agent._policy_pick(view)
            bank -= time.time() - t0
            taken += 1

            pick = mod._fit_pick(pick, sel, rng)
            if not pick:
                return None
            # KEEP THE SUBTREE under what was actually played — ours AND theirs. A tree advanced
            # only on our own moves would be misaligned with the game by the opponent's reply, and
            # every reused statistic after that would describe a different position.
            if a.no_reuse:
                tree.root = mt.Node(seat=search_seat)      # forget everything: the control
            else:
                tree.advance(int(pick[0]) if len(pick) == 1 else -1,
                             value_decay=a.reuse_decay)
            obs = battle_select([int(x) for x in pick])
            steps += 1
        return None

    print(f"{a.pairs} pairs = {a.pairs * 2} games | budget {a.budget}s | "
          f"rollout_depth {a.rollout_depth} ({'full playout' if a.rollout_depth == 0 else 'truncated + value head'})")
    wins = {"search": 0, "prior": 0, "draw": 0}
    played = 0
    for i in range(a.pair_offset, a.pair_offset + a.pairs):
        for seat in (0, 1):                     # SEAT ALTERNATION: arena never side-swaps, ~25 pts
            r = play(search_seat=seat, seed_i=i)
            if r is None:
                continue
            played += 1
            wins["draw" if r == 2 else ("search" if r == seat else "prior")] += 1
        print(f"  pair {i + 1}: search {wins['search']} / prior {wins['prior']} / "
              f"draw {wins['draw']}  ({played} games)", flush=True)

    n = wins["search"] + wins["prior"]
    s = stats_acc
    out = {"games": played, **{f"{k}_wins" if k != "draw" else "draws": v for k, v in wins.items()},
           "search_winrate_excl_draws": (wins["search"] / n if n else None),
           "searched_decisions": decisions["search"], "prior_decisions": decisions["prior"],
           "search_fallbacks": fallbacks["search"],
           "iterations_per_search": round(s["iterations"] / max(1, s["searches"]), 1),
           "reused_visits_per_search": round(s["reused"] / max(1, s["searches"]), 1),
           "expansions": s["expansions"], "max_tree_depth": s["depth"],
           "leaf_terminal": s["terminal"], "leaf_value": s["value"], "leaf_unresolved": s["none"],
           "engine_refused_step": s["step_failed"], "engine_refusal_reason": s["why"],
           "net_evals": counters["evals"],
           "mean_search_s": round(statistics.fmean(search_secs), 2) if search_secs else None,
           "budget_s": a.budget, "rollout_depth": a.rollout_depth, "deck": deck_src,
           "net_dir": a.net_dir, "reuse": (not a.no_reuse), "reuse_decay": a.reuse_decay,
           "caveats": ["paired by seat alternation; absolute win rates NOT quotable",
                       "single process — libcg is not thread-safe",
                       "exact CRN impossible: engine dice are unseeded"]}
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\ngames {played} | search {wins['search']} prior {wins['prior']} draw {wins['draw']}")
    if n:
        print(f"search win rate (excl. draws): {wins['search'] / n:.1%}")
    print(f"iterations/search {out['iterations_per_search']} | REUSED visits/search "
          f"{out['reused_visits_per_search']} | max depth {s['depth']} | fallbacks {fallbacks['search']}")
    print(f"engine refused a step {s['step_failed']}x | first reason: {s['why']}")
    print(f"leaves: terminal {s['terminal']} value {s['value']} unresolved {s['none']} | "
          f"net evals {counters['evals']} | mean search {out['mean_search_s']}s")
    print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
