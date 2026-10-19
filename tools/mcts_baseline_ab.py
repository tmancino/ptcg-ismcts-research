#!/usr/bin/env python3
"""BASELINE A/B — playout-leaf MCTS against the policy prior, one variable, paired.

THE QUESTION: does searching beat just asking the net? The prior is the strongest component we have
(it beats every judge this line has built), so it is the control. The only difference between arms
is WHO PICKS at a single-select decision: the prior alone, or the prior's candidates ranked by
games played to a real terminal.

FOUR THINGS THIS HARNESS DOES BECAUSE THE FLEET LEARNED THEM THE HARD WAY TODAY:
  • DECKS COME FROM THE AGENT CARD. arena defaults both seats to sdk/deck.csv, which shares 4 of 60
    cards with the elite lists and carries none of our win-condition line — a 29-point instrument
    gap (board d9420307). Both decks are named explicitly and printed.
  • SEATS ALTERNATE. arena never side-swaps: p0 is always seat 0 and seat is worth ~25 points. Each
    pair of games plays the same matchup from both seats, so seat cancels in the paired delta.
  • PAIRED, NOT POOLED. Absolute win rates from this harness are NOT quotable (stale field, our own
    pilots). The delta is the result; everything else is context.
  • ONE PROCESS PER ARM, NEVER THREADS. libcg is not thread-safe — measured 2026-08-06, threads
    return corrupted payloads (board a4653015).

The search arm falls back to the prior's own pick when the search refuses (returns -1). That is a
DEGRADATION, counted and reported: an arm that silently fell back would be measuring the control.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time

PEER = "<REDACTED_PATH>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gambit-root", default=PEER)
    ap.add_argument("--card", default="ruby03-v1.toml")
    ap.add_argument("--opponent-card", default=None, help="default: mirror (same card)")
    ap.add_argument("--pairs", type=int, default=15, help="game PAIRS (each pair = both seats)")
    ap.add_argument("--budget", type=float, default=1.5, help="seconds per searched decision")
    ap.add_argument("--iterations", type=int, default=100000)
    ap.add_argument("--out", default="/tmp/mcts_baseline.json")
    ap.add_argument("--pair-offset", type=int, default=0,
                    help="which pair index this process runs — the shard key for process "
                         "parallelism. The engine hosts ONE game per process, so one game per "
                         "process is the shape it forces anyway; running 12 games serially on a "
                         "32-core box is the defect this flag exists to end.")
    a = ap.parse_args()

    for p in (a.gambit_root, os.path.join(a.gambit_root, "sdk")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TE_MLFLOW", "off")
    os.environ.setdefault("GAMBIT_FAST_DECODE", "1")

    import tomllib

    import cg.api as A
    from agents.ruby03_agent import Ruby03Agent
    from cg.api import to_observation_class
    from cg.game import battle_select, battle_start
    from cg.utils import to_dataclass
    from tools.oracle_label_turnend import _obs_to_dict

    from tools import oracle_label_pairwise as mod

    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "mcts_playout", os.path.join(os.path.dirname(here), "agents", "mcts_playout.py"))
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)

    card = tomllib.load(open(os.path.join(a.gambit_root, "agents", a.card), "rb"))
    card.setdefault("search", {})["lookahead_k"] = 0
    deck_src = (card.get("deck") or {}).get("source") or (card.get("deck") or {}).get("profile")
    print(f"deck (both seats, from the card): {deck_src}")

    import csv

    def read_deck(name):
        for base in (os.path.join(a.gambit_root, "agents", "decks", "extracted", f"{name}.csv"),
                     os.path.join(a.gambit_root, name or "")):
            if os.path.exists(base):
                out = []
                for row in csv.reader(open(base)):
                    for c in row:
                        if c.strip().isdigit():
                            out.append(int(c.strip()))
                if len(out) != 60:
                    raise SystemExit(f"{base}: {len(out)} cards, not 60")
                return out
        raise SystemExit(f"cannot find decklist for {name!r} — refusing to substitute another deck")

    deck = read_deck(deck_src)
    agent = Ruby03Agent(card, seed=0)
    agent._load()

    fallbacks = {"search": 0}
    worlds = {"ok": 0, "rejected": 0}
    decisions = {"search": 0, "prior": 0}
    search_secs: list = []

    def pick_prior(obs):
        decisions["prior"] += 1
        return agent._policy_pick(obs)

    def pick_search(obs, bank_left, taken):
        """Search when it is a single-select with a real choice; otherwise the prior decides."""
        sel = getattr(obs, "select", None)
        opts = list(getattr(sel, "option", None) or [])
        if (len(opts) < 2 or int(getattr(sel, "minCount", 1) or 1) != 1
                or int(getattr(sel, "maxCount", 1) or 1) != 1):
            return agent._policy_pick(obs)
        decisions["search"] += 1
        yi = int(obs.current.yourIndex)
        d = _obs_to_dict(obs)
        budget = mp.budget_for_decision(bank_left, taken, cap_s=a.budget)

        def sampler():
            w, _hit = mod._guessed_world(agent, d, yi)
            return w

        def complete(api, sid, o, seat, picks, rng):
            return mod._complete_turn(api, sid, o, seat, agent, picks, rng)

        t0 = time.time()
        try:
            best, st = mp.search(A, to_dataclass(d, A.Observation), sampler, mod._fit_pick,
                                 our_seat=yi, n_candidates=min(len(opts), 6),
                                 time_budget_s=budget, max_iterations=a.iterations,
                                 complete_turn=complete)
        except Exception:                                    # noqa: BLE001
            fallbacks["search"] += 1
            return agent._policy_pick(obs)
        search_secs.append(time.time() - t0)
        worlds["ok"] += st.worlds
        worlds["rejected"] += st.begin_failed
        if best < 0:                                          # search refused: COUNTED, not hidden
            fallbacks["search"] += 1
            return agent._policy_pick(obs)
        return [best]

    def play(search_seat: int | None, seed_i: int):
        """One game. `search_seat` is the seat the SEARCH arm pilots.

        The live loop speaks DICTS — battle_start/battle_select return the raw observation, not a
        dataclass. The pilots want the dataclass view, so it is converted per decision (the same
        pattern arena uses). Getting this wrong is silent: `obs.current` on a dict raises nothing
        useful, the loop exits, and the harness reports 0 games — which is exactly what it did.
        """
        obs, start = battle_start(deck, deck)
        if getattr(start, "errorPlayer", -1) >= 0:
            raise SystemExit(f"deck rejected by the engine (player {start.errorPlayer}) — "
                             "refusing to play with a deck the engine will not accept")
        bank = {0: 600.0, 1: 600.0}
        taken = {0: 0, 1: 0}
        _rng = __import__("random").Random(1234 + seed_i)
        steps = 0
        while steps < 20000:
            if obs["current"]["result"] >= 0:
                return int(obs["current"]["result"])
            seat = int(obs["current"]["yourIndex"])
            view = to_observation_class(obs)
            t0 = time.time()
            if search_seat is not None and seat == search_seat:
                pick = pick_search(view, bank[seat], taken[seat])
            else:
                pick = pick_prior(view)
            bank[seat] -= time.time() - t0
            taken[seat] += 1
            # the engine holds the live game internally — battle_select takes ONLY the selection
            # (which is also why one process can host exactly one game at a time)
            # COERCE THROUGH THE CONTRACT, not by hand. _fit_pick is the harness's own legality
            # coercion (distinct in-range indices, length inside min/maxCount). My first version
            # cast to int and passed [0] as a fallback, which the engine rejected with IndexError
            # on a multi-select — a hand-rolled fallback that is not contract-legal is just a
            # different illegal move.
            pick = mod._fit_pick(pick, view.select, _rng)
            if not pick:
                return None                      # cannot form a legal pick: abandon, never guess
            obs = battle_select([int(x) for x in pick])
            steps += 1
        return None

    print(f"{a.pairs} pairs = {a.pairs * 2} games; search budget {a.budget}s/decision")
    wins = {"search": 0, "prior": 0, "draw": 0}
    played = 0
    for i in range(a.pair_offset, a.pair_offset + a.pairs):
        for seat in (0, 1):                                   # SEAT ALTERNATION: both sides
            r = play(search_seat=seat, seed_i=i)
            if r is None:
                continue
            played += 1
            if r == 2:
                wins["draw"] += 1
            elif r == seat:
                wins["search"] += 1
            else:
                wins["prior"] += 1
        print(f"  pair {i + 1}/{a.pairs}: search {wins['search']} / prior {wins['prior']} / "
              f"draw {wins['draw']}  ({played} games)", flush=True)

    n = wins["search"] + wins["prior"]
    rate = wins["search"] / n if n else None
    out = {"games": played, "search_wins": wins["search"], "prior_wins": wins["prior"],
           "draws": wins["draw"], "search_winrate_excl_draws": rate,
           "searched_decisions": decisions["search"], "prior_decisions": decisions["prior"],
           "search_fallbacks": fallbacks["search"],
           "worlds_accepted": worlds["ok"], "worlds_rejected": worlds["rejected"],
           "world_reject_rate": round(worlds["rejected"] / max(1, worlds["ok"] + worlds["rejected"]), 4),
           "mean_search_s": round(statistics.fmean(search_secs), 2) if search_secs else None,
           "budget_s": a.budget, "deck": deck_src,
           "caveats": ["paired by seat alternation; absolute win rates NOT quotable",
                       "single process — libcg is not thread-safe",
                       "exact CRN impossible on this engine: engine dice are unseeded"]}
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\ngames {played} | search {wins['search']} prior {wins['prior']} draw {wins['draw']}")
    if rate is not None:
        print(f"search win rate (excl. draws): {rate:.1%}")
    print(f"searched decisions {decisions['search']} | fallbacks {fallbacks['search']} "
          f"| mean search {out['mean_search_s']}s")
    print(f"worlds accepted {worlds['ok']} rejected {worlds['rejected']} "
          f"({out['world_reject_rate']:.1%}) — a rejected world is a wasted iteration and, if "
          f"uneven across candidates, a biased rank")
    print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
