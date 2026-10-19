#!/usr/bin/env python3
"""REAL-ENGINE smoke for the playout-leaf search — does it run, does it resolve, what does it cost?

The unit tests drive a fake engine on purpose (a real-engine unit test would skip in CI and prove
nothing). That leaves one thing unproven and it is the thing that matters before any A/B: whether
the search ACTUALLY WORKS on libcg, and what a decision costs in wall-clock against the 600 s bank.

Reports, per state: iterations, worlds, playouts resolved / capped, draws, chosen index and the
visit spread. A search that returns -1 (nothing resolved) or spends the whole budget on capped
playouts is broken, and this prints that rather than letting an A/B average it away.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

PEER = "<REDACTED_PATH>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="<REDACTED_PATH>")
    ap.add_argument("--gambit-root", default=PEER)
    ap.add_argument("--card", default="ruby03-v1.toml")
    ap.add_argument("--n-states", type=int, default=5)
    ap.add_argument("--budget", type=float, default=8.0)
    ap.add_argument("--iterations", type=int, default=64)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    for p in (a.gambit_root, os.path.join(a.gambit_root, "sdk")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TE_MLFLOW", "off")
    os.environ.setdefault("GAMBIT_FAST_DECODE", "1")

    # Load OUR module by PATH, not by package name: `agents` already resolves to the peer
    # worktree that owns the engine harness, so `agents.mcts_playout` would look for this file
    # over there and not find it. Importing by path keeps both trees usable at once.
    import importlib.util
    import tomllib

    import cg.api as A
    from agents.ruby03_agent import Ruby03Agent
    from cg.utils import to_dataclass
    from tools.oracle_label_pilot import load_states

    from tools import oracle_label_pairwise as mod
    here = os.path.dirname(os.path.abspath(__file__))
    _mp = os.path.join(os.path.dirname(here), "agents", "mcts_playout.py")
    _spec = importlib.util.spec_from_file_location("mcts_playout", _mp)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    search = _mod.search

    card = tomllib.load(open(os.path.join(a.gambit_root, "agents", a.card), "rb"))
    card.setdefault("search", {})["lookahead_k"] = 0
    agent = Ruby03Agent(card, seed=0)
    agent._load()

    states = load_states(a.states, a.n_states * 4)
    print(f"{'state':>6}{'opts':>6}{'iters':>7}{'worlds':>8}{'resolved':>10}{'capped':>8}"
          f"{'draws':>7}{'pick':>6}{'secs':>8}")

    costs, resolved_rates, picks = [], [], 0
    done = 0
    for i, (_k, _f, p) in enumerate(states):
        if done >= a.n_states:
            break
        obs = p["obs"]
        cur = obs["current"]
        yi = int(cur["yourIndex"])
        sel = obs.get("select") or {}
        n_opt = len(sel.get("option") or [])
        if n_opt < 2 or int(sel.get("maxCount", 1)) != 1:
            continue
        obs_dc = to_dataclass(obs, A.Observation)

        def sampler(_obs=obs, _yi=yi):
            w, _hit = mod._guessed_world(agent, _obs, _yi)
            return w

        # The candidate is ONE decision inside our turn; the rest of the turn is finished by OUR
        # policy, because that is how the position would really arise. The agent is bound here so
        # the search module itself stays engine- and agent-agnostic.
        def complete(api, sid, o, seat, picks, rng, _ag=agent):
            return mod._complete_turn(api, sid, o, seat, _ag, picks, rng)

        t0 = time.time()
        try:
            best, st = search(A, obs_dc, sampler, mod._fit_pick, our_seat=yi,
                              n_candidates=min(n_opt, 6), time_budget_s=a.budget,
                              max_iterations=a.iterations, complete_turn=complete,
                              workers=a.workers)
        except Exception as exc:                                   # noqa: BLE001
            print(f"{i:>6}{n_opt:>6}  FAILED: {type(exc).__name__}: {str(exc)[:70]}")
            continue
        dt = time.time() - t0
        done += 1
        rate = st.playouts_resolved / max(1, st.iterations)
        costs.append(dt)
        resolved_rates.append(rate)
        picks += int(best >= 0)
        # PRINT THE VISIT SPREAD. UCB concentrates samples on the contenders and abandons clear
        # losers — quoting "iterations / candidates" assumes the uniform allocation MCTS exists to
        # avoid, and understates how much evidence the chosen move actually has.
        vs = sorted(st.visits.values(), reverse=True)
        print(f"{i:>6}{n_opt:>6}{st.iterations:>7}{st.worlds:>8}{st.playouts_resolved:>10}"
              f"{st.playouts_capped:>8}{st.draws:>7}{best:>6}{dt:>8.1f}   visits={vs}")

    if not costs:
        raise SystemExit("no state produced a search — the harness is wrong, not the search")
    print(f"\nstates searched      {len(costs)}")
    print(f"returned a move      {picks}/{len(costs)}")
    print(f"playouts resolved    {statistics.fmean(resolved_rates):.1%} of iterations")
    print(f"cost per decision    mean {statistics.fmean(costs):.1f}s  max {max(costs):.1f}s")
    # The ship budget is a 600 s bank for a whole game (~60-80 of our decisions).
    print(f"implied game cost    ~{statistics.fmean(costs) * 70:.0f}s for 70 decisions "
          f"(bank 600s) → {'FITS' if statistics.fmean(costs) * 70 < 600 else 'DOES NOT FIT'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
