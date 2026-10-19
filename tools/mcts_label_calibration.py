#!/usr/bin/env python3
"""LABEL-QUALITY CALIBRATION — how many playouts does a usable training label need?

WHY THIS RUNS BEFORE THE FLYWHEEL SPENDS ANYTHING. The flywheel distils the search's root VISIT
DISTRIBUTION back into the net. That only teaches something if the distribution carries evidence.
Measured at ship settings on 2026-08-07, the search completes **8-23 playouts per decision** — with
~8 candidate moves that is roughly two visits each, and PUCT with two visits per arm is mostly the
prior it was seeded with. Distilling that is the net learning its own opinion, which is the
self-imitation collapse the standing rule forbids.

Nobody has measured where the label becomes real. That number sets the ENTIRE compute budget of the
flywheel: at ~150 ms per terminal playout, 50 playouts/label is a day of two pods for 50k labels and
400 playouts/label is three weeks. So the cheapest possible experiment is also the one that decides
everything, and it costs CPU hours and zero ladder slots.

WHAT IT MEASURES. For each position, the SAME state is searched at every budget in a ladder, and each
cheap budget is scored against the richest one as the reference:
  * top-1 agreement — does the cheap label pick the same move?
  * total-variation distance — is the whole distribution close, not just its argmax?
  * NET-PRIOR agreement — THE FLOOR, and the number that matters most. If an 18-playout search
    agrees with the raw net 95% of the time, the label is the net's own opinion wearing a search's
    clothes, and no amount of it will teach the net anything.

The trajectory advances on the REFERENCE budget's pick, so positions are drawn from the strongest
teacher's own distribution — the distribution the corpus would actually have.

MECHANISM FIRST (division rule): this is the "prove the lever can move a game before spending games"
check applied to labels rather than to play. The 98 mined rules and the dead leaf callback both cost
full programmes that a read of the traces would have prevented.

    # collect (parallel; every position flushed on completion)
    python tools/mcts_label_calibration.py --out DATA/calib --positions 200 --workers 12
    # report
    python tools/mcts_label_calibration.py --analyze DATA/calib
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PEER = os.path.dirname(HERE)


# ── analysis ────────────────────────────────────────────────────────────────────────────────────
def _tv(a: dict, b: dict) -> float:
    """Total-variation distance between two visit distributions (normalised inside)."""
    sa, sb = sum(a.values()) or 1, sum(b.values()) or 1
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0) / sa - b.get(k, 0) / sb) for k in keys)


def analyze(d: str) -> int:
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "calib-*.jsonl"))):
        with open(p) as fh:
            for ln in fh:
                ln = ln.strip()
                if ln:
                    rows.append(json.loads(ln))
    if not rows:
        print(f"no rows under {d}")
        return 1
    budgets = sorted({int(b) for r in rows for b in r["by_budget"]})
    ref = str(budgets[-1])
    print(f"\nLABEL CALIBRATION — {len(rows)} positions, reference = {ref} playouts\n")
    print(f"{'playouts':>9} {'top-1 vs ref':>13} {'median TV':>10} {'mean visits/arm':>16} "
          f"{'agrees w/ NET':>14}")
    print("-" * 68)
    net_agree_ref = 0
    for b in budgets:
        sb = str(b)
        top1 = n = 0.0
        agree_net = 0
        tvs = []
        for r in rows:
            cur, rf = r["by_budget"].get(sb), r["by_budget"].get(ref)
            if not cur or not rf:
                continue
            n += 1
            if cur["argmax"] == rf["argmax"]:
                top1 += 1
            tvs.append(_tv({k: v for k, v in cur["visits"].items()},
                           {k: v for k, v in rf["visits"].items()}))
            if cur["argmax"] == r["net_pick"]:
                agree_net += 1
        tvs.sort()
        arms = sum(len(r["by_budget"][str(b)]["visits"]) for r in rows
                   if str(b) in r["by_budget"]) / max(1, n)
        print(f"{b:>9} {100 * top1 / max(1, n):>12.1f}% {tvs[len(tvs) // 2]:>10.3f} "
              f"{b / max(1.0, arms):>16.1f} {100 * agree_net / max(1, n):>13.1f}%")
        if sb == ref:
            net_agree_ref = 100 * agree_net / max(1, n)
    print("-" * 68)
    print(f"\nTHE FLOOR: the reference search disagrees with the raw net on "
          f"{100 - net_agree_ref:.1f}% of positions.")
    print("  Near 0%  -> the search cannot teach the net anything; the flywheel is dead as designed.")
    print("  Healthy  -> that disagreement IS the training signal; ~24% was measured previously.")
    print("\nREAD THE TABLE AS: the cheapest budget whose top-1 vs ref is high AND whose "
          "'agrees w/ NET' is close to the reference's is the corpus setting. A budget that agrees "
          "with the NET more than the reference does is buying agreement with the student, not the "
          "teacher.")
    return 0


# ── collection ──────────────────────────────────────────────────────────────────────────────────
def collect(a) -> int:
    for p in (a.gambit_root, os.path.join(a.gambit_root, "sdk")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TE_MLFLOW", "off")
    os.environ.setdefault("GAMBIT_FAST_DECODE", "1")

    import math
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

    # THE AGENT AND THE SEARCH TOOLING LIVE IN DIFFERENT WORKTREES, and both are load-bearing:
    # `--gambit-root` owns `agents/` (the complete MEASURED agent — 105 modules, the lineage the
    # shipped bundle is built from), while `--tools-root` owns the search helpers built for the
    # MCTS work. Importing both as packages would make `agents` ambiguous and silently resolve to
    # whichever root sorted first on sys.path — the exact mixed-lineage defect that once played a
    # whole night undetected. Loading the tool modules BY ABSOLUTE PATH keeps `agents` unambiguous
    # and copies nothing between worktrees.
    # --tools-root is a LIST because the MCTS tooling is currently spread across three worktrees
    # (mcts_tree + the oracle labellers in one, the cached pilot in another, the complete agent in a
    # third). Searching roots in order beats copying files between worktrees, which is how two
    # lineages end up in one artifact. Each resolved path is PRINTED, so the provenance of every
    # module in a calibration run is in the log rather than in someone's memory.
    roots = [r for r in a.tools_root.split(",") if r.strip()]

    def _load(name, rel):
        for root in roots:
            p = os.path.join(root.strip(), rel)
            if os.path.isfile(p):
                sp = importlib.util.spec_from_file_location(name, p)
                m = importlib.util.module_from_spec(sp)
                sys.modules[name] = m
                sp.loader.exec_module(m)
                print(f"  loaded {name:24s} <- {p}", flush=True)
                return m
        raise SystemExit(f"missing {rel} under any --tools-root: {roots}")

    mt = _load("mcts_tree", os.path.join("agents", "mcts_tree.py"))
    # search_support.py IS THE SHIPPED LINEAGE'S VERSION and the reason this matters is concrete:
    # `oracle_label_pairwise._guessed_world` determinizes via `agent._arch_pool`, a method the
    # MEASURED agent does not have — it belongs to a different ruby lineage. search_support's
    # `guessed_world` was written to mirror `Ruby03Agent._begin_search` for THIS lineage, and it is
    # what main.py calls in the bundle. Using it here means the calibration searches the same
    # imagined worlds the shipped agent searches; using the other one would either crash (as it did)
    # or silently label positions from a determinizer we do not ship.
    mod = _load("search_support", os.path.join("agents", "search_support.py"))
    _obs_to_dict = mod.obs_to_dict
    _pilot_mod = _load("ruby03_fast_pilot", os.path.join("tools", "ruby03_fast_pilot.py"))
    make_fast_pick = _pilot_mod.make_fast_pick

    card = tomllib.load(open(os.path.join(a.gambit_root, "agents", a.card), "rb"))
    card.setdefault("search", {})["lookahead_k"] = 0
    if a.net_dir:
        card.setdefault("net", {})["checkpoint"] = a.net_dir
    deck_src = (card.get("deck") or {}).get("source") or (card.get("deck") or {}).get("profile")
    path = os.path.join(a.gambit_root, "agents", "decks", "extracted", f"{deck_src}.csv")
    deck = [int(c.strip()) for row in csv.reader(open(path)) for c in row if c.strip().isdigit()]
    if len(deck) != 60:
        raise SystemExit(f"{path}: {len(deck)} cards, not 60 — refusing to substitute another deck")

    agent = Ruby03Agent(card, seed=0)
    agent._load()
    os.makedirs(a.out, exist_ok=True)
    torch = agent._torch
    CATS = default_categories(agent.deck_ids)

    def evaluate(obs):
        sel = obs.select
        n = len(sel.option or [])
        if n == 0:
            raise ValueError("no options")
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
            word_card_ids=t([list(getattr(words, "card_ids", None) or [-1] * 26)], dtype=torch.long),
            action_card_ids=t([list(getattr(cand, "card_ids", None) or [-1] * max(1, len(acts)))],
                              dtype=torch.long))
        logits = p.view(-1).tolist()[:n]
        m = max(logits)
        ex = [math.exp(x - m) for x in logits]
        s = sum(ex) or 1.0
        return [e / s for e in ex], float(v.view(-1)[0])

    # The pilot dominates the cost and MUST pick identically to the shipped agent, or every number
    # below describes a different player. Verified before a single position is written.
    # THE PILOT IS THE PLAYOUT POLICY, so it must be the SHIPPED one unless a cached variant has
    # PROVEN identical picks. `make_fast_pick` is 3.3x faster and is what mcts_collect.py uses — but
    # its parity check compares against `_policy_pick`, which the measured agent does not have, so
    # that check can only crash, never certify. Run here against the real `_net_order` it diverged
    # on the 5th live state (shipped picks [1], cached declines with None). Default is therefore the
    # slow, correct pilot; --fast-pilot opts in and still has to pass parity.
    # PARITY AGAINST THE METHOD THE SHIPPED AGENT ACTUALLY USES. `ruby03_fast_pilot.assert_parity`
    # compares against `agent._policy_pick`, which exists in one lab worktree and NOT on the
    # measured agent — the shipped bundle pilots its playouts with `_net_order`, and main.py records
    # that exact trap ("a method that exists in the lab worktree and NOT in the shipped agent; every
    # decision threw"). Checking against the wrong reference would either crash here or, worse,
    # certify a pilot that plays differently from the agent whose labels we are about to trust.
    def _shipped_pick(view):
        n = len(getattr(view.select, "option", None) or [])
        if n == 0:
            return None
        order = agent._net_order(view, n)
        return [order[0]] if order else None

    fast_pick = make_fast_pick(agent) if a.fast_pilot else _shipped_pick
    if not a.fast_pilot:
        print("pilot: SHIPPED _net_order (correct, ~3.3x slower). --fast-pilot to use the cache.",
              flush=True)

    rng0 = random.Random(0)
    obs0, _s0 = battle_start(deck, deck)
    checked = 0
    while checked < 120:
        if obs0["current"]["result"] >= 0:
            obs0, _s0 = battle_start(deck, deck)
            continue
        v0 = to_observation_class(obs0)
        if v0.select is None or not (v0.select.option or []):
            break
        slow, fast = _shipped_pick(v0), fast_pick(v0)
        if slow != fast:
            raise SystemExit(
                f"PILOT PARITY BROKEN at state {checked}: shipped agent picks {slow}, fast pilot "
                f"picks {fast}. The cache changed the policy — refusing to generate labels with it.")
        checked += 1
        p0 = mod.fit_pick(slow, v0.select, rng0)
        if not p0:
            break
        obs0 = battle_select([int(x) for x in p0])
    print(f"pilot parity verified on {checked} live states vs the SHIPPED `_net_order` — "
          f"identical picks", flush=True)

    budgets = sorted(int(x) for x in a.budgets.split(","))
    ref_budget = budgets[-1]
    out_path = os.path.join(a.out, f"calib-{a.shard:03d}.jsonl")
    done = 0
    if os.path.isfile(out_path):                    # resumable, per the incremental-write rule
        done = sum(1 for ln in open(out_path) if ln.strip())
        print(f"resuming {out_path}: {done} positions already on disk", flush=True)

    fh = open(out_path, "a")
    written = done
    ep = a.shard * 1000
    t_start = time.time()
    while written < a.positions:
        ep += 1
        obs, start = battle_start(deck, deck)
        if getattr(start, "errorPlayer", -1) >= 0:
            raise SystemExit(f"deck rejected by the engine (player {start.errorPlayer})")
        steps = 0
        while steps < 20000 and written < a.positions:
            if obs["current"]["result"] >= 0:
                break
            seat = int(obs["current"]["yourIndex"])
            view = to_observation_class(obs)
            sel = view.select
            opts = list(getattr(sel, "option", None) or [])
            single = (len(opts) >= a.min_options
                      and int(getattr(sel, "minCount", 1) or 1) == 1
                      and int(getattr(sel, "maxCount", 1) or 1) == 1)
            pick = None
            if single:
                d = _obs_to_dict(view)

                def sampler(_d=d, _s=seat):
                    return mod.guessed_world(agent, _d, _s)[0]

                by_budget, ref_best = {}, -1
                for b in budgets:
                    # SAME position, SAME seed per budget: the only variable is the playout count.
                    # A different seed per budget would mix determinization luck into the answer.
                    tree = mt.MCTS(A, mod.fit_pick, evaluate, fast_pick, our_seat=seat,
                                   c_puct=a.c_puct, rollout_depth=0, seed=ep * 131 + steps)
                    best, _st = tree.run(to_dataclass(d, A.Observation), sampler,
                                         time_budget_s=a.max_seconds, max_iterations=b)
                    vis = {str(k): int(nd.N) for k, nd in tree.root.children.items() if nd.N > 0}
                    if not vis:
                        break
                    by_budget[str(b)] = {"argmax": int(best), "visits": vis}
                    if b == ref_budget:
                        ref_best = int(best)
                if len(by_budget) == len(budgets):
                    rec = {"ep": ep, "seat": seat, "step": steps,
                           "turn": int(view.current.turn or 0), "n_options": len(opts),
                           "net_pick": (fast_pick(view) or [-1])[0],
                           "by_budget": by_budget}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())          # a kill loses at most the position in flight
                    written += 1
                    if written % 5 == 0:
                        el = time.time() - t_start
                        print(f"  shard {a.shard}: {written}/{a.positions} positions "
                              f"({el / max(1, written - done):.1f}s each)", flush=True)
                if ref_best >= 0:
                    pick = [ref_best]              # advance on the TEACHER's move
            if pick is None:
                pick = agent(obs)
            obs = battle_select(pick)
            steps += 1
    fh.close()
    print(f"shard {a.shard} complete: {written} positions -> {out_path}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", metavar="DIR", default=None)
    ap.add_argument("--gambit-root", default=PEER,
                    help="worktree owning agents/ — must be the COMPLETE measured agent")
    ap.add_argument("--tools-root", default=PEER,
                    help="worktree owning the search helpers (mcts_tree, the pilot, the oracle labellers)")
    ap.add_argument("--card", default="ruby03-v1.toml")
    ap.add_argument("--net-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--positions", type=int, default=200, help="positions THIS shard writes")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--budgets", default="18,50,150,400",
                    help="playout ladder; the LAST is the reference every other is scored against")
    ap.add_argument("--max-seconds", type=float, default=600.0,
                    help="wall-clock safety valve per search — iterations are the real control")
    ap.add_argument("--fast-pilot", action="store_true",
                    help="use the cached pilot (3.3x) — must still pass parity vs the "
                         "shipped _net_order; it does NOT today")
    ap.add_argument("--c-puct", type=float, default=1.4)
    ap.add_argument("--min-options", type=int, default=2)
    a = ap.parse_args()
    if a.analyze:
        return analyze(a.analyze)
    if not a.out:
        ap.error("--out is required when collecting")
    return collect(a)


if __name__ == "__main__":
    raise SystemExit(main())
