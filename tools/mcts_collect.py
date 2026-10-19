#!/usr/bin/env python3
"""SEARCH-DISTILLATION COLLECTOR — self-play labelled by the tree, for training the net.

WHAT THIS PRODUCES, AND WHY IT IS A TEACHER RATHER THAN A MIRROR. Per decision it writes the
search's ROOT VISIT DISTRIBUTION (the policy target) and, at the end, WHO ACTUALLY WON (the value
target). Neither label comes from the net: the visits are earned by playing positions out on the
real engine, and the outcome is the engine's. A net trained on its own opinion only grows more
confident in what it already believes — that is the self-imitation collapse our standing rule
forbids. This is the opposite: every label is produced by something the student cannot fake.

THE CONFIGURATION IS NOT A PREFERENCE, IT IS MEASURED. Matched seeds, 24 games each:
    truncated leaf + full reuse  16.7% | terminal leaf + full reuse  45.8%
    truncated leaf + no reuse    45.8% | TERMINAL LEAF + NO REUSE    58.3%
So: leaf plays to a REAL terminal, and the tree is NOT carried across moves. Reuse is off for a
specific reason — a node's identity here is an ACTION INDEX, and an index does not survive
re-determinization, so a retained subtree describes an imagined world's option list rather than
this one. Keeping the structure while zeroing the values (decay=0.0) still read 20.8%, which is
how we know it is the structure and not the staleness.

WHY IT WRITES A LOSSLESS INTERMEDIATE INSTEAD OF TRAINER SHARDS. Search time is the scarce
resource — roughly 8,600 labelled decisions per pod-hour. Packing is cheap and re-runnable. So the
expensive signal is captured in a form that can be re-encoded under ANY contract later, and a
packing mistake costs minutes rather than pod-hours. `tools/ruby03_extract.py` (encode_decisions +
write_shard) turns these into ruby03 npz shards afterwards.

INCREMENTAL AND RESUMABLE, per the standing rule: every completed EPISODE is flushed the moment it
finishes, and an episode already on disk is skipped. A crash loses at most one game, never a run.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import os
import random
import sys
import time

PEER = "<REDACTED_PATH>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gambit-root", default=PEER)
    ap.add_argument("--card", default="ruby03-v1.toml")
    ap.add_argument("--net-dir", default=None, help="override the card's checkpoint")
    ap.add_argument("--out", required=True, help="directory for episode-<id>.jsonl.gz")
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--game-offset", type=int, default=0, help="shard key across processes/pods")
    ap.add_argument("--budget", type=float, default=5.0, help="seconds per searched decision")
    ap.add_argument("--iterations", type=int, default=100000)
    ap.add_argument("--tools-root", default=PEER,
                    help="comma-separated worktrees holding mcts_tree / search_support "
                         "/ the cached pilot; searched in order")
    ap.add_argument("--fast-pilot", action="store_true",
                    help="use the 3.3x cached pilot — must clear parity vs the "
                         "shipped _net_order; it does NOT as of 2026-08-07")
    ap.add_argument("--c-puct", type=float, default=1.4)
    ap.add_argument("--min-options", type=int, default=2,
                    help="skip decisions with fewer real choices — nothing to learn from a "
                         "position with one legal move, and labelling it wastes search time")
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
    # THE DETERMINIZER MUST BE THE SHIPPED ONE. This used to import
    # `tools.oracle_label_pairwise`, whose `_guessed_world` determinizes via `agent._arch_pool` — a
    # method that belongs to a DIFFERENT ruby lineage and does not exist on the measured agent, so
    # it raises here and, worse, would have sampled imagined worlds we do not ship if it had not.
    # `agents/search_support.py` mirrors `Ruby03Agent._begin_search` for THIS lineage and is what
    # main.py calls inside the bundle, so the corpus is now labelled from the same worlds the
    # shipped search actually explores. Found 2026-08-07 building the label-quality calibration.
    # Loaded BY PATH, not as a package: `agents` must resolve unambiguously to --gambit-root (the
    # complete measured agent), while the search helpers live in the worktree that built them.
    # Importing both as packages would let `agents` resolve to whichever root sorted first on
    # sys.path — the mixed-lineage defect that once played a whole night undetected. Every resolved
    # path is printed, so a corpus's provenance is in its log rather than in someone's memory.
    def _load_by_path(name, rel):
        for root in [r.strip() for r in a.tools_root.split(",") if r.strip()]:
            q = os.path.join(root, rel)
            if os.path.isfile(q):
                sp = importlib.util.spec_from_file_location(name, q)
                m = importlib.util.module_from_spec(sp)
                sys.modules[name] = m
                sp.loader.exec_module(m)
                print(f"  loaded {name:22s} <- {q}", flush=True)
                return m
        raise SystemExit(f"missing {rel} under any --tools-root")

    mod = _load_by_path("search_support", os.path.join("agents", "search_support.py"))
    _obs_to_dict = mod.obs_to_dict
    make_fast_pick = (_load_by_path("ruby03_fast_pilot",
                                    os.path.join("tools", "ruby03_fast_pilot.py")).make_fast_pick
                      if a.fast_pilot else None)

    mt = _load_by_path("mcts_tree", os.path.join("agents", "mcts_tree.py"))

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

    # The net is our own here, so `evaluate` only supplies PRIORS — the leaf never reads a value,
    # because rollout_depth=0 plays to a real terminal. The value head is deliberately absent from
    # the label path: a label containing a model estimate is a label the student could have
    # produced itself.
    import math

    import training.features as F
    from agents.own_zone_tracker import OwnZoneTracker, default_categories
    from agents.ruby03_adapter import Ruby03Adapter
    from agents.ruby03_belief_provider import V2BeliefProvider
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

    # THE PILOT IS THE PLAYOUT POLICY, so it decides what every label MEANS. A terminal-leaf
    # playout calls it ~1000 times and it is the whole cost, which is why a 3.3x cached variant
    # exists — but a pilot that plays differently does not produce a faster corpus, it produces a
    # corpus describing a player we do not ship, and that shows up later as a search result rather
    # than as a bug.
    #
    # TWO DEFECTS FIXED HERE (found 2026-08-07):
    #   * `ruby03_fast_pilot.assert_parity` compares against `agent._policy_pick`, which the
    #     MEASURED agent does not have — so it could only ever crash, never certify. Every corpus
    #     this tool has produced was therefore generated by an UNVERIFIED pilot.
    #   * Checked against the method the shipped bundle really pilots with (`_net_order`), the
    #     cached pilot DIVERGES: it returns None on the 5th live state where the agent picks [1].
    #
    # So the default is now the shipped pilot. `--fast-pilot` opts into the cache and still has to
    # clear parity against `_net_order` before a single label is written.
    def _shipped_pick(view):
        n = len(getattr(view.select, "option", None) or [])
        if n == 0:
            return None
        order = agent._net_order(view, n)
        return [order[0]] if order else None

    fast_pick = make_fast_pick(agent) if a.fast_pilot else _shipped_pick
    if a.fast_pilot:
        _rng0 = random.Random(0)
        _obs0, _ = battle_start(deck, deck)
        _checked = 0
        while _checked < 120:
            if _obs0["current"]["result"] >= 0:
                _obs0, _ = battle_start(deck, deck)
                continue
            _v0 = to_observation_class(_obs0)
            if _v0.select is None or not (_v0.select.option or []):
                break
            _slow, _fast = _shipped_pick(_v0), fast_pick(_v0)
            if _slow != _fast:
                raise SystemExit(
                    f"PILOT PARITY BROKEN at state {_checked}: shipped agent picks {_slow}, cached "
                    f"pilot picks {_fast}. The cache changed the policy — refusing to write labels.")
            _checked += 1
            _p0 = mod.fit_pick(_slow, _v0.select, _rng0)
            if not _p0:
                break
            _obs0 = battle_select([int(x) for x in _p0])
        print(f"cached pilot parity verified on {_checked} live states vs the shipped `_net_order`",
              flush=True)
    else:
        print("pilot: SHIPPED `_net_order` (correct; the cache is ~3.3x but currently DIVERGES). "
              "--fast-pilot to opt in once it passes parity.", flush=True)

    def play_and_label(ep: int) -> tuple:
        """One self-play game with BOTH seats searched. Returns (rows, result, seconds)."""
        obs, start = battle_start(deck, deck)
        if getattr(start, "errorPlayer", -1) >= 0:
            raise SystemExit(f"deck rejected by the engine (player {start.errorPlayer})")
        rng = random.Random(90000 + ep)
        rows: list = []
        t0 = time.time()
        steps = 0
        while steps < 20000:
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
                # A FRESH TREE PER DECISION. This is the measured configuration, not laziness:
                # carrying the tree across a move read 20.8% against 45.8% for rebuilding it.
                tree = mt.MCTS(A, mod.fit_pick, evaluate, fast_pick, our_seat=seat,
                               c_puct=a.c_puct, rollout_depth=0, seed=ep * 131 + steps)

                def sampler(_d=d, _s=seat):
                    w, _hit = mod.guessed_world(agent, _d, _s)
                    return w

                best, st = tree.run(to_dataclass(d, A.Observation), sampler,
                                    time_budget_s=a.budget, max_iterations=a.iterations)
                target = tree.policy_target()
                if best >= 0 and target:
                    rows.append({
                        "ep": ep, "seat": seat, "turn": int(view.current.turn or 0),
                        "step": steps, "n_options": len(opts),
                        # THE LABEL: raw root VISIT COUNTS. Counts, not a normalised
                        # distribution — rounding a distribution to 6dp left 26 of 372 rows
                        # failing a sum-to-one check, which is a checker fighting a lossy write
                        # rather than a real defect. Counts are exact, strictly more informative
                        # (they carry how much evidence backs the label), and the trainer
                        # normalises.
                        "visits": {str(k): int(n.N) for k, n in tree.root.children.items()
                                   if n.N > 0},
                        "chosen": int(best),
                        # what the NET would have said, for the improvement audit — a label that
                        # never disagrees with the student teaches nothing, and this makes that
                        # measurable instead of assumed
                        "net_pick": (fast_pick(view) or [-1])[0],
                        "iterations": st.iterations, "terminal_leaves": st.evals_terminal,
                        "obs": d,          # lossless: re-encodable under any future contract
                    })
                    pick = [best]
            if pick is None:
                pick = fast_pick(view)
            pick = mod.fit_pick(pick, sel, rng)
            if not pick:
                return rows, None, time.time() - t0
            obs = battle_select([int(x) for x in pick])
            steps += 1
        return rows, int(obs["current"]["result"]), time.time() - t0

    print(f"collect: ruby03 self-play, BOTH seats searched, terminal leaf, no reuse | "
          f"{a.games} games from offset {a.game_offset} | {a.budget}s/decision -> {a.out}",
          flush=True)
    total = agree = 0
    for i in range(a.game_offset, a.game_offset + a.games):
        dest = os.path.join(a.out, f"episode-{i:06d}.jsonl.gz")
        if os.path.exists(dest):
            continue                       # RESUME: a finished episode is never redone
        rows, result, secs = play_and_label(i)
        if result is None or not rows:
            print(f"  ep {i}: abandoned ({len(rows)} rows) — not written", flush=True)
            continue
        for r in rows:                     # the value target: what actually happened, per seat
            r["z"] = 0.0 if result == 2 else (1.0 if result == r["seat"] else -1.0)
        # WRITE THE WHOLE EPISODE, THEN RENAME. A reader can never see a half-written file, and a
        # crash mid-write leaves a .part to delete rather than a corrupt shard in the corpus.
        tmp = dest + ".part"
        with gzip.open(tmp, "wt") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        os.replace(tmp, dest)
        total += len(rows)
        agree += sum(1 for r in rows if r["chosen"] == r["net_pick"])
        print(f"  ep {i}: {len(rows)} labels, winner seat {result}, {secs:.0f}s "
              f"| search==net on {agree}/{total} ({agree / max(1, total):.1%})", flush=True)
    print(f"done: {total} labelled decisions -> {a.out}")
    # If the search always agrees with the net, the corpus teaches NOTHING regardless of its size.
    print(f"search agreed with the net on {agree / max(1, total):.1%} of decisions — the "
          f"DISAGREEMENTS are the entire training signal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
