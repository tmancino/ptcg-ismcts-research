"""MCTS WITH A FULL-PLAYOUT LEAF — rank a decision by who actually wins, not by a proxy.

THE ONE DESIGN CLAIM. Every leaf we have shipped or trained on was a PROXY for winning: a 3-turn
prize margin, or a learned value head. Both failed, and 2026-08-06 finally showed why. The 3-turn
oracle agrees with OUR OWN POLICY 69.1% of the time but with the actual winner only 57.9% — it is a
mirror of the prior, so it cannot rank the moves the prior gets wrong, which is the only reason to
search. The value head reads 0.613 against the prior's own 0.662, so handing it the leaf gives
evaluation to our weakest component (that is how the flywheel lost 23.67 pts). A playout has neither
failure mode: it resolves 100% of the time versus 29.5%, and it costs ~1,000 engine decisions
against ~400 — 2.5x, not 10x, because games here are short. It fits the 600 s bank.

WHAT THIS IS. Root-level UCB1 over the candidate moves, each evaluation a determinized world played
to a REAL TERMINAL. No value head anywhere: the leaf is the game's own answer. This is deliberately
NOT AlphaZero — that design puts a learned value at the leaf, and ours has not earned the job.

FIVE THINGS IT REFUSES TO DO, each one a defect this line actually paid for:
  • NO VALUE HEAD AT THE LEAF, so there is no seat to read from the wrong chair (board c598468d:
    the advisor read v() from the OPPONENT's seat and lost three A/Bs).
  • ONE `search_begin` PER WORLD, every candidate forked from it — the engine draws its shuffle at
    begin from an unseeded process-global stream, so a begin-per-candidate hands each candidate a
    different deck and makes evaluation ORDER part of the result (measured: reversing candidate
    order moved a cell by up to 2.5 prizes).
  • DRAWS ARE REAL: result==2 scores 0.0. A draw is ~1 game in 25; dropping or aborting on it
    poisons a gate by attrition.
  • A STEP CAP IS MISSING DATA, NEVER A TIE — an unfinished playout is discarded, not scored 0.
  • HEURISTIC PILOTS INSIDE THE PLAYOUT, not the stateful agent: it is faster, and a reused
    stateful agent lets one candidate's simulated actions change what the next candidate is scored
    on (audit #4).

Exact common random numbers are IMPOSSIBLE here — engine coin flips come from an unseeded global
stream — so the world/seed structure narrows the gap and the residue is paid for with iterations,
never assumed away.
"""
from __future__ import annotations

import math
import random
import time


class SearchStats:
    """What the search actually did. Reported, never inferred — a search that silently did nothing
    is indistinguishable from one that worked, and this line has shipped that twice."""

    __slots__ = ("iterations", "playouts_resolved", "playouts_capped", "draws", "worlds",
                 "begin_failed", "elapsed_s", "visits")

    def __init__(self) -> None:
        self.iterations = self.playouts_resolved = self.playouts_capped = 0
        self.draws = self.worlds = self.begin_failed = 0
        self.elapsed_s = 0.0
        self.visits: dict = {}

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}


def budget_for_decision(remaining_bank_s: float, decisions_taken: int, *,
                        cap_s: float = 5.0, floor_s: float = 1.0,
                        expected_decisions: int = 70) -> float:
    """How long THIS decision may search, given the bank left and how far into the game we are.

    TWO CONTEXTS, ONE SEARCH (user ruling 2026-08-06). In TRAINING time does not matter — drive the
    search by iterations and ignore this. At TEST time we get 2 cores and a 600 s per-game bank, and
    a forfeit is a loss, so the budget must be PACED rather than fixed.

    Why not a flat 5 s: 5 s x 70 decisions = 350 s, comfortable — but a long game (100+ decisions)
    would walk into the wall at a constant rate and forfeit. Pacing against the REMAINING bank
    degrades gracefully instead: early decisions get the cap, and if the game runs long the budget
    falls to 4, 3, then the floor, which is exactly the "use 3 or 4 where it is safe" instruction.
    The cap is what we spend when we can afford it; the division is what stops us spending it twice.
    """
    left = max(0, expected_decisions - decisions_taken)
    if left <= 0:                       # past the expected length: spend cautiously, never zero
        return max(floor_s, min(cap_s, remaining_bank_s * 0.05))
    fair_share = remaining_bank_s / left
    return max(floor_s, min(cap_s, fair_share))


def ucb1(total_value: float, visits: int, parent_visits: int, c: float) -> float:
    """Mean outcome plus an exploration bonus. Unvisited candidates sort first (inf)."""
    if visits == 0:
        return math.inf
    return total_value / visits + c * math.sqrt(math.log(max(1, parent_visits)) / visits)


def playout(api, sid, obs, our_seat: int, fit_pick, seed_pair, step_cap: int = 3000):
    """Play to a REAL terminal. Returns +1 win / 0.0 draw / -1 loss from OUR seat, or None.

    None means the cap was hit — the game did not finish, so we have no result. Returning 0.0 there
    would silently relabel "unknown" as "drawn" and drag every estimate toward the middle.
    """
    from agents.heuristic_agent import HeuristicV1
    pilots = {0: HeuristicV1(None, seed=seed_pair[0]), 1: HeuristicV1(None, seed=seed_pair[1])}
    rng = random.Random(seed_pair[0] * 31 + seed_pair[1])
    steps = 0
    while steps < step_cap:
        cur, sel = obs.current, obs.select
        if cur is None:
            return None
        if cur.result is not None and int(cur.result) >= 0:
            r = int(cur.result)
            return 0.0 if r == 2 else (1.0 if r == our_seat else -1.0)
        if sel is None or not sel.option:
            return None
        try:
            pick = pilots[int(cur.yourIndex)].select(obs) or [0]
        except Exception:                                    # noqa: BLE001
            return None
        pick = fit_pick(pick, sel, rng)
        if not pick:
            return None
        nxt = api.search_step(sid, pick)
        sid, obs = nxt.searchId, nxt.observation
        steps += 1
    return None


def search(api, obs_dc, world_sampler, fit_pick, *, our_seat: int, n_candidates: int,
           time_budget_s: float = 8.0, max_iterations: int = 512, c_puct: float = 1.4,
           complete_turn=None, seed: int = 0, workers: int = 1) -> tuple[int, SearchStats]:
    """Rank `n_candidates` root moves by played-out outcome. Returns (best index, stats).

    `world_sampler()` yields a determinized world dict; `complete_turn(api, sid, obs, seat, picks)`
    finishes OUR turn after the candidate move so the playout starts at the handover boundary.
    """
    stats = SearchStats()
    total = [0.0] * n_candidates
    visits = [0] * n_candidates
    rng = random.Random(seed)
    started = time.time()

    while stats.iterations < max_iterations and (time.time() - started) < time_budget_s:
        # ONE world, ONE begin, ALL candidates forked from it — see the header.
        world = world_sampler()
        try:
            began = api.search_begin(obs_dc, world["my_deck"], world["my_prize"],
                                     world["opp_deck"], world["opp_prize"],
                                     world["opp_hand"], world["opp_active"])
        except Exception:                                    # noqa: BLE001
            stats.begin_failed += 1
            if stats.begin_failed > 8 and stats.worlds == 0:
                break                                        # the world builder is broken; stop loud
            continue
        stats.worlds += 1
        root_sid, root_obs = began.searchId, began.observation
        wseed = (9000 + 2 * stats.worlds, 9001 + 2 * stats.worlds)   # shared by every candidate

        if workers > 1:
            # DO NOT USE. Kept only as the record of a measured answer: THE ENGINE IS NOT
            # THREAD-SAFE. At workers=2 every state failed with JSONDecodeError — concurrent calls
            # into libcg interleave and return corrupted payloads. This is not a slowdown, it is
            # SILENT DATA CORRUPTION that happens to raise; a variant that did not raise would have
            # fed garbage into a search that looks like it worked.
            #
            # Parallelism must therefore come from PROCESSES, each with its own engine handle:
            # 2 at test time (the Kaggle node's cores), as many as we like in training.
            raise RuntimeError(
                "mcts_playout: workers>1 uses threads and libcg is NOT thread-safe (measured "
                "2026-08-06: JSONDecodeError on every state at workers=2). Parallelise with "
                "PROCESSES — one engine per process — not threads.")

        if False:  # noqa: SIM223 — dead by the guard above; kept for the process port
            # PLAYOUTS ARE INDEPENDENT until they diverge, so they parallelise cleanly. Threads,
            # not processes: the engine is a C library and the work is inside it, so if libcg
            # releases the GIL this is real concurrency with no fork cost and no shared-handle
            # marshalling. Whether it DOES release it is measured, not assumed — the smoke reports
            # iterations/second at workers=1 and 2, and if the ratio is ~1.0 threads are useless
            # here and training-time scale has to come from processes instead.
            import concurrent.futures as _cf
            picks = []
            for _ in range(n_candidates):
                picks.append(max(range(n_candidates),
                                 key=lambda k: ucb1(total[k], visits[k],
                                                    stats.iterations + len(picks) + 1, c_puct)))

            def _one(i, _sid=root_sid, _obs=root_obs, _seed=wseed):
                sid, o = _sid, _obs
                if complete_turn is not None:
                    done = complete_turn(api, _sid, _obs, our_seat, [i], random.Random(seed + i))
                    if done is None:
                        return i, None
                    sid, o = done[0], done[1]
                z = playout(api, sid, o, our_seat, fit_pick, _seed)
                try:
                    api.search_release(sid)
                except Exception:                            # noqa: BLE001
                    pass
                return i, z

            with _cf.ThreadPoolExecutor(max_workers=workers) as ex:
                for i, z in ex.map(_one, picks):
                    stats.iterations += 1
                    if z is None:
                        stats.playouts_capped += 1
                        continue
                    stats.playouts_resolved += 1
                    if z == 0.0:
                        stats.draws += 1
                    total[i] += z
                    visits[i] += 1
            try:
                api.search_release(root_sid)
            except Exception:                                # noqa: BLE001
                pass
            continue

        for _ in range(n_candidates):
            if (time.time() - started) >= time_budget_s:
                break
            i = max(range(n_candidates),
                    key=lambda k: ucb1(total[k], visits[k], stats.iterations + 1, c_puct))
            sid, o = root_sid, root_obs
            if complete_turn is not None:
                done = complete_turn(api, root_sid, root_obs, our_seat, [i], rng)
                if done is None:
                    visits[i] += 1        # illegal here: counted, never silently retried forever
                    stats.iterations += 1
                    continue
                sid, o = done[0], done[1]
            z = playout(api, sid, o, our_seat, fit_pick, wseed)
            try:
                api.search_release(sid)
            except Exception:                                # noqa: BLE001
                pass
            stats.iterations += 1
            if z is None:
                stats.playouts_capped += 1
                continue
            stats.playouts_resolved += 1
            if z == 0.0:
                stats.draws += 1
            total[i] += z
            visits[i] += 1

        try:
            api.search_release(root_sid)
        except Exception:                                    # noqa: BLE001
            pass

    stats.elapsed_s = time.time() - started
    stats.visits = {i: visits[i] for i in range(n_candidates)}

    # Pick by MEAN OUTCOME among candidates actually evaluated. Falling back to index 0 when
    # nothing resolved would look like a decision and be a coin flip; -1 says so out loud.
    scored = [i for i in range(n_candidates) if visits[i] > 0]
    if not scored:
        return -1, stats
    return max(scored, key=lambda i: total[i] / visits[i]), stats
