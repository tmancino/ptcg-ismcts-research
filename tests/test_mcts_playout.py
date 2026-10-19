"""MCTS-with-playout-leaf: the behaviours that must hold, pinned against a fake engine.

A fake engine is used deliberately — these test the SEARCH's contract (draw handling, cap handling,
world/begin discipline, honest refusal), not the real game. The real-engine behaviour is measured
separately; a unit test that needs libcg would skip in CI and prove nothing, which is the dead-guard
class this file exists to avoid.
"""
import importlib.util
import pathlib
import sys
import types

import pytest

GAMBIT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("mcts_playout", GAMBIT / "agents" / "mcts_playout.py")
mp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mp)


class Cur:
    def __init__(self, result=None, seat=0):
        self.result, self.yourIndex = result, seat


class Sel:
    def __init__(self, opts=(0, 1)):
        self.option = list(opts)


class Obs:
    def __init__(self, result=None, seat=0, opts=(0, 1)):
        self.current = Cur(result, seat)
        self.select = None if result is not None else Sel(opts)


class Ret:
    def __init__(self, sid, obs):
        self.searchId, self.observation = sid, obs


class FakeEngine:
    """Ends the game after `depth` steps with `result`. Counts begins so world discipline is
    checkable; `result=None` never terminates, which exercises the step cap."""

    def __init__(self, depth=3, result=0):
        self.depth, self.result = depth, result
        self.begins = 0
        self.released = []

    def search_begin(self, *_a, **_k):
        self.begins += 1
        return Ret(f"root{self.begins}", Obs())

    def search_step(self, sid, _pick):
        n = int(str(sid).split("@")[-1]) + 1 if "@" in str(sid) else 1
        done = self.result is not None and n >= self.depth
        return Ret(f"{sid}@{n}", Obs(result=self.result if done else None))

    def search_release(self, sid):
        self.released.append(sid)


@pytest.fixture(autouse=True)
def _fake_heuristic(monkeypatch):
    mod = types.ModuleType("agents.heuristic_agent")

    class HeuristicV1:
        def __init__(self, *_a, **_k):
            pass

        def select(self, _obs):
            return [0]

    mod.HeuristicV1 = HeuristicV1
    monkeypatch.setitem(sys.modules, "agents.heuristic_agent", mod)


def fit(pick, _sel, _rng):
    return pick


WORLD = {"my_deck": [], "my_prize": [], "opp_deck": [], "opp_prize": [], "opp_hand": [],
         "opp_active": []}


def test_a_win_scores_plus_one_from_our_seat():
    eng = FakeEngine(depth=2, result=0)
    z = mp.playout(eng, "s", Obs(), our_seat=0, fit_pick=fit, seed_pair=(1, 2))
    assert z == 1.0
    assert mp.playout(eng, "s", Obs(), our_seat=1, fit_pick=fit, seed_pair=(1, 2)) == -1.0


def test_a_draw_is_zero_and_never_dropped():
    """result==2 is a real outcome (~1 game in 25). Aborting or dropping it poisons a gate."""
    eng = FakeEngine(depth=2, result=2)
    assert mp.playout(eng, "s", Obs(), our_seat=0, fit_pick=fit, seed_pair=(1, 2)) == 0.0


def test_hitting_the_step_cap_is_None_not_a_draw():
    """A cap means we do not know the result. Scoring it 0.0 would relabel unknown as drawn."""
    eng = FakeEngine(depth=10**9, result=None)
    assert mp.playout(eng, "s", Obs(), our_seat=0, fit_pick=fit, seed_pair=(1, 2),
                      step_cap=5) is None


def test_one_begin_per_world_not_one_per_candidate():
    """The engine draws its shuffle at begin from an unseeded global stream — a begin per candidate
    gives each candidate a different deck and makes evaluation ORDER part of the answer."""
    eng = FakeEngine(depth=2, result=0)
    _best, st = mp.search(eng, object(), lambda: WORLD, fit, our_seat=0, n_candidates=4,
                          max_iterations=8, time_budget_s=5)
    assert st.worlds * 4 >= st.iterations, "more begins than worlds — candidates were not forked"
    assert eng.begins == st.worlds


def test_capped_playouts_are_counted_not_scored():
    eng = FakeEngine(depth=10**9, result=None)
    best, st = mp.search(eng, object(), lambda: WORLD, fit, our_seat=0, n_candidates=3,
                         max_iterations=6, time_budget_s=5)
    assert st.playouts_capped > 0 and st.playouts_resolved == 0
    assert best == -1, "nothing resolved, so the search must refuse rather than return index 0"


def test_it_reports_what_it_did():
    eng = FakeEngine(depth=2, result=0)
    _b, st = mp.search(eng, object(), lambda: WORLD, fit, our_seat=0, n_candidates=2,
                       max_iterations=6, time_budget_s=5)
    d = st.as_dict()
    assert d["playouts_resolved"] > 0 and d["worlds"] > 0 and d["elapsed_s"] >= 0
    assert sum(d["visits"].values()) == d["playouts_resolved"]


def test_ucb1_prefers_the_unvisited_then_the_better_mean():
    assert mp.ucb1(0.0, 0, 10, 1.4) == float("inf")
    assert mp.ucb1(5.0, 5, 10, 1.4) > mp.ucb1(-5.0, 5, 10, 1.4)


def test_pacer_spends_the_cap_when_affordable_and_degrades_when_not():
    """Test-time budget: 5s when we can afford it, 3-4s when the game runs long, never a forfeit."""
    b = mp.budget_for_decision
    assert b(600, 0) == 5.0                      # fresh bank, spend the cap
    assert b(300, 35) == 5.0                     # halfway, still affordable
    assert 2.9 < b(30, 60) < 3.1                 # long game, bank tight -> ~3s, as instructed
    assert 1.9 < b(20, 60) < 2.1                 # tighter -> 2s
    assert b(2, 60) == 1.0                       # floor holds: never zero, never a stall


def test_pacer_never_walks_into_the_wall():
    """A CONSTANT 5s would forfeit a long game; pacing must keep total spend under the bank."""
    bank, spent, d = 600.0, 0.0, 0
    while d < 140 and bank > 0:                  # a pathologically long game, double expected
        t = mp.budget_for_decision(bank, d)
        spent += t
        bank -= t
        d += 1
    assert spent <= 600.0, f"paced search overspent the bank: {spent:.0f}s"
    assert d >= 140, "search stalled before the game could end"
