"""ENGINE-FREE wiring test for ``CynthiaV1`` ISMCTS mode (``GAMBIT_SEARCH=ismcts``).

Confirms the GAP #1 fix is plumbed end-to-end WITHOUT libcg.so: the agent's ``select`` dispatches to
``_ismcts_select`` when the flag is set, drives the shared-infoset search via the (monkeypatched)
engine seam, respects the per-move wall-clock budget (anytime), returns a legal single option, and —
when collecting — emits a distill sample whose policy IS the IS-MCTS root VISIT distribution (the valid,
non-clairvoyant target), NOT the PIMC per-world average. The real x86-64 engine smoke is a separate,
VM/OrbStack step; here every cg call is faked so the wiring runs on arm64.

Run:
  cd DIVISIONS/PUZZLES/GAMBIT && PYTHONPATH=sdk:. python3 -m pytest tests/gambit/test_ismcts_agent_wiring.py -q
"""

from __future__ import annotations

import os
import sys

GAMBIT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if GAMBIT not in sys.path:
    sys.path.insert(0, GAMBIT)

import pytest  # noqa: E402

try:
    # cynthia_agent → base_agent → cg.api → libcg.so (dlopen): an OSError on arm64 (no engine), not an
    # ImportError, so importorskip alone won't catch it. Skip the whole module cleanly off-engine; it
    # RUNS in the linux/amd64 engine container. (The PURE ISMCTS core is covered engine-free in
    # tests/gambit/test_ismcts.py — this module only adds the agent-integration wiring assertions.)
    from agents import cynthia_agent as ca  # noqa: E402
except Exception as _e:  # noqa: BLE001 — OSError (no libcg.so) / ImportError → skip off-engine
    pytest.skip(f"cynthia_agent unimportable off-engine ({_e!r})", allow_module_level=True)


# ── minimal fakes for the cg observation / search shapes the ISMCTS seam touches ───────────────────


class _Sel:
    def __init__(self, n, maxCount=1):
        self.option = list(range(n))
        self.maxCount = maxCount
        self.minCount = 1


class _Player:
    prize = []
    bench = []
    active = []
    deckCount = 0
    handCount = 0


class _Cur:
    def __init__(self, yourIndex=0, result=-1):
        self.yourIndex = yourIndex
        self.result = result
        self.players = [_Player(), _Player()]
        self.turn = 1


class _Obs:
    """A tiny stand-in for cg.Observation: an n-option single-select root that is non-terminal."""

    def __init__(self, n=3, yourIndex=0, result=-1):
        self.select = _Sel(n)
        self.current = _Cur(yourIndex, result)
        self.search_begin_input = "SBI-test"


class _SearchState:
    def __init__(self, obs, searchId=1):
        self.observation = obs
        self.searchId = searchId


def _make_agent(monkeypatch, collect=False):
    """Build a CynthiaV1 with the engine seam + determinizer + prior/value all faked (no libcg.so).

    The faked engine: ``search_begin`` returns the ROOT obs; one ``search_step`` lands on a TERMINAL
    child whose value depends only on the chosen option (option 1 best) — so the search should
    concentrate root visits on option 1 (a clean, hidden-info-independent target for the wiring test)."""
    agent = ca.CynthiaV1(card={"search": {}}, seed=0, collect=collect)
    agent.search_mode = "ismcts"
    agent.move_budget_s = 0.5
    agent.ismcts_max_iters = 60  # bound the wiring test deterministically

    # determinizer: a trivial opaque world (the seam re-drives the engine from it).
    monkeypatch.setattr(agent, "_determinize", lambda obs: ([1] * 0, [], [1], [], [], []))

    root = _Obs(n=3)

    def fake_search_begin(obs, *world, **kw):
        return _SearchState(_Obs(n=3))  # fresh root each iteration

    def fake_search_step(search_id, select):
        a = select[0]
        # one step → terminal child; result encodes nothing, value is read via pv.value/_rollout below
        child = _Obs(n=3, result=0)
        child._chosen = a
        return _SearchState(child, searchId=search_id + 1)

    monkeypatch.setattr(ca, "search_begin", fake_search_begin)
    monkeypatch.setattr(ca, "search_step", fake_search_step)
    monkeypatch.setattr(ca, "search_end", lambda: None)

    # prior + value seams (no net): uniform prior; value = +1 for option 1, else 0 (option 1 is best).
    class _PV:
        def prior(self, obs):
            return [0.0] * len(obs.select.option)

        def value(self, obs, root_index):
            return 1.0 if getattr(obs, "_chosen", None) == 1 else 0.0

        def rollout_pick(self, obs):
            return [0]

    agent.pv = _PV()
    # rollout returns the child's value directly (terminal child → no further stepping)
    monkeypatch.setattr(
        agent, "_rollout", lambda state, ri: (agent.pv.value(state.observation, ri), (0.0, 0.0))
    )
    return agent, root


def test_ismcts_select_runs_and_returns_legal_option(monkeypatch):
    agent, root = _make_agent(monkeypatch)
    monkeypatch.setattr(agent.h, "_observe", lambda obs: None)
    monkeypatch.setattr(agent.h, "select", lambda obs: [0])
    out = agent.select(root)
    assert isinstance(out, list) and len(out) == 1
    assert out[0] in (0, 1, 2)  # a legal root option
    assert out[0] == 1  # the best (value +1) option wins the shared-tree visit race


def test_ismcts_respects_move_budget_anytime(monkeypatch):
    """With a near-zero budget the search returns immediately (best-so-far / fallback), never hangs."""
    agent, root = _make_agent(monkeypatch)
    agent.ismcts_max_iters = None  # pure anytime
    agent.move_budget_s = 0.0  # deadline already passed
    monkeypatch.setattr(agent.h, "_observe", lambda obs: None)
    monkeypatch.setattr(agent.h, "select", lambda obs: [0])
    import time

    t0 = time.time()
    out = agent.select(root)
    assert time.time() - t0 < 2.0  # returned quickly (anytime, no hang)
    assert isinstance(out, list) and len(out) == 1


def test_ismcts_emits_visit_distribution_distill_sample(monkeypatch):
    """When collecting, the emitted sample's policy is the IS-MCTS ROOT VISIT distribution (valid,
    non-clairvoyant target). We bypass the cg feature encoder (engine-bound) so _emit takes its
    un-encoded fallback branch, which stores ``policy`` directly = the softmax of the visit log-probs."""
    agent, root = _make_agent(monkeypatch, collect=True)
    monkeypatch.setattr(agent.h, "_observe", lambda obs: None)
    monkeypatch.setattr(agent.h, "select", lambda obs: [0])
    monkeypatch.setattr(agent.h, "deck", lambda: [])
    out = agent.select(root)
    assert out == [1]
    assert agent.samples, "ISMCTS collect=True must emit a distill sample"
    s = agent.samples[-1]
    pol = s.get("policy") or {}
    assert pol, "the emitted sample carries a policy distribution"
    assert abs(sum(pol.values()) - 1.0) < 1e-6  # normalized
    # the best option (1) carries the most policy mass (it won the visit race)
    assert max(pol, key=lambda a: pol[a]) == 1


if __name__ == "__main__":
    import inspect

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    print(f"{len(fns)} tests defined — run under pytest (they take a monkeypatch fixture)")
    for fn in fns:
        if inspect.signature(fn).parameters:
            print(f"  SKIP {fn.__name__} (needs the monkeypatch fixture)")
