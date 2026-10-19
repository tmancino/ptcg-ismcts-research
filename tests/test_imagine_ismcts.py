"""IS-MCTS-over-imagination — contract tests (agents/imagine_engine.py ImagineSearchSeam +
agents/ismcts.py lazy-leaf support).

Load-bearing invariants (user rulings, 2026-07-16):
  • DEFAULT OFF — GAMBIT_IMAGINE_ENGINE unset ⇒ enabled() False ⇒ the agent never touches the module.
  • WORK-OR-FAIL — knob ON + a broken/missing Tier-3 engine ⇒ ImagineError raised, NEVER a silent
    fall-back to the native seam (a broken engine must not fake a null A/B).
  • LAZY LEAF — run_ismcts resolves a CALLABLE leaf exactly ONCE per iteration (the terminal playout
    is the expensive unit; intermediate probes' thunks must never run).

The engine-REAL actuation fire-smoke (real net, real game, counters>0, per the
primitive-actuation-test-first rule) lives in scripts/imagine_ismcts_smoke.py — run on the Studio.
"""
from __future__ import annotations

import pytest

im = pytest.importorskip("agents.imagine_engine")
ismcts = pytest.importorskip("agents.ismcts")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("GAMBIT_IMAGINE_ENGINE", "GAMBIT_IMAGINE_TURNS", "GAMBIT_IMAGINE_LIB", "GAMBIT_STRICT"):
        monkeypatch.delenv(k, raising=False)
    im.reset_state()
    yield
    im.reset_state()


# ── default OFF ─────────────────────────────────────────────────────────────────────────────────

def test_default_off():
    assert im.enabled() is False, "unset GAMBIT_IMAGINE_ENGINE must be OFF (byte-identical agent)"


def test_turns_default_two(monkeypatch):
    assert im.turns() == 2
    monkeypatch.setenv("GAMBIT_IMAGINE_TURNS", "5")
    assert im.turns() == 5


# ── WORK-OR-FAIL: broken engine raises, never a silent fallback ─────────────────────────────────

def test_seam_raises_on_missing_lib(monkeypatch):
    monkeypatch.setenv("GAMBIT_IMAGINE_ENGINE", "1")
    monkeypatch.setenv("GAMBIT_IMAGINE_LIB", "/nonexistent/libcg_te_train.dylib")
    with pytest.raises(im.ImagineError):
        im.ImagineSearchSeam("sbi-blob", 0, lambda o: [0], lambda o: [0.0], lambda o, r: 0.0,
                             list(range(60)))


def test_seam_raises_again_after_latch(monkeypatch):
    """A failed load LATCHES: the next attempt raises too (never a half-configured knob)."""
    monkeypatch.setenv("GAMBIT_IMAGINE_ENGINE", "1")
    monkeypatch.setenv("GAMBIT_IMAGINE_LIB", "/nonexistent/libcg_te_train.dylib")
    for _ in range(2):
        with pytest.raises(im.ImagineError):
            im.ImagineSearchSeam("sbi", 0, lambda o: [0], lambda o: [0.0], lambda o, r: 0.0,
                                 list(range(60)))


def test_imagined_leaf_value_raises_without_sbi(monkeypatch):
    monkeypatch.setenv("GAMBIT_IMAGINE_ENGINE", "1")
    with pytest.raises(im.ImagineError):
        im.imagined_leaf_value(None, ((), (), (), (), (), ()), 0,
                               lambda o: [0], lambda o, r: None, lambda o, r: 0.0, list(range(60)))


def test_open_deck_must_be_60():
    with pytest.raises(ValueError):
        im._legal60(list(range(59)))


# ── LAZY LEAF: run_ismcts resolves exactly one callable per iteration ───────────────────────────

def test_run_ismcts_resolves_callable_leaf_once_per_iteration():
    """Fake seam: 2 root options, each child terminal-ish. Leaves are THUNKS with a counter — after
    N iterations exactly N thunks must have run (one consumed leaf per iteration, no extras)."""
    ran = {"n": 0}

    def make_thunk(v):
        def t():
            ran["n"] += 1
            return v
        return t

    def search_fn(world, path):
        if len(path) == 0:
            return ([0, 1], {0: 0.5, 1: 0.5}, make_thunk(0.0), False)
        # child nodes: leaf thunks, non-terminal so expansion consumes the child probe's thunk
        return ([], {}, make_thunk(1.0 if path[0] == 0 else -1.0), True)

    out = ismcts.run_ismcts(
        root_legal=[0, 1],
        determinize_fn=lambda i: (i,),          # fresh world object per iteration
        search_fn=search_fn,
        deadline_fn=lambda: False,
        max_iterations=6,
    )
    assert out["iterations"] == 6
    assert ran["n"] == 6, f"exactly one thunk per iteration must run, got {ran['n']}"
    assert out["action"] == 0, "the +1-leaf edge must win the visit race"


def test_run_ismcts_float_leaf_unaffected():
    """A float-returning search_fn (the native seam) is byte-identically supported."""
    def search_fn(world, path):
        if len(path) == 0:
            return ([0, 1], {0: 0.5, 1: 0.5}, 0.0, False)
        return ([], {}, 1.0 if path[0] == 1 else -1.0, True)

    out = ismcts.run_ismcts(root_legal=[0, 1], determinize_fn=lambda i: (i,),
                            search_fn=search_fn, deadline_fn=lambda: False, max_iterations=6)
    assert out["action"] == 1


# ── seam counters exposed for the actuation probe ───────────────────────────────────────────────

def test_seam_counters_shape():
    c = im.seam_counters()
    for k in ("fired", "recon_calls", "abandoned", "playouts", "playout_steps", "cap_leaves"):
        assert k in c and c[k] == 0
