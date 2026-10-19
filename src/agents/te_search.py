# SPDX-License-Identifier: LicenseRef-PTCG-ABC-Competition-Use-Only
"""Deterministic (CRN-testable) search seam for Config-E.

The agent's ISMCTS normally drives ``cg.api.search_begin/search_step`` against the FROZEN sdk/cg
engine's global ``agent_ptr``. That context seeds its RNG ONCE from ``std::random_device`` and never
resets it, so the search coin/shuffle stream advances across moves and games → identical
``(deck, engine_seed, agent_seed, iters)`` inputs produce different transcripts (the sole engine-side
source of Config-E non-determinism). We cannot edit sdk/cg, so this module reroutes the SAME cg.api
marshaling onto the TE Tier-2 build (``GAMBIT_ENGINE_LIB`` → ``training.te_engine``), which exposes the
additive ``AgentReseed`` export.

Determinism strategy: before every ``search_begin`` we reseed the TE agent context to
``crc32(agent_seed, world)`` — a PURE function of the deterministic determinized world and the agent
seed. This makes each search tree's coins reproducible and INDEPENDENT of process history (the reseed
overwrites whatever the stream was), which is exactly what defeats the "global agent_ptr advances
across games/arms" divergence. It does NOT force coin VALUES (manual_coin stays False) — coins are
still drawn from a seeded mt19937, so the coin DISTRIBUTION is preserved (reproducible-random, not
fixed). Distinct worlds get distinct streams → good coin diversity across ISMCTS iterations.

Only used when ``GAMBIT_DETERMINISTIC_SEARCH=1`` (wired from ``CynthiaV1.__init__``). The frozen cg.api
module globals are swapped in only for the duration of each call and restored in ``finally``, so no
other cg.api user is affected.
"""

from __future__ import annotations

import ctypes
import os
import zlib

import cg.api as _capi

# Set by CynthiaV1.__init__ (deterministic mode) to the current game's agent seed. Only one game runs
# at a time in the CRN harness, and only our agent searches, so a module global is safe here.
AGENT_SEED: int = 0

_TE_LIB = None
_TE_PTR = None


def _ensure():
    global _TE_LIB, _TE_PTR
    if _TE_LIB is not None:
        return
    from training.te_engine import get_engine

    eng = get_engine()  # TE build selected via GAMBIT_ENGINE_LIB (Tier-2 libcg_te_test)
    if not eng.has_reseed():
        raise RuntimeError(
            f"TE build {eng.lib_path} lacks AgentReseed — rebuild engine-src (engine-src/build.sh)"
        )
    _TE_LIB = eng.lib
    _TE_PTR = _TE_LIB.AgentStart()  # our own agent context (distinct from the frozen sdk/cg one)


def _reseed(world) -> None:
    seed = zlib.crc32(repr((int(AGENT_SEED), world)).encode("utf-8")) & 0xFFFFFFFF
    _TE_LIB.AgentReseed(_TE_PTR, ctypes.c_uint32(seed))


def _swap():
    """Point cg.api's module globals at the TE build for the call; return the prior values."""
    old_lib = _capi.lib
    old_ptr = _capi.__dict__.get("agent_ptr", None)
    _capi.lib = _TE_LIB
    _capi.agent_ptr = _TE_PTR
    return old_lib, old_ptr


def _restore(saved) -> None:
    old_lib, old_ptr = saved
    _capi.lib = old_lib
    if old_ptr is None:
        _capi.__dict__.pop("agent_ptr", None)
    else:
        _capi.agent_ptr = old_ptr


def search_begin(obs, *world, manual_coin: bool = False):
    _ensure()
    _reseed(world)  # pin the search RNG BEFORE the engine draws any coin/shuffle for this tree
    saved = _swap()
    try:
        return _capi.search_begin(obs, *world, manual_coin=manual_coin)
    finally:
        _restore(saved)


def search_step(search_id, select):
    _ensure()
    saved = _swap()
    try:
        return _capi.search_step(search_id, select)
    finally:
        _restore(saved)


def search_end():
    _ensure()
    saved = _swap()
    try:
        return _capi.search_end()
    finally:
        _restore(saved)


def enabled() -> bool:
    return os.environ.get("GAMBIT_DETERMINISTIC_SEARCH", "") in ("1", "true", "True")
