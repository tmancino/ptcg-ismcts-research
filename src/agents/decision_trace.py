"""Per-decision provenance trace — WHY the agent picked what it picked, recorded at the source.

Why this exists (user, 2026-08-01): "this data needs to be encoded in the log so we can retrieve it
at least in test harness games so we can audit them".

A Kaggle episode is written by the GAME ENGINE, so it records the decision asked, the options
offered, and the option taken — never our reasoning. Which primitive fired, whether a guard overrode
the net, what the search valued: all of that lives inside our process and died with it. For ladder
games already played it is unrecoverable. This module makes it recoverable for every game we run
ourselves, from here on.

WHAT MAKES IT HONEST. The agent's selection is a PIPELINE — the search proposes, then each guard
stage may override in a fixed order:

    search pick -> shield -> hard_seq -> registry guards -> lillies_defer -> sequence_rerank -> final

We record each stage's input and output. So "which primitive governed this answer" is an OBSERVED
DIFF (the stage whose output differs from its input is the one that governed it), not a story told
after the fact. A stage that fires and AGREES with the search is recorded as agreeing — that is a
different fact from overriding, and conflating the two would misread the audit.

SIZE. A trace is one JSON line per decision, and a game is 100-160 decisions. That is small next to
the replay itself, but a smoke test is many games, so by DEFAULT only the FIRST game of a run is
traced (user: "If its large we can only do the 1st game of any smoke test"). Widen deliberately with
GAMBIT_DECISION_TRACE_GAMES.

SWITCHES (all default OFF — an untraced run is byte-identical and pays nothing):
  GAMBIT_DECISION_TRACE=1              turn tracing on
  GAMBIT_DECISION_TRACE_DIR=<dir>      where traces land (default: ./decision-traces)
  GAMBIT_DECISION_TRACE_GAMES=all|<N>  how many games to trace (default: 1, the first)

OUTPUT. One file per traced game, `<game_id>.trace.jsonl`, written INCREMENTALLY — each decision is
flushed as it completes, so a crashed or killed run still leaves a readable audit of everything up
to the failure (buffering it to the end would lose exactly the run you most want to inspect).
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Optional

_TRUE = ("1", "true", "True", "yes", "on")

_lock = threading.Lock()
_state: dict[str, Any] = {
    "games_started": 0,
    "game_id": None,
    "path": None,
    "handle": None,
    "decision_idx": 0,
    "dropped": 0,
}


def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return str(e.get("GAMBIT_DECISION_TRACE", "")) in _TRUE


def _game_budget(env=None) -> int:
    """How many games to trace. Default 1 — the first game only."""
    e = os.environ if env is None else env
    raw = str(e.get("GAMBIT_DECISION_TRACE_GAMES", "")).strip()
    if raw.lower() == "all":
        return -1
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 1


def _trace_dir(env=None) -> str:
    e = os.environ if env is None else env
    return str(e.get("GAMBIT_DECISION_TRACE_DIR", "") or "decision-traces")


def begin_game(game_id: str, meta: Optional[dict] = None, env=None) -> Optional[str]:
    """Open a trace for a new game. Returns the path, or None when this game is not being traced.

    Games past the budget are skipped SILENTLY at the record level but counted, and the count is
    reported by `finish_game`, so a partial audit can never be mistaken for a complete one.
    """
    if not enabled(env):
        return None
    with _lock:
        _close_locked()
        index = _state["games_started"]
        _state["games_started"] = index + 1
        _state["decision_idx"] = 0
        budget = _game_budget(env)
        if budget >= 0 and index >= budget:
            _state["game_id"] = None
            _state["path"] = None
            _state["dropped"] = _state["dropped"] + 1
            return None
        directory = _trace_dir(env)
        try:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"{game_id}.trace.jsonl")
            handle = open(path, "w", encoding="utf-8")
        except OSError:
            # Tracing is diagnostics: it must never take a run down.
            _state["game_id"] = None
            _state["path"] = None
            return None
        _state["game_id"] = game_id
        _state["path"] = path
        _state["handle"] = handle
        _write_locked({
            "kind": "game",
            "game_id": game_id,
            "started_at": time.time(),
            "game_index": index,
            "meta": meta or {},
        })
        return path


def record_decision(
    *,
    turn: Optional[int] = None,
    seat: Optional[int] = None,
    context: Optional[str] = None,
    n_options: Optional[int] = None,
    options: Any = None,
    search_pick: Any = None,
    final: Any = None,
    stages: Optional[list] = None,
    rules: Optional[list] = None,
    search: Optional[dict] = None,
    elapsed_ms: Optional[float] = None,
    env=None,
) -> None:
    """Append one decision.

    `stages` is the ordered list of {name, before, after, changed} for the guard pipeline — the
    provenance. `rules` names the registry guards that were evaluated and which of them adopted.
    `governed_by` is derived here rather than by the reader: the LAST stage that changed the answer
    is the one that governed it, and when nothing changed the search governed it.
    """
    if not enabled(env):
        return
    with _lock:
        if _state["handle"] is None:
            return
        idx = _state["decision_idx"]
        _state["decision_idx"] = idx + 1
        governed = "search"
        for stage in stages or []:
            if stage.get("changed"):
                governed = stage.get("name") or governed
        _write_locked({
            "kind": "decision",
            "i": idx,
            "turn": turn,
            "seat": seat,
            "context": context,
            "n_options": n_options,
            "options": options,
            "search_pick": search_pick,
            "final": final,
            "governed_by": governed,
            "overridden": governed != "search",
            "stages": stages or [],
            "rules": rules or [],
            "search": search or {},
            "elapsed_ms": elapsed_ms,
        })


def finish_game(result: Optional[dict] = None, env=None) -> None:
    """Close the current trace, recording how many games went untraced."""
    if not enabled(env):
        return
    with _lock:
        if _state["handle"] is not None:
            _write_locked({
                "kind": "result",
                "decisions": _state["decision_idx"],
                "games_not_traced": _state["dropped"],
                "result": result or {},
            })
        _close_locked()


def current_path() -> Optional[str]:
    return _state["path"]


def _write_locked(row: dict) -> None:
    handle = _state["handle"]
    if handle is None:
        return
    try:
        handle.write(json.dumps(row, default=str, ensure_ascii=False))
        handle.write("\n")
        # Flush per row: a killed run must still leave a readable audit up to the failure.
        handle.flush()
    except (OSError, TypeError, ValueError):
        pass


def _close_locked() -> None:
    handle = _state["handle"]
    if handle is not None:
        try:
            handle.close()
        except OSError:
            pass
    _state["handle"] = None
