# Gambit versioned agents (the SFB/kirk pattern)

Every agent is a versioned `<line>-vN` declared by a **TOML agent card** in this dir,
exactly like kirk's `prometheus-v1/2/3.toml`. The card is the single source of truth for
an agent's identity, model refs, lineage, search/deck config, and rubric.

## Anatomy of an agent
- **Card**: `agents/<line>-vN.toml` — `[agent]` id/line/version/entrypoint/recipe/status,
  `[lineage]` warm_start_from + notes, `[model]` registered-model name + checkpoint,
  `[search]`/`[deck]`/`[curriculum]`/`[rubric]`.
- **Code**: `[agent].entrypoint = "module:Class"` → a `GambitAgent` subclass in this package
  (`base_agent.py`). The base wraps `select()`+`deck()` into the Kaggle contract
  `agent(obs_dict)->list[int]` with a guaranteed legal fallback.
- **Weights/data**: `DATA/gambit/<line>/vN/` — DVC-tracked, never in git (`/te-training-policy`).
- **Registered model**: `te-gambit-<line>-<role>-vN` in MLflow (mirrors `te-kirk-<line>-<role>-vN`).

## Lineage & warm-starts (the SFB lesson)
A new version warm-starts from a specific prior checkpoint, recorded in `[lineage].warm_start_from`
(e.g. SFB: "v19 iter 4 is the correct warm-start for v20+"). Always pin the exact predecessor
checkpoint, not just the version — engine changes can invalidate cross-version comparisons
(SFB re-baselined after engine fixes; same applies here — bump only with `verify_engine.py`
green and the engine manifest unchanged, or re-baseline).

## Naming
- `line` = an agent family with an evocative name (kirk uses `prometheus`/`tiberius`;
  Gambit uses `baseline`, `cynthia`, …). `vN` increments per trained iteration/recipe change.
- Checkpoints & eval runs: `vN[_tag][_timestamp]` (e.g. `cynthia-v1_selfplay_20260623`).

## Running / comparing versions (A/B)
```bash
python scripts/verify_engine.py                       # engine must be frozen
docker run --rm --platform linux/amd64 -v "$PWD":/gambit -w /gambit \
  -e PYTHONPATH=/gambit/sdk python:3.11-slim \
  python arena/arena.py --p0 cynthia-v1 --p1 baseline-v1 --games 200
```
The arena resolves any `<line>-vN` id through `agents/registry.py`. `random`/`sample` remain
as built-in opponents.

## Lifecycle
`planned` → `training` → `active` → `archived`. Track every version's eval (win-rate vs
`baseline-v1` and vs the previous version) in MLflow; promote only on a decisive A/B win.

## Current roster
| id | line | recipe | status |
|---|---|---|---|
| `baseline-v1` | baseline | random (eval floor) | active |
| `cynthia-v1` | cynthia | A — budgeted ISMCTS | planned |
