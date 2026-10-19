# Gambit agents — this is where our work happens

Everything else is fixed reference:
- `sdk/cg/` — the **frozen** competition engine (gameplay; never edit — see `sdk/cg/DO-NOT-EDIT.md`).
- `arena/` — a thin, faithful harness that runs agents against the engine (don't put strategy here).
- `agents/` — **our agents.** All development lives here.

## The contract (what every agent implements)
```python
def agent(obs_dict: dict) -> list[int]:
    # obs.select is None  -> deck selection: return the 60 card IDs.
    # else: return option indices, each 0 <= i < len(obs.select.option),
    #       length in [minCount, maxCount], no duplicates.
    # MUST NOT crash (always return a legal fallback). MUST respect the per-move time limit.
```
Whose turn / terminal are read from `obs["current"]["yourIndex"]` / `["result"]` (see arena).

## Match-time constraint (drives every design)
Likely **CPU-only, tight per-move budget** at Kaggle eval. Train heavy (Studio Blackwell + GCP),
ship a small artifact, and at match time run a *budgeted* search or a tiny net. See
`../research/ARCHITECTURE-RECIPES.md`.

## Roadmap (recipes)
- **A — Budgeted ISMCTS** (build first): MCTS over the engine's native
  `search_begin/step/end` API + a small policy/value net prior, determinizing hidden info.
  Reference implementation: `../research/kiyotah-rl-mcts/` (the official sample IS Recipe A).
- **B — Distilled policy/value net** (DeepNash-shaped, near-zero search at inference).
- **C — Depth-limited CFR / R-NaD** (game-theoretic; Strategy-track paper bet).

## TE reuse
kirk (SFB self-play RL + dossier opponent-model + COA enumerator) and the KRIEGSPIEL
objective registry (BC→RLOO/REINFORCE→PPO/GRPO→optional DPO). Train where the GPU is; the
agent shipped to Kaggle must be CPU-fast.

## Running an agent in the arena
Add it to the `AGENTS` registry in `arena/arena.py`, then:
```bash
python scripts/verify_engine.py   # gate: engine unchanged
docker run --rm --platform linux/amd64 -v "$PWD":/gambit -w /gambit \
  -e PYTHONPATH=/gambit/sdk python:3.11-slim \
  python arena/arena.py --games 50 --p0 <your_agent> --p1 random
```
