# IS-MCTS research for imperfect-information TCG play

Released for research purposes only. Commercial use requires written permission from Terminus Est AI.

Copyright (c) 2026 Terminus Est AI

## IP notice

Pokémon and Pokémon Trading Card Game are trademarks of Nintendo / Creatures Inc. / GAME FREAK. This repository is unaffiliated. No official engine binaries, card art, or other Pokémon Elements are included. See `EXCLUSIONS.md`.

## Why this exists

Collectible-card games with hidden information are proxies for high-stakes decision making in extremis under incomplete information. Perfect-information rollouts (PIMC) look strong and then fail for known reasons (strategy fusion, non-locality). Information-Set MCTS forces a single action distribution per information set. That is the research point of this extract.

## What is in here

- `src/agents/ismcts.py` — Information-Set MCTS
- `src/agents/mcts_*.py`, `pimc_anytime.py`, belief / leaf helpers
- `src/agents/obs_attribution.py` — decision attribution toolkit
- `tools/` — smoke and calibration helpers
- `docs/MCTS-DESIGN.md` — design notes
- `tests/` — unit tests (may require a local engine mock)

## What is not in here

The third-party competition engine and any Pokémon Elements. Details in `EXCLUSIONS.md`.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q || true   # some tests need an engine stub you provide
```

Wire your own legal game/engine adapter to the search API expected by `ismcts.py`.

## Results

On the Kaggle Pokémon TCG AI Battle ladder I used this search stack as part of an agent that reached the top ~11%. Exact ladder numbers move; treat that as historical context, not a live claim.

## Limitations

- Without the excluded engine, this is a research library plus tests, not a playable bot out of the box.
- Competition rules still govern any reuse of competition materials you obtain yourself.

## License

PolyForm Noncommercial License 1.0.0. See `LICENSE` and `NOTICE`.
