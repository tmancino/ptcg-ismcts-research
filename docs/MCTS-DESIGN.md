# Gambit — MCTS design: belief-weighted ISMCTS (the competitive-play engine)

**Goal (clear + SOTA).** Assign a **win-probability / best-action-probability to every action**
(play/attach/evolve/attack/retreat, and the deck-build choice) by searching over a **belief
distribution about hidden cards** — our deck remainder + the opponent's hand & deck "as we put them
on." This is **belief-weighted Information-Set MCTS (ISMCTS) with determinization** — the SOTA family
for imperfect-information card games (Cowling et al. 2012), upgraded AlphaZero-style with a neural
prior/value. It is *where we actually learn to play competitively*; the per-archetype `TransitionDAG`
it builds is the distillation signal for the student + teachers.

## Why this is SOTA (and the naive traps it avoids)
- **ISMCTS, not naive PIMC.** Keep ONE tree keyed by the **information set** (public obs), sampling a
  determinization per iteration to decide legal actions — this avoids **strategy fusion** (the search
  "cheating" by playing differently in worlds it can't distinguish) and non-locality, the known PIMC
  flaws. Our `gambit_state_key` (public-obs-only) IS this firewall at the data level.
- **Belief-weighted determinization beats uniform.** Sample opponent worlds from a real belief
  (below), not uniformly over legal cards.
- **Neural prior/value over the search** = AlphaZero-for-imperfect-info. The warm-started policy-value
  net guides rollouts (validated: deep search-over-heuristic 29.2% > 24.6% heuristic).
- **Frontier we deliberately DON'T pay for:** ReBeL / Player-of-Games (CFR over public-belief states)
  is the theoretical SOTA for imperfect info, but impractical under a per-match time bank. Belief-ISMCTS
  + neural prior/value is the right target; ReBeL-style is the ceiling we skip.

## The belief pipeline (what determinizations are sampled from)
The "DAG chain" is conditioned on a belief that **starts from the meta and sharpens with evidence**:

1. **Population prior** `P(opp archetype)` ← `intel/meta_analysis.py` — each archetype's frequency this
   round (how many opponents pilot it). The belief BEFORE the opponent reveals anything.
2. **Bayesian posterior** `P(archetype | revealed cards)` ← `intel/analyzer.py` (card-frequency Bayes)
   sharpens the prior every turn as cards are played. (This is the archetype-posterior Orb input.)
3. **Conditional hidden state** `P(opp hand + deck remainder | archetype)` ← the archetype's canonical
   decklist minus revealed cards, respecting card counts.
4. **Our side** `P(our deck remainder | known draws/hand/discard)` — **prized-card-safe**: 6 prize cards
   are hidden; the belief must respect deck composition and never sample an illegal world.
5. **Determinize + search**: draw full concrete worlds from (3)+(4) weighted by (2); ISMCTS searches
   each via the engine's native `SearchBegin/Step`; aggregate per action → **visit-count policy +
   mean value = best-action-prob / win-prob** → fold into the per-archetype `TransitionDAG`.

"What we put the opponent on" = the posterior (2), seeded by the meta (1), refined by revealed cards.

## Per-archetype sharding (keeps DAGs manageable)
One persistent `TransitionDAG` **per identified archetype** (`DATA/gambit/dags/<archetype>.json`),
accumulated additively across self-play runs. A single monolithic DAG over all matchups would explode;
per-archetype shards stay bounded and each distills into that archetype's pilot teacher (MOPD), routed
at inference by the archetype posterior. #teachers ≈ #identified archetypes (~10–20), not a ship-time
cost (teachers don't ship — only the distilled student does); the real budget is **games per shard**.

## Maps onto existing assets (the one missing build = the belief sampler)
- prior → `intel/meta_analysis.py`; posterior → `intel/analyzer.py`; conditional → archetype decklists.
- determinize + search → `agents/cynthia_agent.py` (`_evaluate`/`_rollout`, `determinizations`,
  `privileged` hook); records + DAG → `training/dag_ingest.py`; self-play loop → `training/selfplay_mcts.py`.
- **TODO (belief sampler):** fuse (1)–(4) into the determinizer so worlds are drawn from the meta-seeded,
  evidence-updated, prized-card-safe belief (today `cynthia` determinizes more simply / uses `privileged`).

## Eval (is the win-prob any good?)
Calibrate predicted per-action win-prob vs realized outcomes (reliability curve); ablate uniform vs
meta-prior vs full-posterior determinization on the gym; confirm more determinizations → better, and
the bank governor spends them on decisive nodes at test time.
