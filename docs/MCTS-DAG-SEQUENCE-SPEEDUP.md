# Gambit — MCTS speedup via probabilistic DAG SEQUENCES (macro-actions / options over the TransitionDAG)

**Read-only design study, 2026-06-25.** Branch `research/gambit-mcts-dag-sequence`. No code changed except this doc.

**The question (from the lab lead):** *"Why can't we speed up MCTS by looking at probabilistic DAG
SEQUENCES instead of individual turns?"* Our ISMCTS (`agents/cynthia_agent.py::CynthiaV1`) expands one
decision per `search_step`. But we have an accreted `TransitionDAG` (`training/dag_ingest.py`) whose
frequent high-probability paths ARE multi-turn combo / forced-execution chains. **Steelman:** treat a
high-probability DAG sub-path as a *macro-action / option* — "run this whole sequence" in one expand —
so on near-deterministic chains the branching factor collapses and search converges in fewer sims.

This doc maps the idea to the literature, designs it concretely for Gambit, names the hard problems,
bounds the speedup, defines a minimal experiment, and gives a reuse-map of what already exists.

---

## 0. Verdict up front

**It is a real, well-grounded technique (options / macro-actions over MCTS) and it is worth a small,
gated prototype — but NOT as a search speedup in the naive sense. The DAG-sequence is best framed as a
candidate-action injection + value-bootstrap, not a tree-compression trick.** The single biggest risk
is **distribution shift compounding over a multi-step option**: a macro-action commits to L decisions
under a DAG built by an *older* policy against *older* opponents; a per-step error probability ε gives a
whole-line validity of ≈(1−ε)^L, so the longer the "speedup," the higher the chance the committed line
is stale/illegal/refuted. The de-blur RICH_KEY mitigates the imperfect-information half of this but not
the policy-staleness half. Mitigation: options never *commit* — they are scored as one extra candidate
against primitive actions, only proposed on high-support/high-purity chains, and interrupted the instant
the realized state leaves the stored path.

**Does `combo_path_search.py` already implement part of this? Partially — the mining half, not the
execution half.** It extracts high-probability sub-paths (the *macro-actions*) and even writes a search
*book*, but that book only **soft-biases the per-turn prior** (`combos_to_book` → `GAMBIT_CACHE_SEED` →
`NeuralPriorValue.prior`). Nothing in the repo **executes a stored DAG sub-path as a single option /
multi-step expand inside ISMCTS.** That executor is the missing piece (~one file + one `_evaluate`
branch).

---

## 1. Technique mapping (what this idea IS, precisely)

The idea is the intersection of three known frameworks. Naming them precisely keeps us honest about
what is novel (almost nothing — that's good) and what the known failure modes are.

### 1.1 Options / macro-actions over MCTS (the primary mapping)

This is the **Options framework** (Sutton, Precup & Singh 1999) applied to MCTS: an *option* is a
temporally-extended action `⟨I, π, β⟩` — an **initiation set** `I` (which info-sets the option may start
from), an internal **policy** `π` (here: "follow the stored DAG path's action token at each step"), and a
**termination condition** `β` (here: opponent disrupts / realized state diverges from the path / chain
end). "MCTS over options" / **macro-action MCTS** is exactly: at a search node, the candidate set is
*primitive actions ∪ a few applicable options*; expanding an option advances the simulation by its whole
sub-trajectory in one tree edge. This is standard in MCTS for games with forced tactical sequences and in
hierarchical planning. **Our DAG sub-path = a discovered option whose policy is a lookup table.**

### 1.2 MCTS with a learned/empirical transition + policy model (AlphaZero / MuZero family)

- **AlphaZero-style prior:** the DAG already serves this role — `dag_policy_targets` (visit-count policy)
  and `dag_value_targets` distill into the student net, and `combos_to_book` seeds the live search prior.
  A macro-action is the *discrete-option* generalization of "the prior says this action is good": instead
  of "this single action has high prior mass," it is "this *sequence* has high cumulative visit mass and
  a high cached leaf value."
- **MuZero-style learned dynamics:** the steelman's "evaluate the sequence via the DAG's cached
  aggregated value instead of a fresh rollout" is precisely a **learned/empirical transition+value model**
  standing in for the real environment over the option's span. The DAG IS our (tabular, info-set-keyed)
  learned model: `dag.terminal_value(leaf)` is the cached `v(s_L)`; the edge visit counts are the
  empirical `P(s_{t+1} | s_t, a_t)`. Bootstrapping the option's value from the DAG instead of stepping the
  engine R times is the actual compute win — it removes engine `search_step` round-trips *and* the leaf
  net eval for the spanned steps.

So the precise statement: **this is option-augmented ISMCTS where each option is an empirically-mined
high-probability path through an info-set TransitionDAG, valued by the DAG's cached aggregate (a tabular
MuZero-style dynamics/value model) and only re-grounded in the engine for legality + at the option's
exit.** None of these components is novel; the contribution is wiring our existing DAG as the option
library + dynamics model for our existing ISMCTS.

### 1.3 What it is NOT

- It is **not** a sound CFR/ReBeL-style imperfect-information solver — `MCTS-DESIGN.md` already declares
  ReBeL the "ceiling we skip." Options ride on top of the existing (deliberately-approximate) ISMCTS.
- It is **not** a way to make a *contested* node cheaper — options only collapse branching where a
  dominant successor already exists (see §4). On branchy nodes there is no high-probability path to
  follow, so no option is proposed and the search is byte-identical to today.

---

## 2. Concrete design for Gambit

Four mechanisms, each reusing existing assets. All env-gated and **anti-DQ**: an option is never forced;
if anything is off, selection degrades to today's primitive ISMCTS.

### 2.0 The engine fact that makes this implementable in OUR wrapper

`sdk/cg` is FROZEN and its search API is turn-by-turn: `search_begin(obs, *det) -> SearchState(.searchId)`,
`search_step(searchId, pick) -> SearchState`, `search_release(id)` / `search_end()`. There is **no native
"run this sequence" call** and we must not add one. **A macro-action is therefore a LOOP in our wrapper:**
a stored DAG path is executed by calling `search_step` for each step's option index, *validating legality
at each step against the live `obs.select.option`*, and stopping the moment the path no longer applies.
The option is OUR abstraction; the engine still sees primitive selections. This is exactly the shape of
`_rollout_fixed_depth` (a `while` loop of `search_step`s) — the executor is a sibling of it.

### 2.a Extract high-probability sub-paths as macro-actions  — **mostly DONE in `combo_path_search.py`**

`training/combo_path_search.py::search_combos(dag, ...)` already mines the strongest 3–5-edge chains:
`enumerate_paths` does beam + min-visit-pruned DFS (`--beam`, `--min-visits`), and `score_path` ranks by
`product = support · max(0, leaf_value)`, where `support = MIN edge-visits along the chain` (a chain is
only as reliable as its rarest link) and `leaf_value = dag.terminal_value(last node)`. Each mined combo
carries `node_keys`, per-step `actions` (the `opt_<i>:<CTX>` tokens), `edge_visits`, `support`, and
`leaf_value` — **exactly the fields an option needs.**

What to add for option use (a thin reader, not a re-mine):

- **Purity / determinism gate.** An option is only safe on a *near-deterministic* chain. Add, per step, a
  **branch-purity** `= visits(chosen succ) / Σ visits(all succ from that node)`. Mine options only where
  every step's purity ≥ `τ_pure` (e.g. 0.7) — this is the difference between "a frequent line" and "a
  *forced* line." `combo_path_search` already has the data (`_ranked_edges` sees all successor counts);
  it just isn't computed today.
- **Option library = `{ initiation_node_key : [option, ...] }`**, where each `option` is
  `(path_node_keys, path_action_tokens, support, purity_min, leaf_value)`. Persist it next to the book.

### 2.b Inject options as candidate moves alongside primitive actions  — **NEW (the missing executor)**

In `CynthiaV1.select()`, after `cand = top_actions` is chosen by the prior, look up
`option_lib.get(node_key(obs))`. For each applicable option, add a synthetic candidate
`("opt-macro", option)` to the `q` dict and evaluate it via a new `_evaluate_option` (§2.d). The decision
rule is unchanged: `best = max(q, key=q.get)`. If the winner is an option, `select()` returns **only the
option's FIRST primitive action** — the agent re-enters `select()` next decision and, if the realized
state still matches the path, the option is re-proposed and re-chosen, naturally walking the chain one
legal step at a time. **We never blind-commit the whole sequence into the real game; we commit one
engine-legal step and re-derive.** (This is the option-as-recommendation pattern, and it is what keeps it
anti-DQ.) Gate the whole block on `GAMBIT_DAG_OPTIONS=1`; off → byte-identical to today.

### 2.c Option termination / interruption (β)  — **NEW, mechanical**

An option terminates (is dropped, never proposed again this decision) when ANY of:

1. **Chain end** — the path's last node reached.
2. **State divergence** — `node_key(realized obs)` ≠ the path's expected next node-key. Because we
   re-derive the option at every `select()`, divergence is just "the option no longer appears in
   `option_lib[node_key(obs)]`," which is free.
3. **Legality break** — the path's next `opt_<i>` index is not in the live `obs.select.option`
   (`parse_token` → index, check membership). This is the §3(iii) validator and is mandatory.
4. **Opponent disruption** — any opponent action between our decisions changes `node_key`, so (2) fires
   automatically; no special handling.

Termination is therefore *implicit* in re-deriving the option library by the live node-key each turn —
the only explicit check is legality (3) inside the in-search rollout of the option (§2.d).

### 2.d Value a sequence via the DAG's cached aggregate, not a fresh rollout  — **NEW (the compute win)**

`_evaluate_option(obs, option, root_index)` mirrors `_evaluate` but replaces the deep rollout with a
**short engine-validated walk + DAG bootstrap**:

```
for each of D determinizations:
    ss = search_begin(obs, *det); st = ss
    for (step_node_key, opt_token) in option.path:
        i = parse_token(opt_token)
        if i not in st.observation.select.option:   # LEGALITY GATE (§3.iii)
            break                                    # validated-but-broken → bootstrap from here
        st = search_step(st.searchId, i)
        if st terminal: break
    # BOOTSTRAP: instead of R more rollout steps, read the DAG's cached aggregate value
    leaf_key = node_key(st.observation)
    v = dag.terminal_value(leaf_key)  if leaf_key in dag (terminal_count>0)
        else self.pv.value(st.observation, root_index)   # fall back to net/heuristic leaf
    total += v ; search_end()
return total / D
```

The win: an option that spans L steps replaces `L` rollout `search_step`s **and** the per-leaf net eval
across those steps with a single DAG dictionary lookup (`option.leaf_value` can even be used directly
without re-walking, when purity is high enough that the walk is a formality — a config choice
`GAMBIT_DAG_OPTION_TRUST`). The legality walk is cheap relative to a full `rollout_depth` playout, and on
a pure chain it almost always completes. **This is the MuZero-style "use the learned model's value over
the option span" step, grounded by the FROZEN engine only for legality.**

### 2.e How it composes with what's live today

- The **search cache / book** (`training/search_cache.py`, `GAMBIT_SEARCH_CACHE`) keys on the SAME
  `repr(tuple(int...))` node-key the option library uses → an option's leaf value can be served from the
  cached/booked `value_targets` for free.
- The **node-states / `node_research` layer** (PR #338) is the natural *option-validation harness*:
  `node_research.research_node(node_state, k, search_fn)` already re-runs ISMCTS K times from a stored mid-
  game node without replaying the game. Pointing it at an option's *initiation node* gives a cheap,
  apples-to-apples "primitive-ISMCTS-from-here" baseline to A/B the option against (see §5) — no new
  harness needed.

---

## 3. The hard problems (critical)

### 3.i Imperfect information — the node-key is a COARSE projection (blur)

`gambit_state_key` is a **public-info-only** projection (`dag_ingest.py`: the strategy-fusion firewall —
PRIVATE-field denylist `hand/facedown/hidden/deck/secret/prize_cards`). A single node-key therefore
**conflates many distinct hidden world-states.** A "probabilistic sequence" is a path over these
*aggregated* info-sets, so following it can step into a world where the stored action is **suboptimal or
illegal** for the realized (hidden) state, even though it was modal across the aggregate.

**How the de-blur RICH_KEY (`GAMBIT_RICH_KEY`, default-on) mitigates:** it appends ~6 *public* board dims
to the base 7-tuple — `lethal, combo_readiness, energy_gap, setup_completeness, bench[0..4],
opp_active_dmg, opp_bench_count, opp_wall, prize_liability` (`selfplay_mcts.rich_key_dims`). These split
strategically-distinct positions the coarse key averaged together (a healthy vs damaged bench; a wide vs
narrow opponent board; a Crustle wall vs a fragile active; favorable vs unfavorable prize exposure). A
combo line mined under the rich key is therefore conditioned on far more of the board, so the conflation
is *much* narrower and the modal action is far more likely to be the right one along the chain. Empirically
the rich key took the Lucario DAG to ~36k nodes (vs collapsed under-sampling) — i.e. the options are mined
over genuinely-distinguished positions.

**Residual risk (cannot be removed by a public key):** RICH_KEY adds only *public* dims. Two worlds that
differ **only in hidden cards** (opponent's hand contents, our prized cards, opponent's deck remainder)
STILL share a node-key. A combo line can be modal across that hidden-card distribution yet wrong for the
specific hidden state in *this* game — e.g. the opponent holds a counter (a Gust to disrupt the bench
setup, an Iono to break the hand the combo needs, a switch that dodges the lethal). The DAG cannot see
this; **only the per-step legality gate (§3.iii) and the determinization-averaged option value (§2.d)
defend against it** — and they only catch the cases that manifest as an *illegal next option* or a *low
averaged value*, not a hidden counter the opponent is holding but has not yet played. **This is the
irreducible reason options must remain candidates, never commitments.**

### 3.ii Distribution shift (the biggest risk)

The DAG accreted under an **older policy** (earlier student net / heuristic) and against the **then-current
opponent pool**. A macro-action implicitly asserts "this line is still good." Two compounding shifts:

- **Policy shift:** the chain's `leaf_value`/visit counts reflect how the *old* agent and *old* opponents
  continued. If our policy improved, the option may be dominated by a line the DAG never explored; if it
  regressed, the option may be overrated.
- **Opponent shift:** the meta rotates (`OPPONENT-BLINDSPOTS.md`, the leaderboard-deck exploiters); a combo
  that beat the old field may be refuted by a new deck.

**Compounding:** with per-step "still-the-best" probability `(1−ε)`, a length-L option's validity is
≈`(1−ε)^L` — the longer the speedup, the more fragile. **Mitigations:** (a) cap option length (L≤3–4);
(b) require recency/high support so options ride only well-trodden current lines; (c) **the option's value
is re-estimated by determinization-averaged engine walk + current `pv.value` leaf at the exit**, so a
stale option that no longer wins gets a low `q` and loses to primitives — distribution shift degrades the
*speedup*, not the *decision quality*, exactly because options compete rather than commit; (d) re-mine the
option library from a fresh DAG each training cycle (the DAG is already re-accreted continuously).

### 3.iii Legality — does the realized state admit the next stored action?

**Not guaranteed.** The stored action token is `opt_<i>:<CTX>` where `i` is the **option INDEX into that
decision's legal-option list** (`combo_path_search` documents this honestly), and the option list at the
realized state can differ in length/content from when the edge was recorded — so index `i` may be
out-of-range or point at a *different* card. **Validation/repair (mandatory, in §2.d's walk):**

- **Validate:** before each `search_step(i)`, check `i in st.observation.select.option` AND that the
  `select.context` matches the token's `:CTX` family. Mismatch → **terminate the option** (do not force).
- **Repair (optional, later):** when the records-level card decode is available (`combo_path_search`'s
  `card_index` from a `--records` file carries the actual played card-id), re-resolve the intended card to
  the current option index by card-id rather than positional index — robust to option-list reordering.
  Without the card decode, positional validation + terminate-on-mismatch is the safe floor.

Because the engine is the source of truth for legality and we step it for every option action, **an
option can never execute an illegal move** — the worst case is it terminates early and we fall back to a
primitive, i.e. no speedup but no error.

---

## 4. Speedup analysis — where it helps and where it does NOT

**Cost model (from `SPEEDUPS.md`):** per move, primitive ISMCTS does `K·D·(2+R)` engine FFI round-trips
(K candidates × D determinizations × (begin/step + R rollout steps)) plus up to `K·D` net leaf evals.
The rollout depth `R` is the multiplier that dominates.

**Where an option helps (the win):** on a **near-deterministic chain** (purity ≥ τ across L steps), an
option replaces the `R`-step rollout with an `L`-step *legality walk + DAG bootstrap* (§2.d). When trust
is high enough to skip even the walk (`GAMBIT_DAG_OPTION_TRUST`), the option's value is a single dict
lookup — `(2+R)` FFI calls → ~`1`. The deeper payoff is *search depth*: one option edge looks L decisions
ahead for the cost of one expand, so on forced lines (Pokémon combo execution: Rare-Candy → Stage-2 →
attach → KO; an OTK setup; a forced prize-race finish) the agent effectively searches L× deeper at fixed
sim budget. These are exactly the chains `combo_path_search` was built to mine. The speedup is therefore
**real but localized to forced/combo states**, and it stacks with the existing book/cache (the option's
leaf value can be a book hit) and with `SPEEDUPS.md` items #1/#3 (batched net evals, tree reuse).

**Where it does NOT help (be honest):**

- **Contested / branchy nodes** — when no successor dominates (purity < τ), no option is proposed; cost
  is *identical to today* plus a single cheap library lookup. These are also the nodes where decision
  quality matters most and where you would NOT want to follow a canned line. **Options give zero speedup
  exactly where search is hardest — which is fine, but it means this is not a general MCTS speedup.**
- **Early / setup turns with high legal-action fan-out** before any combo is online — sparse option
  coverage.
- **Novel/unseen info-sets** absent from the DAG — no option, no help.
- **When distribution shift is high** — the option walk completes but `pv.value` at the exit is low, so it
  loses to primitives: you paid the (small) walk cost for no benefit.

**Net:** expect a meaningful sims-to-decision / FFI-call reduction **on the subset of decisions that lie
on mined forced chains** (combo decks: a non-trivial fraction; control/grindy matchups: small), and ~zero
change elsewhere. This is a **targeted accelerator for forced lines**, not a blanket search speedup — and
its real value may be *deeper effective search on combos* more than raw wall-clock.

---

## 5. Minimal experiment to validate it

**Hypothesis:** option-augmented ISMCTS reaches equal-or-better decision quality with fewer engine
FFI calls / sims on combo-deck decisions, at no win-rate cost on the field.

**Smallest code change to prototype (reuse-maximal):**

1. `training/combo_path_search.py` — add a `--emit-options OPTIONS_JSON` flag + `combos_to_options()`
   (sibling of the existing `combos_to_book`) that writes `{initiation_node_key: [option,...]}` with the
   per-step **purity** computed from `_ranked_edges`' already-available successor counts. ~40 lines, pure,
   no engine. (The mining, scoring, node-key string form, and token parsing all already exist.)
2. `agents/cynthia_agent.py` — add `_evaluate_option()` (a sibling of `_evaluate` whose rollout is the
   legality-walk + DAG bootstrap of §2.d) and, in `select()`, an env-gated (`GAMBIT_DAG_OPTIONS=1`) block
   that loads the options JSON, looks up `node_key(obs)`, evaluates each applicable option into `q`, and
   returns the option's first action when it wins. ~60 lines. Off by default → byte-identical to today.

**Measure (three numbers, all on the existing gym):**

- **sims-to-decision / engine-FFI-calls per move** — instrument `_evaluate`/`_evaluate_option` to count
  `search_begin/step` calls; compare options-ON vs OFF at **equal wall-clock budget** (`GAMBIT_MOVE_BUDGET_S`
  fixed). Expect fewer FFI calls per decision on combo-deck moves.
- **decision quality at equal wall-clock** — using the **`node_research` layer (PR #338) as the oracle**:
  pick a set of stored combo-initiation node-states, run a *long* primitive ISMCTS (`research_node`, large
  K) to get a gold per-node action distribution, then measure top-1 agreement of (a) short primitive
  ISMCTS vs (b) short option-augmented ISMCTS against that oracle. Options should match the oracle's combo
  action in fewer sims.
- **win-rate on the field** — `arena/gym_eval.py` vs the opponent registry (combo decks: Dusknoir-OTK,
  RagingBolt-OTK, Pecharunt; plus the Crustle/control matchups as the no-help control), options-ON vs OFF.
  **Gate:** options must be **≥ primitive win-rate** (non-regression) — the speedup is only banked if
  quality holds. Use `node_research --filter contested` to oversample the hard nodes for the quality probe.

**Decision rule:** ship the option layer (still env-gated) iff (FFI calls per combo-decision drop
materially) AND (oracle-agreement is ≥ primitive at equal budget) AND (field win-rate non-regressed).
Otherwise it stays a research artifact — the cost of trying is ~100 lines, all reusing existing modules,
and the prototype is fully anti-DQ (off by default, options never commit).

---

## 6. Reuse map — what exists vs what is missing

| Component | Status | Where |
|---|---|---|
| Mine high-probability sub-paths (the macro-actions) | **EXISTS** | `training/combo_path_search.py::search_combos` / `enumerate_paths` / `score_path` (beam + min-visit prune; support=MIN edge-visits; product=support·leaf_value) |
| Per-step **purity / determinism** of a chain | **MISSING (data exists)** | compute in `combo_path_search._ranked_edges` (sees all successor counts) — not surfaced today |
| Turn a chain into a search artifact | **EXISTS but BOOK-only** | `combo_path_search.combos_to_book` → `value/policy_targets` JSON → `GAMBIT_CACHE_SEED` |
| **Soft-bias** the per-turn prior from chains | **EXISTS (this is the only "DAG-sequence influence" that's live)** | book → `search_cache` → `NeuralPriorValue.prior` (`_book_policy_to_logits`) |
| **Execute a chain as a multi-step option in ISMCTS** | **MISSING — the core new piece** | new `CynthiaV1._evaluate_option` + `select()` gate; `combos_to_options` emitter |
| Per-step **legality validation** of a stored action | **MISSING (token parser exists)** | `dag_ingest.parse_token` recovers the option index; the membership check vs live `obs.select.option` is new |
| **DAG cached value** to bootstrap an option leaf | **EXISTS** | `TransitionDAG.terminal_value` + `search_cache`/book `value_targets` |
| Cheap **re-search-from-a-stored-node** harness (for the experiment oracle + option validation) | **EXISTS** | `training/node_research.py::research_node/research_nodes` + `selfplay_mcts` node-state JSONL (PR #338) |
| De-blur richer node-key (narrows the info-set conflation options run on) | **EXISTS** | `selfplay_mcts.rich_key_dims` (`GAMBIT_RICH_KEY`, default-on) — 7 base + ~6 board dims |
| Offline combo TEACHERS (record generators, not in-search) | **EXISTS, orthogonal** | `combo_teacher.py` (forced opening-hand + `ComboPriorityPilot`), `synthetic_combo_dag.py` (ground real edges as wins), `combo_discovery.py` / `combo_bias.py` (validate + prior-bias) |
| Live combo **detection** as node-key state (not execution) | **EXISTS** | `agents/coa_combos.py::detect_combos` → `orb_features.combo_readiness` → RICH_KEY dim |
| Engine "run a sequence" primitive | **NONE & must not add** (`sdk/cg` FROZEN) — macro = a `search_step` loop in OUR wrapper | `sdk/cg/api.py` `search_begin/step/release` |

**One-line summary of the gap:** the lab already *mines* DAG sequences and *soft-biases the prior* with
them; it has never *executed a sequence as a single MCTS option with a DAG-bootstrapped value*. That
executor — ~100 lines, all reusing `combo_path_search` + `node_research` + the search API loop — is the
entire prototype.

---

## 7. Recommendation

Build the **gated prototype** (§5). It is cheap (~100 lines, reuse-maximal), fully anti-DQ (off by
default, options propose-not-commit, engine validates every step), and tests a clean hypothesis. Frame
it correctly to stakeholders: **this is a targeted accelerator for forced/combo lines (and a way to search
those lines deeper), not a general MCTS speedup** — it does nothing on contested nodes, which is the
honest and acceptable scope. The decisive risk to watch in the experiment is **distribution shift over the
option span**; the design contains it by never committing the line and re-valuing it against the current
policy at the exit, so the worst realistic outcome is "no speedup," not "worse play."
