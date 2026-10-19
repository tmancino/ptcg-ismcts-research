# Exclusions

## Held back: competition engine (`ptcgProgram` / `sdk/cg` / `engine-src`)

The battle engine distributed for the Pokémon TCG AI Battle Challenge carries
`LicenseRef-PTCG-ABC-Competition-Use-Only`. That license says the engine is for
competition use only, must not be redistributed publicly, and that derived work
from the engine is "Pokémon Elements" under the competition rules.

Even though I want a research-only release of tooling around this domain, I do
**not** have a clear right to republish that third-party engine. It is excluded
here on purpose.

Also excluded:
- `sdk/cg/libcg*` binaries and frozen competition adjudicator
- Card image dumps and deck CSGs that embed Pokémon IP
- Large submission tarballs and trained weight blobs
- Internal agent-board / commercial roadmap notes

## Included: original research code

Information-Set MCTS, PIMC baselines, belief / attribution helpers, and design
notes that I authored for imperfect-information search. These still expect an
external engine API at runtime. Bring your own legal environment.
