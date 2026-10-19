"""Tests for the Gambit MCTS self-play → per-archetype DAG generator (``training/selfplay_mcts``).

Two layers (same split as test_dag_ingest):

  (a) BASE-PYTHON unit tests of the PURE record-emission core (``decision_records`` / ``terminal_record``
      / ``outcome_for``). Synthetic decided-node inputs → assert the emitted dicts match EXACTLY the
      edge/terminal schema ``training.dag_ingest.populate_dag_from_mcts`` ingests (int node keys,
      ``opt_<i>:<CTX>`` tokens, visits/value on edges, terminal_value/count on terminals). No cg, no
      kriegspiel — runs on this MacBook.

  (b) ``pytest.importorskip("cg")`` INTEGRATION test that drives 1–2 short self-play games through the
      real engine + capturing agent and asserts a non-empty DAG (nodes + edges) re-serializes. Skips
      on the MacBook (engine is x86-64 Linux); runs on Studio / the amd64 container.

Run: cd .../GAMBIT && python3 -m pytest tests/gambit/test_selfplay_mcts.py -q
"""

import os
import sys

import pytest

GAMBIT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if GAMBIT not in sys.path:
    sys.path.insert(0, GAMBIT)

from training import selfplay_mcts as SP  # noqa: E402  (pure core imports without cg/kriegspiel)

# The exact keys populate_dag_from_mcts reads off each record shape (the contract under test).
EDGE_KEYS = {"node", "action", "succ", "visits", "value"}
TERMINAL_KEYS = {"node", "terminal_value", "count"}


# ── (a) PURE record-emission core ─────────────────────────────────────────────────────────────────


def test_decision_records_schema_and_int_keys():
    node = (1, 2, 3, 2, 0, 1, 4)
    succ = (1, 2, 3, 1, 0, 1, 4)
    per_action = {0: 0.6, 1: -0.1, 2: 0.2}
    recs = SP.decision_records(node, per_action, chosen_index=0, determinizations=16, succ_key=succ)

    assert len(recs) == 3  # one edge per searched candidate
    for r in recs:
        assert set(r) == EDGE_KEYS  # EXACT edge schema
        assert all(isinstance(x, int) for x in r["node"])  # node key is all-int
        assert all(isinstance(x, int) for x in r["succ"])  # succ key is all-int
        assert isinstance(r["visits"], int) and r["visits"] >= 1
        assert isinstance(r["value"], float)
        assert r["action"].startswith("opt_")
    # Q-weighted visit allocation (the iter-9 fix): budget preserved (~determinizations*n) and the
    # highest-Q action gets STRICTLY more visits than the lowest-Q one (non-uniform policy signal).
    by_val = sorted(recs, key=lambda r: r["value"])
    assert by_val[-1]["visits"] > by_val[0]["visits"]  # high-Q action accrues more visits
    assert abs(sum(r["visits"] for r in recs) - 16 * 3) <= 3  # total search budget ~preserved


def test_decision_records_chosen_edge_gets_successor_others_self_loop():
    node = (0, 1, 1, 1, 0, 0, 2)
    succ = (0, 1, 1, 2, 0, 0, 2)
    recs = SP.decision_records(
        node, {0: 0.5, 3: 0.1}, chosen_index=0, determinizations=8, succ_key=succ
    )
    by_action = {r["action"]: r for r in recs}
    assert by_action["opt_0"]["succ"] == list(succ)  # chosen edge → observed successor
    assert by_action["opt_3"]["succ"] == list(node)  # non-chosen edge self-loops to node


def test_decision_records_stamps_context_token():
    node = (1, 0, 0, 1, 0, 0, 3)
    per_action = {0: 0.3, 1: 0.4, "__ctx__": "ATTACK"}  # context carrier rides in the q-map
    recs = SP.decision_records(node, per_action, chosen_index=1, determinizations=4)
    actions = {r["action"] for r in recs}
    assert actions == {"opt_0:ATTACK", "opt_1:ATTACK"}  # __ctx__ produced no record, stamped tokens
    assert all(set(r) == EDGE_KEYS for r in recs)


def test_decision_records_no_succ_self_loops_chosen():
    node = (2, 1, 1, 1, 1, 1, 1)
    recs = SP.decision_records(node, {0: 0.9}, chosen_index=0, determinizations=4, succ_key=None)
    assert recs[0]["succ"] == list(node)  # unknown successor → self-loop


def test_decision_records_visits_floor_one():
    recs = SP.decision_records((0,), {0: 0.0}, chosen_index=0, determinizations=0)
    assert recs[0]["visits"] == 1  # never zero visits


def test_terminal_record_schema():
    r = SP.terminal_record((1, 2, 3, 2, 0, 1, 4), terminal_value=1.0, count=3)
    assert set(r) == TERMINAL_KEYS
    assert all(isinstance(x, int) for x in r["node"])
    assert r["terminal_value"] == 1.0 and isinstance(r["terminal_value"], float)
    assert r["count"] == 3
    assert SP.terminal_record((0,), -1.0)["count"] == 1  # default count


# The exact keys the distill trainer (train_dag_distill) reads off each distill sample.
# ``value`` (the per-sample terminal z) is ADDITIVE — emitted None here and back-filled at finalize
# with the game's outcome; consumed by train_dag_distill --per-sample (AlphaZero (state, pi, z)).
DISTILL_KEYS = {"enc", "dec", "n_actions", "chosen", "node_key", "tokens", "policy", "value"}


def test_distill_sample_schema():
    enc = {"index": [1, 2], "value": [1.0, 0.5], "offset": [0, 1]}
    dec = {"index": [3], "value": [1.0], "offset": [0, 1, 1]}
    node = (1, 2, 3, 2, 0, 1, 4)
    tokens = {0: "opt_0:ATTACK", 1: "opt_1:ATTACK"}
    s = SP.distill_sample(enc, dec, n_actions=2, chosen_index=1, node_key=node, tokens=tokens)
    assert set(s) == DISTILL_KEYS  # EXACT distill schema
    assert s["enc"] == enc and s["dec"] == dec  # encodings carried verbatim
    assert s["n_actions"] == 2 and isinstance(s["n_actions"], int)
    assert s["chosen"] == 1
    assert s["node_key"] == list(node)  # node key is a plain int list
    assert all(isinstance(x, int) for x in s["node_key"])
    # JSON object keys must be strings; the trainer parses them back to ints.
    assert s["tokens"] == {"0": "opt_0:ATTACK", "1": "opt_1:ATTACK"}
    assert all(isinstance(k, str) for k in s["tokens"])


def test_distill_sample_json_round_trips():
    """A distill sample must survive json.dumps/loads unchanged (it is written as gzipped JSONL)."""
    import json

    s = SP.distill_sample(
        {"index": [], "value": [], "offset": [0]},
        {"index": [], "value": [], "offset": [0]},
        n_actions=1,
        chosen_index=0,
        node_key=(0, 0, 0, 0, 0, 0, 0),
        tokens={0: "opt_0"},
    )
    assert json.loads(json.dumps(s)) == s


def test_distill_sample_none_chosen_and_empty_tokens():
    s = SP.distill_sample(
        {"index": [], "value": [], "offset": [0]},
        {"index": [], "value": [], "offset": [0]},
        n_actions=0,
        chosen_index=None,
        node_key=[5, 4, 3],
        tokens=None,
    )
    assert s["chosen"] is None
    assert s["tokens"] == {}
    assert s["value"] is None  # additive z defaults to None (back-filled at finalize)
    assert set(s) == DISTILL_KEYS


def test_write_distill_samples_round_trips(tmp_path):
    """write_distill_samples → gzipped JSONL that reads back to the same sample list."""
    import gzip
    import json

    samples = [
        SP.distill_sample(
            {"index": [1], "value": [1.0], "offset": [0, 1]},
            {"index": [2], "value": [1.0], "offset": [0, 1, 1]},
            n_actions=2,
            chosen_index=0,
            node_key=(1, 0, 0, 1, 0, 0, 2),
            tokens={0: "opt_0:PLAY", 1: "opt_1:PLAY"},
        ),
        SP.distill_sample(
            {"index": [], "value": [], "offset": [0]},
            {"index": [], "value": [], "offset": [0]},
            n_actions=1,
            chosen_index=0,
            node_key=(0,) * 7,
            tokens={0: "opt_0"},
        ),
    ]
    out = str(tmp_path / "distill_0000.jsonl.gz")
    SP.write_distill_samples(samples, out)
    assert os.path.exists(out)
    with gzip.open(out, "rt") as f:
        loaded = [json.loads(line) for line in f if line.strip()]
    assert loaded == samples


# ── rich_key_dims: the iter-13 granularity fix (base-python; no cg) ────────────────────────────────


from types import SimpleNamespace  # noqa: E402


def _orb(
    lethal_available=False, combo_readiness=(), energy_to_attack_gap=0, setup_completeness=0.0
):
    """A tiny OrbFeatures-like stub (only the four fields rich_key_dims reads)."""
    return SimpleNamespace(
        lethal_available=lethal_available,
        combo_readiness=combo_readiness,
        energy_to_attack_gap=energy_to_attack_gap,
        setup_completeness=setup_completeness,
    )


def test_rich_key_dims_all_ints_and_length():
    dims = SP.rich_key_dims(
        _orb(
            lethal_available=True,
            combo_readiness=("a",),
            energy_to_attack_gap=2,
            setup_completeness=0.5,
        )
    )
    assert isinstance(dims, tuple) and len(dims) == SP.RICH_KEY_LEN
    assert all(isinstance(x, int) for x in dims)  # every rich dim is an int


def test_rich_key_dims_lethal_is_zero_or_one():
    assert SP.rich_key_dims(_orb(lethal_available=True))[0] == 1
    assert SP.rich_key_dims(_orb(lethal_available=False))[0] == 0
    assert SP.rich_key_dims(_orb(lethal_available="truthy"))[0] == 1  # coerced to 0/1


def test_rich_key_dims_combo_bucket_bounds():
    # combo = min(3, len(combo_readiness))
    assert SP.rich_key_dims(_orb(combo_readiness=()))[1] == 0
    assert SP.rich_key_dims(_orb(combo_readiness=("a", "b")))[1] == 2
    assert SP.rich_key_dims(_orb(combo_readiness=("a", "b", "c", "d", "e")))[1] == 3  # capped at 3


def test_rich_key_dims_energy_gap_bucket_bounds():
    # energy_gap = min(4, max(0, int(gap)))
    assert SP.rich_key_dims(_orb(energy_to_attack_gap=0))[2] == 0
    assert SP.rich_key_dims(_orb(energy_to_attack_gap=3))[2] == 3
    assert SP.rich_key_dims(_orb(energy_to_attack_gap=99))[2] == 4  # capped at 4
    assert SP.rich_key_dims(_orb(energy_to_attack_gap=-5))[2] == 0  # floored at 0


def test_rich_key_dims_setup_bucket_bounds():
    # setup = min(4, round(setup_completeness * 4)) over [0,1]
    assert SP.rich_key_dims(_orb(setup_completeness=0.0))[3] == 0
    assert SP.rich_key_dims(_orb(setup_completeness=0.25))[3] == 1
    assert SP.rich_key_dims(_orb(setup_completeness=0.5))[3] == 2
    assert SP.rich_key_dims(_orb(setup_completeness=1.0))[3] == 4
    assert (
        SP.rich_key_dims(_orb(setup_completeness=2.0))[3] == 4
    )  # capped at 4 even if out-of-range


def test_rich_key_dims_missing_and_none_fields_default_to_zero():
    zeros = (0,) * SP.RICH_KEY_LEN
    # missing fields (empty namespace) → all zeros, never raises
    assert SP.rich_key_dims(SimpleNamespace()) == zeros
    # explicit None fields → zeros (board fields absent on this stub → board dims also zero)
    none_orb = _orb(
        lethal_available=None,
        combo_readiness=None,
        energy_to_attack_gap=None,
        setup_completeness=None,
    )
    assert SP.rich_key_dims(none_orb) == zeros
    # None orb object itself → zeros
    assert SP.rich_key_dims(None) == zeros
    # garbage values that would raise on int()/round() → still defaults, never raises
    bad = _orb(energy_to_attack_gap="not-a-number", setup_completeness="nope")
    dims = SP.rich_key_dims(bad)
    assert dims[2] == 0 and dims[3] == 0


def test_rich_key_dims_accepts_plain_dict():
    """An OrbFeatures.as_dict()-shaped plain dict reads identically to the object."""
    d = {
        "lethal_available": True,
        "combo_readiness": ("a", "b"),
        "energy_to_attack_gap": 1,
        "setup_completeness": 0.75,
    }
    assert SP.rich_key_dims(d) == SP.rich_key_dims(_orb(**d))


def test_rich_key_dims_combo_availability_makes_distinct_dims():
    """The iter-13 point: two states differing ONLY in combo-availability → DIFFERENT rich dims
    (combos become distinct nodes), while two IDENTICAL states → the SAME dims (games still share)."""
    no_combo = _orb(
        lethal_available=True, combo_readiness=(), energy_to_attack_gap=1, setup_completeness=0.5
    )
    with_combo = _orb(
        lethal_available=True,
        combo_readiness=("rare_candy_into_stage2",),
        energy_to_attack_gap=1,
        setup_completeness=0.5,
    )
    assert SP.rich_key_dims(no_combo) != SP.rich_key_dims(with_combo)  # combo state is DISTINCT
    # two identical orb states collapse to the same dims → the DAG still SHARES nodes (keeps stats)
    same_a = _orb(
        lethal_available=False,
        combo_readiness=("x",),
        energy_to_attack_gap=2,
        setup_completeness=0.25,
    )
    same_b = _orb(
        lethal_available=False,
        combo_readiness=("x",),
        energy_to_attack_gap=2,
        setup_completeness=0.25,
    )
    assert SP.rich_key_dims(same_a) == SP.rich_key_dims(same_b)


def test_outcome_for():
    assert SP.outcome_for(0, 0) == 1.0  # player 0 wins
    assert SP.outcome_for(1, 0) == -1.0  # player 0 loses
    assert SP.outcome_for(2, 0) == 0.0  # draw
    assert SP.outcome_for(1, 1) == 1.0  # player 1 wins


def test_records_round_trip_through_dag_ingest():
    """The pure records must be ingestible by populate_dag_from_mcts (skips without kriegspiel)."""
    pytest.importorskip("kriegspiel")
    from training.dag_ingest import populate_dag_from_mcts

    node = (1, 2, 3, 2, 0, 1, 4)
    succ = (1, 2, 3, 1, 0, 1, 4)
    recs = SP.decision_records(
        node, {0: 0.6, 1: -0.1}, chosen_index=0, determinizations=10, succ_key=succ
    )
    recs.append(SP.terminal_record(succ, 1.0))
    dag = populate_dag_from_mcts(recs)
    assert tuple(node) in dag.nodes
    assert len(dag.edges) >= 1


# ── (b) cg integration (skips on MacBook; runs on Studio / amd64 container) ───────────────────────


def test_selfplay_run_builds_dag(tmp_path):
    pytest.importorskip("cg")
    pytest.importorskip("kriegspiel")
    deck_path = SP._resolve_deck_path("DragapultBlaziken", None)
    if not os.path.exists(deck_path):
        pytest.skip(f"no pilot deck at {deck_path}")
    out = str(tmp_path / "DragapultBlaziken.json")
    # tiny search budget so the integration test is fast
    os.environ["GAMBIT_DETERMINIZATIONS"] = "1"
    os.environ["GAMBIT_ROLLOUT_DEPTH"] = "2"
    os.environ["GAMBIT_TOP_ACTIONS"] = "3"
    stats = SP.run_selfplay(
        archetype="DragapultBlaziken",
        deck_path=deck_path,
        games=2,
        opponents=None,
        prior="heuristic",
        out_path=out,
        max_steps=2000,
    )
    assert os.path.exists(out)  # shard re-serialized
    assert stats["nodes_after"] >= stats["nodes_before"]  # book deepened (additive)
    # a played game should have produced records → nodes + edges
    if stats["records"] > 0:
        assert stats["nodes_after"] > 0
        assert stats["edges_after"] > 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {e!r}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)


# ── #427 fix: per-game episode_id so the setup-curriculum doesn't collapse all games into 1 episode ──
from training.selfplay_mcts import stamp_node_states_episode  # noqa: E402


def test_stamp_node_states_episode_assigns_unique_episode_and_step():
    # Two games' captured node-states must get DISTINCT episode_ids + per-game step indices, so
    # group_by_episode sees 2 episodes (not 1 merged) — the #427 starvation fix.
    g1 = [{"node_key": [1]}, {"node_key": [2]}, {"node_key": [3]}]
    g2 = [{"node_key": [4]}]
    out1 = stamp_node_states_episode(g1, "0-0", "lucario-v2")
    out2 = stamp_node_states_episode(g2, "0-1", "self")
    assert out1 is g1 and out2 is g2  # mutates in place, returns the list
    assert [ns["step"] for ns in g1] == [0, 1, 2]
    assert all(ns["episode_id"] == "0-0" for ns in g1)
    assert g2[0]["episode_id"] == "0-1" and g2[0]["step"] == 0
    assert g1[0]["episode_id"] != g2[0]["episode_id"]  # DISTINCT games -> distinct episodes
    assert g1[0]["opp_slug"] == "lucario-v2" and g2[0]["opp_slug"] == "self"


def test_stamp_node_states_episode_empty_is_safe():
    assert stamp_node_states_episode([], "0-0", "self") == []
    assert stamp_node_states_episode(None, "0-0", "self") is None


def test_stamped_episode_ids_drive_group_by_episode():
    # End-to-end with the curriculum's grouper: 2 stamped games -> 2 groups (was 1 before the fix).
    from training.setup_curriculum import group_by_episode

    recs = stamp_node_states_episode([{"node_key": [1]}, {"node_key": [2]}], "0-0", "self") + \
        stamp_node_states_episode([{"node_key": [3]}], "0-1", "self")
    groups = group_by_episode(recs)
    assert len(groups) == 2
