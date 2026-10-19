"""The decision-source sidecar and the replay overlay that reads it.

Three things are under test, in the order they can break:
  1. the RECONCILIATION INVARIANT — the sidecar covers every decision, or it is not written;
  2. WHOSE NAME goes on a move when a guard fired;
  3. the page RENDERS with the sidecar and, unchanged, without it.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GAMBIT = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(GAMBIT)))
REPLAYS = os.path.join(REPO, "DATA", "gambit", "my-games", "replays")
if GAMBIT not in sys.path:
    sys.path.insert(0, GAMBIT)

from scripts.render_smoke_game import PAGE, art_map  # noqa: E402
from tools.decision_attribution import (  # noqa: E402
    ReconcileError,
    authority_of,
    build,
    name_option,
    parse_agent_log,
)

HARNESS = os.path.join(HERE, "viewer_dom_harness.js")
#: The exhib088 campaign fixture path (override via EXHIB088_FIXTURE_PATH env var).
FIXTURE = os.environ.get("EXHIB088_FIXTURE_PATH", os.path.join(
    "/tmp/fixtures",
    "de43f631-4dd8-4c28-914b-018143a349fd/scratchpad/exhib088"))


def _log(*lines):
    return "\n".join("[ruby035-search t=   0.35s] " + ln for ln in lines) + "\n"


def _game(picks):
    return {"bundle": "test", "content_fp": "deadbeef", "final": {"steps": len(picks)},
            "names": {}, "decisions": [{"step": i, "turn": i // 4, "chosen": p, "ms": 1.0}
                                       for i, p in enumerate(picks)]}


# ── 1. the reconciliation invariant ───────────────────────────────────────────────────────────
def test_every_decision_is_covered():
    g = _game([[0], [1], [2]])
    out = build(g, _log("d1    stage=prior:policy type=0 pick=[0]",
                        "d2    stage=decode type=1 pick=[1]",
                        "d3    stage=prior:trivial type=0 pick=[2]"))
    assert [e["i"] for e in out["entries"]] == [0, 1, 2]
    assert [e["authority"] for e in out["entries"]] == ["net", "decode", "trivial"]
    assert out["counts"] == {"net": 1, "decode": 1, "trivial": 1}


def test_a_missing_decision_is_fatal():
    g = _game([[0], [1], [2]])
    with pytest.raises(ReconcileError, match="does not cover"):
        build(g, _log("d1    stage=prior:policy type=0 pick=[0]",
                      "d2    stage=decode type=1 pick=[1]"))


def test_a_gap_in_the_numbering_is_fatal():
    g = _game([[0], [1]])
    with pytest.raises(ReconcileError, match="not 1..2"):
        build(g, _log("d1    stage=prior:policy type=0 pick=[0]",
                      "d3    stage=decode type=1 pick=[1]"))


def test_a_different_game_is_fatal():
    """The counts can line up and the games still be different — the picks must agree too."""
    g = _game([[0], [1]])
    with pytest.raises(ReconcileError, match="disagrees"):
        build(g, _log("d1    stage=prior:policy type=0 pick=[0]",
                      "d2    stage=prior:policy type=0 pick=[9]"))


# ── 2. whose name goes on the move ────────────────────────────────────────────────────────────
def test_a_guard_that_changed_the_move_takes_the_authority():
    g = _game([[1]])
    out = build(g, _log("d1    stage=prior:policy type=0 pick=[1]",
                        "d1    guard=energy_fill kind=redirect counter=ef_redirected "
                        "policy=3 -> played=1"))
    e = out["entries"][0]
    assert e["authority"] == "guard:energy_fill"
    assert e["stage_logged"] == "prior:policy", "the entry point's own word is kept beside it"
    assert e["override"]["net_wanted"] == 3 and e["override"]["played"] == 1


def test_a_guard_that_agreed_does_not_take_the_authority():
    """go_first fires on nearly every game and usually agrees with the net. A badge that called
    those decisions 'guard' would drown the ones where a rule actually overruled the net."""
    g = _game([[0]])
    out = build(g, _log("d1    stage=prior:policy type=0 pick=[0]",
                        "d1    guard=go_first kind=override counter=gf_played_ok "
                        "policy=0 -> played=0"))
    e = out["entries"][0]
    assert e["authority"] == "net"
    assert e["override"] is None
    assert e["guards"][0]["rule"] == "go_first", "it still fired, and is still recorded"


def test_the_dispatched_guard_stage_is_kept_as_is():
    assert authority_of("guard:lillies_veto", []) == "guard:lillies_veto"


def test_the_search_path_redirect_line_is_read():
    g = _game([[1]])
    out = build(g, _log("d1    guard placement: search chose option 3, guard moved it to 1",
                        "d1    stage=search type=0 best=3 N=40 Q=0.5 sims=600"))
    assert out["entries"][0]["authority"] == "guard:placement"
    assert out["entries"][0]["override"]["net_wanted"] == 3


def test_the_note_on_a_guard_line_is_kept():
    p = parse_agent_log("d7    guard=turn_sequence kind=reorder counter=seq_reordered "
                        "policy=1 -> played=0 (Night Stretcher)")
    assert p["guards"][7][0]["note"] == "Night Stretcher"


# ── option naming, which is cosmetic and must never raise ─────────────────────────────────────
def _vis_step():
    return {"select": {}, "current": {"yourIndex": 0, "players": [
        {"hand": [{"id": 1, "name": "Buddy-Buddy Poffin"}, {"id": 2, "name": "Dawn"}],
         "active": [{"id": 9, "name": "Munkidori"}], "bench": [{"id": 8, "name": "Froslass"}]},
        {"hand": [], "active": [], "bench": []}]}}


def test_an_option_is_named_from_the_export():
    assert name_option({"type": "Play", "index": 1}, _vis_step()) == "Play · Dawn"


def test_an_attach_names_the_card_and_its_target():
    """Seven Attach options that all read 'Attach' are not a choice a reader can see."""
    got = name_option({"type": "Attach", "area": 2, "index": 0, "inPlayArea": 5,
                       "inPlayIndex": 0}, _vis_step())
    assert got == "Attach · Buddy-Buddy Poffin → Froslass"


def test_an_unknown_option_shape_yields_its_type_not_an_error():
    assert name_option({"type": "Mystery", "wat": 1}, _vis_step()) == "Mystery"
    assert name_option({"type": "Play", "index": 0}, None) == "Play"


# ── 3. the page, with the sidecar and without it ──────────────────────────────────────────────
def _render(tmp, game):
    html = (PAGE.replace("__DATA__", json.dumps(game))
                .replace("__ART__", json.dumps(art_map()))
                .replace("__BUNDLE__", game.get("bundle", "b")))
    p = os.path.join(tmp, "index.html")
    with open(p, "w") as f:
        f.write(html)
    return p


def _run_harness(page, side, idx):
    if not shutil.which("node"):
        pytest.skip("node not installed — the page-execution check needs it")
    r = subprocess.run([shutil.which("node"), HARNESS, page, side, str(idx)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.fixture()
def published(tmp_path):
    """A published game directory: page + both sidecars, exactly as publish_replay.py lays it out."""
    d = str(tmp_path)
    game = _game([[0], [1]])
    vis = [{"select": {"option": [{"type": "Play", "index": 0}, {"type": "Play", "index": 1}]},
            "current": _vis_step()["current"]},
           {"select": {"option": [{"type": "Play", "index": 0}, {"type": "Play", "index": 1}]},
            "current": _vis_step()["current"]}]
    with open(os.path.join(d, "vis.json"), "w") as f:
        json.dump(vis, f)
    att = build(game, _log("d1    stage=prior:policy type=0 pick=[0]",
                           "d2    stage=prior:policy type=0 pick=[1]",
                           "d2    guard=energy_fill kind=redirect counter=ef_redirected "
                           "policy=0 -> played=1"), vis)
    with open(os.path.join(d, "attribution.json"), "w") as f:
        json.dump(att, f)
    return _render(d, game), d


def test_the_page_shows_the_source_when_the_sidecar_is_there(published):
    page, side = published
    got = _run_harness(page, side, 1)
    assert got["badgeClass"] == "src guard"
    assert "energy_fill" in got["badgeText"]
    assert got["overrideClass"] == "ovr"
    assert "The net wanted" in got["overrideText"] and "Dawn" in got["overrideText"]
    assert got["errors"] == []


def test_the_page_draws_the_cards_from_the_export(published):
    page, side = published
    got = _run_harness(page, side, 0)
    assert got["handChips"] == 2 and got["artImgs"] == 2, "the board comes off vis.json"
    assert got["badgeClass"] == "src net"


def test_the_page_renders_unchanged_with_no_sidecars(published):
    """The whole point of fetching them from beside the page: a directory published before any
    of this existed must not break."""
    page, _ = published
    got = _run_harness(page, "--no-sidecars", 1)
    assert got["badgeClass"] == "src none", "no badge is claimed without evidence"
    assert got["overrideClass"] == "ovr none"
    assert got["legendClass"] == "legend none"
    assert got["decisions"] == 2 and got["pos"].startswith("decision 2 / 2")
    assert got["errors"] == []


# ── the battle-line layout (user order 2026-08-12) ────────────────────────────────────────────
def test_the_two_seats_are_side_by_side(published):
    page, side = published
    got = _run_harness(page, side, 0)
    assert got["columns"] == {"ours": True, "theirs": True}
    assert got["twoColumnCss"], "the two seats must be columns, not stacked"


def test_the_actives_meet_in_the_middle(published):
    """Our zones read hand -> bench -> active outward-in; theirs is the same DOM order flipped by
    CSS. Both halves are pinned, because either one alone would let the actives drift apart."""
    page, side = published
    got = _run_harness(page, side, 0)
    assert got["zoneOrderOurs"] == ["hand", "bench", "active"]
    assert got["zoneOrderTheirs"] == ["hand", "bench", "active"]
    assert got["mirrorCss"]


def test_hovering_a_card_zooms_it_and_moves_nothing(published):
    page, side = published
    z = _run_harness(page, side, 0)["zoom"]
    assert z["open"] == "on" and z["closed"] == ""
    assert z["src"].endswith("_R_EN_LG.png"), "the zoom shows THAT card's art"
    assert z["name"] == "Munkidori"
    assert z["left"] and z["top"], "it is placed at the cursor"
    assert z["boardUnchanged"], "the board must not reflow when the cursor crosses a card"


def test_a_hidden_opponent_hand_says_how_many(published):
    """A ladder episode knows the count and not the cards. An empty zone would read as 'no hand'."""
    page, side = published
    vis = json.load(open(os.path.join(side, "vis.json")))
    for v in vis:
        v["current"]["players"][1] = {"active": [], "bench": [], "hand": [], "prize": [],
                                      "handCount": 5}
    with open(os.path.join(side, "vis.json"), "w") as f:
        json.dump(vis, f)
    got = _run_harness(page, side, 0)
    assert "5 face-down" in got["oppHand"]


# ── a ladder game: OUR seat only, matched by step ─────────────────────────────────────────────
def _two_seat_game():
    g = _game([[0], [1], [2], [3]])
    for i, r in enumerate(g["decisions"]):
        r["seat"] = i % 2          # ours, theirs, ours, theirs
    return g


def test_our_seat_only_reconciles_against_our_rows():
    """Kaggle serves an agent's logs to its own team only, so a ladder log covers HALF the
    decisions. That is coverage, not a gap — the invariant applies to our rows."""
    g = _two_seat_game()
    out = build(g, _log("d1    stage=prior:policy type=0 pick=[0]",
                        "d2    stage=decode type=0 pick=[2]"), only_seat=0)
    assert out["game"]["decisions"] == 2 and out["game"]["all_decisions"] == 4
    assert [e["i"] for e in out["entries"]] == [0, 2], "i indexes the FULL decision list"
    assert [e["step"] for e in out["entries"]] == [0, 2]


def test_our_seat_only_still_fails_loud_on_a_short_log():
    g = _two_seat_game()
    with pytest.raises(ReconcileError, match="does not cover"):
        build(g, _log("d1    stage=prior:policy type=0 pick=[0]"), only_seat=0)


def test_an_episode_option_type_is_named_not_left_as_an_integer():
    """A Kaggle episode spells option types as the raw enum; the engine's own export spells them
    as words. A bare '14' on a page is not a move anyone can picture."""
    assert name_option({"type": 14}, _vis_step()) == "End turn"
    assert name_option({"type": 7, "index": 1}, _vis_step()) == "Play · Dawn"


# ── the thinking panel ────────────────────────────────────────────────────────────────────────
def test_the_thinking_panel_shows_the_nets_belief(published):
    page, side = published
    with open(os.path.join(side, "thinking.json"), "w") as f:
        json.dump({"schema": "gambit.decision-thinking/1",
                   "parity": {"prior:policy": {"agree": 60, "n": 73, "rate": 0.8219}},
                   "entries": [{"step": 1, "value": -0.02,
                                "net": [{"index": 0, "p": 0.981, "option": "End turn"},
                                        {"index": 1, "p": 0.019, "option": "Retreat"}],
                                "played": {"index": 1, "option": "Retreat"},
                                "guards": [{"rule": "turn_sequence", "verdict": "claimed"}]}]}, f)
    got = _run_harness(page, side, 1)
    assert got["thinkClass"] == "think"
    assert "End turn" in got["thinkBars"] and "98.1%" in got["thinkBars"]
    assert "played" in got["thinkBars"], "the move actually taken is marked in the bars"
    assert "-0.020" in got["thinkVal"] and "turn_sequence claimed" in got["thinkVal"]
    assert "Reconstructed offline" in got["thinkProv"], "provenance is stated, not implied"
    assert "0.8219" in got["thinkProv"], "and so is its measured fidelity"


def test_the_thinking_panel_is_absent_on_a_step_it_does_not_cover(published):
    page, side = published
    with open(os.path.join(side, "thinking.json"), "w") as f:
        json.dump({"entries": [{"step": 1, "net": [{"index": 0, "p": 1.0, "option": "x"}],
                                "played": {"index": 0}}]}, f)
    assert _run_harness(page, side, 0)["thinkClass"] == "think none"


def test_the_page_says_how_much_of_the_game_the_source_covers(published):
    page, side = published
    got = _run_harness(page, side, 0)
    assert "2 of 2 decisions" in got["coverText"]
    assert got["coverClass"] == "cover"


def test_a_sidecar_for_another_game_is_refused(published):
    page, side = published
    att = json.load(open(os.path.join(side, "attribution.json")))
    att["game"]["content_fp"] = "not-this-game"
    with open(os.path.join(side, "attribution.json"), "w") as f:
        json.dump(att, f)
    got = _run_harness(page, side, 1)
    assert got["badgeClass"] == "src none"
    assert any("different game" in e for e in got["errors"])


# ── the ladder path: a Kaggle episode, and the check that the moves line up ───────────────────
def _episode(menus, actions, rewards=(1, -1)):
    """menus[i] is the option count offered at step i; actions[i] is what step i+1 files."""
    def obs(n, mover):
        return {"select": {"type": 0, "minCount": 1, "maxCount": 1,
                           "option": [{"type": "Play", "index": j} for j in range(n)]},
                "current": {"turn": 1, "yourIndex": 0, "players": [
                    {"active": [{"id": 646}], "bench": [], "hand": [{"id": 1086}],
                     "prize": [1] * 6},
                    {"active": [{"id": 647}], "bench": [], "hand": [], "prize": [1] * 6}]}}
    steps = []
    for i, n in enumerate(menus):
        mover = i % 2
        st = [{"status": "INACTIVE", "action": [], "observation": {}} for _ in (0, 1)]
        st[mover] = {"status": "ACTIVE", "action": [], "observation": obs(n, mover)}
        steps.append(st)
    for i, a in enumerate(actions):           # the answer to step i is filed under step i+1
        steps[i + 1][i % 2]["action"] = a
    return {"steps": steps, "rewards": list(rewards),
            "info": {"EpisodeId": 1, "TeamNames": ["Player A", "Player B"]}}


def test_an_episode_becomes_decisions_and_a_board():
    from scripts.publish_ladder_replay import convert
    game, vis = convert(_episode([3, 2, 4], [[1], [0]]))
    assert len(vis) == 3, "the board array is indexed BY STEP so rows can point into it"
    assert [r["chosen"] for r in game["decisions"]] == [[1], [0]]
    assert [r["seat"] for r in game["decisions"]] == [0, 1]
    assert game["final"]["result"] == 0, "rewards say seat 0 won"
    assert "ms" not in game["decisions"][0], "an episode records no think time; do not invent one"


def test_a_pick_that_is_not_a_legal_answer_aborts():
    """This is the alarm for the step alignment being wrong — off by one and the picks stop
    fitting the menus they are filed against."""
    from scripts.publish_ladder_replay import DeriveError, convert
    with pytest.raises(DeriveError, match="not legal answers"):
        convert(_episode([3, 2, 4], [[1], [7]]))


@pytest.mark.skipif(not os.path.isdir(REPLAYS),
                    reason="no downloaded ladder episodes on this box")
def test_real_ladder_episodes_convert():
    import glob

    from scripts.publish_ladder_replay import convert
    eps = sorted(glob.glob(os.path.join(REPLAYS, "*.json")))[:15]
    assert eps
    for p in eps:
        game, vis = convert(json.load(open(p)))
        assert game["decisions"] and len(vis) == game["final"]["steps"]
        assert all(r["step"] < len(vis) for r in game["decisions"])


# ── the Kaggle agent-log payload, and the fidelity probe ──────────────────────────────────────
def test_the_kaggle_payload_becomes_the_same_stream_a_lab_game_has():
    from scripts.pull_episode_logs import to_text, truncation_report
    payload = [[{"duration": 1.0, "stdout": "", "stderr": "boot\nd1    stage=decode pick=[0]"}],
               [{"duration": 0.1, "stdout": "", "stderr": "d2    stage=prior:policy pick=[1]"}]]
    text = to_text(payload)
    assert parse_agent_log(text)["stages"][2]["stage"] == "prior:policy"
    rep = truncation_report(payload, text)
    assert rep["stage_lines"] == 2 and rep["first"] == 1 and rep["last"] == 2
    assert rep["gaps"] == [] and rep["truncation_marker"] is False


def test_a_truncated_log_reports_its_gaps_rather_than_looking_complete():
    from scripts.pull_episode_logs import to_text, truncation_report
    payload = [[{"stderr": "d1 stage=decode pick=[0]\nd4 stage=decode pick=[0]"}]]
    rep = truncation_report(payload, to_text(payload))
    assert rep["gaps"] == [2, 3], "a missing middle must be visible, not averaged away"


def test_the_fidelity_probe_separates_the_stages():
    """A reconstruction is only trustworthy where the log says nothing else touched the move."""
    from tools.reconstruct_thinking import parity
    att = {"entries": [
        {"step": 0, "stage_logged": "prior:policy", "override": None},
        {"step": 1, "stage_logged": "prior:policy", "override": None},
        {"step": 2, "stage_logged": "prior:policy",
         "override": {"rule": "turn_sequence", "net_wanted": 1, "played": 0}},
        {"step": 3, "stage_logged": "prior:trivial", "override": None}]}
    th = {"entries": [
        {"step": 0, "net": [1], "net_top1_played": True},
        {"step": 1, "net": [1], "net_top1_played": False},
        {"step": 2, "net": [1], "net_top1_played": False},
        {"step": 3, "net": [1], "net_top1_played": True}]}
    p = parity(att, th)
    assert p["prior:policy"] == {"agree": 1, "n": 2, "rate": 0.5}
    assert p["guard-override"]["n"] == 1, "an overridden move is its own row, not policy drift"
    assert p["prior:trivial"]["rate"] == 1.0, "the control: one option can only agree"


# ── the traditional viewer, in one click ──────────────────────────────────────────────────────
def _cabt_step():
    """A step shaped like the engine's real export — the four keys the official viewer needs."""
    return {"current": _vis_step()["current"], "logs": [], "select": {}, "selected": None}


def test_the_button_arms_when_the_engine_export_sits_beside_the_page(published):
    page, side = published
    with open(os.path.join(side, "official.vis.json"), "w") as f:
        json.dump([_cabt_step() for _ in range(9)], f)
    got = _run_harness(page, side, 0)
    assert got["tradClass"] == "", "the button is shown"
    assert got["tradArmed"], "and it has a click handler, not just a label"
    assert "9 steps" in got["tradText"], "it says how much it is about to send"


def test_the_button_falls_back_to_vis_json_when_that_IS_the_export(published):
    """A smoke/exhibition page's own vis.json is the engine export, so no second file is needed."""
    page, side = published
    with open(os.path.join(side, "vis.json"), "w") as f:
        json.dump([_cabt_step() for _ in range(4)], f)
    got = _run_harness(page, side, 0)
    assert got["tradArmed"] and "4 steps" in got["tradText"]


def test_a_board_array_is_never_offered_to_the_traditional_viewer(published):
    """THE TRAP THIS PINS. A ladder page's vis.json is a board array this repo builds for its own
    viewer; the official one would draw nonsense from it. No valid export means NO button."""
    page, side = published
    with open(os.path.join(side, "vis.json"), "w") as f:
        json.dump([{"select": {}, "current": {}}, {"select": {}, "current": {}}], f)
    got = _run_harness(page, side, 0)
    assert got["tradClass"] == "none" and not got["tradArmed"]


def test_no_replay_beside_the_page_means_no_button(published):
    page, _ = published
    got = _run_harness(page, "--no-sidecars", 0)
    assert got["tradClass"] == "none" and not got["tradArmed"]


def test_an_episode_carries_the_engine_export_and_a_board_array_does_not():
    from scripts.publish_ladder_replay import official_export
    ep = {"steps": [[{"visualize": [_cabt_step(), _cabt_step()]}]]}
    assert len(official_export(ep) or []) == 2
    assert official_export({"steps": [[{"visualize": [{"select": {}}, {"select": {}}]}]]}) is None
    assert official_export({"steps": []}) is None


# ── the canonical URL, which every other lane is meant to reach for ───────────────────────────
def _smoke_layout(tmp, stem="ruby999"):
    """A bundle tarball's SIBLING sidecars, the shape scripts/bundle_smoke.py leaves behind."""
    t = os.path.join(tmp, f"{stem}.tar.gz")
    open(t, "w").write("not a real tarball; the publisher never opens it")
    game = _game([[0], [1]])
    game["bundle"] = stem
    with open(t + ".game.json", "w") as f:
        json.dump(game, f)
    with open(t + ".agentlog.txt", "w") as f:
        f.write(_log("d1    stage=prior:policy type=0 pick=[0]",
                     "d2    stage=decode type=0 pick=[1]"))
    return t


def test_a_smoke_tarballs_sidecars_publish_like_a_game_directory(tmp_path):
    """The smoke is the game a reviewer most wants to watch. A publisher that only understood
    campaign DIRECTORIES would have been canonical for everything except the thing at the gate."""
    from scripts.publish_replay import publish
    t = _smoke_layout(str(tmp_path))
    root = os.path.join(str(tmp_path), "serve")
    r = publish(t, root, run="smoke", gid="ruby999")
    assert os.path.exists(os.path.join(root, "smoke", "ruby999", "index.html"))
    assert os.path.exists(os.path.join(root, "smoke", "ruby999", "attribution.json"))
    assert "attributed 2 decisions" in r["note"]


def test_the_canonical_url_publishes_a_missing_page(tmp_path):
    from tools.replay_url import smoke_url
    t = _smoke_layout(str(tmp_path))
    root = os.path.join(str(tmp_path), "serve")
    assert smoke_url(t, root, publish=False) is None, "it does not claim a page it has not made"
    url = smoke_url(t, root)
    assert url and url.endswith("/smoke/ruby999/")
    assert smoke_url(t, root, publish=False) == url, "and afterwards it simply finds it"


def test_a_game_that_cannot_be_published_yields_no_url_not_a_guess(tmp_path):
    from tools.replay_url import ladder_url, smoke_url
    root = str(tmp_path)
    assert smoke_url(os.path.join(root, "nothing.tar.gz"), root) is None
    assert ladder_url(1, root) is None


def test_an_evidence_row_says_so_when_there_is_no_page():
    """A dead link on a model card reads as evidence. An empty one does not."""
    from tools.replay_url import evidence_row
    assert "_not published_" in evidence_row("smoke — x", None)
    replay_base = os.environ.get("REPLAY_SERVER_URL", "http://localhost:8142")
    url = f"{replay_base}/smoke/x/"
    row = evidence_row("smoke — x", url, "190 decisions")
    assert row.startswith(f"| smoke — x | [open replay]({url})")
    assert row.endswith("| 190 decisions |")


def test_the_smoke_gate_publishes_but_can_never_change_its_own_verdict(tmp_path, monkeypatch):
    from scripts import bundle_smoke
    monkeypatch.setenv("GAMBIT_REPLAY_ROOT", os.path.join(str(tmp_path), "serve"))
    assert bundle_smoke.publish_replay_page(str(tmp_path / "does-not-exist.tar.gz")) is None


# ── against real recorded games, when this machine still has them ─────────────────────────────
@pytest.mark.skipif(not os.path.isdir(FIXTURE), reason="the exhib088 campaign is not on this box")
def test_real_recorded_games_reconcile():
    import glob
    dirs = sorted(glob.glob(os.path.join(FIXTURE, "*", "g[0-9]*")))[:40]
    assert dirs, "fixture directory has no games"
    seen_override = 0
    for d in dirs:
        gj, ce = os.path.join(d, "game.json"), os.path.join(d, "child.err")
        if not (os.path.exists(gj) and os.path.exists(ce)):
            continue
        vp = os.path.join(d, "vis.json")
        out = build(json.load(open(gj)), open(ce, errors="replace").read(),
                    json.load(open(vp)) if os.path.exists(vp) else None)
        assert len(out["entries"]) == out["game"]["decisions"]
        assert all(e["authority"] for e in out["entries"])
        for e in out["entries"]:
            if e["override"]:
                seen_override += 1
                assert e["authority"] == "guard:" + e["override"]["rule"]
                assert e["override"]["net_wanted"] != e["override"]["played"]
    assert seen_override > 0, "no guard ever overruled the net in 40 games — check the parser"
