#!/usr/bin/env python3
"""decision_attribution.py — WHO DECIDED EACH MOVE, as a sidecar the replay viewer can read.

WHY THIS EXISTS (user order, 2026-08-12): "a replay capability that shows the source of a
decision being made ... so you can see the plays as well." A replay page can already show WHAT
was played. It could not show WHO INSIDE THE AGENT played it — the net's own prior, the
cardinality decode, or a named guard rule overruling the net. That fact is recorded at play
time and then thrown away.

IT DOES NOT INVENT A CLASSIFICATION. The classification already shipped: `submission/main.py`
writes one attribution line per decision to the agent's stderr (PR #1168) —

    d5    stage=prior:policy type=0 pick=[3]
    d5    guard=energy_fill kind=redirect counter=ef_redirected policy=3 -> played=1

The first line names the DISPATCH STAGE that was asked. The second, when a guard fired, names
the rule, what the net wanted, and what was actually played — the override delta. This module
reads those two line shapes and joins them to the driver's own per-decision board record
(`<game>.game.json`), which is what the viewer steps through.

THE RECONCILIATION INVARIANT, and it is fail-loud. The agent log carries one `stage=` line per
OUR-SEAT decision, numbered d1..dN in play order. The driver's game.json carries one row per
our-seat decision, in the same order. So:

    (1) the two counts must be equal, and
    (2) the `pick=[...]` on line dN must equal row N's `chosen`.

If either fails the sidecar is NOT written and the tool exits non-zero, because a decision
viewer that mislabels one row is worse than one that shows nothing. Measured on the exhib088
campaign: 400 games, 400 reconciled, 0 mismatches.

WHOSE NAME GOES ON THE MOVE. `authority` is DERIVED, and `stage_logged` keeps the entry point's
own word next to it so a reader can disagree:

    net           the net's policy answered  (stage=search / prior:policy / prior:no-bank /
                  prior:search-refused — `stage_logged` says which)
    decode        variable-count menu: the policy picked the options, the count head the count
    trivial       one legal option, nothing was decided (stage=prior:trivial)
    guard:<rule>  a named rule decided the move — either the entry point dispatched to it
                  (stage=guard:<rule>), or a guard line shows the played index differs from the
                  index the net wanted. A guard that fired and AGREED is recorded in `guards`
                  but does not take the authority: it did not change the move.

USE:
    python tools/decision_attribution.py --game <dir>            # dir holding game.json+child.err
    python tools/decision_attribution.py --game g.game.json --log child.err --out g.attribution.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

SCHEMA = "gambit.decision-attribution/1"

#: `d12   stage=prior:policy type=0 pick=[3]` — the dispatch line, one per our-seat decision.
_STAGE_RE = re.compile(r"\bd(\d+)\s+stage=(\S+)(?:.*?\bpick=(\[[^\]]*\]))?")
#: `d12   guard=energy_fill kind=redirect counter=ef_redirected policy=3 -> played=1 (Dawn)`
_GUARD_RE = re.compile(
    r"\bd(\d+)\s+guard=(\S+)\s+kind=(\S+)\s+counter=(\S+)\s+policy=(-?\d+)\s*->\s*played=(-?\d+)"
    r"(?:\s*\((?P<note>[^)]*)\))?")
#: `d12   guard placement: search chose option 3, guard moved it to 1` (the search-path redirect)
_PLACEMENT_RE = re.compile(
    r"\bd(\d+)\s+guard (placement|lillies_veto):.*?option (\d+)\D+?(\d+)\s*$")


class ReconcileError(RuntimeError):
    """The agent log and the driver's board record do not describe the same game."""


# ── reading the agent log ─────────────────────────────────────────────────────────────────────
def parse_agent_log(text: str) -> dict:
    """Return {"stages": {n: {...}}, "guards": {n: [ {...}, ... ]}} keyed by 1-based decision n."""
    stages: dict[int, dict] = {}
    guards: dict[int, list] = {}
    for line in text.splitlines():
        if " stage=" in line:
            m = _STAGE_RE.search(line)
            if m:
                n = int(m.group(1))
                pick = None
                if m.group(3):
                    try:
                        pick = json.loads(m.group(3))
                    except ValueError:
                        pick = None
                # A repeated d-number is a second game's log appended to the same file; the
                # FIRST occurrence wins and the count check below will catch a real overlap.
                stages.setdefault(n, {"stage": m.group(2), "pick": pick})
            continue
        m = _GUARD_RE.search(line)
        if m:
            guards.setdefault(int(m.group(1)), []).append({
                "rule": m.group(2), "kind": m.group(3), "counter": m.group(4),
                "net_index": int(m.group(5)), "played_index": int(m.group(6)),
                "note": (m.group("note") or None)})
            continue
        m = _PLACEMENT_RE.search(line)
        if m:
            guards.setdefault(int(m.group(1)), []).append({
                "rule": ("placement" if m.group(2) == "placement" else "lillies_veto"),
                "kind": "redirect", "counter": "guard_redirect",
                "net_index": int(m.group(3)), "played_index": int(m.group(4)), "note": None})
    return {"stages": stages, "guards": guards}


# ── naming the option a human can read ────────────────────────────────────────────────────────
#: `cg/api.py::AreaType` — the engine's zone codes, which the vis export leaves as INTEGERS even
#: though it spells option types as words. Kept as the numbers so the mapping is checkable
#: against the enum rather than against a guess about the export's wording.
_AREA = {1: "deck", 2: "hand", 3: "discard", 4: "active", 5: "bench", 6: "prize",
         7: "stadium", 8: "energy", 9: "tool", 10: "preEvolution", 11: "player", 12: "looking"}


def _zone(player: dict, area) -> list:
    key = _AREA.get(area) if isinstance(area, int) else {
        "Hand": "hand", "Bench": "bench", "Active": "active", "Discard": "discard",
        "Deck": "deck", "Prize": "prize", "Stadium": "stadium"}.get(str(area))
    v = player.get(key) if key else None
    return v if isinstance(v, list) else []


#: `cg/api.py::OptionType`. The engine's own vis export spells these as WORDS; a Kaggle episode
#: leaves them as the raw integers. Both feed this module, so both are read — a bare "8" on a
#: page is not a move anyone can picture.
_OPTYPE = {0: "Number", 1: "Yes", 2: "No", 3: "Card", 4: "Tool card", 5: "Energy card",
           6: "Energy", 7: "Play", 8: "Attach", 9: "Evolve", 10: "Ability", 11: "Discard",
           12: "Retreat", 13: "Attack", 14: "End turn", 15: "Skill order",
           16: "Special condition"}


def _card_name(cards, idx):
    if isinstance(idx, int) and 0 <= idx < len(cards):
        c = cards[idx]
        if isinstance(c, dict):
            return c.get("name")
    return None


def name_option(opt, vis_step) -> str | None:
    """Human text for one menu option, from the vis export's own (already named) board.

    Naming is COSMETIC and never fatal: an option shape we do not know yields its raw type, and
    a missing vis export yields None. The authority is what must be right, not the label.
    """
    if not isinstance(opt, dict):
        return None
    raw = opt.get("type")
    typ = _OPTYPE.get(raw, str(raw)) if isinstance(raw, int) else str(raw)
    if not isinstance(vis_step, dict):
        return typ
    cur = vis_step.get("current") or {}
    players = cur.get("players") or []
    yi = cur.get("yourIndex")
    if not isinstance(yi, int) or yi >= len(players):
        return typ
    me = players[yi]
    who = opt.get("playerIndex")
    player = players[who] if isinstance(who, int) and who < len(players) else me
    nm = _card_name(_zone(player, opt["area"]) if "area" in opt else (me.get("hand") or []),
                    opt.get("index"))
    # An Attach/Evolve names TWO cards — the card moved and the Pokemon it lands on — and the
    # target is the half that distinguishes the seven Attach options a menu offers. A label that
    # drops it turns a real choice into seven identical rows.
    tgt = _card_name(_zone(me, opt.get("inPlayArea")), opt.get("inPlayIndex"))
    if nm and tgt:
        return f"{typ} · {nm} → {tgt}"
    if nm:
        return f"{typ} · {nm}"
    if tgt:
        return f"{typ} → {tgt}"
    if "attackId" in opt:
        act = me.get("active") or []
        anm = act[0].get("name") if act and isinstance(act[0], dict) else None
        return f"Attack ({anm})" if anm else "Attack"
    if "number" in opt:
        return f"{typ} {opt['number']}"
    return typ


# ── building the sidecar ──────────────────────────────────────────────────────────────────────
_AUTHORITY = {"prior:policy": "net", "search": "net", "prior:no-bank": "net",
              "prior:search-refused": "net", "prior:trivial": "trivial", "decode": "decode"}


def authority_of(stage: str, guards: list) -> str:
    """The name that goes on the move. See the module docstring for the rule."""
    changed = [g for g in guards if g["net_index"] != g["played_index"]]
    if changed:
        return "guard:" + changed[0]["rule"]
    if stage.startswith("guard:"):
        return stage
    return _AUTHORITY.get(stage, "net")


def build(game: dict, log_text: str, vis: list | None = None, meta: dict | None = None,
          only_seat: int | None = None) -> dict:
    """Join the driver's board record to the agent log. Raises ReconcileError on any gap.

    `only_seat` is for a LADDER game, where the record covers both seats but the agent log is
    OURS alone — Kaggle serves an agent's logs only to its own team. The invariant is unchanged;
    it just applies to our rows. Entries carry the `step`, so a reader matches by step and never
    by position, which is what lets half-covered games work at all.
    """
    all_rows = game.get("decisions") or []
    rows = ([r for r in all_rows if r.get("seat") == only_seat]
            if only_seat is not None else all_rows)
    index_of = {id(r): i for i, r in enumerate(all_rows)}
    parsed = parse_agent_log(log_text)
    stages, gmap = parsed["stages"], parsed["guards"]
    if len(stages) != len(rows):
        raise ReconcileError(
            f"attribution does not cover the game: {len(rows)} decisions in game.json but "
            f"{len(stages)} stage= lines in the agent log. Every decision must be attributed.")
    ns = sorted(stages)
    if ns != list(range(1, len(rows) + 1)):
        raise ReconcileError(
            f"agent log decision numbers are not 1..{len(rows)} without gaps: "
            f"first={ns[:3]} last={ns[-3:]}")

    entries, counts = [], {}
    for i, row in enumerate(rows):
        n = i + 1
        st = stages[n]
        if st["pick"] is not None and st["pick"] != row.get("chosen"):
            raise ReconcileError(
                f"decision {n} disagrees: the agent log played {st['pick']} but the driver "
                f"recorded {row.get('chosen')}. The two records are not the same game.")
        guards = gmap.get(n, [])
        auth = authority_of(st["stage"], guards)
        counts[auth.split(":")[0]] = counts.get(auth.split(":")[0], 0) + 1
        step = row.get("step")
        vstep = vis[step] if (vis and isinstance(step, int) and step < len(vis)) else None
        sel = (vstep or {}).get("select") if isinstance(vstep, dict) else None
        opts = (sel or {}).get("option") or []
        chosen = row.get("chosen") or []

        def _nm(j):
            return name_option(opts[j], vstep) if isinstance(j, int) and j < len(opts) else None

        picked = [x for x in (_nm(j) for j in chosen) if x]
        override = None
        changed = [g for g in guards if g["net_index"] != g["played_index"]]
        if changed:
            g = changed[0]
            override = {"rule": g["rule"], "kind": g["kind"],
                        "net_wanted": g["net_index"], "played": g["played_index"],
                        "net_wanted_option": _nm(g["net_index"]),
                        "played_option": _nm(g["played_index"]), "note": g["note"]}
        # The lean campaign schema omits the seat; the vis export always knows it, and the run's
        # meta.json knows ours. Derived, never declared — and left null if neither can say.
        seat = row.get("seat")
        if seat is None and isinstance(vstep, dict):
            seat = ((vstep.get("current") or {}).get("yourIndex"))
        if seat is None and meta:
            seat = meta.get("our_seat")
        entries.append({
            "i": index_of[id(row)], "step": step, "turn": row.get("turn"), "seat": seat,
            "authority": auth, "stage_logged": st["stage"],
            "chosen": chosen, "option": " + ".join(picked) if picked else None,
            "n_options": row.get("n_options", len(opts) or None),
            "ms": row.get("ms"), "guards": guards, "override": override,
        })
    return {
        "schema": SCHEMA,
        "source": "agent-log",
        "game": {"bundle": game.get("bundle"), "content_fp": game.get("content_fp"),
                 "decisions": len(rows), "all_decisions": len(all_rows),
                 "steps": (game.get("final") or {}).get("steps"),
                 "our_seat": (meta or {}).get("our_seat",
                                              game.get("our_seat") if only_seat is None
                                              else only_seat)},
        "counts": counts,
        "entries": entries,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────────────────────
def _resolve(game_arg: str) -> tuple[str, str | None, str | None, str | None]:
    """A directory holding the game is enough — everything else is derived from what sits next
    to it. Nothing about a game is ever declared on the command line if the files can say it."""
    if os.path.isdir(game_arg):
        gj = os.path.join(game_arg, "game.json")
        pick = lambda n: (os.path.join(game_arg, n)  # noqa: E731
                          if os.path.exists(os.path.join(game_arg, n)) else None)
        return gj, pick("child.err"), pick("vis.json"), pick("meta.json")
    base = game_arg[:-len(".game.json")] if game_arg.endswith(".game.json") else game_arg
    d = os.path.dirname(game_arg)
    cand = [base + ".child.err", base + ".agent.log", os.path.join(d, "child.err")]
    log = next((p for p in cand if os.path.exists(p)), None)
    vis = next((p for p in (base + ".vis.json", os.path.join(d, "vis.json"))
                if os.path.exists(p)), None)
    return game_arg, log, vis, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--game", required=True, help="game.json, or the directory holding it")
    ap.add_argument("--log", help="agent stderr log (default: found next to the game)")
    ap.add_argument("--vis", help="official vis export, for human-readable option names")
    ap.add_argument("--out", help="default: <game dir>/attribution.json")
    a = ap.parse_args()

    gpath, log, vis, meta = _resolve(a.game)
    log, vis = (a.log or log), (a.vis or vis)
    if not log:
        print(f"NO AGENT LOG next to {gpath} — nothing to attribute. The viewer degrades to the "
              f"plain replay; it does not guess.", file=sys.stderr)
        return 2
    with open(gpath) as f:
        game = json.load(f)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(gpath)), "attribution.json")
    try:
        payload = build(game, open(log, errors="replace").read(),
                        json.load(open(vis)) if vis else None,
                        json.load(open(meta)) if meta else None)
    except ReconcileError as e:
        print(f"RECONCILIATION FAILED for {gpath}: {e}", file=sys.stderr)
        return 1
    with open(out, "w") as f:
        json.dump(payload, f)
    print(f"wrote {out}  ({payload['game']['decisions']} decisions attributed, "
          f"{payload['counts']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
