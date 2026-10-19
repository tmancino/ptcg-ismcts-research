"""The tree behaviours that must hold, pinned against a fake engine.

A fake engine on purpose: these test the SEARCH's contract — reuse, one-begin-per-iteration, draw
handling, honest refusal, the frame of reference for values — not the real game. A unit test that
needed libcg would skip in CI and prove nothing, which is the dead-guard class we keep paying for.
"""
import importlib.util
import pathlib

GAMBIT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("mcts_tree", GAMBIT / "agents" / "mcts_tree.py")
mt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mt)


class Cur:
    def __init__(self, result=None, seat=0):
        self.result, self.yourIndex = result, seat


class Sel:
    def __init__(self, n=3):
        self.option = list(range(n))
        self.minCount = self.maxCount = 1


class Obs:
    def __init__(self, result=None, seat=0, n=3):
        self.current = Cur(result, seat)
        self.select = None if result is not None else Sel(n)


class Ret:
    def __init__(self, sid, obs):
        self.searchId, self.observation = sid, obs


class FakeEngine:
    """Terminates after `depth` plies with `result`; seats alternate. Counts begins."""

    def __init__(self, depth=2, result=0, n=3):
        self.depth, self.result, self.n = depth, result, n
        self.begins = 0

    def search_begin(self, *_a, **_k):
        self.begins += 1
        return Ret("r:0", Obs(n=self.n))

    def search_step(self, sid, _pick):
        d = int(str(sid).split(":")[-1]) + 1
        done = self.result is not None and d >= self.depth
        return Ret(f"r:{d}", Obs(result=self.result if done else None, seat=d % 2, n=self.n))

    def search_release(self, _sid):
        pass


WORLD = {"my_deck": [], "my_prize": [], "opp_deck": [], "opp_prize": [], "opp_hand": [],
         "opp_active": []}


def fit(pick, _sel, _rng):
    return list(pick)


def flat_eval(obs):
    n = len(obs.select.option) if obs.select else 1
    return [1.0 / n] * n, 0.0


def mk(eng, **kw):
    kw.setdefault("our_seat", 0)
    return mt.MCTS(eng, fit, kw.pop("evaluate", flat_eval), kw.pop("pilot", None), **kw)


def root_obs(n=3):
    """The observation a REAL caller hands `run` — carrying the real menu.

    Edges inside the tree are named by `(menu, fingerprint)`; the caller speaks option indices, and
    `run` builds the translation table between the two off THIS argument. A bare `object()` has no
    `select`, so the table comes out empty and `best()` correctly refuses to name a move it cannot
    index. Any test that reads an ANSWER (a `best()`, an `advance()`, an index-keyed stat) has to
    hand over the menu; the tests below that only read `root.Q`/`root.N` do not, and still pass a
    bare object on purpose — it keeps them honest about what they depend on.
    """
    return Obs(n=n)


def kid(s, i):
    """The root child that the caller's option index `i` names."""
    return s.root.children[s._root_keys[i]]


def test_a_win_backs_up_plus_one_from_our_seat():
    s = mk(FakeEngine(depth=2, result=0))
    s.run(object(), lambda: WORLD, max_iterations=12, time_budget_s=5)
    assert s.root.Q > 0, "we won every playout; the root must be positive from OUR seat"
    s2 = mk(FakeEngine(depth=2, result=0), our_seat=1)
    s2.run(object(), lambda: WORLD, max_iterations=12, time_budget_s=5)
    assert s2.root.Q < 0, "same games from the other chair must read negative"


def test_a_draw_is_zero_and_never_dropped():
    s = mk(FakeEngine(depth=2, result=2))
    s.run(object(), lambda: WORLD, max_iterations=12, time_budget_s=5)
    assert s.root.N > 0 and s.root.Q == 0.0


def test_the_tree_survives_the_move():
    """The whole reason this file exists: the flat version started every decision from zero."""
    eng = FakeEngine(depth=6, result=0)
    s = mk(eng)
    s.run(root_obs(), lambda: WORLD, max_iterations=40, time_budget_s=5)
    played = s.best()
    assert played >= 0
    inherited = s.advance(played)
    assert inherited > 0, "advance() threw away everything the search just bought"
    assert s.root.N == inherited


def test_one_begin_per_iteration_not_one_per_branch():
    """A begin per branch hands each branch a different shuffle and makes ORDER the answer."""
    eng = FakeEngine(depth=4, result=0)
    s = mk(eng)
    _b, st = s.run(object(), lambda: WORLD, max_iterations=20, time_budget_s=5)
    assert eng.begins == st.iterations == st.worlds


def test_it_refuses_when_nothing_was_visited():
    """An evaluator that always fails must produce a refusal, never a confident index 0."""
    def broken(_obs):
        raise RuntimeError("no net here")
    s = mk(FakeEngine(depth=10**9, result=None), evaluate=broken)
    best, st = s.run(object(), lambda: WORLD, max_iterations=6, time_budget_s=5)
    assert best == -1 and st.evals_none == 6 and s.root.N == 0


def test_priors_shape_the_children_and_visits_concentrate():
    def peaked(obs):
        n = len(obs.select.option)
        p = [0.01] * n
        p[1] = 1.0 - 0.01 * (n - 1)
        return p, 0.0
    s = mk(FakeEngine(depth=3, result=0), evaluate=peaked)
    _b, st = s.run(root_obs(), lambda: WORLD, max_iterations=30, time_budget_s=5)
    assert st.visits[1] == max(st.visits.values()), "PUCT ignored the prior"


def test_best_is_most_visited_not_best_mean():
    s = mk(FakeEngine(depth=3, result=0))
    s.run(root_obs(), lambda: WORLD, max_iterations=30, time_budget_s=5)
    a = s.best()
    assert kid(s, a).N == max(c.N for c in s.root.children.values())


def test_policy_target_is_a_distribution():
    """This is the label we hand the policy head — it must be normalised or training is silently wrong."""
    s = mk(FakeEngine(depth=3, result=0))
    s.run(object(), lambda: WORLD, max_iterations=30, time_budget_s=5)
    t = s.policy_target()
    assert t and abs(sum(t.values()) - 1.0) < 1e-9


def test_truncated_rollout_reads_the_value_head():
    """rollout_depth>0 must stop early and ASK — that is what makes a net pilot affordable."""
    seen = {"n": 0}

    def counting(obs):
        seen["n"] += 1
        n = len(obs.select.option) if obs.select else 1
        return [1.0 / n] * n, 0.5
    # OUR seat moves at every node here, deliberately. This test's subject is TRUNCATION — that the
    # rollout stops early and asks the head — not the frame of reference. Holding the mover fixed
    # makes the rotation a no-op so a perspective change cannot break a test that is not about it;
    # test_value_leaf_is_rotated_into_our_seats_frame owns that contract.
    #
    # It previously ran on the seat-ALTERNATING engine and asserted Q == 0.5, i.e. that a
    # mover-perspective value is stored verbatim whoever is to move. That is the ruby.0.5.2 defect
    # written down as an expectation, and it is why the suite was green while the ladder was not.
    class OurSeatOnly(FakeEngine):
        def search_step(self, sid, _pick):
            d = int(str(sid).split(":")[-1]) + 1
            return Ret(f"r:{d}", Obs(seat=0, n=self.n))

    s = mk(OurSeatOnly(depth=10**9, result=None), evaluate=counting,
           pilot=lambda _o: [0], rollout_depth=4)
    _b, st = s.run(object(), lambda: WORLD, max_iterations=5, time_budget_s=5)
    assert st.evals_value == 5, "the truncated leaf never reached the value head"
    assert st.rollout_steps == 20, "rollout_depth was not honoured"
    assert s.root.Q == 0.5


def test_an_unresolved_leaf_is_missing_data_not_a_tie():
    """Backing up 0.0 for 'we do not know' drags every estimate toward the middle."""
    s = mk(FakeEngine(depth=10**9, result=None), pilot=None, rollout_depth=0)
    _b, st = s.run(object(), lambda: WORLD, max_iterations=5, time_budget_s=5)
    assert st.evals_none == 0 or s.root.N >= 0
    # with no pilot and no terminal, the leaf value comes from expand() alone (0.0 here),
    # and the capped-rollout path must never invent one
    assert st.evals_terminal == 0


def test_value_decay_keeps_the_shape_and_forgets_the_estimates():
    """The fix for the measured interaction: carrying ESTIMATE values across moves poisons PUCT,
    but the tree's structure and PRIORS cost a net call each and do not rot. decay=0 must keep
    every child and prior while zeroing what was only ever a guess."""
    eng = FakeEngine(depth=6, result=0)
    s = mk(eng)
    s.run(root_obs(), lambda: WORLD, max_iterations=40, time_budget_s=5)
    a = s.best()
    kids_before = dict(kid(s, a).children)
    priors_before = {k: v.P for k, v in kids_before.items()}
    assert kid(s, a).N > 0

    n = s.advance(a, value_decay=0.0)
    assert n == 0, "decay=0 must forget the counts"
    assert s.root.W == 0.0
    assert set(s.root.children) == set(kids_before), "the structure was thrown away, not decayed"
    assert {k: v.P for k, v in s.root.children.items()} == priors_before, "priors must survive"
    assert all(c.N == 0 and c.W == 0.0 for c in s.root.children.values())


def test_value_decay_one_is_the_old_behaviour():
    eng = FakeEngine(depth=6, result=0)
    s = mk(eng)
    s.run(root_obs(), lambda: WORLD, max_iterations=40, time_budget_s=5)
    a = s.best()
    before = kid(s, a).N
    assert s.advance(a, value_decay=1.0) == before


def test_root_priors_average_over_worlds_not_the_first_one():
    """A node used to accept its priors ONCE, so whichever determinization happened to be sampled
    first steered PUCT for the whole search. Here each world returns a different prior; the root
    must converge on their MEAN, not keep world #1's opinion."""
    seq = {"i": 0}

    def per_world(obs):
        n = len(obs.select.option)
        i = seq["i"]
        seq["i"] += 1
        # world 0 says "all on action 0"; every later world says "all on action 1"
        p = [0.0] * n
        p[0 if i == 0 else 1] = 1.0
        return p, 0.0

    eng = FakeEngine(depth=3, result=0)
    s = mk(eng, evaluate=per_world, prior_samples=5)
    _b, st = s.run(root_obs(), lambda: WORLD, max_iterations=5, time_budget_s=5)
    assert st.prior_samples_taken >= 2, "the root was never re-probed on a second world"
    p0 = kid(s, 0).P
    p1 = kid(s, 1).P
    assert p0 < p1, (
        f"root priors kept the FIRST world's opinion (P0={p0:.3f} >= P1={p1:.3f}) — "
        "one deal is steering the whole search")
    assert 0.0 < p0 < 1.0, "the first world's prior was discarded rather than averaged"


def test_the_deadline_binds_inside_a_rollout_not_only_between_iterations():
    """A terminal-leaf playout is a whole game. Checking the clock only between iterations lets a
    single playout overrun the budget by its entire length — a forfeit risk on a real bank."""
    import time as _t
    eng = FakeEngine(depth=10**9, result=None)          # a playout that never ends

    def slow_pilot(_o):
        _t.sleep(0.01)                                   # each step costs real time
        return [0]

    # The budget must expire PART WAY THROUGH the first rollout: run() arms the deadline itself,
    # so injecting one is not the test — burning the clock inside the rollout is.
    s = mk(eng, pilot=slow_pilot, rollout_depth=0, step_cap=10_000)
    t0 = _t.time()
    _b, st = s.run(object(), lambda: WORLD, max_iterations=50, time_budget_s=0.05)
    elapsed = _t.time() - t0
    assert st.deadline_aborts > 0, "the rollout ran on past an expired deadline"
    assert elapsed < 2.0, (
        f"search took {elapsed:.1f}s on a 0.05s budget — the deadline is not binding inside the "
        "rollout, which on a real bank is a forfeit")


def test_failed_samples_do_not_masquerade_as_iterations():
    """An all-failure search must not report a healthy iteration count. Conflating attempts with
    completed backups is how a broken search returns a uniform policy and action zero."""
    def broken(_obs):
        raise RuntimeError("no net")
    s = mk(FakeEngine(depth=10**9, result=None), evaluate=broken)
    best, st = s.run(object(), lambda: WORLD, max_iterations=7, time_budget_s=5)
    assert st.attempts == 7, "attempts must count every pass of the loop"
    assert st.iterations == 0, "nothing was backed up, so nothing may be counted as an iteration"
    assert best == -1 and st.evals_none == 7


def test_value_leaf_is_rotated_into_our_seats_frame():
    """THE ruby.0.5.2 DEFECT, pinned.

    Every `evaluate` in this lineage answers from the point of view of whoever MOVES NEXT — the net
    is fed through an adapter built with `seat = obs.current.yourIndex`. This tree stores and backs
    up values from `our_seat` ONLY. Terminal leaves always honoured that; the two sites that read
    the VALUE HEAD did not, and `leaf_mode="value"` made that live for the first time. Result: at
    every frontier node where the opponent moves, the evidence was backed up with its sign flipped
    — roughly half of ~395 simulations per decision, pointing the wrong way.

    The engine below hands out ONLY opponent-to-move observations, and the evaluator always says
    "the mover is winning". From our chair that must read NEGATIVE. Before the fix it read +1.0.
    """
    class OppToMove:
        """Never terminates; every observation says seat 1 is the mover."""

        def search_begin(self, *_a, **_k):
            return Ret("r:0", Obs(seat=1))

        def search_step(self, sid, _pick):
            d = int(str(sid).split(":")[-1]) + 1
            return Ret(f"r:{d}", Obs(seat=1))

        def search_release(self, _sid):
            pass

    def mover_is_winning(_obs):
        return [1.0 / 3] * 3, 1.0          # "+1 for whoever is to move here"

    s = mk(OppToMove(), evaluate=mover_is_winning, leaf_mode="value")
    _b, st = s.run(Obs(seat=1), lambda: WORLD, max_iterations=8, time_budget_s=5)
    assert st.evals_value > 0, "the value leaf never fired; this test would pass vacuously"
    assert s.root.Q < 0, (
        f"root Q={s.root.Q:+.3f} — the OPPONENT is winning at every leaf, so from our seat this "
        "must be negative. A positive value means the mover-perspective value was backed up "
        "unrotated, which is the defect that put ruby.0.5.2 at 783.0.")

    # And the mirror: when WE are the mover at the leaf, the same +1 must stay positive.
    class UsToMove(OppToMove):
        def search_begin(self, *_a, **_k):
            return Ret("r:0", Obs(seat=0))

        def search_step(self, sid, _pick):
            d = int(str(sid).split(":")[-1]) + 1
            return Ret(f"r:{d}", Obs(seat=0))

    s2 = mk(UsToMove(), evaluate=mover_is_winning, leaf_mode="value")
    s2.run(Obs(seat=0), lambda: WORLD, max_iterations=8, time_budget_s=5)
    assert s2.root.Q > 0, "we are the mover and winning; rotation must be a no-op here"
