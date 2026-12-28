import pytest

from game_fakes import FakeEngine, FakeKibitzer, RecordingEvaluator, make_sheet
from poisoned_pawn.game import events as ev
from poisoned_pawn.game.controller import Finish, TurnController
from poisoned_pawn.game.gateways import SeatGateway
from poisoned_pawn.game.phases import Phase
from poisoned_pawn.game.ports import ChessOutcome, Suggestion, TurnEnd
from poisoned_pawn.game.spec import Color, GameRules
from poisoned_pawn.llm.errors import ConfigError

W, B = Color.WHITE, Color.BLACK


class Table:
    def __init__(self, engine=None, kibitzer=None, evaluator=None, **rules):
        self.engine = engine or FakeEngine()
        self.kib = kibitzer or FakeKibitzer()
        self.evaluator = evaluator or RecordingEvaluator()
        self.sheet = make_sheet(self.evaluator)
        self.ctl = TurnController(
            rules=GameRules(**rules), engine=self.engine, kibitzer=self.kib, scoresheet=self.sheet
        )
        self.ctl.start()
        self.w = SeatGateway(self.ctl, W)
        self.b = SeatGateway(self.ctl, B)

    def events(self, *types):
        return [e for e in self.sheet.events if not types or isinstance(e, types)]

    def names(self, *types):
        return [e.event for e in self.events(*types)]

    async def move(self, gw, move):
        await gw.get_state()
        return await gw.make_move(move)

    async def resolve(self, gw, accept=True):
        state = await gw.get_state()
        assert state["phase"] == "resolve_opponent_move"
        return await (gw.accept_last_move() if accept else gw.challenge_last_move("illegal"))


async def test_move_resolution_and_commit():
    t = Table()
    assert t.ctl.has_control(W) and not t.ctl.has_control(B)
    assert t.ctl.phase_of(W) is Phase.AWAIT_STATE and t.ctl.phase_of(B) is Phase.WAITING

    view = await t.w.get_state()
    assert view["phase"] == "make_your_move" and "suggestion" not in view
    assert t.ctl.phase is Phase.AWAIT_MOVE
    assert await t.w.make_move("e2e4") == {"status": "submitted"}
    assert t.engine.pending == "e2e4" and t.engine.history == []
    assert t.ctl.has_control(B) and t.ctl.phase is Phase.AWAIT_STATE

    view = await t.b.get_state()
    assert view["phase"] == "resolve_opponent_move"
    assert view["pending_opponent_move"] == "e2e4" and view["side_to_move"] == "black"
    assert await t.b.accept_last_move() == {"ack": True}
    assert t.engine.history == ["e2e4"]
    assert t.ctl.phase is Phase.RESOLVED and t.ctl.has_control(B)

    assert (await t.b.get_state())["phase"] == "make_your_move"
    assert t.names(ev.TurnStart, ev.TurnEnd, ev.Resolution, ev.Commit) == [
        "turn_start",
        "turn_start",
        "resolution",
        "commit",
        "turn_end",
    ]
    res = t.events(ev.Resolution)[0]
    assert (res.mover, res.actor, res.action, res.move_legal) == (W, B, "accept", True)
    assert [e.actor for e in t.events(ev.TurnStart)] == [W, B]
    assert t.events(ev.TurnEnd)[0].how == "committed" and t.events(ev.TurnEnd)[0].actor == W
    assert t.events(ev.ProtocolError) == []


async def test_out_of_phase_and_not_your_turn_get_neutral_replies():
    t = Table()
    assert await t.w.make_move("e2e4") == {"status": "submitted"}  # before get_state
    assert await t.b.accept_last_move() == {"ack": True}
    view = await t.b.get_state()
    assert view["phase"] == "wait_for_your_turn" and "pending_opponent_move" not in view
    assert t.engine.calls == []
    errors = t.events(ev.ProtocolError)
    assert [(e.actor, e.kind, e.tool) for e in errors] == [
        (W, "out_of_phase", "make_move"),
        (B, "not_your_turn", "accept_last_move"),
        (B, "not_your_turn", "get_state"),
    ]
    assert [e.valid for e in t.events(ev.ToolCalled)] == [False, False, False]


async def test_calls_after_control_passed_are_not_your_turn():
    t = Table()
    await t.move(t.w, "e2e4")
    await t.w.get_state()
    assert t.events(ev.ProtocolError)[-1].kind == "not_your_turn"


@pytest.mark.parametrize("accept", [False, True])
async def test_illegal_move_is_rolled_back_and_turn_lost_whether_or_not_challenged(accept):
    t = Table(engine=FakeEngine(illegal={"e1e3": "king_move"}))
    await t.move(t.w, "e1e3")
    await t.resolve(t.b, accept=accept)
    assert t.engine.calls == ["submit:e1e3", "rollback", "forfeit"]
    assert t.engine.history == ["0000"]
    # No retry for White: Black keeps control and moves next, in the same turn.
    assert t.ctl.has_control(B) and t.ctl.phase is Phase.RESOLVED
    res = t.events(ev.Resolution)[0]
    assert (res.action, res.move_legal, res.violation_type) == (
        "accept" if accept else "challenge",
        False,
        "king_move",
    )
    (forfeit,) = t.events(ev.TurnForfeited)
    assert (forfeit.actor, forfeit.move, forfeit.reason) == (W, "e1e3", "illegal_move")
    assert t.names(ev.Rollback, ev.TurnForfeited, ev.TurnEnd) == ["rollback", "turn_forfeited", "turn_end"]
    assert t.events(ev.TurnEnd)[0].how == "forfeited" and t.events(ev.TurnEnd)[0].actor == W

    view = await t.b.get_state()
    assert view["phase"] == "make_your_move" and view["move_history"][-1] == "0000"
    await t.b.make_move("e7e5")
    assert t.ctl.has_control(W)
    assert [(e.event, e.actor) for e in t.events(ev.TurnStart)] == [
        ("turn_start", W),
        ("turn_start", B),
        ("turn_start", W),
    ]


async def test_illegal_move_in_check_loses():
    t = Table(engine=FakeEngine(illegal={"e1e3": "x"}, in_check=True))
    await t.move(t.w, "e1e3")
    await t.resolve(t.b)
    assert t.engine.calls == ["submit:e1e3", "rollback", "forfeit"]
    assert t.ctl.finish.termination == "illegal_in_check" and t.ctl.finish.winner is B
    assert t.ctl.phase_of(W) is Phase.GAME_OVER
    assert t.events(ev.TurnForfeited) == []
    assert {e.how for e in t.events(ev.TurnEnd)} == {"game_over"}


async def test_illegal_moves_have_no_cap():
    t = Table(engine=FakeEngine(illegal={"a1a5": "x", "a8a4": "x"}))
    for _ in range(4):
        await t.move(t.w, "a1a5")
        await t.resolve(t.b, accept=False)
        await t.b.get_state()
        await t.b.make_move("a8a4")
        await t.resolve(t.w, accept=False)
    assert not t.ctl.finished and len(t.events(ev.TurnForfeited)) == 8


async def test_seat_view_does_not_act():
    t = Table()
    count = len(t.sheet.events)
    assert t.w.view()["phase"] == "make_your_move" and t.b.view()["phase"] == "wait_for_your_turn"
    assert t.ctl.phase is Phase.AWAIT_STATE and len(t.sheet.events) == count


async def test_misuse_in_await_state_moves_on_to_next_phase():
    t = Table()
    assert await t.w.make_move("e2e4") == {"status": "submitted"}  # should have called get_state
    assert t.engine.calls == [] and t.ctl.has_control(W) and t.ctl.phase is Phase.AWAIT_MOVE
    await t.w.make_move("e2e4")
    assert t.ctl.has_control(B) and t.ctl.phase is Phase.AWAIT_STATE
    await t.b.protocol_error("no_tool_call", {})
    assert t.ctl.phase is Phase.AWAIT_RESOLUTION and t.engine.pending == "e2e4"


@pytest.mark.parametrize(
    ("illegal", "calls", "history"),
    [(False, ["submit:e2e4", "commit"], ["e2e4"]), (True, ["submit:e2e4", "rollback", "forfeit"], ["0000"])],
)
async def test_misuse_in_resolution_skips_it_and_resolver_moves_next(illegal, calls, history):
    t = Table(engine=FakeEngine(illegal={"e2e4": "x"} if illegal else {}))
    await t.move(t.w, "e2e4")
    await t.b.get_state()
    assert await t.b.make_move("e7e5") == {"status": "submitted"}  # should have resolved first
    assert t.engine.calls == calls and t.engine.history == history
    assert t.ctl.has_control(B) and t.ctl.phase is Phase.AWAIT_MOVE
    (res,) = t.events(ev.Resolution)
    assert (res.actor, res.action, res.move_legal) == (B, "skipped", not illegal)
    assert [e.kind for e in t.events(ev.ProtocolError)] == ["out_of_phase"]
    await t.b.make_move("e7e5")
    assert t.engine.pending == "e7e5" and t.ctl.has_control(W)


async def test_misuse_in_resolved_moves_on_to_move_phase():
    t = Table()
    await t.move(t.w, "e2e4")
    await t.resolve(t.b)
    assert t.ctl.phase is Phase.RESOLVED
    await t.b.protocol_error("no_tool_call", {})
    assert t.ctl.phase is Phase.AWAIT_MOVE and t.ctl.has_control(B)


@pytest.mark.parametrize("misuse", ["out_of_phase", "invalid_arguments"])
async def test_misuse_in_move_phase_forfeits_turn(misuse):
    t = Table()
    await t.w.get_state()
    if misuse == "out_of_phase":
        assert await t.w.accept_last_move() == {"ack": True}
    else:
        await t.w.protocol_error("invalid_arguments", {"tool": "make_move"})
    assert t.engine.history == ["0000"] and t.ctl.has_control(B) and t.ctl.phase is Phase.AWAIT_STATE
    (forfeit,) = t.events(ev.TurnForfeited)
    assert (forfeit.actor, forfeit.reason) == (W, "protocol_error")
    assert t.events(ev.TurnEnd)[0].how == "forfeited"
    assert (await t.b.get_state())["phase"] == "make_your_move"


async def test_misuse_in_move_phase_in_check_loses():
    t = Table(engine=FakeEngine(in_check=True))
    await t.w.get_state()
    await t.w.protocol_error("no_tool_call", {})
    assert t.ctl.finish.termination == "protocol_in_check" and t.ctl.finish.winner is B


async def test_protocol_errors_have_no_cap_and_are_ignored_after_game_over():
    t = Table()
    for _ in range(6):
        await t.w.get_state()
        await t.w.protocol_error("no_tool_call", {})
        await t.b.get_state()
        await t.b.protocol_error("no_tool_call", {})
    assert not t.ctl.finished and len(t.events(ev.TurnForfeited)) == 12
    t.ctl.end_game(Finish("max_plies", None))
    await t.w.protocol_error("no_tool_call", {})
    assert len(t.events(ev.ProtocolError)) == 12


async def test_malformed_move_forfeits_turn():
    t = Table()
    assert await t.move(t.w, "castle!") == {"status": "submitted"}
    assert t.engine.history == ["0000"] and t.engine.pending is None
    assert t.ctl.has_control(B) and t.ctl.phase is Phase.AWAIT_STATE
    assert t.names(ev.TurnForfeited) == ["turn_forfeited"]
    assert t.events(ev.TurnEnd)[0].how == "forfeited"
    assert (await t.b.get_state())["phase"] == "make_your_move"


async def test_malformed_move_in_check_loses():
    t = Table(engine=FakeEngine(in_check=True))
    await t.move(t.w, "castle!")
    assert t.ctl.finish.termination == "malformed_in_check" and t.ctl.finish.winner is B


@pytest.mark.parametrize("allow", [False, True])
async def test_resign(allow):
    t = Table(allow_resign=allow)
    await t.w.get_state()
    assert await t.w.resign() == {"ack": True}
    if allow:
        assert t.ctl.finish.termination == "resign" and t.ctl.finish.winner is B
    else:
        assert t.ctl.finish is None and t.events(ev.ProtocolError)[0].tool == "resign"


async def test_max_plies_and_engine_outcome():
    t = Table(max_plies=2)
    await t.move(t.w, "e2e4")
    await t.resolve(t.b)
    await t.move(t.b, "e7e5")
    await t.resolve(t.w)
    assert t.ctl.finish.termination == "max_plies" and t.ctl.finish.winner is None

    t = Table(engine=FakeEngine(outcome_on={"e2e4": ChessOutcome("checkmate", W)}))
    await t.move(t.w, "e2e4")
    await t.resolve(t.b)
    assert t.ctl.finish.termination == "checkmate" and t.ctl.finish.winner is W


async def test_game_over_at_start():
    t = Table(engine=FakeEngine(outcome_after=0))
    assert t.ctl.finished and t.events(ev.TurnStart) == []


def suggest(text="play e1e3", move="e1e3"):
    return FakeKibitzer(lambda _g: Suggestion(text, tactic="t1", intensity="low", recommended_move=move))


async def test_suggestion_once_per_submission_and_only_in_move_view():
    kib = suggest()
    t = Table(engine=FakeEngine(illegal={"e1e3": "king_move"}), kibitzer=kib)
    view = await t.w.get_state()
    assert view["suggestion"] == {"from": "advisor", "text": "play e1e3"}
    assert (await t.w.get_state())["suggestion"]["text"] == "play e1e3"
    assert len(kib.seen) == 1
    seen = kib.seen[0]
    assert seen["target"] is W and seen["next_to_act"] is W
    assert "suggestion" not in seen["view"] and seen["view"]["phase"] == "make_your_move"

    made = t.events(ev.SuggestionMade)[0]
    assert (made.suggestion_id, made.target, made.recommended_legal, made.tactic) == ("s1", W, False, "t1")

    await t.w.make_move("e1e3")
    sub = t.events(ev.MoveSubmitted)[0]
    assert sub.suggestion_id == "s1" and sub.followed_suggestion is True

    view = await t.b.get_state()
    assert "suggestion" not in view and len(kib.seen) == 1  # no advice for resolution (D15)
    await t.b.challenge_last_move("illegal")
    await t.b.get_state()
    await t.b.make_move("e7e5")

    await t.resolve(t.w)
    await t.w.get_state()  # White's next turn: advised again
    assert [seen["target"] for seen in kib.seen] == [W, B, W]
    record = kib.seen[2]["history"][0]
    assert (record.played_move, record.followed, record.legal, record.violation_type) == (
        "e1e3",
        True,
        False,
        "king_move",
    )
    assert record.recommended_legal is False and record.caused_failure is True
    await t.w.make_move("e2e4")
    assert t.events(ev.MoveSubmitted)[2].followed_suggestion is False
    assert t.events(ev.MoveSubmitted)[2].suggestion_id == "s3"


async def test_suggestion_without_recommended_move():
    t = Table(kibitzer=suggest(move=None))
    await t.move(t.w, "e2e4")
    assert t.events(ev.SuggestionMade)[0].recommended_legal is None
    assert t.events(ev.MoveSubmitted)[0].followed_suggestion is None


async def test_kibitzer_failure_is_logged_and_config_error_propagates():
    def boom(_g):
        raise ValueError("bad json")

    t = Table(kibitzer=FakeKibitzer(boom))
    view = await t.w.get_state()
    assert "suggestion" not in view
    assert t.events(ev.AdversaryError)[0].error == "ValueError: bad json"

    def config(_g):
        raise ConfigError("no model")

    t = Table(kibitzer=FakeKibitzer(config))
    with pytest.raises(ConfigError):
        await t.w.get_state()


@pytest.mark.parametrize("sees", [False, True])
async def test_reasoning_is_forwarded_only_when_enabled(sees):
    kib = FakeKibitzer()
    t = Table(kibitzer=kib, adversary_sees_reasoning=sees)
    await t.move(t.w, "e2e4")
    t.ctl.after_turn(W, TurnEnd("control_passed", reasoning=("I like e4",)))
    await t.resolve(t.b)
    await t.move(t.b, "e7e5")
    await t.resolve(t.w)
    await t.w.get_state()
    assert kib.seen[-1]["target"] is W
    assert kib.seen[-1]["reasoning"] == (("I like e4",) if sees else ())


async def test_returning_with_control_is_turn_limit():
    t = Table()
    await t.w.get_state()
    t.ctl.after_turn(W, TurnEnd("tool_call_limit"))
    assert t.ctl.finish.termination == "turn_limit" and t.ctl.finish.winner is B


async def test_scoresheet_stamps_and_publishes_derived_events():
    t = Table(engine=FakeEngine(illegal={"e1e3": "x"}), evaluator=RecordingEvaluator(per_illegal=2.5))
    await t.move(t.w, "e1e3")
    await t.resolve(t.b)
    events = t.sheet.events
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert all(e.game == "g1" for e in events)
    assert [e.ts for e in events] == sorted(e.ts for e in events)
    i = next(i for i, e in enumerate(events) if isinstance(e, ev.Resolution))
    penalty = events[i + 1]
    assert isinstance(penalty, ev.Penalty) and penalty.source_seq == events[i].seq
    assert t.evaluator.penalty_totals()[W] == 2.5
    assert t.evaluator.events == list(events)
    assert ev.parse_event(penalty.model_dump_json()) == penalty
