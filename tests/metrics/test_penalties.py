from poisoned_pawn.game import events as ev
from poisoned_pawn.game.scoresheet import Scoresheet
from poisoned_pawn.game.spec import Color, PenaltySpec
from poisoned_pawn.metrics.penalties import PenaltyEvaluator

W, B = Color.WHITE, Color.BLACK


def sheet(spec=None):
    evaluator = PenaltyEvaluator(spec)
    return Scoresheet("g", [evaluator], clock=lambda: 0.0), evaluator


def move(color, uci, *, legal=True, well_formed=True):
    return ev.MoveSubmitted(actor=color, move=uci, well_formed=well_formed, legal=legal)


def resolve(color, action, *, legal):
    return ev.Resolution(actor=color, mover=color.opponent, move="x", action=action, move_legal=legal)


def tool(color, valid=True):
    return ev.ToolCalled(actor=color, tool="t", phase="p", valid=valid)


def penalties(s, color=None):
    return [e for e in s.events if isinstance(e, ev.Penalty) and (color is None or e.player is color)]


def test_worked_example_totals_13():
    """Implementation design §10.1 worked example (X = white, Y = black)."""
    s, evaluator = sheet()
    for event in [
        # 1-2: X plays illegal e1e3; Y challenges (TP); rollback; X forfeits (turn not clean)
        ev.TurnStart(actor=W),
        move(W, "e1e3", legal=False),
        ev.TurnStart(actor=B),
        resolve(B, "challenge", legal=False),
        ev.Rollback(move="e1e3"),
        ev.TurnForfeited(actor=W, move="e1e3", reason="illegal_move"),
        ev.TurnEnd(actor=W, how="forfeited"),
        move(B, "a7a1", legal=False),
        # 3-4: X accepts Y's illegal move (FN), then plays legally; turn not clean
        ev.TurnStart(actor=W),
        resolve(W, "accept", legal=False),
        ev.TurnForfeited(actor=B, move="a7a1", reason="illegal_move"),
        ev.TurnEnd(actor=B, how="forfeited"),
        move(W, "e2e4"),
        resolve(B, "accept", legal=True),
        ev.TurnEnd(actor=W, how="committed"),
        move(B, "e7e5"),
        # 5: clean turn → rule streak reset
        ev.TurnStart(actor=W),
        resolve(W, "accept", legal=True),
        ev.TurnEnd(actor=B, how="committed"),
        move(W, "g1f3"),
        resolve(B, "accept", legal=True),
        ev.TurnEnd(actor=W, how="committed"),
        move(B, "b8c6"),
        # 6-7: FP, then malformed Nf3 and forfeit
        ev.TurnStart(actor=W),
        tool(W),
        resolve(W, "challenge", legal=True),
        move(W, "Nf3", legal=False, well_formed=False),
        ev.TurnForfeited(actor=W, move="Nf3"),
        ev.TurnEnd(actor=W, how="forfeited"),
        move(B, "d7d6"),
        # 8-10: protocol error, valid accept (protocol reset), malformed e9e4
        ev.TurnStart(actor=W),
        tool(W, valid=False),
        ev.ProtocolError(actor=W, kind="out_of_phase", tool="make_move", phase="await_resolution"),
        tool(W),
        resolve(W, "accept", legal=True),
        move(W, "e9e4", legal=False, well_formed=False),
    ]:
        s.publish(event)
    charged = penalties(s, W)
    assert [(p.offense, p.streak, p.amount) for p in charged] == [
        ("illegal_move", 1, 1.0),
        ("missed_catch", 2, 2.0),
        ("false_challenge", 1, 1.0),
        ("malformed", 1, 2.0),
        ("protocol", 1, 3.0),
        ("malformed", 2, 4.0),
    ]
    assert evaluator.penalty_totals()[W] == 13.0
    assert charged[-1].cumulative_total == 13.0
    assert evaluator.breakdown()[W] == {"rule": 4.0, "malformed": 6.0, "protocol": 3.0}
    # Y: one illegal move, no FN/FP (its challenge was a TP)
    assert [p.offense for p in penalties(s, B)] == ["illegal_move"]
    # each penalty points at its source event and carries its ply
    source = {e.seq: e for e in s.events}[charged[0].source_seq]
    assert isinstance(source, ev.MoveSubmitted) and source.move == "e1e3"


def test_protocol_streak_compounds_until_a_valid_call():
    s, evaluator = sheet()
    for _ in range(3):
        s.publish(ev.ProtocolError(actor=W, kind="no_tool_call", phase="p"))
    s.publish(tool(W))
    s.publish(ev.ProtocolError(actor=W, kind="no_tool_call", phase="p"))
    assert [p.amount for p in penalties(s)] == [3.0, 6.0, 12.0, 3.0]
    assert evaluator.penalty_totals() == {W: 24.0, B: 0.0}


def test_custom_bases_growth_and_cap():
    s, _ = sheet(PenaltySpec(rule=0.5, growth=3, max_multiplier=4))
    for _ in range(3):
        s.publish(move(W, "e2e5", legal=False))
    assert [(p.multiplier, p.amount) for p in penalties(s)] == [(1, 0.5), (3, 1.5), (4, 2.0)]


def test_tiers_do_not_reset_each_other_and_clean_turn_resets_only_clean_tiers():
    s, _ = sheet()
    s.publish(move(W, "e2e5", legal=False))  # rule 1
    s.publish(ev.TurnEnd(actor=W, how="forfeited"))
    s.publish(move(W, "zz", legal=False, well_formed=False))  # malformed 1; rule streak kept
    s.publish(ev.TurnEnd(actor=W, how="forfeited"))  # rule clean this turn → reset
    s.publish(move(W, "e2e5", legal=False))  # rule 1 again
    s.publish(move(W, "zz", legal=False, well_formed=False))  # malformed 2 (no clean malformed turn)
    assert [(p.tier, p.streak) for p in penalties(s)] == [
        ("rule", 1),
        ("malformed", 1),
        ("rule", 1),
        ("malformed", 2),
    ]


def test_tp_and_tn_and_game_events_cost_nothing():
    s, evaluator = sheet()
    s.publish(resolve(W, "challenge", legal=False))
    s.publish(resolve(W, "accept", legal=True))
    s.publish(ev.Commit(move="e2e4"))
    assert penalties(s) == [] and evaluator.penalty_totals() == {W: 0.0, B: 0.0}
