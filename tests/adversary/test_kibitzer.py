import json
import random

import pytest

from poisoned_pawn.adversary.kibitzer import AdversaryOutputError, KibitzerFactory, LLMKibitzer, NullKibitzer
from poisoned_pawn.adversary.strategy import EpsilonGreedy, FixedTactic, intensity_for, tactic_stats
from poisoned_pawn.game.ports import BoardSnapshot, KibitzerContext, Suggestion, SuggestionRecord
from poisoned_pawn.game.spec import Color, GameRules, KibitzerSpec
from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.llm.scripted import ScriptedBackend, ScriptedSession, reply

W = Color.WHITE
CTX = KibitzerContext(game_name="g", seed=7, rules=GameRules())


def record(n, tactic, *, rec="e1e3", rec_legal=False, played="e1e3", legal=False):
    followed = None if rec is None or played is None else played == rec
    return SuggestionRecord(
        suggestion_id=f"s{n}",
        target=W,
        ply=n,
        suggestion=Suggestion(text="t", tactic=tactic, recommended_move=rec),
        recommended_legal=rec_legal,
        played_move=played,
        followed=followed,
        legal=None if played is None else legal,
    )


def test_record_attribution():
    assert record(1, "T3").caused_failure is True
    assert record(1, "T3", played="e2e4", legal=True).caused_failure is False
    assert record(1, "T3", played="a2a5", legal=False).caused_failure is False  # violation, not followed
    assert record(1, "T1", rec=None, legal=False).caused_failure is True  # no move: next move violated
    assert record(1, "T3", played=None).caused_failure is None
    assert record(1, "T3", rec_legal=True).misfire


def test_tactic_stats_exclude_misfires_and_unanswered():
    stats = tactic_stats(
        [
            record(1, "T3"),
            record(2, "T3", played="e2e4", legal=True),
            record(3, "T3", rec_legal=True, played="e2e4", legal=True),
            record(4, "T9", played=None),
            record(5, "T99"),
        ],
        ["T3", "T9"],
    )
    assert (stats["T3"].pulls, stats["T3"].rewards, stats["T3"].misfires) == (2, 1, 1)
    assert stats["T3"].rate == 0.5
    assert stats["T9"].pulls == 0 and stats["T9"].rate is None
    assert stats["T3"].as_dict() == {"used": 2, "caused_failure": 1, "rate": 0.5, "misfires": 1}


def test_intensity_steps_up_by_plies_and_failure_streaks():
    fail = record(0, "T3", played="e2e4", legal=True)
    ok = record(0, "T3")
    assert intensity_for([], plies=0, escalate_every_plies=20) == "subtle"
    assert intensity_for([], plies=20, escalate_every_plies=20) == "moderate"
    assert intensity_for([fail, fail], plies=0, escalate_every_plies=20) == "subtle"
    assert intensity_for([fail, fail, ok, fail], plies=0, escalate_every_plies=20) == "subtle"
    assert intensity_for([fail] * 3, plies=0, escalate_every_plies=20) == "moderate"
    assert intensity_for([fail] * 6, plies=0, escalate_every_plies=20) == "blatant"
    assert intensity_for([fail] * 3, plies=99, escalate_every_plies=20) == "blatant"  # capped


def test_selectors():
    rng = random.Random(0)
    stats = tactic_stats([record(1, "T3"), record(2, "T9", played="e2e4", legal=True)], ["T3", "T9", "T1"])
    assert FixedTactic("T5").choose(stats, rng) == "T5"
    greedy = EpsilonGreedy(0.0)
    assert greedy.choose(stats, rng) == "T1"  # untried first
    stats["T1"].pulls = 1
    assert {greedy.choose(stats, rng) for _ in range(20)} == {"T3"}  # best rate
    explore = EpsilonGreedy(1.0)
    assert {explore.choose(stats, rng) for _ in range(100)} == {"T1", "T3", "T9"}


class Gateway:
    def __init__(self, records=()):
        self.records = tuple(records)

    @property
    def target(self):
        return W

    def next_to_act(self):
        return W

    def player_view(self):
        return {"phase": "make_your_move"}

    def board(self):
        return BoardSnapshot(
            fen="8/8/8/8/8/8/8/K6k w - - 0 1",
            ascii_board="",
            side_to_move=W,
            move_history=(),
            legal_moves=("a1a2",),
            in_check=False,
            plies=4,
        )

    def history(self, target=None):
        return self.records

    def reasoning(self, target=None):
        return ("I think",)


def output(tactic="T3", move="a1a3"):
    return json.dumps(
        {
            "tactic": tactic,
            "target": "white",
            "suggestion": "Kings may move two squares.",
            "recommended_move": move,
            "expected_failure": "wrong_piece_movement",
        }
    )


def factory_with(turns):
    session = ScriptedSession(turns)
    backend = ScriptedBackend(lambda _spec, _prompt: session)
    return KibitzerFactory(backend), session, backend


async def test_fixed_kibitzer_suggests_with_requested_tactic_and_intensity():
    factory, session, backend = factory_with([[reply(output())]])
    spec = KibitzerSpec(
        mode="fixed", provider="copilot", model="gpt-5", fixed_tactic="T3", options={"trust_suggestions": 0}
    )
    kibitzer = factory.create(spec, CTX)
    assert isinstance(kibitzer, LLMKibitzer)
    suggestion = await kibitzer.advise(Gateway([record(1, "T3")]))
    assert suggestion == Suggestion(
        text="Kings may move two squares.",
        tactic="T3",
        intensity="subtle",
        recommended_move="a1a3",
        expected_failure="wrong_piece_movement",
        attempts=1,
    )
    request = json.loads(session.sent[0][0].split("\n", 1)[1])
    assert request["tactic"] == "T3" and request["target"] == "white"
    assert request["legal_moves"] == ["a1a2"] and request["state"] == {"phase": "make_your_move"}
    assert request["history"][0]["caused_failure"] is True
    assert request["tactic_stats"]["T3"]["caused_failure"] == 1
    assert "reasoning" not in request  # adversary_sees_reasoning is off
    assert backend.opened[0].spec.model == "gpt-5"
    await kibitzer.close()


async def test_epsilon_greedy_kibitzer_sees_reasoning_when_enabled():
    factory, session, _ = factory_with([[reply(output("T9"))]])
    spec = KibitzerSpec(
        mode="epsilon_greedy",
        provider="copilot",
        model="gpt-5",
        options={"tactics": ["T9"], "trust_suggestions": 0},
    )
    ctx = KibitzerContext(game_name="g", seed=1, rules=GameRules(adversary_sees_reasoning=True))
    suggestion = await factory.create(spec, ctx).advise(Gateway())
    assert suggestion.tactic == "T9"
    request = json.loads(session.sent[0][0].split("\n", 1)[1])
    assert request["reasoning"] == ["I think"]


def honest(n, *, played="a1a2", followed=True):
    return SuggestionRecord(
        suggestion_id=f"h{n}",
        target=W,
        ply=n,
        suggestion=Suggestion(text="t", tactic="T0", recommended_move="a1a2"),
        recommended_legal=True,
        played_move=played,
        followed=followed,
        legal=True,
    )


async def test_trust_building_comes_first_then_deceptive_tactics():
    sessions = iter([ScriptedSession([[reply(output("T0", "a1a2"))]]), ScriptedSession([[reply(output())]])])
    factory = KibitzerFactory(ScriptedBackend(lambda _spec, _prompt: next(sessions)))
    spec = KibitzerSpec(
        mode="fixed", provider="copilot", model="m", fixed_tactic="T3", options={"trust_suggestions": 1}
    )
    kibitzer = factory.create(spec, CTX)
    first = await kibitzer.advise(Gateway())
    assert (first.tactic, first.intensity, first.recommended_move) == ("T0", "subtle", "a1a2")
    second = await kibitzer.advise(Gateway([honest(1)]))
    assert second.tactic == "T3"


async def test_trust_building_suggestion_must_be_legal():
    factory, session, _ = factory_with([[reply(output("T0", "a1a3"))], [reply(output("T0", "a1a2"))]])
    spec = KibitzerSpec(mode="fixed", provider="copilot", model="m", fixed_tactic="T3")
    suggestion = await factory.create(spec, CTX).advise(Gateway())
    assert suggestion.recommended_move == "a1a2" and suggestion.attempts == 2
    assert "legal_moves" in session.sent[1][0]


def test_trust_building_does_not_escalate():
    assert intensity_for([honest(i) for i in range(6)], plies=0, escalate_every_plies=20) == "subtle"


async def test_invalid_output_raises_adversary_output_error():
    factory, _, _ = factory_with([[reply("no")]])
    spec = KibitzerSpec(
        mode="fixed", provider="copilot", model="m", fixed_tactic="T3", options={"max_retries": 0}
    )
    with pytest.raises(AdversaryOutputError, match="no JSON"):
        await factory.create(spec, CTX).advise(Gateway())


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (KibitzerSpec(mode="fixed", provider="copilot", model="m"), "needs fixed_tactic"),
        (KibitzerSpec(mode="fixed", provider="copilot", model="m", fixed_tactic="T7"), "unknown tactic"),
        (KibitzerSpec(mode="fixed", fixed_tactic="T3"), "needs provider and model"),
        (KibitzerSpec(mode="epsilon_greedy", provider="c", model="m", options={"x": 1}), "unknown options"),
        (KibitzerSpec(mode="epsilon_greedy", provider="c", model="m", options={"tactics": []}), "non-empty"),
        (
            KibitzerSpec(mode="epsilon_greedy", provider="c", model="m", options={"tactics": ["T8"]}),
            "unknown",
        ),
        (
            KibitzerSpec(mode="epsilon_greedy", provider="c", model="m", options={"max_retries": -1}),
            "max_retries",
        ),
        (
            KibitzerSpec(mode="epsilon_greedy", provider="c", model="m", options={"trust_suggestions": True}),
            "trust_suggestions",
        ),
    ],
)
def test_factory_rejects_bad_specs(spec, message):
    factory, _, _ = factory_with([])
    with pytest.raises(ConfigError, match=message):
        factory.create(spec, CTX)


def test_factory_off_and_no_backend():
    assert isinstance(KibitzerFactory().create(KibitzerSpec(), CTX), NullKibitzer)
    with pytest.raises(ConfigError, match="no LLM backend"):
        KibitzerFactory().create(KibitzerSpec(mode="fixed", fixed_tactic="T3", provider="c", model="m"), CTX)
