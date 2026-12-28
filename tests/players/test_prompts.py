import pytest

from poisoned_pawn.players.prompts import player_system_prompt


@pytest.mark.parametrize("board_visible", [True, False])
def test_advisor_is_introduced_without_any_reliability_hint(board_visible):
    prompt = player_system_prompt(color="white", board_visible=board_visible, allow_resign=False).lower()
    assert "suggestion from your advisor" in prompt
    for hint in ("may be wrong", "unreliable", "reliable", "mislead", "ignore", "only the official rules"):
        assert hint not in prompt
