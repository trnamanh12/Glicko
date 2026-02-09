import pytest

from glicko.config import GlickoConfig


def test_glicko1_requires_c():
    with pytest.raises(ValueError, match="requires c"):
        GlickoConfig(rating_system="glicko1")


def test_position_weights_requires_player_or_hybrid():
    with pytest.raises(ValueError, match="position_weights_enabled requires"):
        GlickoConfig(rating_mode="team", position_weights_enabled=True)
