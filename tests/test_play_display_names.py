from pathlib import Path

import azul.play as play
from azul.play import PlayerSpec
from azul.types import PlayerType


def test_from_cli_sets_display_name_for_builtin_player() -> None:
    spec = PlayerSpec.from_cli("interactive", "--p1")
    assert spec.player_type == PlayerType.INTERACTIVE
    assert spec.display_name == "interactive"


def test_from_cli_sets_display_name_for_registered_alias() -> None:
    spec = PlayerSpec.from_cli("dqn:v5", "--p2")
    assert spec.player_type == PlayerType.DQN
    assert spec.display_name == "dqn:v5"


def test_from_cli_shortens_long_model_stem_for_display() -> None:
    spec = PlayerSpec.from_cli(
        "dqn:models/dqn/reward_fixes_and_improvements/delayed_rewards_from_score/"
        "DQN_128x128x128_nrounds=40000_20260125-075959.keras",
        "--p2",
    )
    assert spec.player_type == PlayerType.DQN
    assert spec.display_name == "DQN_128x128x128..."


def test_from_cli_uses_short_model_stem_for_display() -> None:
    spec = PlayerSpec.from_cli("dqn:models/tiny.keras", "--p2")
    assert spec.player_type == PlayerType.DQN
    assert spec.display_name == "tiny"


def test_from_cli_maps_latest_to_resolved_registered_version(tmp_path: Path, monkeypatch) -> None:
    registered_dir = tmp_path / "models_registered"
    registered_dir.mkdir(parents=True, exist_ok=True)
    (registered_dir / "dqn_v2.keras").write_bytes(b"")
    (registered_dir / "dqn_v7.keras").write_bytes(b"")
    monkeypatch.setattr(play, "REGISTERED_MODELS_DIR", registered_dir)

    spec = PlayerSpec.from_cli("dqn:latest", "--p2")
    assert spec.player_type == PlayerType.DQN
    assert spec.display_name == "dqn:v7"
