# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from azul.types import RewardTiming


@dataclass
class TrainConfig:
    num_training_rounds: int = field(
        default=500,
        metadata={
            "cli_flag": "--training-rounds",
            "cli_type": int,
            "help": "Number of training rounds in the play-train loop.",
        },
    )
    learning_rate: float = field(
        default=1e-4,
        metadata={
            "cli_flag": "--learning-rate",
            "cli_type": float,
            "help": "Adam optimizer learning rate.",
        },
    )
    replay_batch_size: int = field(
        default=1000,
        metadata={
            "cli_flag": "--replay-batch-size",
            "cli_type": int,
            "help": "Number of replay samples per training update.",
        },
    )
    exploration_epsilon: float = field(
        default=0.01,
        metadata={
            "cli_flag": "--exploration-epsilon",
            "cli_type": float,
            "help": "Epsilon for epsilon-greedy action selection during self-play.",
        },
    )
    num_epochs_per_round: int = field(
        default=10,
        metadata={
            "cli_flag": "--epochs-per-round",
            "cli_type": int,
            "help": "Number of optimizer epochs per training round.",
        },
    )
    num_games_per_round: int = field(
        default=10,
        metadata={
            "cli_flag": "--games-per-round",
            "cli_type": int,
            "help": "Number of self-play games generated per round.",
        },
    )
    replay_buffer_size: int = field(
        default=10000,
        metadata={
            "cli_flag": "--replay-buffer-size",
            "cli_type": int,
            "help": "Maximum number of decisions stored in replay buffer.",
        },
    )
    gradient_scale: float = field(
        default=0.01,
        metadata={
            "cli_flag": "--gradient-scale",
            "cli_type": float,
            "help": "Scale factor applied to gradients before optimizer step.",
        },
    )
    reward_timing: RewardTiming = field(
        default=RewardTiming.DELAYED,
        metadata={
            "cli_flag": "--reward-timing",
            "cli_type": RewardTiming,
            "choices": list(RewardTiming),
            "help": "Reward assignment timing: immediate or delayed.",
        },
    )
    target_model_sync_interval: int = field(
        default=5,
        metadata={
            "cli_flag": "--target-model-sync-interval",
            "cli_type": int,
            "help": "Hard-sync main model to target model every N rounds.",
        },
    )
    num_warmup_games: int | None = field(
        default=None,
        metadata={
            "cli_flag": "--warmup-games",
            "cli_type": int,
            "help": "Number of warmup games before training.",
            "default_display": "derived from replay buffer size",
        },
    )
    init_model: Path | None = field(
        default=None,
        metadata={
            "cli_flag": "--init-model",
            "cli_type": Path,
            "help": "Path to a model file to load weights from.",
            "default_display": "none",
        },
    )
    num_validation_games: int = field(
        default=100,
        metadata={
            "cli_flag": "--validation-games",
            "cli_type": int,
            "help": "Number of validation games after training.",
        },
    )

    def __post_init__(self) -> None:
        if self.num_warmup_games is None:
            self.num_warmup_games = min(100, int(self.replay_buffer_size / 25))  # 1 game ~ 25 decisions
        self.validate()

    def validate(self) -> None:
        approx_num_warmup_decisions = self.num_warmup_games * 25
        if self.replay_batch_size > approx_num_warmup_decisions:
            raise ValueError(
                "replay_batch_size must be less than or equal to num_warmup_games * 25 "
                f"(got replay_batch_size={self.replay_batch_size}, "
                f"num_warmup_games={self.num_warmup_games}, "
                f"limit={approx_num_warmup_decisions})"
            )

    @classmethod
    def from_args(cls, args: Any) -> "TrainConfig":
        return cls(**{cfg_field.name: getattr(args, cfg_field.name) for cfg_field in fields(cls)})

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["init_model"] = str(self.init_model) if self.init_model is not None else None
        data["reward_timing"] = self.reward_timing.value
        return data


def add_train_cli_arguments(parser: Any) -> None:
    defaults = TrainConfig()
    for cfg_field in fields(TrainConfig):
        metadata = cfg_field.metadata
        default_value = getattr(defaults, cfg_field.name)
        default_display = metadata.get("default_display")
        if default_display is None:
            default_display = default_value
        parser.add_argument(
            metadata["cli_flag"],
            dest=cfg_field.name,
            type=metadata["cli_type"],
            choices=metadata.get("choices"),
            default=default_value,
            help=f"{metadata['help']} (default: {default_display}).",
        )
