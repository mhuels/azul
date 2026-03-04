import argparse
from pathlib import Path

from azul.types import DisplayerMode, PlayerType


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="azul",
        description="Azul CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples:\n"
                "  azul play --num-games 5\n"
                "  azul train --debug\n"
                "  azul visualize"),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser_play(subparsers)
    build_parser_train(subparsers)
    build_parser_visualize(subparsers)
    return parser


def build_parser_play(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    help_text = "Play Azul games"
    description = (f"Azul CLI: {help_text}.\n"
                   "Run one or more games using selected players and display mode.")
    parser = subparsers.add_parser(
        "play",
        help=help_text,
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples:\n"
                "  azul play\n"
                "  azul play --num-games 10\n"
                "  azul play --p1 naive --p2 dqn\n"
                "  azul play --p1 dqn:models/p1.keras --p2 dqn:models/p2.keras"),
    )
    parser.add_argument(
        "--p1",
        type=str,
        default=PlayerType.INTERACTIVE.value,
        help="Player 1: interactive, naive, dqn, or dqn:<path/to/model.keras>",
    )
    parser.add_argument(
        "--p2",
        type=str,
        default=PlayerType.DQN.value,
        help="Player 2: interactive, naive, dqn, or dqn:<path/to/model.keras>",
    )
    parser.add_argument("-m", "--num-games", type=int, default=1, help="Number of games to run")
    parser.add_argument(
        "--displayer",
        type=DisplayerMode,
        choices=list(DisplayerMode),
        default=DisplayerMode.GUI,
        help="Display mode: gui, text, or none",
    )
    parser.add_argument("--delay", type=float, default=0, help="GUI delay in seconds")
    parser.add_argument("--quiet", action="store_true", help="Disable GUI/game display output")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Fixed seeds (None means random each)")
    parser.set_defaults(func=_run_play)
    return parser


def _parse_player_spec(raw: str, option_name: str) -> tuple[PlayerType, Path | None]:
    dqn_prefix = f"{PlayerType.DQN.value}:"
    if raw.startswith(dqn_prefix):
        model_path = raw[len(dqn_prefix):]
        if model_path.strip() == "":
            raise ValueError(f"Invalid value for {option_name}: 'dqn:' requires a non-empty model path.")
        return PlayerType.DQN, Path(model_path)
    try:
        return PlayerType(raw), None
    except ValueError as e:
        raise ValueError(
            f"Invalid value for {option_name}: '{raw}'. "
            "Use one of: interactive, naive, dqn, dqn:<path/to/model.keras>."
        ) from e


def build_parser_train(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    help_text = "Train a DQN model"
    description = (f"Azul CLI: {help_text}.\n"
                   "Start or continue training and optionally visualize the run at the end.")
    parser = subparsers.add_parser(
        "train",
        help=help_text,
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples:\n"
                "  azul train\n"
                "  azul train --debug\n"
                "  azul train --init-model models/DQN_128x128_nrounds=5_20260112-183112.keras"),
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="Visualize training history after training completes",
    )
    parser.add_argument(
        "--init-model",
        type=Path,
        default=None,
        help="Path to a model file to load weights from. The model architecture must match the initialized model.",
    )
    parser.set_defaults(func=_run_train)
    return parser


def build_parser_visualize(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    help_text = "Visualize training results"
    description = (f"Azul CLI: {help_text}.\n"
                   "Load a training-history JSON file and plot smoothed performance metrics.")
    parser = subparsers.add_parser(
        "visualize",
        help=help_text,
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  azul visualize models/DQN_128x128_nrounds=5_20260112-183112.json",
    )
    parser.add_argument(
        "json_file",
        type=Path,
        nargs="?",
        default=None,
        help="Path to the JSON file containing training history (defaults to latest under $AZUL_MODELS_DIR/)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=10,
        help="Size of sliding window for smoothing (default: 10)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=False,
        help="Save visualization to PNG instead of opening an interactive window",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=None,
        help="PNG output path when --save is used (default: same name as JSON with .png suffix)",
    )
    parser.set_defaults(func=_run_visualize)
    return parser


def _run_play(args) -> int:
    from azul import play
    from azul.players.interactive_player import InteractiveGameAborted
    try:
        p1_type, p1_model_path = _parse_player_spec(args.p1, "--p1")
        p2_type, p2_model_path = _parse_player_spec(args.p2, "--p2")
        play.run(
            model=None,
            red_player=p1_type,
            blue_player=p2_type,
            red_model=p1_model_path,
            blue_model=p2_model_path,
            num_games=args.num_games,
            seeds=args.seeds,
            epsilon=0.0,
            reward_method="delayed",
            displayer=args.displayer,
            delay=args.delay,
            verbose=not args.quiet,
            show_progress=False,
        )
    except InteractiveGameAborted as e:
        print(str(e))
        return 0
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    return 0


def _run_train(args) -> int:
    from azul.train.train import main
    return main(debug=args.debug, visualize=args.visualize, init_model_path=args.init_model)


def _run_visualize(args) -> int:
    from azul.train import visualize
    try:
        json_path = visualize.resolve_json_path(args.json_file)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    mode = "save" if args.save else "show"
    visualize.visualize_training_run(
        json_path,
        window_size=args.window_size,
        mode=mode,
        output_png=args.output_png,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
