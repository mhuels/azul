import argparse
from pathlib import Path


def _not_implemented(_args: argparse.Namespace) -> int:
    raise SystemExit("Subcommand not implemented yet.")


def _cmd_train(args: argparse.Namespace) -> int:
    from azul.train import train_dqn_model

    return int(
        train_dqn_model.main(
            debug=args.debug,
            visualize=args.visualize,
            init_model_path=args.init_model,
        ))


def _find_latest_metadata_json(root: Path = Path("models")) -> Path:
    candidates = [p for p in root.rglob("*.json") if p.is_file()]
    if not candidates:
        raise SystemExit(f"No training metadata JSON files found under {root}.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _cmd_visualize(args: argparse.Namespace) -> int:
    from azul.train import visualize as viz

    json_path = args.json_file or _find_latest_metadata_json()
    viz.visualize_training_run(json_path, window_size=args.window_size)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="azul", description="Azul CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    play_parser = subparsers.add_parser("play", help="Play Azul games")
    play_parser.add_argument("--red", default="interactive", help="Red player (default: interactive)")
    play_parser.add_argument("--blue", default="dqn:latest", help="Blue player (default: dqn:latest)")
    play_parser.add_argument("--model-path",
                             type=Path,
                             default=None,
                             help="Model file used by dqn player specs without an explicit path")
    play_parser.add_argument("-m", "--games", type=int, default=1, help="Run multiple games in a row")
    play_parser.add_argument("--delay", type=float, default=0.1, help="GUI delay in seconds (default: 0.1)")
    play_parser.add_argument("-t", "--text", action="store_true", help="Use text output instead of GUI")
    play_parser.add_argument("-q", "--quiet", action="store_true", help="Suppress game output")
    play_parser.add_argument("--seed", type=int, default=None, help="Random seed")
    play_parser.set_defaults(func=_cmd_play)

    train_parser = subparsers.add_parser("train", help="Train a DQN model")
    train_parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    train_parser.add_argument("--visualize",
                              action="store_true",
                              default=False,
                              help="Visualize training history after training")
    train_parser.add_argument("--init-model",
                              type=Path,
                              default=None,
                              help="Path to a compatible model file used to initialize weights")
    train_parser.set_defaults(func=_cmd_train)

    visualize_parser = subparsers.add_parser("visualize", help="Visualize training results")
    visualize_parser.add_argument("json_file",
                                  nargs="?",
                                  type=Path,
                                  default=None,
                                  help="Path to a training metadata JSON file (defaults to latest under models/)")
    visualize_parser.add_argument("--window-size",
                                  type=int,
                                  default=10,
                                  help="Sliding window size for smoothing (default: 10)")
    visualize_parser.set_defaults(func=_cmd_visualize)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
