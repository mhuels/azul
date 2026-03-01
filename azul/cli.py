import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="azul", description="Azul CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser_play(subparsers)
    build_parser_train(subparsers)
    build_parser_visualize(subparsers)
    return parser


def build_parser_play(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("play", help="Play Azul games")
    parser.set_defaults(func=_not_implemented)
    return parser


def build_parser_train(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("train", help="Train a DQN model")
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
    parser = subparsers.add_parser(
        "visualize",
        help="Visualize training results",
        description="Visualize training history from a DQN model JSON file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  azul visualize models/DQN_128x128_nrounds=5_20260112-183112.json",
    )
    parser.add_argument(
        "json_file",
        type=Path,
        nargs="?",
        default=None,
        help="Path to the JSON file containing training history (defaults to latest under models/)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=10,
        help="Size of sliding window for smoothing (default: 10)",
    )
    parser.set_defaults(func=_run_visualize)
    return parser


def _run_visualize(args) -> int:
    from azul.train import visualize
    try:
        json_path = visualize.resolve_json_path(args.json_file)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    visualize.visualize_training_run(json_path, window_size=args.window_size)
    return 0


def _run_train(args) -> int:
    from azul.train.train import main

    return main(debug=args.debug, visualize=args.visualize, init_model_path=args.init_model)


def _not_implemented(_args) -> int:
    raise NotImplementedError("This subcommand is not wired yet.")


if __name__ == "__main__":
    raise SystemExit(main())
