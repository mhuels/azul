import argparse


def _not_implemented(_args: argparse.Namespace) -> int:
    raise SystemExit("Subcommand not implemented yet.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="azul", description="Azul CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    play_parser = subparsers.add_parser("play", help="Play Azul games")
    play_parser.set_defaults(func=_not_implemented)

    train_parser = subparsers.add_parser("train", help="Train a DQN model")
    train_parser.set_defaults(func=_not_implemented)

    visualize_parser = subparsers.add_parser("visualize", help="Visualize training results")
    visualize_parser.set_defaults(func=_not_implemented)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
