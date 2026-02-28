import argparse
from pathlib import Path


def _find_latest_metadata_json(root: Path = Path("models")) -> Path:
    candidates = [p for p in root.rglob("*.json") if p.is_file()]
    if not candidates:
        raise SystemExit(f"No training metadata JSON files found under {root}.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="azul", description="Azul CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    play_parser = subparsers.add_parser("play", help="Play Azul games")
    train_parser = subparsers.add_parser("train", help="Train a DQN model")
    visualize_parser = subparsers.add_parser("visualize", help="Visualize training results")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
