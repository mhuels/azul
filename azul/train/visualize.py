"""
Visualization tools for training history from DQN models.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def visualize_training_run(json_path: Path, window_size: int = 10) -> None:
    """
    Create an interactive plot of training metrics from a JSON training history file.
    """
    # Load the training history
    with open(json_path, 'r') as f:
        data = json.load(f)

    training_history = data.get('training_history', {})

    # Extract metrics
    avg_scores = training_history.get('avg_scores', [])
    avg_winrates = training_history.get('avg_winrates', [])
    avg_sum_of_rewards = training_history.get('avg_sum_of_rewards', [])
    avg_q_chosen = training_history.get('avg_q_chosen', [])

    # Handle final_loss_per_round - if missing, extract from losses array
    final_loss_per_round = training_history.get('final_loss_per_round', [])
    num_rounds = data.get("execution_details", {}).get("completed_rounds")
    if num_rounds is None:
        num_rounds = max(len(avg_scores), len(final_loss_per_round), len(avg_winrates))
    avg_scores = avg_scores[:num_rounds]
    avg_winrates = avg_winrates[:num_rounds]
    final_loss_per_round = final_loss_per_round[:num_rounds]
    avg_sum_of_rewards = avg_sum_of_rewards[:num_rounds]
    avg_q_chosen = avg_q_chosen[:num_rounds]

    # Get the number of training rounds
    training_rounds = np.arange(1, num_rounds + 1)

    # Create a figure with subplots in a grid
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(f'Training History: {Path(json_path).stem}', fontsize=14, fontweight='bold')

    # Plot 1: Average Score per Round
    ax1 = axes[0, 0]
    if len(avg_scores) > 0:
        # Plot raw noisy data with transparency
        ax1.plot(training_rounds[:len(avg_scores)],
                 avg_scores,
                 marker='o',
                 linewidth=1,
                 markersize=3,
                 color='#2E86AB',
                 alpha=0.3,
                 label='Raw')
        # Plot smoothed data as thick line
        smoothed_scores = sliding_window_average(avg_scores, window_size)
        ax1.plot(training_rounds[:len(avg_scores)],
                 smoothed_scores,
                 linewidth=3,
                 color='#2E86AB',
                 label=f'Smoothed (window={window_size})')
        ax1.legend(loc='best', fontsize=8)
    ax1.set_xlabel('Training Round')
    ax1.set_ylabel('Average Score')
    ax1.set_title('Average Score per Round')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Final Loss per Round
    ax2 = axes[0, 1]
    if len(final_loss_per_round) > 0:
        # Plot raw noisy data with transparency
        ax2.plot(training_rounds[:len(final_loss_per_round)],
                 final_loss_per_round,
                 marker='s',
                 linewidth=1,
                 markersize=3,
                 color='#A23B72',
                 alpha=0.3,
                 label='Raw')
        # Plot smoothed data as thick line
        smoothed_loss = sliding_window_average(final_loss_per_round, window_size)
        ax2.plot(training_rounds[:len(final_loss_per_round)],
                 smoothed_loss,
                 linewidth=3,
                 color='#A23B72',
                 label=f'Smoothed (window={window_size})')
        ax2.legend(loc='best', fontsize=8)
    ax2.set_xlabel('Training Round')
    ax2.set_ylabel('Final Loss')
    ax2.set_title('Final Loss per Round')
    ax2.grid(True, alpha=0.3)

    # Plot 3: Average Q-value per Round
    ax3 = axes[0, 2]
    if len(avg_q_chosen) > 0:
        # Plot raw noisy data with transparency
        ax3.plot(training_rounds[:len(avg_q_chosen)],
                 avg_q_chosen,
                 marker='*',
                 linewidth=1,
                 markersize=3,
                 color='#C1121F',
                 alpha=0.3,
                 label='Raw')
        # Plot smoothed data as thick line
        smoothed_q_chosen = sliding_window_average(avg_q_chosen, window_size)
        ax3.plot(training_rounds[:len(avg_q_chosen)],
                 smoothed_q_chosen,
                 linewidth=3,
                 color='#C1121F',
                 label=f'Smoothed (window={window_size})')
        ax3.legend(loc='best', fontsize=8)
    ax3.set_xlabel('Training Round')
    ax3.set_ylabel('Average Q-value')
    ax3.set_title('Average Q-value (Predicted Return) per Round')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Average Win Rate per Round
    ax4 = axes[1, 0]
    if len(avg_winrates) > 0:
        # Plot raw noisy data with transparency
        ax4.plot(training_rounds[:len(avg_winrates)],
                 avg_winrates,
                 marker='^',
                 linewidth=1,
                 markersize=3,
                 color='#F18F01',
                 alpha=0.3,
                 label='Raw')
        # Plot smoothed data as thick line
        smoothed_winrates = sliding_window_average(avg_winrates, window_size)
        ax4.plot(training_rounds[:len(avg_winrates)],
                 smoothed_winrates,
                 linewidth=3,
                 color='#F18F01',
                 label=f'Smoothed (window={window_size})')
        ax4.legend(loc='best', fontsize=8)
    ax4.set_xlabel('Training Round')
    ax4.set_ylabel('Average Win Rate')
    ax4.set_title('Average Win Rate per Round')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([-0.05, 1.05])

    # Plot 5: Average Sum of Rewards (Return) per Round
    ax5 = axes[1, 1]
    if len(avg_sum_of_rewards) > 0:
        # Plot raw noisy data with transparency
        ax5.plot(training_rounds[:len(avg_sum_of_rewards)],
                 avg_sum_of_rewards,
                 marker='d',
                 linewidth=1,
                 markersize=3,
                 color='#6A994E',
                 alpha=0.3,
                 label='Raw')
        # Plot smoothed data as thick line
        smoothed_sum_of_rewards = sliding_window_average(avg_sum_of_rewards, window_size)
        ax5.plot(training_rounds[:len(avg_sum_of_rewards)],
                 smoothed_sum_of_rewards,
                 linewidth=3,
                 color='#6A994E',
                 label=f'Smoothed (window={window_size})')
        ax5.legend(loc='best', fontsize=8)
    ax5.set_xlabel('Training Round')
    ax5.set_ylabel('Average Sum of Rewards')
    ax5.set_title('Average Sum of Rewards (Return) per Round')
    ax5.grid(True, alpha=0.3)

    # Plot 6: Summary statistics
    ax6 = axes[1, 2]
    ax6.axis('off')

    # Display key training parameters and final metrics
    training_params = data.get('training_parameters', {})
    execution_details = data.get('execution_details', {})
    summary_text = (f"Training Summary\n"
                    f"{'='*30}\n"
                    f"Total Rounds: {num_rounds}\n"
                    f"Total Time [s]: {execution_details.get('time_spent', {}).get('total', np.nan):.2f}\n"
                    f"\n"
                    f"Final Metrics:\n"
                    f"  Validation Loss: {training_history.get('validation_loss', 0):.4f}\n"
                    f"  Validation Avg Score: {training_history.get('validation_avg_score', 0):.2f}\n"
                    f"  Validation Win Rate: {training_history.get('validation_avg_winrate', 0):.2f}\n"
                    f"  Validation Sum of Rewards: {training_history.get('validation_avg_sum_of_rewards', 0):.3f}\n"
                    f"  Validation Avg Q-value: {training_history.get('validation_avg_q_chosen', 0):.3f}\n"
                    f"\n"
                    f"Training Parameters:\n"
                    f"  Batch Size: {training_params.get('batch_size', 'N/A')}\n"
                    f"  Learning Rate: {training_params.get('learning_rate', 'N/A'):.1e}\n"
                    f"  Buffer Size: {training_params.get('buffer_size', 'N/A')}\n"
                    f"  Games/Round: {training_params.get('num_games_per_round', 'N/A')}\n")

    ax6.text(0.1,
             0.9,
             summary_text,
             transform=ax6.transAxes,
             fontsize=10,
             verticalalignment='top',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    plt.show()


def sliding_window_average(data, window_size: int):
    """
    Compute sliding window average of data.
    
    Args:
        data: List or array of values
        window_size: Size of the sliding window
        
    Returns:
        Array of smoothed values with same length as input
    """
    if len(data) == 0:
        return np.array([])

    data_array = np.array(data)
    smoothed = np.zeros_like(data_array, dtype=float)

    for i in range(len(data_array)):
        start_idx = max(0, i - window_size + 1)
        smoothed[i] = np.mean(data_array[start_idx:i + 1])

    return smoothed


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return _run_from_args(args)


def build_parser(subparsers=None) -> argparse.ArgumentParser:
    parser_kwargs = {
        "description": "Visualize training history from a DQN model JSON file.",
        "formatter_class": argparse.RawDescriptionHelpFormatter,
    }
    if subparsers is None:
        parser = argparse.ArgumentParser(
            **parser_kwargs, epilog="Example:\n  python -m visualize models/DQN_128x128_nrounds=5_20260112-183112.json")
    else:
        parser = subparsers.add_parser(
            "visualize",
            help="Visualize training results",
            **parser_kwargs,
            epilog="Example:\n  azul visualize models/DQN_128x128_nrounds=5_20260112-183112.json")
        parser.set_defaults(func=_run_from_args)

    _add_arguments(parser)
    return parser


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('json_file',
                        type=Path,
                        nargs='?',
                        default=None,
                        help='Path to the JSON file containing training history (defaults to latest under models/)')
    parser.add_argument('--window-size',
                        type=int,
                        default=10,
                        help='Size of sliding window for smoothing (default: 10)')


def _run_from_args(args) -> int:
    try:
        json_path = resolve_json_path(args.json_file)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    visualize_training_run(json_path, window_size=args.window_size)
    return 0


def resolve_json_path(json_file: Path | None, root: Path = Path("models")) -> Path:
    if json_file is None:
        return _find_latest_metadata_json(root)
    if not json_file.exists():
        raise FileNotFoundError(f"File '{json_file}' not found.")
    return json_file


def _find_latest_metadata_json(root: Path = Path("models")) -> Path:
    candidates = [p for p in root.glob("*.json") if p.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No training metadata JSON files found under {root}.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
