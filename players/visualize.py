"""
Visualization tools for training history from DQN models.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def visualize_training_run(json_path: Path) -> None:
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

    # Handle final_loss_per_round - if missing, extract from losses array
    final_loss_per_round = training_history.get('final_loss_per_round', [])
    if not final_loss_per_round and 'losses' in training_history:
        # Extract the last loss value from each training round
        losses = training_history['losses']
        final_loss_per_round = [round_losses[-1] if round_losses else 0 for round_losses in losses]

    # Get the number of training rounds
    num_rounds = max(len(avg_scores), len(final_loss_per_round), len(avg_winrates))
    training_rounds = np.arange(1, num_rounds + 1)

    # Create a figure with subplots in a grid
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f'Training History: {Path(json_path).stem}', fontsize=14, fontweight='bold')

    # Plot 1: Average Score per Round
    ax1 = axes[0, 0]
    ax1.plot(training_rounds, avg_scores, marker='o', linewidth=2, markersize=6, color='#2E86AB')
    ax1.set_xlabel('Training Round')
    ax1.set_ylabel('Average Score')
    ax1.set_title('Average Score per Round')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Final Loss per Round
    ax2 = axes[0, 1]
    ax2.plot(training_rounds, final_loss_per_round, marker='s', linewidth=2, markersize=6, color='#A23B72')
    ax2.set_xlabel('Training Round')
    ax2.set_ylabel('Final Loss')
    ax2.set_title('Final Loss per Round')
    ax2.grid(True, alpha=0.3)

    # Plot 3: Average Win Rate per Round
    ax3 = axes[1, 0]
    ax3.plot(training_rounds, avg_winrates, marker='^', linewidth=2, markersize=6, color='#F18F01')
    ax3.set_xlabel('Training Round')
    ax3.set_ylabel('Average Win Rate')
    ax3.set_title('Average Win Rate per Round')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([-0.05, 1.05])

    # Plot 4: Summary statistics
    ax4 = axes[1, 1]
    ax4.axis('off')

    # Display key training parameters and final metrics
    training_params = data.get('training_parameters', {})
    summary_text = (f"Training Summary\n"
                    f"{'='*30}\n"
                    f"Total Rounds: {num_rounds}\n"
                    f"Total Time [s]: {training_history.get('total_training_time_seconds', np.nan):.2f}\n"
                    f"\n"
                    f"Final Metrics:\n"
                    f"  Validation Loss: {training_history.get('validation_loss', 0):.4f}\n"
                    f"  Validation Avg Score: {training_history.get('validation_avg_score', 0):.2f}\n"
                    f"  Validation Win Rate: {training_history.get('validation_avg_winrate', 0):.2f}\n"
                    f"\n"
                    f"Training Parameters:\n"
                    f"  Batch Size: {training_params.get('batch_size', 'N/A')}\n"
                    f"  Learning Rate: {training_params.get('learning_rate', 'N/A'):.1e}\n"
                    f"  Buffer Size: {training_params.get('buffer_size', 'N/A')}\n"
                    f"  Games/Round: {training_params.get('num_games_per_round', 'N/A')}\n")

    ax4.text(0.1,
             0.9,
             summary_text,
             transform=ax4.transAxes,
             fontsize=10,
             verticalalignment='top',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize training history from a DQN model JSON file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python -m visualize models/DQN_128x128_nrounds=5_20260112-183112.json")

    parser.add_argument('json_file', type=str, help='Path to the JSON file containing training history')

    args = parser.parse_args()

    json_path = Path(args.json_file)

    if not json_path.exists():
        parser.error(f"File '{args.json_file}' not found.")

    visualize_training_run(json_path)
