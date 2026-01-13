import matplotlib.pyplot as plt
import numpy as np

# Data from the table
cores = np.array([1, 2, 3, 4, 5, 8, 10])
play_time = np.array([127.1, 63.0, 50.1, 38.6, 30.5, 29.1, 19.1])

# Calculate actual speedup
speedup = play_time[0] / play_time

# Calculate theoretical maximum speedup (linear scaling)
theoretical_speedup = cores

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(cores, speedup, 'o-', linewidth=2, markersize=8, label='Actual Speedup')
plt.plot(cores, theoretical_speedup, '--', linewidth=2, alpha=0.7, label='Theoretical Maximum (Linear)')

plt.xlabel('Number of Cores', fontsize=12)
plt.ylabel('Speedup', fontsize=12)
plt.title('Parallelization Speedup vs Number of Cores', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)
plt.tight_layout()

# Add some statistics as text
efficiency_10 = (speedup[-1] / cores[-1]) * 100
plt.text(0.02,
         0.98,
         f'Efficiency at 10 cores: {efficiency_10:.1f}%',
         transform=plt.gca().transAxes,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.savefig('speedup_visualization.png', dpi=300)
plt.show()
