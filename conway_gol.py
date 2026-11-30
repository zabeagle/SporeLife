
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def generate_grid(rows, cols, active_prob):
    """Generate an initial grid with randomly distributed live cells."""
    rand = np.random.random((rows, cols))
    grid = np.zeros((rows, cols), dtype=int)

    grid[rand < active_prob] = 1

    return grid


l = int(input("Enter grid size: "))
active_prob = float(input("Enter probability for a cell to begin alive: "))
generations = int(input("Enter the number of generations to run: "))

grid = generate_grid(l, l, active_prob)


def count_neighbors(grid):
    """Count the number of live neighbors surrounding each cell."""
    neighbors = np.zeros(grid.shape, dtype=int)

    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:
            if di == 0 and dj == 0:
                continue

            neighbors += np.roll(
                np.roll(grid, di, axis=0),
                dj,
                axis=1
            )

    return neighbors


def next_generation(grid):
    """Apply the original Conway's Game of Life rules."""

    neighbors = count_neighbors(grid)

    next_grid = np.zeros(grid.shape, dtype=int)

    # Currently alive cells
    alive = (grid == 1)

    # Currently dead cells
    dead = (grid == 0)

    # Survival: live cells with 2 or 3 neighbors survive
    next_grid[
        alive & ((neighbors == 2) | (neighbors == 3))
    ] = 1

    # Reproduction: dead cells with exactly 3 neighbors become alive
    next_grid[
        dead & (neighbors == 3)
    ] = 1

    return next_grid


# Population tracking
active = []
dead = []

# Include generation 0
active.append(np.sum(grid == 1))
dead.append(np.sum(grid == 0))

for i in range(generations):
    grid = next_generation(grid)

    active.append(np.sum(grid == 1))
    dead.append(np.sum(grid == 0))


# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

fig.suptitle(
    rf"Conway's Game of Life | $L = {l}$ | "
    rf"$p_A = {active_prob:.2f}$",
    fontsize=16,
    fontweight="bold"
)

# Colormap of final generation
cmap = ListedColormap(["white", "darkorange"])

ax1.imshow(grid, cmap=cmap, interpolation="nearest")
ax1.set_title(f"Generation {generations}")

# Add gridlines between individual cells
ax1.set_xticks(np.arange(-0.5, l, 1), minor=True)
ax1.set_yticks(np.arange(-0.5, l, 1), minor=True)
ax1.grid(which="minor", color="gray", linestyle="-", linewidth=0.3)
ax1.tick_params(which="minor", bottom=False, left=False)
ax1.set_xticks([])
ax1.set_yticks([])

# Evolution graph
ax2.plot(active, color="darkorange", label="Alive")
ax2.plot(dead, color="black", label="Dead")

ax2.set_title("Population Evolution")
ax2.set_xlabel("Generation")
ax2.set_ylabel("Number of Cells")
ax2.legend()

plt.tight_layout()
plt.show()
