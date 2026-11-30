
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. USER INPUTS
# ============================================================

# Initial grid probabilities
active_prob = 0.5
dormant_prob = 0.0
# Remaining probability is assigned to dead cells

# Grid sizes to compare
grid_sizes = [20, 30, 300]

# Alpha values to investigate
alphas = np.linspace(0, 1, 41)

# Simulation parameters
total_generations = 1500
burn_in = 1000
trials = 5

# Random seed (None gives different results each run)
random_seed = None


# ============================================================
# 2. VALIDATE INPUTS
# ============================================================

if not 0 <= active_prob <= 1:
    raise ValueError("active_prob must be between 0 and 1")

if not 0 <= dormant_prob <= 1:
    raise ValueError("dormant_prob must be between 0 and 1")

if active_prob + dormant_prob > 1:
    raise ValueError("active_prob + dormant_prob cannot exceed 1")

if total_generations <= burn_in:
    raise ValueError("total_generations must be greater than burn_in")

if trials < 1:
    raise ValueError("trials must be at least 1")

if any(size < 1 for size in grid_sizes):
    raise ValueError("Grid sizes must be positive")


# Set random seed if specified
if random_seed is not None:
    np.random.seed(random_seed)


# ============================================================
# 3. GENERATE INITIAL GRID
# ============================================================

def generate_grid(rows, cols, active_prob, dormant_prob):

    rand = np.random.random((rows, cols))

    grid = np.zeros((rows, cols), dtype=int)

    grid[rand < active_prob] = 1

    grid[
        (rand >= active_prob) &
        (rand < active_prob + dormant_prob)
    ] = 2

    return grid


# ============================================================
# 4. COUNT ACTIVE NEIGHBORS
# ============================================================

def count_neighbors(grid):

    active_grid = (grid == 1).astype(int)

    neighbors = np.zeros(grid.shape, dtype=int)

    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:

            if di == 0 and dj == 0:
                continue

            neighbors += np.roll(
                np.roll(active_grid, di, axis=0),
                dj,
                axis=1
            )

    return neighbors


# ============================================================
# 5. GENERATE NEXT GENERATION
# ============================================================

def next_generation(grid, alpha):

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    neighbors = count_neighbors(grid)

    next_grid = np.zeros(grid.shape, dtype=int)

    active = (grid == 1)
    dormant = (grid == 2)
    dead = (grid == 0)

    # Dormant-cell survival
    random_values = np.random.random(grid.shape)

    alpha_survives = dormant & (random_values < alpha)

    # Surviving dormant cells remain dormant by default
    next_grid[alpha_survives] = 2

    # Active cells with 1 neighbor become dormant
    next_grid[active & (neighbors == 1)] = 2

    # Active cells with 2 or 3 neighbors remain active
    next_grid[active & ((neighbors == 2) | (neighbors == 3))] = 1

    # Active cells with 0 or 4+ neighbors die
    # Already assigned 0

    # Surviving dormant cells with 2 or 3 neighbors reactivate
    next_grid[
        alpha_survives &
        ((neighbors == 2) | (neighbors == 3))
    ] = 1

    # Dead cells with exactly 3 neighbors become active
    next_grid[dead & (neighbors == 3)] = 1

    return next_grid


# ============================================================
# 6. MEASURE STEADY-STATE ACTIVE DENSITY
# ============================================================

def measure_density(
    alpha,
    size,
    active_prob,
    dormant_prob,
    generations,
    burn_in,
    trials
):

    trial_densities = []

    for trial in range(trials):

        # Generate a new initial grid
        grid = generate_grid(
            size,
            size,
            active_prob,
            dormant_prob
        )

        densities = []

        for generation in range(generations):

            grid = next_generation(grid, alpha)

            # Discard transient generations
            if generation >= burn_in:

                density = np.sum(grid == 1) / size**2

                densities.append(density)

        # Average density over measurement period
        trial_densities.append(np.mean(densities))

    # Average across independent trials
    mean_density = np.mean(trial_densities)

    # Standard error across independent trials
    if trials > 1:
        std_error = (
            np.std(trial_densities, ddof=1) /
            np.sqrt(trials)
        )
    else:
        std_error = 0

    return mean_density, std_error


# ============================================================
# 7. RUN SIMULATIONS
# ============================================================

results = {}

for size in grid_sizes:

    mean_densities = []
    errors = []

    print(f"\nRunning simulations for grid size {size}...")

    for alpha_value in alphas:

        mean_density, error = measure_density(
            alpha=alpha_value,
            size=size,
            active_prob=active_prob,
            dormant_prob=dormant_prob,
            generations=total_generations,
            burn_in=burn_in,
            trials=trials
        )

        mean_densities.append(mean_density)
        errors.append(error)

        print(
            f"alpha = {alpha_value:.3f}, "
            f"density = {mean_density:.5f}, "
            f"error = {error:.5f}"
        )

    results[size] = (mean_densities, errors)


# ============================================================
# 8. PLOT STEADY-STATE ACTIVE DENSITY VS. ALPHA
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6))

for size in grid_sizes:

    mean_densities, errors = results[size]

    ax.errorbar(
        alphas,
        mean_densities,
        yerr=errors,
        fmt="o-",
        markersize=3,
        capsize=2,
        label=fr"$\ell = {size}$"
    )

ax.set_xlabel(r"$\alpha$", fontsize=14)
ax.set_ylabel(r"$\rho_A$", fontsize=14)

ax.set_title("Steady-State Active Density vs. Alpha")

ax.set_xlim(0, 1)
ax.set_ylim(bottom=0)

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()
