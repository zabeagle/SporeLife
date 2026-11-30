#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 19:05:23 2026

@author: zackbeagle
"""

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. USER INPUTS
# ============================================================

L = 100
alpha = 0.7

active_prob = 0.375
dormant_prob = 0.0

generations = 1000
trials = 5
burn_in = 500

random_seed = 42
rng = np.random.default_rng(random_seed)

active_color = "#EA8A24"
dormant_color = "#3478C5"
dead_color = "#85858E"

colors = [active_color, dormant_color, dead_color]

labels = [
    "Active to Active",
    "Dormant to Active",
    "Dead to Active"
]


# ============================================================
# 2. GENERATE INITIAL GRID
# ============================================================

def generate_grid(L, active_prob, dormant_prob):

    rand = rng.random((L, L))

    grid = np.zeros((L, L), dtype=int)

    grid[rand < active_prob] = 1

    grid[(rand >= active_prob) &
         (rand < active_prob + dormant_prob)] = 2

    return grid


# ============================================================
# 3. COUNT ACTIVE NEIGHBORS
# ============================================================

def count_neighbors(grid):

    active = (grid == 1).astype(int)

    neighbors = np.zeros_like(grid)

    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:

            if i == 0 and j == 0:
                continue

            neighbors += np.roll(
                np.roll(active, i, axis=0), j, axis=1
            )

    return neighbors


# ============================================================
# 4. ORIGINAL SPORELIFE RULES
# ============================================================

def next_generation(grid, neighbors, alpha):

    new_grid = np.zeros_like(grid)

    active = (grid == 1)
    dormant = (grid == 2)
    dead = (grid == 0)

    favorable = (neighbors == 2) | (neighbors == 3)

    alpha_survives = rng.random(grid.shape) < alpha

    surviving_dormant = dormant & alpha_survives

    # Active -> Active
    new_grid[active & favorable] = 1

    # Active -> Dormant
    new_grid[active & (neighbors == 1)] = 2

    # Dormant -> Active
    new_grid[surviving_dormant & favorable] = 1

    # Dormant -> Dormant
    new_grid[surviving_dormant & ~favorable] = 2

    # Dead -> Active
    new_grid[dead & (neighbors == 3)] = 1

    return new_grid


# ============================================================
# 5. MEAN-FIELD TRANSITION CONTRIBUTIONS
# ============================================================

def mean_field_contributions(grid, alpha):

    a = np.mean(grid == 1)
    s = np.mean(grid == 2)
    d = np.mean(grid == 0)

    # Binomial probabilities
    P2 = 28 * a**2 * (1-a)**6
    P3 = 56 * a**3 * (1-a)**5

    # Active cells remaining active
    survival = a * (P2 + P3)

    # Dormant cells becoming active
    resuscitation = alpha * s * (P2 + P3)

    # Dead cells becoming active
    reproduction = d * P3

    return np.array([
        survival,
        resuscitation,
        reproduction
    ])


# ============================================================
# 6. ACTUAL EXPECTED TRANSITION CONTRIBUTIONS
# ============================================================

def actual_contributions(grid, neighbors, alpha):

    active = (grid == 1)
    dormant = (grid == 2)
    dead = (grid == 0)

    favorable = (neighbors == 2) | (neighbors == 3)

    # Fraction of grid occupied by active cells
    # with 2 or 3 active neighbors
    survival = np.mean(active & favorable)

    # Expected fraction of grid occupied by dormant
    # cells that survive and become active
    resuscitation = alpha * np.mean(dormant & favorable)

    # Fraction of grid occupied by dead cells
    # with exactly 3 active neighbors
    reproduction = np.mean(dead & (neighbors == 3))

    return np.array([
        survival,
        resuscitation,
        reproduction
    ])


# ============================================================
# 7. RUN SIMULATIONS
# ============================================================

mf_results = np.zeros((trials, generations, 3))
ca_results = np.zeros((trials, generations, 3))

for trial in range(trials):

    print(f"Running trial {trial + 1} of {trials}")

    grid = generate_grid(L, active_prob, dormant_prob)

    for t in range(generations):

        neighbors = count_neighbors(grid)

        # Mean-field predictions
        mf_results[trial, t] = mean_field_contributions(
            grid, alpha
        )

        # Actual expected contributions
        ca_results[trial, t] = actual_contributions(
            grid, neighbors, alpha
        )

        # Advance the cellular automaton
        grid = next_generation(grid, neighbors, alpha)


# ============================================================
# 8. AVERAGE RESULTS ACROSS TRIALS
# ============================================================

mf_average = np.mean(mf_results, axis=0)
ca_average = np.mean(ca_results, axis=0)

# Positive error = mean-field overestimation
# Negative error = mean-field underestimation

errors = mf_results - ca_results

average_errors = np.mean(errors, axis=0)

total_error = np.sum(average_errors, axis=1)

time = np.arange(generations)


# ============================================================
# 9. PLOT INDIVIDUAL TRANSITION CONTRIBUTIONS
# ============================================================

fig, axes = plt.subplots(
    3, 1, figsize=(11, 9), sharex=True
)

for i in range(3):

    axes[i].plot(
        time,
        ca_average[:, i],
        color=colors[i],
        linewidth=2,
        label="Cellular Automaton"
    )

    axes[i].plot(
        time,
        mf_average[:, i],
        color=colors[i],
        linestyle="--",
        linewidth=2,
        label="Mean Field"
    )

    axes[i].set_title(labels[i])
    axes[i].set_ylabel("Population Density")
    axes[i].legend()
    axes[i].grid(alpha=0.3)

axes[2].set_xlabel("Generation")

fig.suptitle(
    "Comparison of Active Population Contributions",
    fontsize=15
)

plt.tight_layout()


# ============================================================
# 10. PLOT TRANSITION ERRORS OVER TIME
# ============================================================

plt.figure(figsize=(11, 6))

for i in range(3):

    plt.plot(
        time,
        average_errors[:, i],
        color=colors[i],
        linewidth=2,
        label=labels[i]
    )

plt.plot(
    time,
    total_error,
    color="black",
    linestyle="--",
    linewidth=2,
    label="Total Error"
)

plt.axhline(0, color="black", linewidth=1)

plt.xlabel("Generation")
plt.ylabel("Mean Field - Cellular Automaton")

plt.title("Sources of Mean-Field Prediction Error")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


# ============================================================
# 11. CALCULATE LONG-TERM AVERAGE ERRORS
# ============================================================

long_term_mf = np.mean(
    mf_results[:, burn_in:, :],
    axis=(0, 1)
)

long_term_ca = np.mean(
    ca_results[:, burn_in:, :],
    axis=(0, 1)
)

long_term_errors = long_term_mf - long_term_ca

# Average absolute one-step error for each transition
mean_absolute_errors = np.mean(
    np.abs(errors[:, burn_in:, :]),
    axis=(0, 1)
)


# ============================================================
# 12. BAR GRAPH OF AVERAGE TRANSITION ERRORS
# ============================================================

plt.figure(figsize=(9, 6))

bars = plt.bar(
    labels,
    long_term_errors,
    color=colors,
    edgecolor="black"
)

plt.axhline(0, color="black", linewidth=1)

plt.bar_label(bars, fmt="%.5f", padding=4)

plt.ylabel("Mean Field - Cellular Automaton")

plt.title(
    f"Average Transition Errors\n"
    f"Generations {burn_in}–{generations - 1}, "
    f"$\\alpha$ = {alpha}"
)

plt.grid(axis="y", alpha=0.3)
plt.margins(y=0.2)
plt.tight_layout()


# ============================================================
# 13. PRINT RESULTS
# ============================================================

print("\nLONG-TERM TRANSITION CONTRIBUTIONS")
print("-" * 85)

print(
    f"{'Transition':<25}"
    f"{'Mean Field':>15}"
    f"{'Actual':>15}"
    f"{'Error':>15}"
)

print("-" * 85)

for i in range(3):

    print(
        f"{labels[i]:<25}"
        f"{long_term_mf[i]:>15.6f}"
        f"{long_term_ca[i]:>15.6f}"
        f"{long_term_errors[i]:>15.6f}"
    )

print("-" * 85)

print(
    f"{'Total':<25}"
    f"{np.sum(long_term_mf):>15.6f}"
    f"{np.sum(long_term_ca):>15.6f}"
    f"{np.sum(long_term_errors):>15.6f}"
)

print("\nRANKING BY MEAN ABSOLUTE ERROR")

ranking = np.argsort(mean_absolute_errors)[::-1]

for rank, i in enumerate(ranking):

    print(
        f"{rank + 1}. {labels[i]}: "
        f"{mean_absolute_errors[i]:.6f}"
    )

largest_bias = np.argmax(np.abs(long_term_errors))

print("\nLargest absolute average signed error:")
print(labels[largest_bias])

largest_positive = np.argmax(long_term_errors)

if long_term_errors[largest_positive] > 0:

    print("\nLargest contributor to overestimation:")
    print(labels[largest_positive])

else:

    print("\nNo transition is overestimated on average.")

plt.show()