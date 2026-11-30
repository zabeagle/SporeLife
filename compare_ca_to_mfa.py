#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 18:15:29 2026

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

random_seed = None
rng = np.random.default_rng(random_seed)

active_color = "#EA8A24"
dormant_color = "#3478C5"
dead_color = "#85858E"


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
# 4. ORIGINAL SPORELIFE TRANSITION RULES
# ============================================================

def next_generation(grid, alpha):

    neighbors = count_neighbors(grid)

    new_grid = np.zeros_like(grid)

    dead = (grid == 0)
    active = (grid == 1)
    dormant = (grid == 2)

    favorable = (neighbors == 2) | (neighbors == 3)

    # Dormant survival check
    alpha_survives = rng.random(grid.shape) < alpha

    surviving_dormant = dormant & alpha_survives

    # Dead -> Active
    new_grid[dead & (neighbors == 3)] = 1

    # Active -> Active
    new_grid[active & favorable] = 1

    # Active -> Dormant
    new_grid[active & (neighbors == 1)] = 2

    # Dormant -> Active
    new_grid[surviving_dormant & favorable] = 1

    # Dormant -> Dormant
    new_grid[surviving_dormant & ~favorable] = 2

    # All remaining cells are dead

    return new_grid


# ============================================================
# 5. RUN ORIGINAL CELLULAR AUTOMATON
# ============================================================

def simulate_ca(grid, alpha, generations):

    grid = grid.copy()

    active_density = np.zeros(generations + 1)
    dormant_density = np.zeros(generations + 1)
    dead_density = np.zeros(generations + 1)

    for t in range(generations + 1):

        active_density[t] = np.mean(grid == 1)
        dormant_density[t] = np.mean(grid == 2)
        dead_density[t] = np.mean(grid == 0)

        if t < generations:
            grid = next_generation(grid, alpha)

    return active_density, dormant_density, dead_density


# ============================================================
# 6. RUN MEAN-FIELD APPROXIMATION
# ============================================================

def simulate_mean_field(a0, s0, alpha, generations):

    active_density = np.zeros(generations + 1)
    dormant_density = np.zeros(generations + 1)
    dead_density = np.zeros(generations + 1)

    # Initial conditions
    active_density[0] = a0
    dormant_density[0] = s0
    dead_density[0] = 1 - a0 - s0

    for t in range(generations):

        a = active_density[t]
        s = dormant_density[t]
        d = dead_density[t]

        # Binomial probabilities
        P1 = 8 * a * (1-a)**7
        P2 = 28 * a**2 * (1-a)**6
        P3 = 56 * a**3 * (1-a)**5

        # Active population recurrence relation
        a_next = (a + alpha*s)*(P2 + P3) + d*P3

        # Dormant population recurrence relation
        s_next = a*P1 + alpha*s*(1 - P2 - P3)

        # Dead population recurrence relation
        d_next = 1 - a_next - s_next

        # Store next generation
        active_density[t+1] = a_next
        dormant_density[t+1] = s_next
        dead_density[t+1] = d_next

    return active_density, dormant_density, dead_density


# ============================================================
# 7. RUN BOTH MODELS
# ============================================================

grid = generate_grid(L, active_prob, dormant_prob)

# Original cellular automaton
ca_active, ca_dormant, ca_dead = simulate_ca(
    grid, alpha, generations
)

# Mean-field approximation
# Use actual initial densities from the cellular automaton

mf_active, mf_dormant, mf_dead = simulate_mean_field(
    ca_active[0],
    ca_dormant[0],
    alpha,
    generations
)

time = np.arange(generations + 1)


# ============================================================
# 8. PLOT COMPARISONS
# ============================================================

plt.figure(figsize=(11, 6))

plt.plot(time, ca_active, color=active_color,
         label="Active (Simulation)", linewidth=2)

plt.plot(time, mf_active, color=active_color,
         label="Active (Mean Field)", linestyle="--", linewidth=2)

plt.plot(time, ca_dormant, color=dormant_color,
         label="Dormant (Simulation)", linewidth=2)

plt.plot(time, mf_dormant, color=dormant_color,
         label="Dormant (Mean Field)", linestyle="--", linewidth=2)

plt.plot(time, ca_dead, color=dead_color,
         label="Dead (Simulation)", linewidth=2)

plt.plot(time, mf_dead, color=dead_color,
         label="Dead (Mean Field)", linestyle="--", linewidth=2)

plt.xlabel("Generation")
plt.ylabel("Population Density")

plt.title(
    f"Cellular Automaton vs. Mean-Field Approximation\n"
    f"L = {L}, $\\alpha$ = {alpha}"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


# ============================================================
# 9. COMPARE LONG-TERM POPULATION DENSITIES
# ============================================================

# Average over the final 200 generations

window = 200

print("\nLONG-TERM POPULATION DENSITIES")
print("-" * 55)

print(f"{'Population':<15}{'Simulation':<20}{'Mean Field':<20}")

print("-" * 55)

print(f"{'Active':<15}"
      f"{np.mean(ca_active[-window:]):<20.6f}"
      f"{np.mean(mf_active[-window:]):<20.6f}")

print(f"{'Dormant':<15}"
      f"{np.mean(ca_dormant[-window:]):<20.6f}"
      f"{np.mean(mf_dormant[-window:]):<20.6f}")

print(f"{'Dead':<15}"
      f"{np.mean(ca_dead[-window:]):<20.6f}"
      f"{np.mean(mf_dead[-window:]):<20.6f}")

plt.show()