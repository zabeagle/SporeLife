#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 25 23:00:53 2026

@author: zackbeagle
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap

def generate_grid(rows, cols, active_prob, dormant_prob):

    rand = np.random.random((rows,cols))

    grid = np.zeros((rows,cols), dtype=int)
    grid[rand < active_prob] = 1
    grid[(rand >= active_prob) & (rand < active_prob + dormant_prob)] = 2
    
    return grid

grid = generate_grid(100,100,0.5,0.5)
print("Initial generation\n", grid)

def count_neighbors(grid):
    active_grid = (grid == 1).astype(int)
    neighbors = np.zeros(grid.shape, dtype=int)
    
    for di in [-1,0,1]:
        for dj in [-1,0,1]:
            if di == 0 and dj == 0:
                continue
        
            neighbors += np.roll(np.roll(active_grid, di, axis=0), dj, axis=1)

    return neighbors

neighbors = count_neighbors(grid)
print ("Neighbors\n", neighbors)

def next_generation(grid, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    # Count active neighbors
    neighbors = count_neighbors(grid)

    # 0 = dead, 1 = active, 2 = dormant
    next_grid = np.zeros(grid.shape, dtype=int)

    active = (grid == 1)
    dormant = (grid == 2)
    dead = (grid == 0)

    # 1. Apply alpha survival check to dormant spores
    random_values = np.random.random(grid.shape)
    alpha_survives = dormant & (random_values < alpha)

    # Surviving spores remain dormant by default
    next_grid[alpha_survives] = 2

    # 2. Active-cell rules

    # Active with 1 neighbor becomes dormant
    next_grid[active & (neighbors == 1)] = 2

    # Active with 2-3 neighbors remains active
    next_grid[active & ((neighbors == 2) | (neighbors == 3))] = 1

    # Active with 0 or >= 4 neighbors dies
    # Already 0 in next_grid

    # 3. Surviving dormant spores with 2-3 neighbors resuscitate and become active
    next_grid[
        alpha_survives &
        ((neighbors == 2) | (neighbors == 3))
    ] = 1

    # 4. Dead cells with 3 neighbors become active
    next_grid[dead & (neighbors == 3)] = 1

    return next_grid

active = []
dead = []
dormant = []
generations=1000

for i in range(generations):
    grid = next_generation(grid, alpha=0.7)
    active.append(np.sum(grid==1))
    dead.append(np.sum(grid==0))
    dormant.append(np.sum(grid==2))

plt.figure()
cmap = ListedColormap(["black","red","lightblue"])
plt.imshow(grid, cmap=cmap, interpolation="nearest")
legend_elements = [
    Patch(facecolor="black", label="Dead"),
    Patch(facecolor="red", label="Active"),
    Patch(facecolor="lightblue", label="Dormant")
]

plt.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(1.02,1))
plt.title("Generation 1000")
plt.show()


fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(range(generations), dead, label="Dead")
ax.plot(range(generations), active, label="Active")
ax.plot(range(generations), dormant, label="Dormant")

ax.set_xlabel("Generation")
ax.set_ylabel("Number of Cells")
ax.set_title("Cell Populations Over Time")

ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
fig.subplots_adjust(right=0.78)

plt.show()

    
    