# NeuroFlyer — Neural Net Playground Design

**Date:** 2026-03-20
**Status:** Approved

## Overview

A vertical-scrolling arcade game where a neural net controls a triangle ship, learning to dodge and destroy tower obstacles via neuroevolution. The screen is split: gameplay on the left, real-time neural net visualization on the right. 100 neural nets play simultaneously each generation, with topology evolving alongside weights.

Lives in the same monorepo as EcoSim, sharing `libs/neuralnet` and `libs/evolve`.

### Goals

- Visualize neural nets thinking in real-time while playing a game
- Watch neuroevolution work: populations improve over generations
- Explore topology evolution (NEAT-lite): nets grow and shrink over time
- Exercise the standalone neuralnet library in a completely different domain

### Non-Goals

- Human playable mode (deferred)
- Power-ups, multiple enemy types (deferred)
- Backpropagation or reinforcement learning
- Sound

---

## Game Mechanics

### World

Vertical scroller. Background scrolls downward at constant speed. The triangle (player) can move freely within screen bounds.

### Towers (Obstacles)

- Circular obstacles that spawn at the top and scroll downward
- Fixed patterns per level, deterministic from a seed (so every net in a generation plays the same layout)
- Destructible: bullets destroy towers on hit (tower flashes, shrinks, disappears)
- Collision with the triangle = death (that net's run is over)

### Triangle (Player)

- Controlled entirely by a neural net (no human input)
- Can move in 4 directions and shoot bullets upward
- Dies on contact with any tower
- Score = distance survived + towers destroyed × bonus multiplier

### Bullets

- Small projectiles fired upward from the triangle
- Travel at fixed speed
- Destroy a tower on contact (one bullet = one tower destroyed)
- Fire rate limited (cooldown between shots)

---

## Neural Net Architecture

### Inputs (15)

- **12 raycast distances**: forward-facing arc (~180 degrees, left to right). Each ray returns distance to first obstacle hit (0.0 = touching, 1.0 = nothing in range). First-hit-only — objects behind the first obstacle are occluded.
- **2 position values**: triangle x, y normalized to 0.0–1.0 within screen bounds
- **1 scroll speed**: current background scroll speed (normalized, for future variable speed)

### Hidden Layers

- Starting topology: 2 layers of 12 neurons, Tanh activation
- Topology evolves: layers and nodes can be added/removed by rare mutations

### Outputs (5, binary: positive = pressed)

- `up` — move up
- `down` — move down
- `left` — move left
- `right` — move right
- `shoot` — fire bullet

---

## Evolution System

### Population

100 neural nets per generation.

### Evaluation

All 100 play the same level simultaneously (deterministic seed). Each plays until death (hits a tower) or reaches the end of the level.

**Fitness** = distance survived (in pixels scrolled) + (towers destroyed × 50)

### Tuning Parameters

- **Level length**: 10,000 pixels of scrolling. Tower density increases gradually.
- **Raycast range**: 300 pixels (roughly 1/3 of the game panel height)
- **Fire cooldown**: 10 ticks between shots
- **Scroll speed**: 2 pixels/tick (constant in v1)

### Selection & Reproduction

- **Tournament selection**: size 5
- **Elitism**: top 3 pass unchanged to next generation
- **Crossover**: uniform crossover, only between parents with the same topology. Topology equality = same number of layers AND same node count per layer. Checked ad-hoc at crossover time (no explicit species list).
- **Weight mutation**: ~10% of weights get Gaussian noise (every offspring)
- If no same-topology partner is found after 5 random tournament picks, the parent reproduces asexually (mutation only, no crossover).

### Topology Mutations (Rare)

- **Add node (~1%)**: pick a random layer, add one neuron (extends that layer's weight matrix)
- **Remove node (~0.5%)**: pick a random hidden layer, remove one neuron (minimum 1 neuron per layer)
- **Add layer (~0.2%)**: insert a new 1-neuron hidden layer at a random position
- **Remove layer (~0.2%)**: remove a random hidden layer (minimum 1 hidden layer remains)

After a topology mutation, the genome is resized to match the new topology. New weights are initialized to small random values (±0.1).

### Implementation Note: Topology Mutation Ownership

Topology mutation lives in `neuroflyer/evolution.h`, NOT in `libs/evolve`. The shared evolve library stays fixed-size (flat float vectors). NeuroFlyer wraps it with its own topology-aware layer that:
1. Stores `NetworkTopology` alongside each genome
2. Handles topology mutations (resize genome, adjust topology)
3. Delegates weight mutation and same-topology crossover to `libs/evolve`
4. Constructs `neuralnet::Network` from topology + genome for evaluation

This keeps `libs/evolve` simple and doesn't break EcoSim.

### Generation Lifecycle

1. Spawn 100 triangles at bottom of screen
2. Run level — towers scroll down, triangles dodge/shoot (level is 10,000 pixels long)
3. As each dies, record its fitness score
4. When all done, display "Gen N | Best: X | Avg: Y" briefly
5. Evolve next generation, restart

---

## Rendering & Visualization

### Screen Layout

Side-by-side split: game panel (~60% left), neural net panel (~40% right).

### Game Panel

- Dark background with subtle vertical scroll lines for motion
- Towers: gray/red circles, flash when hit, shrink and disappear when destroyed
- Triangle: green, points upward
- Bullets: small yellow rectangles traveling upward
- Raycasts: thin lines from focused triangle outward, color-coded (green = clear, red = close to obstacle). Only drawn for focused individual.
- **Swarm view**: all 100 triangles rendered semi-transparent, focused one fully opaque
- **Solo views**: single triangle, fully opaque

### Neural Net Panel

- **Input nodes** (left column): labeled with ray directions and self-state. Node brightness = activation value.
- **Hidden layers** (middle columns): nodes as circles, connections as lines. Node brightness = activation. Line thickness = weight magnitude, color = weight sign (blue positive, red negative, faded near-zero).
- **Output nodes** (right column): labeled UP/DOWN/LEFT/RIGHT/SHOOT. Brightness = activation. Bar showing intensity next to each.
- **Generation stats** at top: "Gen 42 | Alive: 67/100 | Best: 1842 | View: SWARM"

### Views (Tab to cycle)

1. **SWARM** — all 100 triangles, neural net panel shows current best
2. **BEST** — solo view of highest scorer, neural net panel shows its brain
3. **WORST** — solo view of lowest scorer, neural net panel shows its brain

### Controls

| Key | Action |
|-----|--------|
| Tab | Cycle view: SWARM → BEST → WORST → SWARM |
| Space | Pause/resume |
| 1-4 | Sim speed (1×/5×/20×/100× ticks per frame) |
| Escape | Quit |

---

## Project Structure

```
cPlusPlus/
├── libs/
│   ├── neuralnet/          # shared, already exists
│   └── evolve/             # shared, already exists
├── neuroflyer/
│   ├── CMakeLists.txt      # builds the neuroflyer executable
│   ├── include/neuroflyer/
│   │   ├── game.h          # game state: towers, bullets, triangle, level
│   │   ├── evolution.h     # generation loop, topology mutation, scoring
│   │   ├── renderer.h      # SDL2 rendering: game panel + neural net panel
│   │   └── ray.h           # raycast system
│   └── src/
│       ├── main.cpp        # entry point, event loop, view switching
│       ├── game.cpp
│       ├── evolution.cpp
│       ├── renderer.cpp
│       └── ray.cpp
└── CMakeLists.txt          # top-level, adds neuroflyer subdirectory
```

### Dependencies

- `libs/neuralnet` — Network, Layer, forward pass, activation inspection
- `libs/evolve` — Genome, mutation, crossover, tournament selection
- SDL2 — rendering (already integrated)
- Does NOT depend on `engine/` or `viewer/` (those are ecosim-only)

### Build

Top-level CMakeLists adds `add_subdirectory(neuroflyer)`. NeuroFlyer links against `neuralnet`, `evolve`, `SDL2::SDL2`, and `project_warnings`.

---

## Tech Stack

Same as EcoSim: C++20, CMake 3.24+, SDL2, Google Test. No new dependencies.
