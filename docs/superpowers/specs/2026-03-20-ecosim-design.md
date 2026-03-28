# EcoSim — Neuroevolution Ecosystem Simulator

**Date:** 2026-03-20
**Status:** Approved

## Overview

A C++ ecosystem simulation where creatures with neural-net brains evolve via genetic algorithms to survive in a 2D grid world. Rabbits eat grass, wolves hunt rabbits. Natural selection drives increasingly intelligent behavior over time.

The project is structured as a monorepo with reusable standalone libraries (neural net, evolution), a headless simulation engine, and an optional SDL2 viewer with a real-time neural net inspector.

### Goals

- Learn C++ rigorously: modern C++20, best practices, clean architecture
- Build a reusable, standalone neural net library
- Build a reusable, standalone genetic algorithm / evolution library
- Create an ecosystem simulation with emergent predator-prey dynamics
- Visualize creature behavior and neural net activations in real-time

### Non-Goals

- Backpropagation (we use genetic algorithms, not gradient descent)
- GPU acceleration (nets are small enough for CPU)
- Full game with player input (this is an observation/experiment tool)
- 3D rendering

---

## Architecture

### Dependency Graph

```
neuralnet ──┐
            ├──→ engine ──→ app (executable)
evolve ─────┘       │
                    ↓
              viewer (SDL2)
```

No dependency cycles. Each library is independently compilable and testable.

### Project Structure

```
ecosim/
├── CMakeLists.txt              # top-level project config
├── cmake/                      # shared CMake modules (compiler warnings, etc.)
├── config/
│   └── default.json            # default sim config
├── libs/
│   ├── neuralnet/
│   │   ├── CMakeLists.txt      # builds libneuralnet (static)
│   │   ├── include/neuralnet/  # public headers
│   │   ├── src/                # implementation
│   │   └── tests/              # standalone unit tests
│   └── evolve/
│       ├── CMakeLists.txt      # builds libevolve (static)
│       ├── include/evolve/     # public headers
│       ├── src/
│       └── tests/
├── engine/
│   ├── CMakeLists.txt          # builds libengine, links neuralnet + evolve
│   ├── include/engine/         # public headers
│   ├── src/
│   └── tests/
├── viewer/
│   ├── CMakeLists.txt          # builds libviewer, links engine + SDL2
│   ├── include/viewer/         # public headers
│   └── src/
├── app/
│   ├── CMakeLists.txt          # builds executable, links everything
│   └── main.cpp
└── tests/
    └── integration/            # end-to-end sim tests
```

---

## Component Designs

### 1. Neural Net Library (`libs/neuralnet`)

Standalone, reusable neural network library. Knows nothing about creatures, evolution, or rendering.

#### Types

- **`Activation`** — enum: `ReLU`, `Sigmoid`, `Tanh`. Each layer can use a different function.
- **`Layer`** — holds a weight matrix (flat `std::vector<float>`, row-major), bias vector, and activation function. Performs: `output = activate(weights * input + bias)`.
- **`Network`** — owns an ordered sequence of `Layer`s. Runs a full forward pass.

#### Key Operations

- `Network::forward(std::span<const float> input) -> std::vector<float>` — the hot-path inference. Takes sensor input, returns action output.
- `Network::serialize() / Network::deserialize()` — binary save/load of weights. Used for checkpointing and inspection.
- `Network::get_activations() -> std::vector<std::vector<float>>` — returns activation values for every node from the last forward pass. Powers the neural net inspector visualization.
- `Network::get_weights() -> std::vector<float>` — extracts all weights as a flat vector. Bridge to the evolution library.
- `Network(topology, flat_weights)` — constructor that builds a network from a topology description and flat weight vector. Bridge from the evolution library.

#### Memory Layout

Weights stored as flat `std::vector<float>` in row-major order per layer. Manual indexing, no matrix library dependency. Cache-friendly for small nets.

#### Design Principles

- Immutable weights after construction. Mutation produces a new network.
- No backpropagation. No training logic. That belongs in the evolution library.
- No GPU/SIMD (easy to add later; premature for nets of 1K-10K parameters).
- Sparse connectivity noted as future extension point (current implementation is dense layers only).

---

### 2. Evolution Library (`libs/evolve`)

Standalone, reusable genetic algorithm library. Operates on flat vectors of floats (genomes). Knows nothing about neural nets or creatures.

#### Types

- **`Genome`** — wraps a `std::vector<float>` (the genes) plus a `float fitness` score.
- **`Population`** — owns a collection of `Genome`s. Performs selection, crossover, and mutation.
- **`EvolutionConfig`** — parameters: `mutation_rate`, `mutation_strength`, `crossover_type`, `elitism_count`, `tournament_size`, `population_size`.

#### Key Operations

- `Population::evolve()` — one generation cycle: select parents → crossover → mutate → produce next generation.
- **Selection:** tournament selection (default). Pick `tournament_size` random genomes, select the fittest.
- **Crossover:** uniform crossover (each gene randomly from parent A or B) and single-point crossover.
- **Mutation:** Gaussian noise added to randomly selected genes. Rate and strength configurable.
- **Elitism:** top N genomes pass through unchanged to prevent losing the best solution.

#### Bridge Pattern

The evolution library and neural net library are decoupled. The simulation engine bridges them:

```
Genome (flat floats) → Network constructor → creature brain
creature lifetime    → fitness score       → Genome.fitness
```

---

### 3. Simulation Engine (`engine/`)

The world, creatures, and rules of nature.

#### World

- 2D grid of `Cell`s. Each cell holds: terrain type (grass/dirt/water), grass growth level (0.0–1.0), and occupant list.
- Grass regrows over time at a configurable rate. Eaten grass depletes and slowly recovers.
- Configurable world size (default 256×256 or 512×512).
- Spatial queries via direct grid indexing — the grid IS the spatial partition.

#### Creatures (ECS-inspired)

Creatures are IDs with data in contiguous arrays (struct-of-arrays for cache performance):

- **`Position`** — grid x, y (integers)
- **`Physics`** — energy, health, age, speed
- **`Brain`** — owns a `Network`, plus a `SensorConfig` defining which senses are active
- **`Genetics`** — the `Genome` that produced this creature's brain
- **`Species`** — rabbit or wolf (determines sensor layout, output mapping, behavior rules)

#### Sensory System (Modular)

Each sense module produces a fixed-size float array. They are concatenated into the network input vector. Adding a new sense = writing a new module and appending to the concatenation.

**Encoding principle:** one input node per (direction, channel) pair. Explicit, non-compressed encoding so the network doesn't waste capacity learning to decode.

**Smell sense example (8 directions × N smell types):**

```
  direction:    N    NE    E    SE    S    SW    W    NW
  food:        0.8  0.2  0.0  0.0  0.1  0.0  0.0  0.3
  predator:    0.0  0.0  0.0  0.9  0.7  0.0  0.0  0.0
  mate:        0.0  0.0  0.4  0.0  0.0  0.0  0.0  0.0
```

**Planned sense modules (initial + future):**

| Sense | Description | Nodes (approx) |
|-------|-------------|-----------------|
| Smell | Directional, multi-channel (food, predator, mate) | 8 × N_types |
| Proximity | Nearest threat direction + distance | 3-4 |
| Internal | Energy, health, age (normalized 0–1) | 3-4 |
| Sound | Directional movement detection | 8 |
| Vision | Raycast cone — what's ahead | 10-20 |
| Memory | Recurrent: last hidden state fed back as input | variable |
| Touch | Contents of adjacent cells | 8-16 |
| Time | Day/night cycle, season | 2-4 |
| Social | Nearby ally/threat counts | 2-4 |

Species start with a subset (rabbit phase 2: smell + internal). More senses added over time.

The `SensorConfig` for each species is defined in the JSON config file and exposed in the viewer's settings panel.

#### Output Mapping

Network outputs mapped to actions:

- `move_angle` — discretized to 8 grid directions
- `move_intent` — move vs. stay
- `eat` — attempt to eat if food in current cell
- `reproduce` — attempt if energy above threshold
- `attack` — wolves only

#### Simulation Tick

Each tick, in order:

1. **Sense** — build input vectors from world state per creature
2. **Think** — forward pass through each creature's network
3. **Act** — map outputs to actions, resolve conflicts
4. **Update** — drain energy, apply damage, regrow grass, age creatures
5. **Cull** — remove dead creatures
6. **Reproduce** — creatures with energy + reproduce intent spawn offspring with mutated genomes

#### Evolution Model

**Steady-state evolution** — no explicit generation boundaries. Creatures that survive and reproduce pass genes on naturally. More biologically realistic than generational evolution, and allows real-time observation.

---

### 4. Viewer (`viewer/`)

Optional SDL2-based renderer that attaches to the engine. Engine runs identically with or without it.

#### Main World View

- Top-down camera with pan (click-drag / WASD) and zoom (scroll wheel)
- Creatures as colored shapes (circles/simple sprites), color-coded by species
- **Smooth movement interpolation** — data is grid-based, visuals lerp between cells each tick for fluid appearance
- Grass rendered as cell color: dark green (full) → brown (depleted)
- HUD overlay: population counts per species, tick count, sim speed control (pause / 1× / 2× / 10× / max)

#### Creature Selection & Inspector

Click a creature to select it (highlighted, camera can follow). Opens inspector panel:

- **Stats** — species, age, energy, health, genome fitness
- **Input visualization** — sensor values labeled by module. Smell shown as directional rosette (8 wedges, brightness = intensity, color = smell type). Internal state as labeled bars.
- **Network graph** — nodes as circles, connections as lines. Node brightness = activation from last forward pass. Connection color/thickness = weight (blue = positive, red = negative, faded = near-zero). Layers arranged left-to-right.
- **Output visualization** — output nodes labeled with action names. Brightness = activation. Winning action highlighted.

Updates in real-time as the selected creature moves and senses.

#### Config / Settings Panel

Accessible via tab or hotkey:

- Displays `SensorConfig` per species — active senses, node counts, detection ranges
- Displays evolution parameters — mutation rate/strength, elitism, tournament size
- Displays world parameters — grid size, grass regrow rate, energy costs
- **Phase 1:** read-only, reflects the loaded JSON config
- **Later:** live-tweakable for parameters that don't require restart (grass rate, sim speed)

---

## Tech Stack

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Language | C++20 | Concepts, ranges, std::span, designated initializers |
| Build | CMake 3.20+ | Industry standard, multi-target monorepo support |
| Rendering | SDL2 | Battle-tested, low-level control, huge community |
| JSON | nlohmann/json | De facto C++ JSON library |
| Testing | Google Test + CTest | Standard C++ testing stack |
| Formatting | clang-format | Consistent code style |
| Linting | clang-tidy | Static analysis |

### C++ Standards & Practices

- `-Wall -Wextra -Wpedantic -Werror` — all warnings, warnings as errors
- RAII everywhere — no raw `new`/`delete`, smart pointers where ownership needed, prefer value types
- `const` by default — parameters, member functions, variables
- No exceptions in hot path — return types or error codes in performance-critical code
- Struct-of-arrays layout for creature data (cache performance)
- Clean public header interfaces for all libraries

---

## Phasing

### Phase 1 — Foundation
- Neural net library: Network, Layer, forward pass, weight access, serialization
- Evolution library: Genome, Population, mutation, selection, crossover
- Engine: World grid, grass growth, basic sim tick loop
- App: headless mode, stats to stdout
- Unit tests for both libraries

### Phase 2 — Creatures (Critical Milestone)
- Rabbit: brain, smell sense (food), movement, eating, energy, death, reproduction
- Neuroevolution loop: rabbits that find grass survive and reproduce
- First observable natural selection

### Phase 3 — Predator-Prey
- Wolf: smell sense (rabbits), hunting, attack mechanic
- Rabbit gains predator-smell channel
- Lotka-Volterra population dynamics emerge

### Phase 4 — Viewer
- SDL2 window, grid rendering, pan/zoom
- Smooth creature movement interpolation
- HUD: population counts, sim speed control
- Creature selection + stats panel

### Phase 5 — Neural Net Inspector
- Network graph visualization with live activations
- Input/output labeled visualizations
- Real-time updates on selected creature

### Phase 6 — Config & Polish
- Settings panel in viewer (read-only, then live-tweakable)
- JSON config loading
- Additional senses, species, terrain types
