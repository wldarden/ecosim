# MlpPopulation + LineageTracker — Design Spec

**Date:** 2026-03-28
**Status:** Draft
**Scope:** `libs/evolve` (new types), `neuroflyer/` (migration)

## Problem

MRCA/lineage tracking is a pure evolutionary algorithm concept — it tracks which individuals descended from which, computes common ancestors, and allows any application to query the ancestral tree for a set of individuals. Currently this logic lives entirely inside NeuroFlyer (`mrca_tracker.h/.cpp`), hardcoded to `ShipDesign` blobs and NeuroFlyer's file layout.

Simultaneously, NeuroFlyer's `evolve_population()` free function is a standalone MLP evolution loop in `neuroflyer/evolution.cpp` that has no ID tracking, no parent-child recording, and no concept of individual identity across generations. Elites are plain copies — there is no persistent identity.

These two problems are solved together by introducing `MlpPopulation<Blob>` in `libs/evolve`.

## Goals

1. Move MLP evolution (`evolve_population`, topology mutations, population creation) into a proper class in `libs/evolve`.
2. Assign persistent IDs to individuals so identity is preserved across generations.
3. Automatically record parent-child relationships each generation.
4. Provide a generic `LineageTracker<Blob>` inside the population — templated so any game can store arbitrary per-node data.
5. Expose `get_tree(tips)` for querying the MRCA tree for any set of individuals.
6. Delete `neuroflyer::MrcaTracker` and migrate NeuroFlyer to use the new library class.
7. Move topology mutation operators (`add_node`, `remove_node`, `add_layer`, `remove_layer`) from neuroflyer into `libs/evolve` where they belong.

## Non-Goals

- NEAT / graph network evolution — `NeatPopulation` is separate and unaffected.
- AntSim changes — AntSim uses NEAT, not MLP population. Lineage for AntSim is a future concern.
- Memory budget enforcement — the library tracks the graph; games control blob size.
- Manual pruning API — deferred until a concrete use case exists; premature API risks breaking MRCA correctness.
- Serialization of `LineageTracker` state — game (NeuroFlyer) serializes blobs to disk as today; the tracker is rebuilt from recorded generations, not persisted directly.

---

## Design

### 1. Core Types

#### 1.1 `IndividualId`

```cpp
// libs/evolve/individual.h
namespace evolve {

using IndividualId = uint64_t;
inline constexpr IndividualId kNoId = 0;  // unassigned / brand-new

} // evolve
```

`0` means "I have no lineage yet". `MlpPopulation` assigns non-zero IDs and never reuses them. An individual reintroduced by the game with a non-zero ID is recognized as a continuation of its existing lineage.

#### 1.2 `evolve::Individual`

`neuroflyer::Individual`'s fields (`topology`, `genome`, `fitness`) are generic. The struct moves to `libs/evolve` and gains an `id` field. NeuroFlyer-specific construction and network-building become free functions in neuroflyer.

```cpp
// libs/evolve/individual.h
namespace evolve {

struct Individual {
    IndividualId          id       = kNoId;
    neuralnet::NetworkTopology topology;
    StructuredGenome      genome;
    float                 fitness  = 0.0f;
};

} // evolve
```

#### 1.3 `LineageNode<Blob>` / `LineageTree<Blob>`

```cpp
// libs/evolve/lineage_tracker.h
namespace evolve {

template <typename Blob>
struct LineageNode {
    IndividualId              id;
    std::optional<Blob>       blob;        // present if game called set_blob for this id
    std::vector<IndividualId> parent_ids;  // empty = original ancestor (root)
};

template <typename Blob>
struct LineageTree {
    std::vector<LineageNode<Blob>> nodes;  // all ancestors up to MRCA + queried tips
    IndividualId                   mrca;   // root of the returned tree
};

} // evolve
```

---

### 2. `MlpPopulation<Blob>`

```cpp
// libs/evolve/mlp_population.h
namespace evolve {

template <typename Blob = std::monostate>
class MlpPopulation {
public:
    // --- Construction ---

    /// Create a fresh random population.
    static MlpPopulation create_random(
        std::size_t                    input_size,
        std::vector<std::size_t>       hidden_layers,
        std::size_t                    output_size,
        EvolutionConfig                config,
        std::mt19937&                  rng);

    /// Seed entire population from one individual (with mutations).
    static MlpPopulation seed_from(
        const Individual&  seed,
        std::size_t        population_size,
        EvolutionConfig    config,
        std::mt19937&      rng);

    // --- Per-generation loop ---

    /// Read/write access so the game can evaluate fitness.
    [[nodiscard]] std::span<Individual> individuals();

    /// Evolve to next generation using current config.
    /// Handles ID assignment, lineage recording, and auto-pruning.
    void advance(std::mt19937& rng);

    // --- Config (mutable) ---
    void              set_config(const EvolutionConfig& config);
    const EvolutionConfig& config() const;

    // --- Lineage ---

    /// Store a blob for an individual. Can be called at any time;
    /// the blob is associated with the ID in the lineage graph until the node is pruned.
    void set_blob(IndividualId id, Blob blob);

    /// Query the MRCA tree for a set of individuals in the current generation.
    [[nodiscard]] LineageTree<Blob> get_tree(
        std::span<const IndividualId> tips) const;

    /// Disable automatic structural pruning (keep full history forever).
    void set_auto_prune(bool enabled);  // default: true

    // --- Introspection ---
    [[nodiscard]] std::size_t generation() const;
};

} // evolve
```

#### 2.1 `EvolutionConfig`

`neuroflyer::EvolutionConfig` moves to `libs/evolve` as `evolve::EvolutionConfig`. The existing `evolve::EvolutionConfig` in `population.h` (used only by the basic float-vector GA `Population` class, which no application currently uses) is renamed to `GaConfig` — an internal rename with no downstream impact.

```cpp
struct EvolutionConfig {
    std::size_t population_size    = 50;
    std::size_t elitism_count      = 5;
    std::size_t tournament_size    = 4;

    // Topology mutation probabilities (applied in advance())
    float prob_add_node     = 0.05f;
    float prob_remove_node  = 0.03f;
    float prob_add_layer    = 0.02f;
    float prob_remove_layer = 0.02f;
};
```

#### 2.2 Topology Mutations Move to `libs/evolve`

`add_node`, `remove_node`, `add_layer`, `remove_layer`, `rebuild_weight_genes` move from `neuroflyer/evolution.cpp` into `libs/evolve/topology_mutations.h/.cpp`. `advance()` calls them internally using `config` probabilities. They are also part of the public API so games can call them manually if needed.

```cpp
// libs/evolve/topology_mutations.h
namespace evolve {
void add_node(Individual& ind, std::mt19937& rng);
void remove_node(Individual& ind, std::mt19937& rng);
void add_layer(Individual& ind, std::mt19937& rng);
void remove_layer(Individual& ind, std::mt19937& rng);
} // evolve
```

---

### 3. Lifecycle of `advance()`

Each call to `advance()`:

1. **Sort** individuals by fitness descending.
2. **Carry elites forward** — top `elitism_count` individuals keep their existing IDs unchanged (same node in the lineage graph).
3. **Produce children** via tournament selection + crossover + mutation. Each child gets a fresh ID from the internal counter.
4. **Record** parent→child edges in the lineage graph.
5. **Auto-prune** (if enabled) — remove any node not ancestral to any individual in the new generation.

Parent tracking per child:
- Crossover child: two parent IDs recorded.
- Asexual (copy + mutate) child: one parent ID recorded.
- Elite (unchanged carry): no new edge — same node, same ID.

---

### 4. Auto-Pruning

Auto-pruning is structural: after each `advance()`, the tracker walks the lineage graph from the current generation backwards. Any node with no path to any current-generation individual is removed — it is genealogically dead. Blobs are released along with dead nodes.

To keep full history (e.g., for research or replay): `pop.set_auto_prune(false)`.

Memory management is the game's responsibility. If NeuroFlyer is under memory pressure, it stores a smaller blob (topology only, no weights) — the library never inspects blob content.

---

### 5. NeuroFlyer Migration

| Before | After |
|--------|-------|
| `neuroflyer::Individual` struct | `evolve::Individual` (identical fields + `id`) |
| `neuroflyer::evolve_population()` | `MlpPopulation<ShipDesign>::advance()` |
| `neuroflyer::create_population()` | `MlpPopulation<ShipDesign>::create_random()` |
| `neuroflyer::create_population_from_snapshot()` | `MlpPopulation<ShipDesign>::seed_from()` |
| `neuroflyer::MrcaTracker` | Deleted — superseded by `LineageTracker` inside `MlpPopulation` |
| `neuroflyer::add_node/remove_node/add_layer/remove_layer` | `evolve::add_node/...` (moved to lib) |
| `neuroflyer::EvolutionConfig` | `evolve::EvolutionConfig` (moved; basic GA config in `population.h` renamed to `GaConfig`) |
| `Individual::from_design(design, layers, rng)` | `neuroflyer::make_individual(design, layers, rng)` → returns `evolve::Individual` |
| `Individual::build_network()` | `neuroflyer::build_network(const evolve::Individual&)` |

**`genome_manager` new flow:**
```cpp
// When user saves elite variants:
for (auto id : saved_ids)
    pop.set_blob(id, snapshot_for(id));

// When building save file:
auto tree = pop.get_tree(saved_ids);
// serialize tree nodes to disk (same data as before, different source)
```

**Arena mode:** Wherever arena creates or evolves individuals, same swap — `evolve_population()` → `pop.advance()`. Call sites to be identified during implementation.

---

### 6. Files Created / Modified

**New in `libs/evolve`:**
- `include/evolve/individual.h` — `IndividualId`, `Individual` struct
- `include/evolve/topology_mutations.h` — `add_node`, `remove_node`, `add_layer`, `remove_layer`
- `src/topology_mutations.cpp`
- `include/evolve/mlp_population.h` — `MlpPopulation<Blob>`, `EvolutionConfig`
- `src/mlp_population.cpp`
- `include/evolve/lineage_tracker.h` — `LineageNode`, `LineageTree`, internal `LineageTracker`
- `tests/mlp_population_test.cpp`
- `tests/lineage_tracker_test.cpp`

**Modified in `libs/evolve`:**
- `CMakeLists.txt` — add new sources
- `include/evolve/population.h` — rename `EvolutionConfig` → `GaConfig` (internal to basic GA, no apps use it)

**Modified in `neuroflyer`:**
- `include/neuroflyer/evolution.h` — remove `Individual`, `EvolutionConfig`, topology mutations; keep NF-specific functions (`make_individual`, `build_network`, `build_genome_skeleton`)
- `src/engine/evolution.cpp` — same removals
- `src/engine/genome_manager.cpp` — replace MRCA calls with `pop.get_tree()`
- `include/neuroflyer/genome_manager.h` — hold `MlpPopulation<ShipDesign>` instead of raw population vector
- `include/neuroflyer/mrca_tracker.h` — **deleted**
- `src/engine/mrca_tracker.cpp` — **deleted**
- `tests/mrca_tracker_test.cpp` — **deleted** (coverage replaced by `lineage_tracker_test.cpp`)
- All screens/arena/simulation files that call `evolve_population` or use `Individual` — update includes and call sites

**Unmodified:**
- All UI screens, renderers, sensor engine, simulation loop logic
- `libs/neuralnet` — no changes
- `libs/neuralnet-ui` — no changes
- `AntSim` — no changes

---

## Deferred

- **Manual pruning API** — `tracker.prune(id)` deferred until a concrete memory-constrained use case exists.
- **AntSim lineage** — AntSim uses `NeatPopulation`; a `NeatPopulation` lineage API is a separate future feature.
- **Lineage serialization** — `LineageTracker` state is not persisted by the library; NeuroFlyer reconstructs from blobs on load as today.
- **`same_topology()` / `count_weight_genes()`** — small utilities still in neuroflyer/evolve boundary; can be moved to `libs/neuralnet` in a follow-up cleanup.
