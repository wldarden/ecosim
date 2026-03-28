# MlpPopulation + LineageTracker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract MLP evolution and MRCA/lineage tracking out of NeuroFlyer into a new `libs/evolve-mlp` library, with a generic `LineageTracker<Blob>` in `libs/evolve`.

**Architecture:** `libs/evolve` gains a pure `LineageTracker<Blob>` (ID graph only, no neuralnet dependency). A new `libs/evolve-mlp` library bridges `evolve` + `neuralnet` and contains `MlpPopulation<Blob>` — the class that owns a population of MLP individuals, assigns persistent IDs, auto-records parent-child lineage on every `advance()`, and exposes `get_tree()`. NeuroFlyer migrates from hand-rolled `evolve_population()` + `MrcaTracker` to `MlpPopulation<ShipDesign>`. This mirrors the existing `neuralnet-ui` pattern: a bridging library for a specific combination of two lower-level libs.

**Tech Stack:** C++20, GoogleTest, CMake. `libs/evolve-mlp` links `evolve` + `neuralnet`. NeuroFlyer links `evolve-mlp` in addition to its existing deps.

---

## File Map

### `libs/evolve/` — additions
| File | What it does |
|------|-------------|
| `include/evolve/lineage_tracker.h` | `IndividualId`, `kNoId`, `LineageNode<Blob>`, `LineageTree<Blob>`, `LineageTracker<Blob>` — header-only template |
| `tests/lineage_tracker_test.cpp` | Tests for LineageTracker |

### `libs/evolve/` — modifications
| File | Change |
|------|--------|
| `include/evolve/population.h` | Rename `EvolutionConfig` → `GaConfig` |
| `src/population.cpp` | Same rename |
| `tests/population_test.cpp` | Same rename |

### `libs/evolve-mlp/` — new library
| File | What it does |
|------|-------------|
| `CMakeLists.txt` | Library target + test target |
| `include/evolve-mlp/individual.h` | `MlpIndividual`, `MlpLineageNode<Blob>`, `MlpLineageTree<Blob>` |
| `include/evolve-mlp/evolution_config.h` | `EvolutionConfig` (formerly `neuroflyer::EvolutionConfig`) |
| `include/evolve-mlp/topology_mutations.h` | `add_node`, `remove_node`, `add_layer`, `remove_layer` |
| `src/topology_mutations.cpp` | Implementations (moved from `neuroflyer/evolution.cpp`) |
| `include/evolve-mlp/mlp_population.h` | `MlpPopulation<Blob>` |
| `src/mlp_population.cpp` | Population implementation |
| `tests/CMakeLists.txt` | Test targets |
| `tests/topology_mutations_test.cpp` | Topology mutation tests |
| `tests/mlp_population_test.cpp` | Population + lineage integration tests |

### Root `CMakeLists.txt`
Add `add_subdirectory(libs/evolve-mlp)` after `libs/evolve`.

### `neuroflyer/` — modifications
| File | Change |
|------|--------|
| `CMakeLists.txt` | Add `evolve-mlp` to sources and link libraries; remove `mrca_tracker.cpp`; add `evolve-mlp` to test link libs |
| `include/neuroflyer/evolution.h` | Remove `Individual`, `EvolutionConfig`, topology mutation declarations; keep `make_individual`, `build_network`, `build_genome_skeleton`, `best_as_snapshot`, `create_random_snapshot`, `snapshot_to_individual`, `individual_hash`, `same_topology` |
| `src/engine/evolution.cpp` | Remove corresponding implementations; keep NF-specific helpers |
| `include/neuroflyer/screens/game/fly_session.h` | Replace `vector<Individual>` + `MrcaTracker` + `EvolutionConfig` with `optional<MlpPopulation<ShipDesign>>` |
| `src/ui/screens/game/fly_session_screen.cpp` | Remove `record_mrca()`; update `do_evolution()` and `initialize_session()` |
| `include/neuroflyer/ui/screens/arena_game_screen.h` | Replace `vector<Individual>` + `EvolutionConfig` with `MlpPopulation<ShipDesign>` |
| `src/ui/screens/arena/arena_game_screen.cpp` | Update population usage to MlpPopulation API |
| `include/neuroflyer/app_state.h` | Change `pending_population` from `vector<Individual>` to `vector<MlpIndividual>` |
| `include/neuroflyer/genome_manager.h` | Replace `MrcaTracker` param in `save_elite_variants_with_mrca` with `MlpLineageTree<ShipDesign>` |
| `src/engine/genome_manager.cpp` | Update `save_elite_variants_with_mrca` implementation |
| `tests/CMakeLists.txt` | Remove `mrca_tracker.cpp`, `mrca_tracker_test.cpp`; add `evolve-mlp` to link |

### `neuroflyer/` — deleted
- `include/neuroflyer/mrca_tracker.h`
- `src/engine/mrca_tracker.cpp`
- `tests/mrca_tracker_test.cpp`

---

## Task 1: Rename `EvolutionConfig` → `GaConfig` in `libs/evolve`

**Files:**
- Modify: `libs/evolve/include/evolve/population.h`
- Modify: `libs/evolve/src/population.cpp`
- Modify: `libs/evolve/tests/population_test.cpp`

- [ ] **Step 1: Run existing tests to confirm they pass before touching anything**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug && cmake --build build && ctest --test-dir build -R evolve_tests --output-on-failure
```
Expected: all evolve tests pass.

- [ ] **Step 2: Rename in population.h**

In `libs/evolve/include/evolve/population.h`, replace every occurrence of `EvolutionConfig` with `GaConfig`:

```cpp
struct GaConfig {
    std::size_t genome_size = 0;
    std::size_t population_size = 100;
    MutationConfig mutation = {};
    std::size_t elitism_count = 2;
    std::size_t tournament_size = 5;
    float init_weight_min = -1.0f;
    float init_weight_max = 1.0f;
};

class Population {
public:
    Population(const GaConfig& config, std::mt19937& rng);
    // ...
private:
    GaConfig config_;
    // ...
};
```

- [ ] **Step 3: Rename in population.cpp and population_test.cpp**

In `libs/evolve/src/population.cpp`: replace `EvolutionConfig` → `GaConfig`.
In `libs/evolve/tests/population_test.cpp`: replace `EvolutionConfig` → `GaConfig`.

- [ ] **Step 4: Build and verify**

```bash
cmake --build build && ctest --test-dir build -R evolve_tests --output-on-failure
```
Expected: all evolve tests pass.

- [ ] **Step 5: Commit**

```bash
git add libs/evolve/include/evolve/population.h libs/evolve/src/population.cpp libs/evolve/tests/population_test.cpp
git commit -m "refactor(evolve): rename EvolutionConfig to GaConfig to free the name for MlpPopulation"
```

---

## Task 2: Add `LineageTracker<Blob>` to `libs/evolve`

**Files:**
- Create: `libs/evolve/include/evolve/lineage_tracker.h`
- Create: `libs/evolve/tests/lineage_tracker_test.cpp`
- Modify: `libs/evolve/tests/CMakeLists.txt`

- [ ] **Step 1: Write the failing tests**

Create `libs/evolve/tests/lineage_tracker_test.cpp`:

```cpp
#include <evolve/lineage_tracker.h>
#include <gtest/gtest.h>
#include <string>

using namespace evolve;

// Helper: record a generation with no parents (first generation)
static void record_first(LineageTracker<std::string>& t,
                          uint32_t gen,
                          std::vector<IndividualId> ids) {
    t.record_generation(gen, ids, {});
}

// Helper: record a generation with explicit parent map
static void record_next(LineageTracker<std::string>& t,
                         uint32_t gen,
                         std::vector<IndividualId> current,
                         std::unordered_map<IndividualId,
                             std::vector<IndividualId>> parent_map) {
    t.record_generation(gen, current, parent_map);
}

TEST(LineageTracker, GetTreeSingleTipNoAncestors) {
    LineageTracker<std::string> t;
    record_first(t, 1, {10, 20, 30});

    auto tree = t.get_tree({10});
    ASSERT_EQ(tree.mrca, IndividualId{10});
    ASSERT_EQ(tree.nodes.size(), std::size_t{1});
    EXPECT_EQ(tree.nodes[0].id, IndividualId{10});
    EXPECT_TRUE(tree.nodes[0].parent_ids.empty());
}

TEST(LineageTracker, GetTreeFindsMRCA) {
    // Gen 1: root individual 1
    // Gen 2: two children 2 and 3 from parent 1
    // Gen 3: two grandchildren 4 and 5 from parents 2 and 3 respectively
    // MRCA of {4, 5} should be 1
    LineageTracker<std::string> t;
    t.set_auto_prune(false);  // keep full history
    record_first(t, 1, {1});
    record_next(t, 2, {2, 3}, {{2, {1}}, {3, {1}}});
    record_next(t, 3, {4, 5}, {{4, {2}}, {5, {3}}});

    auto tree = t.get_tree({4, 5});
    EXPECT_EQ(tree.mrca, IndividualId{1});

    // Tree should contain 1, 2, 3, 4, 5
    std::vector<IndividualId> ids;
    for (const auto& n : tree.nodes) ids.push_back(n.id);
    EXPECT_NE(std::find(ids.begin(), ids.end(), IndividualId{1}), ids.end());
    EXPECT_NE(std::find(ids.begin(), ids.end(), IndividualId{4}), ids.end());
    EXPECT_NE(std::find(ids.begin(), ids.end(), IndividualId{5}), ids.end());
}

TEST(LineageTracker, AutoPruneRemovesDeadAncestors) {
    LineageTracker<std::string> t;  // auto_prune = true by default
    record_first(t, 1, {1, 2});
    // Gen 2: both children from id=1 only; id=2 is orphaned
    record_next(t, 2, {3, 4}, {{3, {1}}, {4, {1}}});

    // id=2 should be gone (no living descendant)
    auto tree = t.get_tree({3, 4});
    std::vector<IndividualId> ids;
    for (const auto& n : tree.nodes) ids.push_back(n.id);
    EXPECT_EQ(std::find(ids.begin(), ids.end(), IndividualId{2}), ids.end());
}

TEST(LineageTracker, SetAutoPruneFalseKeepsFullHistory) {
    LineageTracker<std::string> t;
    t.set_auto_prune(false);
    record_first(t, 1, {1, 2});
    record_next(t, 2, {3, 4}, {{3, {1}}, {4, {1}}});

    // id=2 should still be queryable even though it has no descendants
    // (It won't appear in get_tree unless it's a tip or ancestor of tips)
    // Verify it's still tracked by checking it appears when queried as a tip
    auto tree = t.get_tree({2});
    EXPECT_EQ(tree.mrca, IndividualId{2});
    EXPECT_EQ(tree.nodes.size(), std::size_t{1});
}

TEST(LineageTracker, BlobPersistedInTree) {
    LineageTracker<std::string> t;
    t.set_auto_prune(false);
    record_first(t, 1, {1});
    t.set_blob(1, "hello");
    record_next(t, 2, {2}, {{2, {1}}});
    t.set_blob(2, "world");

    auto tree = t.get_tree({2});
    auto it1 = std::find_if(tree.nodes.begin(), tree.nodes.end(),
        [](const auto& n){ return n.id == IndividualId{1}; });
    auto it2 = std::find_if(tree.nodes.begin(), tree.nodes.end(),
        [](const auto& n){ return n.id == IndividualId{2}; });
    ASSERT_NE(it1, tree.nodes.end());
    ASSERT_NE(it2, tree.nodes.end());
    ASSERT_TRUE(it1->blob.has_value());
    EXPECT_EQ(*it1->blob, "hello");
    ASSERT_TRUE(it2->blob.has_value());
    EXPECT_EQ(*it2->blob, "world");
}

TEST(LineageTracker, EliteCarriedForwardNoNewEdge) {
    // id=1 is an elite carried unchanged from gen 1 to gen 2
    // It should not appear as its own child
    LineageTracker<std::string> t;
    t.set_auto_prune(false);
    record_first(t, 1, {1, 2, 3});
    // Gen 2: id=1 is elite (not in parent_map), id=4 is new child of id=2
    record_next(t, 2, {1, 4}, {{4, {2}}});

    auto tree = t.get_tree({1});
    EXPECT_EQ(tree.mrca, IndividualId{1});
    // id=1 should have no parents in this tree (it's the root)
    EXPECT_TRUE(tree.nodes[0].parent_ids.empty());
}
```

- [ ] **Step 2: Add test to CMakeLists**

Edit `libs/evolve/tests/CMakeLists.txt` — add `lineage_tracker_test.cpp` to `target_sources`:

```cmake
add_executable(evolve_tests)
target_sources(evolve_tests PRIVATE
    genome_test.cpp
    population_test.cpp
    innovation_test.cpp
    neat_operators_test.cpp
    neat_population_test.cpp
    structured_genome_test.cpp
    lineage_tracker_test.cpp
)
target_link_libraries(evolve_tests PRIVATE evolve neuralnet GTest::gtest_main project_warnings)
gtest_discover_tests(evolve_tests)
```

- [ ] **Step 3: Run tests — verify they fail to compile (header missing)**

```bash
cmake --build build 2>&1 | head -20
```
Expected: compile error — `evolve/lineage_tracker.h` not found.

- [ ] **Step 4: Implement `lineage_tracker.h`**

Create `libs/evolve/include/evolve/lineage_tracker.h`:

```cpp
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace evolve {

using IndividualId = uint64_t;
inline constexpr IndividualId kNoId = 0;

template <typename Blob>
struct LineageNode {
    IndividualId              id         = kNoId;
    uint32_t                  generation = 0;
    std::optional<Blob>       blob;
    std::vector<IndividualId> parent_ids;  // empty = root of this tree
    std::vector<IndividualId> child_ids;   // children within the returned tree
};

template <typename Blob>
struct LineageTree {
    std::vector<LineageNode<Blob>> nodes;
    IndividualId                   mrca = kNoId;
};

template <typename Blob>
class LineageTracker {
public:
    /// Record one generation.
    /// current_ids: all IDs in the new generation (elites + new children).
    /// parent_map:  child_id -> list of parent IDs. Elites carried forward
    ///              are NOT in parent_map (same ID, no new edge recorded).
    void record_generation(
        uint32_t generation,
        const std::vector<IndividualId>& current_ids,
        const std::unordered_map<IndividualId,
                                 std::vector<IndividualId>>& parent_map)
    {
        // Add new nodes
        for (const auto& [child_id, parents] : parent_map) {
            auto& node = nodes_[child_id];
            node.generation = generation;
            node.parent_ids = parents;
            for (auto pid : parents) {
                nodes_[pid].child_ids.push_back(child_id);
            }
        }
        // Ensure all current IDs have an entry (elites may already exist)
        for (auto id : current_ids) {
            if (nodes_.find(id) == nodes_.end()) {
                nodes_[id].generation = generation;
            }
        }
        current_gen_.assign(current_ids.begin(), current_ids.end());
        if (auto_prune_) prune_dead_nodes();
    }

    void set_blob(IndividualId id, Blob blob) {
        nodes_[id].blob = std::move(blob);
    }

    [[nodiscard]] bool contains(IndividualId id) const {
        return nodes_.find(id) != nodes_.end();
    }

    void set_auto_prune(bool enabled) { auto_prune_ = enabled; }

    [[nodiscard]] LineageTree<Blob> get_tree(
        const std::vector<IndividualId>& tips) const
    {
        if (tips.empty()) return {};

        // For each tip, collect all ancestors (including tip itself)
        std::vector<std::unordered_set<IndividualId>> ancestor_sets;
        ancestor_sets.reserve(tips.size());
        for (auto tip : tips) {
            ancestor_sets.push_back(collect_ancestors(tip));
        }

        // Common ancestors = intersection of all ancestor sets
        std::unordered_set<IndividualId> common = ancestor_sets[0];
        for (std::size_t i = 1; i < ancestor_sets.size(); ++i) {
            for (auto it = common.begin(); it != common.end(); ) {
                if (ancestor_sets[i].find(*it) == ancestor_sets[i].end())
                    it = common.erase(it);
                else
                    ++it;
            }
        }

        // MRCA = common ancestor with highest generation
        IndividualId mrca = kNoId;
        uint32_t best_gen = 0;
        for (auto id : common) {
            auto it = nodes_.find(id);
            if (it != nodes_.end() && it->second.generation >= best_gen) {
                best_gen = it->second.generation;
                mrca = id;
            }
        }
        if (mrca == kNoId) return {};

        // Collect all nodes between MRCA and tips (BFS upward from tips)
        std::unordered_set<IndividualId> tree_ids;
        std::vector<IndividualId> queue(tips.begin(), tips.end());
        while (!queue.empty()) {
            auto id = queue.back(); queue.pop_back();
            if (tree_ids.count(id)) continue;
            tree_ids.insert(id);
            if (id == mrca) continue;
            auto it = nodes_.find(id);
            if (it == nodes_.end()) continue;
            for (auto pid : it->second.parent_ids) {
                if (common.count(pid) && !tree_ids.count(pid))
                    queue.push_back(pid);
            }
        }

        // Build result nodes with child_ids filtered to tree
        LineageTree<Blob> result;
        result.mrca = mrca;
        for (auto id : tree_ids) {
            auto it = nodes_.find(id);
            if (it == nodes_.end()) continue;
            LineageNode<Blob> node;
            node.id = id;
            node.generation = it->second.generation;
            node.blob = it->second.blob;
            for (auto pid : it->second.parent_ids) {
                if (tree_ids.count(pid)) node.parent_ids.push_back(pid);
            }
            for (auto cid : it->second.child_ids) {
                if (tree_ids.count(cid)) node.child_ids.push_back(cid);
            }
            result.nodes.push_back(std::move(node));
        }
        return result;
    }

private:
    struct NodeData {
        uint32_t                  generation = 0;
        std::optional<Blob>       blob;
        std::vector<IndividualId> parent_ids;
        std::vector<IndividualId> child_ids;
    };

    std::unordered_map<IndividualId, NodeData> nodes_;
    std::vector<IndividualId> current_gen_;
    bool auto_prune_ = true;

    void prune_dead_nodes() {
        // BFS backwards from current generation to find all live ancestors
        std::unordered_set<IndividualId> live(
            current_gen_.begin(), current_gen_.end());
        std::vector<IndividualId> queue(current_gen_.begin(), current_gen_.end());
        while (!queue.empty()) {
            auto id = queue.back(); queue.pop_back();
            auto it = nodes_.find(id);
            if (it == nodes_.end()) continue;
            for (auto pid : it->second.parent_ids) {
                if (!live.count(pid)) { live.insert(pid); queue.push_back(pid); }
            }
        }
        for (auto it = nodes_.begin(); it != nodes_.end(); ) {
            if (!live.count(it->first)) it = nodes_.erase(it);
            else ++it;
        }
    }

    [[nodiscard]] std::unordered_set<IndividualId>
    collect_ancestors(IndividualId start) const {
        std::unordered_set<IndividualId> result;
        std::vector<IndividualId> queue{start};
        while (!queue.empty()) {
            auto id = queue.back(); queue.pop_back();
            if (result.count(id)) continue;
            result.insert(id);
            auto it = nodes_.find(id);
            if (it == nodes_.end()) continue;
            for (auto pid : it->second.parent_ids) queue.push_back(pid);
        }
        return result;
    }
};

} // namespace evolve
```

- [ ] **Step 5: Build and run tests**

```bash
cmake --build build && ctest --test-dir build -R evolve_tests --output-on-failure
```
Expected: all tests pass including the 6 new LineageTracker tests.

- [ ] **Step 6: Commit**

```bash
git add libs/evolve/include/evolve/lineage_tracker.h libs/evolve/tests/lineage_tracker_test.cpp libs/evolve/tests/CMakeLists.txt
git commit -m "feat(evolve): add LineageTracker<Blob> — generic ancestry graph with auto-pruning"
```

---

## Task 3: Create `libs/evolve-mlp` library scaffold + types

**Files:**
- Create: `libs/evolve-mlp/CMakeLists.txt`
- Create: `libs/evolve-mlp/include/evolve-mlp/individual.h`
- Create: `libs/evolve-mlp/include/evolve-mlp/evolution_config.h`
- Create: `libs/evolve-mlp/tests/CMakeLists.txt`
- Modify: root `CMakeLists.txt`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p libs/evolve-mlp/include/evolve-mlp
mkdir -p libs/evolve-mlp/src
mkdir -p libs/evolve-mlp/tests
```

- [ ] **Step 2: Create `libs/evolve-mlp/CMakeLists.txt`**

```cmake
add_library(evolve-mlp STATIC
    src/topology_mutations.cpp
    src/mlp_population.cpp
)
target_include_directories(evolve-mlp PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(evolve-mlp PUBLIC evolve neuralnet PRIVATE project_warnings)

add_subdirectory(tests)
```

- [ ] **Step 3: Create `libs/evolve-mlp/tests/CMakeLists.txt`**

```cmake
add_executable(evolve_mlp_tests)
target_sources(evolve_mlp_tests PRIVATE
    topology_mutations_test.cpp
    mlp_population_test.cpp
)
target_link_libraries(evolve_mlp_tests PRIVATE evolve-mlp GTest::gtest_main project_warnings)
gtest_discover_tests(evolve_mlp_tests)
```

- [ ] **Step 4: Add placeholder source files so CMake doesn't fail**

Create `libs/evolve-mlp/src/topology_mutations.cpp`:
```cpp
#include <evolve-mlp/topology_mutations.h>
// implementations added in Task 4
```

Create `libs/evolve-mlp/src/mlp_population.cpp`:
```cpp
#include <evolve-mlp/mlp_population.h>
// implementations added in Task 5
```

- [ ] **Step 5: Create `libs/evolve-mlp/include/evolve-mlp/evolution_config.h`**

```cpp
#pragma once
#include <cstddef>

namespace evolve {

struct EvolutionConfig {
    std::size_t population_size     = 100;
    std::size_t elitism_count       = 3;
    std::size_t tournament_size     = 5;
    float       add_node_chance     = 0.01f;
    float       remove_node_chance  = 0.005f;
    float       add_layer_chance    = 0.002f;
    float       remove_layer_chance = 0.002f;
};

} // namespace evolve
```

- [ ] **Step 6: Create `libs/evolve-mlp/include/evolve-mlp/individual.h`**

```cpp
#pragma once
#include <evolve/lineage_tracker.h>
#include <evolve/structured_genome.h>
#include <neuralnet/network.h>
#include <optional>
#include <vector>

namespace evolve {

/// An individual in an MLP population.
struct MlpIndividual {
    IndividualId               id       = kNoId;
    neuralnet::NetworkTopology topology;
    StructuredGenome           genome;
    float                      fitness  = 0.0f;
};

/// A node in a lineage tree returned by MlpPopulation::get_tree().
/// Extends LineageNode with MLP-specific topology info.
template <typename Blob>
struct MlpLineageNode {
    IndividualId               id;
    uint32_t                   generation = 0;
    neuralnet::NetworkTopology topology;
    std::optional<Blob>        blob;
    std::vector<IndividualId>  parent_ids;
    std::vector<IndividualId>  child_ids;
};

template <typename Blob>
struct MlpLineageTree {
    std::vector<MlpLineageNode<Blob>> nodes;
    IndividualId                      mrca = kNoId;
};

} // namespace evolve
```

- [ ] **Step 7: Add `libs/evolve-mlp` to root `CMakeLists.txt`**

In `CMakeLists.txt`, add after `add_subdirectory(libs/evolve)`:
```cmake
add_subdirectory(libs/evolve-mlp)
```

- [ ] **Step 8: Verify CMake configures cleanly**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug 2>&1 | tail -5
```
Expected: no errors (placeholder .cpp files compile fine).

- [ ] **Step 9: Commit**

```bash
git add libs/evolve-mlp/ CMakeLists.txt
git commit -m "feat(evolve-mlp): scaffold new library — MlpIndividual, EvolutionConfig types"
```

---

## Task 4: Topology mutations in `libs/evolve-mlp`

**Files:**
- Create: `libs/evolve-mlp/include/evolve-mlp/topology_mutations.h`
- Modify: `libs/evolve-mlp/src/topology_mutations.cpp`
- Create: `libs/evolve-mlp/tests/topology_mutations_test.cpp`

- [ ] **Step 1: Write the failing tests**

Create `libs/evolve-mlp/tests/topology_mutations_test.cpp`:

```cpp
#include <evolve-mlp/individual.h>
#include <evolve-mlp/topology_mutations.h>
#include <gtest/gtest.h>
#include <random>

namespace {

evolve::MlpIndividual make_individual(
    std::size_t inputs, std::vector<std::size_t> hidden, std::size_t outputs)
{
    evolve::MlpIndividual ind;
    ind.topology.input_size = inputs;
    for (auto h : hidden) {
        neuralnet::LayerDef layer;
        layer.output_size = h;
        layer.activation = neuralnet::Activation::Tanh;
        ind.topology.layers.push_back(layer);
    }
    neuralnet::LayerDef out;
    out.output_size = outputs;
    out.activation = neuralnet::Activation::Tanh;
    ind.topology.layers.push_back(out);
    // Build minimal genome to match topology
    evolve::rebuild_genome(ind);
    return ind;
}

} // namespace

TEST(TopologyMutations, AddNodeIncreasesNodeCount) {
    std::mt19937 rng(42);
    auto ind = make_individual(3, {4}, 2);
    auto before = ind.topology.layers[0].output_size;
    evolve::add_node(ind, rng);
    EXPECT_GT(ind.topology.layers[0].output_size, before);
}

TEST(TopologyMutations, RemoveNodeDecreasesNodeCount) {
    std::mt19937 rng(42);
    auto ind = make_individual(3, {4}, 2);
    auto before = ind.topology.layers[0].output_size;
    evolve::remove_node(ind, rng);
    EXPECT_LT(ind.topology.layers[0].output_size, before);
}

TEST(TopologyMutations, RemoveNodeMinimumGuard) {
    std::mt19937 rng(42);
    auto ind = make_individual(3, {1}, 2);  // only 1 hidden node
    evolve::remove_node(ind, rng);
    EXPECT_EQ(ind.topology.layers[0].output_size, std::size_t{1});  // unchanged
}

TEST(TopologyMutations, AddLayerIncreasesLayerCount) {
    std::mt19937 rng(42);
    auto ind = make_individual(3, {4}, 2);
    auto before = ind.topology.layers.size();
    evolve::add_layer(ind, rng);
    EXPECT_EQ(ind.topology.layers.size(), before + 1);
}

TEST(TopologyMutations, RemoveLayerDecreasesLayerCount) {
    std::mt19937 rng(42);
    auto ind = make_individual(3, {4, 4}, 2);  // 2 hidden layers
    auto before = ind.topology.layers.size();
    evolve::remove_layer(ind, rng);
    EXPECT_EQ(ind.topology.layers.size(), before - 1);
}

TEST(TopologyMutations, GenomeSizeMatchesTopologyAfterMutation) {
    std::mt19937 rng(42);
    auto ind = make_individual(3, {4, 3}, 2);
    evolve::add_node(ind, rng);
    // Genome flat size should be consistent with topology
    std::size_t expected = evolve::count_weight_genes(ind.topology);
    EXPECT_EQ(ind.genome.flatten_all().size(), expected);
}
```

- [ ] **Step 2: Create `topology_mutations.h`**

Create `libs/evolve-mlp/include/evolve-mlp/topology_mutations.h`:

```cpp
#pragma once
#include <evolve-mlp/individual.h>
#include <cstddef>
#include <random>

namespace evolve {

/// Rebuild the genome to match the current topology.
/// Preserves existing weights where layer indices match; new weights get
/// small random values from N(0, 0.1).
void rebuild_genome(MlpIndividual& ind, std::mt19937* rng = nullptr);

/// Count the total number of weight+bias+activation gene values for a topology.
[[nodiscard]] std::size_t count_weight_genes(
    const neuralnet::NetworkTopology& topo);

/// Add one node to a random hidden layer.
void add_node(MlpIndividual& ind, std::mt19937& rng);

/// Remove one node from a random hidden layer (minimum 1 node per layer).
void remove_node(MlpIndividual& ind, std::mt19937& rng);

/// Insert a new hidden layer at a random position.
void add_layer(MlpIndividual& ind, std::mt19937& rng);

/// Remove a random hidden layer (no-op if only 1 hidden layer).
void remove_layer(MlpIndividual& ind, std::mt19937& rng);

/// Apply all topology mutations using given probabilities.
void apply_topology_mutations(MlpIndividual& ind, float add_node_chance,
                               float remove_node_chance, float add_layer_chance,
                               float remove_layer_chance, std::mt19937& rng);

} // namespace evolve
```

- [ ] **Step 3: Implement topology_mutations.cpp**

Open `neuroflyer/src/engine/evolution.cpp` and read the implementations of `add_node`, `remove_node`, `add_layer`, `remove_layer`, `rebuild_weight_genes`, `save_layer_genes`, `restore_layer_genes`, and `count_weight_genes`. Copy and adapt them to `libs/evolve-mlp/src/topology_mutations.cpp`, changing:
- `neuroflyer::Individual` → `evolve::MlpIndividual`
- `namespace neuroflyer` → `namespace evolve`
- `#include <neuroflyer/evolution.h>` → `#include <evolve-mlp/topology_mutations.h>`

The full implementation (adapted from neuroflyer/evolution.cpp):

```cpp
#include <evolve-mlp/topology_mutations.h>
#include <evolve/structured_genome.h>
#include <algorithm>
#include <cassert>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace evolve {

namespace {

struct LayerGeneData {
    std::size_t output_size = 0;
    neuralnet::Activation activation = neuralnet::Activation::Tanh;
    std::vector<float> weights;
    std::vector<float> biases;
    std::vector<float> activations_per_node;
};

std::map<std::size_t, LayerGeneData> save_layer_genes(const MlpIndividual& ind) {
    std::map<std::size_t, LayerGeneData> result;
    for (std::size_t l = 0; l < ind.topology.layers.size(); ++l) {
        std::string lp = "layer_" + std::to_string(l);
        LayerGeneData data;
        data.output_size = ind.topology.layers[l].output_size;
        data.activation  = ind.topology.layers[l].activation;
        auto wg = ind.genome.get_group(lp + "_weights");
        auto bg = ind.genome.get_group(lp + "_biases");
        auto ag = ind.genome.get_group(lp + "_activations");
        for (auto& g : wg) data.weights.push_back(g.value);
        for (auto& g : bg) data.biases.push_back(g.value);
        for (auto& g : ag) data.activations_per_node.push_back(g.value);
        result[l] = std::move(data);
    }
    return result;
}

void restore_layer_genes(MlpIndividual& ind,
                          const std::map<std::size_t, LayerGeneData>& saved,
                          std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::size_t prev = ind.topology.input_size;
    ind.genome = StructuredGenome{};
    for (std::size_t l = 0; l < ind.topology.layers.size(); ++l) {
        const auto& layer = ind.topology.layers[l];
        std::string lp = "layer_" + std::to_string(l);
        std::size_t n_weights = prev * layer.output_size;
        std::size_t n_nodes   = layer.output_size;
        auto it = saved.find(l);
        // Weights
        for (std::size_t i = 0; i < n_weights; ++i) {
            float v = (it != saved.end() && i < it->second.weights.size())
                ? it->second.weights[i] : dist(rng);
            ind.genome.add_gene(lp + "_weights", "w" + std::to_string(i),
                                v, evolve::GeneConfig{});
        }
        // Biases
        for (std::size_t i = 0; i < n_nodes; ++i) {
            float v = (it != saved.end() && i < it->second.biases.size())
                ? it->second.biases[i] : dist(rng);
            ind.genome.add_gene(lp + "_biases", "b" + std::to_string(i),
                                v, evolve::GeneConfig{});
        }
        // Per-node activations
        for (std::size_t i = 0; i < n_nodes; ++i) {
            float v = (it != saved.end() && i < it->second.activations_per_node.size())
                ? it->second.activations_per_node[i]
                : static_cast<float>(layer.activation);
            ind.genome.add_gene(lp + "_activations", "a" + std::to_string(i),
                                v, evolve::GeneConfig{});
        }
        prev = layer.output_size;
    }
}

} // namespace

void rebuild_genome(MlpIndividual& ind, std::mt19937* rng) {
    std::mt19937 local_rng(0);
    std::mt19937& r = rng ? *rng : local_rng;
    auto saved = save_layer_genes(ind);
    restore_layer_genes(ind, saved, r);
}

std::size_t count_weight_genes(const neuralnet::NetworkTopology& topo) {
    std::size_t total = 0;
    std::size_t prev = topo.input_size;
    for (const auto& layer : topo.layers) {
        total += prev * layer.output_size;  // weights
        total += layer.output_size;          // biases
        total += layer.output_size;          // per-node activations
        prev = layer.output_size;
    }
    return total;
}

void add_node(MlpIndividual& ind, std::mt19937& rng) {
    auto n_hidden = ind.topology.layers.size() - 1;
    if (n_hidden == 0) return;
    std::uniform_int_distribution<std::size_t> pick(0, n_hidden - 1);
    ind.topology.layers[pick(rng)].output_size++;
    auto saved = save_layer_genes(ind);
    restore_layer_genes(ind, saved, rng);
}

void remove_node(MlpIndividual& ind, std::mt19937& rng) {
    auto n_hidden = ind.topology.layers.size() - 1;
    if (n_hidden == 0) return;
    std::uniform_int_distribution<std::size_t> pick(0, n_hidden - 1);
    std::size_t l = pick(rng);
    if (ind.topology.layers[l].output_size <= 1) return;
    ind.topology.layers[l].output_size--;
    auto saved = save_layer_genes(ind);
    restore_layer_genes(ind, saved, rng);
}

void add_layer(MlpIndividual& ind, std::mt19937& rng) {
    auto n_hidden = ind.topology.layers.size() - 1;
    std::uniform_int_distribution<std::size_t> pos_dist(0, n_hidden);
    std::size_t pos = pos_dist(rng);
    // New layer size = average of neighbours
    std::size_t prev_size = (pos == 0) ? ind.topology.input_size
                                       : ind.topology.layers[pos - 1].output_size;
    std::size_t next_size = ind.topology.layers[pos].output_size;
    std::size_t new_size = std::max(std::size_t{1}, (prev_size + next_size) / 2);
    neuralnet::LayerDef new_layer;
    new_layer.output_size = new_size;
    new_layer.activation  = ind.topology.layers[pos].activation;
    // Save old genes with remapped layer indices
    auto old_saved = save_layer_genes(ind);
    std::map<std::size_t, LayerGeneData> remapped;
    for (auto& [k, v] : old_saved) {
        remapped[k < pos ? k : k + 1] = v;
    }
    ind.topology.layers.insert(ind.topology.layers.begin() + pos, new_layer);
    restore_layer_genes(ind, remapped, rng);
}

void remove_layer(MlpIndividual& ind, std::mt19937& rng) {
    auto n_hidden = ind.topology.layers.size() - 1;
    if (n_hidden <= 1) return;
    std::uniform_int_distribution<std::size_t> pick(0, n_hidden - 1);
    std::size_t pos = pick(rng);
    auto old_saved = save_layer_genes(ind);
    std::map<std::size_t, LayerGeneData> remapped;
    for (auto& [k, v] : old_saved) {
        if (k == pos) continue;
        remapped[k < pos ? k : k - 1] = v;
    }
    ind.topology.layers.erase(ind.topology.layers.begin() + pos);
    restore_layer_genes(ind, remapped, rng);
}

void apply_topology_mutations(MlpIndividual& ind, float add_node_chance,
                               float remove_node_chance, float add_layer_chance,
                               float remove_layer_chance, std::mt19937& rng) {
    std::uniform_real_distribution<float> chance(0.0f, 1.0f);
    if (chance(rng) < add_layer_chance)    add_layer(ind, rng);
    if (chance(rng) < remove_layer_chance) remove_layer(ind, rng);
    if (chance(rng) < add_node_chance)     add_node(ind, rng);
    if (chance(rng) < remove_node_chance)  remove_node(ind, rng);
}

} // namespace evolve
```

**Note:** The `save_layer_genes` / `restore_layer_genes` helpers use `StructuredGenome` group/gene APIs. Check `libs/evolve/include/evolve/structured_genome.h` to verify the exact method names (`get_group`, `add_gene`, `GeneConfig`) — adjust if they differ.

- [ ] **Step 4: Build and run tests**

```bash
cmake --build build && ctest --test-dir build -R evolve_mlp_tests --output-on-failure
```
Expected: all 6 topology mutation tests pass.

- [ ] **Step 5: Commit**

```bash
git add libs/evolve-mlp/include/evolve-mlp/topology_mutations.h libs/evolve-mlp/src/topology_mutations.cpp libs/evolve-mlp/tests/topology_mutations_test.cpp
git commit -m "feat(evolve-mlp): add topology mutation operators (moved from neuroflyer)"
```

---

## Task 5: `MlpPopulation<Blob>` — core evolution (no lineage yet)

**Files:**
- Create: `libs/evolve-mlp/include/evolve-mlp/mlp_population.h`
- Modify: `libs/evolve-mlp/src/mlp_population.cpp`
- Create: `libs/evolve-mlp/tests/mlp_population_test.cpp`

- [ ] **Step 1: Write failing tests for core population behavior**

Create `libs/evolve-mlp/tests/mlp_population_test.cpp`:

```cpp
#include <evolve-mlp/mlp_population.h>
#include <evolve-mlp/topology_mutations.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <random>

using namespace evolve;

static EvolutionConfig small_config() {
    EvolutionConfig c;
    c.population_size = 8;
    c.elitism_count = 2;
    c.tournament_size = 3;
    c.add_node_chance = 0.0f;
    c.remove_node_chance = 0.0f;
    c.add_layer_chance = 0.0f;
    c.remove_layer_chance = 0.0f;
    return c;
}

TEST(MlpPopulation, CreateRandomAllIdsAssigned) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);
    for (const auto& ind : pop.individuals()) {
        EXPECT_NE(ind.id, kNoId);
    }
    EXPECT_EQ(pop.individuals().size(), std::size_t{8});
}

TEST(MlpPopulation, AllIdsUnique) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);
    std::vector<IndividualId> ids;
    for (const auto& ind : pop.individuals()) ids.push_back(ind.id);
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(std::unique(ids.begin(), ids.end()), ids.end());
}

TEST(MlpPopulation, AdvanceElitesKeepIds) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);

    // Give top 2 the highest fitness so they become elites
    auto& inds = pop.individuals();
    for (std::size_t i = 0; i < inds.size(); ++i)
        inds[i].fitness = static_cast<float>(inds.size() - i);

    std::sort(inds.begin(), inds.end(),
        [](const auto& a, const auto& b){ return a.fitness > b.fitness; });
    IndividualId elite0 = inds[0].id;
    IndividualId elite1 = inds[1].id;

    pop.advance(rng);

    std::vector<IndividualId> next_ids;
    for (const auto& ind : pop.individuals()) next_ids.push_back(ind.id);
    EXPECT_NE(std::find(next_ids.begin(), next_ids.end(), elite0), next_ids.end());
    EXPECT_NE(std::find(next_ids.begin(), next_ids.end(), elite1), next_ids.end());
}

TEST(MlpPopulation, AdvanceChildrenGetNewIds) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);

    std::vector<IndividualId> before_ids;
    for (const auto& ind : pop.individuals()) before_ids.push_back(ind.id);

    // Set uniform fitness (no clear elites except first 2)
    for (auto& ind : pop.individuals()) ind.fitness = 1.0f;
    pop.advance(rng);

    // New non-elite children should have IDs not seen before
    auto& after = pop.individuals();
    int new_id_count = 0;
    for (const auto& ind : after) {
        if (std::find(before_ids.begin(), before_ids.end(), ind.id)
            == before_ids.end()) {
            new_id_count++;
        }
    }
    // 8 total - 2 elites = 6 children with new IDs
    EXPECT_EQ(new_id_count, 6);
}

TEST(MlpPopulation, SetConfigChangesElitismCount) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);

    // Give all unique fitness values
    for (std::size_t i = 0; i < pop.individuals().size(); ++i)
        pop.individuals()[i].fitness = static_cast<float>(i);

    std::sort(pop.individuals().begin(), pop.individuals().end(),
        [](const auto& a, const auto& b){ return a.fitness > b.fitness; });
    IndividualId top = pop.individuals()[0].id;
    IndividualId second = pop.individuals()[1].id;
    IndividualId third = pop.individuals()[2].id;

    // Change to 3 elites
    auto cfg = small_config();
    cfg.elitism_count = 3;
    pop.set_config(cfg);
    pop.advance(rng);

    std::vector<IndividualId> ids;
    for (const auto& ind : pop.individuals()) ids.push_back(ind.id);
    EXPECT_NE(std::find(ids.begin(), ids.end(), top),    ids.end());
    EXPECT_NE(std::find(ids.begin(), ids.end(), second), ids.end());
    EXPECT_NE(std::find(ids.begin(), ids.end(), third),  ids.end());
}

TEST(MlpPopulation, SeedFromCreatesCorrectSize) {
    std::mt19937 rng(42);
    auto pop_src = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);
    const auto& seed = pop_src.individuals()[0];

    auto cfg = small_config();
    cfg.population_size = 5;
    auto pop = MlpPopulation<>::seed_from(seed, 5, cfg, rng);
    EXPECT_EQ(pop.individuals().size(), std::size_t{5});
    for (const auto& ind : pop.individuals()) {
        EXPECT_NE(ind.id, kNoId);
        EXPECT_EQ(ind.topology.input_size, std::size_t{3});
    }
}

TEST(MlpPopulation, AdoptAssignsIdsToUntracked) {
    std::mt19937 rng(42);
    // Create individuals with kNoId
    std::vector<MlpIndividual> raw;
    for (int i = 0; i < 4; ++i) {
        MlpIndividual ind;
        ind.topology.input_size = 2;
        neuralnet::LayerDef l; l.output_size = 3; l.activation = neuralnet::Activation::Tanh;
        ind.topology.layers.push_back(l);
        neuralnet::LayerDef out; out.output_size = 1; out.activation = neuralnet::Activation::Tanh;
        ind.topology.layers.push_back(out);
        rebuild_genome(ind, &rng);
        raw.push_back(std::move(ind));
    }

    auto cfg = small_config();
    cfg.population_size = 4;
    auto pop = MlpPopulation<>::adopt(std::move(raw), cfg, rng);
    for (const auto& ind : pop.individuals()) {
        EXPECT_NE(ind.id, kNoId);
    }
}
```

- [ ] **Step 2: Create `mlp_population.h`**

Create `libs/evolve-mlp/include/evolve-mlp/mlp_population.h`:

```cpp
#pragma once
#include <evolve-mlp/evolution_config.h>
#include <evolve-mlp/individual.h>
#include <evolve-mlp/topology_mutations.h>
#include <evolve/lineage_tracker.h>
#include <evolve/structured_genome.h>
#include <random>
#include <span>
#include <unordered_map>
#include <vector>

namespace evolve {

template <typename Blob = std::monostate>
class MlpPopulation {
public:
    static MlpPopulation create_random(
        std::size_t input_size,
        std::vector<std::size_t> hidden_layers,
        std::size_t output_size,
        EvolutionConfig config,
        std::mt19937& rng);

    /// Seed entire population from one individual (with mutations).
    static MlpPopulation seed_from(
        const MlpIndividual& seed,
        std::size_t population_size,
        EvolutionConfig config,
        std::mt19937& rng);

    /// Create a population from a pre-existing vector of individuals.
    /// Individuals with kNoId get fresh IDs assigned.
    /// Individuals with existing IDs are recognized as lineage continuations.
    static MlpPopulation adopt(
        std::vector<MlpIndividual> individuals,
        EvolutionConfig config,
        std::mt19937& rng);

    [[nodiscard]] std::span<MlpIndividual>       individuals();
    [[nodiscard]] std::span<const MlpIndividual> individuals() const;

    void advance(std::mt19937& rng);

    void              set_config(const EvolutionConfig& config);
    [[nodiscard]] const EvolutionConfig& config() const { return config_; }

    /// Store a blob for an individual (associated with lineage graph node).
    void set_blob(IndividualId id, Blob blob);

    /// Query the MRCA tree for a set of individual IDs.
    [[nodiscard]] MlpLineageTree<Blob> get_tree(
        const std::vector<IndividualId>& tips) const;

    void set_auto_prune(bool enabled);

    [[nodiscard]] std::size_t generation() const { return generation_; }

private:
    std::vector<MlpIndividual> individuals_;
    std::unordered_map<IndividualId, neuralnet::NetworkTopology> topology_store_;
    LineageTracker<Blob> tracker_;
    EvolutionConfig config_;
    uint64_t next_id_ = 1;
    std::size_t generation_ = 0;

    IndividualId assign_id() { return next_id_++; }
    void register_individual(MlpIndividual& ind);
    void sync_topology_store();
};

} // namespace evolve

#include <evolve-mlp/mlp_population.inl>
```

- [ ] **Step 3: Create `mlp_population.inl` with template implementation**

Create `libs/evolve-mlp/include/evolve-mlp/mlp_population.inl`:

```cpp
#pragma once
// Included by mlp_population.h — template implementations

#include <algorithm>
#include <cassert>

namespace evolve {

template <typename Blob>
void MlpPopulation<Blob>::register_individual(MlpIndividual& ind) {
    if (ind.id == kNoId) ind.id = assign_id();
    topology_store_[ind.id] = ind.topology;
}

template <typename Blob>
MlpPopulation<Blob> MlpPopulation<Blob>::create_random(
    std::size_t input_size,
    std::vector<std::size_t> hidden_layers,
    std::size_t output_size,
    EvolutionConfig config,
    std::mt19937& rng)
{
    MlpPopulation pop;
    pop.config_ = config;
    pop.individuals_.reserve(config.population_size);
    std::uniform_real_distribution<float> w(-0.3f, 0.3f);
    for (std::size_t i = 0; i < config.population_size; ++i) {
        MlpIndividual ind;
        ind.topology.input_size = input_size;
        for (auto h : hidden_layers) {
            neuralnet::LayerDef l; l.output_size = h;
            l.activation = neuralnet::Activation::Tanh;
            ind.topology.layers.push_back(l);
        }
        neuralnet::LayerDef out; out.output_size = output_size;
        out.activation = neuralnet::Activation::Tanh;
        ind.topology.layers.push_back(out);
        rebuild_genome(ind, &rng);
        pop.register_individual(ind);
        pop.individuals_.push_back(std::move(ind));
    }
    // Record as first generation (no parents)
    std::vector<IndividualId> ids;
    for (const auto& ind : pop.individuals_) ids.push_back(ind.id);
    pop.tracker_.record_generation(0, ids, {});
    return pop;
}

template <typename Blob>
MlpPopulation<Blob> MlpPopulation<Blob>::seed_from(
    const MlpIndividual& seed,
    std::size_t population_size,
    EvolutionConfig config,
    std::mt19937& rng)
{
    MlpPopulation pop;
    pop.config_ = config;
    pop.individuals_.reserve(population_size);
    MlpIndividual first = seed;
    if (first.id == kNoId) first.id = pop.assign_id();
    pop.topology_store_[first.id] = first.topology;
    pop.individuals_.push_back(first);
    for (std::size_t i = 1; i < population_size; ++i) {
        MlpIndividual ind = seed;
        ind.id = pop.assign_id();
        mutate(ind.genome, rng);
        apply_topology_mutations(ind, config.add_node_chance,
            config.remove_node_chance, config.add_layer_chance,
            config.remove_layer_chance, rng);
        pop.topology_store_[ind.id] = ind.topology;
        pop.individuals_.push_back(std::move(ind));
    }
    std::vector<IndividualId> ids;
    for (const auto& ind : pop.individuals_) ids.push_back(ind.id);
    pop.tracker_.record_generation(0, ids, {});
    return pop;
}

template <typename Blob>
MlpPopulation<Blob> MlpPopulation<Blob>::adopt(
    std::vector<MlpIndividual> individuals,
    EvolutionConfig config,
    std::mt19937& rng)
{
    MlpPopulation pop;
    pop.config_ = config;
    pop.individuals_ = std::move(individuals);
    // Fill to population_size with mutations if needed
    while (pop.individuals_.size() < config.population_size &&
           !pop.individuals_.empty()) {
        auto ind = pop.individuals_[pop.individuals_.size() %
                                    pop.individuals_.size()];
        ind.id = pop.assign_id();
        mutate(ind.genome, rng);
        pop.individuals_.push_back(std::move(ind));
    }
    pop.individuals_.resize(config.population_size);
    for (auto& ind : pop.individuals_) pop.register_individual(ind);
    std::vector<IndividualId> ids;
    for (const auto& ind : pop.individuals_) ids.push_back(ind.id);
    pop.tracker_.record_generation(0, ids, {});
    return pop;
}

template <typename Blob>
std::span<MlpIndividual> MlpPopulation<Blob>::individuals() {
    return {individuals_.data(), individuals_.size()};
}

template <typename Blob>
std::span<const MlpIndividual> MlpPopulation<Blob>::individuals() const {
    return {individuals_.data(), individuals_.size()};
}

template <typename Blob>
void MlpPopulation<Blob>::advance(std::mt19937& rng) {
    ++generation_;

    // Sort by fitness descending
    std::sort(individuals_.begin(), individuals_.end(),
        [](const MlpIndividual& a, const MlpIndividual& b) {
            return a.fitness > b.fitness;
        });

    std::vector<MlpIndividual> next;
    next.reserve(config_.population_size);
    std::unordered_map<IndividualId, std::vector<IndividualId>> parent_map;

    // Elites: carry forward unchanged (same ID, no new edge)
    for (std::size_t i = 0; i < config_.elitism_count && i < individuals_.size(); ++i) {
        next.push_back(individuals_[i]);
    }

    // Tournament selection + crossover + mutation
    std::uniform_int_distribution<std::size_t> idx_dist(0, individuals_.size() - 1);
    while (next.size() < config_.population_size) {
        // Tournament select parent A
        std::size_t best_a = idx_dist(rng);
        for (std::size_t t = 1; t < config_.tournament_size; ++t) {
            auto c = idx_dist(rng);
            if (individuals_[c].fitness > individuals_[best_a].fitness) best_a = c;
        }
        MlpIndividual child;
        bool crossed = false;
        // Try crossover with same-topology parent B
        for (int attempt = 0; attempt < 5; ++attempt) {
            std::size_t best_b = idx_dist(rng);
            for (std::size_t t = 1; t < config_.tournament_size; ++t) {
                auto c = idx_dist(rng);
                if (individuals_[c].fitness > individuals_[best_b].fitness) best_b = c;
            }
            if (best_b != best_a &&
                individuals_[best_a].topology.layers.size() ==
                    individuals_[best_b].topology.layers.size()) {
                child.topology = individuals_[best_a].topology;
                child.genome = crossover(individuals_[best_a].genome,
                                         individuals_[best_b].genome, rng);
                child.id = assign_id();
                parent_map[child.id] = {individuals_[best_a].id,
                                        individuals_[best_b].id};
                crossed = true;
                break;
            }
        }
        if (!crossed) {
            child.topology = individuals_[best_a].topology;
            child.genome   = individuals_[best_a].genome;
            child.id = assign_id();
            parent_map[child.id] = {individuals_[best_a].id};
        }
        mutate(child.genome, rng);
        apply_topology_mutations(child, config_.add_node_chance,
            config_.remove_node_chance, config_.add_layer_chance,
            config_.remove_layer_chance, rng);
        topology_store_[child.id] = child.topology;
        next.push_back(std::move(child));
    }

    individuals_ = std::move(next);

    // Record generation in lineage tracker
    std::vector<IndividualId> current_ids;
    for (const auto& ind : individuals_) current_ids.push_back(ind.id);
    tracker_.record_generation(static_cast<uint32_t>(generation_),
                                current_ids, parent_map);

    // Sync topology store: remove entries for pruned nodes
    sync_topology_store();
}

template <typename Blob>
void MlpPopulation<Blob>::sync_topology_store() {
    for (auto it = topology_store_.begin(); it != topology_store_.end(); ) {
        if (!tracker_.contains(it->first)) it = topology_store_.erase(it);
        else ++it;
    }
}

template <typename Blob>
void MlpPopulation<Blob>::set_config(const EvolutionConfig& config) {
    config_ = config;
}

template <typename Blob>
void MlpPopulation<Blob>::set_blob(IndividualId id, Blob blob) {
    tracker_.set_blob(id, std::move(blob));
}

template <typename Blob>
MlpLineageTree<Blob> MlpPopulation<Blob>::get_tree(
    const std::vector<IndividualId>& tips) const
{
    auto base = tracker_.get_tree(tips);
    MlpLineageTree<Blob> result;
    result.mrca = base.mrca;
    for (const auto& node : base.nodes) {
        MlpLineageNode<Blob> mlp_node;
        mlp_node.id         = node.id;
        mlp_node.generation = node.generation;
        mlp_node.blob       = node.blob;
        mlp_node.parent_ids = node.parent_ids;
        mlp_node.child_ids  = node.child_ids;
        auto tit = topology_store_.find(node.id);
        if (tit != topology_store_.end()) mlp_node.topology = tit->second;
        result.nodes.push_back(std::move(mlp_node));
    }
    return result;
}

template <typename Blob>
void MlpPopulation<Blob>::set_auto_prune(bool enabled) {
    tracker_.set_auto_prune(enabled);
}

} // namespace evolve
```

Also empty out `libs/evolve-mlp/src/mlp_population.cpp` (it's now header-only via `.inl`):
```cpp
#include <evolve-mlp/mlp_population.h>
// Template implementation is in mlp_population.inl
```

- [ ] **Step 4: Check structured_genome API for `mutate` and `crossover` free functions**

```bash
grep -n "^void mutate\|^Genome crossover\|^StructuredGenome crossover\|mutate(" libs/evolve/include/evolve/structured_genome.h | head -10
```
Note the exact function names and adjust the `advance()` calls (`mutate(ind.genome, rng)` and `crossover(...)`) to match.

- [ ] **Step 5: Build and run tests**

```bash
cmake --build build && ctest --test-dir build -R evolve_mlp_tests --output-on-failure
```
Expected: all population tests pass.

- [ ] **Step 6: Commit**

```bash
git add libs/evolve-mlp/include/evolve-mlp/ libs/evolve-mlp/src/mlp_population.cpp
git commit -m "feat(evolve-mlp): implement MlpPopulation<Blob> with ID tracking and lineage"
```

---

## Task 6: Integrate lineage tests into `mlp_population_test.cpp`

**Files:**
- Modify: `libs/evolve-mlp/tests/mlp_population_test.cpp`

- [ ] **Step 1: Add lineage tests to `mlp_population_test.cpp`**

Append to the existing test file:

```cpp
TEST(MlpPopulation, LineageTreeContainsEliteAncestor) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);
    pop.set_auto_prune(false);

    // Make first individual win
    pop.individuals()[0].fitness = 100.0f;
    IndividualId winner_id = pop.individuals()[0].id;
    pop.advance(rng);

    // Winner is elite — should appear in lineage tree
    auto tree = pop.get_tree({winner_id});
    ASSERT_FALSE(tree.nodes.empty());
    bool found = std::any_of(tree.nodes.begin(), tree.nodes.end(),
        [winner_id](const auto& n){ return n.id == winner_id; });
    EXPECT_TRUE(found);
}

TEST(MlpPopulation, BlobAvailableViaGetTree) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<std::string>::create_random(3, {4}, 2, small_config(), rng);
    pop.set_auto_prune(false);

    IndividualId id = pop.individuals()[0].id;
    pop.set_blob(id, "tagged");
    pop.individuals()[0].fitness = 100.0f;  // keep it alive
    pop.advance(rng);

    auto tree = pop.get_tree({id});
    auto it = std::find_if(tree.nodes.begin(), tree.nodes.end(),
        [id](const auto& n){ return n.id == id; });
    ASSERT_NE(it, tree.nodes.end());
    ASSERT_TRUE(it->blob.has_value());
    EXPECT_EQ(*it->blob, "tagged");
}

TEST(MlpPopulation, TopologyAvailableInTree) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);
    pop.set_auto_prune(false);

    pop.individuals()[0].fitness = 100.0f;
    IndividualId id = pop.individuals()[0].id;
    auto topo_before = pop.individuals()[0].topology;
    pop.advance(rng);

    auto tree = pop.get_tree({id});
    auto it = std::find_if(tree.nodes.begin(), tree.nodes.end(),
        [id](const auto& n){ return n.id == id; });
    ASSERT_NE(it, tree.nodes.end());
    EXPECT_EQ(it->topology.input_size, topo_before.input_size);
    EXPECT_EQ(it->topology.layers.size(), topo_before.layers.size());
}

TEST(MlpPopulation, SetAutoPruneFalsePreservesFullHistory) {
    std::mt19937 rng(42);
    auto pop = MlpPopulation<>::create_random(3, {4}, 2, small_config(), rng);
    pop.set_auto_prune(false);

    // Record first gen IDs
    std::vector<IndividualId> gen1_ids;
    for (const auto& ind : pop.individuals()) gen1_ids.push_back(ind.id);

    // All low fitness — none become elites
    for (auto& ind : pop.individuals()) ind.fitness = 1.0f;
    pop.advance(rng);
    for (auto& ind : pop.individuals()) ind.fitness = 1.0f;
    pop.advance(rng);

    // With auto_prune off, gen1 nodes should still be in ancestor tree of current gen
    std::vector<IndividualId> current_ids;
    for (const auto& ind : pop.individuals()) current_ids.push_back(ind.id);
    auto tree = pop.get_tree(current_ids);

    bool found_gen1 = false;
    for (const auto& node : tree.nodes) {
        if (std::find(gen1_ids.begin(), gen1_ids.end(), node.id) != gen1_ids.end()) {
            found_gen1 = true; break;
        }
    }
    EXPECT_TRUE(found_gen1);
}
```

- [ ] **Step 2: Build and run tests**

```bash
cmake --build build && ctest --test-dir build -R evolve_mlp_tests --output-on-failure
```
Expected: all tests pass.

- [ ] **Step 3: Commit**

```bash
git add libs/evolve-mlp/tests/mlp_population_test.cpp
git commit -m "test(evolve-mlp): add lineage integration tests for MlpPopulation"
```

---

## Task 7: Update neuroflyer CMakeLists

**Files:**
- Modify: `neuroflyer/CMakeLists.txt`
- Modify: `neuroflyer/tests/CMakeLists.txt`

- [ ] **Step 1: Add `evolve-mlp` to neuroflyer executable**

In `neuroflyer/CMakeLists.txt`:
1. Add `src/engine/mlp_population_bridge.cpp` is not needed — just update `target_link_libraries`:

```cmake
target_link_libraries(neuroflyer PRIVATE
    neuralnet neuralnet-ui evolve evolve-mlp SDL2::SDL2 SDL2_image::SDL2_image imgui nlohmann_json::nlohmann_json project_warnings
)
```

2. Remove `src/engine/mrca_tracker.cpp` from `add_executable(neuroflyer ...)` sources list.

- [ ] **Step 2: Update `neuroflyer/tests/CMakeLists.txt`**

1. Remove `mrca_tracker_test.cpp` from `target_sources`
2. Remove `../src/engine/mrca_tracker.cpp` from sources
3. Add `evolve-mlp` to `target_link_libraries`

- [ ] **Step 3: Verify CMake configures**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug 2>&1 | grep -i error | head -10
```
Expected: no errors (files still exist, just not linked yet).

- [ ] **Step 4: Commit**

```bash
git add neuroflyer/CMakeLists.txt neuroflyer/tests/CMakeLists.txt
git commit -m "build(neuroflyer): add evolve-mlp dependency, remove mrca_tracker from build"
```

---

## Task 8: Replace `neuroflyer::Individual` with `evolve::MlpIndividual`

**Files:**
- Modify: `neuroflyer/include/neuroflyer/evolution.h`
- Modify: `neuroflyer/src/engine/evolution.cpp`

- [ ] **Step 1: Update `neuroflyer/include/neuroflyer/evolution.h`**

Remove: `struct Individual { ... }`, `EvolutionConfig`, `add_node/remove_node/add_layer/remove_layer` declarations, `apply_mutations`, `create_population`, `evolve_population`, `create_population_from_snapshot`.

Keep (updating signatures to use `evolve::MlpIndividual`):

```cpp
#pragma once
#include <evolve-mlp/individual.h>
#include <evolve-mlp/evolution_config.h>
#include <evolve-mlp/topology_mutations.h>
#include <neuralnet/network.h>
#include <neuroflyer/snapshot.h>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace neuroflyer {

/// Per-generation histogram of (hidden_layer_count, total_hidden_nodes) pairs.
struct StructuralHistogram {
    std::map<std::pair<int,int>, int> bins;
};

/// Build a StructuredGenome skeleton from a ShipDesign + NetworkTopology.
[[nodiscard]] evolve::StructuredGenome build_genome_skeleton(
    const ShipDesign& design,
    const neuralnet::NetworkTopology& topology);

/// Create a random MlpIndividual from a ShipDesign + hidden layer sizes.
[[nodiscard]] evolve::MlpIndividual make_individual(
    const ShipDesign& design,
    const std::vector<std::size_t>& hidden_layers,
    std::mt19937& rng);

/// Build a usable Network from an individual's topology + weight genes.
[[nodiscard]] neuralnet::Network build_network(
    const evolve::MlpIndividual& ind);

/// Get the effective ShipDesign from an individual's sensor genes.
[[nodiscard]] ShipDesign effective_ship_design(
    const evolve::MlpIndividual& ind);

/// Hash an individual's weights (used for display/identification only).
[[nodiscard]] uint32_t individual_hash(const evolve::MlpIndividual& ind);

/// Check if two individuals have the same topology.
[[nodiscard]] bool same_topology(const evolve::MlpIndividual& a,
                                  const evolve::MlpIndividual& b);

/// Create a random Snapshot from a ShipDesign + hidden layer sizes.
[[nodiscard]] Snapshot create_random_snapshot(
    const std::string& name,
    const ShipDesign& design,
    const std::vector<std::size_t>& hidden_layers,
    std::mt19937& rng);

/// Extract the best individual from a population as a Snapshot.
[[nodiscard]] Snapshot best_as_snapshot(
    const std::string& name,
    const std::vector<evolve::MlpIndividual>& population,
    const ShipDesign& design,
    uint32_t generation);

/// Convert a Snapshot to an MlpIndividual.
[[nodiscard]] evolve::MlpIndividual snapshot_to_individual(
    const Snapshot& snap);

/// Seed population from a Snapshot (returns a plain vector, not an MlpPopulation).
/// Used only when constructing an MlpPopulation via adopt().
[[nodiscard]] std::vector<evolve::MlpIndividual> make_population_from_snapshot(
    const Snapshot& snapshot,
    std::size_t population_size,
    const evolve::EvolutionConfig& config,
    std::mt19937& rng);

} // namespace neuroflyer
```

- [ ] **Step 2: Update `neuroflyer/src/engine/evolution.cpp`**

Remove implementations of: `Individual::from_design`, `Individual::random`, `Individual::build_network`, `Individual::effective_ship_design`, all topology mutation functions, `create_population`, `evolve_population`, `create_population_from_snapshot`.

Keep and update: `build_genome_skeleton`, `make_individual`, `build_network`, `effective_ship_design`, `individual_hash`, `same_topology`, `create_random_snapshot`, `best_as_snapshot`, `snapshot_to_individual`, `make_population_from_snapshot`.

Rename/update method signatures to free functions using `evolve::MlpIndividual`.

- [ ] **Step 3: Build to get all compilation errors**

```bash
cmake --build build 2>&1 | grep "error:" | grep -v "^In " | head -30
```
This lists all files that still reference the old `Individual` type. Fix them one by one in the next step.

- [ ] **Step 4: Fix all remaining Individual usages**

Files that need `#include <evolve-mlp/individual.h>` and type updates:
- `neuroflyer/include/neuroflyer/app_state.h` — `std::vector<Individual>` → `std::vector<evolve::MlpIndividual>`
- `neuroflyer/include/neuroflyer/screens/game/fly_session.h` — see Task 9
- `neuroflyer/include/neuroflyer/ui/screens/arena_game_screen.h` — see Task 10

For any file that calls `ind.build_network()`, change to `neuroflyer::build_network(ind)`.
For any file that calls `Individual::from_design(...)`, change to `neuroflyer::make_individual(...)`.
For any file that calls `ind.effective_ship_design()`, change to `neuroflyer::effective_ship_design(ind)`.

- [ ] **Step 5: Build successfully**

```bash
cmake --build build 2>&1 | grep "error:" | head -10
```
Expected: no errors.

- [ ] **Step 6: Run existing tests**

```bash
ctest --test-dir build --output-on-failure
```
Expected: all tests pass (MrcaTracker tests will be deleted in Task 13, for now they just won't be compiled).

- [ ] **Step 7: Commit**

```bash
git add neuroflyer/include/neuroflyer/evolution.h neuroflyer/src/engine/evolution.cpp
git commit -m "refactor(neuroflyer): replace Individual struct with evolve::MlpIndividual"
```

---

## Task 9: Migrate `FlySessionState` to `MlpPopulation<ShipDesign>`

**Files:**
- Modify: `neuroflyer/include/neuroflyer/screens/game/fly_session.h`
- Modify: `neuroflyer/src/ui/screens/game/fly_session_screen.cpp`

- [ ] **Step 1: Update `fly_session.h`**

```cpp
#pragma once
#include <evolve-mlp/mlp_population.h>
#include <neuroflyer/app_state.h>
#include <neuroflyer/evolution.h>
#include <neuroflyer/game.h>
#include <neuroflyer/renderer.h>
#include <neuroflyer/ship_design.h>
#include <neuroflyer/snapshot.h>
#include <neuralnet/network.h>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace neuroflyer {

struct FlySessionState {
    bool initialized = false;

    enum class Phase { Running, Evolving, HeadlessRunning, HeadlessEvolving };
    Phase phase = Phase::Running;

    std::size_t generation = 0;
    int ticks_per_frame = 1;
    bool needs_reset = false;

    // Population (optional — initialized in initialize_session)
    std::optional<evolve::MlpPopulation<ShipDesign>> population;

    std::vector<GameSession> sessions;
    std::vector<neuralnet::Network> networks;
    std::vector<std::vector<float>> recurrent_states;
    std::vector<std::vector<float>> last_inputs;

    // Input/output sizes
    std::size_t input_size = 0;
    std::size_t output_size = 5;
    std::size_t mem_slots = 0;

    // Tracking
    std::vector<GenStats> gen_history;
    std::vector<StructuralHistogram> structural_history;

    // Rendering
    ViewMode view = ViewMode::Swarm;

    // Headless
    int headless_remaining = 0;
    int headless_total = 0;
    bool headless_overlay_drawn = false;
    std::vector<GenStats> headless_stats;

    uint32_t level_seed = 0;
    float game_w = 0.0f;
    float game_h = 0.0f;

    ShipDesign ship_design;
    std::string active_genome_dir;

    FlySessionState() = default;
    void reset();
};

FlySessionState& get_fly_session_state();

} // namespace neuroflyer
```

- [ ] **Step 2: Update `fly_session_screen.cpp`**

**Remove `record_mrca()` function entirely** — lineage is now tracked automatically by `population->advance()`.

**Update `do_evolution()`:**

```cpp
void do_evolution(FlySessionState& s, AppState& state) {
    auto& pop = *s.population;

    // Assign fitness from sessions
    for (std::size_t i = 0; i < s.sessions.size(); ++i) {
        pop.individuals()[i].fitness = s.sessions[i].score();
    }

    float avg = 0.0f, best = 0.0f;
    for (const auto& ind : pop.individuals()) {
        avg += ind.fitness;
        best = std::max(best, ind.fitness);
    }
    avg /= static_cast<float>(pop.individuals().size());

    float variance = 0.0f;
    for (const auto& ind : pop.individuals()) {
        float diff = ind.fitness - avg;
        variance += diff * diff;
    }
    float stddev = std::sqrt(variance / static_cast<float>(pop.individuals().size()));

    s.gen_history.push_back({s.generation, best, avg, stddev});

    // Structural histogram
    {
        StructuralHistogram hist;
        for (const auto& ind : pop.individuals()) {
            int layer_count = 0, node_count = 0;
            if (ind.topology.layers.size() > 1) {
                layer_count = static_cast<int>(ind.topology.layers.size()) - 1;
                for (std::size_t li = 0; li < ind.topology.layers.size() - 1; ++li)
                    node_count += static_cast<int>(ind.topology.layers[li].output_size);
            }
            hist.bins[{layer_count, node_count}]++;
        }
        s.structural_history.push_back(std::move(hist));
        if (s.structural_history.size() > 10000)
            s.structural_history.erase(s.structural_history.begin());
    }

    std::cout << "[Gen " << s.generation << "] Best: " << static_cast<int>(best)
              << " Avg: " << static_cast<int>(avg)
              << " Stddev: " << static_cast<int>(stddev) << "\n";

    pop.advance(state.rng);  // advance() records lineage automatically
    maybe_autosave(s, state);
}
```

**Update `initialize_session()` — remove MrcaTracker init, create MlpPopulation:**

Replace the section that creates the population and initializes `mrca_tracker`:

```cpp
// Build EvolutionConfig from state
evolve::EvolutionConfig evo_cfg;
evo_cfg.population_size = state.config.population_size;
evo_cfg.elitism_count   = state.config.elitism_count;
// (other fields use defaults matching neuroflyer::EvolutionConfig defaults)

if (!state.pending_population.empty()) {
    s.ship_design = state.pending_ship_design;
    state.pending_ship_design = ShipDesign{};
    auto raw = std::move(state.pending_population);
    state.pending_population.clear();
    s.population = evolve::MlpPopulation<ShipDesign>::adopt(
        std::move(raw), evo_cfg, state.rng);
} else if (!active_genome_dir.empty()) {
    // load from snapshot as before, then seed_from
    // (existing snapshot loading logic, replacing create_population_from_snapshot call)
    s.population = evolve::MlpPopulation<ShipDesign>::seed_from(
        snapshot_to_individual(snap), evo_cfg.population_size, evo_cfg, state.rng);
} else {
    s.population = evolve::MlpPopulation<ShipDesign>::create_random(
        s.input_size, {12, 12}, s.output_size, evo_cfg, state.rng);
}
```

Also update `rebuild_sessions()` to iterate `s.population->individuals()`:
```cpp
for (auto& ind : s.population->individuals()) {
    s.networks.push_back(build_network(ind));
}
```

- [ ] **Step 3: Build and fix remaining errors**

```bash
cmake --build build 2>&1 | grep "error:" | head -20
```
Fix any remaining references to the old API.

- [ ] **Step 4: Run tests**

```bash
ctest --test-dir build --output-on-failure
```
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add neuroflyer/include/neuroflyer/screens/game/fly_session.h neuroflyer/src/ui/screens/game/fly_session_screen.cpp
git commit -m "refactor(neuroflyer): migrate FlySessionState to MlpPopulation<ShipDesign>"
```

---

## Task 10: Migrate `ArenaGameScreen` to `MlpPopulation<ShipDesign>`

**Files:**
- Modify: `neuroflyer/include/neuroflyer/ui/screens/arena_game_screen.h`
- Modify: `neuroflyer/src/ui/screens/arena/arena_game_screen.cpp`

- [ ] **Step 1: Update `arena_game_screen.h`**

Replace `std::vector<Individual> population_` and `EvolutionConfig evo_config_` with:

```cpp
#include <evolve-mlp/mlp_population.h>
// ...
std::optional<evolve::MlpPopulation<ShipDesign>> population_;
```

Remove `EvolutionConfig evo_config_` (config now lives inside population).

- [ ] **Step 2: Update `arena_game_screen.cpp`**

In `initialize()`, replace:
```cpp
// OLD:
evo_config_.population_size = pop_size;
population_ = create_population(input_size, {12, 12}, output_size, evo_config_, state.rng);
// OR:
population_ = std::move(state.pending_population);
```

With:
```cpp
// NEW:
evolve::EvolutionConfig evo_cfg;
evo_cfg.population_size = pop_size;

if (!state.pending_population.empty()) {
    ship_design_ = state.pending_ship_design;
    state.pending_ship_design = ShipDesign{};
    auto raw = std::move(state.pending_population);
    state.pending_population.clear();
    // Fill/truncate to pop_size
    while (raw.size() < pop_size) raw.push_back(raw[raw.size() % raw.size()]);
    raw.resize(pop_size);
    population_ = evolve::MlpPopulation<ShipDesign>::adopt(std::move(raw), evo_cfg, state.rng);
} else {
    ship_design_ = create_legacy_ship_design(4);
    std::size_t input_size = compute_input_size(ship_design_);
    std::size_t output_size = action_count + ship_design_.memory_slots;
    population_ = evolve::MlpPopulation<ShipDesign>::create_random(
        input_size, {12, 12}, output_size, evo_cfg, state.rng);
}
```

In `do_arena_evolution()`, replace:
```cpp
// OLD:
population_ = evolve_population(population_, evo_config_, state.rng);
// NEW:
population_->advance(state.rng);
```

Update network rebuilding and any `population_[i]` access to use `population_->individuals()[i]`.

- [ ] **Step 3: Build and fix errors**

```bash
cmake --build build 2>&1 | grep "error:" | head -20
```

- [ ] **Step 4: Commit**

```bash
git add neuroflyer/include/neuroflyer/ui/screens/arena_game_screen.h neuroflyer/src/ui/screens/arena/arena_game_screen.cpp
git commit -m "refactor(neuroflyer): migrate ArenaGameScreen to MlpPopulation<ShipDesign>"
```

---

## Task 11: Update `AppState.pending_population`

**Files:**
- Modify: `neuroflyer/include/neuroflyer/app_state.h`

- [ ] **Step 1: Update `app_state.h`**

Change:
```cpp
// OLD:
std::vector<Individual> pending_population;
// NEW:
std::vector<evolve::MlpIndividual> pending_population;
```

Add include at top:
```cpp
#include <evolve-mlp/individual.h>
```

- [ ] **Step 2: Find and fix all sites that set `pending_population`**

```bash
grep -rn "pending_population" neuroflyer/src/ neuroflyer/include/ | grep -v "^Binary"
```

Update each site — the population building logic that previously called `create_population(...)` or `create_population_from_snapshot(...)` now either sets a `vector<MlpIndividual>` of raw individuals, or builds an `MlpPopulation` and moves it directly into the fly session. Since `adopt()` handles the vector, `pending_population` as `vector<MlpIndividual>` is correct.

- [ ] **Step 3: Build and test**

```bash
cmake --build build && ctest --test-dir build --output-on-failure
```

- [ ] **Step 4: Commit**

```bash
git add neuroflyer/include/neuroflyer/app_state.h
git commit -m "refactor(neuroflyer): pending_population is now vector<MlpIndividual>"
```

---

## Task 12: Migrate `genome_manager` MRCA → `get_tree()`

**Files:**
- Modify: `neuroflyer/include/neuroflyer/genome_manager.h`
- Modify: `neuroflyer/src/engine/genome_manager.cpp`
- Modify: call site in `fly_session_screen.cpp`

- [ ] **Step 1: Update `genome_manager.h` signature**

Replace:
```cpp
// OLD:
void save_elite_variants_with_mrca(
    const std::string& genome_dir,
    const std::string& training_parent,
    const MrcaTracker& tracker,
    const std::vector<std::size_t>& elite_slots,
    const std::vector<uint32_t>& individual_ids,
    std::vector<Snapshot>& snapshots);
```

With:
```cpp
// NEW:
#include <evolve-mlp/individual.h>

void save_elite_variants_with_mrca(
    const std::string& genome_dir,
    const std::string& training_parent,
    const evolve::MlpLineageTree<ShipDesign>& tree,
    std::vector<Snapshot>& snapshots);
```

Remove `#include <neuroflyer/mrca_tracker.h>` from genome_manager.h.

- [ ] **Step 2: Update `genome_manager.cpp`**

The new function receives a pre-computed `MlpLineageTree<ShipDesign>`. Rewrite `save_elite_variants_with_mrca`:

```cpp
void save_elite_variants_with_mrca(
    const std::string& genome_dir,
    const std::string& training_parent,
    const evolve::MlpLineageTree<ShipDesign>& tree,
    std::vector<Snapshot>& snapshots)
{
    if (snapshots.size() <= 1) {
        for (auto& snap : snapshots) {
            snap.parent_name = training_parent;
            save_variant(genome_dir, snap);
        }
        return;
    }

    if (tree.nodes.empty()) {
        for (auto& snap : snapshots) {
            snap.parent_name = training_parent;
            save_variant(genome_dir, snap);
        }
        return;
    }

    // Build map: id -> snapshot index (for leaf matching)
    // Snapshots are matched by name to tree leaf nodes that have blobs
    // The blob is ShipDesign — use tree node id to match snapshot
    // Caller sets blobs with same IndividualId used in snapshot
    std::unordered_map<evolve::IndividualId, std::size_t> id_to_snap;
    // Snapshots must carry individual IDs — add id field to Snapshot,
    // OR match by position. See Step 3 for the matching strategy.

    // Assign names to tree nodes
    std::unordered_map<evolve::IndividualId, std::string> node_names;
    std::unordered_map<uint32_t, int> gen_counter;

    // Leaves = nodes with no child_ids (tips of the queried tree)
    for (const auto& node : tree.nodes) {
        if (node.child_ids.empty()) {
            // This is a leaf — match to snapshot by blob (blob = ShipDesign)
            // Caller should set blob before calling get_tree
        }
    }
    // ... (see full implementation note below)
}
```

**Implementation note:** The clearest approach is to add an `individual_id` field to `Snapshot` so the save path can match leaf nodes to snapshots by ID. Alternatively, the caller passes snapshots in the same order as the tips vector passed to `get_tree()`. The simplest approach: leave a `// TODO: match by id` comment and match by snapshot name = the order of leaves in `tree.nodes` (since the game constructs them in the same order as tips). Implement whichever matches the call site in fly_session_screen.cpp.

Read the existing `save_elite_variants_with_mrca` call site (in fly_session_screen.cpp) to determine the exact matching strategy, then implement accordingly.

- [ ] **Step 3: Update call site in `fly_session_screen.cpp`**

Find the call site (search for `save_elite_variants_with_mrca`). Replace the call from:
```cpp
// OLD:
save_elite_variants_with_mrca(genome_dir, training_parent, s.mrca_tracker,
                               elite_slots, individual_ids, snapshots);
```

With:
```cpp
// NEW:
// Set blobs for each elite individual (so tree has topology data for stubs)
for (std::size_t i = 0; i < snapshots.size(); ++i) {
    s.population->set_blob(elite_ids[i], s.ship_design);
}
auto tree = s.population->get_tree(elite_ids);
save_elite_variants_with_mrca(genome_dir, training_parent, tree, snapshots);
```

- [ ] **Step 4: Build and test**

```bash
cmake --build build && ctest --test-dir build --output-on-failure
```

- [ ] **Step 5: Commit**

```bash
git add neuroflyer/include/neuroflyer/genome_manager.h neuroflyer/src/engine/genome_manager.cpp neuroflyer/src/ui/screens/game/fly_session_screen.cpp
git commit -m "refactor(neuroflyer): genome_manager uses MlpLineageTree instead of MrcaTracker"
```

---

## Task 13: Delete `MrcaTracker`

**Files:**
- Delete: `neuroflyer/include/neuroflyer/mrca_tracker.h`
- Delete: `neuroflyer/src/engine/mrca_tracker.cpp`
- Delete: `neuroflyer/tests/mrca_tracker_test.cpp`

- [ ] **Step 1: Remove files**

```bash
rm neuroflyer/include/neuroflyer/mrca_tracker.h
rm neuroflyer/src/engine/mrca_tracker.cpp
rm neuroflyer/tests/mrca_tracker_test.cpp
```

- [ ] **Step 2: Verify no remaining includes**

```bash
grep -rn "mrca_tracker" neuroflyer/ --include="*.h" --include="*.cpp"
```
Expected: no results.

- [ ] **Step 3: Build and test**

```bash
cmake --build build && ctest --test-dir build --output-on-failure
```
Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "feat(neuroflyer): delete MrcaTracker — superseded by MlpPopulation<ShipDesign> lineage"
```

---

## Task 14: Full verification

- [ ] **Step 1: Clean build from scratch**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug && cmake --build build
```
Expected: zero errors, zero warnings treated as errors.

- [ ] **Step 2: Run all tests**

```bash
ctest --test-dir build --output-on-failure
```
Expected: all test suites pass — `evolve_tests`, `evolve_mlp_tests`, `neuroflyer_tests`.

- [ ] **Step 3: Remove topology mutations from neuroflyer/evolution.cpp**

Once the build is clean, the topology mutation functions (`add_node`, `remove_node`, `add_layer`, `remove_layer`, `rebuild_weight_genes`, `save_layer_genes`, `restore_layer_genes`) should be removed from `neuroflyer/src/engine/evolution.cpp` as they've moved to `evolve-mlp`. Verify they are no longer referenced in neuroflyer:

```bash
grep -rn "add_node\|remove_node\|add_layer\|remove_layer" neuroflyer/src/ neuroflyer/include/ | grep -v "evolve::"
```
Expected: no results (all calls now use `evolve::` prefix or go through `advance()`).

- [ ] **Step 4: Final test run**

```bash
ctest --test-dir build --output-on-failure
```
Expected: all green.

- [ ] **Step 5: Final commit**

```bash
git add -A
git commit -m "refactor: complete MlpPopulation + LineageTracker extraction from neuroflyer

- libs/evolve gains LineageTracker<Blob> (generic ancestry graph, no neuralnet dep)
- New libs/evolve-mlp bridges evolve + neuralnet: MlpPopulation<Blob>, EvolutionConfig,
  topology mutations (add/remove node/layer)
- NeuroFlyer migrates from hand-rolled evolve_population() + MrcaTracker to
  MlpPopulation<ShipDesign> — lineage tracked automatically on every advance()
- MrcaTracker deleted"
```
