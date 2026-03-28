# Evolve / Neuralnet Decoupling — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decouple the evolve and neuralnet libraries so evolve is a standalone, domain-agnostic graph evolution library with zero external dependencies.

**Architecture:** Graph genome types (`NodeGene`, `ConnectionGene`, `GraphGenome`, `NodeRole`) move from neuralnet into evolve as templates parameterized on a user-defined `Props` struct. A `NeatPolicy<Props>` callback struct lets consumers provide domain-specific behavior (init nodes, merge during crossover, mutate properties). Neural-net-specific mutations move from evolve into neuralnet. The dependency flips: neuralnet depends on evolve instead of vice versa.

**Tech Stack:** C++20, CMake, GoogleTest. Templates with `.inl` files for implementation separation.

**Spec:** `docs/superpowers/specs/2026-03-22-evolve-neuralnet-decoupling-design.md`

---

## File Map

### New Files (evolve)

| File | Responsibility |
|------|----------------|
| `libs/evolve/include/evolve/node_role.h` | `NodeRole` enum (moved from neuralnet) |
| `libs/evolve/include/evolve/graph_gene.h` | `NodeGene<Props>`, `ConnectionGene`, `GraphGenome<Props>`, `EmptyProps` |
| `libs/evolve/include/evolve/neat_policy.h` | `NeatPolicy<Props>`, `default_neat_policy()` |
| `libs/evolve/include/evolve/neat_operators.inl` | Template implementations for NEAT operators |
| `libs/evolve/include/evolve/neat_population.inl` | Template implementation for `NeatPopulation<Props>` |

### New Files (neuralnet)

| File | Responsibility |
|------|----------------|
| `libs/neuralnet/include/neuralnet/neural_node_props.h` | `NeuralNodeProps`, `NeuralGenome`, `NeuralNodeGene`, `NeuralIndividual` aliases |
| `libs/neuralnet/include/neuralnet/neural_neat_policy.h` | `NeuralMutationConfig`, `make_neural_neat_policy()`, standalone mutation functions |
| `libs/neuralnet/src/neural_neat_policy.cpp` | Implementation of neural mutation operators + policy factory |

### Modified Files

| File | Nature of Change |
|------|-----------------|
| `libs/evolve/include/evolve/neat_operators.h` | Remove neuralnet includes, template declarations, split config structs |
| `libs/evolve/include/evolve/neat_population.h` | Remove neuralnet includes, template `NeatPopulation<Props>` |
| `libs/evolve/CMakeLists.txt` | Remove neuralnet dependency, remove `neat_operators.cpp` and `neat_population.cpp` from sources |
| `libs/neuralnet/include/neuralnet/node_types.h` | Remove `NodeRole` and `NodeGene` (moved to evolve), keep `NodeType` and `Activation` |
| `libs/neuralnet/include/neuralnet/graph_network.h` | Use `NeuralGenome` alias |
| `libs/neuralnet/src/graph_network.cpp` | Access props via `node.props.*` |
| `libs/neuralnet/include/neuralnet/serialization.h` | Include path update (transitively via `graph_network.h`) |
| `libs/neuralnet/src/serialization.cpp` | Access props via `node.props.*`, `evolve::NodeRole` namespace |
| `libs/neuralnet/CMakeLists.txt` | Add evolve dependency, add `neural_neat_policy.cpp` source, remove `graph_genome.cpp` |
| `libs/evolve/tests/neat_operators_test.cpp` | Use `NeuralNodeProps`, updated APIs |
| `libs/evolve/tests/neat_population_test.cpp` | Use `NeuralNodeProps`, policy parameter |
| `libs/evolve/tests/CMakeLists.txt` | Add neuralnet dependency for tests |
| `libs/neuralnet/tests/graph_genome_test.cpp` | Use evolve types with `NeuralNodeProps` |
| `libs/neuralnet/tests/graph_network_test.cpp` | Use `NeuralGenome`, `.props.*` access |
| `libs/neuralnet/tests/serialization_v2_test.cpp` | Use `NeuralGenome`, `.props.*` access |
| `AntSim/include/antsim/training_engine.h` | Use templated evolve types, add type aliases |
| `AntSim/include/antsim/training_exercise.h` | Split mutation config |
| `AntSim/include/antsim/ant_brain.h` | Use `NeuralGenome` |
| `AntSim/src/ant_brain.cpp` | Use `NeuralGenome`, `.props.*` access |
| `AntSim/src/training_engine.cpp` | Construct policy, pass to population |
| `AntSim/src/training_exercises.cpp` | Add `neural_mutation_config` to exercise constructors |
| `AntSim/tests/ant_brain_test.cpp` | `neuralnet::NodeRole` → `evolve::NodeRole`, `NeuralGenome` types |
| `AntSim/tests/training_engine_test.cpp` | Config type updates, templated population types |
| `AntSim/tests/training_exercise_test.cpp` | Config type updates |

### Deleted Files

| File | Reason |
|------|--------|
| `libs/evolve/src/neat_operators.cpp` | Logic moves to `neat_operators.inl` (templates) + `neuralnet/neural_neat_policy.cpp` (domain ops) |
| `libs/evolve/src/neat_population.cpp` | Logic moves to `neat_population.inl` (template) |
| `libs/neuralnet/include/neuralnet/graph_genome.h` | Types move to `evolve/graph_gene.h` |
| `libs/neuralnet/src/graph_genome.cpp` | `create_minimal_genome` becomes template in evolve's `neat_operators.inl` |

---

## Task Breakdown

### Task 1: Create evolve's new generic type headers

These are new files with no dependencies on neuralnet. The foundation for everything else.

**Files:**
- Create: `libs/evolve/include/evolve/node_role.h`
- Create: `libs/evolve/include/evolve/graph_gene.h`
- Create: `libs/evolve/include/evolve/neat_policy.h`

- [ ] **Step 1: Create `node_role.h`**

```cpp
// libs/evolve/include/evolve/node_role.h
#pragma once
#include <cstdint>

namespace evolve {

enum class NodeRole : uint8_t {
    Input  = 0,
    Hidden = 1,
    Output = 2,
};

} // namespace evolve
```

- [ ] **Step 2: Create `graph_gene.h`**

```cpp
// libs/evolve/include/evolve/graph_gene.h
#pragma once
#include <evolve/node_role.h>
#include <cstdint>
#include <vector>

namespace evolve {

struct EmptyProps {};

template <typename Props = EmptyProps>
struct NodeGene {
    uint32_t id;
    NodeRole role;
    [[no_unique_address]] Props props;
};

struct ConnectionGene {
    uint32_t from_node;
    uint32_t to_node;
    float weight;
    bool enabled;
    uint32_t innovation;
};

template <typename Props = EmptyProps>
struct GraphGenome {
    std::vector<NodeGene<Props>> nodes;
    std::vector<ConnectionGene> connections;
};

} // namespace evolve
```

- [ ] **Step 3: Create `neat_policy.h`**

```cpp
// libs/evolve/include/evolve/neat_policy.h
#pragma once
#include <evolve/graph_gene.h>
#include <functional>
#include <random>
#include <stdexcept>

namespace evolve {

template <typename Props>
struct NeatPolicy {
    std::function<void(Props& props, std::mt19937& rng)> init_node_props;

    std::function<void(Props& child_props,
                       const Props& parent_a,
                       const Props& parent_b,
                       std::mt19937& rng)> merge_node_props;

    std::function<void(GraphGenome<Props>& genome, std::mt19937& rng)> mutate_properties;

    std::function<void(Props& props, std::mt19937& rng)> init_output_node_props;

    void validate() const {
        if (!init_node_props)
            throw std::invalid_argument("NeatPolicy: init_node_props callback is null");
        if (!merge_node_props)
            throw std::invalid_argument("NeatPolicy: merge_node_props callback is null");
        if (!mutate_properties)
            throw std::invalid_argument("NeatPolicy: mutate_properties callback is null");
        if (!init_output_node_props)
            throw std::invalid_argument("NeatPolicy: init_output_node_props callback is null");
    }
};

inline NeatPolicy<EmptyProps> default_neat_policy() {
    return {
        .init_node_props      = [](EmptyProps&, std::mt19937&) {},
        .merge_node_props     = [](EmptyProps&, const EmptyProps&, const EmptyProps&, std::mt19937&) {},
        .mutate_properties    = [](GraphGenome<>&, std::mt19937&) {},
        .init_output_node_props = [](EmptyProps&, std::mt19937&) {},
    };
}

} // namespace evolve
```

- [ ] **Step 4: Verify the build compiles (no consumers yet)**

Run: `cmake --build build --target evolve 2>&1 | tail -5`

These headers are not included by anything yet, so this just confirms the existing code still builds.

- [ ] **Step 5: Commit**

```bash
git add libs/evolve/include/evolve/node_role.h libs/evolve/include/evolve/graph_gene.h libs/evolve/include/evolve/neat_policy.h
git commit -m "feat(evolve): add generic graph genome types and NeatPolicy

New domain-agnostic foundation for NEAT graph evolution:
- NodeRole enum, NodeGene<Props>, ConnectionGene, GraphGenome<Props>
- NeatPolicy<Props> callback struct for domain-specific operations
- EmptyProps default for property-free graph evolution"
```

---

### Task 2: Create neuralnet's domain layer (`NeuralNodeProps` + `NeuralMutationConfig`)

The bridge types that neuralnet uses to parameterize evolve's generic templates.

**Files:**
- Create: `libs/neuralnet/include/neuralnet/neural_node_props.h`
- Create: `libs/neuralnet/include/neuralnet/neural_neat_policy.h`

- [ ] **Step 1: Create `neural_node_props.h`**

```cpp
// libs/neuralnet/include/neuralnet/neural_node_props.h
#pragma once
#include <neuralnet/activation.h>
#include <neuralnet/node_types.h>
#include <evolve/graph_gene.h>
#include <evolve/neat_policy.h>

namespace neuralnet {

struct NeuralNodeProps {
    Activation activation = Activation::ReLU;
    NodeType type = NodeType::Stateless;
    float bias = 0.0f;
    float tau = 1.0f;
};

using NeuralGenome    = evolve::GraphGenome<NeuralNodeProps>;
using NeuralNodeGene  = evolve::NodeGene<NeuralNodeProps>;
using NeuralIndividual = evolve::NeatIndividual<NeuralNodeProps>;

} // namespace neuralnet
```

Note: `NeuralIndividual` alias requires `NeatIndividual` to exist as a template. We'll forward-reference it; the actual inclusion happens when `neat_population.h` is rewritten in Task 4. For now, omit the `NeuralIndividual` alias — add it in Task 4.

Revised `neural_node_props.h` for this step:

```cpp
// libs/neuralnet/include/neuralnet/neural_node_props.h
#pragma once
#include <neuralnet/activation.h>
#include <neuralnet/node_types.h>
#include <evolve/graph_gene.h>

namespace neuralnet {

struct NeuralNodeProps {
    Activation activation = Activation::ReLU;
    NodeType type = NodeType::Stateless;
    float bias = 0.0f;
    float tau = 1.0f;
};

using NeuralGenome   = evolve::GraphGenome<NeuralNodeProps>;
using NeuralNodeGene = evolve::NodeGene<NeuralNodeProps>;

} // namespace neuralnet
```

- [ ] **Step 2: Create `neural_neat_policy.h` (declarations only)**

```cpp
// libs/neuralnet/include/neuralnet/neural_neat_policy.h
#pragma once
#include <neuralnet/neural_node_props.h>
#include <evolve/neat_policy.h>
#include <random>

namespace neuralnet {

struct NeuralMutationConfig {
    float bias_mutate_rate        = 0.40f;
    float bias_perturb_strength   = 0.2f;
    float tau_mutate_rate         = 0.20f;
    float tau_perturb_strength    = 0.1f;
    float tau_min                 = 0.1f;
    float tau_max                 = 100.0f;
    float node_type_mutate_rate   = 0.05f;
    float activation_mutate_rate  = 0.05f;
};

[[nodiscard]] evolve::NeatPolicy<NeuralNodeProps> make_neural_neat_policy(
    const NeuralMutationConfig& config,
    NodeType default_output_type = NodeType::Stateless,
    Activation default_output_activation = Activation::Tanh);

void mutate_biases(NeuralGenome& genome, const NeuralMutationConfig& config, std::mt19937& rng);
void mutate_tau(NeuralGenome& genome, const NeuralMutationConfig& config, std::mt19937& rng);
void mutate_node_types(NeuralGenome& genome, const NeuralMutationConfig& config, std::mt19937& rng);
void mutate_activations(NeuralGenome& genome, const NeuralMutationConfig& config, std::mt19937& rng);

} // namespace neuralnet
```

- [ ] **Step 3: Commit**

```bash
git add libs/neuralnet/include/neuralnet/neural_node_props.h libs/neuralnet/include/neuralnet/neural_neat_policy.h
git commit -m "feat(neuralnet): add NeuralNodeProps and NeuralMutationConfig

Domain-specific types for neural NEAT evolution:
- NeuralNodeProps: activation, type, bias, tau
- NeuralGenome/NeuralNodeGene type aliases
- NeuralMutationConfig: extracted neural-specific mutation rates
- Declarations for make_neural_neat_policy and mutation operators"
```

---

### Task 3: Rewrite `neat_operators.h` as generic templates + `.inl`

Convert the NEAT operators from concrete neuralnet types to templates over `Props`. Move neural-specific mutations out. This is the largest single task.

**Files:**
- Modify: `libs/evolve/include/evolve/neat_operators.h`
- Create: `libs/evolve/include/evolve/neat_operators.inl`
- Delete: `libs/evolve/src/neat_operators.cpp`

- [ ] **Step 1: Rewrite `neat_operators.h`**

Replace the entire file. The new version has template declarations, split config structs, and includes the `.inl`.

```cpp
// libs/evolve/include/evolve/neat_operators.h
#pragma once
#include <evolve/graph_gene.h>
#include <evolve/innovation.h>
#include <evolve/neat_policy.h>
#include <random>

namespace evolve {

struct NeatWeightConfig {
    float weight_mutate_rate      = 0.80f;
    float weight_perturb_rate     = 0.90f;
    float weight_perturb_strength = 0.3f;
    float weight_replace_range    = 2.0f;
};

struct NeatMutationConfig {
    NeatWeightConfig weights;
    float add_connection_rate     = 0.10f;
    float add_node_rate           = 0.03f;
    float disable_connection_rate = 0.02f;
};

struct SpeciationConfig {
    float compatibility_threshold = 3.0f;
    float c_excess    = 1.0f;
    float c_disjoint  = 1.0f;
    float c_weight    = 0.4f;
};

// --- Structural mutations ---

template <typename Props>
void mutate_weights(GraphGenome<Props>& genome, const NeatWeightConfig& config,
                    std::mt19937& rng);

template <typename Props>
void add_connection(GraphGenome<Props>& genome, InnovationCounter& counter,
                    std::mt19937& rng);

template <typename Props>
void add_node(GraphGenome<Props>& genome, InnovationCounter& counter,
              const NeatPolicy<Props>& policy, std::mt19937& rng);

template <typename Props>
void disable_connection(GraphGenome<Props>& genome, std::mt19937& rng);

// --- Composite ---

template <typename Props>
void mutate(GraphGenome<Props>& genome, InnovationCounter& counter,
            const NeatMutationConfig& config, const NeatPolicy<Props>& policy,
            std::mt19937& rng);

// --- Crossover & speciation ---

template <typename Props>
[[nodiscard]] GraphGenome<Props> crossover(
    const GraphGenome<Props>& fitter_parent,
    const GraphGenome<Props>& other_parent,
    const NeatPolicy<Props>& policy,
    std::mt19937& rng);

template <typename Props>
[[nodiscard]] float compatibility_distance(
    const GraphGenome<Props>& a,
    const GraphGenome<Props>& b,
    const SpeciationConfig& config);

// --- Genome factory ---

template <typename Props>
[[nodiscard]] GraphGenome<Props> create_minimal_genome(
    std::size_t num_inputs,
    std::size_t num_outputs,
    const NeatPolicy<Props>& policy,
    std::mt19937& rng);

} // namespace evolve

#include <evolve/neat_operators.inl>
```

- [ ] **Step 2: Create `neat_operators.inl`**

Port the logic from the old `neat_operators.cpp` + `graph_genome.cpp` into templates. Key changes from original:
- All `neuralnet::GraphGenome` → `GraphGenome<Props>`
- All `neuralnet::NodeGene` → `NodeGene<Props>`
- All `neuralnet::NodeRole` → `NodeRole` (now in evolve)
- `neuralnet::ConnectionGene` → `ConnectionGene` (now in evolve)
- `add_node`: calls `policy.init_node_props` instead of hardcoding activation/type/bias/tau
- `crossover`: calls `policy.merge_node_props` for matching nodes
- `mutate_biases`, `mutate_tau`, `mutate_node_types`, `mutate_activations` removed (moved to neuralnet)
- `mutate` composite: calls `mutate_weights`, structural mutations, then `policy.mutate_properties`
- `create_minimal_genome`: calls `policy.init_output_node_props` for output nodes
- `add_connection` no longer takes a config parameter (was unused)

The full `.inl` file is large (~300 lines). The implementer should port each function from `neat_operators.cpp`, replacing neuralnet types with evolve template types and substituting policy callbacks for hardcoded neural logic. Reference the current `neat_operators.cpp` and `graph_genome.cpp` for the exact algorithms.

Key function-by-function guidance:

**`mutate_weights`**: Same algorithm. Replace `NeatMutationConfig` with `NeatWeightConfig`. Access `genome.connections` (unchanged — `ConnectionGene` is the same).

**`add_connection`**: Same algorithm. Remove `config` parameter (was `/*config*/`). Replace `neuralnet::NodeRole::Input` with `NodeRole::Input`.

**`add_node`**: Same structure. Replace the hardcoded node construction block:
```cpp
// OLD (lines 142-157 of neat_operators.cpp)
constexpr std::array<neuralnet::Activation, 3> activations = { ... };
genome.nodes.push_back({ .id=new_id, .role=NodeRole::Hidden, .type=Stateless, .activation=..., .bias=0, .tau=1 });

// NEW
NodeGene<Props> new_node;
new_node.id = new_id;
new_node.role = NodeRole::Hidden;
policy.init_node_props(new_node.props, rng);
genome.nodes.push_back(new_node);
```

**`disable_connection`**: Same algorithm, no neuralnet types involved.

**`mutate` (composite)**: Remove calls to `mutate_biases`, `mutate_tau`, `mutate_node_types`, `mutate_activations`. Call `mutate_weights(genome, config.weights, rng)` (note: `config.weights` since `NeatMutationConfig` now nests `NeatWeightConfig`). Call `add_connection(genome, counter, rng)` without the old `config` argument. Add `policy.mutate_properties(genome, rng)` at the end.

**`crossover`**: Same innovation-alignment algorithm. For node inheritance when both parents have the node (lines 322-323 of current code), always delegate to the policy callback. The neural policy's `merge_node_props` will do the 50/50 whole-node pick internally, replicating current behavior:
```cpp
NodeGene<Props> child_node;
child_node.id = id;
child_node.role = fit_node.role;
policy.merge_node_props(child_node.props, fit_node.props, oth_node.props, rng);
child.nodes.push_back(child_node);
```

**`compatibility_distance`**: Same algorithm. Only touches `ConnectionGene` fields (innovation, weight) — no `Props` access needed.

**`create_minimal_genome`**: Port from `neuralnet/src/graph_genome.cpp`. Input nodes get default-constructed `Props{}`. Output nodes call `policy.init_output_node_props(node.props, rng)`. Connection weights uniform [-1, 1].

- [ ] **Step 3: Delete `libs/evolve/src/neat_operators.cpp`**

```bash
rm libs/evolve/src/neat_operators.cpp
```

- [ ] **Step 4: Update `libs/evolve/CMakeLists.txt`**

Remove `neat_operators.cpp` and `neat_population.cpp` from sources (we'll delete the population .cpp in Task 4 but remove it from CMake now). Remove `neuralnet` from dependencies.

```cmake
add_library(evolve STATIC
    src/genome.cpp
    src/population.cpp
    src/innovation.cpp
)
target_include_directories(evolve PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(evolve PRIVATE project_warnings)

add_subdirectory(tests)
```

- [ ] **Step 5: Build evolve library (only the library target)**

Run: `cmake --build build --target evolve 2>&1`

Expected: Success. **Important: only build `--target evolve` at this point.** The old `neat_population.h` still exists with neuralnet includes, and evolve no longer depends on neuralnet. A full build would fail until Task 4 rewrites `neat_population.h`. The library itself compiles because no `.cpp` file includes the stale header.

- [ ] **Step 6: Commit**

```bash
git add libs/evolve/include/evolve/neat_operators.h libs/evolve/include/evolve/neat_operators.inl libs/evolve/CMakeLists.txt
git rm libs/evolve/src/neat_operators.cpp
git commit -m "refactor(evolve): make NEAT operators generic templates

- neat_operators.h: template declarations over Props
- neat_operators.inl: template implementations
- Split NeatMutationConfig into NeatWeightConfig + structural rates
- Domain-specific mutations (bias, tau, activation, node_type) removed
- add_node uses policy.init_node_props callback
- crossover uses policy.merge_node_props callback
- create_minimal_genome moved here from neuralnet
- Removed neuralnet dependency from evolve"
```

---

### Task 4: Rewrite `neat_population.h` as generic template + `.inl`

**Files:**
- Modify: `libs/evolve/include/evolve/neat_population.h`
- Create: `libs/evolve/include/evolve/neat_population.inl`
- Delete: `libs/evolve/src/neat_population.cpp`

- [ ] **Step 1: Rewrite `neat_population.h`**

```cpp
// libs/evolve/include/evolve/neat_population.h
#pragma once
#include <evolve/innovation.h>
#include <evolve/neat_operators.h>

#include <cstdint>
#include <random>
#include <vector>

namespace evolve {

template <typename Props>
struct NeatIndividual {
    GraphGenome<Props> genome;
    float fitness = 0.0f;
    uint32_t species_id = 0;
};

struct NeatPopulationConfig {
    std::size_t population_size = 150;
    NeatMutationConfig mutation;
    SpeciationConfig speciation;
    std::size_t elitism_per_species = 1;
    float interspecies_mate_rate = 0.001f;
    std::size_t stagnation_limit = 15;
    std::size_t min_species_to_keep = 2;
};

template <typename Props>
class NeatPopulation {
public:
    NeatPopulation(std::size_t num_inputs, std::size_t num_outputs,
                   const NeatPopulationConfig& config,
                   const NeatPolicy<Props>& policy,
                   std::mt19937& rng);

    [[nodiscard]] std::vector<NeatIndividual<Props>>& individuals();
    [[nodiscard]] const std::vector<NeatIndividual<Props>>& individuals() const;
    void evolve(std::mt19937& rng);
    [[nodiscard]] std::size_t generation() const noexcept;
    [[nodiscard]] std::size_t num_species() const noexcept;
    [[nodiscard]] InnovationCounter& innovation_counter() noexcept;

private:
    struct SpeciesInfo {
        uint32_t id;
        GraphGenome<Props> representative;
        float best_fitness = 0.0f;
        std::size_t stagnation_count = 0;
    };

    void speciate();
    void eliminate_stagnant_species();

    NeatPopulationConfig config_;
    NeatPolicy<Props> policy_;
    std::vector<NeatIndividual<Props>> individuals_;
    std::vector<SpeciesInfo> species_;
    InnovationCounter innovation_counter_;
    std::size_t generation_ = 0;
    uint32_t next_species_id_ = 0;
};

} // namespace evolve

#include <evolve/neat_population.inl>
```

- [ ] **Step 2: Create `neat_population.inl`**

Port the logic from `neat_population.cpp`. Key changes:
- Constructor takes `NeatPolicy<Props>` instead of `NodeType`/`Activation`. Calls `policy_.validate()` at the top. Uses `create_minimal_genome<Props>(num_inputs, num_outputs, policy_, rng)` instead of `neuralnet::create_minimal_genome(...)`.
- `evolve()`: calls `crossover(...)` and `mutate(...)` with the policy parameter. Specifically:
  - Line 349-355 of current code: `child.genome = crossover(p1.genome, p2.genome, rng)` → `child.genome = crossover(p1.genome, p2.genome, policy_, rng)`
  - Line 363: `mutate(child.genome, innovation_counter_, config_.mutation, rng)` → `mutate(child.genome, innovation_counter_, config_.mutation, policy_, rng)`
- All `NeatIndividual` → `NeatIndividual<Props>`
- All `neuralnet::GraphGenome` → `GraphGenome<Props>`
- Store `policy_` as a member

- [ ] **Step 3: Delete `libs/evolve/src/neat_population.cpp`**

```bash
rm libs/evolve/src/neat_population.cpp
```

- [ ] **Step 4: Build evolve library**

Run: `cmake --build build --target evolve 2>&1`

Expected: Success (templates not yet instantiated).

- [ ] **Step 5: Commit**

```bash
git add libs/evolve/include/evolve/neat_population.h libs/evolve/include/evolve/neat_population.inl
git rm libs/evolve/src/neat_population.cpp
git commit -m "refactor(evolve): make NeatPopulation a generic template

- NeatPopulation<Props> parameterized on node properties
- NeatIndividual<Props> carries GraphGenome<Props>
- Constructor takes NeatPolicy<Props> instead of NodeType/Activation
- Policy validated on construction
- evolve() passes policy to crossover and mutate"
```

---

### Task 5: Implement `neural_neat_policy.cpp` (domain mutations + policy factory)

Move neural-specific mutation operators from old `neat_operators.cpp` into neuralnet. Implement the `make_neural_neat_policy` factory.

**Files:**
- Create: `libs/neuralnet/src/neural_neat_policy.cpp`
- Modify: `libs/neuralnet/CMakeLists.txt`

- [ ] **Step 1: Create `neural_neat_policy.cpp`**

Port `mutate_biases`, `mutate_tau`, `mutate_node_types`, `mutate_activations` from the old `evolve/src/neat_operators.cpp`. Changes:
- All `neuralnet::GraphGenome` → `NeuralGenome` (alias for `evolve::GraphGenome<NeuralNodeProps>`)
- All `neuralnet::NodeRole` → `evolve::NodeRole`
- All field access `node.bias` → `node.props.bias`, `node.tau` → `node.props.tau`, etc.
- All `NeatMutationConfig` → `NeuralMutationConfig`

Then implement `make_neural_neat_policy`:
- `init_node_props`: random activation from {ReLU, Sigmoid, Tanh}, type=Stateless, bias=0, tau=1.0
- `init_output_node_props`: use defaults from params, randomize tau in [0.5, 5.0] if CTRNN
- `merge_node_props`: whole-Props pick (50/50 from either parent) to replicate current behavior
- `mutate_properties`: calls all four `mutate_*` functions

- [ ] **Step 2: Update `libs/neuralnet/CMakeLists.txt`**

Add `neural_neat_policy.cpp` to sources, remove `graph_genome.cpp`, add evolve dependency:

```cmake
add_library(neuralnet STATIC
    src/activation.cpp
    src/layer.cpp
    src/network.cpp
    src/serialization.cpp
    src/graph_network.cpp
    src/neural_neat_policy.cpp
)
target_include_directories(neuralnet PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(neuralnet PUBLIC evolve PRIVATE project_warnings)

add_subdirectory(tests)
```

- [ ] **Step 3: Update `node_types.h`**

Remove `NodeRole` and `NodeGene` (moved to evolve). Keep `NodeType` and `Activation`:

```cpp
// libs/neuralnet/include/neuralnet/node_types.h
#pragma once
#include <cstdint>

namespace neuralnet {

enum class NodeType : uint8_t {
    Stateless = 0,
    CTRNN     = 1,
};

} // namespace neuralnet
```

Note: `Activation` is already in `activation.h`. We just remove the types that moved to evolve.

- [ ] **Step 4: Delete `graph_genome.h`**

```bash
rm libs/neuralnet/include/neuralnet/graph_genome.h
```

- [ ] **Step 5: Update `graph_network.h`**

Replace `#include <neuralnet/graph_genome.h>` with `#include <neuralnet/neural_node_props.h>`. Change the stored genome type:

Replace:
```cpp
#include <neuralnet/graph_genome.h>
```
With:
```cpp
#include <neuralnet/neural_node_props.h>
```

Replace all `GraphGenome` with `NeuralGenome` in the class declaration.

- [ ] **Step 6: Update `graph_network.cpp`**

Mechanical replacements throughout the file:
- `node.type` → `node.props.type`
- `node.activation` → `node.props.activation`
- `node.bias` → `node.props.bias`
- `node.tau` → `node.props.tau`
- `node.role` → `node.role` (stays the same — role is on `NodeGene`, not in Props)
- All unqualified `NodeRole::Input`, `NodeRole::Output`, `NodeRole::Hidden` → `evolve::NodeRole::Input`, etc. (there are ~5 occurrences: lines 28, 31, 68, 70, 142 of current source)
- Add `#include <evolve/node_role.h>` if not already transitively included

- [ ] **Step 7: Update `serialization.cpp`**

Same `.props.*` access changes plus namespace updates:
- In `load_versioned_graph`: `node.type` → `node.props.type`, `node.activation` → `node.props.activation`, `node.bias` → `node.props.bias`, `node.tau` → `node.props.tau`
- `static_cast<NodeRole>(...)` → `static_cast<evolve::NodeRole>(...)`
- `static_cast<NodeType>(...)` and `static_cast<Activation>(...)` stay as-is (still in neuralnet)
- In `save(GraphNetwork)`: same `.props.*` access changes for reads
- The `save()` CTRNN check `node.type == NodeType::CTRNN` → `node.props.type == NodeType::CTRNN`
- `serialization.h` includes chain: `serialization.h` → `graph_network.h` → `neural_node_props.h` → `evolve/graph_gene.h`. Verify this provides all needed types; may need to update `serialization.h` includes if the chain is broken.

- [ ] **Step 8: Build neuralnet**

Run: `cmake --build build --target neuralnet 2>&1`

Expected: Success.

- [ ] **Step 9: Commit**

```bash
git add libs/neuralnet/src/neural_neat_policy.cpp libs/neuralnet/include/neuralnet/neural_neat_policy.h libs/neuralnet/CMakeLists.txt libs/neuralnet/include/neuralnet/node_types.h libs/neuralnet/include/neuralnet/graph_network.h libs/neuralnet/src/graph_network.cpp libs/neuralnet/src/serialization.cpp libs/neuralnet/include/neuralnet/serialization.h
git rm libs/neuralnet/include/neuralnet/graph_genome.h libs/neuralnet/src/graph_genome.cpp
git commit -m "refactor(neuralnet): add neural policy, use evolve's generic types

- neural_neat_policy: mutate_biases/tau/node_types/activations moved from evolve
- make_neural_neat_policy factory creates domain-specific policy
- node_types.h: removed NodeRole and NodeGene (now in evolve)
- graph_network: uses NeuralGenome alias, .props.* access
- serialization: .props.* access, same binary format on disk
- Deleted graph_genome.h (types moved to evolve/graph_gene.h)"
```

---

### Task 6: Fix neuralnet tests

Update all neuralnet tests to use the new types.

**Files:**
- Modify: `libs/neuralnet/tests/graph_genome_test.cpp`
- Modify: `libs/neuralnet/tests/graph_network_test.cpp`
- Modify: `libs/neuralnet/tests/serialization_v2_test.cpp`

- [ ] **Step 1: Update `graph_genome_test.cpp`**

This file tests `NodeGene` fields and `create_minimal_genome`. Changes:
- `namespace nn = neuralnet;` stays, add `namespace ev = evolve;`
- `nn::NodeGene` → `nn::NeuralNodeGene` (or `ev::NodeGene<nn::NeuralNodeProps>`)
- `nn::GraphGenome` → `nn::NeuralGenome`
- `nn::NodeRole` → `ev::NodeRole`
- `nn::ConnectionGene` → `ev::ConnectionGene`
- Field access: `node.activation` → `node.props.activation`, etc.
- `nn::create_minimal_genome(n_in, n_out, type, act, rng)` → `ev::create_minimal_genome<nn::NeuralNodeProps>(n_in, n_out, policy, rng)` where `policy = nn::make_neural_neat_policy(config, type, act)`
- Add `#include <neuralnet/neural_neat_policy.h>` and `#include <evolve/neat_operators.h>`

- [ ] **Step 2: Update `graph_network_test.cpp`**

Mechanical changes:
- Genome/node construction uses `NeuralNodeProps` in `.props`
- `nn::NodeRole` → `ev::NodeRole`
- `nn::ConnectionGene` → `ev::ConnectionGene`
- `nn::NodeGene` construction → `nn::NeuralNodeGene` with `.props = {.activation=..., .type=..., .bias=..., .tau=...}`

- [ ] **Step 3: Update `serialization_v2_test.cpp`**

Same pattern as graph_network_test.

- [ ] **Step 4: Run neuralnet tests**

Run: `cmake --build build --target neuralnet_tests && ./build/libs/neuralnet/tests/neuralnet_tests`

Expected: All 52 tests pass.

- [ ] **Step 5: Commit**

```bash
git add libs/neuralnet/tests/graph_genome_test.cpp libs/neuralnet/tests/graph_network_test.cpp libs/neuralnet/tests/serialization_v2_test.cpp
git commit -m "test(neuralnet): update tests for evolve's generic graph types

All 52 tests pass with new type structure."
```

---

### Task 7: Fix evolve tests

Update evolve tests to use `NeuralNodeProps` and the new APIs. These tests link against neuralnet (they test neural-net-specific NEAT behavior).

**Files:**
- Modify: `libs/evolve/tests/neat_operators_test.cpp`
- Modify: `libs/evolve/tests/neat_population_test.cpp`
- Modify: `libs/evolve/tests/CMakeLists.txt`

- [ ] **Step 1: Update `libs/evolve/tests/CMakeLists.txt`**

Add neuralnet dependency:

```cmake
add_executable(evolve_tests)
target_sources(evolve_tests PRIVATE genome_test.cpp population_test.cpp innovation_test.cpp neat_operators_test.cpp neat_population_test.cpp)
target_link_libraries(evolve_tests PRIVATE evolve neuralnet GTest::gtest_main project_warnings)
gtest_discover_tests(evolve_tests)
```

- [ ] **Step 2: Update `neat_operators_test.cpp`**

This is the largest test file (~384 lines). Changes throughout:
- Add `#include <neuralnet/neural_node_props.h>` and `#include <neuralnet/neural_neat_policy.h>`
- `namespace nn = neuralnet;` stays, add `namespace ev = evolve;`
- All `nn::GraphGenome` → `nn::NeuralGenome`
- All `nn::NodeGene` → `nn::NeuralNodeGene`
- All `nn::NodeRole` → `ev::NodeRole`
- All `nn::ConnectionGene` → `ev::ConnectionGene`
- Field access: `.activation` → `.props.activation`, `.bias` → `.props.bias`, `.tau` → `.props.tau`, `.type` → `.props.type`
- `ev::NeatMutationConfig` loses neural fields. Tests that set `config.bias_mutate_rate` etc. need to create a `nn::NeuralMutationConfig` instead and use it where appropriate.
- `ev::mutate_biases(...)` → `nn::mutate_biases(...)` (moved to neuralnet)
- `ev::mutate_tau(...)` → `nn::mutate_tau(...)`
- `ev::mutate_node_types(...)` → `nn::mutate_node_types(...)`
- `ev::mutate_activations(...)` → `nn::mutate_activations(...)`
- `ev::add_node(genome, counter, rng)` → `ev::add_node(genome, counter, policy, rng)` — need to create a policy
- `ev::crossover(fitter, other, rng)` → `ev::crossover(fitter, other, policy, rng)`
- `ev::mutate(genome, counter, config, rng)` → `ev::mutate(genome, counter, config, policy, rng)`
- `ev::add_connection(genome, counter, config, rng)` → `ev::add_connection(genome, counter, rng)`
- `ev::create_minimal_genome<nn::NeuralNodeProps>(n_in, n_out, policy, rng)` for tests that used `nn::create_minimal_genome`
- Create a helper at the top of the test file:
```cpp
nn::NeuralMutationConfig default_neural_config() {
    return {};
}
ev::NeatPolicy<nn::NeuralNodeProps> default_neural_policy() {
    return nn::make_neural_neat_policy(default_neural_config());
}
```

- [ ] **Step 3: Update `neat_population_test.cpp`**

Similar changes:
- `ev::NeatPopulation` → `ev::NeatPopulation<nn::NeuralNodeProps>`
- `ev::NeatIndividual` → `ev::NeatIndividual<nn::NeuralNodeProps>`
- Constructor loses `NodeType`/`Activation`, gains policy parameter
- `ev::NeatMutationConfig` loses neural fields — tests that set neural rates need `nn::NeuralMutationConfig`
- Create policy via `nn::make_neural_neat_policy(...)`

- [ ] **Step 4: Run evolve tests**

Run: `cmake --build build --target evolve_tests && ./build/libs/evolve/tests/evolve_tests`

Expected: All tests pass.

- [ ] **Step 5: Commit**

```bash
git add libs/evolve/tests/neat_operators_test.cpp libs/evolve/tests/neat_population_test.cpp libs/evolve/tests/CMakeLists.txt
git commit -m "test(evolve): update NEAT tests for generic template APIs

Tests now use NeuralNodeProps and policy callbacks.
Neural-specific mutation tests call neuralnet functions directly."
```

---

### Task 8: Update AntSim

Migrate AntSim to the new types and APIs.

**Files:**
- Modify: `AntSim/include/antsim/training_exercise.h`
- Modify: `AntSim/include/antsim/training_engine.h`
- Modify: `AntSim/include/antsim/ant_brain.h`
- Modify: `AntSim/src/ant_brain.cpp`
- Modify: `AntSim/src/training_engine.cpp`
- Modify: `AntSim/src/training_exercises.cpp`
- Modify: `AntSim/tests/ant_brain_test.cpp`
- Modify: `AntSim/tests/training_engine_test.cpp`
- Modify: `AntSim/tests/training_exercise_test.cpp`

- [ ] **Step 1: Update `training_exercise.h`**

```cpp
// Replace:
#include <evolve/neat_operators.h>

// With:
#include <evolve/neat_operators.h>
#include <neuralnet/neural_neat_policy.h>
```

Change the config field:
```cpp
// Replace:
evolve::NeatMutationConfig mutation_config;

// With:
evolve::NeatMutationConfig mutation_config;
neuralnet::NeuralMutationConfig neural_mutation_config;
```

- [ ] **Step 2: Update `training_engine.h`**

Add type aliases and update all evolve type references:

```cpp
// Replace includes:
#include <neuralnet/graph_genome.h>
// With:
#include <neuralnet/neural_node_props.h>
```

Update type references:
- `evolve::NeatIndividual` → `evolve::NeatIndividual<neuralnet::NeuralNodeProps>`
- `evolve::NeatPopulation` → `evolve::NeatPopulation<neuralnet::NeuralNodeProps>`
- `neuralnet::GraphGenome` → `neuralnet::NeuralGenome`

Simplest approach: add aliases at the top of the `antsim` namespace:
```cpp
using NeatPop = evolve::NeatPopulation<neuralnet::NeuralNodeProps>;
using NeatInd = evolve::NeatIndividual<neuralnet::NeuralNodeProps>;
```

Then use `NeatInd` / `NeatPop` throughout the header.

- [ ] **Step 3: Update `ant_brain.h`**

```cpp
// Replace:
#include <neuralnet/graph_genome.h>
// With:
#include <neuralnet/neural_node_props.h>

// Replace function signatures:
[[nodiscard]] neuralnet::GraphGenome create_ant_genome(std::mt19937& rng);
// With:
[[nodiscard]] neuralnet::NeuralGenome create_ant_genome(std::mt19937& rng);

[[nodiscard]] std::unique_ptr<neuralnet::GraphNetwork> create_ant_brain(
    const neuralnet::GraphGenome& genome);
// With:
[[nodiscard]] std::unique_ptr<neuralnet::GraphNetwork> create_ant_brain(
    const neuralnet::NeuralGenome& genome);
```

- [ ] **Step 4: Update `ant_brain.cpp`**

Replace includes:
```cpp
#include <neuralnet/graph_genome.h>
#include <neuralnet/node_types.h>
// With:
#include <neuralnet/neural_node_props.h>
#include <neuralnet/neural_neat_policy.h>
```

Update `create_ant_genome` to use `create_minimal_genome` with a policy:
```cpp
neuralnet::NeuralGenome create_ant_genome(std::mt19937& rng) {
    auto policy = neuralnet::make_neural_neat_policy(
        neuralnet::NeuralMutationConfig{},
        neuralnet::NodeType::CTRNN,
        neuralnet::Activation::Tanh);
    return evolve::create_minimal_genome<neuralnet::NeuralNodeProps>(
        ANT_BRAIN_NUM_INPUTS, ANT_BRAIN_NUM_OUTPUTS, policy, rng);
}
```

Update any direct node field access to `.props.*`.

- [ ] **Step 5: Update `training_engine.cpp`**

Update the constructor to build a policy and pass it to `NeatPopulation`:
```cpp
// Build policy from exercise config
auto policy = neuralnet::make_neural_neat_policy(
    exercise_.neural_mutation_config,
    neuralnet::NodeType::CTRNN,
    neuralnet::Activation::Tanh);

population_ = std::make_unique<NeatPop>(
    ANT_BRAIN_NUM_INPUTS,
    ANT_BRAIN_NUM_OUTPUTS,
    pop_config,
    policy,
    rng_);
```

Update `evaluate_genome` signature: `const neuralnet::GraphGenome&` → `const neuralnet::NeuralGenome&`.

- [ ] **Step 6: Update `training_exercises.cpp`**

This file constructs `TrainingExercise` objects and sets `mutation_config` fields. Add `neural_mutation_config` initialization alongside existing `mutation_config` setup.

- [ ] **Step 7: Update AntSim test files**

**`ant_brain_test.cpp`:** `neuralnet::NodeRole::Input` → `evolve::NodeRole::Input`, `neuralnet::NodeRole::Output` → `evolve::NodeRole::Output`. `nn::GraphGenome` → `nn::NeuralGenome`. `nn::ConnectionGene` → `ev::ConnectionGene`. `nn::NodeGene` → `nn::NeuralNodeGene`. Add `namespace ev = evolve;` alias.

**`training_engine_test.cpp`:** `make_trivial_exercise()` may need `neural_mutation_config` field. Update `evolve::NeatIndividual` → `evolve::NeatIndividual<nn::NeuralNodeProps>` if referenced.

**`training_exercise_test.cpp`:** Similar config type updates.

- [ ] **Step 8: Build and test AntSim**

Run: `cmake --build build --target antsim_core 2>&1`

Then run AntSim tests:
Run: `cmake --build build --target antsim_tests && ./build/AntSim/tests/antsim_tests`

Expected: All tests pass.

- [ ] **Step 9: Commit**

```bash
git add AntSim/include/antsim/training_exercise.h AntSim/include/antsim/training_engine.h AntSim/include/antsim/ant_brain.h AntSim/src/ant_brain.cpp AntSim/src/training_engine.cpp AntSim/src/training_exercises.cpp AntSim/tests/ant_brain_test.cpp AntSim/tests/training_engine_test.cpp AntSim/tests/training_exercise_test.cpp
git commit -m "refactor(antsim): migrate to decoupled evolve/neuralnet types

- TrainingExercise: separate NeuralMutationConfig for domain rates
- TrainingEngine: uses templated NeatPopulation with policy
- AntBrain: uses NeuralGenome alias and policy-based genome creation
- All tests updated for new type paths"
```

---

### Task 9: Update CLAUDE.md docs and final verification

Update library documentation and do a full build + test pass.

**Files:**
- Modify: `libs/evolve/CLAUDE.md`
- Modify: `libs/evolve/README.md`
- Modify: `libs/neuralnet/CLAUDE.md`
- Modify: `libs/neuralnet/include/neuralnet/neural_node_props.h` (add `NeuralIndividual` alias)

- [ ] **Step 1: Add `NeuralIndividual` alias to `neural_node_props.h`**

Now that `NeatIndividual` template exists, add the alias:
```cpp
#include <evolve/neat_population.h>
// ...
using NeuralIndividual = evolve::NeatIndividual<NeuralNodeProps>;
```

- [ ] **Step 2: Update `libs/evolve/CLAUDE.md`**

Remove references to neuralnet dependency. Update NEAT examples to show templated usage. Update the NEAT operators table to remove neural-specific mutations.

- [ ] **Step 3: Update `libs/evolve/README.md`**

Same updates as CLAUDE.md.

- [ ] **Step 4: Update `libs/neuralnet/CLAUDE.md`**

Add section on `NeuralNodeProps` and `make_neural_neat_policy`. Update key headers table.

- [ ] **Step 5: Full build and test**

Run: `cmake --build build 2>&1 && ctest --test-dir build --output-on-failure`

Expected: All targets build. All tests pass (neuralnet, evolve, AntSim, NeuroFlyer, EcoSim).

- [ ] **Step 6: Verify NeuroFlyer and EcoSim still build (no changes needed)**

Run: `cmake --build build --target neuroflyer 2>&1`

Expected: Success with no modifications.

- [ ] **Step 7: Commit**

```bash
git add libs/neuralnet/include/neuralnet/neural_node_props.h libs/evolve/CLAUDE.md libs/evolve/README.md libs/neuralnet/CLAUDE.md
git commit -m "docs: update CLAUDE.md and README for decoupled architecture

evolve is now a standalone library with generic NEAT templates.
neuralnet provides NeuralNodeProps and policy for neural-net-specific evolution."
```
