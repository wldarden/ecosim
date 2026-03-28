# Evolve / Neuralnet Decoupling — Design Spec

**Date:** 2026-03-22
**Status:** Draft
**Scope:** `libs/evolve` and `libs/neuralnet` boundary restructuring

## Problem

The evolve library's NEAT subsystem is hardcoded against neuralnet types (`GraphGenome`, `NodeGene`, `NodeType`, `Activation`). This makes evolve unusable for any non-neural-net graph evolution use case — someone evolving circuit layouts, program graphs, or any other directed graph topology would be forced to depend on neuralnet despite having no use for neural network concepts.

The coupling runs in the wrong direction: evolutionary graph representation (nodes, connections, innovation numbers, roles) is a general-purpose evolution concept, but it currently lives in neuralnet. Meanwhile, domain-specific neural net mutations (activation functions, CTRNN time constants, node type toggling) live in evolve.

## Goals

1. Make evolve a **standalone library with zero external dependencies** — usable for any graph evolution task without importing neuralnet.
2. Move graph genome types (`GraphGenome`, `NodeGene`, `ConnectionGene`, `NodeRole`) into evolve as **generic, domain-agnostic** types.
3. Keep all neural-net-specific properties (`Activation`, `NodeType`, `bias`, `tau`) and their mutation operators in neuralnet.
4. Provide a **policy mechanism** so consumers can attach domain-specific node properties and tell evolve how to initialize, merge, and mutate them.
5. Preserve current behavior — AntSim, NeuroFlyer, and EcoSim continue to work with updated import paths.
6. Zero runtime performance cost on the hot path (weight mutation, compatibility distance, crossover connection alignment).

## Non-Goals

- Redesigning the basic GA subsystem (`Genome`, `Population`) — it's already domain-agnostic.
- Changing `GraphNetwork` runtime execution — it stays in neuralnet.
- Changing serialization — it stays in neuralnet (serializes concrete `NeuralNodeProps`).
- Adding new NEAT features (this is purely a boundary restructuring).
- Making `ConnectionGene` extensible — connection properties (`weight`, `enabled`, `innovation`) are universal to graph evolution.

---

## Design

### 1. Graph Genome Types Move to Evolve

These types are evolutionary data structures. They describe a genome's topology for crossover, speciation, and structural mutation. They belong in evolve.

#### 1.1 `NodeRole` Enum

```cpp
// evolve/node_role.h
namespace evolve {

enum class NodeRole : uint8_t {
    Input  = 0,  // Pass-through, receives external input
    Hidden = 1,  // Internal, created by structural mutation
    Output = 2,  // Produces external output
};

} // namespace evolve
```

This is graph topology — any input→output directed graph has this concept.

#### 1.2 `NodeGene<Props>` Template

```cpp
// evolve/graph_gene.h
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

`Props` is a user-defined struct carrying domain-specific node data. evolve never inspects it — it just copies, moves, and passes it to policy callbacks.

`ConnectionGene` is not templated. `weight`, `enabled`, and `innovation` are universal to NEAT graph evolution. If a future use case needs custom connection properties, that can be added later — but current evidence suggests connection-level customization isn't needed (weight is the universal edge parameter).

#### 1.3 `EmptyProps` Default

The `[[no_unique_address]]` attribute (C++20) ensures that when `Props` is `EmptyProps`, the member occupies zero bytes — `NodeGene<>` compiles to the same layout as a struct with just `id` and `role`. Without this attribute, an empty struct member would occupy at least 1 byte plus alignment padding. This supports use cases where nodes have no domain-specific properties.

#### 1.4 Known Limitation: `ConnectionGene` Not Extensible

`ConnectionGene` is deliberately not templated. All current use cases are served by `weight`, `enabled`, and `innovation`. If a future consumer needs custom per-connection properties (e.g., synapse types, component categories), this would require either templating `ConnectionGene` or introducing a second policy dimension. This is deferred as YAGNI.

### 2. Policy Mechanism

evolve's NEAT operators need domain-specific behavior at exactly four points. These are provided via a policy struct.

#### 2.1 `NeatPolicy<Props>`

```cpp
// evolve/neat_policy.h
namespace evolve {

template <typename Props>
struct NeatPolicy {
    // Called when add_node() creates a new hidden node.
    // Must fill in props for the new node.
    std::function<void(Props& props, std::mt19937& rng)> init_node_props;

    // Called during crossover when both parents have a node with the same ID.
    // Must produce child props from two parent props.
    std::function<void(Props& child_props,
                       const Props& parent_a,
                       const Props& parent_b,
                       std::mt19937& rng)> merge_node_props;

    // Called after structural mutations to apply domain-specific parameter mutations.
    // Operates on the full genome so it can iterate nodes/connections as needed.
    std::function<void(GraphGenome<Props>& genome, std::mt19937& rng)> mutate_properties;

    // Called when creating a minimal genome to initialize output node properties.
    std::function<void(Props& props, std::mt19937& rng)> init_output_node_props;
};

} // namespace evolve
```

**Why `std::function` and not a template parameter for the policy?**

- The policy callbacks fire on node-level operations (tens of calls per generation), not connection-level inner loops (thousands). The overhead of `std::function` indirection (~2-5ns per call) is unmeasurable against fitness evaluation times.
- Using `std::function` keeps `NeatPopulation` and operators as concrete template instantiations over `Props` only, not over `Props × PolicyType`. This avoids combinatorial template explosion.
- Consumers can use lambdas, function pointers, or bound methods — whatever is natural for their codebase.

#### 2.2 Default Policy for `EmptyProps`

evolve provides a default no-op policy for `EmptyProps`:

```cpp
namespace evolve {

inline NeatPolicy<EmptyProps> default_neat_policy() {
    return {
        .init_node_props    = [](EmptyProps&, std::mt19937&) {},
        .merge_node_props   = [](EmptyProps&, const EmptyProps&, const EmptyProps&, std::mt19937&) {},
        .mutate_properties  = [](GraphGenome<>&, std::mt19937&) {},
        .init_output_node_props = [](EmptyProps&, std::mt19937&) {},
    };
}

} // namespace evolve
```

This enables bare graph evolution with no domain-specific properties — useful for testing or simple topology-only evolution.

### 3. NEAT Operators Become Generic

#### 3.1 Structural Mutations (stay in evolve, become templated)

```cpp
// evolve/neat_operators.h
namespace evolve {

template <typename Props>
void add_connection(GraphGenome<Props>& genome, InnovationCounter& counter,
                    float rate, std::mt19937& rng);

template <typename Props>
void add_node(GraphGenome<Props>& genome, InnovationCounter& counter,
              const NeatPolicy<Props>& policy, std::mt19937& rng);

template <typename Props>
void disable_connection(GraphGenome<Props>& genome, std::mt19937& rng);
```

`add_node` is the key one — it calls `policy.init_node_props` to fill in the new hidden node's domain properties. `add_connection` and `disable_connection` don't need the policy (they only touch structural fields).

Note: `add_connection`'s signature changes from the current `(genome, counter, config, rng)` to `(genome, counter, rate, rng)`. The current `config` parameter is unused — the rate gating happens in the composite `mutate()` before calling `add_connection`. The new signature reflects the actual contract.

#### 3.2 Weight Mutation (stays in evolve)

```cpp
template <typename Props>
void mutate_weights(GraphGenome<Props>& genome, const NeatWeightConfig& config,
                    std::mt19937& rng);
```

Weight is a structural field on `ConnectionGene`. The mutation config covers rate, perturb vs. replace probability, and strength — all generic.

```cpp
struct NeatWeightConfig {
    float weight_mutate_rate      = 0.80f;
    float weight_perturb_rate     = 0.90f;
    float weight_perturb_strength = 0.3f;
    float weight_replace_range    = 2.0f;
};
```

#### 3.3 Composite Mutation

```cpp
template <typename Props>
void mutate(GraphGenome<Props>& genome, InnovationCounter& counter,
            const NeatMutationConfig& config, const NeatPolicy<Props>& policy,
            std::mt19937& rng);
```

This calls structural mutations, weight mutation, then `policy.mutate_properties()` for domain-specific parameter mutations. The composite config struct splits into generic and user-provided parts:

```cpp
struct NeatMutationConfig {
    NeatWeightConfig weights;
    float add_connection_rate     = 0.10f;
    float add_node_rate           = 0.03f;
    float disable_connection_rate = 0.02f;
    // Domain-specific mutation rates (bias, tau, activation, etc.)
    // are NOT here — they live in the consumer's policy/config.
};
```

#### 3.4 Crossover

```cpp
template <typename Props>
[[nodiscard]] GraphGenome<Props> crossover(
    const GraphGenome<Props>& fitter_parent,
    const GraphGenome<Props>& other_parent,
    const NeatPolicy<Props>& policy,
    std::mt19937& rng);
```

Innovation alignment logic (matching, disjoint, excess gene handling) is generic. When both parents share a node ID, `policy.merge_node_props` decides how to combine their domain properties.

**Behavioral note:** The current implementation does a whole-node pick (50/50 from one parent or the other). The `merge_node_props` callback enables per-field merging (e.g., take bias from parent A but activation from parent B), which is a superset of the current behavior. The neural policy's initial implementation should replicate the current whole-node pick to avoid behavioral changes during the refactor. Per-field merging can be explored later as an enhancement.

#### 3.5 Compatibility Distance

```cpp
template <typename Props>
[[nodiscard]] float compatibility_distance(
    const GraphGenome<Props>& a,
    const GraphGenome<Props>& b,
    const SpeciationConfig& config);
```

This only examines `innovation` and `weight` on connections — purely structural fields. `SpeciationConfig` stays as-is:

```cpp
struct SpeciationConfig {
    float compatibility_threshold = 3.0f;
    float c_excess    = 1.0f;
    float c_disjoint  = 1.0f;
    float c_weight    = 0.4f;
};
```

No domain-specific knowledge needed. A consumer who wants to include node property differences in the distance metric can do so by wrapping this function — but the default structural distance is sufficient for standard NEAT.

#### 3.6 `create_minimal_genome`

Moves from neuralnet into evolve:

```cpp
template <typename Props>
[[nodiscard]] GraphGenome<Props> create_minimal_genome(
    std::size_t num_inputs,
    std::size_t num_outputs,
    const NeatPolicy<Props>& policy,
    std::mt19937& rng);
```

Builds the fully-connected input→output skeleton. Input nodes get default-constructed `Props`. Output nodes get properties via `policy.init_output_node_props` — this is where domain-specific initialization happens (e.g., the neural policy randomizes tau for CTRNN output nodes in the range [0.5, 5.0], matching the current `create_minimal_genome` behavior). Connection weights are uniform random [-1, 1].

### 4. `NeatPopulation` Becomes Generic

```cpp
// evolve/neat_population.h
namespace evolve {

template <typename Props>
struct NeatIndividual {
    GraphGenome<Props> genome;
    float fitness = 0.0f;
    uint32_t species_id = 0;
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
    NeatPolicy<Props> policy_;
    NeatPopulationConfig config_;
    // ... same internal structure as today
};

} // namespace evolve
```

`NeatPopulationConfig` loses `NeatMutationConfig`'s neural-specific fields but is otherwise the same:

```cpp
struct NeatPopulationConfig {
    std::size_t population_size = 150;
    NeatMutationConfig mutation;
    SpeciationConfig speciation;
    std::size_t elitism_per_species = 1;
    float interspecies_mate_rate = 0.001f;
    std::size_t stagnation_limit = 15;
    std::size_t min_species_to_keep = 2;
};
```

The constructor no longer takes `NodeType` or `Activation` — those were neuralnet concepts. Instead, the policy's `init_output_node_props` callback handles output node initialization.

The private `SpeciesInfo` struct (which stores a `GraphGenome` representative for speciation distance checks) also becomes templated: `SpeciesInfo::representative` becomes `GraphGenome<Props>`.

**Policy validation:** The constructor should verify that all four `NeatPolicy` callbacks are non-null and throw `std::invalid_argument` if any are empty `std::function`s. This prevents confusing `std::bad_function_call` crashes at runtime.

### 5. Neuralnet's Domain Layer

#### 5.1 `NeuralNodeProps`

```cpp
// neuralnet/neural_node_props.h
namespace neuralnet {

struct NeuralNodeProps {
    Activation activation = Activation::ReLU;
    NodeType type = NodeType::Stateless;
    float bias = 0.0f;
    float tau = 1.0f;
};

// Convenience alias
using NeuralGenome = evolve::GraphGenome<NeuralNodeProps>;
using NeuralNodeGene = evolve::NodeGene<NeuralNodeProps>;
using NeuralIndividual = evolve::NeatIndividual<NeuralNodeProps>;

} // namespace neuralnet
```

#### 5.2 Neural NEAT Policy

```cpp
// neuralnet/neural_neat_policy.h
namespace neuralnet {

struct NeuralMutationConfig {
    // Bias mutations
    float bias_mutate_rate        = 0.40f;
    float bias_perturb_strength   = 0.2f;

    // Tau mutations (CTRNN)
    float tau_mutate_rate         = 0.20f;
    float tau_perturb_strength    = 0.1f;
    float tau_min                 = 0.1f;
    float tau_max                 = 100.0f;

    // Node property mutations
    float node_type_mutate_rate   = 0.05f;
    float activation_mutate_rate  = 0.05f;
};

// Creates a policy that knows how to handle neural node properties.
[[nodiscard]] evolve::NeatPolicy<NeuralNodeProps> make_neural_neat_policy(
    const NeuralMutationConfig& config,
    NodeType default_output_type = NodeType::Stateless,
    Activation default_output_activation = Activation::Tanh);

// Individual mutation operators (used by the policy, also available standalone)
void mutate_biases(NeuralGenome& genome, const NeuralMutationConfig& config, std::mt19937& rng);
void mutate_tau(NeuralGenome& genome, const NeuralMutationConfig& config, std::mt19937& rng);
void mutate_node_types(NeuralGenome& genome, const NeuralMutationConfig& config, std::mt19937& rng);
void mutate_activations(NeuralGenome& genome, const NeuralMutationConfig& config, std::mt19937& rng);

} // namespace neuralnet
```

The `make_neural_neat_policy` function returns a policy where:
- `init_node_props` — picks a random activation, sets type=Stateless, bias=0, tau=1.0
- `init_output_node_props` — uses the specified defaults for output type and activation, randomizes tau if CTRNN
- `merge_node_props` — 50/50 from each parent for activation, type, bias, tau
- `mutate_properties` — calls `mutate_biases`, `mutate_tau`, `mutate_node_types`, `mutate_activations`

#### 5.3 `GraphNetwork` Updated

```cpp
// neuralnet/graph_network.h
namespace neuralnet {

class GraphNetwork {
public:
    explicit GraphNetwork(const NeuralGenome& genome, float dt = 1.0f);
    // ... same API as today
private:
    NeuralGenome genome_;
    // ...
};

} // namespace neuralnet
```

Takes a `NeuralGenome` (alias for `evolve::GraphGenome<NeuralNodeProps>`) instead of the old `neuralnet::GraphGenome`. Internal implementation unchanged — it reads `node.props.activation`, `node.props.type`, etc. instead of `node.activation`, `node.type`.

#### 5.4 Serialization Updated

Serialization stays in neuralnet. It knows the concrete `NeuralNodeProps` layout and serializes it. The binary format on disk is unchanged — existing saved files remain loadable. The code changes are mechanical: every access like `node.type`, `node.activation`, `node.bias`, `node.tau` becomes `node.props.type`, `node.props.activation`, `node.props.bias`, `node.props.tau`. Similarly, deserialization constructs `NeuralNodeProps` and assigns to `node.props` instead of assigning fields directly on the node.

Affected file: `neuralnet/src/serialization.cpp` (both `save` and `load` paths for GraphNetwork format).

### 6. Template Instantiation Strategy

Since NEAT operators are now templates, they need to live in headers (or use explicit instantiation). The approach:

**Header-only for evolve's NEAT templates.** The operators are moderate-sized functions (~50-150 lines each), and the template parameter is just a struct type — not a complex metaprogramming situation. The implementation goes in `.inl` files included by the headers:

```
evolve/
├── include/evolve/
│   ├── graph_gene.h           # NodeGene<Props>, ConnectionGene, GraphGenome<Props>
│   ├── node_role.h            # NodeRole enum
│   ├── neat_policy.h          # NeatPolicy<Props>
│   ├── neat_operators.h       # Template declarations
│   ├── neat_operators.inl     # Template implementations (included by .h)
│   ├── neat_population.h      # NeatPopulation<Props> declaration
│   ├── neat_population.inl    # NeatPopulation<Props> implementation
│   ├── innovation.h           # InnovationCounter (unchanged, non-template)
│   ├── genome.h               # Basic GA Genome (unchanged)
│   └── population.h           # Basic GA Population (unchanged)
├── src/
│   ├── innovation.cpp         # InnovationCounter (unchanged)
│   ├── genome.cpp             # Basic GA (unchanged)
│   └── population.cpp         # Basic GA (unchanged)
```

The `.inl` pattern keeps declarations and implementations separate for readability while satisfying template requirements.

### 7. Dependency Inversion

```
Before:                              After:
evolve ──depends on──▶ neuralnet     neuralnet ──depends on──▶ evolve
                                     AntSim ──depends on──▶ neuralnet, evolve

evolve has zero library dependencies (only stdlib).
```

CMake changes:
- `evolve/CMakeLists.txt` — remove `target_link_libraries(evolve ... neuralnet)`
- `neuralnet/CMakeLists.txt` — add `target_link_libraries(neuralnet ... evolve)`

---

## Migration: What Changes for Consumers

### AntSim

```cpp
// Before
#include <neuralnet/graph_genome.h>
#include <evolve/neat_population.h>
neuralnet::GraphGenome genome;
evolve::NeatPopulation pop(num_in, num_out, NodeType::CTRNN, Activation::Tanh, config, rng);

// After
#include <neuralnet/neural_node_props.h>
#include <evolve/neat_population.h>
neuralnet::NeuralGenome genome;  // alias for evolve::GraphGenome<NeuralNodeProps>
auto policy = neuralnet::make_neural_neat_policy(neural_config, NodeType::CTRNN, Activation::Tanh);
evolve::NeatPopulation<neuralnet::NeuralNodeProps> pop(num_in, num_out, config, policy, rng);
```

Node property access changes from `node.activation` to `node.props.activation` throughout.

**AntSim files affected (mechanical changes):**
- `training_engine.h` — `evaluate_genome(const neuralnet::GraphGenome&)` becomes `evaluate_genome(const neuralnet::NeuralGenome&)`. Also, `NeatIndividual` return types (e.g. `best_individual()`, `worst_individual()`) and the `NeatPopulation` member pointer all become templated: `evolve::NeatIndividual<NeuralNodeProps>`, `evolve::NeatPopulation<NeuralNodeProps>`. The simplest approach is type aliases in the header.
- `training_exercise.h` — stores `evolve::NeatMutationConfig` which shrinks (loses neural-specific fields). Needs an additional `neuralnet::NeuralMutationConfig` field for bias/tau/activation/node_type rates, piped into `make_neural_neat_policy()`
- `ant_brain.h/.cpp` — genome and node construction uses `node.props.*` access pattern
- Any file constructing `NeatPopulation` — adds policy argument

### NeuroFlyer / EcoSim

No changes. They use the basic GA subsystem (`evolve::Genome`, `evolve::Population`) which is untouched.

### Test Files

**evolve tests (substantial changes — type and API updates):**
- `neat_operators_test.cpp` — constructs `GraphGenome` and `NodeGene` with neural-specific fields in designated initializers. Changes to use `NeuralNodeProps` and `node.props.*` access. Mutation function calls gain policy parameter for `add_node` and `crossover`.
- `neat_population_test.cpp` — `NeatPopulation` construction gains policy parameter, `NeatMutationConfig` splits.

**neuralnet tests (mechanical `.props` access changes):**
- `graph_genome_test.cpp` — `NodeGene` field access changes to `node.props.*`
- `graph_network_test.cpp` — genome construction uses `NeuralNodeProps`
- `serialization_test.cpp`, `serialization_v2_test.cpp` — genome construction uses `NeuralNodeProps`

**AntSim tests (type migration):**
- `training_exercise_test.cpp` — config type changes, policy construction
- `training_engine_test.cpp` — templated `NeatPopulation`/`NeatIndividual` types
- `ant_brain_test.cpp` — `NeuralGenome` construction, `node.props.*` access

All tests preserve existing assertions and behavior. The evolve tests should additionally import neuralnet to access `NeuralNodeProps` and the neural policy (since the tests exercise neural-net-specific NEAT behavior).

---

## What Stays the Same

- Basic GA subsystem (`Genome`, `Population`, `MutationConfig`, `EvolutionConfig`) — untouched
- `InnovationCounter` — untouched (already generic)
- `GraphNetwork` runtime execution logic — same algorithm, just reads props via `node.props.*`
- Serialization format — same binary layout
- All NEAT algorithm behavior (speciation, stagnation, adjusted fitness, offspring allocation) — same logic, now generic over `Props`
- Test coverage — all existing tests are migrated, same assertions

## What's New

- `evolve::NodeRole` enum (moved from neuralnet)
- `evolve::NodeGene<Props>`, `evolve::ConnectionGene`, `evolve::GraphGenome<Props>` (moved from neuralnet, made generic)
- `evolve::NeatPolicy<Props>` (new — callback struct)
- `evolve::create_minimal_genome<Props>()` (moved from neuralnet, made generic)
- `neuralnet::NeuralNodeProps` (new — extracted from old `NodeGene`)
- `neuralnet::NeuralGenome` type alias (new)
- `neuralnet::make_neural_neat_policy()` (new — factory for policy)
- `neuralnet::NeuralMutationConfig` (new — extracted domain-specific rates from `NeatMutationConfig`)
- Domain-specific mutation functions move from `evolve/neat_operators` to neuralnet

## What's Deleted

- `neuralnet::NodeGene` (replaced by `evolve::NodeGene<NeuralNodeProps>`)
- `neuralnet::GraphGenome` (replaced by `evolve::GraphGenome<NeuralNodeProps>`)
- `neuralnet::NodeRole` (moved to `evolve::NodeRole`)
- `neuralnet::node_types.h` — `NodeType` and `Activation` stay in neuralnet, but `NodeRole` and `NodeGene` move out. This header is split: `NodeType`/`Activation` remain in a neuralnet header, `NodeRole` moves to evolve. Neuralnet code that references `NodeRole` uses fully qualified `evolve::NodeRole` (no using-declaration to keep the dependency explicit).
- Neural-specific fields in `evolve::NeatMutationConfig` (bias, tau, activation, node_type rates)
- Neural-specific mutation functions from `evolve::neat_operators` (`mutate_biases`, `mutate_tau`, `mutate_activations`, `mutate_node_types`)
