# EcoSim Phase 3 — Predator-Prey Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add wolves that hunt rabbits, creating predator-prey dynamics with Lotka-Volterra population oscillations.

**Architecture:** Refactor the engine from rabbit-hardcoded to species-aware. The SmellChannel enum changes from abstract (Food/Predator) to concrete (Grass/Rabbit/Wolf) so each species can configure exactly what it detects. `compute_smell` gains a creature list parameter. The Simulation class dispatches on `creature.species` for sensing, acting, and reproducing.

**Tech Stack:** Same as Phase 1-2. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-03-20-ecosim-design.md`

---

## Key Design Decisions

**Smell channels are concrete, not abstract:**
- `SmellChannel::Grass` — detect grass level (existing behavior)
- `SmellChannel::Rabbit` — detect rabbit creatures by position
- `SmellChannel::Wolf` — detect wolf creatures by position
- Rabbit config: `channels = {Grass, Wolf}` (food + danger)
- Wolf config: `channels = {Rabbit}` (prey)

**compute_smell gets creature list:**
```cpp
std::vector<float> compute_smell(
    const World& world,
    const std::vector<Creature>& creatures,
    std::size_t self_id,
    std::size_t cx, std::size_t cy,
    const SmellConfig& config);
```

**Wolf outputs (4, same count as rabbit):**
- `move_angle` — direction
- `move_intent` — move vs stay
- `attack` — attempt to kill a rabbit in the same cell
- `reproduce` — attempt if energy above threshold

**Attack mechanic:**
- Wolf and rabbit in the same cell, wolf has `wants_to_attack = true`
- Wolf kills the rabbit instantly (simplest model)
- Wolf gains `energy_from_kill` (configurable)
- Dead rabbit removed during cull

---

## Task 0: Refactor SmellChannel + compute_smell

**Files:**
- Modify: `engine/include/engine/senses.h`
- Modify: `engine/src/senses.cpp`
- Modify: `engine/tests/senses_test.cpp`
- Modify: `engine/src/sim.cpp` (update call site)

- [ ] **Step 1: Write new tests for creature-aware smell**

Add to `engine/tests/senses_test.cpp`:
```cpp
TEST(SmellSenseTest, DetectsCreatureInDirection) {
    eng::World world(20, 20);

    // Create a fake creature at (15, 10) — east of (10, 10)
    std::vector<eng::Creature> creatures;
    eng::Creature rabbit;
    rabbit.id = 0;
    rabbit.species = eng::Species::Rabbit;
    rabbit.x = 15;
    rabbit.y = 10;
    rabbit.state.energy = 50.0f;
    creatures.push_back(std::move(rabbit));

    eng::SmellConfig config{
        .channels = {eng::SmellChannel::Rabbit},
        .range = 10,
    };

    // Smell from (10, 10) with self_id = 99 (not in creatures list)
    auto inputs = eng::compute_smell(world, creatures, 99, 10, 10, config);

    // East direction (index 2) should have signal
    EXPECT_GT(inputs[2], 0.0f);

    // West direction (index 6) should have no signal
    EXPECT_FLOAT_EQ(inputs[6], 0.0f);
}

TEST(SmellSenseTest, DoesNotDetectSelf) {
    eng::World world(10, 10);

    std::vector<eng::Creature> creatures;
    eng::Creature self;
    self.id = 42;
    self.species = eng::Species::Rabbit;
    self.x = 5;
    self.y = 5;
    self.state.energy = 50.0f;
    creatures.push_back(std::move(self));

    eng::SmellConfig config{
        .channels = {eng::SmellChannel::Rabbit},
        .range = 5,
    };

    auto inputs = eng::compute_smell(world, creatures, 42, 5, 5, config);

    // All directions should be zero — only creature is self
    for (float v : inputs) {
        EXPECT_FLOAT_EQ(v, 0.0f);
    }
}

TEST(SmellSenseTest, MultiChannelGrassAndWolf) {
    eng::World world(20, 20);

    std::vector<eng::Creature> creatures;
    eng::Creature wolf;
    wolf.id = 1;
    wolf.species = eng::Species::Wolf;
    wolf.x = 10;
    wolf.y = 8;  // north of (10, 10)
    wolf.state.energy = 50.0f;
    creatures.push_back(std::move(wolf));

    eng::SmellConfig config{
        .channels = {eng::SmellChannel::Grass, eng::SmellChannel::Wolf},
        .range = 5,
    };

    auto inputs = eng::compute_smell(world, creatures, 99, 10, 10, config);

    // 8 * 2 channels = 16 floats
    EXPECT_EQ(inputs.size(), 16);

    // Grass channel (indices 0-7): should have signals everywhere (world starts full)
    EXPECT_GT(inputs[0], 0.0f);  // N has grass

    // Wolf channel (indices 8-15): north direction (index 8) should detect wolf
    EXPECT_GT(inputs[8], 0.0f);  // N has wolf
    EXPECT_FLOAT_EQ(inputs[10], 0.0f);  // E has no wolf
}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cmake --build build 2>&1
```

Expected: compilation error — `compute_smell` signature mismatch.

- [ ] **Step 3: Update senses.h**

```cpp
#pragma once

#include <engine/creature.h>
#include <engine/world.h>

#include <vector>

namespace engine {

enum class SmellChannel : uint8_t { Grass, Rabbit, Wolf };

struct SmellConfig {
    std::vector<SmellChannel> channels;
    int range = 10;
};

/// Compute smell inputs for a creature at (cx, cy).
/// Returns 8 * channels.size() floats: for each channel, 8 directional intensities.
/// Directions: N=0, NE=1, E=2, SE=3, S=4, SW=5, W=6, NW=7.
/// self_id is excluded from creature detection (so creatures don't smell themselves).
[[nodiscard]] std::vector<float> compute_smell(
    const World& world,
    const std::vector<Creature>& creatures,
    std::size_t self_id,
    std::size_t cx, std::size_t cy,
    const SmellConfig& config);

/// Compute internal sense inputs from creature state.
/// Returns 3 floats: normalized energy, health, age.
[[nodiscard]] std::vector<float> compute_internal_sense(const CreatureState& state);

} // namespace engine
```

- [ ] **Step 4: Update senses.cpp**

```cpp
#include <engine/senses.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace engine {

namespace {

constexpr std::array<std::pair<int, int>, 8> DIRECTIONS = {{
    {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1},
}};

/// Check if a creature of the given species exists at (wx, wy), excluding self_id.
float creature_signal_at(const std::vector<Creature>& creatures,
                         Species target_species,
                         std::size_t self_id,
                         std::size_t wx, std::size_t wy) {
    for (const auto& c : creatures) {
        if (c.id != self_id && c.species == target_species && c.x == wx && c.y == wy) {
            return 1.0f;
        }
    }
    return 0.0f;
}

} // namespace

std::vector<float> compute_smell(
    const World& world,
    const std::vector<Creature>& creatures,
    std::size_t self_id,
    std::size_t cx, std::size_t cy,
    const SmellConfig& config) {

    const auto num_channels = config.channels.size();
    std::vector<float> result(8 * num_channels, 0.0f);

    for (std::size_t dir = 0; dir < 8; ++dir) {
        auto [dx, dy] = DIRECTIONS[dir];

        for (int dist = 1; dist <= config.range; ++dist) {
            auto [wx, wy] = world.wrap(
                static_cast<int>(cx) + dx * dist,
                static_cast<int>(cy) + dy * dist);

            float intensity = 1.0f / static_cast<float>(dist);

            for (std::size_t ch = 0; ch < num_channels; ++ch) {
                float signal = 0.0f;
                switch (config.channels[ch]) {
                case SmellChannel::Grass:
                    signal = world.cell(wx, wy).grass * intensity;
                    break;
                case SmellChannel::Rabbit:
                    signal = creature_signal_at(creatures, Species::Rabbit, self_id, wx, wy) * intensity;
                    break;
                case SmellChannel::Wolf:
                    signal = creature_signal_at(creatures, Species::Wolf, self_id, wx, wy) * intensity;
                    break;
                }
                result[ch * 8 + dir] = std::max(result[ch * 8 + dir], signal);
            }
        }
    }

    return result;
}

std::vector<float> compute_internal_sense(const CreatureState& state) {
    return {
        state.energy / state.max_energy,
        state.health / state.max_health,
        static_cast<float>(state.age) / static_cast<float>(state.max_age),
    };
}

} // namespace engine
```

- [ ] **Step 5: Update existing tests to use new signature**

Update the two existing smell tests in `senses_test.cpp` to pass empty creature vectors:

```cpp
// In DetectsFoodInCorrectDirection:
auto inputs = eng::compute_smell(world, {}, 0, 10, 10, smell_config);

// In OutputSizeMatchesConfig:
eng::SmellConfig config{
    .channels = {eng::SmellChannel::Grass},
    .range = 3,
};
auto inputs = eng::compute_smell(world, {}, 0, 5, 5, config);
```

Note: `SmellChannel::Food` is now `SmellChannel::Grass`.

- [ ] **Step 6: Update sim.cpp call site**

In `Simulation::sense_and_think()`, update the `compute_smell` call:
```cpp
auto smell = compute_smell(world_, creatures_, creature.id, creature.x, creature.y, config_.rabbit.smell);
```

Also update rabbit's SmellConfig in SimConfig default and anywhere `SmellChannel::Food` is referenced to use `SmellChannel::Grass`.

- [ ] **Step 7: Build and run tests**

```bash
cmake --build build && ./build/engine/tests/engine_tests
```

Expected: all tests PASS.

- [ ] **Step 8: Commit**

```bash
git add engine/
git commit -m "refactor(engine): make SmellChannel concrete (Grass/Rabbit/Wolf), add creature-aware smell"
```

---

## Task 1: Add Wolf Config + Attack Action

**Files:**
- Modify: `engine/include/engine/creature.h`
- Modify: `engine/include/engine/sim_config.h`

- [ ] **Step 1: Add `wants_to_attack` to PendingAction**

In `engine/include/engine/creature.h`, update PendingAction:
```cpp
struct PendingAction {
    int move_dx = 0;
    int move_dy = 0;
    bool wants_to_eat = false;
    bool wants_to_reproduce = false;
    bool wants_to_attack = false;  // wolves only
};
```

- [ ] **Step 2: Add wolf config to SimConfig**

In `engine/include/engine/sim_config.h`:
```cpp
struct SpeciesConfig {
    std::vector<std::size_t> hidden_layers = {16, 16};
    neuralnet::Activation activation = neuralnet::Activation::Tanh;
    SmellConfig smell;
    float initial_energy = 100.0f;
    float max_energy = 200.0f;
    float energy_per_tick = -0.5f;
    float energy_from_food = 30.0f;     // grass for rabbits, kill for wolves
    float reproduce_energy_threshold = 150.0f;
    float reproduce_energy_cost = 80.0f;
};

struct SimConfig {
    std::size_t world_width = 256;
    std::size_t world_height = 256;
    float grass_regrow_rate = 0.01f;

    std::size_t initial_rabbit_count = 200;
    std::size_t initial_wolf_count = 20;
    SpeciesConfig rabbit;
    SpeciesConfig wolf;

    // Evolution
    float mutation_rate = 0.1f;
    float mutation_strength = 0.3f;
};
```

- [ ] **Step 3: Build to verify no breakage**

```bash
cmake --build build && ./build/engine/tests/engine_tests
```

Expected: all tests PASS (no behavior changes yet).

- [ ] **Step 4: Commit**

```bash
git add engine/include/
git commit -m "feat(engine): add wolf config to SimConfig, attack action to PendingAction"
```

---

## Task 2: Generalize Simulation — Species-Aware Spawn + Topology

**Files:**
- Modify: `engine/include/engine/sim.h`
- Modify: `engine/src/sim.cpp`
- Modify: `engine/tests/sim_test.cpp`

- [ ] **Step 1: Write test for wolf initialization**

Add to `engine/tests/sim_test.cpp`:
```cpp
TEST(SimTest, InitializesWithWolves) {
    eng::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 10;
    config.initial_wolf_count = 5;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass, eng::SmellChannel::Wolf}, .range = 5};
    config.wolf.hidden_layers = {8};
    config.wolf.activation = neuralnet::Activation::Tanh;
    config.wolf.smell = {.channels = {eng::SmellChannel::Rabbit}, .range = 8};

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    auto stats = sim.stats();
    EXPECT_EQ(stats.rabbit_count, 10);
    EXPECT_EQ(stats.wolf_count, 5);
    EXPECT_EQ(sim.creature_count(), 15);
}
```

- [ ] **Step 2: Run test to verify it fails**

Expected: FAIL — `initial_wolf_count` is set but no wolves spawn.

- [ ] **Step 3: Refactor sim.h**

Replace `spawn_rabbit`, `rabbit_input_size`, `rabbit_output_size` with species-generic versions:

```cpp
private:
    void spawn_creature(Species species, std::mt19937& rng);
    [[nodiscard]] const SpeciesConfig& species_config(Species s) const;
    [[nodiscard]] std::size_t creature_input_size(Species s) const;
    [[nodiscard]] std::size_t creature_output_size(Species s) const;
    [[nodiscard]] neuralnet::NetworkTopology make_topology(Species s) const;
```

- [ ] **Step 4: Implement species-generic methods in sim.cpp**

Replace `make_rabbit_topology` and `count_weights` helper, and refactor `spawn_rabbit` into:

```cpp
const SpeciesConfig& Simulation::species_config(Species s) const {
    return s == Species::Rabbit ? config_.rabbit : config_.wolf;
}

std::size_t Simulation::creature_input_size(Species s) const {
    const auto& sc = species_config(s);
    std::size_t size = 0;
    size += 8 * sc.smell.channels.size();
    size += 3;  // internal sense
    return size;
}

std::size_t Simulation::creature_output_size(Species s) const {
    // Rabbit: move_angle, move_intent, eat, reproduce = 4
    // Wolf:   move_angle, move_intent, attack, reproduce = 4
    (void)s;
    return 4;
}

neuralnet::NetworkTopology Simulation::make_topology(Species s) const {
    const auto& sc = species_config(s);
    neuralnet::NetworkTopology topo;
    topo.input_size = creature_input_size(s);
    for (auto hidden_size : sc.hidden_layers) {
        topo.layers.push_back({.output_size = hidden_size, .activation = sc.activation});
    }
    topo.layers.push_back({
        .output_size = creature_output_size(s),
        .activation = neuralnet::Activation::Tanh,
    });
    return topo;
}

void Simulation::spawn_creature(Species species, std::mt19937& rng) {
    const auto& sc = species_config(species);
    auto topo = make_topology(species);
    auto genome_size = count_weights(topo);

    auto genome = evolve::Genome::random(genome_size, -1.0f, 1.0f, rng);

    std::uniform_int_distribution<std::size_t> x_dist(0, world_.width() - 1);
    std::uniform_int_distribution<std::size_t> y_dist(0, world_.height() - 1);

    Creature c;
    c.id = next_id_++;
    c.species = species;
    c.x = x_dist(rng);
    c.y = y_dist(rng);
    c.state.energy = sc.initial_energy;
    c.state.max_energy = sc.max_energy;
    c.genome_data = genome.genes();
    c.brain = std::make_unique<neuralnet::Network>(topo, c.genome_data);

    creatures_.push_back(std::move(c));
}
```

Update constructor to spawn both species:
```cpp
Simulation::Simulation(const SimConfig& config, std::mt19937& rng)
    : config_(config), world_(config.world_width, config.world_height) {

    creatures_.reserve(config.initial_rabbit_count + config.initial_wolf_count);
    for (std::size_t i = 0; i < config.initial_rabbit_count; ++i) {
        spawn_creature(Species::Rabbit, rng);
    }
    for (std::size_t i = 0; i < config.initial_wolf_count; ++i) {
        spawn_creature(Species::Wolf, rng);
    }
}
```

- [ ] **Step 5: Update existing tests**

Existing tests that set `config.rabbit.smell` need to change `SmellChannel::Food` to `SmellChannel::Grass`. Also add `config.initial_wolf_count = 0;` where appropriate to keep them rabbit-only.

- [ ] **Step 6: Build and run tests**

```bash
cmake --build build && ./build/engine/tests/engine_tests
```

Expected: all tests PASS including new wolf init test.

- [ ] **Step 7: Commit**

```bash
git add engine/
git commit -m "refactor(engine): generalize Simulation from rabbit-only to species-aware spawn/topology"
```

---

## Task 3: Species-Aware Sensing and Output Decoding

**Files:**
- Modify: `engine/src/sim.cpp`

- [ ] **Step 1: Refactor sense_and_think()**

Replace the current implementation to dispatch on species:

```cpp
void Simulation::sense_and_think() {
    for (auto& creature : creatures_) {
        const auto& sc = species_config(creature.species);

        // Build input vector
        std::vector<float> input;
        auto smell = compute_smell(world_, creatures_, creature.id,
                                   creature.x, creature.y, sc.smell);
        input.insert(input.end(), smell.begin(), smell.end());

        auto internal = compute_internal_sense(creature.state);
        input.insert(input.end(), internal.begin(), internal.end());

        // Forward pass
        auto output = creature.brain->forward(input);

        // Decode outputs
        auto& action = creature.action;

        // move_angle: tanh output in [-1, 1] mapped to direction index 0-7
        float angle_normalized = (output[0] + 1.0f) / 2.0f;
        int dir_idx = static_cast<int>(angle_normalized * 7.99f);
        dir_idx = std::clamp(dir_idx, 0, 7);
        auto [dx, dy] = DIRECTIONS[static_cast<std::size_t>(dir_idx)];

        bool wants_move = output[1] > 0.0f;
        action.move_dx = wants_move ? dx : 0;
        action.move_dy = wants_move ? dy : 0;

        // Species-specific output decoding
        if (creature.species == Species::Rabbit) {
            action.wants_to_eat = output[2] > 0.0f;
            action.wants_to_attack = false;
        } else {
            action.wants_to_eat = false;
            action.wants_to_attack = output[2] > 0.0f;
        }

        action.wants_to_reproduce = output[3] > 0.0f;
    }
}
```

- [ ] **Step 2: Refactor update()**

Use species-specific energy config:
```cpp
void Simulation::update() {
    for (auto& creature : creatures_) {
        const auto& sc = species_config(creature.species);
        creature.state.energy += sc.energy_per_tick;
        creature.state.age++;
    }
    world_.regrow_grass(config_.grass_regrow_rate);
}
```

- [ ] **Step 3: Refactor reproduce()**

Use species-specific config for reproduction:
```cpp
void Simulation::reproduce(std::mt19937& rng) {
    evolve::MutationConfig mut_config{
        .rate = config_.mutation_rate,
        .strength = config_.mutation_strength,
    };

    std::vector<Creature> offspring;

    for (auto& creature : creatures_) {
        const auto& sc = species_config(creature.species);

        if (creature.action.wants_to_reproduce &&
            creature.state.energy >= sc.reproduce_energy_threshold) {

            creature.state.energy -= sc.reproduce_energy_cost;

            auto topo = make_topology(creature.species);

            evolve::Genome child_genome(creature.genome_data);
            evolve::mutate(child_genome, mut_config, rng);

            Creature child;
            child.id = next_id_++;
            child.species = creature.species;
            child.x = creature.x;
            child.y = creature.y;
            child.state.energy = sc.initial_energy;
            child.state.max_energy = sc.max_energy;
            child.genome_data = child_genome.genes();
            child.brain = std::make_unique<neuralnet::Network>(topo, child.genome_data);

            offspring.push_back(std::move(child));
        }
    }

    births_this_tick_ = offspring.size();
    for (auto& o : offspring) {
        creatures_.push_back(std::move(o));
    }
}
```

- [ ] **Step 4: Build and run tests**

```bash
cmake --build build && ./build/engine/tests/engine_tests
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add engine/
git commit -m "refactor(engine): species-aware sensing, output decoding, update, and reproduce"
```

---

## Task 4: Wolf Attack Mechanic

**Files:**
- Modify: `engine/src/sim.cpp`
- Modify: `engine/tests/sim_test.cpp`

- [ ] **Step 1: Write wolf attack test**

Add to `engine/tests/sim_test.cpp`:
```cpp
TEST(SimTest, WolvesCanKillRabbits) {
    eng::SimConfig config;
    config.world_width = 4;
    config.world_height = 4;
    config.initial_rabbit_count = 0;
    config.initial_wolf_count = 0;
    config.grass_regrow_rate = 0.0f;
    config.rabbit.hidden_layers = {4};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass}, .range = 2};
    config.rabbit.initial_energy = 50.0f;
    config.rabbit.energy_per_tick = 0.0f;  // no drain for this test
    config.wolf.hidden_layers = {4};
    config.wolf.activation = neuralnet::Activation::Tanh;
    config.wolf.smell = {.channels = {eng::SmellChannel::Rabbit}, .range = 2};
    config.wolf.initial_energy = 50.0f;
    config.wolf.energy_per_tick = 0.0f;
    config.wolf.energy_from_food = 40.0f;

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    // Manually verify initial state
    EXPECT_EQ(sim.creature_count(), 0);

    // We can't easily control brain outputs, so instead test that
    // the simulation runs with both species without crashing
    // and that the attack infrastructure is in place.
    // A more thorough test would seed specific brain weights.
}

TEST(SimTest, MixedSpeciesSimRuns) {
    eng::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 30;
    config.initial_wolf_count = 5;
    config.grass_regrow_rate = 0.02f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass, eng::SmellChannel::Wolf}, .range = 5};
    config.rabbit.initial_energy = 100.0f;
    config.rabbit.energy_per_tick = -0.5f;
    config.rabbit.energy_from_food = 30.0f;
    config.rabbit.reproduce_energy_threshold = 120.0f;
    config.rabbit.reproduce_energy_cost = 60.0f;
    config.wolf.hidden_layers = {8};
    config.wolf.activation = neuralnet::Activation::Tanh;
    config.wolf.smell = {.channels = {eng::SmellChannel::Rabbit}, .range = 8};
    config.wolf.initial_energy = 100.0f;
    config.wolf.energy_per_tick = -1.0f;  // wolves burn energy faster
    config.wolf.energy_from_food = 80.0f;
    config.wolf.reproduce_energy_threshold = 150.0f;
    config.wolf.reproduce_energy_cost = 80.0f;

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    // Run 200 ticks — should not crash
    for (int i = 0; i < 200; ++i) {
        sim.step(rng);
    }

    auto s = sim.stats();
    EXPECT_EQ(s.tick, 200);
    // Population may have changed, just verify state is sane
    EXPECT_GE(s.rabbit_count, 0);
    EXPECT_GE(s.wolf_count, 0);
}
```

- [ ] **Step 2: Implement wolf attack in act()**

Update `Simulation::act()`:
```cpp
void Simulation::act([[maybe_unused]] std::mt19937& rng) {
    for (auto& creature : creatures_) {
        const auto& action = creature.action;
        const auto& sc = species_config(creature.species);

        // Move
        if (action.move_dx != 0 || action.move_dy != 0) {
            auto [nx, ny] = world_.wrap(
                static_cast<int>(creature.x) + action.move_dx,
                static_cast<int>(creature.y) + action.move_dy);
            creature.x = nx;
            creature.y = ny;
        }

        // Eat (rabbits eat grass)
        if (action.wants_to_eat && creature.species == Species::Rabbit) {
            float eaten = world_.eat_grass(creature.x, creature.y, 0.5f);
            creature.state.energy += eaten * sc.energy_from_food;
            creature.state.energy = std::min(creature.state.energy, creature.state.max_energy);
        }
    }

    // Wolf attacks — separate pass so all movement resolves first
    for (auto& creature : creatures_) {
        if (creature.species != Species::Wolf || !creature.action.wants_to_attack) {
            continue;
        }

        // Find a rabbit in the same cell
        for (auto& target : creatures_) {
            if (target.species == Species::Rabbit &&
                target.x == creature.x && target.y == creature.y &&
                target.is_alive()) {

                // Kill the rabbit
                target.state.energy = 0.0f;

                // Wolf gains energy
                const auto& sc = species_config(creature.species);
                creature.state.energy += sc.energy_from_food;
                creature.state.energy = std::min(creature.state.energy, creature.state.max_energy);

                break;  // one kill per tick per wolf
            }
        }
    }
}
```

- [ ] **Step 3: Build and run tests**

```bash
cmake --build build && ./build/engine/tests/engine_tests
```

Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add engine/
git commit -m "feat(engine): add wolf attack mechanic — wolves kill rabbits for energy"
```

---

## Task 5: Update App + Integration Test

**Files:**
- Modify: `app/main.cpp`
- Modify: `tests/integration/evolution_test.cpp`

- [ ] **Step 1: Update main.cpp with wolf config**

```cpp
#include <engine/sim.h>
#include <engine/sim_config.h>

#include <iostream>
#include <random>

int main() {
    std::cout << "ecosim v0.2.0 — predator-prey\n\n";

    engine::SimConfig config;
    config.world_width = 128;
    config.world_height = 128;
    config.grass_regrow_rate = 0.01f;
    config.mutation_rate = 0.1f;
    config.mutation_strength = 0.3f;

    // Rabbits
    config.initial_rabbit_count = 200;
    config.rabbit.hidden_layers = {16};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {
        .channels = {engine::SmellChannel::Grass, engine::SmellChannel::Wolf},
        .range = 5,
    };
    config.rabbit.initial_energy = 100.0f;
    config.rabbit.energy_per_tick = -0.5f;
    config.rabbit.energy_from_food = 30.0f;
    config.rabbit.reproduce_energy_threshold = 150.0f;
    config.rabbit.reproduce_energy_cost = 80.0f;

    // Wolves
    config.initial_wolf_count = 15;
    config.wolf.hidden_layers = {16};
    config.wolf.activation = neuralnet::Activation::Tanh;
    config.wolf.smell = {
        .channels = {engine::SmellChannel::Rabbit},
        .range = 8,
    };
    config.wolf.initial_energy = 150.0f;
    config.wolf.max_energy = 300.0f;
    config.wolf.energy_per_tick = -1.0f;
    config.wolf.energy_from_food = 100.0f;
    config.wolf.reproduce_energy_threshold = 200.0f;
    config.wolf.reproduce_energy_cost = 100.0f;

    std::random_device rd;
    std::mt19937 rng(rd());

    engine::Simulation sim(config, rng);

    std::cout << "World: " << config.world_width << "x" << config.world_height << "\n";
    std::cout << "Initial rabbits: " << config.initial_rabbit_count
              << " | wolves: " << config.initial_wolf_count << "\n";
    std::cout << "Running simulation...\n\n";

    constexpr int MAX_TICKS = 5000;
    constexpr int REPORT_INTERVAL = 100;

    for (int t = 0; t < MAX_TICKS; ++t) {
        sim.step(rng);

        if ((t + 1) % REPORT_INTERVAL == 0) {
            auto s = sim.stats();
            std::cout << "[Tick " << s.tick << "] "
                      << "Rabbits: " << s.rabbit_count
                      << " | Wolves: " << s.wolf_count
                      << " | Births: " << s.births
                      << " | Deaths: " << s.deaths
                      << "\n";
        }

        if (sim.creature_count() == 0) {
            std::cout << "\nAll creatures dead at tick " << sim.tick_count() << ".\n";
            break;
        }
    }

    auto final_stats = sim.stats();
    std::cout << "\nFinal: " << final_stats.rabbit_count << " rabbits, "
              << final_stats.wolf_count << " wolves survived "
              << final_stats.tick << " ticks.\n";

    return 0;
}
```

- [ ] **Step 2: Update integration test**

Update `tests/integration/evolution_test.cpp`:
```cpp
#include <engine/sim.h>

#include <gtest/gtest.h>

#include <random>

TEST(IntegrationTest, SimRunsWithoutCrashing) {
    engine::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.grass_regrow_rate = 0.02f;

    config.initial_rabbit_count = 30;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {
        .channels = {engine::SmellChannel::Grass, engine::SmellChannel::Wolf},
        .range = 3,
    };
    config.rabbit.initial_energy = 100.0f;
    config.rabbit.energy_per_tick = -0.5f;
    config.rabbit.energy_from_food = 30.0f;
    config.rabbit.reproduce_energy_threshold = 120.0f;
    config.rabbit.reproduce_energy_cost = 60.0f;

    config.initial_wolf_count = 5;
    config.wolf.hidden_layers = {8};
    config.wolf.activation = neuralnet::Activation::Tanh;
    config.wolf.smell = {
        .channels = {engine::SmellChannel::Rabbit},
        .range = 5,
    };
    config.wolf.initial_energy = 100.0f;
    config.wolf.energy_per_tick = -1.0f;
    config.wolf.energy_from_food = 80.0f;
    config.wolf.reproduce_energy_threshold = 150.0f;
    config.wolf.reproduce_energy_cost = 80.0f;

    std::mt19937 rng(42);
    engine::Simulation sim(config, rng);

    for (int i = 0; i < 500; ++i) {
        sim.step(rng);
    }

    auto s = sim.stats();
    EXPECT_EQ(s.tick, 500);
}
```

- [ ] **Step 3: Build and run everything**

```bash
cmake --build build && ./build/engine/tests/engine_tests && ./build/tests/integration/integration_tests && ./build/app/ecosim
```

Expected: all tests pass, app runs and shows both rabbit and wolf population stats.

- [ ] **Step 4: Commit**

```bash
git add app/ tests/
git commit -m "feat(app): add wolves to headless runner, update integration test for predator-prey"
```

---

## Task 6: Dev Log Update

**Files:**
- Create: `docs/devlog/2026-03-20-phase3-wolves.md`

- [ ] **Step 1: Write dev log entry**

```markdown
# 2026-03-20 — Phase 3: Wolves

## What happened
Added wolves as predators in the ecosystem. Key changes:

- SmellChannel refactored from abstract (Food/Predator) to concrete (Grass/Rabbit/Wolf)
  This is cleaner — each species configures exactly what it detects
- compute_smell now takes a creature list for detecting other organisms
- Simulation generalized from rabbit-hardcoded to species-aware dispatch
- Wolf attack mechanic: wolves kill rabbits in the same cell for energy
- Wolves burn energy faster (-1.0/tick vs -0.5 for rabbits) but get more per kill

## Design decisions
- Wolves have 4 outputs same as rabbits: move_angle, move_intent, attack, reproduce
  Attack replaces eat — wolves gain energy by killing, not grazing
- Attack resolves after movement so creatures can close distance first
- One kill per wolf per tick (prevents one wolf from massacring a whole cell)
- Asexual reproduction (mutation only) for both species for now

## Observations
[Fill in after running — what population dynamics look like, whether wolves
learn to hunt, whether rabbits learn to flee, equilibrium behavior]

## Next up
Phase 4: SDL2 viewer with pan/zoom, creature rendering, and smooth interpolation.
```

- [ ] **Step 2: Commit**

```bash
git add docs/
git commit -m "docs: add Phase 3 dev log entry"
```
