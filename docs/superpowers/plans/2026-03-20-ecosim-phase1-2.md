# EcoSim Phase 1–2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working neuroevolution ecosystem where rabbits with neural-net brains evolve to find and eat grass in a 2D grid world, with a headless simulation that prints stats to stdout.

**Architecture:** Monorepo with three CMake targets — `libneuralnet` (standalone neural net library), `libevolve` (standalone genetic algorithm library), and `libengine` (simulation core linking both). An `app` target builds the executable. TDD throughout: every component gets tests before implementation.

**Tech Stack:** C++20 (AppleClang 17), CMake 3.24+, Google Test, nlohmann/json. No rendering in this phase.

**Spec:** `docs/superpowers/specs/2026-03-20-ecosim-design.md`

---

## Task 0: Project Scaffolding

**Files:**
- Create: `CMakeLists.txt`
- Create: `cmake/CompilerWarnings.cmake`
- Create: `.clang-format`
- Create: `.gitignore`
- Create: `config/default.json`
- Create: `docs/references/README.md`
- Create: `docs/devlog/2026-03-20-project-kickoff.md`
- Create: `libs/neuralnet/CMakeLists.txt`
- Create: `libs/neuralnet/include/neuralnet/.gitkeep`
- Create: `libs/neuralnet/src/.gitkeep`
- Create: `libs/neuralnet/tests/CMakeLists.txt`
- Create: `libs/evolve/CMakeLists.txt`
- Create: `libs/evolve/include/evolve/.gitkeep`
- Create: `libs/evolve/src/.gitkeep`
- Create: `libs/evolve/tests/CMakeLists.txt`
- Create: `engine/CMakeLists.txt`
- Create: `engine/include/engine/.gitkeep`
- Create: `engine/src/.gitkeep`
- Create: `engine/tests/CMakeLists.txt`
- Create: `app/CMakeLists.txt`
- Create: `app/main.cpp`

- [ ] **Step 1: Create top-level CMakeLists.txt**

```cmake
cmake_minimum_required(VERSION 3.24)
project(ecosim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/CompilerWarnings.cmake)

# Dependencies
include(FetchContent)

FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
FetchContent_MakeAvailable(json)

FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
include(GoogleTest)

# Project targets
add_subdirectory(libs/neuralnet)
add_subdirectory(libs/evolve)
add_subdirectory(engine)
add_subdirectory(app)
```

- [ ] **Step 2: Create cmake/CompilerWarnings.cmake**

```cmake
add_library(project_warnings INTERFACE)
target_compile_options(project_warnings INTERFACE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:
        -Wall -Wextra -Wpedantic -Werror
    >
)
```

- [ ] **Step 3: Create .clang-format**

```yaml
---
Language: Cpp
BasedOnStyle: LLVM
ColumnLimit: 100
IndentWidth: 4
TabWidth: 4
UseTab: Never
AccessModifierOffset: -4
BreakBeforeBraces: Attach
AllowShortFunctionsOnASingleLine: Inline
AllowShortIfStatementsOnASingleLine: Never
AllowShortLoopsOnASingleLine: false
AlignAfterOpenBracket: Align
AlignTrailingComments: true
SortIncludes: CaseSensitive
IncludeBlocks: Regroup
IncludeCategories:
  - Regex: '^<[a-z_]+>'
    Priority: 4
  - Regex: '^<.*\.h>'
    Priority: 3
  - Regex: '^<.*>'
    Priority: 2
  - Regex: '^".*"'
    Priority: 1
Cpp11BracedListStyle: true
BinPackArguments: false
BinPackParameters: false
PointerAlignment: Left
ReferenceAlignment: Left
NamespaceIndentation: None
FixNamespaceComments: true
...
```

- [ ] **Step 4: Update .gitignore**

```
build/
.cache/
.superpowers/
.DS_Store
compile_commands.json
```

- [ ] **Step 5: Create stub CMakeLists for all subdirectories**

`libs/neuralnet/CMakeLists.txt`:
```cmake
add_library(neuralnet STATIC)
target_include_directories(neuralnet PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(neuralnet PRIVATE project_warnings)

add_subdirectory(tests)
```

`libs/neuralnet/tests/CMakeLists.txt`:
```cmake
add_executable(neuralnet_tests)
target_link_libraries(neuralnet_tests PRIVATE neuralnet GTest::gtest_main project_warnings)
gtest_discover_tests(neuralnet_tests)
```

`libs/evolve/CMakeLists.txt`:
```cmake
add_library(evolve STATIC)
target_include_directories(evolve PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(evolve PRIVATE project_warnings)

add_subdirectory(tests)
```

`libs/evolve/tests/CMakeLists.txt`:
```cmake
add_executable(evolve_tests)
target_link_libraries(evolve_tests PRIVATE evolve GTest::gtest_main project_warnings)
gtest_discover_tests(evolve_tests)
```

`engine/CMakeLists.txt`:
```cmake
add_library(engine STATIC)
target_include_directories(engine PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(engine
    PUBLIC neuralnet evolve
    PRIVATE project_warnings nlohmann_json::nlohmann_json
)

add_subdirectory(tests)
```

`engine/tests/CMakeLists.txt`:
```cmake
add_executable(engine_tests)
target_link_libraries(engine_tests PRIVATE engine GTest::gtest_main project_warnings)
gtest_discover_tests(engine_tests)
```

`app/CMakeLists.txt`:
```cmake
add_executable(ecosim main.cpp)
target_link_libraries(ecosim PRIVATE engine project_warnings nlohmann_json::nlohmann_json)
```

- [ ] **Step 6: Create minimal main.cpp**

`app/main.cpp`:
```cpp
#include <iostream>

int main() {
    std::cout << "ecosim v0.1.0\n";
    return 0;
}
```

- [ ] **Step 7: Create placeholder .gitkeep files**

Create empty `.gitkeep` files in:
- `libs/neuralnet/include/neuralnet/`
- `libs/neuralnet/src/`
- `libs/evolve/include/evolve/`
- `libs/evolve/src/`
- `engine/include/engine/`
- `engine/src/`

- [ ] **Step 8: Create docs/references/README.md**

```markdown
# Learning References

Resources for concepts used in this project.

## C++

- [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines) — The authoritative style/practice guide by Bjarne Stroustrup & Herb Sutter
- [cppreference.com](https://en.cppreference.com/) — The C++ standard library reference
- [Compiler Explorer (Godbolt)](https://godbolt.org/) — See what your C++ compiles to
- [C++20 Features](https://en.cppreference.com/w/cpp/20) — Overview of C++20 additions

## CMake

- [Modern CMake](https://cliutils.gitlab.io/modern-cmake/) — Best practices guide for CMake 3.x
- [CMake Tutorial](https://cmake.org/cmake/help/latest/guide/tutorial/) — Official step-by-step tutorial
- [Effective Modern CMake](https://gist.github.com/mbinna/c61dbb39bca0e4fb7d1f73b0d66a4fd1) — Community best practices

## Neural Networks

- [Neural Networks from Scratch (3Blue1Brown)](https://www.3blue1brown.com/topics/neural-networks) — Visual introduction to how neural nets work
- [The Matrix Calculus You Need for Deep Learning](https://explained.ai/matrix-calculus/) — Math foundations

## Neuroevolution

- [NEAT original paper (Stanley & Miikkulainen, 2002)](http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf) — NeuroEvolution of Augmenting Topologies
- [Evolution Strategies as a Scalable Alternative to RL (OpenAI, 2017)](https://arxiv.org/abs/1703.03864) — GA competing with reinforcement learning
- [Uber AI: Deep Neuroevolution](https://eng.uber.com/deep-neuroevolution/) — Scaling neuroevolution

## Ecosystem Simulation

- [Lotka-Volterra equations](https://en.wikipedia.org/wiki/Lotka%E2%80%93Volterra_equations) — The math behind predator-prey dynamics
- [Artificial Life (Wikipedia)](https://en.wikipedia.org/wiki/Artificial_life) — Overview of the field
```

- [ ] **Step 9: Create initial dev log entry**

`docs/devlog/2026-03-20-project-kickoff.md`:
```markdown
# 2026-03-20 — Project Kickoff

## What happened
Started the EcoSim project. Brainstormed and designed a neuroevolution ecosystem
simulator in C++. Key decisions:

- Monorepo with standalone neural net and evolution libraries
- Grid-based 2D world with smooth visual interpolation (later)
- Neuroevolution (genetic algorithms) instead of backpropagation
- Modular sensory system: one input node per (direction, smell-type) pair
- Steady-state evolution: no generation boundaries, creatures reproduce naturally
- SDL2 viewer with neural net inspector (later phases)

## Architecture
Neural net lib + evolution lib → engine → app. Viewer attaches optionally.

## Tech stack
C++20, CMake 3.24+, Google Test, SDL2 (later), nlohmann/json.

## Next up
Scaffold the project, then TDD the neural net library starting with Layer.
```

- [ ] **Step 10: Create config/default.json**

```json
{
    "world": {
        "width": 256,
        "height": 256,
        "grass_regrow_rate": 0.01
    },
    "species": {
        "rabbit": {
            "initial_population": 200,
            "initial_energy": 100.0,
            "energy_per_tick": -0.5,
            "energy_from_grass": 30.0,
            "reproduce_energy_threshold": 150.0,
            "reproduce_energy_cost": 80.0,
            "senses": {
                "smell": {
                    "enabled": true,
                    "directions": 8,
                    "channels": ["food"],
                    "range": 10
                },
                "internal": {
                    "enabled": true,
                    "nodes": ["energy", "health", "age"]
                }
            },
            "brain": {
                "hidden_layers": [16, 16],
                "activation": "tanh"
            },
            "outputs": ["move_angle", "move_intent", "eat", "reproduce"]
        }
    },
    "evolution": {
        "mutation_rate": 0.1,
        "mutation_strength": 0.3,
        "elitism_count": 10,
        "tournament_size": 5
    }
}
```

- [ ] **Step 11: Build and verify**

```bash
cd /Users/wldarden/learning/cPlusPlus
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
./build/ecosim
```

Expected output: `ecosim v0.1.0`

Note: The library targets will have no source files yet, so we'll need to add placeholder sources or adjust CMake to handle empty STATIC libraries. If CMake errors on empty targets, add a placeholder `src/stub.cpp` with a single empty namespace to each lib.

- [ ] **Step 12: Commit**

```bash
git add -A
git commit -m "feat: scaffold project structure with CMake, GTest, clang-format"
```

---

## Task 1: Neural Net — Activation Functions

**Files:**
- Create: `libs/neuralnet/include/neuralnet/activation.h`
- Create: `libs/neuralnet/src/activation.cpp`
- Create: `libs/neuralnet/tests/activation_test.cpp`

- [ ] **Step 1: Write the failing tests**

`libs/neuralnet/tests/activation_test.cpp`:
```cpp
#include <neuralnet/activation.h>

#include <gtest/gtest.h>

#include <cmath>

namespace nn = neuralnet;

TEST(ActivationTest, ReluPositive) {
    EXPECT_FLOAT_EQ(nn::activate(nn::Activation::ReLU, 2.5f), 2.5f);
}

TEST(ActivationTest, ReluNegative) {
    EXPECT_FLOAT_EQ(nn::activate(nn::Activation::ReLU, -1.0f), 0.0f);
}

TEST(ActivationTest, ReluZero) {
    EXPECT_FLOAT_EQ(nn::activate(nn::Activation::ReLU, 0.0f), 0.0f);
}

TEST(ActivationTest, SigmoidZero) {
    EXPECT_FLOAT_EQ(nn::activate(nn::Activation::Sigmoid, 0.0f), 0.5f);
}

TEST(ActivationTest, SigmoidLargePositive) {
    EXPECT_NEAR(nn::activate(nn::Activation::Sigmoid, 10.0f), 1.0f, 1e-4f);
}

TEST(ActivationTest, SigmoidLargeNegative) {
    EXPECT_NEAR(nn::activate(nn::Activation::Sigmoid, -10.0f), 0.0f, 1e-4f);
}

TEST(ActivationTest, TanhZero) {
    EXPECT_FLOAT_EQ(nn::activate(nn::Activation::Tanh, 0.0f), 0.0f);
}

TEST(ActivationTest, TanhPositive) {
    EXPECT_NEAR(nn::activate(nn::Activation::Tanh, 1.0f), std::tanh(1.0f), 1e-6f);
}

TEST(ActivationTest, TanhNegative) {
    EXPECT_NEAR(nn::activate(nn::Activation::Tanh, -1.0f), std::tanh(-1.0f), 1e-6f);
}

TEST(ActivationTest, ActivateVectorRelu) {
    std::vector<float> vals = {-1.0f, 0.0f, 2.0f, -0.5f};
    nn::activate_inplace(nn::Activation::ReLU, vals);
    EXPECT_FLOAT_EQ(vals[0], 0.0f);
    EXPECT_FLOAT_EQ(vals[1], 0.0f);
    EXPECT_FLOAT_EQ(vals[2], 2.0f);
    EXPECT_FLOAT_EQ(vals[3], 0.0f);
}
```

- [ ] **Step 2: Register test source in CMake**

Update `libs/neuralnet/tests/CMakeLists.txt`:
```cmake
add_executable(neuralnet_tests
    activation_test.cpp
)
target_link_libraries(neuralnet_tests PRIVATE neuralnet GTest::gtest_main project_warnings)
gtest_discover_tests(neuralnet_tests)
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cmake --build build 2>&1
```

Expected: compilation error — `neuralnet/activation.h` not found.

- [ ] **Step 4: Implement activation.h**

`libs/neuralnet/include/neuralnet/activation.h`:
```cpp
#pragma once

#include <span>
#include <vector>

namespace neuralnet {

enum class Activation { ReLU, Sigmoid, Tanh };

/// Apply activation function to a single value.
[[nodiscard]] float activate(Activation func, float x) noexcept;

/// Apply activation function in-place to a vector of values.
void activate_inplace(Activation func, std::vector<float>& values) noexcept;

} // namespace neuralnet
```

- [ ] **Step 5: Implement activation.cpp**

`libs/neuralnet/src/activation.cpp`:
```cpp
#include <neuralnet/activation.h>

#include <cmath>

namespace neuralnet {

float activate(Activation func, float x) noexcept {
    switch (func) {
    case Activation::ReLU:
        return x > 0.0f ? x : 0.0f;
    case Activation::Sigmoid:
        return 1.0f / (1.0f + std::exp(-x));
    case Activation::Tanh:
        return std::tanh(x);
    }
    return x; // unreachable, silences warning
}

void activate_inplace(Activation func, std::vector<float>& values) noexcept {
    for (auto& v : values) {
        v = activate(func, v);
    }
}

} // namespace neuralnet
```

- [ ] **Step 6: Register source in CMake**

Update `libs/neuralnet/CMakeLists.txt`:
```cmake
add_library(neuralnet STATIC
    src/activation.cpp
)
target_include_directories(neuralnet PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(neuralnet PRIVATE project_warnings)

add_subdirectory(tests)
```

- [ ] **Step 7: Build and run tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure -R neuralnet
```

Expected: all 10 tests PASS.

- [ ] **Step 8: Commit**

```bash
git add libs/neuralnet/
git commit -m "feat(neuralnet): add activation functions with tests (ReLU, Sigmoid, Tanh)"
```

---

## Task 2: Neural Net — Layer

**Files:**
- Create: `libs/neuralnet/include/neuralnet/layer.h`
- Create: `libs/neuralnet/src/layer.cpp`
- Create: `libs/neuralnet/tests/layer_test.cpp`

- [ ] **Step 1: Write the failing tests**

`libs/neuralnet/tests/layer_test.cpp`:
```cpp
#include <neuralnet/layer.h>

#include <gtest/gtest.h>

#include <vector>

namespace nn = neuralnet;

TEST(LayerTest, ConstructionSetsCorrectDimensions) {
    // 3 inputs, 2 outputs
    std::vector<float> weights = {
        1.0f, 0.0f, 0.0f,  // neuron 0 weights
        0.0f, 1.0f, 0.0f   // neuron 1 weights
    };
    std::vector<float> biases = {0.0f, 0.0f};

    nn::Layer layer(3, 2, weights, biases, nn::Activation::ReLU);

    EXPECT_EQ(layer.input_size(), 3);
    EXPECT_EQ(layer.output_size(), 2);
}

TEST(LayerTest, ForwardPassIdentityWeights) {
    // 2 inputs, 2 outputs, identity-like weights, no bias, ReLU
    std::vector<float> weights = {
        1.0f, 0.0f,  // neuron 0: pass through input 0
        0.0f, 1.0f   // neuron 1: pass through input 1
    };
    std::vector<float> biases = {0.0f, 0.0f};
    nn::Layer layer(2, 2, weights, biases, nn::Activation::ReLU);

    std::vector<float> input = {3.0f, 5.0f};
    auto output = layer.forward(input);

    ASSERT_EQ(output.size(), 2);
    EXPECT_FLOAT_EQ(output[0], 3.0f);
    EXPECT_FLOAT_EQ(output[1], 5.0f);
}

TEST(LayerTest, ForwardPassWithBias) {
    std::vector<float> weights = {1.0f, 1.0f};  // 2 inputs, 1 output
    std::vector<float> biases = {-3.0f};
    nn::Layer layer(2, 1, weights, biases, nn::Activation::ReLU);

    std::vector<float> input = {1.0f, 1.0f};
    auto output = layer.forward(input);

    // (1*1 + 1*1) + (-3) = -1, ReLU(-1) = 0
    ASSERT_EQ(output.size(), 1);
    EXPECT_FLOAT_EQ(output[0], 0.0f);
}

TEST(LayerTest, ForwardPassSigmoid) {
    std::vector<float> weights = {0.0f};  // 1 input, 1 output
    std::vector<float> biases = {0.0f};
    nn::Layer layer(1, 1, weights, biases, nn::Activation::Sigmoid);

    std::vector<float> input = {0.0f};
    auto output = layer.forward(input);

    // sigmoid(0) = 0.5
    EXPECT_FLOAT_EQ(output[0], 0.5f);
}

TEST(LayerTest, GetLastActivations) {
    std::vector<float> weights = {1.0f, 0.0f, 0.0f, 1.0f};
    std::vector<float> biases = {0.0f, 0.0f};
    nn::Layer layer(2, 2, weights, biases, nn::Activation::ReLU);

    std::vector<float> input = {3.0f, -2.0f};
    layer.forward(input);

    auto activations = layer.get_last_activations();
    ASSERT_EQ(activations.size(), 2);
    EXPECT_FLOAT_EQ(activations[0], 3.0f);
    EXPECT_FLOAT_EQ(activations[1], 0.0f);  // ReLU(-2) = 0
}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cmake --build build 2>&1
```

Expected: compilation error — `neuralnet/layer.h` not found.

- [ ] **Step 3: Implement layer.h**

`libs/neuralnet/include/neuralnet/layer.h`:
```cpp
#pragma once

#include <neuralnet/activation.h>

#include <cstddef>
#include <span>
#include <vector>

namespace neuralnet {

/// A single dense layer: output = activate(weights * input + bias).
/// Weights stored in row-major order: weights[output_idx * input_size + input_idx].
class Layer {
public:
    Layer(std::size_t input_size,
          std::size_t output_size,
          std::span<const float> weights,
          std::span<const float> biases,
          Activation activation);

    /// Run the layer on an input vector. Returns the activated output.
    [[nodiscard]] std::vector<float> forward(std::span<const float> input) const;

    [[nodiscard]] std::size_t input_size() const noexcept { return input_size_; }
    [[nodiscard]] std::size_t output_size() const noexcept { return output_size_; }
    [[nodiscard]] Activation activation() const noexcept { return activation_; }

    /// Returns activation values from the last forward pass.
    [[nodiscard]] std::span<const float> get_last_activations() const noexcept;

    /// Read-only access to weights and biases.
    [[nodiscard]] std::span<const float> weights() const noexcept;
    [[nodiscard]] std::span<const float> biases() const noexcept;

private:
    std::size_t input_size_;
    std::size_t output_size_;
    Activation activation_;
    std::vector<float> weights_;  // row-major: [output_size_ x input_size_]
    std::vector<float> biases_;   // [output_size_]
    mutable std::vector<float> last_activations_;  // cached for inspector
};

} // namespace neuralnet
```

- [ ] **Step 4: Implement layer.cpp**

`libs/neuralnet/src/layer.cpp`:
```cpp
#include <neuralnet/layer.h>

#include <cassert>

namespace neuralnet {

Layer::Layer(std::size_t input_size,
             std::size_t output_size,
             std::span<const float> weights,
             std::span<const float> biases,
             Activation activation)
    : input_size_(input_size),
      output_size_(output_size),
      activation_(activation),
      weights_(weights.begin(), weights.end()),
      biases_(biases.begin(), biases.end()),
      last_activations_(output_size, 0.0f) {
    assert(weights.size() == input_size * output_size);
    assert(biases.size() == output_size);
}

std::vector<float> Layer::forward(std::span<const float> input) const {
    assert(input.size() == input_size_);

    last_activations_.resize(output_size_);

    for (std::size_t o = 0; o < output_size_; ++o) {
        float sum = biases_[o];
        for (std::size_t i = 0; i < input_size_; ++i) {
            sum += weights_[o * input_size_ + i] * input[i];
        }
        last_activations_[o] = activate(activation_, sum);
    }

    return last_activations_;
}

std::span<const float> Layer::get_last_activations() const noexcept {
    return last_activations_;
}

std::span<const float> Layer::weights() const noexcept {
    return weights_;
}

std::span<const float> Layer::biases() const noexcept {
    return biases_;
}

} // namespace neuralnet
```

- [ ] **Step 5: Update CMake sources**

Add `src/layer.cpp` to `libs/neuralnet/CMakeLists.txt` sources, and `layer_test.cpp` to tests.

- [ ] **Step 6: Build and run tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure -R neuralnet
```

Expected: all tests PASS (activation + layer tests).

- [ ] **Step 7: Commit**

```bash
git add libs/neuralnet/
git commit -m "feat(neuralnet): add Layer with forward pass, weight storage, activation caching"
```

---

## Task 3: Neural Net — Network

**Files:**
- Create: `libs/neuralnet/include/neuralnet/network.h`
- Create: `libs/neuralnet/src/network.cpp`
- Create: `libs/neuralnet/tests/network_test.cpp`

- [ ] **Step 1: Write the failing tests**

`libs/neuralnet/tests/network_test.cpp`:
```cpp
#include <neuralnet/network.h>

#include <gtest/gtest.h>

#include <numeric>
#include <vector>

namespace nn = neuralnet;

TEST(NetworkTest, ConstructFromTopologyAndWeights) {
    // 2 inputs -> 3 hidden (ReLU) -> 1 output (Sigmoid)
    nn::NetworkTopology topo;
    topo.input_size = 2;
    topo.layers = {
        {.output_size = 3, .activation = nn::Activation::ReLU},
        {.output_size = 1, .activation = nn::Activation::Sigmoid},
    };

    // Layer 0: 2*3 weights + 3 biases = 9
    // Layer 1: 3*1 weights + 1 bias = 4
    // Total: 13 floats
    std::vector<float> weights(13, 0.0f);

    auto net = nn::Network(topo, weights);
    EXPECT_EQ(net.input_size(), 2);
    EXPECT_EQ(net.output_size(), 1);
    EXPECT_EQ(net.total_weights(), 13);
}

TEST(NetworkTest, ForwardPassProducesCorrectOutputSize) {
    nn::NetworkTopology topo;
    topo.input_size = 4;
    topo.layers = {
        {.output_size = 8, .activation = nn::Activation::ReLU},
        {.output_size = 3, .activation = nn::Activation::Tanh},
    };

    std::vector<float> weights(4 * 8 + 8 + 8 * 3 + 3, 0.1f);
    auto net = nn::Network(topo, weights);

    std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
    auto output = net.forward(input);

    EXPECT_EQ(output.size(), 3);
}

TEST(NetworkTest, ForwardPassKnownValues) {
    // Single layer: 2 inputs -> 1 output (ReLU), weights=[1, 1], bias=[0]
    nn::NetworkTopology topo;
    topo.input_size = 2;
    topo.layers = {{.output_size = 1, .activation = nn::Activation::ReLU}};

    std::vector<float> weights = {1.0f, 1.0f, 0.0f};  // 2 weights + 1 bias
    auto net = nn::Network(topo, weights);

    auto output = net.forward({3.0f, 4.0f});

    ASSERT_EQ(output.size(), 1);
    EXPECT_FLOAT_EQ(output[0], 7.0f);  // (3+4) ReLU = 7
}

TEST(NetworkTest, GetAllWeightsRoundTrip) {
    nn::NetworkTopology topo;
    topo.input_size = 2;
    topo.layers = {
        {.output_size = 3, .activation = nn::Activation::ReLU},
        {.output_size = 1, .activation = nn::Activation::Sigmoid},
    };

    std::vector<float> original_weights(13);
    std::iota(original_weights.begin(), original_weights.end(), 1.0f);

    auto net = nn::Network(topo, original_weights);
    auto extracted = net.get_all_weights();

    EXPECT_EQ(extracted, original_weights);
}

TEST(NetworkTest, GetActivationsPerLayer) {
    nn::NetworkTopology topo;
    topo.input_size = 2;
    topo.layers = {
        {.output_size = 2, .activation = nn::Activation::ReLU},
        {.output_size = 1, .activation = nn::Activation::Sigmoid},
    };

    // Layer 0: identity-ish weights
    // Layer 1: sum both inputs
    std::vector<float> weights = {
        1.0f, 0.0f,   // L0 neuron 0
        0.0f, 1.0f,   // L0 neuron 1
        0.0f, 0.0f,   // L0 biases
        1.0f, 1.0f,   // L1 neuron 0
        0.0f,          // L1 bias
    };

    auto net = nn::Network(topo, weights);
    net.forward({5.0f, -3.0f});

    auto all_activations = net.get_all_activations();
    ASSERT_EQ(all_activations.size(), 2);  // 2 layers

    // Layer 0: ReLU(5) = 5, ReLU(-3) = 0
    EXPECT_FLOAT_EQ(all_activations[0][0], 5.0f);
    EXPECT_FLOAT_EQ(all_activations[0][1], 0.0f);

    // Layer 1: sigmoid(5*1 + 0*1 + 0) = sigmoid(5) ≈ 0.9933
    EXPECT_NEAR(all_activations[1][0], 0.9933f, 0.001f);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Expected: compilation error — `neuralnet/network.h` not found.

- [ ] **Step 3: Implement network.h**

`libs/neuralnet/include/neuralnet/network.h`:
```cpp
#pragma once

#include <neuralnet/activation.h>
#include <neuralnet/layer.h>

#include <cstddef>
#include <span>
#include <vector>

namespace neuralnet {

/// Describes one layer in the network topology.
struct LayerDef {
    std::size_t output_size;
    Activation activation;
};

/// Describes the full network shape (used to construct a Network from flat weights).
struct NetworkTopology {
    std::size_t input_size;
    std::vector<LayerDef> layers;
};

/// A feedforward neural network: ordered sequence of dense layers.
/// Immutable after construction — to mutate, extract weights, modify, reconstruct.
class Network {
public:
    /// Construct from a topology and a flat weight vector.
    /// The weight vector is sliced into per-layer weights and biases
    /// in order: [layer0_weights, layer0_biases, layer1_weights, layer1_biases, ...].
    Network(const NetworkTopology& topology, std::span<const float> flat_weights);

    /// Forward pass: input -> output.
    [[nodiscard]] std::vector<float> forward(std::span<const float> input) const;

    /// Extract all weights as a flat vector (same format as constructor input).
    [[nodiscard]] std::vector<float> get_all_weights() const;

    /// Get activation values per layer from the last forward pass.
    [[nodiscard]] std::vector<std::vector<float>> get_all_activations() const;

    [[nodiscard]] std::size_t input_size() const noexcept;
    [[nodiscard]] std::size_t output_size() const noexcept;
    [[nodiscard]] std::size_t total_weights() const noexcept;
    [[nodiscard]] const NetworkTopology& topology() const noexcept;

private:
    NetworkTopology topology_;
    std::vector<Layer> layers_;
    std::size_t total_weights_;
};

} // namespace neuralnet
```

- [ ] **Step 4: Implement network.cpp**

`libs/neuralnet/src/network.cpp`:
```cpp
#include <neuralnet/network.h>

#include <cassert>

namespace neuralnet {

Network::Network(const NetworkTopology& topology, std::span<const float> flat_weights)
    : topology_(topology), total_weights_(flat_weights.size()) {

    std::size_t offset = 0;
    std::size_t prev_size = topology.input_size;

    for (const auto& layer_def : topology.layers) {
        const auto weight_count = prev_size * layer_def.output_size;
        const auto bias_count = layer_def.output_size;

        assert(offset + weight_count + bias_count <= flat_weights.size());

        auto weights = flat_weights.subspan(offset, weight_count);
        offset += weight_count;

        auto biases = flat_weights.subspan(offset, bias_count);
        offset += bias_count;

        layers_.emplace_back(prev_size, layer_def.output_size, weights, biases,
                             layer_def.activation);

        prev_size = layer_def.output_size;
    }

    assert(offset == flat_weights.size());
}

std::vector<float> Network::forward(std::span<const float> input) const {
    assert(input.size() == topology_.input_size);

    std::vector<float> current(input.begin(), input.end());
    for (const auto& layer : layers_) {
        current = layer.forward(current);
    }
    return current;
}

std::vector<float> Network::get_all_weights() const {
    std::vector<float> result;
    result.reserve(total_weights_);
    for (const auto& layer : layers_) {
        auto w = layer.weights();
        result.insert(result.end(), w.begin(), w.end());
        auto b = layer.biases();
        result.insert(result.end(), b.begin(), b.end());
    }
    return result;
}

std::vector<std::vector<float>> Network::get_all_activations() const {
    std::vector<std::vector<float>> result;
    result.reserve(layers_.size());
    for (const auto& layer : layers_) {
        auto acts = layer.get_last_activations();
        result.emplace_back(acts.begin(), acts.end());
    }
    return result;
}

std::size_t Network::input_size() const noexcept {
    return topology_.input_size;
}

std::size_t Network::output_size() const noexcept {
    return layers_.empty() ? topology_.input_size : layers_.back().output_size();
}

std::size_t Network::total_weights() const noexcept {
    return total_weights_;
}

const NetworkTopology& Network::topology() const noexcept {
    return topology_;
}

} // namespace neuralnet
```

- [ ] **Step 5: Update CMake sources**

Add `src/network.cpp` to neuralnet sources, `network_test.cpp` to tests.

- [ ] **Step 6: Build and run tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure -R neuralnet
```

Expected: all tests PASS.

- [ ] **Step 7: Commit**

```bash
git add libs/neuralnet/
git commit -m "feat(neuralnet): add Network with forward pass, weight extraction, activation inspection"
```

---

## Task 4: Neural Net — Serialization

**Files:**
- Create: `libs/neuralnet/include/neuralnet/serialization.h`
- Create: `libs/neuralnet/src/serialization.cpp`
- Create: `libs/neuralnet/tests/serialization_test.cpp`

- [ ] **Step 1: Write the failing tests**

`libs/neuralnet/tests/serialization_test.cpp`:
```cpp
#include <neuralnet/network.h>
#include <neuralnet/serialization.h>

#include <gtest/gtest.h>

#include <numeric>
#include <sstream>

namespace nn = neuralnet;

TEST(SerializationTest, RoundTripBinary) {
    nn::NetworkTopology topo;
    topo.input_size = 3;
    topo.layers = {
        {.output_size = 4, .activation = nn::Activation::ReLU},
        {.output_size = 2, .activation = nn::Activation::Tanh},
    };

    std::vector<float> weights(3 * 4 + 4 + 4 * 2 + 2);
    std::iota(weights.begin(), weights.end(), 0.1f);

    auto original = nn::Network(topo, weights);

    std::stringstream ss;
    nn::serialize(original, ss);
    auto restored = nn::deserialize(ss);

    EXPECT_EQ(restored.input_size(), original.input_size());
    EXPECT_EQ(restored.output_size(), original.output_size());
    EXPECT_EQ(restored.get_all_weights(), original.get_all_weights());

    // Verify forward pass produces same result
    std::vector<float> input = {1.0f, 2.0f, 3.0f};
    EXPECT_EQ(restored.forward(input), original.forward(input));
}

TEST(SerializationTest, EmptyStreamThrows) {
    std::stringstream ss;
    EXPECT_THROW(nn::deserialize(ss), std::runtime_error);
}
```

- [ ] **Step 2: Run tests to verify they fail**

- [ ] **Step 3: Implement serialization.h**

`libs/neuralnet/include/neuralnet/serialization.h`:
```cpp
#pragma once

#include <neuralnet/network.h>

#include <iosfwd>

namespace neuralnet {

/// Serialize a network to a binary stream.
/// Format: [magic][input_size][num_layers][layer_defs...][flat_weights...]
void serialize(const Network& net, std::ostream& out);

/// Deserialize a network from a binary stream.
[[nodiscard]] Network deserialize(std::istream& in);

} // namespace neuralnet
```

- [ ] **Step 4: Implement serialization.cpp**

`libs/neuralnet/src/serialization.cpp`:
```cpp
#include <neuralnet/serialization.h>

#include <cstdint>
#include <stdexcept>

namespace neuralnet {

namespace {

constexpr uint32_t MAGIC = 0x4E4E4554;  // "NNET"

template <typename T>
void write_val(std::ostream& out, T val) {
    out.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
T read_val(std::istream& in) {
    T val;
    if (!in.read(reinterpret_cast<char*>(&val), sizeof(T))) {
        throw std::runtime_error("Unexpected end of stream");
    }
    return val;
}

} // namespace

void serialize(const Network& net, std::ostream& out) {
    const auto& topo = net.topology();

    write_val(out, MAGIC);
    write_val<uint32_t>(out, static_cast<uint32_t>(topo.input_size));
    write_val<uint32_t>(out, static_cast<uint32_t>(topo.layers.size()));

    for (const auto& layer_def : topo.layers) {
        write_val<uint32_t>(out, static_cast<uint32_t>(layer_def.output_size));
        write_val<uint32_t>(out, static_cast<uint32_t>(layer_def.activation));
    }

    auto weights = net.get_all_weights();
    write_val<uint32_t>(out, static_cast<uint32_t>(weights.size()));
    out.write(reinterpret_cast<const char*>(weights.data()),
              static_cast<std::streamsize>(weights.size() * sizeof(float)));
}

Network deserialize(std::istream& in) {
    auto magic = read_val<uint32_t>(in);
    if (magic != MAGIC) {
        throw std::runtime_error("Invalid network file: bad magic number");
    }

    NetworkTopology topo;
    topo.input_size = read_val<uint32_t>(in);
    auto num_layers = read_val<uint32_t>(in);

    topo.layers.resize(num_layers);
    for (auto& layer_def : topo.layers) {
        layer_def.output_size = read_val<uint32_t>(in);
        layer_def.activation = static_cast<Activation>(read_val<uint32_t>(in));
    }

    auto weight_count = read_val<uint32_t>(in);
    std::vector<float> weights(weight_count);
    if (!in.read(reinterpret_cast<char*>(weights.data()),
                 static_cast<std::streamsize>(weight_count * sizeof(float)))) {
        throw std::runtime_error("Unexpected end of stream reading weights");
    }

    return Network(topo, weights);
}

} // namespace neuralnet
```

- [ ] **Step 5: Update CMake, build, run tests**

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add libs/neuralnet/
git commit -m "feat(neuralnet): add binary serialization/deserialization"
```

---

## Task 5: Evolution Library — Genome & Mutation

**Files:**
- Create: `libs/evolve/include/evolve/genome.h`
- Create: `libs/evolve/src/genome.cpp`
- Create: `libs/evolve/tests/genome_test.cpp`

- [ ] **Step 1: Write the failing tests**

`libs/evolve/tests/genome_test.cpp`:
```cpp
#include <evolve/genome.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

namespace ev = evolve;

TEST(GenomeTest, ConstructWithSize) {
    ev::Genome g(10);
    EXPECT_EQ(g.genes().size(), 10);
    EXPECT_FLOAT_EQ(g.fitness(), 0.0f);
}

TEST(GenomeTest, ConstructWithValues) {
    std::vector<float> vals = {1.0f, 2.0f, 3.0f};
    ev::Genome g(vals);
    EXPECT_EQ(g.genes(), vals);
}

TEST(GenomeTest, RandomInitProducesValuesInRange) {
    auto g = ev::Genome::random(100, -1.0f, 1.0f);
    for (float v : g.genes()) {
        EXPECT_GE(v, -1.0f);
        EXPECT_LE(v, 1.0f);
    }
}

TEST(GenomeTest, MutateChangesAtLeastOneGene) {
    auto g = ev::Genome::random(100, -1.0f, 1.0f);
    auto original = g.genes();

    ev::MutationConfig config{.rate = 1.0f, .strength = 0.5f};
    std::mt19937 rng(42);
    ev::mutate(g, config, rng);

    EXPECT_NE(g.genes(), original);
}

TEST(GenomeTest, MutateWithZeroRateChangesNothing) {
    std::vector<float> vals = {1.0f, 2.0f, 3.0f};
    ev::Genome g(vals);

    ev::MutationConfig config{.rate = 0.0f, .strength = 0.5f};
    std::mt19937 rng(42);
    ev::mutate(g, config, rng);

    EXPECT_EQ(g.genes(), vals);
}

TEST(GenomeTest, CrossoverUniformProducesCorrectSize) {
    ev::Genome a(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    ev::Genome b(std::vector<float>{5.0f, 6.0f, 7.0f, 8.0f});

    std::mt19937 rng(42);
    auto child = ev::crossover_uniform(a, b, rng);

    EXPECT_EQ(child.genes().size(), 4);
    // Every gene should come from parent a or b
    for (std::size_t i = 0; i < 4; ++i) {
        float v = child.genes()[i];
        EXPECT_TRUE(v == a.genes()[i] || v == b.genes()[i]);
    }
}

TEST(GenomeTest, CrossoverSinglePoint) {
    ev::Genome a(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});
    ev::Genome b(std::vector<float>{2.0f, 2.0f, 2.0f, 2.0f});

    std::mt19937 rng(42);
    auto child = ev::crossover_single_point(a, b, rng);

    EXPECT_EQ(child.genes().size(), 4);
    // Should have a prefix from one parent and suffix from the other
    bool found_switch = false;
    for (std::size_t i = 1; i < 4; ++i) {
        if (child.genes()[i] != child.genes()[i - 1]) {
            found_switch = true;
        }
    }
    EXPECT_TRUE(found_switch);
}
```

- [ ] **Step 2: Run tests to verify they fail**

- [ ] **Step 3: Implement genome.h**

`libs/evolve/include/evolve/genome.h`:
```cpp
#pragma once

#include <random>
#include <span>
#include <vector>

namespace evolve {

struct MutationConfig {
    float rate = 0.1f;      // probability of each gene being mutated
    float strength = 0.3f;  // std deviation of Gaussian noise
};

class Genome {
public:
    /// Construct with a given size, all genes zeroed.
    explicit Genome(std::size_t size);

    /// Construct from existing gene values.
    explicit Genome(std::vector<float> genes);

    /// Create a genome with random values uniformly distributed in [min, max].
    [[nodiscard]] static Genome random(std::size_t size, float min, float max,
                                       std::mt19937& rng);
    /// Convenience overload with default RNG (seeded from random_device).
    [[nodiscard]] static Genome random(std::size_t size, float min, float max);

    [[nodiscard]] std::vector<float>& genes() noexcept { return genes_; }
    [[nodiscard]] const std::vector<float>& genes() const noexcept { return genes_; }

    [[nodiscard]] float fitness() const noexcept { return fitness_; }
    void set_fitness(float f) noexcept { fitness_ = f; }

private:
    std::vector<float> genes_;
    float fitness_ = 0.0f;
};

/// Apply Gaussian mutation in-place.
void mutate(Genome& genome, const MutationConfig& config, std::mt19937& rng);

/// Uniform crossover: each gene randomly from parent a or b.
[[nodiscard]] Genome crossover_uniform(const Genome& a, const Genome& b, std::mt19937& rng);

/// Single-point crossover: prefix from a, suffix from b (split point random).
[[nodiscard]] Genome crossover_single_point(const Genome& a, const Genome& b, std::mt19937& rng);

} // namespace evolve
```

- [ ] **Step 4: Implement genome.cpp**

`libs/evolve/src/genome.cpp`:
```cpp
#include <evolve/genome.h>

#include <cassert>

namespace evolve {

Genome::Genome(std::size_t size) : genes_(size, 0.0f) {}

Genome::Genome(std::vector<float> genes) : genes_(std::move(genes)) {}

Genome Genome::random(std::size_t size, float min, float max, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(min, max);
    std::vector<float> genes(size);
    for (auto& g : genes) {
        g = dist(rng);
    }
    return Genome(std::move(genes));
}

Genome Genome::random(std::size_t size, float min, float max) {
    std::random_device rd;
    std::mt19937 rng(rd());
    return random(size, min, max, rng);
}

void mutate(Genome& genome, const MutationConfig& config, std::mt19937& rng) {
    std::uniform_real_distribution<float> chance(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, config.strength);

    for (auto& gene : genome.genes()) {
        if (chance(rng) < config.rate) {
            gene += noise(rng);
        }
    }
}

Genome crossover_uniform(const Genome& a, const Genome& b, std::mt19937& rng) {
    assert(a.genes().size() == b.genes().size());

    std::uniform_int_distribution<int> coin(0, 1);
    std::vector<float> child_genes(a.genes().size());

    for (std::size_t i = 0; i < child_genes.size(); ++i) {
        child_genes[i] = coin(rng) ? a.genes()[i] : b.genes()[i];
    }

    return Genome(std::move(child_genes));
}

Genome crossover_single_point(const Genome& a, const Genome& b, std::mt19937& rng) {
    assert(a.genes().size() == b.genes().size());
    const auto size = a.genes().size();

    std::uniform_int_distribution<std::size_t> dist(1, size - 1);
    const auto split = dist(rng);

    std::vector<float> child_genes(size);
    for (std::size_t i = 0; i < split; ++i) {
        child_genes[i] = a.genes()[i];
    }
    for (std::size_t i = split; i < size; ++i) {
        child_genes[i] = b.genes()[i];
    }

    return Genome(std::move(child_genes));
}

} // namespace evolve
```

- [ ] **Step 5: Update CMake, build, run tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure -R evolve
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add libs/evolve/
git commit -m "feat(evolve): add Genome with mutation and crossover operators"
```

---

## Task 6: Evolution Library — Population & Selection

**Files:**
- Create: `libs/evolve/include/evolve/population.h`
- Create: `libs/evolve/src/population.cpp`
- Create: `libs/evolve/tests/population_test.cpp`

- [ ] **Step 1: Write the failing tests**

`libs/evolve/tests/population_test.cpp`:
```cpp
#include <evolve/population.h>

#include <gtest/gtest.h>

#include <algorithm>

namespace ev = evolve;

TEST(PopulationTest, InitializeWithRandomGenomes) {
    ev::EvolutionConfig config{
        .genome_size = 10,
        .population_size = 50,
    };

    std::mt19937 rng(42);
    ev::Population pop(config, rng);

    EXPECT_EQ(pop.size(), 50);
    for (std::size_t i = 0; i < pop.size(); ++i) {
        EXPECT_EQ(pop.genome(i).genes().size(), 10);
    }
}

TEST(PopulationTest, TournamentSelectionPicksFittest) {
    ev::EvolutionConfig config{
        .genome_size = 5,
        .population_size = 10,
        .tournament_size = 10,  // entire population = always picks best
    };

    std::mt19937 rng(42);
    ev::Population pop(config, rng);

    // Set fitness: genome 7 is the best
    for (std::size_t i = 0; i < pop.size(); ++i) {
        pop.genome(i).set_fitness(static_cast<float>(i));
    }

    auto& selected = pop.tournament_select(rng);
    EXPECT_FLOAT_EQ(selected.fitness(), 9.0f);
}

TEST(PopulationTest, EvolvePreservesElites) {
    ev::EvolutionConfig config{
        .genome_size = 5,
        .population_size = 20,
        .mutation = {.rate = 0.5f, .strength = 1.0f},
        .elitism_count = 2,
        .tournament_size = 3,
    };

    std::mt19937 rng(42);
    ev::Population pop(config, rng);

    // Assign fitness
    for (std::size_t i = 0; i < pop.size(); ++i) {
        pop.genome(i).set_fitness(static_cast<float>(i));
    }

    // Remember the top 2 genomes
    auto best_genes = pop.genome(19).genes();
    auto second_genes = pop.genome(18).genes();

    pop.evolve(rng);

    // After evolution, the top 2 should still be present (elitism)
    EXPECT_EQ(pop.size(), 20);

    bool found_best = false;
    bool found_second = false;
    for (std::size_t i = 0; i < pop.size(); ++i) {
        if (pop.genome(i).genes() == best_genes) found_best = true;
        if (pop.genome(i).genes() == second_genes) found_second = true;
    }
    EXPECT_TRUE(found_best);
    EXPECT_TRUE(found_second);
}

TEST(PopulationTest, EvolveProducesSamePopulationSize) {
    ev::EvolutionConfig config{
        .genome_size = 10,
        .population_size = 30,
        .tournament_size = 3,
    };

    std::mt19937 rng(42);
    ev::Population pop(config, rng);

    for (std::size_t i = 0; i < pop.size(); ++i) {
        pop.genome(i).set_fitness(static_cast<float>(i));
    }

    pop.evolve(rng);
    EXPECT_EQ(pop.size(), 30);
}
```

- [ ] **Step 2: Run tests to verify they fail**

- [ ] **Step 3: Implement population.h**

`libs/evolve/include/evolve/population.h`:
```cpp
#pragma once

#include <evolve/genome.h>

#include <cstddef>
#include <random>
#include <vector>

namespace evolve {

struct EvolutionConfig {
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
    /// Initialize with random genomes.
    Population(const EvolutionConfig& config, std::mt19937& rng);

    /// Run one generation: select parents, crossover, mutate, replace population.
    void evolve(std::mt19937& rng);

    /// Tournament selection: pick tournament_size random genomes, return the fittest.
    [[nodiscard]] const Genome& tournament_select(std::mt19937& rng) const;

    [[nodiscard]] std::size_t size() const noexcept { return genomes_.size(); }
    [[nodiscard]] Genome& genome(std::size_t index) { return genomes_[index]; }
    [[nodiscard]] const Genome& genome(std::size_t index) const { return genomes_[index]; }

private:
    EvolutionConfig config_;
    std::vector<Genome> genomes_;
};

} // namespace evolve
```

- [ ] **Step 4: Implement population.cpp**

`libs/evolve/src/population.cpp`:
```cpp
#include <evolve/population.h>

#include <algorithm>
#include <cassert>

namespace evolve {

Population::Population(const EvolutionConfig& config, std::mt19937& rng) : config_(config) {
    genomes_.reserve(config.population_size);
    for (std::size_t i = 0; i < config.population_size; ++i) {
        genomes_.push_back(
            Genome::random(config.genome_size, config.init_weight_min, config.init_weight_max, rng));
    }
}

const Genome& Population::tournament_select(std::mt19937& rng) const {
    assert(!genomes_.empty());
    std::uniform_int_distribution<std::size_t> dist(0, genomes_.size() - 1);

    std::size_t best_idx = dist(rng);
    for (std::size_t i = 1; i < config_.tournament_size; ++i) {
        auto candidate = dist(rng);
        if (genomes_[candidate].fitness() > genomes_[best_idx].fitness()) {
            best_idx = candidate;
        }
    }
    return genomes_[best_idx];
}

void Population::evolve(std::mt19937& rng) {
    // Sort by fitness descending for elitism
    std::sort(genomes_.begin(), genomes_.end(),
              [](const Genome& a, const Genome& b) { return a.fitness() > b.fitness(); });

    std::vector<Genome> next_gen;
    next_gen.reserve(config_.population_size);

    // Elitism: carry over top N unchanged
    for (std::size_t i = 0; i < config_.elitism_count && i < genomes_.size(); ++i) {
        next_gen.push_back(Genome(genomes_[i].genes()));
    }

    // Fill the rest with offspring
    while (next_gen.size() < config_.population_size) {
        const auto& parent_a = tournament_select(rng);
        const auto& parent_b = tournament_select(rng);
        auto child = crossover_uniform(parent_a, parent_b, rng);
        mutate(child, config_.mutation, rng);
        next_gen.push_back(std::move(child));
    }

    genomes_ = std::move(next_gen);
}

} // namespace evolve
```

- [ ] **Step 5: Update CMake, build, run tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure -R evolve
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add libs/evolve/
git commit -m "feat(evolve): add Population with tournament selection, elitism, generational evolution"
```

---

## Task 7: Engine — World Grid

**Files:**
- Create: `engine/include/engine/world.h`
- Create: `engine/src/world.cpp`
- Create: `engine/tests/world_test.cpp`

- [ ] **Step 1: Write the failing tests**

`engine/tests/world_test.cpp`:
```cpp
#include <engine/world.h>

#include <gtest/gtest.h>

namespace eng = engine;

TEST(WorldTest, ConstructWithDimensions) {
    eng::World world(64, 64);
    EXPECT_EQ(world.width(), 64);
    EXPECT_EQ(world.height(), 64);
}

TEST(WorldTest, AllCellsStartWithFullGrass) {
    eng::World world(4, 4);
    for (std::size_t y = 0; y < 4; ++y) {
        for (std::size_t x = 0; x < 4; ++x) {
            EXPECT_FLOAT_EQ(world.cell(x, y).grass, 1.0f);
        }
    }
}

TEST(WorldTest, EatGrassReducesLevel) {
    eng::World world(4, 4);
    float eaten = world.eat_grass(1, 1, 0.5f);
    EXPECT_FLOAT_EQ(eaten, 0.5f);
    EXPECT_FLOAT_EQ(world.cell(1, 1).grass, 0.5f);
}

TEST(WorldTest, EatGrassCannotExceedAvailable) {
    eng::World world(4, 4);
    world.eat_grass(0, 0, 0.8f);
    float eaten = world.eat_grass(0, 0, 0.5f);
    EXPECT_FLOAT_EQ(eaten, 0.2f);  // only 0.2 left
    EXPECT_NEAR(world.cell(0, 0).grass, 0.0f, 1e-6f);
}

TEST(WorldTest, GrassRegrows) {
    eng::World world(4, 4);
    world.eat_grass(2, 2, 1.0f);  // fully depleted
    EXPECT_FLOAT_EQ(world.cell(2, 2).grass, 0.0f);

    world.regrow_grass(0.1f);
    EXPECT_FLOAT_EQ(world.cell(2, 2).grass, 0.1f);
}

TEST(WorldTest, GrassDoesNotExceedMax) {
    eng::World world(4, 4);
    world.regrow_grass(0.5f);  // already at 1.0
    EXPECT_FLOAT_EQ(world.cell(0, 0).grass, 1.0f);
}

TEST(WorldTest, WrapCoordinates) {
    eng::World world(10, 10);
    // Negative wrapping
    auto [wx, wy] = world.wrap(-1, -1);
    EXPECT_EQ(wx, 9);
    EXPECT_EQ(wy, 9);

    // Over-boundary wrapping
    auto [wx2, wy2] = world.wrap(10, 10);
    EXPECT_EQ(wx2, 0);
    EXPECT_EQ(wy2, 0);
}
```

- [ ] **Step 2: Run tests to verify they fail**

- [ ] **Step 3: Implement world.h**

`engine/include/engine/world.h`:
```cpp
#pragma once

#include <cstddef>
#include <tuple>
#include <vector>

namespace engine {

struct Cell {
    float grass = 1.0f;  // 0.0 = depleted, 1.0 = fully grown
};

class World {
public:
    World(std::size_t width, std::size_t height);

    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t height() const noexcept { return height_; }

    [[nodiscard]] const Cell& cell(std::size_t x, std::size_t y) const;
    [[nodiscard]] Cell& cell(std::size_t x, std::size_t y);

    /// Eat up to `amount` grass from a cell. Returns the actual amount eaten.
    float eat_grass(std::size_t x, std::size_t y, float amount);

    /// Regrow all grass by the given rate (clamped to 1.0).
    void regrow_grass(float rate);

    /// Wrap coordinates to world boundaries (toroidal world).
    [[nodiscard]] std::tuple<std::size_t, std::size_t> wrap(int x, int y) const;

private:
    std::size_t width_;
    std::size_t height_;
    std::vector<Cell> cells_;  // row-major: cells_[y * width_ + x]
};

} // namespace engine
```

- [ ] **Step 4: Implement world.cpp**

`engine/src/world.cpp`:
```cpp
#include <engine/world.h>

#include <algorithm>
#include <cassert>

namespace engine {

World::World(std::size_t width, std::size_t height)
    : width_(width), height_(height), cells_(width * height) {}

const Cell& World::cell(std::size_t x, std::size_t y) const {
    assert(x < width_ && y < height_);
    return cells_[y * width_ + x];
}

Cell& World::cell(std::size_t x, std::size_t y) {
    assert(x < width_ && y < height_);
    return cells_[y * width_ + x];
}

float World::eat_grass(std::size_t x, std::size_t y, float amount) {
    auto& c = cell(x, y);
    float eaten = std::min(amount, c.grass);
    c.grass -= eaten;
    return eaten;
}

void World::regrow_grass(float rate) {
    for (auto& c : cells_) {
        c.grass = std::min(1.0f, c.grass + rate);
    }
}

std::tuple<std::size_t, std::size_t> World::wrap(int x, int y) const {
    auto w = static_cast<int>(width_);
    auto h = static_cast<int>(height_);
    return {static_cast<std::size_t>(((x % w) + w) % w),
            static_cast<std::size_t>(((y % h) + h) % h)};
}

} // namespace engine
```

- [ ] **Step 5: Update CMake, build, run tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure -R engine
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add engine/
git commit -m "feat(engine): add World grid with grass growth, eating, and toroidal wrapping"
```

---

## Task 8: Engine — Creature & Sensory System

**Files:**
- Create: `engine/include/engine/creature.h`
- Create: `engine/include/engine/senses.h`
- Create: `engine/src/senses.cpp`
- Create: `engine/tests/senses_test.cpp`

- [ ] **Step 1: Write the failing tests**

`engine/tests/senses_test.cpp`:
```cpp
#include <engine/creature.h>
#include <engine/senses.h>
#include <engine/world.h>

#include <gtest/gtest.h>

namespace eng = engine;

TEST(SmellSenseTest, DetectsFoodInCorrectDirection) {
    eng::World world(20, 20);
    // Grass is already at 1.0 everywhere

    // Creature at (10, 10), range 5
    eng::SmellConfig smell_config{
        .channels = {eng::SmellChannel::Food},
        .range = 5,
    };

    // Eat all grass except to the east
    for (int dy = -5; dy <= 5; ++dy) {
        for (int dx = -5; dx <= 5; ++dx) {
            if (dx <= 0 || dy != 0) {  // eat everything except east (dx>0, dy==0)
                auto [wx, wy] = world.wrap(10 + dx, 10 + dy);
                world.eat_grass(wx, wy, 1.0f);
            }
        }
    }

    auto inputs = eng::compute_smell(world, 10, 10, smell_config);

    // East direction (index 2 of 8: N=0, NE=1, E=2, SE=3, S=4, SW=5, W=6, NW=7)
    // Should have the strongest food signal
    float east_signal = inputs[2];  // channel 0 (food), direction 2 (east)
    EXPECT_GT(east_signal, 0.0f);

    // West should be zero (no grass)
    float west_signal = inputs[6];  // channel 0, direction 6 (west)
    EXPECT_FLOAT_EQ(west_signal, 0.0f);
}

TEST(SmellSenseTest, OutputSizeMatchesConfig) {
    eng::World world(10, 10);
    eng::SmellConfig config{
        .channels = {eng::SmellChannel::Food},
        .range = 3,
    };

    auto inputs = eng::compute_smell(world, 5, 5, config);
    // 8 directions * 1 channel = 8
    EXPECT_EQ(inputs.size(), 8);
}

TEST(InternalSenseTest, NormalizesValues) {
    eng::CreatureState state{
        .energy = 50.0f,
        .max_energy = 200.0f,
        .health = 80.0f,
        .max_health = 100.0f,
        .age = 500,
        .max_age = 1000,
    };

    auto inputs = eng::compute_internal_sense(state);
    ASSERT_EQ(inputs.size(), 3);
    EXPECT_FLOAT_EQ(inputs[0], 0.25f);   // energy: 50/200
    EXPECT_FLOAT_EQ(inputs[1], 0.80f);   // health: 80/100
    EXPECT_FLOAT_EQ(inputs[2], 0.50f);   // age: 500/1000
}
```

- [ ] **Step 2: Run tests to verify they fail**

- [ ] **Step 3: Implement creature.h**

`engine/include/engine/creature.h`:
```cpp
#pragma once

#include <neuralnet/network.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace engine {

enum class Species : uint8_t { Rabbit, Wolf };

struct CreatureState {
    float energy = 100.0f;
    float max_energy = 200.0f;
    float health = 100.0f;
    float max_health = 100.0f;
    uint32_t age = 0;
    uint32_t max_age = 1000;
};

struct PendingAction {
    int move_dx = 0;
    int move_dy = 0;
    bool wants_to_eat = false;
    bool wants_to_reproduce = false;
};

struct Creature {
    std::size_t id;
    Species species;
    std::size_t x;
    std::size_t y;
    CreatureState state;
    std::unique_ptr<neuralnet::Network> brain;
    std::vector<float> genome_data;  // flat weights, for reproduction
    PendingAction action;  // filled during sense_and_think, consumed during act/reproduce

    [[nodiscard]] bool is_alive() const noexcept {
        return state.energy > 0.0f && state.health > 0.0f && state.age < state.max_age;
    }
};

} // namespace engine
```

- [ ] **Step 4: Implement senses.h**

`engine/include/engine/senses.h`:
```cpp
#pragma once

#include <engine/creature.h>
#include <engine/world.h>

#include <vector>

namespace engine {

/// Phase 1-2: Food only. Predator/Mate channels added in Phase 3
/// when compute_smell gains access to creature positions.
enum class SmellChannel : uint8_t { Food };

struct SmellConfig {
    std::vector<SmellChannel> channels;
    int range = 10;
};

/// Compute smell inputs for a creature at (cx, cy).
/// Returns 8 * channels.size() floats: for each channel, 8 directional intensities.
/// Directions: N=0, NE=1, E=2, SE=3, S=4, SW=5, W=6, NW=7.
[[nodiscard]] std::vector<float> compute_smell(
    const World& world,
    std::size_t cx, std::size_t cy,
    const SmellConfig& config);

/// Compute internal sense inputs from creature state.
/// Returns 3 floats: normalized energy, health, age.
[[nodiscard]] std::vector<float> compute_internal_sense(const CreatureState& state);

} // namespace engine
```

- [ ] **Step 5: Implement senses.cpp**

`engine/src/senses.cpp`:
```cpp
#include <engine/senses.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace engine {

namespace {

// 8 directions: N, NE, E, SE, S, SW, W, NW
constexpr std::array<std::pair<int, int>, 8> DIRECTIONS = {{
    {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1},
}};

} // namespace

std::vector<float> compute_smell(
    const World& world,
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

            const auto& cell = world.cell(wx, wy);

            // Intensity falls off with distance
            float intensity = 1.0f / static_cast<float>(dist);

            for (std::size_t ch = 0; ch < num_channels; ++ch) {
                float signal = 0.0f;
                switch (config.channels[ch]) {
                case SmellChannel::Food:
                    signal = cell.grass * intensity;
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

- [ ] **Step 6: Update CMake, build, run tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure -R engine
```

Expected: all tests PASS.

- [ ] **Step 7: Commit**

```bash
git add engine/
git commit -m "feat(engine): add Creature, SmellSense, InternalSense with modular config"
```

---

## Task 9: Engine — Simulation Tick Loop

**Files:**
- Create: `engine/include/engine/sim.h`
- Create: `engine/include/engine/sim_config.h`
- Create: `engine/src/sim.cpp`
- Create: `engine/tests/sim_test.cpp`

- [ ] **Step 1: Write the failing tests**

`engine/tests/sim_test.cpp`:
```cpp
#include <engine/sim.h>

#include <gtest/gtest.h>

namespace eng = engine;

TEST(SimTest, InitializesWithCorrectPopulation) {
    eng::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 20;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Food}, .range = 5};

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    EXPECT_EQ(sim.creature_count(), 20);
    EXPECT_EQ(sim.world().width(), 32);
}

TEST(SimTest, TickAdvancesState) {
    eng::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 10;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Food}, .range = 5};
    config.rabbit.energy_per_tick = -1.0f;

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    auto tick_before = sim.tick_count();
    sim.step(rng);
    EXPECT_EQ(sim.tick_count(), tick_before + 1);
}

TEST(SimTest, CreaturesDieWithoutFood) {
    eng::SimConfig config;
    config.world_width = 4;
    config.world_height = 4;
    config.initial_rabbit_count = 5;
    config.grass_regrow_rate = 0.0f;  // no regrowth
    config.rabbit.hidden_layers = {4};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Food}, .range = 2};
    config.rabbit.initial_energy = 10.0f;
    config.rabbit.energy_per_tick = -2.0f;

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    // Run enough ticks that energy should drain
    for (int i = 0; i < 20; ++i) {
        sim.step(rng);
    }

    // Some or all creatures should have died
    EXPECT_LT(sim.creature_count(), 5);
}

TEST(SimTest, GetStats) {
    eng::SimConfig config;
    config.world_width = 16;
    config.world_height = 16;
    config.initial_rabbit_count = 10;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Food}, .range = 3};

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    auto stats = sim.stats();
    EXPECT_EQ(stats.rabbit_count, 10);
    EXPECT_EQ(stats.wolf_count, 0);
    EXPECT_EQ(stats.tick, 0);
}
```

- [ ] **Step 2: Run tests to verify they fail**

- [ ] **Step 3: Implement sim_config.h**

`engine/include/engine/sim_config.h`:
```cpp
#pragma once

#include <engine/senses.h>

#include <neuralnet/activation.h>

#include <cstddef>
#include <vector>

namespace engine {

struct SpeciesConfig {
    std::vector<std::size_t> hidden_layers = {16, 16};
    neuralnet::Activation activation = neuralnet::Activation::Tanh;
    SmellConfig smell;
    float initial_energy = 100.0f;
    float max_energy = 200.0f;
    float energy_per_tick = -0.5f;
    float energy_from_food = 30.0f;
    float reproduce_energy_threshold = 150.0f;
    float reproduce_energy_cost = 80.0f;
};

struct SimConfig {
    std::size_t world_width = 256;
    std::size_t world_height = 256;
    float grass_regrow_rate = 0.01f;
    std::size_t initial_rabbit_count = 200;
    SpeciesConfig rabbit;

    // Evolution
    float mutation_rate = 0.1f;
    float mutation_strength = 0.3f;
};

} // namespace engine
```

- [ ] **Step 4: Implement sim.h**

`engine/include/engine/sim.h`:
```cpp
#pragma once

#include <engine/creature.h>
#include <engine/sim_config.h>
#include <engine/world.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace engine {

struct SimStats {
    uint64_t tick = 0;
    std::size_t rabbit_count = 0;
    std::size_t wolf_count = 0;
    std::size_t births = 0;
    std::size_t deaths = 0;
    float avg_energy = 0.0f;
};

class Simulation {
public:
    Simulation(const SimConfig& config, std::mt19937& rng);

    /// Advance the simulation by one tick.
    void step(std::mt19937& rng);

    [[nodiscard]] const World& world() const noexcept { return world_; }
    [[nodiscard]] std::size_t creature_count() const noexcept { return creatures_.size(); }
    [[nodiscard]] uint64_t tick_count() const noexcept { return tick_; }
    [[nodiscard]] SimStats stats() const;
    [[nodiscard]] const std::vector<Creature>& creatures() const noexcept { return creatures_; }

private:
    void spawn_rabbit(std::mt19937& rng);
    void sense_and_think();
    void act(std::mt19937& rng);
    void update();
    void cull();
    void reproduce(std::mt19937& rng);

    /// Compute the total input size for a rabbit's brain.
    [[nodiscard]] std::size_t rabbit_input_size() const;
    /// Compute the total output size for a rabbit's brain.
    [[nodiscard]] static constexpr std::size_t rabbit_output_size() { return 4; }
    // outputs: move_angle(1), move_intent(1), eat(1), reproduce(1)

    SimConfig config_;
    World world_;
    std::vector<Creature> creatures_;
    uint64_t tick_ = 0;
    std::size_t next_id_ = 0;
};

} // namespace engine
```

- [ ] **Step 5: Implement sim.cpp**

`engine/src/sim.cpp`:
```cpp
#include <engine/sim.h>

#include <engine/senses.h>

#include <evolve/genome.h>

#include <neuralnet/network.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

namespace engine {

namespace {

constexpr std::array<std::pair<int, int>, 8> DIRECTIONS = {{
    {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1},
}};

neuralnet::NetworkTopology make_rabbit_topology(std::size_t input_size,
                                                 const SpeciesConfig& species) {
    neuralnet::NetworkTopology topo;
    topo.input_size = input_size;
    for (auto hidden_size : species.hidden_layers) {
        topo.layers.push_back({.output_size = hidden_size, .activation = species.activation});
    }
    // Output layer: move_angle, move_intent, eat, reproduce
    topo.layers.push_back({.output_size = 4, .activation = neuralnet::Activation::Tanh});
    return topo;
}

std::size_t count_weights(const neuralnet::NetworkTopology& topo) {
    std::size_t total = 0;
    std::size_t prev = topo.input_size;
    for (const auto& layer : topo.layers) {
        total += prev * layer.output_size + layer.output_size;
        prev = layer.output_size;
    }
    return total;
}

} // namespace

Simulation::Simulation(const SimConfig& config, std::mt19937& rng)
    : config_(config), world_(config.world_width, config.world_height) {

    creatures_.reserve(config.initial_rabbit_count);
    for (std::size_t i = 0; i < config.initial_rabbit_count; ++i) {
        spawn_rabbit(rng);
    }
}

std::size_t Simulation::rabbit_input_size() const {
    std::size_t size = 0;
    size += 8 * config_.rabbit.smell.channels.size();  // smell
    size += 3;                                           // internal sense
    return size;
}

void Simulation::spawn_rabbit(std::mt19937& rng) {
    auto topo = make_rabbit_topology(rabbit_input_size(), config_.rabbit);
    auto genome_size = count_weights(topo);

    auto genome = evolve::Genome::random(genome_size, -1.0f, 1.0f, rng);

    std::uniform_int_distribution<std::size_t> x_dist(0, world_.width() - 1);
    std::uniform_int_distribution<std::size_t> y_dist(0, world_.height() - 1);

    Creature c;
    c.id = next_id_++;
    c.species = Species::Rabbit;
    c.x = x_dist(rng);
    c.y = y_dist(rng);
    c.state.energy = config_.rabbit.initial_energy;
    c.state.max_energy = config_.rabbit.max_energy;
    c.genome_data = genome.genes();
    c.brain = std::make_unique<neuralnet::Network>(topo, c.genome_data);

    creatures_.push_back(std::move(c));
}

void Simulation::sense_and_think() {
    for (auto& creature : creatures_) {
        // Build input vector
        std::vector<float> input;
        auto smell = compute_smell(world_, creature.x, creature.y, config_.rabbit.smell);
        input.insert(input.end(), smell.begin(), smell.end());

        auto internal = compute_internal_sense(creature.state);
        input.insert(input.end(), internal.begin(), internal.end());

        // Forward pass
        auto output = creature.brain->forward(input);

        // Decode outputs into creature's action
        auto& action = creature.action;

        // move_angle: tanh output in [-1, 1] mapped to direction index 0-7
        float angle_normalized = (output[0] + 1.0f) / 2.0f;  // [0, 1]
        int dir_idx = static_cast<int>(angle_normalized * 7.99f);
        dir_idx = std::clamp(dir_idx, 0, 7);
        auto [dx, dy] = DIRECTIONS[static_cast<std::size_t>(dir_idx)];

        // move_intent: positive = move
        bool wants_move = output[1] > 0.0f;
        action.move_dx = wants_move ? dx : 0;
        action.move_dy = wants_move ? dy : 0;

        // eat: positive = try to eat
        action.wants_to_eat = output[2] > 0.0f;

        // reproduce: positive = try to reproduce
        action.wants_to_reproduce = output[3] > 0.0f;
    }
}

void Simulation::act(std::mt19937& rng) {
    for (auto& creature : creatures_) {
        const auto& action = creature.action;

        // Move
        if (action.move_dx != 0 || action.move_dy != 0) {
            auto [nx, ny] = world_.wrap(
                static_cast<int>(creature.x) + action.move_dx,
                static_cast<int>(creature.y) + action.move_dy);
            creature.x = nx;
            creature.y = ny;
        }

        // Eat
        if (action.wants_to_eat && creature.species == Species::Rabbit) {
            float eaten = world_.eat_grass(creature.x, creature.y, 0.5f);
            creature.state.energy += eaten * config_.rabbit.energy_from_food;
            creature.state.energy = std::min(creature.state.energy, creature.state.max_energy);
        }
    }
}

void Simulation::update() {
    for (auto& creature : creatures_) {
        creature.state.energy += config_.rabbit.energy_per_tick;
        creature.state.age++;
    }
    world_.regrow_grass(config_.grass_regrow_rate);
}

void Simulation::cull() {
    std::erase_if(creatures_, [](const Creature& c) { return !c.is_alive(); });
}

void Simulation::reproduce(std::mt19937& rng) {
    auto topo = make_rabbit_topology(rabbit_input_size(), config_.rabbit);
    evolve::MutationConfig mut_config{
        .rate = config_.mutation_rate,
        .strength = config_.mutation_strength,
    };

    std::vector<Creature> offspring;

    for (auto& creature : creatures_) {
        if (creature.action.wants_to_reproduce &&
            creature.state.energy >= config_.rabbit.reproduce_energy_threshold) {

            creature.state.energy -= config_.rabbit.reproduce_energy_cost;

            // Create mutated offspring
            evolve::Genome child_genome(creature.genome_data);
            evolve::mutate(child_genome, mut_config, rng);

            Creature child;
            child.id = next_id_++;
            child.species = creature.species;
            child.x = creature.x;
            child.y = creature.y;
            child.state.energy = config_.rabbit.initial_energy;
            child.state.max_energy = config_.rabbit.max_energy;
            child.genome_data = child_genome.genes();
            child.brain = std::make_unique<neuralnet::Network>(topo, child.genome_data);

            offspring.push_back(std::move(child));
        }
    }

    for (auto& o : offspring) {
        creatures_.push_back(std::move(o));
    }
}

void Simulation::step(std::mt19937& rng) {
    sense_and_think();
    act(rng);
    update();
    cull();
    reproduce(rng);
    ++tick_;
}

SimStats Simulation::stats() const {
    SimStats s;
    s.tick = tick_;

    float total_energy = 0.0f;
    for (const auto& c : creatures_) {
        if (c.species == Species::Rabbit) s.rabbit_count++;
        else s.wolf_count++;
        total_energy += c.state.energy;
    }

    s.avg_energy = creatures_.empty() ? 0.0f : total_energy / static_cast<float>(creatures_.size());
    return s;
}

} // namespace engine
```

- [ ] **Step 6: Update CMake, build, run tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure -R engine
```

Expected: all tests PASS.

- [ ] **Step 7: Commit**

```bash
git add engine/
git commit -m "feat(engine): add Simulation tick loop with sense, think, act, reproduce cycle"
```

---

## Task 10: App — Headless Runner with Stats

**Files:**
- Modify: `app/main.cpp`

- [ ] **Step 1: Implement main.cpp**

`app/main.cpp`:
```cpp
#include <engine/sim.h>
#include <engine/sim_config.h>

#include <iostream>
#include <random>

int main() {
    std::cout << "ecosim v0.1.0\n\n";

    engine::SimConfig config;
    config.world_width = 128;
    config.world_height = 128;
    config.initial_rabbit_count = 100;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {16};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {
        .channels = {engine::SmellChannel::Food},
        .range = 5,
    };
    config.rabbit.initial_energy = 100.0f;
    config.rabbit.energy_per_tick = -0.5f;
    config.rabbit.energy_from_food = 30.0f;
    config.rabbit.reproduce_energy_threshold = 150.0f;
    config.rabbit.reproduce_energy_cost = 80.0f;
    config.mutation_rate = 0.1f;
    config.mutation_strength = 0.3f;

    std::random_device rd;
    std::mt19937 rng(rd());

    engine::Simulation sim(config, rng);

    std::cout << "World: " << config.world_width << "x" << config.world_height << "\n";
    std::cout << "Initial rabbits: " << config.initial_rabbit_count << "\n";
    std::cout << "Running simulation...\n\n";

    constexpr int MAX_TICKS = 5000;
    constexpr int REPORT_INTERVAL = 100;

    for (int t = 0; t < MAX_TICKS; ++t) {
        sim.step(rng);

        if ((t + 1) % REPORT_INTERVAL == 0) {
            auto s = sim.stats();
            std::cout << "[Tick " << s.tick << "] "
                      << "Rabbits: " << s.rabbit_count
                      << " | Avg energy: " << s.avg_energy << "\n";
        }

        if (sim.creature_count() == 0) {
            std::cout << "\nAll creatures dead at tick " << sim.tick_count() << ".\n";
            break;
        }
    }

    auto final_stats = sim.stats();
    std::cout << "\nFinal: " << final_stats.rabbit_count << " rabbits survived "
              << final_stats.tick << " ticks.\n";

    return 0;
}
```

- [ ] **Step 2: Build and run**

```bash
cmake --build build && ./build/ecosim
```

Expected: stats printing every 100 ticks. Population may grow, shrink, or go extinct depending on the random initial brains. This is the baseline — evolution hasn't had time to work yet.

- [ ] **Step 3: Commit**

```bash
git add app/
git commit -m "feat(app): add headless simulation runner with periodic stats output"
```

---

## Task 11: Integration Test — Full Evolution Run

**Files:**
- Create: `tests/integration/evolution_test.cpp`
- Create: `tests/integration/CMakeLists.txt`
- Modify: `CMakeLists.txt` (add subdirectory)

- [ ] **Step 1: Write the integration test**

`tests/integration/evolution_test.cpp`:
```cpp
#include <engine/sim.h>

#include <gtest/gtest.h>

#include <random>

// Smoke test: run the full simulation for 500 ticks without crashing.
TEST(IntegrationTest, SimRunsWithoutCrashing) {
    engine::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 30;
    config.grass_regrow_rate = 0.02f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {
        .channels = {engine::SmellChannel::Food},
        .range = 3,
    };
    config.rabbit.initial_energy = 100.0f;
    config.rabbit.energy_per_tick = -0.5f;
    config.rabbit.energy_from_food = 30.0f;
    config.rabbit.reproduce_energy_threshold = 120.0f;
    config.rabbit.reproduce_energy_cost = 60.0f;

    std::mt19937 rng(42);  // deterministic seed for reproducibility
    engine::Simulation sim(config, rng);

    for (int i = 0; i < 500; ++i) {
        sim.step(rng);
    }

    // Just verify it didn't crash and state is sane
    auto s = sim.stats();
    EXPECT_EQ(s.tick, 500);
    EXPECT_GE(s.rabbit_count, 0);  // may have gone extinct, that's fine
}
```

- [ ] **Step 2: Create CMakeLists.txt for integration tests**

`tests/integration/CMakeLists.txt`:
```cmake
add_executable(integration_tests
    evolution_test.cpp
)
target_link_libraries(integration_tests PRIVATE engine GTest::gtest_main project_warnings)
gtest_discover_tests(integration_tests)
```

- [ ] **Step 3: Add to top-level CMakeLists.txt**

Add before or after the `app` subdirectory:
```cmake
add_subdirectory(tests/integration)
```

- [ ] **Step 4: Build and run all tests**

```bash
cmake --build build && ctest --test-dir build --output-on-failure
```

Expected: all unit tests and integration test PASS.

- [ ] **Step 5: Commit**

```bash
git add tests/ CMakeLists.txt
git commit -m "test: add integration test for full simulation run"
```

---

## Task 12: Documentation & Dev Log Update

**Files:**
- Create: `README.md`
- Modify: `docs/devlog/2026-03-20-project-kickoff.md`

- [ ] **Step 1: Write README.md**

```markdown
# EcoSim

A neuroevolution ecosystem simulator in C++20. Creatures with neural-net brains
evolve via genetic algorithms to survive in a 2D grid world.

## Building

Prerequisites: CMake 3.24+, C++20 compiler (AppleClang 17+ / GCC 12+ / Clang 15+)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
```

## Running

```bash
# Run the simulation (headless)
./build/ecosim

# Run all tests
ctest --test-dir build --output-on-failure
```

## Project Structure

- `libs/neuralnet/` — Standalone neural net library (forward pass, serialization)
- `libs/evolve/` — Standalone genetic algorithm library (genome, mutation, selection)
- `engine/` — Simulation core (world, creatures, senses, tick loop)
- `viewer/` — SDL2 renderer + neural net inspector (future)
- `app/` — Executable entry point
- `config/` — Simulation configuration
- `docs/` — Design specs, references, dev log
```

- [ ] **Step 2: Update dev log**

Append to `docs/devlog/2026-03-20-project-kickoff.md` or create a new entry summarizing what was built, any surprises, and what's next.

- [ ] **Step 3: Commit**

```bash
git add README.md docs/
git commit -m "docs: add README and update dev log"
```
