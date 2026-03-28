# Neural Net Editor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reusable neural network editor UI and refactor the scaffold editor to use file-based subnet references with auto-derived edges.

**Architecture:** SubnetDef wraps NeuralGenome with per-node metadata (name, source, UI position). Scaffold nodes reference .subnet.json files by filename — all I/O and edges are derived from loaded subnets. The neural net editor is a standalone ImGui screen (Screen::SubnetEditor) launched from the scaffold editor via double-click.

**Tech Stack:** C++20, Dear ImGui (SDL2_Renderer backend), nlohmann/json, GoogleTest

**Spec:** `docs/superpowers/specs/2026-03-23-neural-net-editor-design.md`

---

## File Structure

### New Files

| File | Responsibility |
|------|---------------|
| `AntSim/include/antsim/subnet_def.h` | SubnetDef, SubnetNodeMeta structs + JSON serialization + to_genome/from_genome |
| `AntSim/src/subnet_def.cpp` | SubnetDef implementation (serialization, conversion, validation) |
| `AntSim/include/antsim/subnet_io_catalog.h` | Catalog of available Input/Output sources for the toolbox (World, Ant, Action, Pheromone categories) |
| `AntSim/src/subnet_io_catalog.cpp` | Catalog data (the actual label lists, grouped by category) |
| `AntSim/include/antsim/screens/subnet_editor.h` | draw_subnet_editor() declaration |
| `AntSim/src/screens/subnet_editor.cpp` | Subnet editor screen — canvas, toolbox, properties panel |
| `AntSim/include/antsim/scaffold_validator.h` | Scaffold validity checking — derive edges, detect broken refs |
| `AntSim/src/scaffold_validator.cpp` | Implementation of scaffold validation |
| `AntSim/tests/subnet_def_test.cpp` | Tests for SubnetDef serialization, conversion, name uniqueness |
| `AntSim/tests/subnet_io_catalog_test.cpp` | Tests for I/O catalog correctness |
| `AntSim/tests/scaffold_validator_test.cpp` | Tests for scaffold edge derivation and validity checking |

### Modified Files

| File | Changes |
|------|---------|
| `AntSim/include/antsim/screens/scaffold_editor.h` | Simplify ScaffoldNode (remove I/O fields, add subnet_file), remove ScaffoldEdge, remove edges from ScaffoldDef |
| `AntSim/src/screens/scaffold_editor.cpp` | Remove manual edge creation, add double-click nav, add validity coloring, derive edges from subnets |
| `AntSim/include/antsim/screens/screen_state.h` | Add Screen::SubnetEditor, add editing_scaffold_node_id and editing_subnet_file fields |
| `AntSim/src/screens/screen_test.cpp` | Add SubnetEditor case to main loop switch |
| `AntSim/src/main.cpp` | Add SubnetEditor case to main loop switch |
| `AntSim/include/antsim/paths.h` | Add scaffolds_dir() and subnets_dir() inline functions |
| `AntSim/CMakeLists.txt` | Add new source files to antsim_core and executables |
| `AntSim/tests/CMakeLists.txt` | Add new test files |

---

### Task 1: Data Directory Paths

**Files:**
- Modify: `AntSim/include/antsim/paths.h`
- Test: `AntSim/tests/smoke_test.cpp` (existing, just verify build)

- [ ] **Step 1: Add scaffolds_dir() and subnets_dir() declarations**

In `AntSim/include/antsim/paths.h`, add after the existing `training_dir()` declaration:

```cpp
/// Directory for scaffold save files (.scaffold.json)
[[nodiscard]] inline std::string scaffolds_dir() { return data_dir() + "/scaffolds"; }

/// Directory for subnet save files (.subnet.json)
[[nodiscard]] inline std::string subnets_dir() { return data_dir() + "/subnets"; }
```

- [ ] **Step 2: Verify build**

Run: `cmake --build build --target antsim_core 2>&1 | tail -5`
Expected: Build succeeds

- [ ] **Step 3: Commit**

```bash
git add AntSim/include/antsim/paths.h
git commit -m "feat(antsim): add scaffolds_dir and subnets_dir path helpers"
```

---

### Task 2: SubnetDef Data Model & Serialization

**Files:**
- Create: `AntSim/include/antsim/subnet_def.h`
- Create: `AntSim/src/subnet_def.cpp`
- Create: `AntSim/tests/subnet_def_test.cpp`
- Modify: `AntSim/CMakeLists.txt` (add subnet_def.cpp to antsim_core)
- Modify: `AntSim/tests/CMakeLists.txt` (add test)

- [ ] **Step 1: Write the failing tests**

Create `AntSim/tests/subnet_def_test.cpp`:

```cpp
#include <antsim/subnet_def.h>

#include <gtest/gtest.h>
#include <fstream>
#include <filesystem>

namespace as = antsim;
namespace nn = neuralnet;

TEST(SubnetDef, DefaultConstructionIsEmpty) {
    as::SubnetDef def;
    EXPECT_TRUE(def.name.empty());
    EXPECT_TRUE(def.description.empty());
    EXPECT_EQ(def.next_node_id, 0u);
    EXPECT_TRUE(def.node_meta.empty());
    EXPECT_TRUE(def.genome.nodes.empty());
    EXPECT_TRUE(def.genome.connections.empty());
}

TEST(SubnetDef, AddNodeAssignsUniqueId) {
    as::SubnetDef def;
    uint32_t id1 = def.add_node(evolve::NodeRole::Hidden, "H1",
                                 nn::NeuralNodeProps{}, "", 100.0f, 50.0f);
    uint32_t id2 = def.add_node(evolve::NodeRole::Hidden, "H2",
                                 nn::NeuralNodeProps{}, "", 200.0f, 50.0f);
    EXPECT_NE(id1, id2);
    EXPECT_EQ(def.genome.nodes.size(), 2u);
    EXPECT_EQ(def.node_meta.size(), 2u);
    EXPECT_EQ(def.node_meta[0].name, "H1");
    EXPECT_EQ(def.node_meta[1].name, "H2");
}

TEST(SubnetDef, AddNodeIncrementsNextId) {
    as::SubnetDef def;
    def.add_node(evolve::NodeRole::Input, "in", nn::NeuralNodeProps{}, "World/grav", 0, 0);
    EXPECT_EQ(def.next_node_id, 1u);
    def.add_node(evolve::NodeRole::Output, "out", nn::NeuralNodeProps{}, "Action/turn", 0, 0);
    EXPECT_EQ(def.next_node_id, 2u);
}

TEST(SubnetDef, AddConnection) {
    as::SubnetDef def;
    uint32_t a = def.add_node(evolve::NodeRole::Input, "in", nn::NeuralNodeProps{}, "", 0, 0);
    uint32_t b = def.add_node(evolve::NodeRole::Output, "out", nn::NeuralNodeProps{}, "", 0, 0);
    def.add_connection(a, b, 0.5f);
    ASSERT_EQ(def.genome.connections.size(), 1u);
    EXPECT_EQ(def.genome.connections[0].from_node, a);
    EXPECT_EQ(def.genome.connections[0].to_node, b);
    EXPECT_FLOAT_EQ(def.genome.connections[0].weight, 0.5f);
    EXPECT_TRUE(def.genome.connections[0].enabled);
    EXPECT_EQ(def.genome.connections[0].innovation, 0u);
}

TEST(SubnetDef, RemoveNodeCleansUpConnections) {
    as::SubnetDef def;
    uint32_t a = def.add_node(evolve::NodeRole::Input, "in", {}, "", 0, 0);
    uint32_t b = def.add_node(evolve::NodeRole::Hidden, "h", {}, "", 0, 0);
    uint32_t c = def.add_node(evolve::NodeRole::Output, "out", {}, "", 0, 0);
    def.add_connection(a, b, 1.0f);
    def.add_connection(b, c, 1.0f);
    def.remove_node(b);
    EXPECT_EQ(def.genome.nodes.size(), 2u);
    EXPECT_EQ(def.node_meta.size(), 2u);
    EXPECT_EQ(def.genome.connections.size(), 0u);
}

TEST(SubnetDef, NameLookupById) {
    as::SubnetDef def;
    uint32_t id = def.add_node(evolve::NodeRole::Hidden, "MyNode", {}, "", 0, 0);
    EXPECT_EQ(def.name_of(id), "MyNode");
}

TEST(SubnetDef, HasDuplicateName) {
    as::SubnetDef def;
    def.add_node(evolve::NodeRole::Hidden, "Foo", {}, "", 0, 0);
    EXPECT_TRUE(def.has_name("Foo"));
    EXPECT_FALSE(def.has_name("Bar"));
}

TEST(SubnetDef, CountsByRole) {
    as::SubnetDef def;
    def.add_node(evolve::NodeRole::Input, "i1", {}, "World/x", 0, 0);
    def.add_node(evolve::NodeRole::Input, "i2", {}, "World/y", 0, 0);
    def.add_node(evolve::NodeRole::Hidden, "h1", {}, "", 0, 0);
    def.add_node(evolve::NodeRole::Output, "o1", {}, "Action/turn", 0, 0);
    EXPECT_EQ(def.input_count(), 2u);
    EXPECT_EQ(def.output_count(), 1u);
    EXPECT_EQ(def.hidden_count(), 1u);
}

TEST(SubnetDef, RoundTripJson) {
    as::SubnetDef def;
    def.name = "Test Net";
    def.description = "A test network";
    uint32_t a = def.add_node(evolve::NodeRole::Input, "in1", {}, "World/grav", 10.0f, 20.0f);
    nn::NeuralNodeProps hidden_props{nn::Activation::Sigmoid, nn::NodeType::CTRNN, 0.5f, 2.5f};
    uint32_t b = def.add_node(evolve::NodeRole::Hidden, "H1", hidden_props, "", 100.0f, 50.0f);
    uint32_t c = def.add_node(evolve::NodeRole::Output, "out1",
                               nn::NeuralNodeProps{nn::Activation::Tanh}, "Action/turn", 200.0f, 50.0f);
    def.add_connection(a, b, 0.73f);
    def.add_connection(b, c, -0.42f);

    // Save
    auto json = def.to_json();
    // Reload
    auto loaded = as::SubnetDef::from_json(json);

    EXPECT_EQ(loaded.name, "Test Net");
    EXPECT_EQ(loaded.description, "A test network");
    EXPECT_EQ(loaded.genome.nodes.size(), 3u);
    EXPECT_EQ(loaded.genome.connections.size(), 2u);
    EXPECT_EQ(loaded.node_meta[1].name, "H1");
    EXPECT_FLOAT_EQ(loaded.genome.nodes[1].props.bias, 0.5f);
    EXPECT_FLOAT_EQ(loaded.genome.nodes[1].props.tau, 2.5f);
    EXPECT_EQ(loaded.genome.nodes[1].props.type, nn::NodeType::CTRNN);
    EXPECT_EQ(loaded.node_meta[0].source, "World/grav");
    EXPECT_FLOAT_EQ(loaded.node_meta[0].ui_x, 10.0f);
}

TEST(SubnetDef, FileRoundTrip) {
    as::SubnetDef def;
    def.name = "File Test";
    def.add_node(evolve::NodeRole::Input, "in", {}, "Ant/phero", 0, 0);
    def.add_node(evolve::NodeRole::Output, "out", {}, "Custom/sig", 100, 0);

    std::string path = "/tmp/test_subnet_roundtrip.subnet.json";
    def.save(path);
    auto loaded = as::SubnetDef::load(path);
    EXPECT_EQ(loaded.name, "File Test");
    EXPECT_EQ(loaded.genome.nodes.size(), 2u);
    EXPECT_EQ(loaded.node_meta[0].source, "Ant/phero");
    std::filesystem::remove(path);
}

TEST(SubnetDef, ToGenomeStripsMetadata) {
    as::SubnetDef def;
    def.add_node(evolve::NodeRole::Input, "in", {}, "World/x", 10, 20);
    def.add_node(evolve::NodeRole::Output, "out", {}, "Action/turn", 100, 50);
    def.add_connection(0, 1, 0.5f);

    auto genome = def.to_genome();
    EXPECT_EQ(genome.nodes.size(), 2u);
    EXPECT_EQ(genome.connections.size(), 1u);
    // Genome is just nodes + connections, no metadata
}

TEST(SubnetDef, FromGenomeAutoGeneratesNames) {
    nn::NeuralGenome genome;
    genome.nodes.push_back({0, evolve::NodeRole::Input, {}});
    genome.nodes.push_back({1, evolve::NodeRole::Hidden, {nn::Activation::Sigmoid}});
    genome.nodes.push_back({2, evolve::NodeRole::Output, {}});
    genome.connections.push_back({0, 1, 0.5f, true, 0});

    auto def = as::SubnetDef::from_genome(genome);
    EXPECT_EQ(def.node_meta.size(), 3u);
    EXPECT_EQ(def.node_meta[0].name, "Input-0");
    EXPECT_EQ(def.node_meta[1].name, "Hidden-1");
    EXPECT_EQ(def.node_meta[2].name, "Output-2");
    EXPECT_EQ(def.next_node_id, 3u);
}
```

- [ ] **Step 2: Add test to CMake**

In `AntSim/tests/CMakeLists.txt`, add `subnet_def_test.cpp` to the `antsim_tests` source list.

- [ ] **Step 3: Run tests to verify they fail**

Run: `cmake --build build --target antsim_tests 2>&1 | tail -10`
Expected: Compile error — `subnet_def.h` not found

- [ ] **Step 4: Create header**

Create `AntSim/include/antsim/subnet_def.h`:

```cpp
#pragma once

#include <neuralnet/neural_node_props.h>
#include <evolve/graph_gene.h>
#include <evolve/node_role.h>
#include <nlohmann/json_fwd.hpp>

#include <string>
#include <vector>
#include <cstdint>

namespace antsim {

struct SubnetNodeMeta {
    std::string name;
    std::string source;   // e.g. "World/gravity", "Scaffold/Food/food_nearby", "Action/turn"
    float ui_x = 0.0f;
    float ui_y = 0.0f;
};

struct SubnetDef {
    std::string name;
    std::string description;
    uint32_t next_node_id = 0;
    std::vector<SubnetNodeMeta> node_meta;   // parallel to genome.nodes
    neuralnet::NeuralGenome genome;

    // --- Mutation ---
    uint32_t add_node(evolve::NodeRole role, const std::string& node_name,
                      const neuralnet::NeuralNodeProps& props,
                      const std::string& source, float x, float y);
    void remove_node(uint32_t node_id);
    void add_connection(uint32_t from_id, uint32_t to_id, float weight);
    void remove_connection(uint32_t from_id, uint32_t to_id);

    // --- Queries ---
    [[nodiscard]] std::string name_of(uint32_t node_id) const;
    [[nodiscard]] bool has_name(const std::string& n) const;
    [[nodiscard]] std::size_t input_count() const;
    [[nodiscard]] std::size_t output_count() const;
    [[nodiscard]] std::size_t hidden_count() const;
    [[nodiscard]] int index_of(uint32_t node_id) const;  // -1 if not found

    // --- Serialization ---
    [[nodiscard]] nlohmann::json to_json() const;
    static SubnetDef from_json(const nlohmann::json& j);
    void save(const std::string& path) const;
    static SubnetDef load(const std::string& path);

    // --- Conversion ---
    [[nodiscard]] neuralnet::NeuralGenome to_genome() const;
    static SubnetDef from_genome(const neuralnet::NeuralGenome& genome);
};

} // namespace antsim
```

- [ ] **Step 5: Create implementation**

Create `AntSim/src/subnet_def.cpp`:

```cpp
#include <antsim/subnet_def.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace antsim {

namespace {

const char* role_to_string(evolve::NodeRole r) {
    switch (r) {
    case evolve::NodeRole::Input:  return "Input";
    case evolve::NodeRole::Hidden: return "Hidden";
    case evolve::NodeRole::Output: return "Output";
    }
    return "Hidden";
}

evolve::NodeRole role_from_string(const std::string& s) {
    if (s == "Input")  return evolve::NodeRole::Input;
    if (s == "Output") return evolve::NodeRole::Output;
    return evolve::NodeRole::Hidden;
}

const char* activation_to_string(neuralnet::Activation a) {
    switch (a) {
    case neuralnet::Activation::ReLU:    return "ReLU";
    case neuralnet::Activation::Sigmoid: return "Sigmoid";
    case neuralnet::Activation::Tanh:    return "Tanh";
    }
    return "ReLU";
}

neuralnet::Activation activation_from_string(const std::string& s) {
    if (s == "Sigmoid") return neuralnet::Activation::Sigmoid;
    if (s == "Tanh")    return neuralnet::Activation::Tanh;
    return neuralnet::Activation::ReLU;
}

const char* node_type_to_string(neuralnet::NodeType t) {
    switch (t) {
    case neuralnet::NodeType::Stateless: return "Stateless";
    case neuralnet::NodeType::CTRNN:     return "CTRNN";
    }
    return "Stateless";
}

neuralnet::NodeType node_type_from_string(const std::string& s) {
    if (s == "CTRNN") return neuralnet::NodeType::CTRNN;
    return neuralnet::NodeType::Stateless;
}

} // namespace

// --- Mutation ---

uint32_t SubnetDef::add_node(evolve::NodeRole role, const std::string& node_name,
                              const neuralnet::NeuralNodeProps& props,
                              const std::string& source, float x, float y) {
    uint32_t id = next_node_id++;
    genome.nodes.push_back({id, role, props});
    node_meta.push_back({node_name, source, x, y});
    return id;
}

void SubnetDef::remove_node(uint32_t node_id) {
    int idx = index_of(node_id);
    if (idx < 0) return;

    genome.nodes.erase(genome.nodes.begin() + idx);
    node_meta.erase(node_meta.begin() + idx);

    // Remove all connections involving this node
    auto& conns = genome.connections;
    conns.erase(std::remove_if(conns.begin(), conns.end(),
        [node_id](const evolve::ConnectionGene& c) {
            return c.from_node == node_id || c.to_node == node_id;
        }), conns.end());
}

void SubnetDef::add_connection(uint32_t from_id, uint32_t to_id, float weight) {
    genome.connections.push_back({from_id, to_id, weight, true, 0});
}

void SubnetDef::remove_connection(uint32_t from_id, uint32_t to_id) {
    auto& conns = genome.connections;
    conns.erase(std::remove_if(conns.begin(), conns.end(),
        [from_id, to_id](const evolve::ConnectionGene& c) {
            return c.from_node == from_id && c.to_node == to_id;
        }), conns.end());
}

// --- Queries ---

std::string SubnetDef::name_of(uint32_t node_id) const {
    int idx = index_of(node_id);
    if (idx < 0) return "";
    return node_meta[static_cast<std::size_t>(idx)].name;
}

bool SubnetDef::has_name(const std::string& n) const {
    return std::any_of(node_meta.begin(), node_meta.end(),
        [&n](const SubnetNodeMeta& m) { return m.name == n; });
}

std::size_t SubnetDef::input_count() const {
    return static_cast<std::size_t>(std::count_if(genome.nodes.begin(), genome.nodes.end(),
        [](const auto& n) { return n.role == evolve::NodeRole::Input; }));
}

std::size_t SubnetDef::output_count() const {
    return static_cast<std::size_t>(std::count_if(genome.nodes.begin(), genome.nodes.end(),
        [](const auto& n) { return n.role == evolve::NodeRole::Output; }));
}

std::size_t SubnetDef::hidden_count() const {
    return static_cast<std::size_t>(std::count_if(genome.nodes.begin(), genome.nodes.end(),
        [](const auto& n) { return n.role == evolve::NodeRole::Hidden; }));
}

int SubnetDef::index_of(uint32_t node_id) const {
    for (std::size_t i = 0; i < genome.nodes.size(); ++i) {
        if (genome.nodes[i].id == node_id) return static_cast<int>(i);
    }
    return -1;
}

// --- Serialization ---

nlohmann::json SubnetDef::to_json() const {
    nlohmann::json j;
    j["name"] = name;
    j["description"] = description;
    j["next_node_id"] = next_node_id;

    auto& jnodes = j["nodes"];
    jnodes = nlohmann::json::array();
    for (std::size_t i = 0; i < genome.nodes.size(); ++i) {
        const auto& node = genome.nodes[i];
        const auto& meta = node_meta[i];
        nlohmann::json jn;
        jn["id"] = node.id;
        jn["role"] = role_to_string(node.role);
        jn["name"] = meta.name;
        jn["source"] = meta.source;
        jn["ui_x"] = meta.ui_x;
        jn["ui_y"] = meta.ui_y;
        if (node.role != evolve::NodeRole::Input) {
            nlohmann::json jp;
            jp["activation"] = activation_to_string(node.props.activation);
            jp["type"] = node_type_to_string(node.props.type);
            jp["bias"] = node.props.bias;
            if (node.props.type == neuralnet::NodeType::CTRNN) {
                jp["tau"] = node.props.tau;
            }
            jn["props"] = jp;
        }
        jnodes.push_back(jn);
    }

    auto& jconns = j["connections"];
    jconns = nlohmann::json::array();
    for (const auto& c : genome.connections) {
        nlohmann::json jc;
        jc["from_id"] = c.from_node;
        jc["to_id"] = c.to_node;
        jc["weight"] = c.weight;
        jc["enabled"] = c.enabled;
        jconns.push_back(jc);
    }

    return j;
}

SubnetDef SubnetDef::from_json(const nlohmann::json& j) {
    SubnetDef def;
    def.name = j.value("name", "");
    def.description = j.value("description", "");
    def.next_node_id = j.value("next_node_id", 0u);

    for (const auto& jn : j.at("nodes")) {
        neuralnet::NeuralNodeProps props;
        if (jn.contains("props")) {
            const auto& jp = jn["props"];
            props.activation = activation_from_string(jp.value("activation", "ReLU"));
            props.type = node_type_from_string(jp.value("type", "Stateless"));
            props.bias = jp.value("bias", 0.0f);
            props.tau = jp.value("tau", 1.0f);
        }
        def.genome.nodes.push_back({
            jn.at("id").get<uint32_t>(),
            role_from_string(jn.at("role").get<std::string>()),
            props
        });
        def.node_meta.push_back({
            jn.value("name", ""),
            jn.value("source", ""),
            jn.value("ui_x", 0.0f),
            jn.value("ui_y", 0.0f)
        });
    }

    for (const auto& jc : j.at("connections")) {
        def.genome.connections.push_back({
            jc.at("from_id").get<uint32_t>(),
            jc.at("to_id").get<uint32_t>(),
            jc.at("weight").get<float>(),
            jc.value("enabled", true),
            0u  // innovation = 0 for hand-designed
        });
    }

    return def;
}

void SubnetDef::save(const std::string& path) const {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot write to " + path);
    f << to_json().dump(2);
}

SubnetDef SubnetDef::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot read " + path);
    return from_json(nlohmann::json::parse(f));
}

// --- Conversion ---

neuralnet::NeuralGenome SubnetDef::to_genome() const {
    return genome;
}

SubnetDef SubnetDef::from_genome(const neuralnet::NeuralGenome& g) {
    SubnetDef def;
    def.genome = g;
    uint32_t max_id = 0;
    for (const auto& n : g.nodes) {
        std::string prefix;
        switch (n.role) {
        case evolve::NodeRole::Input:  prefix = "Input-";  break;
        case evolve::NodeRole::Hidden: prefix = "Hidden-"; break;
        case evolve::NodeRole::Output: prefix = "Output-"; break;
        }
        def.node_meta.push_back({prefix + std::to_string(n.id), "", 0.0f, 0.0f});
        if (n.id >= max_id) max_id = n.id + 1;
    }
    def.next_node_id = max_id;
    return def;
}

} // namespace antsim
```

- [ ] **Step 6: Add subnet_def.cpp to CMake**

In `AntSim/CMakeLists.txt`, add `src/subnet_def.cpp` to the `antsim_core` library source list (after `src/colony_arena.cpp`).

- [ ] **Step 7: Build and run tests**

Run: `cmake --build build --target antsim_tests && ctest --test-dir build -R SubnetDef --output-on-failure`
Expected: All SubnetDef tests pass

- [ ] **Step 8: Commit**

```bash
git add AntSim/include/antsim/subnet_def.h AntSim/src/subnet_def.cpp \
        AntSim/tests/subnet_def_test.cpp AntSim/CMakeLists.txt AntSim/tests/CMakeLists.txt
git commit -m "feat(antsim): add SubnetDef data model with JSON serialization"
```

---

### Task 3: I/O Catalog for the Toolbox

**Files:**
- Create: `AntSim/include/antsim/subnet_io_catalog.h`
- Create: `AntSim/src/subnet_io_catalog.cpp`
- Create: `AntSim/tests/subnet_io_catalog_test.cpp`
- Modify: `AntSim/CMakeLists.txt`
- Modify: `AntSim/tests/CMakeLists.txt`

The I/O catalog provides the categorized list of available inputs/outputs that appears in the subnet editor toolbox. It must know the ant brain's 45 inputs and 16 outputs, organized into World/Ant/Action/Pheromone categories.

- [ ] **Step 1: Write the failing tests**

Create `AntSim/tests/subnet_io_catalog_test.cpp`:

```cpp
#include <antsim/subnet_io_catalog.h>

#include <gtest/gtest.h>

#include <set>

namespace as = antsim;

TEST(SubnetIOCatalog, InputCategoriesExist) {
    auto cats = as::input_categories();
    // Should have World and Ant categories at minimum
    std::set<std::string> names;
    for (const auto& cat : cats) names.insert(cat.name);
    EXPECT_TRUE(names.count("World"));
    EXPECT_TRUE(names.count("Ant"));
}

TEST(SubnetIOCatalog, OutputCategoriesExist) {
    auto cats = as::output_categories();
    std::set<std::string> names;
    for (const auto& cat : cats) names.insert(cat.name);
    EXPECT_TRUE(names.count("Action"));
    EXPECT_TRUE(names.count("Pheromone"));
}

TEST(SubnetIOCatalog, WorldInputsIncludeGravity) {
    auto cats = as::input_categories();
    const as::IOCategory* world = nullptr;
    for (const auto& c : cats) { if (c.name == "World") world = &c; }
    ASSERT_NE(world, nullptr);

    std::set<std::string> sources;
    for (const auto& item : world->items) sources.insert(item.source);
    EXPECT_TRUE(sources.count("World/gravity_surface"));
    EXPECT_TRUE(sources.count("World/gravity_heading"));
}

TEST(SubnetIOCatalog, AntInputsIncludePheromoneChannels) {
    auto cats = as::input_categories();
    const as::IOCategory* ant = nullptr;
    for (const auto& c : cats) { if (c.name == "Ant") ant = &c; }
    ASSERT_NE(ant, nullptr);

    // 10 channels x 3 = 30 pheromone inputs + carrying (3) = 33 ant inputs
    int phero_count = 0;
    for (const auto& item : ant->items) {
        if (item.source.find("Ant/phero") == 0) ++phero_count;
    }
    EXPECT_EQ(phero_count, 30);
}

TEST(SubnetIOCatalog, ActionOutputsAreComplete) {
    auto cats = as::output_categories();
    const as::IOCategory* action = nullptr;
    for (const auto& c : cats) { if (c.name == "Action") action = &c; }
    ASSERT_NE(action, nullptr);

    std::set<std::string> sources;
    for (const auto& item : action->items) sources.insert(item.source);
    EXPECT_TRUE(sources.count("Action/turn"));
    EXPECT_TRUE(sources.count("Action/forward"));
    EXPECT_TRUE(sources.count("Action/dig_fwd"));
    EXPECT_TRUE(sources.count("Action/dig_down"));
    EXPECT_TRUE(sources.count("Action/grab_bite"));
    EXPECT_TRUE(sources.count("Action/drop"));
    EXPECT_EQ(action->items.size(), 6u);
}

TEST(SubnetIOCatalog, PheromoneOutputs10Channels) {
    auto cats = as::output_categories();
    const as::IOCategory* phero = nullptr;
    for (const auto& c : cats) { if (c.name == "Pheromone") phero = &c; }
    ASSERT_NE(phero, nullptr);
    EXPECT_EQ(phero->items.size(), 10u);
}

TEST(SubnetIOCatalog, AllSourcesAreUnique) {
    std::set<std::string> all_sources;
    for (const auto& cat : as::input_categories()) {
        for (const auto& item : cat.items) {
            EXPECT_TRUE(all_sources.insert(item.source).second)
                << "Duplicate input source: " << item.source;
        }
    }
    all_sources.clear();
    for (const auto& cat : as::output_categories()) {
        for (const auto& item : cat.items) {
            EXPECT_TRUE(all_sources.insert(item.source).second)
                << "Duplicate output source: " << item.source;
        }
    }
}
```

- [ ] **Step 2: Add test to CMake and verify compile fails**

Add `subnet_io_catalog_test.cpp` to test sources in `AntSim/tests/CMakeLists.txt`.
Run: `cmake --build build --target antsim_tests 2>&1 | tail -5`
Expected: Compile error — `subnet_io_catalog.h` not found

- [ ] **Step 3: Create header**

Create `AntSim/include/antsim/subnet_io_catalog.h`:

```cpp
#pragma once

#include <string>
#include <vector>

namespace antsim {

struct IOItem {
    std::string label;    // display name in toolbox (e.g. "gravity_surface")
    std::string source;   // full source path (e.g. "World/gravity_surface")
};

struct IOCategory {
    std::string name;     // category name (e.g. "World", "Ant", "Action")
    std::vector<IOItem> items;
};

/// Returns all available input categories (World, Ant).
/// Does NOT include Scaffold inputs — those are populated dynamically.
[[nodiscard]] std::vector<IOCategory> input_categories();

/// Returns all available output categories (Action, Pheromone).
/// Does NOT include Custom outputs — those are created ad-hoc by the user.
[[nodiscard]] std::vector<IOCategory> output_categories();

} // namespace antsim
```

- [ ] **Step 4: Create implementation**

Create `AntSim/src/subnet_io_catalog.cpp`:

```cpp
#include <antsim/subnet_io_catalog.h>

namespace antsim {

std::vector<IOCategory> input_categories() {
    IOCategory world;
    world.name = "World";
    world.items = {
        {"gravity_surface",  "World/gravity_surface"},
        {"gravity_heading",  "World/gravity_heading"},
        {"fwd_present",      "World/fwd_present"},
        {"fwd_has_floor",    "World/fwd_has_floor"},
        {"fwd_type_solid",       "World/fwd_type_solid"},
        {"fwd_type_food",        "World/fwd_type_food"},
        {"fwd_type_colony_ant",  "World/fwd_type_colony_ant"},
        {"fwd_type_foreign_ant", "World/fwd_type_foreign_ant"},
        {"fwd_diggable",     "World/fwd_diggable"},
        {"fwd_climbable",    "World/fwd_climbable"},
        {"left_present",     "World/left_present"},
        {"right_present",    "World/right_present"},
    };

    IOCategory ant;
    ant.name = "Ant";
    ant.items = {
        {"carrying_nothing", "Ant/carrying_nothing"},
        {"carrying_food",    "Ant/carrying_food"},
        {"carrying_dirt",    "Ant/carrying_dirt"},
    };
    // 10 pheromone channels x 3 readings each
    for (int ch = 0; ch < 10; ++ch) {
        std::string prefix = "phero_ch" + std::to_string(ch);
        ant.items.push_back({prefix + "_here",       "Ant/" + prefix + "_here"});
        ant.items.push_back({prefix + "_fwd_grad",   "Ant/" + prefix + "_fwd_grad"});
        ant.items.push_back({prefix + "_right_grad", "Ant/" + prefix + "_right_grad"});
    }

    return {world, ant};
}

std::vector<IOCategory> output_categories() {
    IOCategory action;
    action.name = "Action";
    action.items = {
        {"turn",      "Action/turn"},
        {"forward",   "Action/forward"},
        {"dig_fwd",   "Action/dig_fwd"},
        {"dig_down",  "Action/dig_down"},
        {"grab_bite", "Action/grab_bite"},
        {"drop",      "Action/drop"},
    };

    IOCategory pheromone;
    pheromone.name = "Pheromone";
    for (int ch = 0; ch < 10; ++ch) {
        std::string name = "emit_ch" + std::to_string(ch);
        pheromone.items.push_back({name, "Pheromone/" + name});
    }

    return {action, pheromone};
}

} // namespace antsim
```

- [ ] **Step 5: Add source to CMake**

Add `src/subnet_io_catalog.cpp` to `antsim_core` in `AntSim/CMakeLists.txt`.

- [ ] **Step 6: Build and run tests**

Run: `cmake --build build --target antsim_tests && ctest --test-dir build -R SubnetIOCatalog --output-on-failure`
Expected: All SubnetIOCatalog tests pass

- [ ] **Step 7: Commit**

```bash
git add AntSim/include/antsim/subnet_io_catalog.h AntSim/src/subnet_io_catalog.cpp \
        AntSim/tests/subnet_io_catalog_test.cpp AntSim/CMakeLists.txt AntSim/tests/CMakeLists.txt
git commit -m "feat(antsim): add I/O catalog for subnet editor toolbox"
```

---

### Task 4: Refactor ScaffoldNode & ScaffoldDef

**Files:**
- Modify: `AntSim/include/antsim/screens/scaffold_editor.h`
- Modify: `AntSim/src/screens/scaffold_editor.cpp`

This task simplifies the data model first, so that Task 5 (Scaffold Validator) can compile against the new struct layout. ScaffoldNode drops I/O fields and gains `subnet_file`, ScaffoldDef drops the edges vector.

- [ ] **Step 1: Update scaffold_editor.h**

Replace the existing struct definitions in `AntSim/include/antsim/screens/scaffold_editor.h`:

```cpp
#pragma once

#include <antsim/screens/screen_state.h>

#include <string>
#include <vector>

struct SDL_Renderer;

namespace antsim {

struct ScaffoldNode {
    int id;
    std::string name;
    float ui_x, ui_y;
    std::string subnet_file;  // reference to .subnet.json, may be empty
};

struct ScaffoldDef {
    std::string name;
    std::vector<ScaffoldNode> nodes;
    int next_node_id = 0;
};

void draw_scaffold_editor(ScreenState& state, SDL_Renderer* renderer);

} // namespace antsim
```

Remove `ScaffoldEdge` entirely.

- [ ] **Step 2: Update scaffold_editor.cpp**

Rewrite the scaffold editor implementation. At this stage, focus on making it compile with the new struct — full derived-edge rendering comes after the validator (Task 5):

1. **Remove** the `ScaffoldEdge` default initialization (the old `s_scaffold.edges = {...}` block).
2. **Remove** the old edge rendering loop that iterated over `s_scaffold.edges` (edges will be re-added via the validator in Task 5).
3. **Remove** the old properties panel fields for `num_inputs`, `num_outputs`, `hidden_size`. Replace with read-only display showing `subnet_file` or "no subnet".
4. **Update default scaffold**: the 5 default modules should now use the simplified struct with `subnet_file = ""` (they start as empty containers).
5. **Update the "Add Node" button**: new nodes get `subnet_file = ""` and default position.
6. **Remove** the `input_names` / `output_names` dot rendering (the old green/orange dots). Replace with a simpler display: show the node name and below it "no subnet" or the subnet filename.
7. **Add basic validity coloring**: red border if `subnet_file.empty()`, green otherwise. Full validity checking (via validator) comes in Task 5.
8. **Enforce unique scaffold node names**: when renaming, check for duplicates.

Key patterns to follow from the existing code:
- Static state pattern: `static ScaffoldDef s_scaffold;`, `static int s_selected_node = -1;`
- Canvas: `ImGui::InvisibleButton("##canvas", canvas_size)` + `ImGui::GetWindowDrawList()`
- Node hover: bounding box check with `io.MousePos`
- Node drag: `ImGui::IsMouseDown(0)` + `io.MouseDelta`

- [ ] **Step 3: Build all targets**

Run: `cmake --build build 2>&1 | tail -10`
Expected: All targets build successfully (antsim, antsim_screens, antsim_tests)

- [ ] **Step 4: Run existing tests**

Run: `ctest --test-dir build --output-on-failure`
Expected: All tests pass

- [ ] **Step 5: Commit**

```bash
git add AntSim/include/antsim/screens/scaffold_editor.h AntSim/src/screens/scaffold_editor.cpp
git commit -m "refactor(antsim): simplify scaffold structs — drop I/O fields, add subnet_file reference"
```

---

### Task 5: Scaffold Validator (Edge Derivation & Validity)

**Files:**
- Create: `AntSim/include/antsim/scaffold_validator.h`
- Create: `AntSim/src/scaffold_validator.cpp`
- Create: `AntSim/tests/scaffold_validator_test.cpp`
- Modify: `AntSim/CMakeLists.txt`
- Modify: `AntSim/tests/CMakeLists.txt`

Depends on Task 4 (needs the refactored ScaffoldNode/ScaffoldDef with `subnet_file` field).

- [ ] **Step 1: Write the failing tests**

Create `AntSim/tests/scaffold_validator_test.cpp`:

```cpp
#include <antsim/scaffold_validator.h>
#include <antsim/subnet_def.h>
#include <antsim/screens/scaffold_editor.h>

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>

namespace as = antsim;

class ScaffoldValidatorTest : public ::testing::Test {
protected:
    std::string tmp_dir = "/tmp/scaffold_validator_test";

    void SetUp() override {
        std::filesystem::create_directories(tmp_dir + "/subnets");
    }

    void TearDown() override {
        std::filesystem::remove_all(tmp_dir);
    }

    void save_subnet(const std::string& filename, const as::SubnetDef& def) {
        def.save(tmp_dir + "/subnets/" + filename);
    }
};

TEST_F(ScaffoldValidatorTest, DeriveEdgesFromScaffoldInputs) {
    // Create two subnets: "food" has custom output, "action" reads it as scaffold input
    as::SubnetDef food_net;
    food_net.name = "Food";
    food_net.add_node(evolve::NodeRole::Output, "food_nearby", {}, "Custom/food_nearby", 0, 0);
    save_subnet("food.subnet.json", food_net);

    as::SubnetDef action_net;
    action_net.name = "Action";
    action_net.add_node(evolve::NodeRole::Input, "food_signal", {},
                         "Scaffold/Food/food_nearby", 0, 0);
    action_net.add_node(evolve::NodeRole::Output, "turn", {}, "Action/turn", 100, 0);
    save_subnet("action.subnet.json", action_net);

    // Scaffold with two nodes
    as::ScaffoldDef scaffold;
    scaffold.name = "Test";
    scaffold.nodes.push_back({0, "Food", 0, 0, "food.subnet.json"});
    scaffold.nodes.push_back({1, "Action", 200, 0, "action.subnet.json"});

    auto edges = as::derive_scaffold_edges(scaffold, tmp_dir + "/subnets");
    ASSERT_EQ(edges.size(), 1u);
    EXPECT_EQ(edges[0].from_node_name, "Food");
    EXPECT_EQ(edges[0].from_port, "food_nearby");
    EXPECT_EQ(edges[0].to_node_name, "Action");
    EXPECT_EQ(edges[0].to_port, "food_signal");
    EXPECT_TRUE(edges[0].valid);
}

TEST_F(ScaffoldValidatorTest, BrokenEdgeDetected) {
    // Action references a port that doesn't exist in Food's subnet
    as::SubnetDef food_net;
    food_net.name = "Food";
    food_net.add_node(evolve::NodeRole::Output, "other_output", {}, "Custom/other_output", 0, 0);
    save_subnet("food.subnet.json", food_net);

    as::SubnetDef action_net;
    action_net.name = "Action";
    action_net.add_node(evolve::NodeRole::Input, "food_signal", {},
                         "Scaffold/Food/missing_port", 0, 0);
    save_subnet("action.subnet.json", action_net);

    as::ScaffoldDef scaffold;
    scaffold.nodes.push_back({0, "Food", 0, 0, "food.subnet.json"});
    scaffold.nodes.push_back({1, "Action", 200, 0, "action.subnet.json"});

    auto edges = as::derive_scaffold_edges(scaffold, tmp_dir + "/subnets");
    ASSERT_EQ(edges.size(), 1u);
    EXPECT_FALSE(edges[0].valid);
}

TEST_F(ScaffoldValidatorTest, NodeValidityGreenWhenSubnetExists) {
    as::SubnetDef net;
    net.name = "OK";
    net.add_node(evolve::NodeRole::Input, "in", {}, "World/grav", 0, 0);
    save_subnet("ok.subnet.json", net);

    as::ScaffoldNode node{0, "OK", 0, 0, "ok.subnet.json"};
    auto status = as::validate_scaffold_node(node, tmp_dir + "/subnets", {});
    EXPECT_EQ(status, as::ScaffoldNodeStatus::Valid);
}

TEST_F(ScaffoldValidatorTest, NodeValidityRedWhenNoSubnet) {
    as::ScaffoldNode node{0, "Empty", 0, 0, ""};
    auto status = as::validate_scaffold_node(node, tmp_dir + "/subnets", {});
    EXPECT_EQ(status, as::ScaffoldNodeStatus::NoSubnet);
}

TEST_F(ScaffoldValidatorTest, NodeValidityRedWhenFileMissing) {
    as::ScaffoldNode node{0, "Missing", 0, 0, "does_not_exist.subnet.json"};
    auto status = as::validate_scaffold_node(node, tmp_dir + "/subnets", {});
    EXPECT_EQ(status, as::ScaffoldNodeStatus::NoSubnet);
}
```

- [ ] **Step 2: Add test to CMake and verify compile fails**

Add `scaffold_validator_test.cpp` to test sources.
Run: `cmake --build build --target antsim_tests 2>&1 | tail -5`
Expected: Compile error — `scaffold_validator.h` not found

- [ ] **Step 3: Create header**

Create `AntSim/include/antsim/scaffold_validator.h`:

```cpp
#pragma once

#include <antsim/screens/scaffold_editor.h>

#include <string>
#include <vector>

namespace antsim {

struct DerivedEdge {
    std::string from_node_name;
    std::string from_port;     // output port name on source node
    std::string to_node_name;
    std::string to_port;       // input port name on destination node
    bool valid = true;         // false if source port doesn't exist
};

enum class ScaffoldNodeStatus {
    Valid,      // green — has subnet, all edges OK
    NoSubnet,   // red — no subnet_file or file missing
    BrokenEdge, // yellow — has subnet but some edges are invalid
};

/// Derive all inter-node edges by scanning subnet Input nodes for Scaffold/* sources.
[[nodiscard]] std::vector<DerivedEdge> derive_scaffold_edges(
    const ScaffoldDef& scaffold, const std::string& subnets_dir);

/// Check validity of a single scaffold node.
[[nodiscard]] ScaffoldNodeStatus validate_scaffold_node(
    const ScaffoldNode& node, const std::string& subnets_dir,
    const std::vector<DerivedEdge>& edges);

} // namespace antsim
```

- [ ] **Step 4: Create implementation**

Create `AntSim/src/scaffold_validator.cpp`:

```cpp
#include <antsim/scaffold_validator.h>
#include <antsim/subnet_def.h>

#include <filesystem>
#include <algorithm>

namespace antsim {

namespace {

// Parse "Scaffold/NodeName/PortName" into components.
// Returns false if the source doesn't start with "Scaffold/".
bool parse_scaffold_source(const std::string& source,
                           std::string& node_name, std::string& port_name) {
    if (source.rfind("Scaffold/", 0) != 0) return false;
    auto rest = source.substr(9);  // after "Scaffold/"
    auto slash = rest.find('/');
    if (slash == std::string::npos) return false;
    node_name = rest.substr(0, slash);
    port_name = rest.substr(slash + 1);
    return true;
}

} // namespace

std::vector<DerivedEdge> derive_scaffold_edges(
    const ScaffoldDef& scaffold, const std::string& subnets_dir) {

    std::vector<DerivedEdge> edges;

    for (const auto& dest_node : scaffold.nodes) {
        if (dest_node.subnet_file.empty()) continue;

        std::string path = subnets_dir + "/" + dest_node.subnet_file;
        if (!std::filesystem::exists(path)) continue;

        SubnetDef subnet;
        try { subnet = SubnetDef::load(path); }
        catch (...) { continue; }

        // Scan input nodes for Scaffold/* sources
        for (std::size_t i = 0; i < subnet.genome.nodes.size(); ++i) {
            if (subnet.genome.nodes[i].role != evolve::NodeRole::Input) continue;

            std::string src_node_name, src_port_name;
            if (!parse_scaffold_source(subnet.node_meta[i].source,
                                        src_node_name, src_port_name)) continue;

            // Find the source scaffold node
            const ScaffoldNode* src_scaffold = nullptr;
            for (const auto& sn : scaffold.nodes) {
                if (sn.name == src_node_name) { src_scaffold = &sn; break; }
            }

            DerivedEdge edge;
            edge.from_node_name = src_node_name;
            edge.from_port = src_port_name;
            edge.to_node_name = dest_node.name;
            edge.to_port = subnet.node_meta[i].name;
            edge.valid = false;

            if (src_scaffold && !src_scaffold->subnet_file.empty()) {
                std::string src_path = subnets_dir + "/" + src_scaffold->subnet_file;
                if (std::filesystem::exists(src_path)) {
                    try {
                        auto src_subnet = SubnetDef::load(src_path);
                        // Check if the source subnet has an Output node with that port name
                        for (std::size_t j = 0; j < src_subnet.genome.nodes.size(); ++j) {
                            if (src_subnet.genome.nodes[j].role == evolve::NodeRole::Output &&
                                src_subnet.node_meta[j].name == src_port_name) {
                                edge.valid = true;
                                break;
                            }
                        }
                    } catch (...) {}
                }
            }

            edges.push_back(edge);
        }
    }

    return edges;
}

ScaffoldNodeStatus validate_scaffold_node(
    const ScaffoldNode& node, const std::string& subnets_dir,
    const std::vector<DerivedEdge>& edges) {

    if (node.subnet_file.empty()) return ScaffoldNodeStatus::NoSubnet;

    std::string path = subnets_dir + "/" + node.subnet_file;
    if (!std::filesystem::exists(path)) return ScaffoldNodeStatus::NoSubnet;

    // Check if any edge involving this node is broken
    for (const auto& e : edges) {
        if (!e.valid && (e.from_node_name == node.name || e.to_node_name == node.name)) {
            return ScaffoldNodeStatus::BrokenEdge;
        }
    }

    return ScaffoldNodeStatus::Valid;
}

} // namespace antsim
```

- [ ] **Step 5: Add source to CMake**

Add `src/scaffold_validator.cpp` to `antsim_core` in `AntSim/CMakeLists.txt`.

- [ ] **Step 6: Build and run tests**

Run: `cmake --build build --target antsim_tests && ctest --test-dir build -R ScaffoldValidator --output-on-failure`
Expected: All ScaffoldValidatorTest tests pass

- [ ] **Step 7: Commit**

```bash
git add AntSim/include/antsim/scaffold_validator.h AntSim/src/scaffold_validator.cpp \
        AntSim/tests/scaffold_validator_test.cpp AntSim/CMakeLists.txt AntSim/tests/CMakeLists.txt
git commit -m "feat(antsim): add scaffold validator for derived edges and node validity"
```

---

### Task 5b: Integrate Validator into Scaffold Editor

**Files:**
- Modify: `AntSim/src/screens/scaffold_editor.cpp`

After the validator is built (Task 5), integrate it into the scaffold editor:

- [ ] **Step 1: Add derived edge rendering and full validity coloring**

In `scaffold_editor.cpp`, add the validator headers:
```cpp
#include <antsim/scaffold_validator.h>
#include <antsim/subnet_def.h>
#include <antsim/paths.h>
```

Before rendering nodes, call `derive_scaffold_edges()` to get the current edge state. Render edges using bezier curves:
- Valid edges: `IM_COL32(80, 200, 80, 120)`, solid, thickness 2.0f
- Broken edges: `IM_COL32(200, 60, 60, 120)`, dashed (use short line segments)

Update node border coloring to use `validate_scaffold_node()`:
- `Valid`: `IM_COL32(80, 200, 80, 255)` (green)
- `NoSubnet`: `IM_COL32(200, 60, 60, 255)` (red)
- `BrokenEdge`: `IM_COL32(220, 180, 40, 255)` (yellow)

Add read-only subnet stats display: when a subnet file is loaded, show "N in / M out / K nodes" below the node name. Load subnet stats via `SubnetDef::load()` (cache to avoid re-reading every frame).

- [ ] **Step 2: Build and manual smoke test**

Run: `cmake --build build && ./build/AntSim/antsim_screens`
1. Navigate to Scaffold Mode → Scaffold Editor
2. Verify: nodes appear with red borders and "no subnet" labels
3. Verify: no edges drawn (all subnet_files are empty)
4. Verify: nodes are draggable

- [ ] **Step 3: Commit**

```bash
git add AntSim/src/screens/scaffold_editor.cpp
git commit -m "feat(antsim): integrate scaffold validator for derived edges and validity coloring"
```

---

### Task 6: Screen State & Navigation Wiring

**Files:**
- Modify: `AntSim/include/antsim/screens/screen_state.h`
- Create: `AntSim/include/antsim/screens/subnet_editor.h`
- Create: `AntSim/src/screens/subnet_editor.cpp` (minimal placeholder)
- Modify: `AntSim/src/screens/screen_test.cpp`
- Modify: `AntSim/src/main.cpp`
- Modify: `AntSim/CMakeLists.txt`

- [ ] **Step 1: Add SubnetEditor to Screen enum and ScreenState fields**

In `AntSim/include/antsim/screens/screen_state.h`:

Add `SubnetEditor` to the `Screen` enum (after `ScaffoldPlaying`).

Add these fields to `ScreenState`:
```cpp
int editing_scaffold_node_id = -1;
std::string editing_subnet_file;
```

- [ ] **Step 2: Create subnet_editor.h**

Create `AntSim/include/antsim/screens/subnet_editor.h`:

```cpp
#pragma once

#include <antsim/screens/screen_state.h>

struct SDL_Renderer;

namespace antsim {

void draw_subnet_editor(ScreenState& state, SDL_Renderer* renderer);

} // namespace antsim
```

- [ ] **Step 3: Create minimal subnet_editor.cpp**

Create `AntSim/src/screens/subnet_editor.cpp`:

```cpp
#include <antsim/screens/subnet_editor.h>

#include <imgui.h>
#include <SDL.h>

namespace antsim {

void draw_subnet_editor(ScreenState& state, SDL_Renderer* renderer) {
    int sw = 0, sh = 0;
    SDL_GetRendererOutputSize(renderer, &sw, &sh);

    ImGui::SetNextWindowPos(ImVec2(0, 0), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(static_cast<float>(sw), static_cast<float>(sh)), ImGuiCond_Always);

    ImGuiWindowFlags flags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                              ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar;

    ImGui::Begin("##SubnetEditor", nullptr, flags);

    ImGui::Text("Neural Net Editor");
    ImGui::Text("Editing: %s", state.editing_subnet_file.c_str());
    ImGui::Text("Scaffold Node ID: %d", state.editing_scaffold_node_id);

    if (ImGui::Button("Back")) {
        go_to_screen(state, Screen::ScaffoldEditor);
    }

    ImGui::End();
}

} // namespace antsim
```

- [ ] **Step 4: Wire into main.cpp and screen_test.cpp**

Add `#include <antsim/screens/subnet_editor.h>` to both files.

Add the switch case in both main loop switch statements:
```cpp
case antsim::Screen::SubnetEditor:
    antsim::draw_subnet_editor(state, renderer);
    break;
```

In `screen_test.cpp`, also add Escape handling: pressing Escape on SubnetEditor goes back to ScaffoldEditor.

- [ ] **Step 5: Add subnet_editor.cpp to CMake**

Add `src/screens/subnet_editor.cpp` to both the `antsim` and `antsim_screens` executable source lists in `AntSim/CMakeLists.txt`.

- [ ] **Step 6: Wire double-click in scaffold_editor.cpp**

In the scaffold editor's mouse click handler, add double-click detection that navigates to the subnet editor:

```cpp
// After existing click detection for node selection
if (hovered && ImGui::IsMouseDoubleClicked(0)) {
    state.editing_scaffold_node_id = node.id;
    state.editing_subnet_file = node.subnet_file;
    go_to_screen(state, Screen::SubnetEditor);
}
```

- [ ] **Step 7: Build and smoke test**

Run: `cmake --build build && ./build/AntSim/antsim_screens`
1. Navigate to Scaffold Mode → Scaffold Editor
2. Double-click a node → should navigate to SubnetEditor placeholder
3. Click "Back" → should return to ScaffoldEditor

- [ ] **Step 8: Commit**

```bash
git add AntSim/include/antsim/screens/screen_state.h \
        AntSim/include/antsim/screens/subnet_editor.h \
        AntSim/src/screens/subnet_editor.cpp \
        AntSim/src/screens/screen_test.cpp \
        AntSim/src/main.cpp \
        AntSim/src/screens/scaffold_editor.cpp \
        AntSim/CMakeLists.txt
git commit -m "feat(antsim): add SubnetEditor screen with scaffold double-click navigation"
```

---

### Task 7: Subnet Editor — Canvas & Node Rendering

**Files:**
- Modify: `AntSim/src/screens/subnet_editor.cpp`

This replaces the placeholder with the real canvas, node rendering, and connection drawing. Focus on the center panel only — no toolbox or properties panel yet.

- [ ] **Step 1: Implement canvas and node rendering**

Replace the placeholder content of `draw_subnet_editor()` with:

1. **Static state**:
   ```cpp
   static SubnetDef s_subnet;
   static bool s_initialized = false;
   static int s_selected_node_id = -1;  // -1 = nothing selected
   static bool s_panel_collapsed = false;

   // Interaction state
   enum class EditorMode { Connect, Move, Delete };
   static EditorMode s_mode = EditorMode::Connect;
   static bool s_dragging = false;
   static int s_drag_node_id = -1;
   static int s_connecting_from_id = -1;  // node we're dragging a connection from
   ```

2. **Initialization**: On first frame (or when `editing_subnet_file` changes), load the subnet from file if it exists. If not, create an empty `SubnetDef` with name derived from the scaffold node.

3. **Top bar** (36px height): subnet name, stats (`"N inputs · M outputs · K nodes · J connections"`), Save button, Back button. Use `ImGui::BeginChild("##topbar", ImVec2(sw, 36))`.

4. **Canvas area**: `ImGui::InvisibleButton("##netcanvas", canvas_size)` to capture input. Get `ImDrawList*` for drawing.

5. **Grid dots**: Draw subtle dot grid using nested loops with `draw->AddCircleFilled()` at 20px intervals, `IM_COL32(255, 255, 255, 25)`, radius 1.

6. **Connection rendering**: iterate `s_subnet.genome.connections`, find screen positions of `from_node` and `to_node` nodes, draw line with:
   - `IM_COL32(80, 200, 80, 150)` for positive weight
   - `IM_COL32(200, 60, 60, 150)` for negative weight
   - Disabled connections: `IM_COL32(100, 100, 100, 80)` dashed

7. **Node rendering**: iterate `s_subnet.genome.nodes` + `s_subnet.node_meta`:
   - Node size: 120x40 for Input/Output, 50px diameter circle for Hidden
   - Colors by role+type:
     - Input: `IM_COL32(30, 80, 30, 220)` bg, `IM_COL32(80, 200, 80, 255)` border
     - Output: `IM_COL32(80, 50, 20, 220)` bg, `IM_COL32(200, 140, 60, 255)` border
     - Hidden Stateless: `IM_COL32(60, 60, 20, 220)` bg, `IM_COL32(220, 220, 60, 255)` border
     - Hidden CTRNN: `IM_COL32(20, 30, 60, 220)` bg, `IM_COL32(60, 140, 220, 255)` border
   - Selected node: white border `IM_COL32(255, 255, 255, 200)` with glow
   - Draw node name text centered inside

8. **Mouse interaction** (respect current mode):
   - **All modes**: single-click on node → select it (`s_selected_node_id = node.id`)
   - **Connect mode**: click-drag from node A to node B → `s_subnet.add_connection(A, B, 0.0f)`. While dragging, draw a temporary line from node A to mouse cursor.
   - **Move mode**: click-drag → update `node_meta[i].ui_x/ui_y` by `io.MouseDelta`
   - **Delete mode**: click node → `s_subnet.remove_node(id)`. Click connection (line proximity test) → remove connection.
   - **Shift override**: if `io.KeyShift` is held, temporarily use Delete behavior regardless of `s_mode`.
   - **Click empty canvas** → deselect (`s_selected_node_id = -1`)

- [ ] **Step 2: Build and smoke test**

Run: `cmake --build build && ./build/AntSim/antsim_screens`
1. Navigate to Scaffold Editor → double-click a node
2. Subnet editor opens with empty canvas (since no subnets exist yet)
3. Verify grid dots render
4. Verify Back button works

- [ ] **Step 3: Commit**

```bash
git add AntSim/src/screens/subnet_editor.cpp
git commit -m "feat(antsim): subnet editor canvas with node rendering and connection drawing"
```

---

### Task 8: Subnet Editor — Left Panel (Toolbox)

**Files:**
- Modify: `AntSim/src/screens/subnet_editor.cpp`

- [ ] **Step 1: Implement the toolbox**

Add a left panel (140px wide) with `ImGui::BeginChild("##toolbox", ImVec2(140, canvas_h), true)`:

1. **Create Node section**: five buttons that create a new hidden node at the center of the canvas:
   - "+ Node": `NeuralNodeProps{Activation::ReLU, NodeType::Stateless}`
   - "+ CTRNN": `NeuralNodeProps{Activation::Sigmoid, NodeType::CTRNN, 0.0f, 1.0f}`
   - "+ Sigmoid": `NeuralNodeProps{Activation::Sigmoid, NodeType::Stateless}`
   - "+ Tanh": `NeuralNodeProps{Activation::Tanh, NodeType::Stateless}`
   - "+ ReLU": `NeuralNodeProps{Activation::ReLU, NodeType::Stateless}`

   Each generates a unique name: `"Node-" + std::to_string(s_subnet.next_node_id)`.
   Calls `s_subnet.add_node(NodeRole::Hidden, name, props, "", center_x, center_y)`.

2. **Mode selector**: three `ImGui::Selectable` or styled buttons for Connect/Move/Delete. Highlight the active mode with a colored border. Show "Shift = Delete" hint text at the bottom.

3. **Inputs tree** (collapsible): call `input_categories()` from the I/O catalog. For each category, use `ImGui::TreeNode("World")` etc. For each item, render a colored button. If the source is already present in `s_subnet.node_meta` (an Input node with that source), show it grayed-out with a checkmark. Otherwise, clicking creates an Input node at a default position.

4. **Scaffold inputs**: if `state.editing_scaffold_node_id >= 0`, load sibling scaffold nodes' subnets. For each sibling that has a subnet with Output nodes, show a tree: `Scaffold/{sibling_name}/` → list each output node name. Clicking creates an Input node with source `"Scaffold/{sibling_name}/{port_name}"`.

5. **Outputs tree** (collapsible): call `output_categories()`. Same pattern as inputs but creates Output nodes. Include "Custom" section with a "+ New Output..." button that opens a small text input popup.

- [ ] **Step 2: Build and smoke test**

Run: `cmake --build build && ./build/AntSim/antsim_screens`
1. Open subnet editor from scaffold
2. Verify toolbox panel appears on the left
3. Click "+ Node" → node appears on canvas
4. Click inputs from World/Ant categories → Input nodes appear (green)
5. Click outputs from Action/Pheromone → Output nodes appear (orange)
6. Verify already-added items are grayed out
7. Switch modes (Connect/Move/Delete) and verify they work

- [ ] **Step 3: Commit**

```bash
git add AntSim/src/screens/subnet_editor.cpp
git commit -m "feat(antsim): subnet editor toolbox with I/O catalog and mode selector"
```

---

### Task 9: Subnet Editor — Right Panel (Properties)

**Files:**
- Modify: `AntSim/src/screens/subnet_editor.cpp`

- [ ] **Step 1: Implement the right panel**

Add a right panel (220px wide, collapsible) with `ImGui::BeginChild("##props", ImVec2(220, canvas_h), true)`:

1. **Collapse/expand button**: arrow icon at top-right of panel. When collapsed, panel reduces to a thin 20px strip with a "◀" arrow.

2. **When `s_selected_node_id == -1` — Subnet Properties**:
   - `ImGui::InputText("Name", ...)` for `s_subnet.name`
   - Read-only text showing the current filename
   - `ImGui::InputTextMultiline("Description", ...)` for `s_subnet.description`
   - Stats section: `"Inputs: N"`, `"Outputs: M"`, `"Hidden: K"`, `"Total: T"`, `"Connections: C"` using `s_subnet.input_count()` etc.
   - **Save button**: calls `s_subnet.save(full_path)`. For now, save directly without the shared-subnet warning (that's Task 11).
   - **Save As button**: opens a text input popup for new filename, then saves.
   - **Load button**: lists `.subnet.json` files in `subnets_dir()`, user picks one, loads it.
   - **Randomize All Weights button**: iterates all connections, sets `weight = uniform(-1, 1)` using `<random>`.

3. **When `s_selected_node_id >= 0` — Node Properties**:
   - Find the node by ID in `s_subnet.genome.nodes` and `s_subnet.node_meta`.
   - `ImGui::InputText("Name", ...)` — on change, check `s_subnet.has_name(new_name)` and revert if duplicate.
   - **Role** (read-only text): "Input", "Output", or "Hidden (Internal)"
   - **Node Type** (`ImGui::Combo`): "Stateless" / "CTRNN". On change, update `node.props.type`.
   - **Type description** (read-only):
     - Stateless: `"output = activate(sum + bias)"`
     - CTRNN: `"state += (dt/τ) × (-state + activate(sum + bias))\nLarger τ = longer memory"`
   - **Activation** (`ImGui::Combo`): "ReLU" / "Sigmoid" / "Tanh". Show range below:
     - ReLU: `"Range: [0, ∞)"`
     - Sigmoid: `"Range: (0, 1)"`
     - Tanh: `"Range: (-1, 1)"`
   - **Bias** (`ImGui::InputFloat`): `node.props.bias`
   - **Tau** (`ImGui::SliderFloat`): only shown if type == CTRNN. Range 0.1–100.0.
   - **Randomize Node Weights**: randomize weights of all connections involving this node.
   - **Connections list**: iterate `s_subnet.genome.connections`, show those where `from_node == id || to_node == id`:
     - Show direction arrow + peer node name
     - `ImGui::InputFloat` for weight (editable inline)
     - `ImGui::Checkbox` for enabled/disabled

- [ ] **Step 2: Build and smoke test**

Run: `cmake --build build && ./build/AntSim/antsim_screens`
1. Open subnet editor, add some nodes and connections
2. Click a node → right panel shows node properties
3. Edit name, type, activation, bias → changes apply
4. Click empty canvas → panel shows subnet properties
5. Collapse/expand panel works
6. Save → creates .subnet.json in data/subnets/

- [ ] **Step 3: Commit**

```bash
git add AntSim/src/screens/subnet_editor.cpp
git commit -m "feat(antsim): subnet editor right panel with node and subnet properties"
```

---

### Task 10: Scaffold Save/Load with Subnet References

**Files:**
- Modify: `AntSim/src/screens/scaffold_editor.cpp`

The scaffold editor needs Save/Load for `.scaffold.json` files using the new simplified `ScaffoldDef` format (nodes with `subnet_file`, no edges).

- [ ] **Step 1: Add scaffold JSON serialization**

Add to `scaffold_editor.cpp` (or a new `scaffold_io.h`/`.cpp` if preferred):

```cpp
nlohmann::json scaffold_to_json(const ScaffoldDef& def) {
    nlohmann::json j;
    j["name"] = def.name;
    j["next_node_id"] = def.next_node_id;
    auto& jnodes = j["nodes"];
    jnodes = nlohmann::json::array();
    for (const auto& n : def.nodes) {
        jnodes.push_back({
            {"id", n.id}, {"name", n.name},
            {"ui_x", n.ui_x}, {"ui_y", n.ui_y},
            {"subnet_file", n.subnet_file}
        });
    }
    return j;
}

ScaffoldDef scaffold_from_json(const nlohmann::json& j) {
    ScaffoldDef def;
    def.name = j.value("name", "");
    def.next_node_id = j.value("next_node_id", 0);
    for (const auto& jn : j.at("nodes")) {
        def.nodes.push_back({
            jn.at("id").get<int>(),
            jn.value("name", ""),
            jn.value("ui_x", 0.0f), jn.value("ui_y", 0.0f),
            jn.value("subnet_file", "")
        });
    }
    return def;
}
```

- [ ] **Step 2: Add Save/Load buttons to scaffold editor UI**

Add Save/Load buttons to the scaffold editor's properties panel or top area. Save writes to `scaffolds_dir() + "/" + s_scaffold.name + ".scaffold.json"`. Load lists `.scaffold.json` files and loads the selected one.

- [ ] **Step 3: Build and smoke test**

Run: `cmake --build build && ./build/AntSim/antsim_screens`
1. In scaffold editor, save the scaffold
2. Verify file appears in `data/scaffolds/`
3. Modify scaffold (rename a node, move nodes)
4. Load the saved file → original state restored

- [ ] **Step 4: Commit**

```bash
git add AntSim/src/screens/scaffold_editor.cpp
git commit -m "feat(antsim): scaffold save/load with JSON serialization"
```

---

### Task 11: Shared Subnet Warning on Save

**Files:**
- Modify: `AntSim/src/screens/subnet_editor.cpp`

- [ ] **Step 1: Implement the save warning dialog**

When the user clicks Save in the subnet editor:

1. Scan all `.scaffold.json` files in `scaffolds_dir()`.
2. For each scaffold, check if any node references the current subnet file.
3. If references found (beyond the current scaffold being edited):
   - Show an ImGui modal popup with the list of affected scaffolds.
   - For each, run `derive_scaffold_edges()` with the *new* subnet data to check if saving would break edges.
   - Show compatibility status per scaffold.
   - Three buttons: Cancel, Save As New..., Save Anyway.
4. If no external references: save directly.

Use `ImGui::OpenPopup("Shared Subnet Warning")` and `ImGui::BeginPopupModal(...)` for the dialog.

- [ ] **Step 2: Build and smoke test**

Run: `cmake --build build && ./build/AntSim/antsim_screens`
1. Create a subnet, save it, reference it from two scaffold nodes
2. Edit the subnet from one scaffold node
3. Save → warning should appear showing both scaffolds
4. Test Cancel, Save As New, Save Anyway

- [ ] **Step 3: Commit**

```bash
git add AntSim/src/screens/subnet_editor.cpp
git commit -m "feat(antsim): shared subnet warning dialog on save"
```

---

### Task 12: Integration — Scaffold ↔ Subnet Round Trip

**Files:**
- Modify: `AntSim/src/screens/scaffold_editor.cpp`
- Modify: `AntSim/src/screens/subnet_editor.cpp`

- [ ] **Step 1: Update scaffold node display after subnet save**

When returning from the subnet editor to the scaffold editor:
- The scaffold node's `subnet_file` should be updated if it was empty (first save) or changed (Save As).
- Refresh derived edges and validity coloring.

In the subnet editor's Back button handler:
```cpp
if (ImGui::Button("Back")) {
    // If we saved, update the scaffold node's subnet_file reference
    // (store the filename in state.editing_subnet_file)
    go_to_screen(state, Screen::ScaffoldEditor);
}
```

In the scaffold editor's initialization, re-derive edges each time the screen is entered (not just once).

- [ ] **Step 2: Test the full round trip**

Run: `cmake --build build && ./build/AntSim/antsim_screens`

Full workflow:
1. Scaffold Editor → 5 default nodes, all red (no subnets)
2. Double-click "Pheromone" → Subnet Editor opens (empty)
3. Add Input nodes from Ant/ category (pheromone channels)
4. Add a hidden node, connect inputs to it
5. Add Output nodes from Custom/ category ("trail_strength", "alarm_level")
6. Connect hidden → outputs
7. Save as "pheromone_v2.subnet.json"
8. Back → Scaffold Editor
9. "Pheromone" node is now green with "30 in / 2 out" label
10. Double-click "Action" → Subnet Editor (empty)
11. In toolbox, Inputs/Scaffold/Pheromone/ section shows "trail_strength" and "alarm_level"
12. Drag "trail_strength" in → creates Input node with source "Scaffold/Pheromone/trail_strength"
13. Add some Action outputs, connect, save
14. Back → Scaffold Editor now shows a derived edge from Pheromone → Action

- [ ] **Step 3: Commit**

```bash
git add AntSim/src/screens/scaffold_editor.cpp AntSim/src/screens/subnet_editor.cpp
git commit -m "feat(antsim): scaffold-subnet round trip with derived edges and validity"
```

---

### Task 13: Run All Tests & Final Verification

- [ ] **Step 1: Run the full test suite**

Run: `cmake --build build && ctest --test-dir build --output-on-failure`
Expected: All tests pass

- [ ] **Step 2: Run both executables**

Run: `./build/AntSim/antsim` — verify the main app works with the new screens
Run: `./build/AntSim/antsim_screens` — verify the screen test works

- [ ] **Step 3: Verify file structure**

After creating some subnets and scaffolds, verify:
- `data/subnets/` contains `.subnet.json` files
- `data/scaffolds/` contains `.scaffold.json` files
- Files are valid JSON and round-trip correctly

- [ ] **Step 4: Final commit (if any cleanup needed)**

```bash
git add -A
git commit -m "chore(antsim): neural net editor final cleanup and verification"
```
