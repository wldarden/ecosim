# EcoSim Phase 4 — Spatial Index + SDL2 Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a spatial index for performance, then build an SDL2 viewer that renders the ecosystem in real-time with camera controls and a HUD.

**Architecture:** First, add a `SpatialIndex` to the engine that maps grid cells to creature lists (rebuilt each tick). This replaces O(n) creature scans with O(1) lookups, making the sim fast enough for real-time rendering. Then build the viewer as a separate `viewer/` library with SDL2: a render loop that reads engine state, draws grass/creatures, handles camera pan/zoom, and displays a HUD. The app gets a `--viewer` mode alongside the existing headless mode.

**Tech Stack:** C++20, SDL2 2.32.10 (Homebrew, find_package), existing CMake build.

**Spec:** `docs/superpowers/specs/2026-03-20-ecosim-design.md` (Section 4: Viewer)

---

## Task 0: Spatial Index for Performance

**Files:**
- Create: `engine/include/engine/spatial_index.h`
- Create: `engine/src/spatial_index.cpp`
- Create: `engine/tests/spatial_index_test.cpp`
- Modify: `engine/src/senses.cpp` — use spatial index instead of linear scan
- Modify: `engine/src/sim.cpp` — use spatial index for wolf attacks, rebuild each tick
- Modify: `engine/include/engine/sim.h` — add SpatialIndex member
- Modify: `engine/include/engine/senses.h` — update compute_smell signature

- [ ] **Step 1: Write spatial index tests**

`engine/tests/spatial_index_test.cpp`:
```cpp
#include <engine/spatial_index.h>
#include <engine/creature.h>

#include <gtest/gtest.h>

namespace eng = engine;

TEST(SpatialIndexTest, BuildAndQuery) {
    std::vector<eng::Creature> creatures;

    eng::Creature a;
    a.id = 0; a.species = eng::Species::Rabbit; a.x = 5; a.y = 10;
    a.state.energy = 50.0f;
    creatures.push_back(std::move(a));

    eng::Creature b;
    b.id = 1; b.species = eng::Species::Wolf; b.x = 5; b.y = 10;
    b.state.energy = 50.0f;
    creatures.push_back(std::move(b));

    eng::Creature c;
    c.id = 2; c.species = eng::Species::Rabbit; c.x = 3; c.y = 7;
    c.state.energy = 50.0f;
    creatures.push_back(std::move(c));

    eng::SpatialIndex idx(20, 20);
    idx.rebuild(creatures);

    auto at_5_10 = idx.at(5, 10);
    EXPECT_EQ(at_5_10.size(), 2);

    auto at_3_7 = idx.at(3, 7);
    EXPECT_EQ(at_3_7.size(), 1);

    auto at_0_0 = idx.at(0, 0);
    EXPECT_TRUE(at_0_0.empty());
}

TEST(SpatialIndexTest, HasSpeciesAt) {
    std::vector<eng::Creature> creatures;

    eng::Creature r;
    r.id = 0; r.species = eng::Species::Rabbit; r.x = 2; r.y = 3;
    r.state.energy = 50.0f;
    creatures.push_back(std::move(r));

    eng::SpatialIndex idx(10, 10);
    idx.rebuild(creatures);

    EXPECT_TRUE(idx.has_species_at(eng::Species::Rabbit, 2, 3));
    EXPECT_FALSE(idx.has_species_at(eng::Species::Wolf, 2, 3));
    EXPECT_FALSE(idx.has_species_at(eng::Species::Rabbit, 0, 0));
}

TEST(SpatialIndexTest, HasSpeciesAtExcludingSelf) {
    std::vector<eng::Creature> creatures;

    eng::Creature r;
    r.id = 42; r.species = eng::Species::Rabbit; r.x = 5; r.y = 5;
    r.state.energy = 50.0f;
    creatures.push_back(std::move(r));

    eng::SpatialIndex idx(10, 10);
    idx.rebuild(creatures);

    // Excluding self (id=42), no rabbit at (5,5)
    EXPECT_FALSE(idx.has_species_at(eng::Species::Rabbit, 5, 5, 42));
    // Not excluding self, rabbit found
    EXPECT_TRUE(idx.has_species_at(eng::Species::Rabbit, 5, 5));
}
```

- [ ] **Step 2: Implement spatial_index.h**

```cpp
#pragma once

#include <engine/creature.h>

#include <cstddef>
#include <span>
#include <vector>

namespace engine {

/// Grid-based spatial index for O(1) creature lookups by position.
/// Rebuilt each tick from the creature list.
class SpatialIndex {
public:
    SpatialIndex(std::size_t width, std::size_t height);

    /// Rebuild the index from the current creature list. O(n).
    void rebuild(const std::vector<Creature>& creatures);

    /// Get all creature pointers at a grid cell. O(1).
    [[nodiscard]] std::span<const Creature* const> at(std::size_t x, std::size_t y) const;

    /// Check if a creature of the given species exists at (x, y).
    /// Optionally exclude a specific creature by ID.
    [[nodiscard]] bool has_species_at(Species species, std::size_t x, std::size_t y,
                                      std::size_t exclude_id = SIZE_MAX) const;

private:
    std::size_t width_;
    std::size_t height_;
    std::vector<std::vector<const Creature*>> grid_;  // grid_[y * width_ + x]
};

} // namespace engine
```

- [ ] **Step 3: Implement spatial_index.cpp**

```cpp
#include <engine/spatial_index.h>

#include <cassert>

namespace engine {

SpatialIndex::SpatialIndex(std::size_t width, std::size_t height)
    : width_(width), height_(height), grid_(width * height) {}

void SpatialIndex::rebuild(const std::vector<Creature>& creatures) {
    for (auto& cell : grid_) {
        cell.clear();
    }
    for (const auto& c : creatures) {
        assert(c.x < width_ && c.y < height_);
        grid_[c.y * width_ + c.x].push_back(&c);
    }
}

std::span<const Creature* const> SpatialIndex::at(std::size_t x, std::size_t y) const {
    assert(x < width_ && y < height_);
    return grid_[y * width_ + x];
}

bool SpatialIndex::has_species_at(Species species, std::size_t x, std::size_t y,
                                   std::size_t exclude_id) const {
    assert(x < width_ && y < height_);
    for (const auto* c : grid_[y * width_ + x]) {
        if (c->species == species && c->id != exclude_id) {
            return true;
        }
    }
    return false;
}

} // namespace engine
```

- [ ] **Step 4: Update senses.h — take SpatialIndex instead of creature vector**

```cpp
/// Compute smell inputs using spatial index for O(1) creature lookups.
[[nodiscard]] std::vector<float> compute_smell(
    const World& world,
    const SpatialIndex& spatial,
    std::size_t self_id,
    std::size_t cx, std::size_t cy,
    const SmellConfig& config);
```

- [ ] **Step 5: Update senses.cpp — use SpatialIndex**

Replace `creature_signal_at` with spatial index lookups:

```cpp
#include <engine/senses.h>
#include <engine/spatial_index.h>

#include <algorithm>
#include <array>

namespace engine {

namespace {

constexpr std::array<std::pair<int, int>, 8> DIRECTIONS = {{
    {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1},
}};

} // namespace

std::vector<float> compute_smell(
    const World& world,
    const SpatialIndex& spatial,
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
                    signal = spatial.has_species_at(Species::Rabbit, wx, wy, self_id)
                                 ? intensity : 0.0f;
                    break;
                case SmellChannel::Wolf:
                    signal = spatial.has_species_at(Species::Wolf, wx, wy, self_id)
                                 ? intensity : 0.0f;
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

- [ ] **Step 6: Update sim.h — add SpatialIndex member**

Add to Simulation private members:
```cpp
#include <engine/spatial_index.h>
// ...
SpatialIndex spatial_;
```

Update constructor initializer to create `spatial_(config.world_width, config.world_height)`.

- [ ] **Step 7: Update sim.cpp — rebuild spatial index each tick, use it everywhere**

In `Simulation::step()`, rebuild spatial index at the start:
```cpp
void Simulation::step(std::mt19937& rng) {
    spatial_.rebuild(creatures_);
    sense_and_think();
    act(rng);
    update();
    cull();
    reproduce(rng);
    ++tick_;
}
```

In `sense_and_think()`, pass `spatial_` instead of `creatures_`:
```cpp
auto smell = compute_smell(world_, spatial_, creature.id,
                           creature.x, creature.y, sc.smell);
```

In `act()` wolf attack section, keep the existing linear scan (spatial index is stale after movement):
```cpp
// Wolf attacks — linear scan is fine here, attacks are rare
// DO NOT use spatial_ here — it was built before movement, positions have changed
for (auto& creature : creatures_) {
    if (creature.species != Species::Wolf || !creature.action.wants_to_attack) {
        continue;
    }

    for (auto& target : creatures_) {
        if (target.species == Species::Rabbit &&
            target.x == creature.x && target.y == creature.y &&
            target.is_alive()) {

            target.state.energy = 0.0f;

            const auto& sc = species_config(creature.species);
            creature.state.energy += sc.energy_from_food;
            creature.state.energy = std::min(creature.state.energy, creature.state.max_energy);
            break;
        }
    }
}
```

**IMPORTANT**: Do NOT use the spatial index for wolf attacks. The index is built before movement, but attacks happen after movement. Creature positions will have changed. Keep the existing linear scan for wolf attacks — attacks are rare so O(n) is fine. Only use the spatial index for `compute_smell` in `sense_and_think()` which runs before movement resolves.

- [ ] **Step 8: Update existing smell tests**

All tests that call `compute_smell` need to pass a `SpatialIndex` instead of a creature vector. Pattern:

```cpp
// Old:
auto inputs = eng::compute_smell(world, creatures, 99, 10, 10, config);

// New:
eng::SpatialIndex spatial(20, 20);
spatial.rebuild(creatures);
auto inputs = eng::compute_smell(world, spatial, 99, 10, 10, config);
```

For tests that pass `{}` (empty creatures), create a SpatialIndex and don't rebuild (or rebuild with empty vec):
```cpp
eng::SpatialIndex spatial(20, 20);
spatial.rebuild({});
auto inputs = eng::compute_smell(world, spatial, 0, 10, 10, smell_config);
```

Wait — `rebuild` takes `const std::vector<Creature>&`. We can't pass `{}` directly because `SpatialIndex::rebuild` takes a const ref. Create an empty vector:
```cpp
std::vector<eng::Creature> no_creatures;
eng::SpatialIndex spatial(20, 20);
spatial.rebuild(no_creatures);
```

- [ ] **Step 9: Update CMake**

Add `src/spatial_index.cpp` to `engine/CMakeLists.txt` sources.
Add `spatial_index_test.cpp` to `engine/tests/CMakeLists.txt` via target_sources.

- [ ] **Step 10: Build and run ALL tests**

```bash
cmake --build build && ./build/engine/tests/engine_tests && ./build/libs/neuralnet/tests/neuralnet_tests && ./build/libs/evolve/tests/evolve_tests && ./build/tests/integration/integration_tests
```

Expected: all tests PASS, noticeably faster for integration test.

- [ ] **Step 11: Commit**

```bash
git add engine/
git commit -m "perf(engine): add SpatialIndex for O(1) creature lookups, replace O(n) scans"
```

---

## Task 1: SDL2 CMake Integration + Window

**Files:**
- Modify: `CMakeLists.txt` (top-level — add SDL2 find, viewer subdirectory)
- Create: `viewer/CMakeLists.txt`
- Create: `viewer/include/viewer/window.h`
- Create: `viewer/src/window.cpp`
- Modify: `app/CMakeLists.txt` — link viewer

- [ ] **Step 1: Update top-level CMakeLists.txt**

Add SDL2 find and viewer subdirectory. SDL2 is installed at `/usr/local` (Intel Homebrew).

```cmake
# After the FetchContent block, add:
list(APPEND CMAKE_PREFIX_PATH "/usr/local")
find_package(SDL2 REQUIRED)

# After add_subdirectory(engine):
add_subdirectory(viewer)
```

- [ ] **Step 2: Create viewer/CMakeLists.txt**

```cmake
add_library(viewer STATIC
    src/window.cpp
)
target_include_directories(viewer PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(viewer
    PUBLIC engine
    PRIVATE SDL2::SDL2 project_warnings
)
```

- [ ] **Step 3: Create viewer/include/viewer/window.h**

```cpp
#pragma once

#include <cstdint>
#include <string>

struct SDL_Window;
struct SDL_Renderer;

namespace viewer {

/// RAII wrapper around SDL2 window + renderer.
class Window {
public:
    Window(const std::string& title, int width, int height);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    Window(Window&&) = delete;
    Window& operator=(Window&&) = delete;

    [[nodiscard]] SDL_Renderer* renderer() const noexcept { return renderer_; }
    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }

    void clear(uint8_t r, uint8_t g, uint8_t b);
    void present();

private:
    SDL_Window* window_ = nullptr;
    SDL_Renderer* renderer_ = nullptr;
    int width_;
    int height_;
};

} // namespace viewer
```

- [ ] **Step 4: Create viewer/src/window.cpp**

```cpp
#include <viewer/window.h>

#include <SDL.h>

#include <stdexcept>

namespace viewer {

Window::Window(const std::string& title, int width, int height)
    : width_(width), height_(height) {

    if (SDL_Init(SDL_INIT_VIDEO) < 0) {
        throw std::runtime_error(std::string("SDL_Init failed: ") + SDL_GetError());
    }

    window_ = SDL_CreateWindow(
        title.c_str(),
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        width, height,
        SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE);

    if (!window_) {
        throw std::runtime_error(std::string("SDL_CreateWindow failed: ") + SDL_GetError());
    }

    renderer_ = SDL_CreateRenderer(window_, -1,
        SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);

    if (!renderer_) {
        throw std::runtime_error(std::string("SDL_CreateRenderer failed: ") + SDL_GetError());
    }
}

Window::~Window() {
    if (renderer_) SDL_DestroyRenderer(renderer_);
    if (window_) SDL_DestroyWindow(window_);
    SDL_Quit();
}

void Window::clear(uint8_t r, uint8_t g, uint8_t b) {
    SDL_SetRenderDrawColor(renderer_, r, g, b, 255);
    SDL_RenderClear(renderer_);
}

void Window::present() {
    SDL_RenderPresent(renderer_);
}

} // namespace viewer
```

- [ ] **Step 5: Update app/CMakeLists.txt**

```cmake
add_executable(ecosim main.cpp)
target_link_libraries(ecosim PRIVATE engine viewer project_warnings nlohmann_json::nlohmann_json SDL2::SDL2)
```

- [ ] **Step 6: Build to verify SDL2 links**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug && cmake --build build
```

Expected: builds without errors.

- [ ] **Step 7: Commit**

```bash
git add CMakeLists.txt viewer/ app/CMakeLists.txt
git commit -m "feat(viewer): add SDL2 Window RAII wrapper and CMake integration"
```

---

## Task 2: Camera System

**Files:**
- Create: `viewer/include/viewer/camera.h`
- Create: `viewer/src/camera.cpp`

- [ ] **Step 1: Implement camera.h**

```cpp
#pragma once

#include <SDL_rect.h>

namespace viewer {

/// 2D camera with pan and zoom for viewing the grid world.
class Camera {
public:
    Camera(float world_width, float world_height, int screen_width, int screen_height);

    /// Convert world coordinates to screen coordinates.
    [[nodiscard]] SDL_FRect world_to_screen(float wx, float wy, float w, float h) const;

    /// Convert screen coordinates to world coordinates.
    [[nodiscard]] std::pair<float, float> screen_to_world(int sx, int sy) const;

    void pan(float dx, float dy);
    void zoom(float factor, int screen_x, int screen_y);
    void set_screen_size(int w, int h);

    [[nodiscard]] float cell_size() const noexcept { return zoom_; }
    [[nodiscard]] float offset_x() const noexcept { return offset_x_; }
    [[nodiscard]] float offset_y() const noexcept { return offset_y_; }

private:
    float offset_x_ = 0.0f;  // world offset (top-left corner in world coords)
    float offset_y_ = 0.0f;
    float zoom_ = 4.0f;       // pixels per grid cell
    int screen_width_;
    int screen_height_;
    float world_width_;
    float world_height_;
};

} // namespace viewer
```

- [ ] **Step 2: Implement camera.cpp**

```cpp
#include <viewer/camera.h>

#include <algorithm>

namespace viewer {

Camera::Camera(float world_width, float world_height, int screen_width, int screen_height)
    : screen_width_(screen_width),
      screen_height_(screen_height),
      world_width_(world_width),
      world_height_(world_height) {
    // Start zoomed to fit the world
    float zoom_x = static_cast<float>(screen_width) / world_width;
    float zoom_y = static_cast<float>(screen_height) / world_height;
    zoom_ = std::min(zoom_x, zoom_y);
}

SDL_FRect Camera::world_to_screen(float wx, float wy, float w, float h) const {
    return {
        (wx - offset_x_) * zoom_,
        (wy - offset_y_) * zoom_,
        w * zoom_,
        h * zoom_,
    };
}

std::pair<float, float> Camera::screen_to_world(int sx, int sy) const {
    return {
        static_cast<float>(sx) / zoom_ + offset_x_,
        static_cast<float>(sy) / zoom_ + offset_y_,
    };
}

void Camera::pan(float dx, float dy) {
    offset_x_ += dx;
    offset_y_ += dy;
}

void Camera::zoom(float factor, int screen_x, int screen_y) {
    // Zoom toward the mouse position
    auto [world_x, world_y] = screen_to_world(screen_x, screen_y);

    zoom_ *= factor;
    zoom_ = std::clamp(zoom_, 1.0f, 64.0f);

    // Adjust offset so the world point under the mouse stays under the mouse
    offset_x_ = world_x - static_cast<float>(screen_x) / zoom_;
    offset_y_ = world_y - static_cast<float>(screen_y) / zoom_;
}

void Camera::set_screen_size(int w, int h) {
    screen_width_ = w;
    screen_height_ = h;
}

} // namespace viewer
```

- [ ] **Step 3: Add camera.cpp to viewer CMakeLists**

```cmake
add_library(viewer STATIC
    src/window.cpp
    src/camera.cpp
)
```

- [ ] **Step 4: Build to verify**

- [ ] **Step 5: Commit**

```bash
git add viewer/
git commit -m "feat(viewer): add Camera with pan and zoom-to-mouse"
```

---

## Task 3: World Renderer

**Files:**
- Create: `viewer/include/viewer/renderer.h`
- Create: `viewer/src/renderer.cpp`

- [ ] **Step 1: Implement renderer.h**

```cpp
#pragma once

#include <viewer/camera.h>
#include <viewer/window.h>

#include <engine/sim.h>

namespace viewer {

/// Renders the simulation world to an SDL2 window.
class Renderer {
public:
    explicit Renderer(Window& window);

    /// Render one frame: grass grid + creatures.
    void render(const engine::Simulation& sim, const Camera& camera);

private:
    void render_grass(const engine::World& world, const Camera& camera);
    void render_creatures(const std::vector<engine::Creature>& creatures,
                          const Camera& camera);
    void render_hud(const engine::SimStats& stats, float sim_speed);

    Window& window_;
};

} // namespace viewer
```

- [ ] **Step 2: Implement renderer.cpp**

```cpp
#include <viewer/renderer.h>

#include <SDL.h>

#include <string>

namespace viewer {

Renderer::Renderer(Window& window) : window_(window) {}

void Renderer::render(const engine::Simulation& sim, const Camera& camera) {
    window_.clear(30, 30, 30);

    render_grass(sim.world(), camera);
    render_creatures(sim.creatures(), camera);

    auto stats = sim.stats();
    render_hud(stats, 1.0f);

    window_.present();
}

void Renderer::render_grass(const engine::World& world, const Camera& camera) {
    auto* sdl_renderer = window_.renderer();

    for (std::size_t y = 0; y < world.height(); ++y) {
        for (std::size_t x = 0; x < world.width(); ++x) {
            auto rect = camera.world_to_screen(
                static_cast<float>(x), static_cast<float>(y), 1.0f, 1.0f);

            // Skip cells that are off-screen
            if (rect.x + rect.w < 0 || rect.x > static_cast<float>(window_.width()) ||
                rect.y + rect.h < 0 || rect.y > static_cast<float>(window_.height())) {
                continue;
            }

            float grass = world.cell(x, y).grass;

            // Brown (depleted) to dark green (full)
            auto g = static_cast<uint8_t>(40 + grass * 80);   // green: 40-120
            auto r = static_cast<uint8_t>(60 - grass * 40);   // red: 60-20 (brownish when low)
            uint8_t b = 20;

            SDL_SetRenderDrawColor(sdl_renderer, r, g, b, 255);
            SDL_FRect sdl_rect = {rect.x, rect.y, rect.w, rect.h};
            SDL_RenderFillRectF(sdl_renderer, &sdl_rect);
        }
    }
}

void Renderer::render_creatures(const std::vector<engine::Creature>& creatures,
                                 const Camera& camera) {
    auto* sdl_renderer = window_.renderer();

    for (const auto& c : creatures) {
        auto rect = camera.world_to_screen(
            static_cast<float>(c.x) + 0.15f,
            static_cast<float>(c.y) + 0.15f,
            0.7f, 0.7f);

        // Skip off-screen creatures
        if (rect.x + rect.w < 0 || rect.x > static_cast<float>(window_.width()) ||
            rect.y + rect.h < 0 || rect.y > static_cast<float>(window_.height())) {
            continue;
        }

        if (c.species == engine::Species::Rabbit) {
            // White/light green
            SDL_SetRenderDrawColor(sdl_renderer, 200, 230, 200, 255);
        } else {
            // Red/dark red
            SDL_SetRenderDrawColor(sdl_renderer, 200, 60, 60, 255);
        }

        SDL_FRect sdl_rect = {rect.x, rect.y, rect.w, rect.h};
        SDL_RenderFillRectF(sdl_renderer, &sdl_rect);
    }
}

void Renderer::render_hud(const engine::SimStats& stats,
                           [[maybe_unused]] float sim_speed) {
    // Full HUD text rendering requires SDL_ttf (future).
    // For now, update the window title as a zero-dependency HUD.
    auto title = "EcoSim | Tick: " + std::to_string(stats.tick)
               + " | R:" + std::to_string(stats.rabbit_count)
               + " W:" + std::to_string(stats.wolf_count);
    SDL_SetWindowTitle(SDL_RenderGetWindow(window_.renderer()), title.c_str());
}

} // namespace viewer
```

- [ ] **Step 3: Add to CMakeLists**

```cmake
add_library(viewer STATIC
    src/window.cpp
    src/camera.cpp
    src/renderer.cpp
)
```

- [ ] **Step 4: Build**

- [ ] **Step 5: Commit**

```bash
git add viewer/
git commit -m "feat(viewer): add Renderer with grass grid and creature rendering"
```

---

## Task 4: App — Viewer Mode with Event Loop

**Files:**
- Modify: `app/main.cpp`

- [ ] **Step 1: Rewrite main.cpp with viewer mode**

```cpp
#include <engine/sim.h>
#include <engine/sim_config.h>

#include <viewer/camera.h>
#include <viewer/renderer.h>
#include <viewer/window.h>

#include <SDL.h>

#include <iostream>
#include <random>
#include <string>

engine::SimConfig make_config() {
    engine::SimConfig config;
    config.world_width = 64;
    config.world_height = 64;
    config.grass_regrow_rate = 0.01f;
    config.mutation_rate = 0.1f;
    config.mutation_strength = 0.3f;

    config.initial_rabbit_count = 100;
    config.rabbit.hidden_layers = {16};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {
        .channels = {engine::SmellChannel::Grass, engine::SmellChannel::Wolf},
        .range = 8,
    };
    config.rabbit.initial_energy = 100.0f;
    config.rabbit.energy_per_tick = -0.5f;
    config.rabbit.energy_from_food = 30.0f;
    config.rabbit.reproduce_energy_threshold = 150.0f;
    config.rabbit.reproduce_energy_cost = 80.0f;

    config.initial_wolf_count = 10;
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

    return config;
}

int main(int argc, char* argv[]) {
    bool headless = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--headless") {
            headless = true;
        }
    }

    auto config = make_config();
    std::random_device rd;
    std::mt19937 rng(rd());
    engine::Simulation sim(config, rng);

    if (headless) {
        std::cout << "ecosim v0.3.0 — headless mode\n";
        std::cout << "Rabbits: " << config.initial_rabbit_count
                  << " | Wolves: " << config.initial_wolf_count << "\n\n";

        for (int t = 0; t < 5000; ++t) {
            sim.step(rng);
            if ((t + 1) % 100 == 0) {
                auto s = sim.stats();
                std::cout << "[Tick " << s.tick << "] "
                          << "R:" << s.rabbit_count
                          << " W:" << s.wolf_count << "\n";
            }
            if (sim.creature_count() == 0) {
                std::cout << "Extinction at tick " << sim.tick_count() << "\n";
                break;
            }
        }
        return 0;
    }

    // Viewer mode
    constexpr int SCREEN_W = 1024;
    constexpr int SCREEN_H = 768;

    viewer::Window window("EcoSim", SCREEN_W, SCREEN_H);
    viewer::Camera camera(
        static_cast<float>(config.world_width),
        static_cast<float>(config.world_height),
        SCREEN_W, SCREEN_H);
    viewer::Renderer renderer(window);

    bool running = true;
    bool paused = false;
    int ticks_per_frame = 1;  // sim speed
    constexpr int REPORT_INTERVAL = 100;

    while (running) {
        // Event handling
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_QUIT:
                running = false;
                break;
            case SDL_KEYDOWN:
                switch (event.key.keysym.sym) {
                case SDLK_ESCAPE:
                    running = false;
                    break;
                case SDLK_SPACE:
                    paused = !paused;
                    break;
                case SDLK_1:
                    ticks_per_frame = 1;
                    break;
                case SDLK_2:
                    ticks_per_frame = 5;
                    break;
                case SDLK_3:
                    ticks_per_frame = 20;
                    break;
                case SDLK_4:
                    ticks_per_frame = 100;
                    break;
                default:
                    break;
                }
                break;
            case SDL_MOUSEWHEEL:
                if (event.wheel.y > 0) {
                    int mx, my;
                    SDL_GetMouseState(&mx, &my);
                    camera.zoom(1.2f, mx, my);
                } else if (event.wheel.y < 0) {
                    int mx, my;
                    SDL_GetMouseState(&mx, &my);
                    camera.zoom(1.0f / 1.2f, mx, my);
                }
                break;
            case SDL_WINDOWEVENT:
                if (event.window.event == SDL_WINDOWEVENT_RESIZED) {
                    camera.set_screen_size(event.window.data1, event.window.data2);
                }
                break;
            default:
                break;
            }
        }

        // WASD panning
        const uint8_t* keys = SDL_GetKeyboardState(nullptr);
        float pan_speed = 5.0f / camera.cell_size();  // faster when zoomed out
        if (keys[SDL_SCANCODE_W]) camera.pan(0, -pan_speed);
        if (keys[SDL_SCANCODE_S]) camera.pan(0, pan_speed);
        if (keys[SDL_SCANCODE_A]) camera.pan(-pan_speed, 0);
        if (keys[SDL_SCANCODE_D]) camera.pan(pan_speed, 0);

        // Simulation ticks
        if (!paused) {
            for (int i = 0; i < ticks_per_frame; ++i) {
                sim.step(rng);

                if (sim.tick_count() % REPORT_INTERVAL == 0) {
                    auto s = sim.stats();
                    std::cout << "[Tick " << s.tick << "] "
                              << "R:" << s.rabbit_count
                              << " W:" << s.wolf_count << "\n";
                }

                if (sim.creature_count() == 0) {
                    std::cout << "Extinction at tick " << sim.tick_count() << "\n";
                    paused = true;
                    break;
                }
            }
        }

        // Render
        renderer.render(sim, camera);
    }

    return 0;
}
```

- [ ] **Step 2: Build and run**

```bash
cmake --build build && ./build/app/ecosim
```

Expected: an SDL2 window opens showing the grid world with green grass cells, white/green rabbit dots, and red wolf dots. WASD to pan, scroll to zoom, Space to pause, 1-4 for speed, Escape to quit.

- [ ] **Step 3: Verify headless mode still works**

```bash
./build/app/ecosim --headless
```

- [ ] **Step 4: Commit**

```bash
git add app/
git commit -m "feat(app): add SDL2 viewer mode with camera controls and sim speed"
```

---

## Task 5: Dev Log + README Update

**Files:**
- Create: `docs/devlog/2026-03-20-phase4-viewer.md`
- Modify: `README.md`

- [ ] **Step 1: Write dev log**

```markdown
# 2026-03-20 — Phase 4: Spatial Index + SDL2 Viewer

## What happened
Two major additions:

### Spatial Index
Added a grid-based spatial index that maps cells to creature lists. Rebuilt
once per tick (O(n)), then all creature lookups are O(1) instead of O(n).
This turned the simulation from minutes-per-hundred-ticks to seconds.

### SDL2 Viewer
Built a real-time 2D viewer:
- Grass rendered as colored cells (brown→green based on growth level)
- Rabbits as white/green dots, wolves as red dots
- Camera: WASD to pan, scroll to zoom (zooms toward mouse)
- Speed: 1-4 keys (1/5/20/100 ticks per frame)
- Space to pause, Escape to quit
- Headless mode preserved via --headless flag

## Controls
| Key | Action |
|-----|--------|
| WASD | Pan camera |
| Scroll | Zoom in/out |
| Space | Pause/resume |
| 1-4 | Sim speed (1/5/20/100 ticks/frame) |
| Escape | Quit |

## Next up
Phase 5: Creature selection (click) + neural net inspector panel.
```

- [ ] **Step 2: Update README.md**

Add viewer section:
```markdown
## Running

\`\`\`bash
# Run with viewer (default)
./build/app/ecosim

# Run headless (no window)
./build/app/ecosim --headless
\`\`\`

### Viewer Controls

| Key | Action |
|-----|--------|
| WASD | Pan camera |
| Scroll | Zoom in/out |
| Space | Pause/resume |
| 1-4 | Sim speed |
| Escape | Quit |
```

- [ ] **Step 3: Commit**

```bash
git add docs/ README.md
git commit -m "docs: add Phase 4 dev log and update README with viewer controls"
```
