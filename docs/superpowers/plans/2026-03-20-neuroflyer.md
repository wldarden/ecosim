# NeuroFlyer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a vertical-scrolling arcade game where 100 neural nets learn to dodge and destroy tower obstacles via neuroevolution, with real-time neural net visualization.

**Architecture:** NeuroFlyer is a standalone app in the monorepo that links against `libs/neuralnet` and `libs/evolve`. It has its own game logic, evolution wrapper (with topology mutation), raycast system, and SDL2 renderer. The renderer splits the screen: game on left, neural net visualization on right.

**Tech Stack:** C++20, CMake 3.24+, SDL2, libs/neuralnet, libs/evolve, Google Test.

**Spec:** `docs/superpowers/specs/2026-03-20-neuroflyer-design.md`

---

## Task 0: Project Scaffolding

**Files:**
- Modify: `CMakeLists.txt` (top-level — add neuroflyer subdirectory)
- Create: `neuroflyer/CMakeLists.txt`
- Create: `neuroflyer/include/neuroflyer/game.h`
- Create: `neuroflyer/include/neuroflyer/evolution.h`
- Create: `neuroflyer/include/neuroflyer/renderer.h`
- Create: `neuroflyer/include/neuroflyer/ray.h`
- Create: `neuroflyer/src/main.cpp`
- Create: `neuroflyer/src/game.cpp`
- Create: `neuroflyer/src/evolution.cpp`
- Create: `neuroflyer/src/renderer.cpp`
- Create: `neuroflyer/src/ray.cpp`
- Create: `neuroflyer/tests/CMakeLists.txt`

- [ ] **Step 1: Add neuroflyer to top-level CMakeLists.txt**

Add after `add_subdirectory(app)`:
```cmake
add_subdirectory(neuroflyer)
```

- [ ] **Step 2: Create neuroflyer/CMakeLists.txt**

```cmake
add_executable(neuroflyer
    src/main.cpp
    src/game.cpp
    src/evolution.cpp
    src/renderer.cpp
    src/ray.cpp
)
target_include_directories(neuroflyer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(neuroflyer PRIVATE
    neuralnet evolve SDL2::SDL2 project_warnings
)

add_subdirectory(tests)
```

- [ ] **Step 3: Create neuroflyer/tests/CMakeLists.txt**

```cmake
add_executable(neuroflyer_tests)
target_include_directories(neuroflyer_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(neuroflyer_tests PRIVATE
    neuralnet evolve GTest::gtest_main project_warnings
)
gtest_discover_tests(neuroflyer_tests)
```

- [ ] **Step 4: Create stub files**

`neuroflyer/src/main.cpp`:
```cpp
#include <iostream>

int main() {
    std::cout << "neuroflyer v0.1.0\n";
    return 0;
}
```

Create empty stubs for all other `.cpp` and `.h` files (just `#pragma once` / empty namespace) so CMake can build.

- [ ] **Step 5: Build and verify**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug && cmake --build build
./build/neuroflyer/neuroflyer
```

Expected: prints `neuroflyer v0.1.0`

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt neuroflyer/
git commit -m "feat(neuroflyer): scaffold project structure"
```

---

## Task 1: Game State — Level, Towers, Triangle, Bullets

**Files:**
- Create: `neuroflyer/include/neuroflyer/game.h`
- Create: `neuroflyer/src/game.cpp`
- Create: `neuroflyer/tests/game_test.cpp`

- [ ] **Step 1: Write failing tests**

`neuroflyer/tests/game_test.cpp`:
```cpp
#include <neuroflyer/game.h>

#include <gtest/gtest.h>

namespace nf = neuroflyer;

TEST(GameTest, LevelGeneratesTowers) {
    nf::Level level(42, 800, 600);  // seed, screen_w, screen_h
    auto towers = level.generate_towers(0.0f, 600.0f);  // y range
    EXPECT_GT(towers.size(), 0);
}

TEST(GameTest, TriangleStartsAtBottom) {
    nf::Triangle tri(400.0f, 500.0f);  // x, y (near bottom of 600px screen)
    EXPECT_FLOAT_EQ(tri.x, 400.0f);
    EXPECT_FLOAT_EQ(tri.y, 500.0f);
    EXPECT_TRUE(tri.alive);
}

TEST(GameTest, TriangleMoves) {
    nf::Triangle tri(400.0f, 500.0f);
    tri.apply_actions(true, false, true, false, false);  // up, not down, left, not right, not shoot
    tri.update(800.0f, 600.0f);  // screen bounds
    EXPECT_LT(tri.x, 400.0f);  // moved left
    EXPECT_LT(tri.y, 500.0f);  // moved up
}

TEST(GameTest, TriangleClampsToScreen) {
    nf::Triangle tri(0.0f, 0.0f);
    tri.apply_actions(true, false, true, false, false);  // up + left at corner
    tri.update(800.0f, 600.0f);
    EXPECT_GE(tri.x, 0.0f);
    EXPECT_GE(tri.y, 0.0f);
}

TEST(GameTest, BulletMovesUp) {
    nf::Bullet b{.x = 100.0f, .y = 500.0f, .alive = true};
    b.update();
    EXPECT_LT(b.y, 500.0f);
}

TEST(GameTest, TowerCollisionKillsTriangle) {
    nf::Triangle tri(100.0f, 100.0f);
    nf::Tower tower{.x = 100.0f, .y = 100.0f, .radius = 20.0f, .alive = true};
    EXPECT_TRUE(nf::check_collision(tri, tower));
}

TEST(GameTest, BulletDestroysTower) {
    nf::Bullet bullet{.x = 100.0f, .y = 100.0f, .alive = true};
    nf::Tower tower{.x = 105.0f, .y = 105.0f, .radius = 20.0f, .alive = true};
    EXPECT_TRUE(nf::check_bullet_hit(bullet, tower));
}

TEST(GameTest, GameSessionScoring) {
    nf::GameSession session(42, 800.0f, 600.0f);  // seed, screen dims
    session.tick();
    session.tick();
    EXPECT_GT(session.score(), 0.0f);
    EXPECT_TRUE(session.alive());
}
```

- [ ] **Step 2: Implement game.h**

```cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace neuroflyer {

inline constexpr float LEVEL_LENGTH = 10000.0f;
inline constexpr float SCROLL_SPEED = 2.0f;

struct Tower {
    float x, y;
    float radius = 20.0f;
    bool alive = true;
};

struct Bullet {
    float x, y;
    bool alive = true;
    static constexpr float SPEED = 8.0f;

    void update() { y -= SPEED; }
};

struct Triangle {
    float x, y;
    bool alive = true;
    int shoot_cooldown = 0;
    static constexpr float SPEED = 4.0f;
    static constexpr float SIZE = 12.0f;
    static constexpr int FIRE_COOLDOWN = 10;

    Triangle(float x, float y) : x(x), y(y) {}

    void apply_actions(bool up, bool down, bool left, bool right, bool shoot);
    void update(float screen_w, float screen_h);

    // Set by apply_actions, consumed by update
    float dx = 0.0f, dy = 0.0f;
    bool wants_shoot = false;
};

/// Check if a triangle collides with a tower.
[[nodiscard]] bool check_collision(const Triangle& tri, const Tower& tower);

/// Check if a bullet hits a tower.
[[nodiscard]] bool check_bullet_hit(const Bullet& bullet, const Tower& tower);

/// Generates towers deterministically from a seed.
class Level {
public:
    Level(uint32_t seed, float screen_w, float screen_h);

    /// Generate towers for a vertical range [y_min, y_max] in world space.
    [[nodiscard]] std::vector<Tower> generate_towers(float y_min, float y_max) const;

    [[nodiscard]] uint32_t seed() const noexcept { return seed_; }

private:
    uint32_t seed_;
    float screen_w_;
    float screen_h_;
};

/// One individual's playthrough of a level.
class GameSession {
public:
    GameSession(uint32_t level_seed, float screen_w, float screen_h);

    /// Advance one tick. Call after applying neural net outputs via set_actions().
    void tick();

    /// Set the neural net's action outputs for the next tick.
    void set_actions(bool up, bool down, bool left, bool right, bool shoot);

    [[nodiscard]] bool alive() const noexcept { return triangle_.alive; }
    [[nodiscard]] float score() const noexcept { return distance_score_ + towers_destroyed_ * 50.0f; }
    [[nodiscard]] float distance() const noexcept { return distance_score_; }
    [[nodiscard]] const Triangle& triangle() const noexcept { return triangle_; }
    [[nodiscard]] const std::vector<Tower>& towers() const noexcept { return towers_; }
    [[nodiscard]] const std::vector<Bullet>& bullets() const noexcept { return bullets_; }
    [[nodiscard]] float scroll_offset() const noexcept { return scroll_offset_; }

    static constexpr float SCREEN_W = 800.0f;
    static constexpr float SCREEN_H = 600.0f;

private:
    Triangle triangle_;
    std::vector<Tower> towers_;
    std::vector<Bullet> bullets_;
    Level level_;
    float scroll_offset_ = 0.0f;
    float distance_score_ = 0.0f;
    int towers_destroyed_ = 0;
    float screen_w_, screen_h_;
};

} // namespace neuroflyer
```

- [ ] **Step 3: Implement game.cpp**

```cpp
#include <neuroflyer/game.h>

#include <algorithm>
#include <cmath>

namespace neuroflyer {

void Triangle::apply_actions(bool up, bool down, bool left, bool right, bool shoot) {
    dx = 0.0f;
    dy = 0.0f;
    if (up) dy -= SPEED;
    if (down) dy += SPEED;
    if (left) dx -= SPEED;
    if (right) dx += SPEED;
    wants_shoot = shoot;
}

void Triangle::update(float screen_w, float screen_h) {
    x += dx;
    y += dy;
    x = std::clamp(x, SIZE, screen_w - SIZE);
    y = std::clamp(y, SIZE, screen_h - SIZE);

    if (shoot_cooldown > 0) --shoot_cooldown;
}

bool check_collision(const Triangle& tri, const Tower& tower) {
    if (!tower.alive) return false;
    float dx = tri.x - tower.x;
    float dy = tri.y - tower.y;
    float dist = std::sqrt(dx * dx + dy * dy);
    return dist < (Triangle::SIZE + tower.radius);
}

bool check_bullet_hit(const Bullet& bullet, const Tower& tower) {
    if (!bullet.alive || !tower.alive) return false;
    float dx = bullet.x - tower.x;
    float dy = bullet.y - tower.y;
    float dist = std::sqrt(dx * dx + dy * dy);
    return dist < tower.radius;
}

// --- Level ---

Level::Level(uint32_t seed, float screen_w, [[maybe_unused]] float screen_h)
    : seed_(seed), screen_w_(screen_w), screen_h_(screen_h) {}

std::vector<Tower> Level::generate_towers(float y_min, float y_max) const {
    std::vector<Tower> towers;
    std::mt19937 rng(seed_);

    // Generate towers at regular intervals with random x positions
    std::uniform_real_distribution<float> x_dist(40.0f, screen_w_ - 40.0f);
    std::uniform_real_distribution<float> radius_dist(15.0f, 35.0f);

    // Tower every 80-150 pixels of vertical distance
    float y = 0.0f;
    std::uniform_real_distribution<float> gap_dist(80.0f, 150.0f);

    while (y < LEVEL_LENGTH) {
        y += gap_dist(rng);
        float tower_x = x_dist(rng);
        float tower_r = radius_dist(rng);

        // Only include towers in the requested range
        if (y >= y_min && y <= y_max) {
            towers.push_back({.x = tower_x, .y = y, .radius = tower_r, .alive = true});
        }
    }

    return towers;
}

// --- GameSession ---

GameSession::GameSession(uint32_t level_seed, float screen_w, float screen_h)
    : triangle_(screen_w / 2.0f, screen_h * 0.8f),
      level_(level_seed, screen_w, screen_h),
      screen_w_(screen_w), screen_h_(screen_h) {

    // Pre-generate all towers for the level
    towers_ = level_.generate_towers(0.0f, LEVEL_LENGTH);
}

void GameSession::set_actions(bool up, bool down, bool left, bool right, bool shoot) {
    triangle_.apply_actions(up, down, left, right, shoot);
}

void GameSession::tick() {
    if (!triangle_.alive) return;

    // Scroll
    scroll_offset_ += neuroflyer::SCROLL_SPEED;
    distance_score_ = scroll_offset_;

    // Update triangle
    triangle_.update(screen_w_, screen_h_);

    // Fire bullet
    if (triangle_.wants_shoot && triangle_.shoot_cooldown <= 0) {
        bullets_.push_back({.x = triangle_.x, .y = triangle_.y - Triangle::SIZE});
        triangle_.shoot_cooldown = Triangle::FIRE_COOLDOWN;
    }

    // Update bullets
    for (auto& b : bullets_) {
        if (b.alive) b.update();
        if (b.y < scroll_offset_ - screen_h_) b.alive = false;  // off screen
    }

    // Move towers with scroll (convert world coords to screen coords for collision)
    // Check collisions
    for (auto& tower : towers_) {
        if (!tower.alive) continue;

        float screen_tower_y = tower.y - scroll_offset_ + screen_h_;

        // Check bullet hits
        for (auto& bullet : bullets_) {
            if (!bullet.alive) continue;
            // Create a temporary tower at screen coords for collision check
            Tower screen_tower{.x = tower.x, .y = screen_tower_y, .radius = tower.radius, .alive = true};
            if (check_bullet_hit(bullet, screen_tower)) {
                tower.alive = false;
                bullet.alive = false;
                ++towers_destroyed_;
            }
        }

        // Check triangle collision
        Tower screen_tower{.x = tower.x, .y = screen_tower_y, .radius = tower.radius, .alive = true};
        if (check_collision(triangle_, screen_tower)) {
            triangle_.alive = false;
        }
    }

    // Clean up dead bullets
    std::erase_if(bullets_, [](const Bullet& b) { return !b.alive; });

    // Check if level complete
    if (scroll_offset_ >= LEVEL_LENGTH) {
        // Survived the whole level — stop scrolling
    }
}

} // namespace neuroflyer
```

- [ ] **Step 4: Register test sources in CMake**

Add to `neuroflyer/tests/CMakeLists.txt`:
```cmake
target_sources(neuroflyer_tests PRIVATE game_test.cpp)
```

Note: game_test needs to link against the game code. Since neuroflyer is an executable not a library, we need to compile game.cpp into the test too. Update tests CMakeLists:
```cmake
add_executable(neuroflyer_tests
    game_test.cpp
    ../src/game.cpp
)
target_include_directories(neuroflyer_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_link_libraries(neuroflyer_tests PRIVATE
    neuralnet evolve GTest::gtest_main project_warnings
)
gtest_discover_tests(neuroflyer_tests)
```

- [ ] **Step 5: Build and run tests**

```bash
cmake --build build && ./build/neuroflyer/tests/neuroflyer_tests
```

Expected: all 8 game tests PASS.

- [ ] **Step 6: Commit**

```bash
git add neuroflyer/
git commit -m "feat(neuroflyer): add game state — level, towers, triangle, bullets, collision"
```

---

## Task 2: Raycast System

**Files:**
- Create: `neuroflyer/include/neuroflyer/ray.h`
- Create: `neuroflyer/src/ray.cpp`
- Create: `neuroflyer/tests/ray_test.cpp`

- [ ] **Step 1: Write failing tests**

`neuroflyer/tests/ray_test.cpp`:
```cpp
#include <neuroflyer/ray.h>
#include <neuroflyer/game.h>

#include <gtest/gtest.h>

namespace nf = neuroflyer;

TEST(RayTest, RayHitsNearbyTower) {
    nf::Triangle tri(400.0f, 500.0f);
    std::vector<nf::Tower> towers = {
        {.x = 400.0f, .y = 300.0f, .radius = 20.0f, .alive = true},  // directly ahead
    };

    auto rays = nf::cast_rays(tri, towers, 300.0f, 12);

    // Ray pointing straight up (index ~6, middle of 12-ray arc) should detect tower
    // Find the ray with the shortest distance (closest hit)
    float min_dist = 1.0f;
    for (float d : rays) {
        min_dist = std::min(min_dist, d);
    }
    EXPECT_LT(min_dist, 1.0f);  // at least one ray hit something
}

TEST(RayTest, NoTowersAllClear) {
    nf::Triangle tri(400.0f, 500.0f);
    std::vector<nf::Tower> towers;  // empty

    auto rays = nf::cast_rays(tri, towers, 300.0f, 12);

    EXPECT_EQ(rays.size(), 12);
    for (float d : rays) {
        EXPECT_FLOAT_EQ(d, 1.0f);  // all clear
    }
}

TEST(RayTest, DeadTowersIgnored) {
    nf::Triangle tri(400.0f, 500.0f);
    std::vector<nf::Tower> towers = {
        {.x = 400.0f, .y = 300.0f, .radius = 20.0f, .alive = false},  // dead
    };

    auto rays = nf::cast_rays(tri, towers, 300.0f, 12);

    for (float d : rays) {
        EXPECT_FLOAT_EQ(d, 1.0f);  // dead tower invisible
    }
}

TEST(RayTest, CorrectRayCount) {
    nf::Triangle tri(400.0f, 500.0f);
    auto rays = nf::cast_rays(tri, {}, 300.0f, 12);
    EXPECT_EQ(rays.size(), 12);

    auto rays8 = nf::cast_rays(tri, {}, 300.0f, 8);
    EXPECT_EQ(rays8.size(), 8);
}
```

- [ ] **Step 2: Implement ray.h**

```cpp
#pragma once

#include <neuroflyer/game.h>

#include <vector>

namespace neuroflyer {

/// Cast rays from the triangle in a forward-facing arc.
/// Returns `num_rays` distance values, each 0.0 (touching obstacle) to 1.0 (nothing in range).
/// Rays span 180 degrees from left to right. First hit only (occlusion).
/// `max_range` is the maximum ray distance in pixels.
[[nodiscard]] std::vector<float> cast_rays(
    const Triangle& tri,
    const std::vector<Tower>& towers,
    float max_range,
    int num_rays);

/// Get the endpoint of a ray for visualization.
/// Returns (end_x, end_y) — either the hit point or max_range along the ray direction.
struct RayEndpoint {
    float x, y;
    float distance;  // 0.0–1.0 normalized
};

[[nodiscard]] std::vector<RayEndpoint> cast_rays_with_endpoints(
    const Triangle& tri,
    const std::vector<Tower>& towers,
    float max_range,
    int num_rays);

} // namespace neuroflyer
```

- [ ] **Step 3: Implement ray.cpp**

```cpp
#include <neuroflyer/ray.h>

#include <cmath>
#include <limits>

namespace neuroflyer {

namespace {

constexpr float PI = 3.14159265358979323846f;

/// Ray-circle intersection. Returns distance along ray to first hit, or -1 if no hit.
float ray_circle_intersect(float ox, float oy, float dx, float dy,
                            float cx, float cy, float r) {
    float fx = ox - cx;
    float fy = oy - cy;
    float a = dx * dx + dy * dy;
    float b = 2.0f * (fx * dx + fy * dy);
    float c = fx * fx + fy * fy - r * r;
    float discriminant = b * b - 4.0f * a * c;

    if (discriminant < 0.0f) return -1.0f;

    float sqrt_disc = std::sqrt(discriminant);
    float t1 = (-b - sqrt_disc) / (2.0f * a);
    float t2 = (-b + sqrt_disc) / (2.0f * a);

    if (t1 >= 0.0f) return t1;
    if (t2 >= 0.0f) return t2;
    return -1.0f;
}

} // namespace

std::vector<float> cast_rays(
    const Triangle& tri,
    const std::vector<Tower>& towers,
    float max_range,
    int num_rays) {

    std::vector<float> distances(static_cast<std::size_t>(num_rays), 1.0f);

    for (int i = 0; i < num_rays; ++i) {
        // Arc from -90 to +90 degrees (left to right, forward-facing)
        float angle = -PI / 2.0f + PI * static_cast<float>(i) / static_cast<float>(num_rays - 1);
        // In screen coords: up is -y, so forward is (sin(angle), -cos(angle))
        float dx = std::sin(angle);
        float dy = -std::cos(angle);

        float closest = max_range;

        for (const auto& tower : towers) {
            if (!tower.alive) continue;

            float t = ray_circle_intersect(tri.x, tri.y, dx, dy,
                                            tower.x, tower.y, tower.radius);
            if (t >= 0.0f && t < closest) {
                closest = t;
            }
        }

        distances[static_cast<std::size_t>(i)] = closest / max_range;
    }

    return distances;
}

std::vector<RayEndpoint> cast_rays_with_endpoints(
    const Triangle& tri,
    const std::vector<Tower>& towers,
    float max_range,
    int num_rays) {

    std::vector<RayEndpoint> endpoints(static_cast<std::size_t>(num_rays));

    for (int i = 0; i < num_rays; ++i) {
        float angle = -PI / 2.0f + PI * static_cast<float>(i) / static_cast<float>(num_rays - 1);
        float dx = std::sin(angle);
        float dy = -std::cos(angle);

        float closest = max_range;

        for (const auto& tower : towers) {
            if (!tower.alive) continue;

            float t = ray_circle_intersect(tri.x, tri.y, dx, dy,
                                            tower.x, tower.y, tower.radius);
            if (t >= 0.0f && t < closest) {
                closest = t;
            }
        }

        auto idx = static_cast<std::size_t>(i);
        endpoints[idx].x = tri.x + dx * closest;
        endpoints[idx].y = tri.y + dy * closest;
        endpoints[idx].distance = closest / max_range;
    }

    return endpoints;
}

} // namespace neuroflyer
```

- [ ] **Step 4: Add ray.cpp to test compilation, build, run**

Update `neuroflyer/tests/CMakeLists.txt` to also compile `../src/ray.cpp` and add `ray_test.cpp`.

```bash
cmake --build build && ./build/neuroflyer/tests/neuroflyer_tests
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add neuroflyer/
git commit -m "feat(neuroflyer): add raycast system with circle intersection and occlusion"
```

---

## Task 3: Topology-Aware Evolution

**Files:**
- Create: `neuroflyer/include/neuroflyer/evolution.h`
- Create: `neuroflyer/src/evolution.cpp`
- Create: `neuroflyer/tests/evolution_test.cpp`

- [ ] **Step 1: Write failing tests**

`neuroflyer/tests/evolution_test.cpp`:
```cpp
#include <neuroflyer/evolution.h>

#include <gtest/gtest.h>

namespace nf = neuroflyer;

TEST(EvolutionTest, CreateIndividual) {
    std::mt19937 rng(42);
    auto ind = nf::Individual::random(15, {12, 12}, 5, rng);

    EXPECT_EQ(ind.topology.input_size, 15);
    EXPECT_EQ(ind.topology.layers.size(), 3);  // 2 hidden + 1 output
    EXPECT_GT(ind.genome.genes().size(), 0);
}

TEST(EvolutionTest, BuildNetworkFromIndividual) {
    std::mt19937 rng(42);
    auto ind = nf::Individual::random(15, {12, 12}, 5, rng);
    auto net = ind.build_network();

    EXPECT_EQ(net.input_size(), 15);
    EXPECT_EQ(net.output_size(), 5);

    std::vector<float> input(15, 0.5f);
    auto output = net.forward(input);
    EXPECT_EQ(output.size(), 5);
}

TEST(EvolutionTest, TopologyEquality) {
    std::mt19937 rng(42);
    auto a = nf::Individual::random(15, {12, 12}, 5, rng);
    auto b = nf::Individual::random(15, {12, 12}, 5, rng);
    auto c = nf::Individual::random(15, {12, 8}, 5, rng);  // different topology

    EXPECT_TRUE(nf::same_topology(a, b));
    EXPECT_FALSE(nf::same_topology(a, c));
}

TEST(EvolutionTest, WeightMutation) {
    std::mt19937 rng(42);
    auto ind = nf::Individual::random(15, {12, 12}, 5, rng);
    auto original = ind.genome.genes();

    nf::EvolutionConfig config;
    nf::mutate_individual(ind, config, rng);

    EXPECT_NE(ind.genome.genes(), original);
}

TEST(EvolutionTest, TopologyMutationAddNode) {
    std::mt19937 rng(42);
    auto ind = nf::Individual::random(4, {3}, 2, rng);
    auto original_weights = ind.genome.genes().size();

    nf::add_node(ind, rng);

    // Should have more weights now
    EXPECT_GT(ind.genome.genes().size(), original_weights);
    // Topology should have changed
    bool found_larger = false;
    for (const auto& layer : ind.topology.layers) {
        if (layer.output_size > 3) found_larger = true;
    }
    // Either a layer grew or a new layer was added — genome grew either way
    EXPECT_GT(ind.genome.genes().size(), original_weights);
}

TEST(EvolutionTest, PopulationEvolves) {
    std::mt19937 rng(42);
    nf::EvolutionConfig config;
    config.population_size = 20;

    auto pop = nf::create_population(15, {12, 12}, 5, config, rng);
    EXPECT_EQ(pop.size(), 20);

    // Assign fitness
    for (std::size_t i = 0; i < pop.size(); ++i) {
        pop[i].fitness = static_cast<float>(i);
    }

    auto next = nf::evolve_population(pop, config, rng);
    EXPECT_EQ(next.size(), 20);
}
```

- [ ] **Step 2: Implement evolution.h**

```cpp
#pragma once

#include <evolve/genome.h>
#include <neuralnet/network.h>

#include <cstddef>
#include <random>
#include <vector>

namespace neuroflyer {

struct EvolutionConfig {
    std::size_t population_size = 100;
    std::size_t elitism_count = 3;
    std::size_t tournament_size = 5;
    float weight_mutation_rate = 0.1f;
    float weight_mutation_strength = 0.3f;
    float add_node_chance = 0.01f;
    float remove_node_chance = 0.005f;
    float add_layer_chance = 0.002f;
    float remove_layer_chance = 0.002f;
};

struct Individual {
    neuralnet::NetworkTopology topology;
    evolve::Genome genome;
    float fitness = 0.0f;

    /// Create a random individual with the given architecture.
    static Individual random(std::size_t input_size,
                              std::vector<std::size_t> hidden_layers,
                              std::size_t output_size,
                              std::mt19937& rng);

    /// Build a usable Network from this individual's topology + genome.
    [[nodiscard]] neuralnet::Network build_network() const;
};

/// Check if two individuals have the same topology.
[[nodiscard]] bool same_topology(const Individual& a, const Individual& b);

/// Count the number of weights needed for a topology.
[[nodiscard]] std::size_t count_weights(const neuralnet::NetworkTopology& topo);

/// Weight mutation (delegates to evolve::mutate).
void mutate_individual(Individual& ind, const EvolutionConfig& config, std::mt19937& rng);

/// Topology mutations — modify topology and resize genome to match.
void add_node(Individual& ind, std::mt19937& rng);
void remove_node(Individual& ind, std::mt19937& rng);
void add_layer(Individual& ind, std::mt19937& rng);
void remove_layer(Individual& ind, std::mt19937& rng);

/// Apply all mutations (weight + rare topology).
void apply_mutations(Individual& ind, const EvolutionConfig& config, std::mt19937& rng);

/// Create an initial population.
[[nodiscard]] std::vector<Individual> create_population(
    std::size_t input_size,
    std::vector<std::size_t> hidden_layers,
    std::size_t output_size,
    const EvolutionConfig& config,
    std::mt19937& rng);

/// Evolve one generation. Returns next population.
[[nodiscard]] std::vector<Individual> evolve_population(
    std::vector<Individual>& population,
    const EvolutionConfig& config,
    std::mt19937& rng);

} // namespace neuroflyer
```

- [ ] **Step 3: Implement evolution.cpp**

Key implementation details:
- `Individual::random()` builds a `NetworkTopology`, counts weights, creates a random `Genome` of that size
- `Individual::build_network()` constructs a `neuralnet::Network(topology, genome.genes())`
- `same_topology()` compares layer count and each layer's output_size
- `add_node()` picks a random hidden layer, increments its output_size, resizes genome with small random values for new weights
- `remove_node()` picks a random hidden layer with >1 neurons, decrements, resizes genome
- `add_layer()` inserts a 1-neuron Tanh layer at random position in hidden layers
- `remove_layer()` removes a random hidden layer if >1 hidden layers exist
- `evolve_population()` sorts by fitness, preserves elites, tournament-selects parents, crossovers same-topology or asexual, applies mutations

The genome resize after topology mutation: build the old weight count, apply the topology change, build the new weight count, then resize the genome (truncating or appending small random values).

```cpp
#include <neuroflyer/evolution.h>

#include <algorithm>
#include <cassert>

namespace neuroflyer {

std::size_t count_weights(const neuralnet::NetworkTopology& topo) {
    std::size_t total = 0;
    std::size_t prev = topo.input_size;
    for (const auto& layer : topo.layers) {
        total += prev * layer.output_size + layer.output_size;
        prev = layer.output_size;
    }
    return total;
}

Individual Individual::random(std::size_t input_size,
                               std::vector<std::size_t> hidden_layers,
                               std::size_t output_size,
                               std::mt19937& rng) {
    Individual ind;
    ind.topology.input_size = input_size;
    for (auto h : hidden_layers) {
        ind.topology.layers.push_back({.output_size = h, .activation = neuralnet::Activation::Tanh});
    }
    ind.topology.layers.push_back({.output_size = output_size, .activation = neuralnet::Activation::Tanh});

    auto size = count_weights(ind.topology);
    ind.genome = evolve::Genome::random(size, -1.0f, 1.0f, rng);
    return ind;
}

neuralnet::Network Individual::build_network() const {
    return neuralnet::Network(topology, genome.genes());
}

bool same_topology(const Individual& a, const Individual& b) {
    if (a.topology.input_size != b.topology.input_size) return false;
    if (a.topology.layers.size() != b.topology.layers.size()) return false;
    for (std::size_t i = 0; i < a.topology.layers.size(); ++i) {
        if (a.topology.layers[i].output_size != b.topology.layers[i].output_size) return false;
    }
    return true;
}

void mutate_individual(Individual& ind, const EvolutionConfig& config, std::mt19937& rng) {
    evolve::MutationConfig mc{.rate = config.weight_mutation_rate,
                               .strength = config.weight_mutation_strength};
    evolve::mutate(ind.genome, mc, rng);
}

namespace {

void resize_genome(Individual& ind, std::mt19937& rng) {
    auto needed = count_weights(ind.topology);
    auto& genes = ind.genome.genes();
    if (genes.size() < needed) {
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
        while (genes.size() < needed) {
            genes.push_back(dist(rng));
        }
    } else if (genes.size() > needed) {
        genes.resize(needed);
    }
}

} // namespace

void add_node(Individual& ind, std::mt19937& rng) {
    // Don't count the output layer
    auto num_hidden = ind.topology.layers.size() - 1;
    if (num_hidden == 0) return;

    std::uniform_int_distribution<std::size_t> layer_dist(0, num_hidden - 1);
    auto idx = layer_dist(rng);
    ind.topology.layers[idx].output_size += 1;
    resize_genome(ind, rng);
}

void remove_node(Individual& ind, std::mt19937& rng) {
    auto num_hidden = ind.topology.layers.size() - 1;
    if (num_hidden == 0) return;

    // Find layers with >1 neuron
    std::vector<std::size_t> candidates;
    for (std::size_t i = 0; i < num_hidden; ++i) {
        if (ind.topology.layers[i].output_size > 1) {
            candidates.push_back(i);
        }
    }
    if (candidates.empty()) return;

    std::uniform_int_distribution<std::size_t> dist(0, candidates.size() - 1);
    auto idx = candidates[dist(rng)];
    ind.topology.layers[idx].output_size -= 1;
    resize_genome(ind, rng);
}

void add_layer(Individual& ind, std::mt19937& rng) {
    auto num_hidden = ind.topology.layers.size() - 1;
    std::uniform_int_distribution<std::size_t> pos_dist(0, num_hidden);
    auto pos = pos_dist(rng);

    neuralnet::LayerDef new_layer{.output_size = 1, .activation = neuralnet::Activation::Tanh};
    ind.topology.layers.insert(ind.topology.layers.begin() + static_cast<long>(pos), new_layer);
    resize_genome(ind, rng);
}

void remove_layer(Individual& ind, std::mt19937& rng) {
    auto num_hidden = ind.topology.layers.size() - 1;
    if (num_hidden <= 1) return;  // keep at least 1 hidden layer

    std::uniform_int_distribution<std::size_t> dist(0, num_hidden - 1);
    auto idx = dist(rng);
    ind.topology.layers.erase(ind.topology.layers.begin() + static_cast<long>(idx));
    resize_genome(ind, rng);
}

void apply_mutations(Individual& ind, const EvolutionConfig& config, std::mt19937& rng) {
    std::uniform_real_distribution<float> chance(0.0f, 1.0f);

    // Topology mutations (rare)
    if (chance(rng) < config.add_node_chance) add_node(ind, rng);
    if (chance(rng) < config.remove_node_chance) remove_node(ind, rng);
    if (chance(rng) < config.add_layer_chance) add_layer(ind, rng);
    if (chance(rng) < config.remove_layer_chance) remove_layer(ind, rng);

    // Weight mutation (common)
    mutate_individual(ind, config, rng);
}

std::vector<Individual> create_population(
    std::size_t input_size,
    std::vector<std::size_t> hidden_layers,
    std::size_t output_size,
    const EvolutionConfig& config,
    std::mt19937& rng) {

    std::vector<Individual> pop;
    pop.reserve(config.population_size);
    for (std::size_t i = 0; i < config.population_size; ++i) {
        pop.push_back(Individual::random(input_size, hidden_layers, output_size, rng));
    }
    return pop;
}

std::vector<Individual> evolve_population(
    std::vector<Individual>& population,
    const EvolutionConfig& config,
    std::mt19937& rng) {

    // Sort by fitness descending
    std::sort(population.begin(), population.end(),
              [](const Individual& a, const Individual& b) { return a.fitness > b.fitness; });

    std::vector<Individual> next;
    next.reserve(config.population_size);

    // Elitism
    for (std::size_t i = 0; i < config.elitism_count && i < population.size(); ++i) {
        next.push_back(population[i]);  // copy
    }

    // Tournament selection + crossover/mutation
    std::uniform_int_distribution<std::size_t> idx_dist(0, population.size() - 1);

    while (next.size() < config.population_size) {
        // Tournament select parent A
        std::size_t best_a = idx_dist(rng);
        for (std::size_t t = 1; t < config.tournament_size; ++t) {
            auto candidate = idx_dist(rng);
            if (population[candidate].fitness > population[best_a].fitness) {
                best_a = candidate;
            }
        }

        Individual child;

        // Try to find a same-topology partner for crossover
        bool crossed = false;
        for (int attempt = 0; attempt < 5; ++attempt) {
            std::size_t best_b = idx_dist(rng);
            for (std::size_t t = 1; t < config.tournament_size; ++t) {
                auto candidate = idx_dist(rng);
                if (population[candidate].fitness > population[best_b].fitness) {
                    best_b = candidate;
                }
            }

            if (best_b != best_a && same_topology(population[best_a], population[best_b])) {
                child.topology = population[best_a].topology;
                child.genome = evolve::crossover_uniform(
                    population[best_a].genome, population[best_b].genome, rng);
                crossed = true;
                break;
            }
        }

        if (!crossed) {
            // Asexual — copy parent
            child.topology = population[best_a].topology;
            child.genome = evolve::Genome(population[best_a].genome.genes());
        }

        apply_mutations(child, config, rng);
        next.push_back(std::move(child));
    }

    return next;
}

} // namespace neuroflyer
```

- [ ] **Step 4: Update test CMakeLists to include evolution.cpp**

Add `../src/evolution.cpp` and `evolution_test.cpp` to the test executable.

- [ ] **Step 5: Build and run tests**

```bash
cmake --build build && ./build/neuroflyer/tests/neuroflyer_tests
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add neuroflyer/
git commit -m "feat(neuroflyer): add topology-aware evolution with NEAT-lite mutations"
```

---

## Task 4: Renderer — Game Panel + Neural Net Visualization

**Files:**
- Create: `neuroflyer/include/neuroflyer/renderer.h`
- Create: `neuroflyer/src/renderer.cpp`

- [ ] **Step 1: Implement renderer.h**

```cpp
#pragma once

#include <neuroflyer/evolution.h>
#include <neuroflyer/game.h>
#include <neuroflyer/ray.h>

#include <neuralnet/network.h>

#include <cstddef>
#include <string>
#include <vector>

struct SDL_Renderer;
struct SDL_Window;

namespace neuroflyer {

enum class ViewMode { Swarm, Best, Worst };

struct RenderState {
    ViewMode view = ViewMode::Swarm;
    std::size_t generation = 0;
    std::size_t alive_count = 0;
    std::size_t total_count = 0;
    float best_score = 0.0f;
    float avg_score = 0.0f;
};

class Renderer {
public:
    Renderer(SDL_Renderer* sdl_renderer, SDL_Window* sdl_window,
             int screen_w, int screen_h);

    /// Render one frame: game panel (left) + neural net panel (right).
    void render(const std::vector<GameSession>& sessions,
                std::size_t focused_idx,
                const Individual& focused_individual,
                const neuralnet::Network& focused_net,
                const std::vector<RayEndpoint>& focused_rays,
                const RenderState& state);

private:
    void render_game_panel(const std::vector<GameSession>& sessions,
                           std::size_t focused_idx,
                           const std::vector<RayEndpoint>& focused_rays,
                           const RenderState& state);

    void render_net_panel(const Individual& individual,
                          const neuralnet::Network& net,
                          const RenderState& state);

    void render_node(float x, float y, float radius, float activation,
                     uint8_t r, uint8_t g, uint8_t b);

    SDL_Renderer* renderer_;
    SDL_Window* window_;
    int screen_w_;
    int screen_h_;
    int game_w_;   // left panel width (~60%)
    int net_w_;    // right panel width (~40%)
};

} // namespace neuroflyer
```

- [ ] **Step 2: Implement renderer.cpp**

This is the largest file. Key sections:

**Game panel** (left 60%):
- Dark background
- Towers as filled circles (gray, red flash on destroy)
- All triangles in swarm mode (semi-transparent), focused one opaque
- In solo mode (best/worst), only the focused triangle
- Bullets as yellow rectangles
- Raycasts as colored lines from focused triangle (green→red by distance)
- Scroll offset applied to tower y positions

**Neural net panel** (right 40%):
- Background slightly lighter dark
- Input nodes (left): 12 ray nodes + 2 position + 1 velocity, brightness = activation
- Hidden layers (middle): nodes arranged in columns per layer, connections drawn as lines
- Output nodes (right): 5 labeled nodes (UP/DOWN/LEFT/RIGHT/SHOOT), with activation bars
- Connection color: blue positive, red negative, thickness = |weight|
- Node brightness = activation value from `get_all_activations()`
- Gen stats at top of panel

Use `SDL_RenderDrawLine`, `SDL_RenderFillRect`, and manual circle drawing (midpoint circle algorithm or filled rect approximation).

The full implementation is ~300 lines. Key patterns:
- `render_node()` draws a filled circle as a series of horizontal lines
- Connection rendering iterates layer pairs, drawing lines between node positions
- Node positions are computed from topology (layer count, nodes per layer)

```cpp
#include <neuroflyer/renderer.h>

#include <SDL.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace neuroflyer {

Renderer::Renderer(SDL_Renderer* sdl_renderer, SDL_Window* sdl_window,
                   int screen_w, int screen_h)
    : renderer_(sdl_renderer), window_(sdl_window),
      screen_w_(screen_w), screen_h_(screen_h) {
    game_w_ = static_cast<int>(screen_w * 0.6f);
    net_w_ = screen_w - game_w_;
}

void Renderer::render_node(float x, float y, float radius, float activation,
                            uint8_t r, uint8_t g, uint8_t b) {
    auto a = static_cast<uint8_t>(40 + std::clamp(activation, 0.0f, 1.0f) * 215);
    SDL_SetRenderDrawColor(renderer_, r, g, b, a);

    // Simple filled circle approximation
    int cx = static_cast<int>(x);
    int cy = static_cast<int>(y);
    int rad = static_cast<int>(radius);
    for (int dy = -rad; dy <= rad; ++dy) {
        int dx = static_cast<int>(std::sqrt(static_cast<float>(rad * rad - dy * dy)));
        SDL_RenderDrawLine(renderer_, cx - dx, cy + dy, cx + dx, cy + dy);
    }
}

void Renderer::render(const std::vector<GameSession>& sessions,
                       std::size_t focused_idx,
                       const Individual& focused_individual,
                       const neuralnet::Network& focused_net,
                       const std::vector<RayEndpoint>& focused_rays,
                       const RenderState& state) {
    SDL_SetRenderDrawColor(renderer_, 15, 15, 25, 255);
    SDL_RenderClear(renderer_);

    render_game_panel(sessions, focused_idx, focused_rays, state);
    render_net_panel(focused_individual, focused_net, state);

    // Divider line
    SDL_SetRenderDrawColor(renderer_, 60, 60, 60, 255);
    SDL_RenderDrawLine(renderer_, game_w_, 0, game_w_, screen_h_);

    // Window title HUD
    auto title = "NeuroFlyer | Gen " + std::to_string(state.generation)
               + " | Alive: " + std::to_string(state.alive_count) + "/" + std::to_string(state.total_count)
               + " | Best: " + std::to_string(static_cast<int>(state.best_score));
    SDL_SetWindowTitle(window_, title.c_str());

    SDL_RenderPresent(renderer_);
}

void Renderer::render_game_panel(const std::vector<GameSession>& sessions,
                                  std::size_t focused_idx,
                                  const std::vector<RayEndpoint>& focused_rays,
                                  const RenderState& state) {
    // Clip to game panel
    SDL_Rect clip = {0, 0, game_w_, screen_h_};
    SDL_RenderSetClipRect(renderer_, &clip);

    float scroll = focused_idx < sessions.size() ? sessions[focused_idx].scroll_offset() : 0.0f;

    // Render towers (from focused session's perspective)
    if (focused_idx < sessions.size()) {
        for (const auto& tower : sessions[focused_idx].towers()) {
            if (!tower.alive) continue;
            float sy = tower.y - scroll + static_cast<float>(screen_h_);
            if (sy < -50.0f || sy > static_cast<float>(screen_h_) + 50.0f) continue;

            render_node(tower.x, sy, tower.radius, 0.7f, 120, 80, 80);
        }
    }

    // Render triangles
    for (std::size_t i = 0; i < sessions.size(); ++i) {
        const auto& sess = sessions[i];
        if (!sess.alive()) continue;

        const auto& tri = sess.triangle();
        bool is_focused = (i == focused_idx);

        if (state.view != ViewMode::Swarm && !is_focused) continue;

        uint8_t alpha = is_focused ? 255 : 60;
        SDL_SetRenderDrawColor(renderer_, 0, 255, 136, alpha);

        // Draw triangle as 3 lines
        int tx = static_cast<int>(tri.x);
        int ty = static_cast<int>(tri.y);
        int sz = static_cast<int>(Triangle::SIZE);
        SDL_RenderDrawLine(renderer_, tx, ty - sz, tx - sz, ty + sz);
        SDL_RenderDrawLine(renderer_, tx - sz, ty + sz, tx + sz, ty + sz);
        SDL_RenderDrawLine(renderer_, tx + sz, ty + sz, tx, ty - sz);
    }

    // Render raycasts for focused individual
    if (focused_idx < sessions.size() && sessions[focused_idx].alive()) {
        const auto& tri = sessions[focused_idx].triangle();
        for (const auto& ray : focused_rays) {
            // Color: green (far) to red (close)
            auto r = static_cast<uint8_t>((1.0f - ray.distance) * 255);
            auto g = static_cast<uint8_t>(ray.distance * 255);
            SDL_SetRenderDrawColor(renderer_, r, g, 0, 100);
            SDL_RenderDrawLine(renderer_,
                static_cast<int>(tri.x), static_cast<int>(tri.y),
                static_cast<int>(ray.x), static_cast<int>(ray.y));
        }
    }

    // Render bullets for focused session
    if (focused_idx < sessions.size()) {
        SDL_SetRenderDrawColor(renderer_, 255, 255, 0, 255);
        for (const auto& b : sessions[focused_idx].bullets()) {
            if (!b.alive) continue;
            SDL_Rect br = {static_cast<int>(b.x) - 2, static_cast<int>(b.y) - 6, 4, 12};
            SDL_RenderFillRect(renderer_, &br);
        }
    }

    SDL_RenderSetClipRect(renderer_, nullptr);
}

void Renderer::render_net_panel(const Individual& individual,
                                 const neuralnet::Network& net,
                                 [[maybe_unused]] const RenderState& state) {
    int panel_x = game_w_ + 10;
    int panel_w = net_w_ - 20;
    int panel_h = screen_h_ - 20;

    auto all_activations = net.get_all_activations();
    const auto& topo = individual.topology;

    // Compute layout: columns for input + each layer
    std::size_t num_columns = 1 + topo.layers.size();  // input + layers
    float col_spacing = static_cast<float>(panel_w) / static_cast<float>(num_columns);

    // Build node positions: [column][node_idx] -> (x, y)
    struct NodePos { float x, y; };
    std::vector<std::vector<NodePos>> columns;

    // Input column
    {
        std::vector<NodePos> col;
        auto n = topo.input_size;
        float spacing = static_cast<float>(panel_h) / static_cast<float>(n + 1);
        for (std::size_t i = 0; i < n; ++i) {
            col.push_back({
                static_cast<float>(panel_x) + col_spacing * 0.5f,
                10.0f + spacing * static_cast<float>(i + 1)
            });
        }
        columns.push_back(std::move(col));
    }

    // Hidden + output layers
    for (std::size_t l = 0; l < topo.layers.size(); ++l) {
        std::vector<NodePos> col;
        auto n = topo.layers[l].output_size;
        float spacing = static_cast<float>(panel_h) / static_cast<float>(n + 1);
        for (std::size_t i = 0; i < n; ++i) {
            col.push_back({
                static_cast<float>(panel_x) + col_spacing * (static_cast<float>(l) + 1.5f),
                10.0f + spacing * static_cast<float>(i + 1)
            });
        }
        columns.push_back(std::move(col));
    }

    // Draw connections (between adjacent columns)
    auto all_weights = net.get_all_weights();
    std::size_t weight_offset = 0;

    for (std::size_t l = 0; l < topo.layers.size(); ++l) {
        auto prev_size = (l == 0) ? topo.input_size : topo.layers[l - 1].output_size;
        auto curr_size = topo.layers[l].output_size;
        auto weight_count = prev_size * curr_size;

        for (std::size_t to = 0; to < curr_size; ++to) {
            for (std::size_t from = 0; from < prev_size; ++from) {
                float w = all_weights[weight_offset + to * prev_size + from];
                float abs_w = std::min(std::abs(w), 2.0f) / 2.0f;  // normalize

                if (abs_w < 0.05f) continue;  // skip near-zero

                uint8_t r = w < 0 ? static_cast<uint8_t>(abs_w * 200) : 0;
                uint8_t b = w > 0 ? static_cast<uint8_t>(abs_w * 200) : 0;
                uint8_t alpha = static_cast<uint8_t>(40 + abs_w * 150);

                SDL_SetRenderDrawColor(renderer_, r, 0, b, alpha);
                SDL_RenderDrawLine(renderer_,
                    static_cast<int>(columns[l][from].x),
                    static_cast<int>(columns[l][from].y),
                    static_cast<int>(columns[l + 1][to].x),
                    static_cast<int>(columns[l + 1][to].y));
            }
        }

        weight_offset += weight_count + curr_size;  // weights + biases
    }

    // Draw input nodes (use last forward pass's input — not directly available,
    // so we use activation brightness from context or default)
    for (std::size_t i = 0; i < columns[0].size(); ++i) {
        render_node(columns[0][i].x, columns[0][i].y, 4.0f, 0.5f, 68, 136, 255);
    }

    // Draw hidden + output layer nodes with activations
    for (std::size_t l = 0; l < topo.layers.size(); ++l) {
        bool is_output = (l == topo.layers.size() - 1);
        for (std::size_t i = 0; i < columns[l + 1].size(); ++i) {
            float act = (l < all_activations.size() && i < all_activations[l].size())
                            ? (all_activations[l][i] + 1.0f) / 2.0f  // tanh: -1..1 -> 0..1
                            : 0.5f;

            if (is_output) {
                render_node(columns[l + 1][i].x, columns[l + 1][i].y, 6.0f, act, 0, 255, 136);

                // Output activation bar
                int bar_x = static_cast<int>(columns[l + 1][i].x) + 10;
                int bar_y = static_cast<int>(columns[l + 1][i].y) - 3;
                int bar_w = static_cast<int>(act * 40.0f);
                SDL_SetRenderDrawColor(renderer_, 0, 255, 136, 200);
                SDL_Rect bar = {bar_x, bar_y, bar_w, 6};
                SDL_RenderFillRect(renderer_, &bar);
            } else {
                render_node(columns[l + 1][i].x, columns[l + 1][i].y, 4.0f, act, 255, 136, 68);
            }
        }
    }
}

} // namespace neuroflyer
```

- [ ] **Step 3: Build to verify compilation**

```bash
cmake --build build
```

- [ ] **Step 4: Commit**

```bash
git add neuroflyer/
git commit -m "feat(neuroflyer): add Renderer with game panel and neural net visualization"
```

---

## Task 5: Main Loop — Event Loop, Generation Runner, View Switching

**Files:**
- Modify: `neuroflyer/src/main.cpp`

- [ ] **Step 1: Implement main.cpp**

```cpp
#include <neuroflyer/evolution.h>
#include <neuroflyer/game.h>
#include <neuroflyer/ray.h>
#include <neuroflyer/renderer.h>

#include <SDL.h>

#include <algorithm>
#include <iostream>
#include <random>

int main() {
    constexpr int SCREEN_W = 1280;
    constexpr int SCREEN_H = 800;
    constexpr int NUM_RAYS = 12;
    constexpr float RAY_RANGE = 300.0f;

    if (SDL_Init(SDL_INIT_VIDEO) < 0) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }

    auto* window = SDL_CreateWindow("NeuroFlyer", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                     SCREEN_W, SCREEN_H, SDL_WINDOW_SHOWN);
    auto* sdl_renderer = SDL_CreateRenderer(window, -1,
        SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);

    neuroflyer::Renderer renderer(sdl_renderer, window, SCREEN_W, SCREEN_H);

    std::random_device rd;
    std::mt19937 rng(rd());

    // Game panel is 60% of screen width
    float game_w = SCREEN_W * 0.6f;
    float game_h = static_cast<float>(SCREEN_H);

    neuroflyer::EvolutionConfig evo_config;
    evo_config.population_size = 100;

    auto population = neuroflyer::create_population(15, {12, 12}, 5, evo_config, rng);

    std::size_t generation = 0;
    auto view = neuroflyer::ViewMode::Swarm;

    bool running = true;
    int ticks_per_frame = 1;

    while (running) {
        ++generation;
        uint32_t level_seed = static_cast<uint32_t>(rng());

        // Create game sessions for each individual
        std::vector<neuroflyer::GameSession> sessions;
        sessions.reserve(population.size());
        for (std::size_t i = 0; i < population.size(); ++i) {
            sessions.emplace_back(level_seed, game_w, game_h);
        }

        // Build networks
        std::vector<neuralnet::Network> networks;
        networks.reserve(population.size());
        for (auto& ind : population) {
            networks.push_back(ind.build_network());
        }

        bool gen_running = true;
        bool paused = false;

        while (gen_running && running) {
            // Events
            SDL_Event event;
            while (SDL_PollEvent(&event)) {
                if (event.type == SDL_QUIT) {
                    running = false;
                } else if (event.type == SDL_KEYDOWN) {
                    switch (event.key.keysym.sym) {
                    case SDLK_ESCAPE: running = false; break;
                    case SDLK_SPACE: paused = !paused; break;
                    case SDLK_TAB:
                        if (view == neuroflyer::ViewMode::Swarm) view = neuroflyer::ViewMode::Best;
                        else if (view == neuroflyer::ViewMode::Best) view = neuroflyer::ViewMode::Worst;
                        else view = neuroflyer::ViewMode::Swarm;
                        break;
                    case SDLK_1: ticks_per_frame = 1; break;
                    case SDLK_2: ticks_per_frame = 5; break;
                    case SDLK_3: ticks_per_frame = 20; break;
                    case SDLK_4: ticks_per_frame = 100; break;
                    default: break;
                    }
                }
            }

            if (paused) {
                // Still render when paused
                // (render code below)
            }

            if (!paused) {
                for (int tick = 0; tick < ticks_per_frame; ++tick) {
                    std::size_t alive_count = 0;

                    for (std::size_t i = 0; i < sessions.size(); ++i) {
                        auto& sess = sessions[i];
                        if (!sess.alive()) continue;
                        ++alive_count;

                        // Cast rays
                        // Towers need to be in screen coords for raycasting
                        std::vector<neuroflyer::Tower> screen_towers;
                        for (const auto& t : sess.towers()) {
                            if (!t.alive) continue;
                            float sy = t.y - sess.scroll_offset() + game_h;
                            screen_towers.push_back({.x = t.x, .y = sy, .radius = t.radius, .alive = true});
                        }

                        auto rays = neuroflyer::cast_rays(sess.triangle(), screen_towers, RAY_RANGE, NUM_RAYS);

                        // Build neural net input
                        std::vector<float> input;
                        input.insert(input.end(), rays.begin(), rays.end());
                        input.push_back(sess.triangle().x / game_w);   // normalized x
                        input.push_back(sess.triangle().y / game_h);   // normalized y
                        input.push_back(neuroflyer::SCROLL_SPEED / 10.0f);  // normalized speed

                        // Forward pass
                        auto output = networks[i].forward(input);

                        // Decode actions (positive = pressed)
                        sess.set_actions(
                            output[0] > 0.0f,   // up
                            output[1] > 0.0f,   // down
                            output[2] > 0.0f,   // left
                            output[3] > 0.0f,   // right
                            output[4] > 0.0f    // shoot
                        );

                        sess.tick();
                    }

                    if (alive_count == 0) {
                        gen_running = false;
                        break;
                    }
                }
            }

            // Find focused individual
            std::size_t focused_idx = 0;
            float best_score = -1.0f;
            float worst_score = 1e9f;
            std::size_t worst_idx = 0;
            std::size_t alive_count = 0;

            for (std::size_t i = 0; i < sessions.size(); ++i) {
                if (sessions[i].alive()) {
                    ++alive_count;
                    if (sessions[i].score() > best_score) {
                        best_score = sessions[i].score();
                        focused_idx = i;
                    }
                    if (sessions[i].score() < worst_score) {
                        worst_score = sessions[i].score();
                        worst_idx = i;
                    }
                }
            }

            if (view == neuroflyer::ViewMode::Worst && alive_count > 0) {
                focused_idx = worst_idx;
            }
            // Best and Swarm both focus on the best

            // Cast rays for focused individual (for visualization)
            std::vector<neuroflyer::RayEndpoint> focused_rays;
            if (focused_idx < sessions.size() && sessions[focused_idx].alive()) {
                std::vector<neuroflyer::Tower> screen_towers;
                for (const auto& t : sessions[focused_idx].towers()) {
                    if (!t.alive) continue;
                    float sy = t.y - sessions[focused_idx].scroll_offset() + game_h;
                    screen_towers.push_back({.x = t.x, .y = sy, .radius = t.radius, .alive = true});
                }
                focused_rays = neuroflyer::cast_rays_with_endpoints(
                    sessions[focused_idx].triangle(), screen_towers, RAY_RANGE, NUM_RAYS);
            }

            // Render
            neuroflyer::RenderState render_state{
                .view = view,
                .generation = generation,
                .alive_count = alive_count,
                .total_count = population.size(),
                .best_score = best_score,
            };

            renderer.render(sessions, focused_idx,
                           population[focused_idx], networks[focused_idx],
                           focused_rays, render_state);
        }

        // Generation complete — assign fitness and evolve
        for (std::size_t i = 0; i < sessions.size(); ++i) {
            population[i].fitness = sessions[i].score();
        }

        float avg = 0.0f;
        float best = 0.0f;
        for (auto& ind : population) {
            avg += ind.fitness;
            best = std::max(best, ind.fitness);
        }
        avg /= static_cast<float>(population.size());

        std::cout << "[Gen " << generation << "] Best: " << static_cast<int>(best)
                  << " Avg: " << static_cast<int>(avg) << "\n";

        population = neuroflyer::evolve_population(population, evo_config, rng);
    }

    SDL_DestroyRenderer(sdl_renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
```

- [ ] **Step 2: Build and run**

```bash
cmake --build build && ./build/neuroflyer/neuroflyer
```

Expected: SDL2 window opens. 100 triangles spawn at the bottom. Towers scroll down. Triangles start dying as they hit towers. Neural net panel on the right shows the focused individual's brain activations. Tab cycles views. Space pauses. 1-4 changes speed. Generation stats print to console.

- [ ] **Step 3: Commit**

```bash
git add neuroflyer/
git commit -m "feat(neuroflyer): add main loop with generation runner, view switching, and neural net viz"
```

---

## Task 6: Dev Log

**Files:**
- Create: `docs/devlog/2026-03-20-neuroflyer.md`

- [ ] **Step 1: Write dev log**

```markdown
# 2026-03-20 — NeuroFlyer

## What happened
Built a standalone neural net playground: a vertical-scrolling arcade game
where 100 neural nets learn to dodge and destroy towers via neuroevolution.

Key features:
- Vertical scroller with destructible tower obstacles
- 12-ray vision system (first-hit occlusion, like real vision)
- 100 neural nets play simultaneously each generation (swarm view)
- Real-time neural net visualization panel showing activations and weights
- Topology evolution: nets can grow/shrink layers and nodes over time
- Tab cycles views: SWARM / BEST / WORST

## Architecture
Reuses libs/neuralnet and libs/evolve from the ecosim project. NeuroFlyer
adds its own game logic, raycast system, topology-aware evolution wrapper,
and SDL2 renderer. No dependency on the ecosim engine or viewer.

## What I learned
[Fill in after running — how quickly nets learn, what strategies emerge,
whether topology evolution helps, what the visualization reveals]
```

- [ ] **Step 2: Commit**

```bash
git add docs/
git commit -m "docs: add NeuroFlyer dev log"
```
