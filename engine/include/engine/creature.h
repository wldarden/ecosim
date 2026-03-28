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
    int move_dx = 0;       // direction to move (unit vector component)
    int move_dy = 0;
    float move_speed = 0.0f;  // 0.0–1.0, accumulates into move_accumulator
    bool wants_to_eat = false;
    bool wants_to_reproduce = false;
    bool wants_to_attack = false;  // wolves only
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
    float move_accumulator = 0.0f;  // fractional movement: moves a cell when >= 1.0
    uint64_t repro_queue_tick = 0;  // tick when first eligible to reproduce (0 = not queued)

    [[nodiscard]] bool is_alive() const noexcept {
        return state.energy > 0.0f && state.health > 0.0f && state.age < state.max_age;
    }
};

} // namespace engine
