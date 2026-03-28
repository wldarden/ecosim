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
    float energy_per_tick = -2.8f;
    float energy_from_food = 10.0f;
    float move_energy_multiplier = 3.0f;  // extra drain = speed^2 * multiplier
    float reproduce_energy_threshold = 195.0f;
    float reproduce_energy_cost = 120.0f;
};

struct SimConfig {
    std::size_t world_width = 256;
    std::size_t world_height = 256;
    float grass_regrow_rate = 0.01f;
    bool crossbar_terrain = true;
    std::size_t crossbar_frame_width = 8;
    std::size_t crossbar_bar_width = 6;

    std::size_t initial_rabbit_count = 200;
    std::size_t initial_wolf_count = 0;
    std::size_t max_rabbit_count = 250;
    std::size_t max_wolf_count = 20;
    SpeciesConfig rabbit;
    SpeciesConfig wolf;

    // Evolution
    float mutation_rate = 0.1f;
    float mutation_strength = 0.3f;
};

} // namespace engine
