#pragma once

#include <engine/creature.h>
#include <engine/world.h>

#include <vector>

namespace engine {

class SpatialIndex;  // forward declare

enum class SmellChannel : uint8_t { Grass, Rabbit, Wolf };

struct SmellConfig {
    std::vector<SmellChannel> channels;
    int range = 10;
};

/// Compute smell inputs using spatial index for O(1) creature lookups.
[[nodiscard]] std::vector<float> compute_smell(
    const World& world,
    const SpatialIndex& spatial,
    std::size_t self_id,
    std::size_t cx, std::size_t cy,
    const SmellConfig& config);

[[nodiscard]] std::vector<float> compute_internal_sense(const CreatureState& state);

} // namespace engine
