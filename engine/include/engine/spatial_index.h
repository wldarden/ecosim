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
    std::vector<std::vector<const Creature*>> grid_;
};

} // namespace engine
