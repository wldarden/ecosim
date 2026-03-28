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
