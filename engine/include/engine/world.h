#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace engine {

enum class Terrain : uint8_t { Grass, Dirt };

struct Cell {
    Terrain terrain = Terrain::Grass;
    float grass = 1.0f;  // 0.0 = depleted, 1.0 = fully grown (only meaningful for Grass terrain)
};

class World {
public:
    World(std::size_t width, std::size_t height);

    /// Set up crossbar window pattern: 4 grass quadrants separated by dirt crossbar + frame.
    void init_crossbar(std::size_t frame_width, std::size_t bar_width);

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
