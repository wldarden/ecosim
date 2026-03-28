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
    if (c.terrain != Terrain::Grass) return 0.0f;
    float eaten = std::min(amount, c.grass);
    c.grass -= eaten;
    return eaten;
}

void World::init_crossbar(std::size_t frame_width, std::size_t bar_width) {
    auto half_bar = bar_width / 2;
    auto cx = width_ / 2;
    auto cy = height_ / 2;

    for (std::size_t y = 0; y < height_; ++y) {
        for (std::size_t x = 0; x < width_; ++x) {
            bool is_frame = x < frame_width || x >= width_ - frame_width ||
                            y < frame_width || y >= height_ - frame_width;
            bool is_hbar = y >= cy - half_bar && y < cy + half_bar;
            bool is_vbar = x >= cx - half_bar && x < cx + half_bar;

            if (is_frame || is_hbar || is_vbar) {
                cell(x, y).terrain = Terrain::Dirt;
                cell(x, y).grass = 0.0f;
            }
        }
    }
}

void World::regrow_grass(float rate) {
    for (auto& c : cells_) {
        if (c.terrain == Terrain::Grass) {
            c.grass = std::min(1.0f, c.grass + rate);
        }
    }
}

std::tuple<std::size_t, std::size_t> World::wrap(int x, int y) const {
    auto w = static_cast<int>(width_);
    auto h = static_cast<int>(height_);
    return {static_cast<std::size_t>(((x % w) + w) % w),
            static_cast<std::size_t>(((y % h) + h) % h)};
}

} // namespace engine
