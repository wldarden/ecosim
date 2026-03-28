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
