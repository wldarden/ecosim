#include <viewer/renderer.h>

#include <SDL.h>

#include <string>

namespace viewer {

Renderer::Renderer(Window& window) : window_(window) {}

void Renderer::render(const engine::Simulation& sim, const Camera& camera) {
    window_.clear(30, 30, 30);
    render_grass(sim.world(), camera);
    render_creatures(sim.creatures(), camera);
    render_hud(sim.stats());
    window_.present();
}

void Renderer::render_grass(const engine::World& world, const Camera& camera) {
    auto* r = window_.renderer();

    for (std::size_t y = 0; y < world.height(); ++y) {
        for (std::size_t x = 0; x < world.width(); ++x) {
            auto rect = camera.world_to_screen(
                static_cast<float>(x), static_cast<float>(y), 1.0f, 1.0f);

            // Skip off-screen cells
            if (rect.x + rect.w < 0 || rect.x > static_cast<float>(window_.width()) ||
                rect.y + rect.h < 0 || rect.y > static_cast<float>(window_.height())) {
                continue;
            }

            const auto& cell = world.cell(x, y);

            uint8_t red, g, b;
            if (cell.terrain == engine::Terrain::Dirt) {
                // Brown dirt
                red = 90; g = 70; b = 45;
            } else {
                // Green grass, darker when full, brown when depleted
                g = static_cast<uint8_t>(40 + cell.grass * 80);
                red = static_cast<uint8_t>(60 - cell.grass * 40);
                b = 20;
            }

            SDL_SetRenderDrawColor(r, red, g, b, 255);
            SDL_FRect sdl_rect = {rect.x, rect.y, rect.w, rect.h};
            SDL_RenderFillRectF(r, &sdl_rect);
        }
    }
}

void Renderer::render_creatures(const std::vector<engine::Creature>& creatures,
                                 const Camera& camera) {
    auto* r = window_.renderer();

    for (const auto& c : creatures) {
        auto rect = camera.world_to_screen(
            static_cast<float>(c.x) + 0.15f,
            static_cast<float>(c.y) + 0.15f,
            0.7f, 0.7f);

        if (rect.x + rect.w < 0 || rect.x > static_cast<float>(window_.width()) ||
            rect.y + rect.h < 0 || rect.y > static_cast<float>(window_.height())) {
            continue;
        }

        if (c.species == engine::Species::Rabbit) {
            SDL_SetRenderDrawColor(r, 200, 230, 200, 255);
        } else {
            SDL_SetRenderDrawColor(r, 200, 60, 60, 255);
        }

        SDL_FRect sdl_rect = {rect.x, rect.y, rect.w, rect.h};
        SDL_RenderFillRectF(r, &sdl_rect);
    }
}

void Renderer::render_hud(const engine::SimStats& stats) {
    auto title = "EcoSim | Tick: " + std::to_string(stats.tick)
               + " | R:" + std::to_string(stats.rabbit_count)
               + " W:" + std::to_string(stats.wolf_count);
    SDL_SetWindowTitle(SDL_RenderGetWindow(window_.renderer()), title.c_str());
}

} // namespace viewer
