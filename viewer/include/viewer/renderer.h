#pragma once

#include <viewer/camera.h>
#include <viewer/window.h>

#include <engine/sim.h>

namespace viewer {

class Renderer {
public:
    explicit Renderer(Window& window);

    void render(const engine::Simulation& sim, const Camera& camera);

private:
    void render_grass(const engine::World& world, const Camera& camera);
    void render_creatures(const std::vector<engine::Creature>& creatures, const Camera& camera);
    void render_hud(const engine::SimStats& stats);

    Window& window_;
};

} // namespace viewer
