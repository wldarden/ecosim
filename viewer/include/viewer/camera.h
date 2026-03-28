#pragma once

#include <utility>

namespace viewer {

class Camera {
public:
    Camera(float world_width, float world_height, int screen_width, int screen_height);

    struct FRect { float x, y, w, h; };

    [[nodiscard]] FRect world_to_screen(float wx, float wy, float w, float h) const;
    [[nodiscard]] std::pair<float, float> screen_to_world(int sx, int sy) const;

    void pan(float dx, float dy);
    void zoom(float factor, int screen_x, int screen_y);
    void set_screen_size(int w, int h);

    [[nodiscard]] float cell_size() const noexcept { return zoom_; }
    [[nodiscard]] float offset_x() const noexcept { return offset_x_; }
    [[nodiscard]] float offset_y() const noexcept { return offset_y_; }

private:
    float offset_x_ = 0.0f;
    float offset_y_ = 0.0f;
    float zoom_ = 4.0f;
};

} // namespace viewer
