#include <viewer/camera.h>

#include <algorithm>

namespace viewer {

Camera::Camera(float world_width, float world_height, int screen_width, int screen_height) {
    float zoom_x = static_cast<float>(screen_width) / world_width;
    float zoom_y = static_cast<float>(screen_height) / world_height;
    zoom_ = std::min(zoom_x, zoom_y);
}

Camera::FRect Camera::world_to_screen(float wx, float wy, float w, float h) const {
    return {
        (wx - offset_x_) * zoom_,
        (wy - offset_y_) * zoom_,
        w * zoom_,
        h * zoom_,
    };
}

std::pair<float, float> Camera::screen_to_world(int sx, int sy) const {
    return {
        static_cast<float>(sx) / zoom_ + offset_x_,
        static_cast<float>(sy) / zoom_ + offset_y_,
    };
}

void Camera::pan(float dx, float dy) {
    offset_x_ += dx;
    offset_y_ += dy;
}

void Camera::zoom(float factor, int screen_x, int screen_y) {
    auto [world_x, world_y] = screen_to_world(screen_x, screen_y);

    zoom_ *= factor;
    zoom_ = std::clamp(zoom_, 1.0f, 64.0f);

    offset_x_ = world_x - static_cast<float>(screen_x) / zoom_;
    offset_y_ = world_y - static_cast<float>(screen_y) / zoom_;
}

void Camera::set_screen_size([[maybe_unused]] int w, [[maybe_unused]] int h) {
    // Stored for future use (e.g. viewport clamping).
}

} // namespace viewer
