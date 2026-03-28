add_library(viewer STATIC
    src/window.cpp
    src/camera.cpp
    src/renderer.cpp
)
target_include_directories(viewer PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(viewer
    PUBLIC engine
    PRIVATE SDL2::SDL2 project_warnings
)
