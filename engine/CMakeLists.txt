add_library(engine STATIC
    src/world.cpp
    src/senses.cpp
    src/spatial_index.cpp
    src/sim.cpp
)
target_include_directories(engine PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(engine
    PUBLIC neuralnet evolve
    PRIVATE project_warnings nlohmann_json::nlohmann_json
)

add_subdirectory(tests)
