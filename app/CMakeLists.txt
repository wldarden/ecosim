add_executable(ecosim main.cpp)
target_link_libraries(ecosim PRIVATE engine viewer project_warnings nlohmann_json::nlohmann_json SDL2::SDL2)
