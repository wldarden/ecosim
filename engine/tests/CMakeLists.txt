add_executable(engine_tests)
target_sources(engine_tests PRIVATE world_test.cpp senses_test.cpp spatial_index_test.cpp sim_test.cpp)
target_link_libraries(engine_tests PRIVATE engine GTest::gtest_main project_warnings)
gtest_discover_tests(engine_tests)
