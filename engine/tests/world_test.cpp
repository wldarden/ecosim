#include <engine/world.h>

#include <gtest/gtest.h>

namespace eng = engine;

TEST(WorldTest, ConstructWithDimensions) {
    eng::World world(64, 64);
    EXPECT_EQ(world.width(), 64);
    EXPECT_EQ(world.height(), 64);
}

TEST(WorldTest, AllCellsStartWithFullGrass) {
    eng::World world(4, 4);
    for (std::size_t y = 0; y < 4; ++y) {
        for (std::size_t x = 0; x < 4; ++x) {
            EXPECT_FLOAT_EQ(world.cell(x, y).grass, 1.0f);
        }
    }
}

TEST(WorldTest, EatGrassReducesLevel) {
    eng::World world(4, 4);
    float eaten = world.eat_grass(1, 1, 0.5f);
    EXPECT_FLOAT_EQ(eaten, 0.5f);
    EXPECT_FLOAT_EQ(world.cell(1, 1).grass, 0.5f);
}

TEST(WorldTest, EatGrassCannotExceedAvailable) {
    eng::World world(4, 4);
    world.eat_grass(0, 0, 0.8f);
    float eaten = world.eat_grass(0, 0, 0.5f);
    EXPECT_FLOAT_EQ(eaten, 0.2f);  // only 0.2 left
    EXPECT_NEAR(world.cell(0, 0).grass, 0.0f, 1e-6f);
}

TEST(WorldTest, GrassRegrows) {
    eng::World world(4, 4);
    world.eat_grass(2, 2, 1.0f);  // fully depleted
    EXPECT_FLOAT_EQ(world.cell(2, 2).grass, 0.0f);

    world.regrow_grass(0.1f);
    EXPECT_FLOAT_EQ(world.cell(2, 2).grass, 0.1f);
}

TEST(WorldTest, GrassDoesNotExceedMax) {
    eng::World world(4, 4);
    world.regrow_grass(0.5f);  // already at 1.0
    EXPECT_FLOAT_EQ(world.cell(0, 0).grass, 1.0f);
}

TEST(WorldTest, WrapCoordinates) {
    eng::World world(10, 10);
    // Negative wrapping
    auto [wx, wy] = world.wrap(-1, -1);
    EXPECT_EQ(wx, 9);
    EXPECT_EQ(wy, 9);

    // Over-boundary wrapping
    auto [wx2, wy2] = world.wrap(10, 10);
    EXPECT_EQ(wx2, 0);
    EXPECT_EQ(wy2, 0);
}
