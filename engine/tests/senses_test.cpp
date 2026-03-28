#include <engine/creature.h>
#include <engine/senses.h>
#include <engine/spatial_index.h>
#include <engine/world.h>

#include <gtest/gtest.h>

namespace eng = engine;

TEST(SmellSenseTest, DetectsFoodInCorrectDirection) {
    eng::World world(20, 20);
    // Grass is already at 1.0 everywhere

    // Creature at (10, 10), range 5
    eng::SmellConfig smell_config{
        .channels = {eng::SmellChannel::Grass},
        .range = 5,
    };

    // Eat all grass except to the east
    for (int dy = -5; dy <= 5; ++dy) {
        for (int dx = -5; dx <= 5; ++dx) {
            if (dx <= 0 || dy != 0) {  // eat everything except east (dx>0, dy==0)
                auto [wx, wy] = world.wrap(10 + dx, 10 + dy);
                world.eat_grass(wx, wy, 1.0f);
            }
        }
    }

    std::vector<eng::Creature> no_creatures;
    eng::SpatialIndex spatial(20, 20);
    spatial.rebuild(no_creatures);
    auto inputs = eng::compute_smell(world, spatial, 0, 10, 10, smell_config);

    // East direction (index 2 of 8: N=0, NE=1, E=2, SE=3, S=4, SW=5, W=6, NW=7)
    // Should have the strongest food signal
    float east_signal = inputs[2];  // channel 0 (grass), direction 2 (east)
    EXPECT_GT(east_signal, 0.0f);

    // West should be zero (no grass)
    float west_signal = inputs[6];  // channel 0, direction 6 (west)
    EXPECT_FLOAT_EQ(west_signal, 0.0f);
}

TEST(SmellSenseTest, OutputSizeMatchesConfig) {
    eng::World world(10, 10);
    eng::SmellConfig config{
        .channels = {eng::SmellChannel::Grass},
        .range = 3,
    };

    std::vector<eng::Creature> no_creatures;
    eng::SpatialIndex spatial(10, 10);
    spatial.rebuild(no_creatures);
    auto inputs = eng::compute_smell(world, spatial, 0, 5, 5, config);
    // 8 directions * 1 channel = 8
    EXPECT_EQ(inputs.size(), 8);
}

TEST(SmellSenseTest, DetectsCreatureInDirection) {
    eng::World world(20, 20);

    std::vector<eng::Creature> creatures;
    eng::Creature rabbit;
    rabbit.id = 0;
    rabbit.species = eng::Species::Rabbit;
    rabbit.x = 15;
    rabbit.y = 10;
    rabbit.state.energy = 50.0f;
    creatures.push_back(std::move(rabbit));

    eng::SmellConfig config{
        .channels = {eng::SmellChannel::Rabbit},
        .range = 10,
    };

    eng::SpatialIndex spatial(20, 20);
    spatial.rebuild(creatures);
    auto inputs = eng::compute_smell(world, spatial, 99, 10, 10, config);

    EXPECT_GT(inputs[2], 0.0f);  // East
    EXPECT_FLOAT_EQ(inputs[6], 0.0f);  // West
}

TEST(SmellSenseTest, DoesNotDetectSelf) {
    eng::World world(10, 10);

    std::vector<eng::Creature> creatures;
    eng::Creature self;
    self.id = 42;
    self.species = eng::Species::Rabbit;
    self.x = 5;
    self.y = 5;
    self.state.energy = 50.0f;
    creatures.push_back(std::move(self));

    eng::SmellConfig config{
        .channels = {eng::SmellChannel::Rabbit},
        .range = 5,
    };

    eng::SpatialIndex spatial(10, 10);
    spatial.rebuild(creatures);
    auto inputs = eng::compute_smell(world, spatial, 42, 5, 5, config);

    for (float v : inputs) {
        EXPECT_FLOAT_EQ(v, 0.0f);
    }
}

TEST(SmellSenseTest, MultiChannelGrassAndWolf) {
    eng::World world(20, 20);

    std::vector<eng::Creature> creatures;
    eng::Creature wolf;
    wolf.id = 1;
    wolf.species = eng::Species::Wolf;
    wolf.x = 10;
    wolf.y = 8;  // north of (10, 10)
    wolf.state.energy = 50.0f;
    creatures.push_back(std::move(wolf));

    eng::SmellConfig config{
        .channels = {eng::SmellChannel::Grass, eng::SmellChannel::Wolf},
        .range = 5,
    };

    eng::SpatialIndex spatial(20, 20);
    spatial.rebuild(creatures);
    auto inputs = eng::compute_smell(world, spatial, 99, 10, 10, config);

    EXPECT_EQ(inputs.size(), 16);  // 8 * 2 channels
    EXPECT_GT(inputs[0], 0.0f);    // Grass in N
    EXPECT_GT(inputs[8], 0.0f);    // Wolf in N
    EXPECT_FLOAT_EQ(inputs[10], 0.0f);  // No wolf in E
}

TEST(InternalSenseTest, NormalizesValues) {
    eng::CreatureState state{
        .energy = 50.0f,
        .max_energy = 200.0f,
        .health = 80.0f,
        .max_health = 100.0f,
        .age = 500,
        .max_age = 1000,
    };

    auto inputs = eng::compute_internal_sense(state);
    ASSERT_EQ(inputs.size(), 3);
    EXPECT_FLOAT_EQ(inputs[0], 0.25f);   // energy: 50/200
    EXPECT_FLOAT_EQ(inputs[1], 0.80f);   // health: 80/100
    EXPECT_FLOAT_EQ(inputs[2], 0.50f);   // age: 500/1000
}
