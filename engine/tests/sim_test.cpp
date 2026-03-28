#include <engine/sim.h>

#include <gtest/gtest.h>

namespace eng = engine;

TEST(SimTest, InitializesWithCorrectPopulation) {
    eng::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 20;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass}, .range = 5};

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    EXPECT_EQ(sim.creature_count(), 20);
    EXPECT_EQ(sim.world().width(), 32);
}

TEST(SimTest, TickAdvancesState) {
    eng::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 10;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass}, .range = 5};
    config.rabbit.energy_per_tick = -1.0f;

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    auto tick_before = sim.tick_count();
    sim.step(rng);
    EXPECT_EQ(sim.tick_count(), tick_before + 1);
}

TEST(SimTest, CreaturesDieWithoutFood) {
    eng::SimConfig config;
    config.world_width = 4;
    config.world_height = 4;
    config.initial_rabbit_count = 5;
    config.grass_regrow_rate = 0.0f;  // no regrowth
    config.rabbit.hidden_layers = {4};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass}, .range = 2};
    config.rabbit.initial_energy = 10.0f;
    config.rabbit.energy_per_tick = -2.0f;

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    // Run enough ticks that energy should drain
    for (int i = 0; i < 20; ++i) {
        sim.step(rng);
    }

    // Some or all creatures should have died
    EXPECT_LT(sim.creature_count(), 5);
}

TEST(SimTest, GetStats) {
    eng::SimConfig config;
    config.world_width = 16;
    config.world_height = 16;
    config.initial_rabbit_count = 10;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass}, .range = 3};

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    auto stats = sim.stats();
    EXPECT_EQ(stats.rabbit_count, 10);
    EXPECT_EQ(stats.wolf_count, 0);
    EXPECT_EQ(stats.tick, 0);
}

TEST(SimTest, InitializesWithWolves) {
    eng::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 10;
    config.initial_wolf_count = 5;
    config.grass_regrow_rate = 0.01f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass, eng::SmellChannel::Wolf}, .range = 5};
    config.wolf.hidden_layers = {8};
    config.wolf.activation = neuralnet::Activation::Tanh;
    config.wolf.smell = {.channels = {eng::SmellChannel::Rabbit}, .range = 8};

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    auto stats = sim.stats();
    EXPECT_EQ(stats.rabbit_count, 10);
    EXPECT_EQ(stats.wolf_count, 5);
    EXPECT_EQ(sim.creature_count(), 15);
}

TEST(SimTest, MixedSpeciesSimRuns) {
    eng::SimConfig config;
    config.world_width = 32;
    config.world_height = 32;
    config.initial_rabbit_count = 30;
    config.initial_wolf_count = 5;
    config.grass_regrow_rate = 0.02f;
    config.rabbit.hidden_layers = {8};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {.channels = {eng::SmellChannel::Grass, eng::SmellChannel::Wolf}, .range = 5};
    config.rabbit.initial_energy = 100.0f;
    config.rabbit.energy_per_tick = -0.5f;
    config.rabbit.energy_from_food = 30.0f;
    config.rabbit.reproduce_energy_threshold = 120.0f;
    config.rabbit.reproduce_energy_cost = 60.0f;
    config.wolf.hidden_layers = {8};
    config.wolf.activation = neuralnet::Activation::Tanh;
    config.wolf.smell = {.channels = {eng::SmellChannel::Rabbit}, .range = 8};
    config.wolf.initial_energy = 100.0f;
    config.wolf.energy_per_tick = -1.0f;
    config.wolf.energy_from_food = 80.0f;
    config.wolf.reproduce_energy_threshold = 150.0f;
    config.wolf.reproduce_energy_cost = 80.0f;

    std::mt19937 rng(42);
    eng::Simulation sim(config, rng);

    for (int i = 0; i < 200; ++i) {
        sim.step(rng);
    }

    auto s = sim.stats();
    EXPECT_EQ(s.tick, 200);
    EXPECT_GE(s.rabbit_count, 0);
    EXPECT_GE(s.wolf_count, 0);
}
