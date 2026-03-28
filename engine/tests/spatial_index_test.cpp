#include <engine/spatial_index.h>
#include <engine/creature.h>

#include <gtest/gtest.h>

namespace eng = engine;

TEST(SpatialIndexTest, BuildAndQuery) {
    std::vector<eng::Creature> creatures;

    eng::Creature a;
    a.id = 0; a.species = eng::Species::Rabbit; a.x = 5; a.y = 10;
    a.state.energy = 50.0f;
    creatures.push_back(std::move(a));

    eng::Creature b;
    b.id = 1; b.species = eng::Species::Wolf; b.x = 5; b.y = 10;
    b.state.energy = 50.0f;
    creatures.push_back(std::move(b));

    eng::Creature c;
    c.id = 2; c.species = eng::Species::Rabbit; c.x = 3; c.y = 7;
    c.state.energy = 50.0f;
    creatures.push_back(std::move(c));

    eng::SpatialIndex idx(20, 20);
    idx.rebuild(creatures);

    auto at_5_10 = idx.at(5, 10);
    EXPECT_EQ(at_5_10.size(), 2);

    auto at_3_7 = idx.at(3, 7);
    EXPECT_EQ(at_3_7.size(), 1);

    auto at_0_0 = idx.at(0, 0);
    EXPECT_TRUE(at_0_0.empty());
}

TEST(SpatialIndexTest, HasSpeciesAt) {
    std::vector<eng::Creature> creatures;

    eng::Creature r;
    r.id = 0; r.species = eng::Species::Rabbit; r.x = 2; r.y = 3;
    r.state.energy = 50.0f;
    creatures.push_back(std::move(r));

    eng::SpatialIndex idx(10, 10);
    idx.rebuild(creatures);

    EXPECT_TRUE(idx.has_species_at(eng::Species::Rabbit, 2, 3));
    EXPECT_FALSE(idx.has_species_at(eng::Species::Wolf, 2, 3));
    EXPECT_FALSE(idx.has_species_at(eng::Species::Rabbit, 0, 0));
}

TEST(SpatialIndexTest, HasSpeciesAtExcludingSelf) {
    std::vector<eng::Creature> creatures;

    eng::Creature r;
    r.id = 42; r.species = eng::Species::Rabbit; r.x = 5; r.y = 5;
    r.state.energy = 50.0f;
    creatures.push_back(std::move(r));

    eng::SpatialIndex idx(10, 10);
    idx.rebuild(creatures);

    EXPECT_FALSE(idx.has_species_at(eng::Species::Rabbit, 5, 5, 42));
    EXPECT_TRUE(idx.has_species_at(eng::Species::Rabbit, 5, 5));
}
