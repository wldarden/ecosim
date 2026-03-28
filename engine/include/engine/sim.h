#pragma once

#include <engine/creature.h>
#include <engine/sim_config.h>
#include <engine/spatial_index.h>
#include <engine/world.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace engine {

struct SimStats {
    uint64_t tick = 0;
    std::size_t rabbit_count = 0;
    std::size_t wolf_count = 0;
    std::size_t births = 0;   // populated per-tick
    std::size_t deaths = 0;   // populated per-tick
    float avg_energy = 0.0f;
};

class Simulation {
public:
    Simulation(const SimConfig& config, std::mt19937& rng);

    /// Advance the simulation by one tick.
    void step(std::mt19937& rng);

    [[nodiscard]] const World& world() const noexcept { return world_; }
    [[nodiscard]] std::size_t creature_count() const noexcept { return creatures_.size(); }
    [[nodiscard]] uint64_t tick_count() const noexcept { return tick_; }
    [[nodiscard]] SimStats stats() const;
    [[nodiscard]] const std::vector<Creature>& creatures() const noexcept { return creatures_; }

    /// Save top N genomes per species to a binary file.
    void save_genomes(const std::string& path, std::size_t top_n = 50) const;

    /// Load genomes from file and use them to seed the initial population.
    /// Returns true if loaded successfully.
    bool load_genomes(const std::string& path, std::mt19937& rng);

private:
    void spawn_creature(Species species, std::mt19937& rng);
    void spawn_creature_with_genome(Species species, const std::vector<float>& genome_data,
                                     std::mt19937& rng);
    void sense_and_think();
    void act(std::mt19937& rng);
    void update();
    void cull();
    void reproduce(std::mt19937& rng);

    [[nodiscard]] const SpeciesConfig& species_config(Species s) const;
    [[nodiscard]] std::size_t max_count(Species s) const;
    [[nodiscard]] std::size_t count_species(Species s) const;
    [[nodiscard]] std::size_t creature_input_size(Species s) const;
    [[nodiscard]] std::size_t creature_output_size(Species s) const;
    [[nodiscard]] neuralnet::NetworkTopology make_topology(Species s) const;

    SimConfig config_;
    World world_;
    std::vector<Creature> creatures_;
    SpatialIndex spatial_;
    uint64_t tick_ = 0;
    std::size_t next_id_ = 0;
    std::size_t births_this_tick_ = 0;
    std::size_t deaths_this_tick_ = 0;
};

} // namespace engine
