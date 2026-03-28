#include <engine/sim.h>
#include <engine/senses.h>
#include <evolve/genome.h>
#include <neuralnet/network.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <fstream>

namespace engine {

namespace {

constexpr std::array<std::pair<int, int>, 8> DIRECTIONS = {{
    {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1},
}};

std::size_t count_weights(const neuralnet::NetworkTopology& topo) {
    std::size_t total = 0;
    std::size_t prev = topo.input_size;
    for (const auto& layer : topo.layers) {
        total += prev * layer.output_size + layer.output_size;
        prev = layer.output_size;
    }
    return total;
}

} // namespace

const SpeciesConfig& Simulation::species_config(Species s) const {
    return s == Species::Rabbit ? config_.rabbit : config_.wolf;
}

std::size_t Simulation::creature_input_size(Species s) const {
    const auto& sc = species_config(s);
    std::size_t size = 0;
    size += 8 * sc.smell.channels.size();  // smell
    size += 3;                              // internal sense
    return size;
}

std::size_t Simulation::creature_output_size([[maybe_unused]] Species s) const {
    // Rabbit: move_angle, move_intent, eat, reproduce = 4
    // Wolf:   move_angle, move_intent, attack, reproduce = 4
    return 4;
}

neuralnet::NetworkTopology Simulation::make_topology(Species s) const {
    const auto& sc = species_config(s);
    neuralnet::NetworkTopology topo;
    topo.input_size = creature_input_size(s);
    for (auto hidden_size : sc.hidden_layers) {
        topo.layers.push_back({.output_size = hidden_size, .activation = sc.activation});
    }
    topo.layers.push_back({
        .output_size = creature_output_size(s),
        .activation = neuralnet::Activation::Tanh,
    });
    return topo;
}

Simulation::Simulation(const SimConfig& config, std::mt19937& rng)
    : config_(config), world_(config.world_width, config.world_height),
      spatial_(config.world_width, config.world_height) {

    if (config.crossbar_terrain) {
        world_.init_crossbar(config.crossbar_frame_width, config.crossbar_bar_width);
    }

    creatures_.reserve(config.initial_rabbit_count + config.initial_wolf_count);
    for (std::size_t i = 0; i < config.initial_rabbit_count; ++i) {
        spawn_creature(Species::Rabbit, rng);
    }
    for (std::size_t i = 0; i < config.initial_wolf_count; ++i) {
        spawn_creature(Species::Wolf, rng);
    }
}

void Simulation::spawn_creature(Species species, std::mt19937& rng) {
    const auto& sc = species_config(species);
    auto topo = make_topology(species);
    auto genome_size = count_weights(topo);

    auto genome = evolve::Genome::random(genome_size, -1.0f, 1.0f, rng);

    std::uniform_int_distribution<std::size_t> x_dist(0, world_.width() - 1);
    std::uniform_int_distribution<std::size_t> y_dist(0, world_.height() - 1);

    Creature c;
    c.id = next_id_++;
    c.species = species;
    c.x = x_dist(rng);
    c.y = y_dist(rng);
    c.state.energy = sc.initial_energy;
    c.state.max_energy = sc.max_energy;
    c.genome_data = genome.genes();
    c.brain = std::make_unique<neuralnet::Network>(topo, c.genome_data);

    creatures_.push_back(std::move(c));
}

void Simulation::sense_and_think() {
    for (auto& creature : creatures_) {
        const auto& sc = species_config(creature.species);

        // Build input vector
        std::vector<float> input;
        auto smell = compute_smell(world_, spatial_, creature.id,
                                   creature.x, creature.y, sc.smell);
        input.insert(input.end(), smell.begin(), smell.end());

        auto internal = compute_internal_sense(creature.state);
        input.insert(input.end(), internal.begin(), internal.end());

        // Forward pass
        auto output = creature.brain->forward(input);

        // Decode outputs
        auto& action = creature.action;

        // move_angle: tanh output in [-1, 1] mapped to direction index 0-7
        float angle_normalized = (output[0] + 1.0f) / 2.0f;
        int dir_idx = static_cast<int>(angle_normalized * 7.99f);
        dir_idx = std::clamp(dir_idx, 0, 7);
        auto [dx, dy] = DIRECTIONS[static_cast<std::size_t>(dir_idx)];

        // move_intent: tanh output mapped to speed 0.0–1.0
        // Negative = stay still, positive = speed (0 to 1)
        float raw_speed = output[1];
        if (raw_speed <= 0.0f) {
            action.move_dx = 0;
            action.move_dy = 0;
            action.move_speed = 0.0f;
        } else {
            action.move_dx = dx;
            action.move_dy = dy;
            action.move_speed = std::clamp(raw_speed, 0.0f, 1.0f);
        }

        // Species-specific output decoding
        if (creature.species == Species::Rabbit) {
            action.wants_to_eat = output[2] > 0.0f;
            action.wants_to_attack = false;
        } else {
            action.wants_to_eat = false;
            action.wants_to_attack = output[2] > 0.0f;
        }

        action.wants_to_reproduce = output[3] > 0.0f;
    }
}

void Simulation::act([[maybe_unused]] std::mt19937& rng) {
    for (auto& creature : creatures_) {
        const auto& action = creature.action;
        const auto& sc = species_config(creature.species);

        // Fractional movement: speed accumulates, move a cell when >= 1.0
        if (action.move_speed > 0.0f) {
            creature.move_accumulator += action.move_speed;
            if (creature.move_accumulator >= 1.0f) {
                creature.move_accumulator -= 1.0f;
                auto [nx, ny] = world_.wrap(
                    static_cast<int>(creature.x) + action.move_dx,
                    static_cast<int>(creature.y) + action.move_dy);
                creature.x = nx;
                creature.y = ny;
            }
        } else {
            // Not moving — accumulator decays toward 0
            creature.move_accumulator = std::max(0.0f, creature.move_accumulator - 0.1f);
        }

        // Eat (rabbits eat grass)
        if (action.wants_to_eat && creature.species == Species::Rabbit) {
            float eaten = world_.eat_grass(creature.x, creature.y, 0.5f);
            creature.state.energy += eaten * sc.energy_from_food;
            creature.state.energy = std::min(creature.state.energy, creature.state.max_energy);
        }
    }

    // Wolf attacks -- separate pass so all movement resolves first
    for (auto& creature : creatures_) {
        if (creature.species != Species::Wolf || !creature.action.wants_to_attack) {
            continue;
        }

        // Find a living rabbit in the same cell
        for (auto& target : creatures_) {
            if (target.species == Species::Rabbit &&
                target.x == creature.x && target.y == creature.y &&
                target.is_alive()) {

                // Kill the rabbit
                target.state.energy = 0.0f;

                // Wolf gains energy
                const auto& sc = species_config(creature.species);
                creature.state.energy += sc.energy_from_food;
                creature.state.energy = std::min(creature.state.energy, creature.state.max_energy);

                break;  // one kill per tick per wolf
            }
        }
    }
}

void Simulation::update() {
    for (auto& creature : creatures_) {
        const auto& sc = species_config(creature.species);

        // Base energy drain
        float drain = sc.energy_per_tick;

        // Movement cost: exponential with speed (speed^2 * multiplier)
        float speed = creature.action.move_speed;
        if (speed > 0.0f) {
            drain -= speed * speed * sc.move_energy_multiplier;
        }

        creature.state.energy += drain;
        creature.state.age++;
    }
    world_.regrow_grass(config_.grass_regrow_rate);
}

void Simulation::cull() {
    auto before = creatures_.size();
    std::erase_if(creatures_, [](const Creature& c) { return !c.is_alive(); });
    deaths_this_tick_ = before - creatures_.size();
}

std::size_t Simulation::max_count(Species s) const {
    return s == Species::Rabbit ? config_.max_rabbit_count : config_.max_wolf_count;
}

std::size_t Simulation::count_species(Species s) const {
    std::size_t n = 0;
    for (const auto& c : creatures_) {
        if (c.species == s) ++n;
    }
    return n;
}

void Simulation::reproduce(std::mt19937& rng) {
    evolve::MutationConfig mut_config{
        .rate = config_.mutation_rate,
        .strength = config_.mutation_strength,
    };

    // Update reproduction queue: mark eligible creatures with the tick they became eligible
    for (auto& creature : creatures_) {
        const auto& sc = species_config(creature.species);
        bool eligible = creature.action.wants_to_reproduce &&
                        creature.state.energy >= sc.reproduce_energy_threshold;

        if (eligible && creature.repro_queue_tick == 0) {
            // Just became eligible — join queue
            creature.repro_queue_tick = tick_;
        } else if (!eligible) {
            // No longer eligible (energy dropped, or doesn't want to) — leave queue
            creature.repro_queue_tick = 0;
        }
        // If already in queue and still eligible, keep existing tick (first-come priority)
    }

    // Collect eligible creatures per species, sorted by queue tick (earliest first)
    std::vector<std::size_t> rabbit_queue;
    std::vector<std::size_t> wolf_queue;

    for (std::size_t i = 0; i < creatures_.size(); ++i) {
        if (creatures_[i].repro_queue_tick > 0) {
            if (creatures_[i].species == Species::Rabbit) {
                rabbit_queue.push_back(i);
            } else {
                wolf_queue.push_back(i);
            }
        }
    }

    auto sort_by_queue_tick = [this](std::vector<std::size_t>& queue) {
        std::sort(queue.begin(), queue.end(), [this](std::size_t a, std::size_t b) {
            return creatures_[a].repro_queue_tick < creatures_[b].repro_queue_tick;
        });
    };

    sort_by_queue_tick(rabbit_queue);
    sort_by_queue_tick(wolf_queue);

    // Determine available slots
    auto rabbit_count = count_species(Species::Rabbit);
    auto wolf_count = count_species(Species::Wolf);
    auto rabbit_slots = rabbit_count < max_count(Species::Rabbit)
                            ? max_count(Species::Rabbit) - rabbit_count : 0;
    auto wolf_slots = wolf_count < max_count(Species::Wolf)
                          ? max_count(Species::Wolf) - wolf_count : 0;

    std::vector<Creature> offspring;

    auto do_reproduce = [&](std::vector<std::size_t>& queue, std::size_t slots) {
        std::size_t births = 0;
        for (auto idx : queue) {
            if (births >= slots) break;

            auto& creature = creatures_[idx];
            const auto& sc = species_config(creature.species);

            creature.state.energy -= sc.reproduce_energy_cost;
            creature.repro_queue_tick = 0;  // reset — must re-earn eligibility

            auto topo = make_topology(creature.species);

            evolve::Genome child_genome(creature.genome_data);
            evolve::mutate(child_genome, mut_config, rng);

            Creature child;
            child.id = next_id_++;
            child.species = creature.species;
            child.x = creature.x;
            child.y = creature.y;
            child.state.energy = sc.initial_energy;
            child.state.max_energy = sc.max_energy;
            child.genome_data = child_genome.genes();
            child.brain = std::make_unique<neuralnet::Network>(topo, child.genome_data);

            offspring.push_back(std::move(child));
            ++births;
        }
    };

    do_reproduce(rabbit_queue, rabbit_slots);
    do_reproduce(wolf_queue, wolf_slots);

    births_this_tick_ = offspring.size();
    for (auto& o : offspring) {
        creatures_.push_back(std::move(o));
    }
}

void Simulation::step(std::mt19937& rng) {
    spatial_.rebuild(creatures_);
    sense_and_think();
    act(rng);
    update();
    cull();
    reproduce(rng);
    ++tick_;
}

SimStats Simulation::stats() const {
    SimStats s;
    s.tick = tick_;

    float total_energy = 0.0f;
    for (const auto& c : creatures_) {
        if (c.species == Species::Rabbit) s.rabbit_count++;
        else s.wolf_count++;
        total_energy += c.state.energy;
    }

    s.births = births_this_tick_;
    s.deaths = deaths_this_tick_;
    s.avg_energy = creatures_.empty() ? 0.0f : total_energy / static_cast<float>(creatures_.size());
    return s;
}

void Simulation::spawn_creature_with_genome(Species species,
                                              const std::vector<float>& genome_data,
                                              std::mt19937& rng) {
    const auto& sc = species_config(species);
    auto topo = make_topology(species);

    std::uniform_int_distribution<std::size_t> x_dist(0, world_.width() - 1);
    std::uniform_int_distribution<std::size_t> y_dist(0, world_.height() - 1);

    Creature c;
    c.id = next_id_++;
    c.species = species;
    c.x = x_dist(rng);
    c.y = y_dist(rng);
    c.state.energy = sc.initial_energy;
    c.state.max_energy = sc.max_energy;
    c.genome_data = genome_data;
    c.brain = std::make_unique<neuralnet::Network>(topo, c.genome_data);

    creatures_.push_back(std::move(c));
}

void Simulation::save_genomes(const std::string& path, std::size_t top_n) const {
    // Collect genomes by species, sorted by energy (proxy for fitness)
    std::vector<std::pair<Species, std::vector<float>>> rabbit_genomes;
    std::vector<std::pair<Species, std::vector<float>>> wolf_genomes;

    for (const auto& c : creatures_) {
        if (c.species == Species::Rabbit) {
            rabbit_genomes.emplace_back(c.species, c.genome_data);
        } else {
            wolf_genomes.emplace_back(c.species, c.genome_data);
        }
    }

    // Sort by... we don't have fitness easily, so just take the first top_n alive
    // (survivors are already the "fittest" by natural selection)

    std::ofstream out(path, std::ios::binary);
    if (!out) return;

    auto write_species = [&](const auto& genomes, std::size_t max_count) {
        auto count = std::min(max_count, genomes.size());
        auto count32 = static_cast<uint32_t>(count);
        out.write(reinterpret_cast<const char*>(&count32), sizeof(count32));

        for (std::size_t i = 0; i < count; ++i) {
            auto species_val = static_cast<uint8_t>(genomes[i].first);
            out.write(reinterpret_cast<const char*>(&species_val), sizeof(species_val));

            auto genome_size = static_cast<uint32_t>(genomes[i].second.size());
            out.write(reinterpret_cast<const char*>(&genome_size), sizeof(genome_size));
            out.write(reinterpret_cast<const char*>(genomes[i].second.data()),
                      static_cast<std::streamsize>(genome_size * sizeof(float)));
        }
    };

    uint32_t magic = 0x45434F53;  // "ECOS"
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));

    write_species(rabbit_genomes, top_n);
    write_species(wolf_genomes, top_n);
}

bool Simulation::load_genomes(const std::string& path, std::mt19937& rng) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    uint32_t magic = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (magic != 0x45434F53) return false;

    creatures_.clear();

    auto read_species = [&]() -> bool {
        uint32_t count = 0;
        if (!in.read(reinterpret_cast<char*>(&count), sizeof(count))) return false;

        for (uint32_t i = 0; i < count; ++i) {
            uint8_t species_val = 0;
            if (!in.read(reinterpret_cast<char*>(&species_val), sizeof(species_val))) return false;
            auto species = static_cast<Species>(species_val);

            uint32_t genome_size = 0;
            if (!in.read(reinterpret_cast<char*>(&genome_size), sizeof(genome_size))) return false;

            std::vector<float> genome_data(genome_size);
            if (!in.read(reinterpret_cast<char*>(genome_data.data()),
                         static_cast<std::streamsize>(genome_size * sizeof(float)))) return false;

            // Mutate slightly to add diversity
            evolve::MutationConfig mut{.rate = 0.05f, .strength = 0.1f};
            evolve::Genome g(genome_data);
            evolve::mutate(g, mut, rng);

            spawn_creature_with_genome(species, g.genes(), rng);
        }
        return true;
    };

    if (!read_species()) return false;  // rabbits
    if (!read_species()) return false;  // wolves

    // If we loaded fewer than configured, fill remaining with random
    auto s = stats();
    while (s.rabbit_count < config_.initial_rabbit_count) {
        spawn_creature(Species::Rabbit, rng);
        s = stats();
    }
    while (s.wolf_count < config_.initial_wolf_count) {
        spawn_creature(Species::Wolf, rng);
        s = stats();
    }

    return true;
}

} // namespace engine
