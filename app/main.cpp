#include <engine/sim.h>
#include <engine/sim_config.h>

#include <viewer/camera.h>
#include <viewer/renderer.h>
#include <viewer/window.h>

#include <SDL.h>

#include <algorithm>
#include <iostream>
#include <random>
#include <string>

engine::SimConfig make_config() {
    engine::SimConfig config;
    config.world_width = 256;
    config.world_height = 256;
    config.mutation_rate = 0.1f;
    config.mutation_strength = 0.3f;

    // Population capped at max_rabbit_count / max_wolf_count.
    // Reproduction uses a FIFO queue — first creature to become eligible
    // gets priority when a slot opens. This creates real selection pressure.

    config.grass_regrow_rate = 0.0005f;  // near-zero: grass is scarce, takes ~2000 ticks to fully regrow

    // Population caps — prevents explosions, creates selection pressure
    config.max_rabbit_count = 500;
    config.max_wolf_count = 40;

    // Rabbits
    config.initial_rabbit_count = 150;
    config.rabbit.hidden_layers = {16};
    config.rabbit.activation = neuralnet::Activation::Tanh;
    config.rabbit.smell = {
        .channels = {engine::SmellChannel::Grass, engine::SmellChannel::Wolf},
        .range = 8,
    };
    config.rabbit.initial_energy = 60.0f;
    config.rabbit.max_energy = 150.0f;
    config.rabbit.energy_per_tick = -1.0f;
    config.rabbit.energy_from_food = 20.0f;
    config.rabbit.reproduce_energy_threshold = 120.0f;
    config.rabbit.reproduce_energy_cost = 70.0f;
    config.rabbit.move_energy_multiplier = 2.0f;  // rabbits: moderate move cost

    // Wolves — constant predation pressure
    config.initial_wolf_count = 30;
    config.wolf.hidden_layers = {16};
    config.wolf.activation = neuralnet::Activation::Tanh;
    config.wolf.smell = {
        .channels = {engine::SmellChannel::Rabbit},
        .range = 8,
    };
    config.wolf.initial_energy = 120.0f;
    config.wolf.max_energy = 250.0f;
    config.wolf.energy_per_tick = -2.0f;
    config.wolf.energy_from_food = 80.0f;
    config.wolf.reproduce_energy_threshold = 200.0f;
    config.wolf.reproduce_energy_cost = 120.0f;
    config.wolf.move_energy_multiplier = 4.0f;   // wolves: expensive to sprint

    return config;
}

void print_species_config(const char* name, std::size_t count,
                          const engine::SpeciesConfig& sc) {
    std::cout << "  " << name << ": count=" << count
              << " drain=" << sc.energy_per_tick
              << " food=" << sc.energy_from_food
              << " repro_at=" << sc.reproduce_energy_threshold
              << " repro_cost=" << sc.reproduce_energy_cost
              << "\n";
}

void print_config(const engine::SimConfig& config) {
    std::cout << "  Grass regrow: " << config.grass_regrow_rate << "\n";
    print_species_config("Rabbit", config.initial_rabbit_count, config.rabbit);
    std::cout << "    max: " << config.max_rabbit_count << "\n";
    print_species_config("Wolf  ", config.initial_wolf_count, config.wolf);
    std::cout << "    max: " << config.max_wolf_count << "\n";
}

int main(int argc, char* argv[]) {
    bool headless = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--headless") {
            headless = true;
        }
    }

    auto config = make_config();
    std::random_device rd;
    std::mt19937 rng(rd());

    const std::string save_path = "ecosim_genomes.bin";

    engine::Simulation sim(config, rng);
    if (sim.load_genomes(save_path, rng)) {
        std::cout << "Loaded evolved genomes from " << save_path << "\n";
    } else {
        std::cout << "Starting with random brains (no save file found)\n";
    }

    if (headless) {
        std::cout << "ecosim v0.4.0 -- headless mode\n";
        print_config(config);
        std::cout << "\n";

        for (int t = 0; t < 5000; ++t) {
            sim.step(rng);
            if ((t + 1) % 100 == 0) {
                auto s = sim.stats();
                std::cout << "[Tick " << s.tick << "] "
                          << "R:" << s.rabbit_count
                          << " W:" << s.wolf_count << "\n";
            }
            if (sim.creature_count() == 0) {
                std::cout << "Extinction at tick " << sim.tick_count() << "\n";
                break;
            }
        }
        return 0;
    }

    // Viewer mode
    constexpr int SCREEN_W = 1024;
    constexpr int SCREEN_H = 768;

    viewer::Window window("EcoSim", SCREEN_W, SCREEN_H);
    viewer::Camera camera(
        static_cast<float>(config.world_width),
        static_cast<float>(config.world_height),
        SCREEN_W, SCREEN_H);
    viewer::Renderer renderer(window);

    // Tuning mode: Tab toggles which species you're adjusting
    bool tuning_wolf = false;  // false = rabbit, true = wolf

    std::cout << "EcoSim v0.4.0\n"
              << "Controls:\n"
              << "  WASD          Pan camera\n"
              << "  Scroll        Zoom in/out\n"
              << "  Space         Pause/resume\n"
              << "  1-4           Sim speed (1/5/20/100 ticks/frame)\n"
              << "  R             Restart (saves + reloads evolved brains)\n"
              << "  S             Save genomes now\n"
              << "  Tab           Toggle tuning: rabbit <-> wolf\n"
              << "  Up/Down       Count +/-  (wolves +-1, rabbits +-10)\n"
              << "  [ / ]         Energy from food +/-5\n"
              << "  - / =         Energy drain +/-0.2\n"
              << "  , / .         Reproduce threshold +/-10\n"
              << "  ; / '         Reproduce cost +/-10\n"
              << "  9 / 0         Grass regrow rate +/-0.001\n"
              << "  Esc           Quit\n\n"
              << "Current params:\n";
    print_config(config);
    std::cout << "\nTuning: RABBIT (press Tab to switch)\n\n";

    bool running = true;
    bool paused = false;
    int ticks_per_frame = 1;
    constexpr int REPORT_INTERVAL = 100;

    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_QUIT:
                running = false;
                break;
            case SDL_KEYDOWN: {
                auto& sc = tuning_wolf ? config.wolf : config.rabbit;
                auto& count = tuning_wolf ? config.initial_wolf_count : config.initial_rabbit_count;
                const char* species_name = tuning_wolf ? "Wolf" : "Rabbit";
                std::size_t count_step = tuning_wolf ? 1 : 10;

                switch (event.key.keysym.sym) {
                case SDLK_ESCAPE:
                    sim.save_genomes(save_path);
                    std::cout << "Saved genomes to " << save_path << "\n";
                    running = false;
                    break;
                case SDLK_SPACE:
                    paused = !paused;
                    break;
                case SDLK_1:
                    ticks_per_frame = 1;
                    break;
                case SDLK_2:
                    ticks_per_frame = 5;
                    break;
                case SDLK_3:
                    ticks_per_frame = 20;
                    break;
                case SDLK_4:
                    ticks_per_frame = 100;
                    break;
                case SDLK_TAB:
                    tuning_wolf = !tuning_wolf;
                    std::cout << "Tuning: " << (tuning_wolf ? "WOLF" : "RABBIT") << "\n";
                    break;
                case SDLK_s:
                    sim.save_genomes(save_path);
                    std::cout << "Saved genomes to " << save_path << "\n";
                    break;
                case SDLK_r:
                    sim.save_genomes(save_path);
                    std::cout << "Saved genomes before restart.\n";
                    sim = engine::Simulation(config, rng);
                    if (sim.load_genomes(save_path, rng)) {
                        std::cout << "Restarted with evolved genomes.\n";
                    }
                    paused = false;
                    print_config(config);
                    std::cout << "\n";
                    break;
                case SDLK_UP:
                    count += count_step;
                    std::cout << species_name << " count: " << count << "\n";
                    break;
                case SDLK_DOWN:
                    if (count >= count_step) count -= count_step;
                    std::cout << species_name << " count: " << count << "\n";
                    break;
                case SDLK_RIGHTBRACKET:
                    sc.energy_from_food += 5.0f;
                    std::cout << species_name << " food energy: " << sc.energy_from_food << "\n";
                    break;
                case SDLK_LEFTBRACKET:
                    sc.energy_from_food = std::max(5.0f, sc.energy_from_food - 5.0f);
                    std::cout << species_name << " food energy: " << sc.energy_from_food << "\n";
                    break;
                case SDLK_EQUALS:
                    sc.energy_per_tick = std::min(-0.2f, sc.energy_per_tick + 0.2f);
                    std::cout << species_name << " drain/tick: " << sc.energy_per_tick << "\n";
                    break;
                case SDLK_MINUS:
                    sc.energy_per_tick -= 0.2f;
                    std::cout << species_name << " drain/tick: " << sc.energy_per_tick << "\n";
                    break;
                case SDLK_PERIOD:
                    sc.reproduce_energy_threshold += 10.0f;
                    std::cout << species_name << " repro threshold: " << sc.reproduce_energy_threshold << "\n";
                    break;
                case SDLK_COMMA:
                    sc.reproduce_energy_threshold = std::max(20.0f, sc.reproduce_energy_threshold - 10.0f);
                    std::cout << species_name << " repro threshold: " << sc.reproduce_energy_threshold << "\n";
                    break;
                case SDLK_QUOTE:
                    sc.reproduce_energy_cost += 10.0f;
                    std::cout << species_name << " repro cost: " << sc.reproduce_energy_cost << "\n";
                    break;
                case SDLK_SEMICOLON:
                    sc.reproduce_energy_cost = std::max(10.0f, sc.reproduce_energy_cost - 10.0f);
                    std::cout << species_name << " repro cost: " << sc.reproduce_energy_cost << "\n";
                    break;
                case SDLK_0:
                    config.grass_regrow_rate += 0.001f;
                    std::cout << "Grass regrow: " << config.grass_regrow_rate << "\n";
                    break;
                case SDLK_9:
                    config.grass_regrow_rate = std::max(0.001f, config.grass_regrow_rate - 0.001f);
                    std::cout << "Grass regrow: " << config.grass_regrow_rate << "\n";
                    break;
                default:
                    break;
                }
                break;
            }
            case SDL_MOUSEWHEEL:
                {
                    int mx, my;
                    SDL_GetMouseState(&mx, &my);
                    if (event.wheel.y > 0) {
                        camera.zoom(1.2f, mx, my);
                    } else if (event.wheel.y < 0) {
                        camera.zoom(1.0f / 1.2f, mx, my);
                    }
                }
                break;
            case SDL_WINDOWEVENT:
                if (event.window.event == SDL_WINDOWEVENT_RESIZED) {
                    camera.set_screen_size(event.window.data1, event.window.data2);
                }
                break;
            default:
                break;
            }
        }

        const uint8_t* keys = SDL_GetKeyboardState(nullptr);
        float pan_speed = 5.0f / camera.cell_size();
        if (keys[SDL_SCANCODE_W]) camera.pan(0, -pan_speed);
        if (keys[SDL_SCANCODE_S]) camera.pan(0, pan_speed);
        if (keys[SDL_SCANCODE_A]) camera.pan(-pan_speed, 0);
        if (keys[SDL_SCANCODE_D]) camera.pan(pan_speed, 0);

        if (!paused) {
            for (int i = 0; i < ticks_per_frame; ++i) {
                sim.step(rng);

                if (sim.tick_count() % REPORT_INTERVAL == 0) {
                    auto s = sim.stats();
                    std::cout << "[Tick " << s.tick << "] "
                              << "R:" << s.rabbit_count
                              << " W:" << s.wolf_count << "\n";
                }

                if (sim.creature_count() == 0) {
                    std::cout << "Extinction at tick " << sim.tick_count() << "\n";
                    paused = true;
                    break;
                }
            }
        }

        renderer.render(sim, camera);
    }

    return 0;
}
