# 2026-03-20 — Project Kickoff

## What happened
Started the EcoSim project. Brainstormed and designed a neuroevolution ecosystem
simulator in C++. Key decisions:

- Monorepo with standalone neural net and evolution libraries
- Grid-based 2D world with smooth visual interpolation (later)
- Neuroevolution (genetic algorithms) instead of backpropagation
- Modular sensory system: one input node per (direction, smell-type) pair
- Steady-state evolution: no generation boundaries, creatures reproduce naturally
- SDL2 viewer with neural net inspector (later phases)

## Architecture
Neural net lib + evolution lib → engine → app. Viewer attaches optionally.

## Tech stack
C++20, CMake 3.24+, Google Test, SDL2 (later), nlohmann/json.

## Next up
Scaffold the project, then TDD the neural net library starting with Layer.
