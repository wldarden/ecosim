# 2026-03-20 — Phase 3: Wolves

## What happened
Added wolves as predators in the ecosystem. Key changes:

- SmellChannel refactored from abstract (Food/Predator) to concrete (Grass/Rabbit/Wolf)
  This is cleaner — each species configures exactly what it detects
- compute_smell now takes a creature list for detecting other organisms
- Simulation generalized from rabbit-hardcoded to species-aware dispatch
- Wolf attack mechanic: wolves kill rabbits in the same cell for energy
- Wolves burn energy faster (-1.0/tick vs -0.5 for rabbits) but get more per kill

## Design decisions
- Wolves have 4 outputs same as rabbits: move_angle, move_intent, attack, reproduce
  Attack replaces eat — wolves gain energy by killing, not grazing
- Attack resolves after movement so creatures can close distance first
- One kill per wolf per tick (prevents one wolf from massacring a whole cell)
- Asexual reproduction (mutation only) for both species for now

## Observations
[Fill in after running — what population dynamics look like, whether wolves
learn to hunt, whether rabbits learn to flee, equilibrium behavior]

## Next up
Phase 4: SDL2 viewer with pan/zoom, creature rendering, and smooth interpolation.
