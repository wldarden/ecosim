# 2026-03-20 — NeuroFlyer

## What happened
Built a standalone neural net playground: a vertical-scrolling arcade game
where 100 neural nets learn to dodge and destroy towers via neuroevolution.

Key features:
- Vertical scroller with destructible tower obstacles
- 12-ray vision system (first-hit occlusion, like real vision)
- 100 neural nets play simultaneously each generation (swarm view)
- Real-time neural net visualization panel showing activations and weights
- Topology evolution: nets can grow/shrink layers and nodes over time
- Tab cycles views: SWARM / BEST / WORST
- Speed controls: 1-4 for tick multiplier

## Architecture
Reuses libs/neuralnet and libs/evolve from the ecosim project. NeuroFlyer
adds its own game logic, raycast system, topology-aware evolution wrapper,
and SDL2 renderer. No dependency on the ecosim engine or viewer.

## How to run
```bash
cmake --build build && ./build/neuroflyer/neuroflyer
```

Controls: Tab=view, Space=pause, 1-4=speed, Escape=quit

## What I learned
[Fill in after running — how quickly nets learn, what strategies emerge,
whether topology evolution helps, what the visualization reveals]
