# 2026-03-20 — Phase 4: Spatial Index + SDL2 Viewer

## What happened
Two major additions:

### Spatial Index
Added a grid-based spatial index that maps cells to creature lists. Rebuilt
once per tick (O(n)), then all creature lookups are O(1) instead of O(n).
This turned the integration test from 30+ seconds to ~1 second.

### SDL2 Viewer
Built a real-time 2D viewer:
- Grass rendered as colored cells (brown to green based on growth level)
- Rabbits as light green dots, wolves as red dots
- Camera: WASD to pan, scroll to zoom (zooms toward mouse cursor)
- Speed: 1-4 keys (1/5/20/100 ticks per frame)
- Space to pause, Escape to quit
- HUD via window title: tick count + population counts
- Headless mode preserved via --headless flag

## Controls
| Key | Action |
|-----|--------|
| WASD | Pan camera |
| Scroll | Zoom in/out |
| Space | Pause/resume |
| 1-4 | Sim speed (1/5/20/100 ticks/frame) |
| Escape | Quit |

## Design decisions
- Camera uses custom FRect struct (not SDL_FRect) in public header to avoid
  leaking SDL types into the viewer API
- Spatial index only used for smell computation (pre-movement), NOT for wolf
  attacks (post-movement), to avoid stale-index bugs
- World size reduced from 128x128 to 64x64 for better viewer experience
- Window-title HUD as zero-dependency fallback (SDL_ttf not needed)

## Next up
Phase 5: Creature selection (click) + neural net inspector panel.
