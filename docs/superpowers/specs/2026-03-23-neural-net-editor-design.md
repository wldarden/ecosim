# Neural Net Editor — Design Spec

**Date:** 2026-03-23
**Status:** Approved
**Scope:** New reusable Neural Network Editor screen + scaffold editor modifications + file-based subnet save system

## Goal

Build a general-purpose neural network editor UI that lets users visually create, connect, and configure neural network nodes. The editor is launched by double-clicking a scaffold node, but is designed as a reusable component that can edit any `NeuralGenome`. Scaffold edges are entirely derived from subnet I/O — no manual wiring at the scaffold level.

## Architecture

### File-Based Subnet Model

Two layers of save files:

- **Scaffold saves** (`.scaffold.json` in `data/scaffolds/`): scaffold graph with node positions and subnet file references.
- **Subnet saves** (`.subnet.json` in `data/subnets/`): standalone neural net files containing a `NeuralGenome` plus metadata. Reusable across scaffolds. Compatible with any `NeuralGenome` from the neuralnet library.

Scaffold nodes reference subnet files by filename. All I/O counts, port names, and inter-node edges are derived from the referenced subnet files — never stored independently on the scaffold node.

### Data Model Changes

**ScaffoldNode (new):**
```
struct ScaffoldNode {
    int id;
    std::string name;
    float ui_x, ui_y;
    std::string subnet_file;  // reference to .subnet.json, may be empty
};
```

Removed fields: `num_inputs`, `num_outputs`, `hidden_size`, `input_names`, `output_names`. These are all derived from the loaded subnet.

**ScaffoldDef (new):**
```
struct ScaffoldDef {
    std::string name;
    std::vector<ScaffoldNode> nodes;
    int next_node_id;
};
```

Removed: `std::vector<ScaffoldEdge> edges`. Edges are derived at display time by scanning subnet Input nodes for `Scaffold/*` references.

**ScaffoldEdge (removed as stored data, exists only as derived display):**

When displayed, derived edges connect by **node name + port name**, not by array index. Adding or removing ports does not shift existing connections.

**SubnetFile (.subnet.json) format:**
```json
{
    "name": "Pheromone Processor v2",
    "description": "Trail following and pheromone interpretation module.",
    "next_node_id": 41,
    "nodes": [
        { "id": 0, "role": "Input", "name": "phero_ch0_here", "source": "Ant/phero_ch0_here", "ui_x": 50, "ui_y": 30 },
        { "id": 30, "role": "Hidden", "name": "H1", "ui_x": 240, "ui_y": 80, "props": { "activation": "Sigmoid", "type": "Stateless", "bias": 0.15 } },
        { "id": 40, "role": "Output", "name": "trail_strength", "source": "Custom/trail_strength", "ui_x": 430, "ui_y": 60, "props": { "activation": "Tanh", "type": "Stateless", "bias": 0.0 } }
    ],
    "connections": [
        { "from_id": 0, "to_id": 30, "weight": 0.73, "enabled": true }
    ]
}
```

### Mapping to Library Types

The `.subnet.json` format is an AntSim-specific serialization that wraps a `NeuralGenome` with editor metadata. It does NOT directly serialize `NeuralGenome` — instead, a `SubnetDef` wrapper struct holds the extra per-node metadata:

```cpp
struct SubnetNodeMeta {
    std::string name;       // user-visible label, unique within subnet
    std::string source;     // origin category for Input/Output nodes (e.g. "Ant/phero_ch0_here")
    float ui_x, ui_y;       // editor canvas position
};

struct SubnetDef {
    std::string name;
    std::string description;
    uint32_t next_node_id;
    std::vector<SubnetNodeMeta> node_meta;  // parallel to genome.nodes, indexed by position
    NeuralGenome genome;                    // the actual network (NodeGene + ConnectionGene)
};
```

**Conversion functions:**
- `SubnetDef::to_genome() -> NeuralGenome` — strips metadata, returns the raw genome for runtime evaluation.
- `SubnetDef::from_genome(NeuralGenome) -> SubnetDef` — imports an existing genome (e.g. from Free Form mode), auto-generating names ("Input-0", "Hidden-1", etc.) and default positions.

**Connections use uint32_t IDs internally** (matching `ConnectionGene::from_node / to_node`). Names are a display layer only — the editor resolves names to IDs for storage. Renaming a node updates the display name in `SubnetNodeMeta` without affecting any connection data. The JSON serializes connection endpoints as `from_id` / `to_id` (integer node IDs).

**Node ID assignment:** `next_node_id` is stored in the subnet file and incremented each time a new node is created. IDs are never reused within a subnet.

**Innovation numbers:** Manually-created connections set `innovation = 0`. Innovation numbers are only meaningful when subnets go through the NEAT evolution pipeline, which assigns them. Hand-designed subnets skip NEAT crossover.

**Node names must be unique within a subnet.** The editor prevents renaming to a duplicate name (reverts to previous name on conflict).

Input nodes carry a `source` field indicating their origin category (e.g., `"World/gravity_surface"`, `"Ant/carrying_food"`, `"Scaffold/Food Detector/food_nearby"`). Output nodes carry a `source` field for their destination category (e.g., `"Action/turn"`, `"Pheromone/emit_ch0"`, `"Custom/my_signal"`). The `source` field on Input nodes with a `Scaffold/*` prefix is what determines scaffold edges — any such input creates an implicit edge from that scaffold node.

**Scaffold node names must be unique within a scaffold.** The scaffold editor prevents duplicate names since they are used as identifiers in subnet `Scaffold/{NodeName}/` source paths.

## Neural Net Editor — UI Design

### Screen Layout

Three-panel layout, full screen:

- **Top bar**: subnet name, node/connection stats, Save button, Back button.
- **Left panel**: toolbox (node presets, interaction modes, categorized inputs/outputs).
- **Center**: canvas with nodes, connections, grid background.
- **Right panel**: context-sensitive properties panel, collapsible.

### Left Panel — Toolbox

**Create Node section:**
Drag-to-create presets:
- **+ Node** — generic Stateless/ReLU, default name "Node-N" (unique within subnet)
- **+ CTRNN** — pre-configured CTRNN with default tau = 1.0
- **+ Sigmoid** — Stateless with Sigmoid activation
- **+ Tanh** — Stateless with Tanh activation
- **+ ReLU** — Stateless with ReLU activation

**Mode selector:**
Three mutually exclusive modes, plus a modifier key:
- **Connect** (default): click-drag from one node to another to create a connection. Single-clicking a node selects it (shows properties in right panel). Single-clicking a connection line selects it (shows its from/to nodes and editable weight in right panel).
- **Move**: click-drag a node to reposition it. Single-click still selects.
- **Delete**: click a node or connection to delete it.
- **Shift modifier**: holding Shift temporarily enters Delete mode regardless of current mode. Releasing Shift reverts to the previous mode.

**Inputs section (collapsible tree):**
Organized by source. Drag an item onto the canvas to create an Input node.
- **Inputs/World/**: environmental sensors (gravity_surface, gravity_heading, fwd_present, fwd_has_floor, fwd_diggable, fwd_climbable, left_present, right_present, etc.)
- **Inputs/Ant/**: self state and senses (carrying_nothing, carrying_food, carrying_dirt, phero_ch0_here, phero_ch0_fwd_grad, phero_ch0_right_grad, ... 10 channels x 3 each, plus forward sensory: fwd_type_solid, fwd_type_food, fwd_type_colony_ant, fwd_type_foreign_ant)
- **Inputs/Scaffold/{NodeName}/**: outputs from sibling scaffold nodes. Each scaffold node that has a saved subnet with Output or Custom outputs appears here. Dragging one in creates an implicit scaffold edge.

Already-added inputs appear grayed out with a checkmark — no duplicates allowed.

**Outputs section (collapsible tree):**
Organized by destination. Drag an item onto the canvas to create an Output node.
- **Outputs/Action/**: turn, forward, dig_fwd, dig_down, grab_bite, drop
- **Outputs/Pheromone/**: emit_ch0 through emit_ch9
- **Outputs/Custom/**: user-defined outputs. "+ New Output..." creates a custom-named output that other scaffold nodes can subscribe to via their Inputs/Scaffold/ section.

Already-added outputs appear grayed out with a checkmark.

### Center — Canvas

- Dark background with subtle dot grid.
- Nodes rendered as colored shapes:
  - **Input nodes**: green border/text
  - **Output nodes**: orange border/text
  - **Hidden nodes (Stateless)**: yellow border/text
  - **Hidden nodes (CTRNN)**: blue border/text, with "CTRNN" label
- Connections rendered as lines between nodes:
  - Green line = positive weight
  - Red line = negative weight
  - Line opacity/thickness could vary with weight magnitude (optional polish)
- Selected node has a white highlight border/glow.
- Click empty canvas to deselect any selected node.
- Nodes can be repositioned in Move mode. Positions are saved per-subnet for convenience but do not affect network behavior.

### Right Panel — Context-Sensitive Properties

**Collapsible** to the right edge via arrow button. Expand to view/edit.

**When nothing is selected — Subnet Properties:**
- Name (editable text)
- File (read-only, shows current .subnet.json filename)
- Description (editable text area)
- Stats (read-only): input count, output count, hidden count, total nodes, total connections
- Actions: Save, Save As..., Load..., Randomize All Weights

**When a node is selected — Node Properties:**
- Name (editable text)
- Role (read-only display: Input, Output, or Hidden/Internal)
- Node Type (dropdown: Stateless, CTRNN)
- Non-editable description of the selected type:
  - Stateless: "Simple activation. output = activate(sum_of_inputs + bias)"
  - CTRNN: "Leaky integrator with persistent state. state += (dt/tau) x (-state + activate(sum + bias)). Larger tau = slower response, longer memory."
- Activation (dropdown: ReLU, Sigmoid, Tanh)
- Output Range (read-only, derived from activation): "Range: [0, inf)" for ReLU, "Range: (0, 1)" for Sigmoid, "Range: (-1, 1)" for Tanh
- Bias (editable number)
- Tau (editable number, only shown for CTRNN nodes, range 0.1 – 100.0)
- Randomize Node Weights button
- Connections list: shows all incoming and outgoing connections with:
  - Direction arrow and connected node name
  - Editable weight value
  - Enabled/disabled toggle (maps to `ConnectionGene::enabled`; disabled connections are skipped during evaluation)

## Scaffold Editor — Modifications

### Removed
- Manual edge creation (click-drag between scaffold nodes)
- Editable num_inputs, num_outputs, hidden_size fields
- Stored ScaffoldEdge vector

### Added
- **Double-click** a scaffold node → navigate to Neural Net Editor screen for that node's subnet
  - If subnet file exists: load it
  - If no subnet file: editor opens with empty canvas (user builds from scratch using toolbox)
- **Node color-coding by validity:**
  - Green border: valid — has subnet file, all derived edges OK
  - Red border: invalid — no subnet file assigned, or file missing. Shows "no subnet" label.
  - Yellow border: warning — has subnet but some derived edges reference ports that no longer exist in the source subnet
- **Auto-derived edges (read-only):** rendered by scanning each subnet's Input nodes for `Scaffold/*` sources. Broken edges (source port no longer exists) rendered as red dashed lines.
- **Read-only info display** on scaffold node properties: shows input count, output count, total nodes derived from subnet. Not editable.

### Kept
- Drag to reposition scaffold nodes (visual organization)
- Add/delete scaffold nodes
- Scaffold node naming (names appear in other subnets' Inputs/Scaffold/ toolbox section)

## Save System

### Subnet Save Flow

1. User clicks Save in subnet properties panel.
2. System scans all `.scaffold.json` files in `data/scaffolds/` for references to this subnet file.
3. If no other scaffolds reference it: save directly.
4. If other scaffolds reference it: show warning dialog listing each referencing scaffold with:
   - Scaffold name and file
   - Compatibility status: "OK — I/O compatible" (green) or "BROKEN — missing {port_name}" (red)
   - Explanation that saving will update all referencing scaffolds
5. User chooses:
   - **Cancel**: discard changes, return to editor
   - **Save As New...**: prompts for new filename, creates new .subnet.json, updates current scaffold node's reference to point to the new file. Other scaffolds continue referencing the old file unchanged.
   - **Save Anyway**: overwrites the file. All referencing scaffolds get the updated subnet. Broken scaffolds are flagged for the user to fix.

### Scaffold Validity Checking

When loading or displaying a scaffold:
1. For each node, check if `subnet_file` exists on disk.
2. If it does, load the subnet and scan its Input nodes for `Scaffold/*` sources.
3. For each `Scaffold/{NodeName}/{PortName}` source, verify that the referenced scaffold node exists and its subnet has an Output node with that name.
4. Flag any broken references. Display broken edges as red dashed lines. Color the affected nodes yellow.

## New Screen

Add `Screen::SubnetEditor` to the screen enum. Add fields to `ScreenState` for passing context:

```cpp
int editing_scaffold_node_id = -1;   // which scaffold node we're editing (-1 = standalone)
std::string editing_subnet_file;      // path to .subnet.json being edited
```

The scaffold editor navigates to `SubnetEditor` on double-click, setting these fields. The subnet editor navigates back to the scaffold editor on Back/Save & Back.

## Randomization

- **Randomize All Weights**: sets all connection weights to uniform random in [-1.0, 1.0]. Does not change biases or tau values.
- **Randomize Node Weights**: sets all connection weights for connections involving the selected node to uniform random in [-1.0, 1.0]. Does not change the node's bias or tau.

## Not In Scope (v1)

- Undo/redo
- Copy/paste nodes
- Drag-select (box select) multiple nodes
- Zoom/pan on the canvas (can be added later)
- Live simulation preview within the editor

## Dependencies

- Existing neuralnet library types: `NeuralGenome`, `NodeGene`, `ConnectionGene`, `NeuralNodeProps`, `NodeRole`, `NodeType`, `Activation`
- Existing evolve library types: `GraphGenome`
- ImGui for all UI rendering (same pattern as scaffold_editor.cpp)
- nlohmann/json for serialization
- New data directories: `data/scaffolds/`, `data/subnets/`
