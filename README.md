<div align="center">

# 🤖 Fundamental Artificial Intelligence (FAI)

**Interactive Multi-Agent Pathfinding & Navigation Algorithm Comparison + Data Preprocessing Utilities**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pygame](https://img.shields.io/badge/Pygame-2.6%2B-00A98F?style=for-the-badge&logo=python&logoColor=white)](https://www.pygame.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.2%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.3%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

*Real-time 20×20 grid-world simulation benchmarking **A\***, **D\* Lite**, **MCTS**, **MARL**, and **GNN** path-planning agents simultaneously against static maze walls, moving obstacles, and inter-agent collisions.*

[Overview](#-overview) •
[Architecture](#-architecture--simulation-flow) •
[Algorithms](#-algorithms-compared) •
[Controls & HUD](#-interactive-controls--hud) •
[Quick Start](#-quick-start) •
[Data Module](#-data-preprocessing-module)

</div>

---

## 📌 Overview

This repository houses the **Fundamental Artificial Intelligence (FAI)** 3rd-semester project. Its primary component (`FAI.py`) is an interactive **Pygame-based Multi-Agent Navigation Simulator** that pits five classical and learning-inspired pathfinding algorithms against one another in a shared dynamic maze environment, evaluating them in real time on **goal completion**, **collision avoidance**, **path cost**, and **planning speed**.

Alongside the navigation simulator, the repository includes a **Toyota Corolla tabular data-cleaning utility** (`src/data_loader.py` + `data/ToyotaCorolla.csv`) and a quick dependency check script (`ver.py`).

### ✨ Key Highlights

- **5 Simultaneous Planning Agents** racing from distinct start coordinates to opposite goals on a `20 × 20` grid.
- **Dynamic & Static Environments**: Perimeter + structured internal maze walls , `10` randomized obstacles per run, and `2` patrolling dynamic obstacles.
- **Periodic Replanning**: All agents re-evaluate paths every `15` simulation steps to react to dynamic obstacles and moving peers.
- **Live Telemetry Sidebar**: Displays real-time goal status (`✓`/`✗`), movement cost, collision counts, and cumulative planning time (`s`).
- **Automated Best-Algorithm Scoring**: Ranks all 5 planners out of `100` using a weighted multi-objective evaluation metric when the simulation ends.

---

## 🗂️ Repository Structure

```text
FAI/
├── FAI.py                   # Core multi-agent pathfinding simulator & Pygame visualizer
├── ver.py                   # Saved shell one-liner for checking pygame & numpy versions
├── requirements.txt         # Python package dependencies
├── .gitignore               # Excludes virtual environments, build artifacts & caches
├── src/
│   └── data_loader.py       # Pandas preprocessing pipeline (load_and_clean)
└── data/
    └── ToyotaCorolla.csv    # Used vehicle dataset (1,436 rows × 38 features)
```

---

## 🏗️ Architecture & Simulation Flow

```mermaid
flowchart TD
    A["Initialize Environment (20×20 Grid)"] --> B["Generate Maze Walls + 10 Random Static Obstacles"]
    B --> C["Spawn 2 Patrolling Dynamic Obstacles & 5 Agents"]
    C --> D["Initial Path Planning (A*, D* Lite, MCTS, MARL, GNN)"]
    D --> E{"Simulation Loop (10 FPS)"}
    E -->|Every Tick| F["Move Dynamic Obstacles"]
    F --> G["Advance Agents & Detect Collisions"]
    G -->|MARL Collision| H["Update MARL Collision Experience Memory"]
    G --> I{"Step % 15 == 0?"}
    I -->|Yes| J["Replan All Agents"]
    I -->|No| K["Render Grid, Paths, Agents & Live Metrics"]
    J --> K
    K -->|SPACE| L["Pause / Resume"]
    K -->|R| C
    K -->|ESC / Close| M["Compute Weighted Scores & Print Best Algorithm"]
```

---

## 🧠 Algorithms Compared

Each agent is assigned a unique color, starting coordinate, target goal, and planning strategy on the `20 × 20` grid:

| Agent ID | Algorithm | Color | Start | Goal | Strategy Summary |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | **A\*** (`AStarPlanner`) | 🔵 Blue | `(2, 2)` | `(17, 17)` | Optimal grid search using Manhattan distance heuristic while avoiding peer positions |
| `1` | **D\* Lite** (`DStarLitePlanner`) | 🟢 Green | `(2, 17)` | `(17, 2)` | Dynamic replanning wrapper triggered periodically to adapt to moving obstacles |
| `2` | **MCTS** (`MCTSPlanner`) | 🟠 Orange | `(17, 2)` | `(2, 17)` | Monte Carlo Tree Search (`UCB1`, `c = 1.414`) paired with A* fallback & stochastic detours |
| `3` | **MARL** (`MARLPlanner`) | 🟣 Purple | `(17, 17)` | `(2, 2)` | Experience-driven multi-agent planner that remembers & avoids past collision coordinates |
| `4` | **GNN** (`GNNPlanner`) | 🩵 Cyan | `(9, 9)` | `(2, 9)` | Graph-based reasoning with line-of-sight node pruning for path smoothing |

> *Note: If any default start or goal coordinate overlaps with a randomly generated static obstacle, the simulator automatically shifts it to the nearest valid cell.*

<details>
<summary><b>🔍 Deep Dive: How Each Planner & Scoring Metric Works (Click to Expand)</b></summary>

### 1. Planner Mechanics
- **`AStarPlanner`**: Uses a min-heap priority queue (`heapq`) with `f(n) = g(n) + |x_n - x_g| + |y_n - y_g|`. Neighboring cells occupied by other agents at planning time are skipped.
- **`DStarLitePlanner`**: Invokes dynamic replanning over the current grid state every replanning cycle (`15` steps) so the agent reacts to shifting agent/obstacle positions.
- **`MCTSPlanner`**: Defines `MCTSNode` (tracking `visits`, `wins`, and `UCB1` selection with `c_param = 1.414`) and `simulate()` rollouts (`max_steps = 20`), combining an A* backbone with a `30%` stochastic midpoint exploration detour to escape local congestion.
- **`MARLPlanner`**: Encodes local state keys `(pos, dist_to_goal, nearby_agents)` and maintains per-agent `experience` sets. Whenever an agent collides with another agent, that cell is recorded and filtered out on future replans.
- **`GNNPlanner`**: Computes a base trajectory and runs a line-of-sight graph-smoothing pass that skips intermediate waypoints whenever a straight interpolated path remains obstacle-free.

### 2. Automated Evaluation Formula (`determine_best_algorithm`)
When you exit the simulation (`ESC` or window close), each algorithm receives an overall score out of **100**:

$$\text{Score} = 0.40 \cdot S_{\text{goal}} + 0.30 \cdot S_{\text{collision}} + 0.20 \cdot S_{\text{efficiency}} + 0.10 \cdot S_{\text{speed}}$$

| Component | Weight | Formula |
| :--- | :---: | :--- |
| **Goal Reaching** | `40%` | `100` if goal reached, else `0` |
| **Collision Avoidance** | `30%` | `max(0, 100 - collisions × 20)` |
| **Path Efficiency** | `20%` | `max(0, 100 - total_cost)` if reached; else `max(0, 50 - manhattan_dist × 5)` |
| **Planning Speed** | `10%` | `max(0, min(100, 100 - planning_time × 1000))` |

</details>

---

## 🎮 Interactive Controls & HUD

The simulation window (`900 × 700` px) splits into a `500 × 500` px grid viewport on the left and a live **Algorithm Comparison** dashboard on the right.

### Keyboard Shortcuts

| Key | Action | Description |
| :---: | :--- | :--- |
| `SPACE` | **Pause / Resume** | Freezes or resumes agent movement and dynamic obstacles mid-run |
| `R` | **Reset Simulation** | Regenerates random obstacles and restarts all 5 agents from scratch |
| `ESC` | **Exit & Rank** | Closes the window and prints the final scores & best algorithm to terminal |

### Visual Legend

| Element | Representation |
| :--- | :--- |
| ⬛ Black Square | Static maze border or internal obstacle |
| 🟥 Red Square | Dynamic patrolling obstacle (2 patrols on 4-point loops) |
| 🔵🟢🟠🟣🩵 Circle | Active agent current position |
| ⬜ Colored Outline | Agent's target goal cell |
| 〰️ Colored Line | Planned path trajectory |

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.10+** (verified on Python 3.12)
- `pygame`, `numpy`, and `pandas`

### 1. Clone the Repository
```bash
git clone https://github.com/ishuide/Fundamental-Artificial-Intelligence-.git
cd Fundamental-Artificial-Intelligence-
```

### 2. Set Up a Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Verify Installation & Run the Simulator
```bash
# Optional: check pygame & numpy versions
python -c "import pygame, numpy; print('pygame', pygame.__version__, 'numpy', numpy.__version__)"

# Launch the Multi-Agent Navigation Comparison GUI
python FAI.py
```

<details>
<summary><b>📋 Terminal Output Format on Exit (Click to Expand)</b></summary>

```text
Multi-Agent Navigation Algorithm Comparison
==================================================
Multi-Agent Navigation Simulation Started!
Controls:
  SPACE - Pause/Resume
  R - Reset Simulation
  ESC - Exit

Final Results:
A*: Goal=✓/✗, Cost=<steps>, Collisions=<count>, Planning=<time>s
D* Lite: Goal=✓/✗, Cost=<steps>, Collisions=<count>, Planning=<time>s
MCTS: Goal=✓/✗, Cost=<steps>, Collisions=<count>, Planning=<time>s
MARL: Goal=✓/✗, Cost=<steps>, Collisions=<count>, Planning=<time>s
GNN: Goal=✓/✗, Cost=<steps>, Collisions=<count>, Planning=<time>s

==================================================
BEST PERFORMING ALGORITHM: <Algorithm>
Overall Score: <Score>/100
==================================================
```
*(Exact scores depend on randomized static obstacle placement and simulation duration before exit.)*

</details>

---

## 📊 Data Preprocessing Module

In addition to the pathfinding simulator, `src/data_loader.py` provides `load_and_clean(csv_path)` for cleaning the bundled `data/ToyotaCorolla.csv` dataset (`1,436` records, `38` columns):

<details>
<summary><b>🛠️ Pipeline Details & Usage Example (Click to Expand)</b></summary>

### What `load_and_clean(csv_path)` Does
1. **Loads CSV**: Reads the target CSV into a `pandas.DataFrame` and prints its initial shape.
2. **Drops Low-Utility Columns**: Removes `mfg_month`, `cylinders`, `guarantee_period`, `radio`, `radio_cassette`, `sport_model`, `backseat_divider`, and `metallic_rim` (`errors='ignore'`).
3. **Normalizes Boolean Flags**: Converts 17 binary equipment/feature columns (`abs`, `airbag_1`, `airco`, `automatic`, `boardcomputer`, `cd_player`, `central_lock`, `powered_windows`, `power_steering`, `tow_bar`, etc.) using `.fillna(0).astype(int)`.
4. **Imputes Numeric Features**: Fills missing values across numeric columns using each column's median.

### Quick Usage
```python
from src.data_loader import load_and_clean

load_and_clean("data/ToyotaCorolla.csv")
```

</details>

---

## 🛠️ Troubleshooting

<details>
<summary><b>Common Issues & Fixes</b></summary>

- **`ModuleNotFoundError: No module named 'pygame'`**: Ensure your virtual environment is activated and run `pip install -r requirements.txt`.
- **Headless / SSH environments**: Pygame requires a display server (`DISPLAY` on Linux or a desktop session on Windows/macOS) to render the `900 × 700` GUI window.
- **`pkg_resources` deprecation warning from Pygame**: This is a harmless warning from `pygame.pkgdata` on newer `setuptools` versions and does not affect simulation behavior.

</details>

---

<div align="center">

Made with ❤️ for **Fundamental Artificial Intelligence** • Maintained by [@ishuide](https://github.com/ishuide)

</div>
