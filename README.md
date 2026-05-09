# 🧬 University Course Scheduling Optimizer
### Genetic Algorithm — AI Assignment 2

> An intelligent scheduler that solves the NP-hard university course timetabling problem using a custom-built Genetic Algorithm with hybrid initialization, constraint-dominance selection, and multi-operator evolution.

---

##  Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [How to Run](#-how-to-run)
- [Algorithm Design](#-algorithm-design)
- [Output & Results](#-output--results)
- [Configuration](#-configuration)

---

##  Overview

This project implements a **Genetic Algorithm (GA)** to assign university courses and sections to students while:

-  **Strictly satisfying** hard constraints — credit limits, prerequisites, and no time conflicts
-  **Optimizing** soft constraints — time preferences, friend groupings, gap minimization, and lunch breaks

The algorithm runs over **300 generations** across **10 independent runs** to guarantee stability and reproducibility.

---

##  Features

| Component           | Details |
|---|---|
| **Initialization** | Hybrid: 40% Random Valid + 40% Stochastic Greedy Time-Based + 20% Greedy Friend-Based |
| **Fitness Function** | Weighted, normalized `[0,1]` score — time prefs, gap minimization, friend satisfaction, lunch breaks |
| **Selection** | Tournament (Deb's Constraint-Dominance Rules, 70%) + Rank-Based Roulette Wheel (30%) + Top 10% Elitism |
| **Crossover** | Single-Point · Uniform · Course-Based |
| **Mutation** | Section Change · Course Swap · Time Shift · Friend Alignment |
| **Repair** | Backtracking repair mechanism — fixes time conflicts post-crossover without dropping courses |
| **Analysis** | 10-run automated experimentation suite with convergence, diversity, and operator-performance plots |

---

##  Project Structure

```
YourRollNumber_A2/
└── Q2_GA/
    ├── main.py                    # Entry point & CLI argument handling
    ├── analysis.py                # Multi-run experimentation and plotting
    ├── chromosome.py              # Chromosome representation & encoding
    ├── fitness.py                 # Fitness evaluation & penalty calculation
    ├── operators.py               # Crossover, mutation & backtracking repair
    ├── population_init.py         # Hybrid multi-strategy population generation
    ├── selection.py               # Tournament (Deb's), Roulette Wheel & Elitism
    ├── utils.py                   # Validation & data-loading helpers
    ├── config.yaml                # GA hyperparameters (rates, weights, seeds)
    ├── course_catalog.json        # Course input data
    ├── student_requirements.json  # Student preferences & requirements
    ├── plots/                     # Auto-generated visual analysis
    │   ├── convergence_and_diversity.png
    │   ├── per_run_fitness.png
    │   └── operator_analysis.png
    ├── results/                   # Output schedules & statistical summaries
    └── README.md
```

---

##  Setup & Installation

### Prerequisites
- Python **3.8+**

### 1. Clone / Navigate to the Project
```bash
cd YourRollNumber_A2/Q2_GA
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Primary dependencies:** `matplotlib`, `numpy`, `pyyaml`

### 3. Verify Data Files
Ensure the following files exist in the `Q2_GA/` root directory:
```
✔ course_catalog.json
✔ student_requirements.json
✔ config.yaml
```

---

##  How to Run

### Option 1 — Single GA Run
Runs one instance of the algorithm and prints the best final schedule:
```bash
python main.py --single
```

### Option 2 — Full Experiment Suite (Recommended)
Runs **10 independent runs** (`BASE_SEED = 42`) and generates all analysis plots:
```bash
python analysis.py
```

Or equivalently via the main script:
```bash
python main.py --runs 10 --seed 42
```

**What gets generated:**
- Visual plots saved to `/plots/`
- Statistical summaries (Best · Average · Std Dev · Worst) printed to console and saved to `/results/`

---

##  Algorithm Design

### Initialization — Generation 0
A **hybrid strategy** seeds the initial population with high diversity:

| Strategy | Share | Purpose |
|---|---|---|
| Random Valid | 40% | Broad exploration coverage |
| Stochastic Greedy (Time-Based) | 40% | Respects student time preferences early |
| Greedy Friend-Based | 20% | Seeds friend-satisfaction from the start |

### Fitness Function
Scores are **normalized to `[0, 1]`** and combined as a weighted sum:

- Time preference alignment  
- Schedule gap minimization  
- Friend grouping satisfaction  
- Lunch break preservation  
- **Heavy penalties** for hard constraint violations (credit overload, prerequisites, time conflicts)

### Selection
- **70%** — Tournament Selection with **Deb's Constraint-Dominance Rules** (feasible solutions always beat infeasible ones)
- **30%** — Rank-Based Roulette Wheel (maintains diversity pressure)
- **Top 10% Elitism** — Best individuals always survive to the next generation

### Crossover Operators
| Operator | Behavior |
|---|---|
| Single-Point | Splits chromosome at one random locus |
| Uniform | Each gene independently inherited from either parent |
| Course-Based | Preserves full course-section groupings across cut |

### Mutation Operators
| Operator | Behavior |
|---|---|
| Section Change | Swaps a course's section for another valid one |
| Course Swap | Replaces one course with an equivalent-credit alternative |
| Time Shift | Moves a section to a different valid time slot |
| Friend Alignment | Adjusts selections to maximize overlap with friend group |

### Repair Mechanism
A **backtracking repair algorithm** resolves any time conflicts introduced by crossover — instead of arbitrarily dropping conflicting courses, it systematically backtracks and finds a valid conflict-free assignment.

---

## Output & Results

After running the experiment suite, three plots are saved to `/plots/`:

|          Plot           |              File               |   Description                                                                 |
|-------------------------|---------------------------------|-------------------------------------------------------------------------------|
| Convergence & Diversity | `convergence_and_diversity.png` | Fitness growth vs. population genetic diversity over 300 generations          |
| Per-Run Stability       | `per_run_fitness.png`           | Overlaid fitness trajectories for all 10 independent runs                     |
| Operator Performance    | `operator_analysis.png`         | Contribution of each crossover and mutation operator to fitness improvements  |

Statistical output example:
```
Run   Best     Avg      Std Dev  Worst
---   ------   ------   -------  ------
1     0.9821   0.9134   0.0312   0.8743
2     0.9798   0.9087   0.0298   0.8801
...
```

---

## Configuration

All GA hyperparameters are controlled via `config.yaml`:

```yaml
population_size: 100
generations: 300
mutation_rate: 0.15
crossover_rate: 0.85
tournament_size: 5
elitism_rate: 0.10
base_seed: 42
n_runs: 10

weights:
  time_preference: 0.35
  gap_minimization: 0.25
  friend_satisfaction: 0.25
  lunch_break: 0.15
```

Tune these values to experiment with convergence speed vs. solution quality trade-offs.

---

## Author

**Muhammad Tayyab** 
— `Computer Scientist`  
