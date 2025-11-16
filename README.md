# pyBToM: Bayesian Theory of Mind (Python Implementation)

A Python implementation of the Bayesian Theory of Mind (BToM) model from the original MATLAB codebase.

## Overview

This repository provides a Python reimplementation of the computational model and experiments from:

**"Rational quantitative attribution of beliefs, desires, and percepts in human mentalizing"**  
Chris L. Baker, Julian Jara-Ettinger, Rebecca Saxe, & Joshua B. Tenenbaum  
*Nature Human Behavior*, 2017

The BToM framework provides a computational account of how humans reason about others' mental states, including their beliefs, desires, and perceptions, by modeling agents as approximately rational planners.

## Original Repository

This is a Python port of the original MATLAB implementation:  
[https://github.com/clbaker/BToM](https://github.com/clbaker/BToM)

## Key Features

- **Belief Inference**: Model how observers infer what agents believe about the world
- **Desire Inference**: Compute rational attributions of agents' goals and preferences  
- **Perception Inference**: Reason about what agents can see and perceive
- **Inverse Planning**: Infer mental states from observed behavior using Bayesian inference
- **Grid World Environments**: Simulate agents navigating spatial environments

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/pyBToM1.git
cd pyBToM1

# Install dependencies
pip install -r requirements.txt
```

## Requirements

- Python 3.7+
- NumPy
- SciPy
- Matplotlib

## Usage

### Running the Complete Pipeline

```python
# Run the full BToM analysis pipeline
from run_btom import run_btom

# This will:
# 1. Load experimental data from data/stimuli.mat
# 2. Generate belief and desire inference visualizations
# 3. Save results to the result/ directory
run_btom()
```

### Using BToM Components

```python
from btom import btom_solve_momdps, btom_score_scenarios, btom_results

# Solve MOMDP (Mixed Observability Markov Decision Process) for different beta values
beta_score = 0.5
btom_solve_momdps(beta_score)

# Score scenarios using the solved MOMDPs
btom_score_scenarios(beta_score)

# Aggregate and analyze results
btom_results()
```

### Working with Individual Models

```python
from model import (
    create_belief_state, 
    create_goal_reward,
    create_coord_trans,
    mdp_Q_VI,
    score_momdp_path
)

# Create belief states for a world configuration
s_sub, s_dim, b_sub, b_sub_to_g_sub, g_ind_to_b_ind = create_belief_state(
    is_c_ind_valid, n_belief_grid=6
)

# Solve MDP using Value Iteration
Q, V, policy = mdp_Q_VI(reward, trans, options)
```

## Data

The project includes experimental data from the original study:

- `data/stimuli.mat` - World configurations and scenario definitions (78 scenarios)
- `data/human_data.mat` - Human subject responses
- `data/rawdata/` - Raw experimental data files
- `data/visilibity/` - Precomputed visibility/observation distributions
- `data/img/` - Agent and truck images used in experiments

## Output and Results

The pipeline generates comprehensive outputs:

### Intermediate Results
- `output/solve_momdps/` - Solved MOMDP policies for each world configuration
- `output/score_scenarios/` - Likelihood scores for all 78 scenarios

### Final Results
- `result/` - Visualization plots for each scenario
- `btom_results_complete.mat` - Aggregated belief and desire inferences
  - `belief_model`: Posterior distributions over belief states [3 × 78 × n_beta]
  - `desire_model`: Posterior distributions over desires [3 × 78 × n_beta]
  - `beta_score_values`: Tested rationality parameters

## Visualization

The code automatically generates visualizations for each scenario showing:
- **Left panel**: Posterior probability distribution over belief states
- **Right panel**: Posterior probability distribution over desire states

<img src="./desire_plot.png" alt="desire_plot" width="600">

*Example visualization of desire inference across scenarios*

<img src="./belief_plot.png" alt="belief_plot" width="600">

*Example visualization of belief inference across scenarios*

## Model Architecture

The BToM model is implemented as a Mixed Observability Markov Decision Process (MOMDP) with several key components:

### Core Components

1. **MOMDP Solver** (`btom/btom_solve_momdps.py`)
   - Solves optimal policies for agents with uncertain beliefs
   - Computes value functions using Value Iteration
   - Handles partial observability and belief state planning

2. **Scenario Scoring** (`btom/btom_score_scenarios.py`)
   - Scores observed agent trajectories under different belief-desire hypotheses
   - Computes likelihoods of paths given mental states
   - Evaluates 78 experimental scenarios

3. **Model Building Blocks** (`model/`)
   - `create_belief_state.py` - Constructs belief state spaces over world configurations
   - `create_goal_reward.py` - Generates reward functions for different goals
   - `create_coord_trans.py` - Handles agent movement and state transitions
   - `mdp_Q.py` - Value Iteration solver for MDPs
   - `score_momdp_path.py` - Computes path likelihoods under mental state hypotheses
   - `isovist.py` - Visibility computations for perception modeling

4. **Utilities** (`utils/`)
   - `parse_mat.py` - MATLAB file I/O handling
   - `hash.py` - State hashing for efficient computation
   - `operations.py` - Mathematical operations

### Key Parameters

- **beta_score**: Rationality parameter (inverse temperature) controlling how optimal the agent acts
- **n_belief_grid**: Resolution of belief space discretization (default: 6)
- **n_reward_grid**: Resolution of reward function representation (default: 7)
- **discount**: Temporal discount factor (default: 0.99)
- **move_cost**: Cost of each movement action (default: 1)

## Citation

If you use this code in your research, please cite the original paper:

```bibtex
@article{baker2017rational,
  title={Rational quantitative attribution of beliefs, desires, and percepts in human mentalizing},
  author={Baker, Chris L and Jara-Ettinger, Julian and Saxe, Rebecca and Tenenbaum, Joshua B},
  journal={Nature Human Behaviour},
  volume={1},
  number={4},
  pages={1--10},
  year={2017},
  publisher={Nature Publishing Group}
}
```

## Project Structure

```
pyBToM1/
├── README.md
├── requirements.txt
├── run_btom.py                    # Main script to run the full pipeline
├── scatter_plots.py               # Visualization utilities
├── btom/                          # Core BToM implementation
│   ├── __init__.py
│   ├── btom_solve_momdps.py      # MOMDP solver
│   ├── btom_score_scenarios.py   # Scenario scoring
│   ├── btom_results.py           # Results aggregation
│   └── config.py                 # Model configuration parameters
├── model/                         # Model building blocks
│   ├── __init__.py
│   ├── create_belief_state.py    # Belief state construction
│   ├── create_belief_state_reward.py
│   ├── create_belief_state_sptrans.py
│   ├── create_coord_trans.py     # State transition functions
│   ├── create_goal_reward.py     # Reward function generation
│   ├── mdp_Q.py                  # MDP Value Iteration solver
│   ├── score_momdp_path.py       # Path likelihood computation
│   ├── isovist.py                # Visibility/perception modeling
│   └── [other model utilities]
├── utils/                         # Utility functions
│   ├── __init__.py
│   ├── parse_mat.py              # MATLAB file I/O
│   ├── hash.py                   # State hashing
│   └── operations.py             # Math operations
├── data/                          # Experimental data
│   ├── stimuli.mat               # World configs (78 scenarios)
│   ├── human_data.mat            # Human responses
│   ├── rawdata/                  # Raw experimental data
│   ├── visilibity/               # Visibility distributions
│   └── img/                      # Stimulus images
├── output/                        # Intermediate outputs
│   ├── solve_momdps/             # Solved MOMDP policies
│   └── score_scenarios/          # Scenario scores
└── result/                        # Final results and visualizations
    ├── belief_plot.png
    ├── desire_plot.png
    └── [scenario visualizations]
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project maintains the same license as the original BToM repository.

## Acknowledgments

- Original MATLAB implementation by Chris Baker and collaborators
- Based on research from the Computational Cognitive Science Group at MIT

## Contact

For questions or issues, please open an issue on GitHub or contact the repository maintainer.

## References

- Original Repository: [https://github.com/clbaker/BToM](https://github.com/clbaker/BToM)
- Paper: [Nature Human Behaviour publication](https://www.nature.com/articles/s41562-017-0064)

---

**Note**: This is a Python reimplementation for research and educational purposes. Please refer to the original MATLAB code for the canonical implementation used in the published research.
