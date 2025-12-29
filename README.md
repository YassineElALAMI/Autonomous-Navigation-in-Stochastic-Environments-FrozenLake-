# FrozenLake RL Playground

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Lightweight repository of tabular Reinforcement Learning algorithms implemented on a custom FrozenLake environment (Gymnasium). The project provides training and visualization utilities, configurable maps, and saved policy arrays ("brains") for playback and inspection.

## 🚀 Features
- **Q-Learning**: Off-policy Temporal Difference control.
- **SARSA**: On-policy Temporal Difference control.
- **Monte Carlo**: First-Visit, Epsilon-Soft, and Exploring Starts methods.
- **Custom Environments**: Easily define your own `FrozenLake` maps in `config.py`.
- **Interactive CLI**: A simple menu in `main.py` to train, watch, and visualize agents.
- **Policy Visualization**: Render the learned policy as a grid of arrows for intuitive analysis.

## 📂 Project Structure
```
.
├── algorithms.py               # Agent and training algorithm implementations
├── config.py                   # Hyperparameters and CUSTOM_MAP definition
├── main.py                     # CLI to train/watch/visualize algorithms
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── Frozen_POLICYITER_Bdsi.ipynb # Notebook for experiments (optional)
├── brain_q_learning.npy        # Example saved policies (outputs of training)
├── brain_sarsa.npy
├── brain_monte_carlo.npy
├── brain_mc_soft.npy
├── brain_mc_es.npy
└── __pycache__/
```

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup
1.  **Clone the repository** (if you haven't already):
    ```bash
    git clone <your-repo-url>
    cd RL
    ```
2.  **Create and activate a virtual environment**:
    ```bash
    # On Windows
    python -m venv .venv
    .venv\Scripts\activate

    # On macOS/Linux
    python3 -m venv .venv
    source .venv/bin/activate
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🚦 Usage
Run the main application from your terminal:
```bash
python main.py
```
This will open an interactive menu where you can:
- **Train** one of the RL algorithms.
- **Watch** a trained agent play `FrozenLake`.
- **Visualize** the learned policy as arrows on the grid.

The trained models (or "brains") are saved as `.npy` files in the root directory.
