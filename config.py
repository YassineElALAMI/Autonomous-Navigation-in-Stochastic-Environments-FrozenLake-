# 10x10 Custom Map
# S = Start, F = Frozen (Safe), H = Hole (Lose), G = Goal (Win)
CUSTOM_MAP = [
    "SFFFFFFFFF",
    "FFFFHFFFFF",
    "FFFHFFFFFF",
    "FFFFFFFFHF",
    "FFFFFFFFFF",
    "FFHFFFFFFF",
    "FFFFFFFFFF",
    "FFFFHFFFFF",
    "FFFFFFFFFF",
    "FFFFFFFFFG"
]

# --- STRONGER HYPERPARAMETERS ---
# We increased EPISODES to 100,000 because Random Starts make the game harder to learn.
# The agent needs to visit every state multiple times to learn the best path from everywhere.
EPISODES = 100000
MAX_STEPS = 500         # Give it more time to walk across the large map
LEARNING_RATE = 0.8
GAMMA = 0.99

# Exploration Settings
EPSILON = 1.0
# Very slow decay: keeps it exploring for ~70,000 episodes
EPSILON_DECAY = 0.00005
MIN_EPSILON = 0.01
