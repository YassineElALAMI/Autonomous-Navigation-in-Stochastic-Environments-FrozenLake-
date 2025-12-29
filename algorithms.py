import numpy as np
import random
from config import *

class Agent:
    def __init__(self, n_states, n_actions):
        self.q_table = np.zeros((n_states, n_actions))
        # For Monte Carlo: We need to count how many times we visited a pair to calculate the average
        self.returns_count = np.zeros((n_states, n_actions)) 
        self.epsilon = EPSILON

    def choose_action(self, state, env):
        # Epsilon-Greedy Strategy
        if random.uniform(0, 1) < self.epsilon:
            return env.action_space.sample()  # Explore (Random)
        else:
            return np.argmax(self.q_table[state, :]) # Exploit (Best known)

    def update_epsilon(self, episode):
        # Reduce randomness as the agent gets smarter
        self.epsilon = MIN_EPSILON + (1.0 - MIN_EPSILON) * np.exp(-EPSILON_DECAY * episode)

# --- HELPER: RANDOM START FUNCTION ---
def reset_env(env, random_start=True):
    state, info = env.reset()
    if random_start:
        desc = env.unwrapped.desc.flatten()
        safe_states = [i for i, char in enumerate(desc) if char in [b'S', b'F']]
        new_state = random.choice(safe_states)
        env.unwrapped.s = new_state
        state = new_state
    return state

# --- Q-LEARNING ---
def train_q_learning(env, agent):
    wins = 0
    for episode in range(EPISODES):
        state = reset_env(env, random_start=True)
        done = False

        for _ in range(MAX_STEPS):
            action = agent.choose_action(state, env)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            target = reward
            if not done:
                best_next_action = np.max(agent.q_table[next_state, :])
                target += GAMMA * best_next_action

            agent.q_table[state, action] += LEARNING_RATE * (target - agent.q_table[state, action])

            if reward == 1: wins += 1
            state = next_state
            if done: break
        
        agent.update_epsilon(episode)
        if (episode + 1) % 5000 == 0: print(f"Q-Learning Episode {episode+1}: Total Wins = {wins}")
    return agent

# --- SARSA ---
def train_sarsa(env, agent):
    wins = 0
    for episode in range(EPISODES):
        state = reset_env(env, random_start=True)
        action = agent.choose_action(state, env)
        done = False

        for _ in range(MAX_STEPS):
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            next_action = agent.choose_action(next_state, env)
            
            target = reward
            if not done:
                target += GAMMA * agent.q_table[next_state, next_action]

            agent.q_table[state, action] += LEARNING_RATE * (target - agent.q_table[state, action])

            if reward == 1: wins += 1
            state = next_state
            action = next_action
            if done: break
        
        agent.update_epsilon(episode)
        if (episode + 1) % 5000 == 0: print(f"SARSA Episode {episode+1}: Total Wins = {wins}")
    return agent

# --- MONTE CARLO (First-Visit) ---
def train_monte_carlo(env, agent):
    wins = 0
    for episode in range(EPISODES):
        state = reset_env(env, random_start=True)
        done = False
        
        # 1. Generate an Episode
        # We store tuples of (state, action, reward)
        episode_data = []
        
        for _ in range(MAX_STEPS):
            action = agent.choose_action(state, env)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_data.append((state, action, reward))
            
            if reward == 1: wins += 1
            state = next_state
            if done: break

        # 2. Update Q-Table (Backwards)
        G = 0 # Cumulative Return
        visited_pairs = set() # To track first visits
        
        # Loop backwards through the episode: T-1, T-2, ... 0
        for i in range(len(episode_data) - 1, -1, -1):
            state, action, reward = episode_data[i]
            G = GAMMA * G + reward
            
            # First-Visit MC Check:
            # Have we seen this (state, action) pair earlier in THIS episode?
            # If yes, we skip updating (because we only care about the first visit)
            pair = (state, action)
            if pair not in visited_pairs:
                visited_pairs.add(pair)
                
                # Incremental Mean Formula:
                # New_Q = Old_Q + (1/N) * (G - Old_Q)
                agent.returns_count[state, action] += 1
                N = agent.returns_count[state, action]
                old_q = agent.q_table[state, action]
                
                agent.q_table[state, action] = old_q + (1/N) * (G - old_q)

        agent.update_epsilon(episode)
        
        if (episode + 1) % 5000 == 0: print(f"Monte Carlo Episode {episode+1}: Total Wins = {wins}")
    return agent

# --- MONTE CARLO (First-Visit, Epsilon-Soft policy) ---
def train_mc_epsilon_soft(env, agent):
    """Monte Carlo control with an epsilon-soft policy.
    Uses epsilon-greedy action selection during episode generation
    and First-Visit MC for updating Q as an incremental mean.
    """
    wins = 0
    for episode in range(EPISODES):
        state = reset_env(env, random_start=True)
        done = False

        episode_data = []
        for _ in range(MAX_STEPS):
            # epsilon-greedy action based on current Q
            if random.uniform(0, 1) < agent.epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(agent.q_table[state, :]))

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_data.append((state, action, reward))
            if reward == 1:
                wins += 1
            state = next_state
            if done:
                break

        # First-Visit MC update (backward)
        G = 0
        visited_pairs = set()
        for i in range(len(episode_data) - 1, -1, -1):
            s, a, r = episode_data[i]
            G = GAMMA * G + r
            pair = (s, a)
            if pair not in visited_pairs:
                visited_pairs.add(pair)
                agent.returns_count[s, a] += 1
                N = agent.returns_count[s, a]
                old_q = agent.q_table[s, a]
                agent.q_table[s, a] = old_q + (1 / N) * (G - old_q)

        agent.update_epsilon(episode)
        if (episode + 1) % 5000 == 0:
            print(f"MC Epsilon-Soft Episode {episode+1}: Total Wins = {wins}")
    return agent

# --- MONTE CARLO (Exploring Starts) ---
def train_mc_exploring_starts(env, agent):
    """Monte Carlo with Exploring Starts.
    Each episode starts from a random (state, action) to ensure exploration.
    Uses First-Visit MC for Q updates.
    """
    wins = 0
    for episode in range(EPISODES):
        state = reset_env(env, random_start=True)
        # Force a random starting action (Exploring Start)
        action = env.action_space.sample()
        done = False

        episode_data = []
        for _ in range(MAX_STEPS):
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_data.append((state, action, reward))
            if reward == 1:
                wins += 1
            state = next_state
            if done:
                break
            # After the first forced action, follow greedy w.r.t Q (or epsilon-greedy)
            action = int(np.argmax(agent.q_table[state, :]))

        # First-Visit MC update
        G = 0
        visited_pairs = set()
        for i in range(len(episode_data) - 1, -1, -1):
            s, a, r = episode_data[i]
            G = GAMMA * G + r
            pair = (s, a)
            if pair not in visited_pairs:
                visited_pairs.add(pair)
                agent.returns_count[s, a] += 1
                N = agent.returns_count[s, a]
                old_q = agent.q_table[s, a]
                agent.q_table[s, a] = old_q + (1 / N) * (G - old_q)

        agent.update_epsilon(episode)
        if (episode + 1) % 5000 == 0:
            print(f"MC Exploring Starts Episode {episode+1}: Total Wins = {wins}")
    return agent