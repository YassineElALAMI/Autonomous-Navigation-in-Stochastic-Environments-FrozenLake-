import gymnasium as gym
import numpy as np
import time
import os
from config import *
# Import all the specific training functions and the helper
from algorithms import Agent, train_q_learning, train_sarsa, train_monte_carlo, train_mc_epsilon_soft, train_mc_exploring_starts, reset_env

# Filenames to save the "brains"
FILE_Q = "brain_q_learning.npy"
FILE_SARSA = "brain_sarsa.npy"
FILE_MC = "brain_monte_carlo.npy"
FILE_MC_SOFT = "brain_mc_soft.npy"
FILE_MC_ES = "brain_mc_es.npy"

def save_brain(filename, q_table):
    np.save(filename, q_table)
    print(f"✅ Brain saved to {filename}")

def load_brain(filename):
    if not os.path.exists(filename):
        print(f"❌ Error: {filename} not found! You must TRAIN first.")
        return None
    q_table = np.load(filename)
    print(f"✅ Brain loaded from {filename}")
    return q_table

def visualize_arrows(q_table):
    """
    Draws a text map showing where the agent wants to go.
    ← = Left, ↓ = Down, → = Right, ↑ = Up, ● = Hole/Goal
    """
    print("\n--- AGENT STRATEGY MAP ---")
    arrows = ["←", "↓", "→", "↑"]
    
    # Get the map size from config (assuming square map)
    map_size = len(CUSTOM_MAP)
    
    for row in range(map_size):
        line = ""
        for col in range(map_size):
            state = row * map_size + col
            
            # If the max value is 0, it means the state is unvisited or terminal
            if np.max(q_table[state]) == 0:
                line += " ● "
            else:
                best_action = np.argmax(q_table[state])
                line += f" {arrows[best_action]} "
        print(line)
    print("--------------------------\n")

def run_simulation(env, agent):
    # Use random start logic for the showcase to prove robustness
    state = reset_env(env, random_start=True)
    done = False
    print("🚀 Simulation Started from Random Location (Ctrl+C to stop)...")
    
    while not done:
        # Always choose the BEST action (Greedy) during simulation
        action = np.argmax(agent.q_table[state, :])
        
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        time.sleep(0.3) # Animation speed
        
    if reward == 1:
        print("🏆 RESULT: WIN!")
    else:
        print("💀 RESULT: LOSE!")

def main():
    while True:
        print("\n=== FROZEN LAKE MASTER MENU ===")
        print("1.TRAIN Q-Learning")
        print("2.TRAIN SARSA")
        print("3.TRAIN Monte Carlo (First-Visit)")
        print("4.TRAIN Monte Carlo (Epsilon-Soft)")
        print("5.TRAIN Monte Carlo (Exploring Starts)")
        print("------------------------------------------")
        print("6. WATCH Q-Learning")
        print("7. WATCH SARSA")
        print("8. WATCH Monte Carlo (First-Visit)")
        print("9. WATCH MC (Epsilon-Soft)")
        print("10. WATCH MC (Exploring Starts)")
        print("------------------------------------------")
        print("11. VIEW Arrows (Select Algorithm inside)")
        print("0. Exit")
        
        choice = input("Select: ")
        if choice == '0':
            break

        # Setup Environment
        # Use render_mode='human' ONLY for watching (choices 5,6,7,8)
        render_mode = 'human' if choice in ['6', '7', '8', '9', '10'] else None
        
        env = gym.make('FrozenLake-v1', desc=CUSTOM_MAP, is_slippery=False, render_mode=render_mode)
        n_states = env.observation_space.n
        n_actions = env.action_space.n
        agent = Agent(n_states, n_actions)

        # --- TRAINING ---
        if choice == '1':
            print("Training Q-Learning...")
            agent = train_q_learning(env, agent)
            save_brain(FILE_Q, agent.q_table)
            
        elif choice == '2':
            print("Training SARSA...")
            agent = train_sarsa(env, agent)
            save_brain(FILE_SARSA, agent.q_table)
            
        elif choice == '3':
            print("Training Monte Carlo (First-Visit)...")
            agent = train_monte_carlo(env, agent)
            save_brain(FILE_MC, agent.q_table)
        elif choice == '4':
            print("Training Monte Carlo (Epsilon-Soft)...")
            agent = train_mc_epsilon_soft(env, agent)
            save_brain(FILE_MC_SOFT, agent.q_table)
        elif choice == '5':
            print("Training Monte Carlo (Exploring Starts)...")
            agent = train_mc_exploring_starts(env, agent)
            save_brain(FILE_MC_ES, agent.q_table)

        # --- WATCHING / SIMULATION ---
        elif choice == '5':
            q = load_brain(FILE_Q)
            if q is not None:
                agent.q_table = q
                run_simulation(env, agent)
        elif choice == '6':
            q = load_brain(FILE_SARSA)
            if q is not None:
                agent.q_table = q
                run_simulation(env, agent)
        elif choice == '8':
            q = load_brain(FILE_MC)
            if q is not None:
                agent.q_table = q
                run_simulation(env, agent)
        elif choice == '9':
            q = load_brain(FILE_MC_SOFT)
            if q is not None:
                agent.q_table = q
                run_simulation(env, agent)
        elif choice == '10':
            q = load_brain(FILE_MC_ES)
            if q is not None:
                agent.q_table = q
                run_simulation(env, agent)

        # --- VISUALIZATION (ARROWS) ---
        elif choice == '11':
            print("\nVisualize which algorithm?")
            print("1. Q-Learn | 2. SARSA | 3. MC First-Visit | 4. MC Epsilon-Soft | 5. MC Exploring Starts")
            sub = input("Enter number: ")
            
            filename = None
            if sub == '1': filename = FILE_Q
            elif sub == '2': filename = FILE_SARSA
            elif sub == '3': filename = FILE_MC
            elif sub == '4': filename = FILE_MC_SOFT
            elif sub == '5': filename = FILE_MC_ES
            
            if filename:
                q = load_brain(filename)
                if q is not None:
                    visualize_arrows(q)

        env.close()

if __name__ == "__main__":
    main()