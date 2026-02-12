
# COMPLETE CARTPOLE DEEP Q-LEARNING PROJECT
# ================================================

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque
import random
import time

print("="*70)
print(" CARTPOLE DEEP Q-LEARNING - COMPLETE PROJECT")
print("="*70)
print("""
WHAT THIS PROGRAM DOES:
1. Creates an AI that learns to balance a pole on a cart
2. Trains it from scratch (starts knowing NOTHING)
3. Shows you training progress in real-time
4. Plots beautiful graphs of the learning process
5. Lets you WATCH the trained AI in action
6. Saves the trained model for future use

""")

# ================================================
# PART 1: THE NEURAL NETWORK (The Brain)
# ================================================

class DQN(nn.Module):
    """
    Deep Q-Network - The agent's brain
    
    Input: 4 numbers (cart position, velocity, pole angle, angular velocity)
    Output: 2 Q-values (expected future reward for LEFT and RIGHT)
    
    Architecture: 4 → 64 → 64 → 2
    """
    
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)
        print(f"  ✅ Neural Network created: {state_size}→64→64→{action_size}")
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ================================================
# PART 2: THE AGENT (The Learner)
# ================================================

class Agent:
    """
    Reinforcement Learning Agent
    
    WHAT IT DOES:
    - Stores experiences in memory
    - Chooses actions (explore vs exploit)
    - Learns from past experiences
    - Gradually gets better at balancing
    """
    
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        
        # ===== NEURAL NETWORKS =====
        # Policy net: The one we train
        self.policy_net = DQN(state_size, action_size)
        # Target net: Used for stable training
        self.target_net = DQN(state_size, action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # ===== MEMORY =====
        # Stores experiences (state, action, reward, next_state, done)
        self.memory = deque(maxlen=100000)
        print(f"  ✅ Memory buffer created (holds 100,000 experiences)")
        
        # ===== HYPERPARAMETERS - THESE WORK! =====
        self.epsilon = 1.0          # Start with 100% random actions
        self.epsilon_min = 0.01     # End with 1% random actions
        self.epsilon_decay = 0.998  # How fast to reduce randomness
        self.gamma = 0.99          # How much we care about future rewards
        self.batch_size = 64       # How many experiences to learn from at once
        self.learning_rate = 0.0005  # How fast to learn
        self.target_update = 1000  # How often to update target network
        
        # ===== OPTIMIZER & LOSS =====
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.loss_fn = nn.MSELoss()
        
        # ===== COUNTERS =====
        self.steps = 0
        
        print(f"  ✅ Hyperparameters set:")
        print(f"     • Epsilon: 1.0 → 0.01 (decay: {self.epsilon_decay})")
        print(f"     • Learning rate: {self.learning_rate}")
        print(f"     • Batch size: {self.batch_size}")
        print(f"     • Gamma: {self.gamma}")
    
    def get_action(self, state, training=True):
        """
        Choose action using epsilon-greedy policy
        
        EXPLORE (random): Try new things, learn about environment
        EXPLOIT (best known): Use what you already know
        """
        if training and random.random() < self.epsilon:
            # EXPLORE: Take random action
            return random.randrange(self.action_size)
        else:
            # EXPLOIT: Use neural network to choose best action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax().item()
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    def learn(self):
        """Learn from a batch of past experiences"""
        if len(self.memory) < self.batch_size:
            return 0.0
        
        # Sample random batch from memory
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(np.array(actions)).unsqueeze(1)
        rewards = torch.FloatTensor(np.array(rewards)).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones)).unsqueeze(1)
        
        # Current Q-values
        current_q = self.policy_net(states).gather(1, actions)
        
        # Target Q-values (using Bellman equation)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Calculate loss
        loss = self.loss_fn(current_q, target_q)
        
        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Update target network periodically
        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        # Decay epsilon (reduce exploration over time)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()

# ================================================
# PART 3: TRAINING FUNCTION
# ================================================

def train_cartpole(episodes=500):
    """
    Main training function
    
    Args:
        episodes: How many games to play (500 is good, 1000 is better)
    """
    
    print("\n" + "="*70)
    print("🎯 STARTING TRAINING")
    print("="*70)
    
    # Create environment
    env = gym.make('CartPole-v1', render_mode='human')
    state_size = env.observation_space.shape[0]  # 4
    action_size = env.action_space.n              # 2
    
    print(f"\n📊 ENVIRONMENT: CartPole-v1")
    print(f"   • State: [cart pos, cart vel, pole angle, pole vel]")
    print(f"   • Actions: 0=LEFT, 1=RIGHT")
    print(f"   • Goal: Average score ≥ 195 over 100 episodes")
    print(f"   • Perfect: Score = 500\n")
    
    # Create agent
    agent = Agent(state_size, action_size)
    
    # Track progress
    scores = []
    avg_scores = []
    epsilons = []
    
    print("\n⏳ TRAINING IN PROGRESS...")
    print("   (This will take 2-5 minutes)")
    print("-" * 70)
    
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        score = 0
        episode_losses = []
        
        while True:
            # Choose action
            action = agent.get_action(state, training=True)
            
            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # ===== REWARD SHAPING - CRITICAL FOR FAST LEARNING =====
            if done:
                # Big penalty for falling
                shaped_reward = -10.0
            else:
                # Extract state information
                cart_pos = next_state[0]
                pole_angle = abs(next_state[2])
                
                # Bonus for keeping pole upright (angle < 5.7°)
                angle_bonus = 0.5 if pole_angle < 0.1 else 0.0
                
                # Bonus for keeping cart centered
                position_bonus = 0.2 if abs(cart_pos) < 0.5 else 0.0
                
                # Total reward = base + bonuses
                shaped_reward = 1.0 + angle_bonus + position_bonus
            
            # Store experience
            agent.remember(state, action, shaped_reward, next_state, done)
            
            # Learn
            loss = agent.learn()
            if loss > 0:
                episode_losses.append(loss)
            
            # Update
            state = next_state
            score += 1  # Original reward (not shaped)
            
            if done:
                break
        
        # Track metrics
        scores.append(score)
        epsilons.append(agent.epsilon)
        
        # Calculate moving average
        if len(scores) >= 100:
            avg_score = np.mean(scores[-100:])
        else:
            avg_score = np.mean(scores)
        avg_scores.append(avg_score)
        
        # Print progress every 10 episodes
        if episode % 10 == 0:
            status = "✅ SOLVED!" if avg_score >= 195 and len(scores) >= 100 else "⏳ LEARNING"
            print(f"Episode {episode:4d}/{episodes} | "
                  f"Score: {score:3d} | "
                  f"Avg(100): {avg_score:5.1f} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Memory: {len(agent.memory):5d} | "
                  f"{status}")
        
        # Early stopping if solved
        if avg_score >= 195 and len(scores) >= 100:
            print(f"\n🎉🎉🎉 SOLVED! Episode {episode}")
            print(f"    Average score over last 100 episodes: {avg_score:.1f}")
            break
    
    env.close()
    
    # Save the trained model
    torch.save(agent.policy_net.state_dict(), 'cartpole_solution.pth')
    print(f"\n💾 Model saved as 'cartpole_solution.pth'")
    
    return agent, scores, avg_scores, epsilons

# ================================================
# PART 4: PLOT RESULTS
# ================================================

def plot_results(scores, avg_scores, epsilons):
    """Create beautiful training visualization"""
    
    print("\n" + "="*70)
    print("📈 GENERATING TRAINING PLOTS")
    print("="*70)
    
    plt.figure(figsize=(14, 6))
    
    # Plot 1: Training progress
    plt.subplot(1, 2, 1)
    plt.plot(scores, alpha=0.4, color='blue', linewidth=0.5, label='Episode Scores')
    plt.plot(avg_scores, color='red', linewidth=2, label='100-Episode Average')
    plt.axhline(y=195, color='green', linestyle='--', linewidth=2, label='Solved (195)')
    plt.axhline(y=500, color='purple', linestyle=':', linewidth=2, label='Perfect (500)')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    plt.title('Training Progress')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 550)
    
    # Plot 2: Exploration rate
    plt.subplot(1, 2, 2)
    plt.plot(epsilons, color='orange', linewidth=2)
    plt.fill_between(range(len(epsilons)), epsilons, alpha=0.3, color='orange')
    plt.xlabel('Episode')
    plt.ylabel('Exploration Rate (ε)')
    plt.title('Exploration vs Exploitation')
    plt.grid(True, alpha=0.3)
    
    # Add explanation text
    if len(epsilons) > 100:
        plt.axvline(x=100, color='gray', linestyle='--', alpha=0.5)
        plt.text(10, 0.5, 'EXPLORING\n(Trying random actions)', 
                fontsize=9, ha='left', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
        plt.text(200, 0.5, 'EXPLOITING\n(Using learned knowledge)', 
                fontsize=9, ha='left', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))
    
    plt.suptitle('Deep Q-Learning: CartPole Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150)
    plt.show()
    
    print("✅ Plot saved as 'training_results.png'")

# ================================================
# PART 5: WATCH THE TRAINED AGENT
# ================================================

def watch_agent(agent, episodes=3):
    """Watch the trained agent in action!"""
    
    print("\n" + "="*70)
    print("🎬 WATCHING THE TRAINED AGENT")
    print("="*70)
    print("""
    A window will open showing the AI balancing the pole.
    Watch how it makes small corrections to keep the pole upright!
    """)
    
    input("Press ENTER to start watching...")
    
    env = gym.make('CartPole-v1', render_mode='human')
    
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        score = 0
        print(f"\n🎮 Episode {episode}:")
        
        while True:
            # Use trained policy (no exploration)
            action = agent.get_action(state, training=False)
            
            # Take action
            next_state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Update
            state = next_state
            score += 1
            
            # Small delay for viewing
            time.sleep(0.02)
            
            if done:
                print(f"   Score: {score}")
                time.sleep(1)  # Pause between episodes
                break
    
    env.close()

# ================================================
# PART 6: PRINT SUMMARY STATISTICS
# ================================================

def print_summary(scores, avg_scores):
    """Print final training statistics"""
    
    print("\n" + "="*70)
    print("📊 FINAL TRAINING SUMMARY")
    print("="*70)
    
    # Calculate statistics
    final_avg = np.mean(scores[-100:]) if len(scores) >= 100 else np.mean(scores)
    best_score = np.max(scores)
    success_rate = np.sum(np.array(scores[-100:]) >= 195) / 100 * 100 if len(scores) >= 100 else 0
    
    print(f"""
    📈 PERFORMANCE:
    • Total Episodes:     {len(scores)}
    • Best Score:         {best_score:.1f}
    • Final Average:      {final_avg:.1f}
    • Success Rate:       {success_rate:.1f}%
    
    ⚙️  HYPERPARAMETERS USED:
    • Epsilon Decay:      0.998
    • Learning Rate:      0.0005  
    • Batch Size:         64
    • Memory Size:        100,000
    • Gamma:              0.99
    
    🏆 RESULT:
    """)
    
    if final_avg >= 475:
        print("    ⭐⭐⭐⭐⭐ EXCELLENT! Near-perfect performance!")
        print("    The AI can balance the pole indefinitely.")
    elif final_avg >= 400:
        print("    ⭐⭐⭐⭐ VERY GOOD! Highly stable.")
        print("    The AI reliably achieves high scores.")
    elif final_avg >= 300:
        print("    ⭐⭐⭐ GOOD! Consistent performance.")
        print("    The AI regularly solves the problem.")
    elif final_avg >= 195:
        print("    ⭐⭐ ACCEPTABLE! Meets the goal.")
        print("    The AI successfully learns to balance.")
    else:
        print("    ⭐ NEEDS IMPROVEMENT")
        print("    Try training for more episodes (set episodes=800 or 1000)")

# ================================================
# PART 7: MAIN EXECUTION 
# ================================================

if __name__ == "__main__":
    """
    THIS IS THE MAIN PROGRAM
    Everything runs in this order:
    1. Train the agent
    2. Plot the results
    3. Show summary statistics
    4. Ask if you want to watch the agent
    5. Save the trained model
    """
    
    print("""
    ⚙️  TRAINING CONFIGURATION:
    
    Recommended settings:
    • 500 episodes → Good balance (2-3 minutes)
    • 800 episodes → More thorough (4-5 minutes)
    • 1000 episodes → Best results (5-7 minutes)
    """)
    
    # YOU CAN CHANGE THIS NUMBER:
    episodes_to_train = 500  # 
    
    print(f"▶️ Training for {episodes_to_train} episodes...")
    print("   (You can change this by editing 'episodes_to_train' variable)")
    
    # STEP 1: Train the agent
    agent, scores, avg_scores, epsilons = train_cartpole(episodes=episodes_to_train)
    
    # STEP 2: Plot the results
    plot_results(scores, avg_scores, epsilons)
    
    # STEP 3: Print summary
    print_summary(scores, avg_scores)
    
    # STEP 4: Ask if user wants to watch the agent
    print("\n" + "="*70)
    watch = input("👀 Watch the trained agent in action? (y/n): ")
    
    if watch.lower() == 'y':
        watch_agent(agent, episodes=3)
    
    # STEP 5: Final message
    print("\n" + "="*70)
    print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("""
    📁 FILES CREATED:
    • cartpole_solution.pth  - Trained model (use this later)
    • training_results.png   - Training graphs
    
    ✅ NEXT STEPS:
    • Run this program again with more episodes
    • Show your friends the AI balancing!
    • Modify hyperparameters to see what happens
    
    Thank you for running this project! 🚀
    """)