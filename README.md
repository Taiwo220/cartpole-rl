# 🎮 Deep Q-Learning AI: Mastering CartPole

<div align="center">
  
  ![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
  ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
  ![OpenAI Gym](https://img.shields.io/badge/OpenAI%20Gym-CartPole-brightgreen)
  ![License](https://img.shields.io/badge/License-MIT-yellow.svg)
  ![Status](https://img.shields.io/badge/Status-Solved-success.svg)
  
  <h3>An AI agent that teaches itself to balance a pole using Deep Reinforcement Learning</h3>
  
  <img src="training_results.png" alt="Training Results" width="600"/>
  
</div>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Technical Details](#-technical-details)
- [Hyperparameters](#-hyperparameters)
- [Training Process](#-training-process)
- [Troubleshooting](#-troubleshooting)
- [License](#-license)

---

## 🎯 Overview

This project demonstrates **Deep Reinforcement Learning** by training an AI agent to solve the classic **CartPole problem**. The agent starts with **zero knowledge** - it doesn't know what a cart, pole, or gravity is. Through **trial and error**, it teaches itself to balance the pole for 500+ steps.

**The Challenge:**
- A pole is attached to a cart by a hinge
- The cart can move LEFT or RIGHT
- The pole starts upright and gravity pulls it down
- The agent must apply forces to keep it balanced
- **Solved** when average score ≥ 195 over 100 episodes
- **Perfect score** is 500 steps

**Why This Matters:**
This is the "Hello World" of reinforcement learning, but the same algorithms power:
- 🚀 **SpaceX rocket landings** - Balancing rockets on drone ships
- 🦾 **Boston Dynamics robots** - Walking, running, recovering from falls
- 🚗 **Self-driving cars** - Staying in lanes, avoiding obstacles
- 🤖 **Industrial robots** - Precision control and manipulation

---

## 🧠 How It Works

### The Reinforcement Learning Loop

### Deep Q-Learning (DQN)

The agent uses a **Deep Q-Network** - a neural network that learns to predict the future reward for each action:

| Component | Description |
|-----------|-------------|
| **State (4 inputs)** | Cart position, cart velocity, pole angle, pole angular velocity |
| **Actions (2 outputs)** | Push LEFT (0), Push RIGHT (1) |
| **Reward** | +1 for each step pole stays upright |
| **Goal** | Maximize total reward (balance longer) |

### Key Algorithms Used

| Algorithm | Purpose |
|-----------|---------|
| **Deep Q-Learning** | Neural network approximates Q-values |
| **Experience Replay** | Stores past experiences, learns from random batches |
| **Target Network** | Separate network for stable training |
| **Epsilon-Greedy** | Balances exploration vs exploitation |
| **Reward Shaping** | Provides continuous feedback during training |

---

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/Taiwo220/cartpole-rl.git
cd cartpole-rl
