# CNN-Based Double Deep Q-Network for Navigation in Randomly Generated GridWorlds

A PyTorch implementation of a **Double Deep Q-Network (Double DQN)** that learns to navigate through procedurally generated GridWorld environments. The project uses a **Convolutional Neural Network (CNN)** to learn navigation policies directly from the grid representation and generalizes to previously unseen maps.

---

## Features

- Double Deep Q-Network (Double DQN)
- Convolutional Neural Network (CNN) state encoder
- Experience Replay Buffer
- Target Network
- Procedurally generated GridWorld environments
- BFS-based solvability check for every generated map
- Reward shaping using Manhattan distance
- Separate training and evaluation modes
- Pygame visualization
- Episode reward and step logging

---

## Environment

Each episode generates a new **6×6** GridWorld.

- **Agent:** Top-left corner
- **Goal:** Bottom-right corner
- **Obstacles:** Randomly generated
- **Guarantee:** Every map has at least one valid path to the goal.

### Actions

- Up
- Down
- Left
- Right

---

## Reward Function

| Event | Reward |
|--------|--------|
| Reach Goal | +50 |
| Move closer to goal | +0.3 |
| Move farther from goal | -0.5 |
| Hit obstacle | -1 |
| Timeout | -30 |

---

## State Representation

The environment is encoded as a **1 × 1 × 6 × 6 tensor**.

| Cell | Encoding |
|------|---------:|
| Agent | 1 |
| Empty | 0 |
| Obstacle | -1 |
| Goal | 2 |

The encoded grid is directly processed by the CNN.

---

## Network Architecture

```
Input (1 × 6 × 6)
        │
        ▼
Conv2D (1 → 16)
        │
      ReLU
        │
Conv2D (16 → 32)
        │
      ReLU
        │
    Flatten
        │
Linear (1152 → 512)
        │
      ReLU
        │
Linear (512 → 512)
        │
      ReLU
        │
Linear (512 → 128)
        │
      ReLU
        │
 Linear (128 → 4)
```

The network predicts the Q-value for each of the four possible actions.

---

## Training

The implementation includes:

- Double DQN
- Experience Replay
- Target Network
- Smooth L1 (Huber) Loss
- Adam Optimizer
- Gradient Clipping

Training and evaluation can be switched using:

```python
TRAIN = True
```

or

```python
TRAIN = False
```

---

## Results

Evaluation was performed on **1000 randomly generated solvable GridWorlds**.

| Metric | Value |
|--------|-------:|
| Success Rate | **93.01%** |
| Average Reward | **45.77** |
| Average Steps | **12.84** |

Example training curves:

### Episode vs Steps

![Episode vs Steps](epvsstep.png)

### Episode vs Reward

![Episode vs Reward](epvsreward.png)

---

## Project Structure

```
dqn_navigation/
│
├── README.md
├── epvsstep.png
├── epvsreward.png
│
└── gridworld/
    ├── main.py
    ├── environment.py
    ├── dqn.py
    ├── replay.py
    ├── utils.py
    ├── plot.py
    ├── constants.py
    └── gridworld_dqn.pt
```

---

## Requirements

- Python 3.10+
- PyTorch
- NumPy
- Pygame
- Matplotlib

Install dependencies:

```bash
pip install torch pygame numpy matplotlib
```

---

## Running

Train the agent:

```bash
cd gridworld
python3 main.py
```

To evaluate a trained model, set:

```python
TRAIN = False
```

and run:

```bash
python3 main.py
```

---

## Future Work

- Micromouse-style wall maze environment
- Dueling Double DQN
- Prioritized Experience Replay
- Larger maze sizes
- Curriculum learning
- ROS 2 integration for real robot navigation

---
