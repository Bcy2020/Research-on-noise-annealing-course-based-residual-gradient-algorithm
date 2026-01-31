"""
network_experiment.py
======================

This script implements a simple neural-network based reinforcement learning
experiment.  It originally targeted a custom FrozenLake environment, but in
this version has been adapted to use the Gym/Gymnasium **Taxi‑v3**
environment.  The goal is to compare three
algorithms on a discrete, sparsely rewarded problem:

1. **DQN (Deep Q‑Learning)** – a standard Q‑learning agent with a target
   network.  It uses an experience replay buffer and periodically copies the
   online network parameters to a separate target network for stability.

2. **DDQN (Double DQN)** – identical to DQN but uses the Double DQN update
   where the action selection and action evaluation are decoupled between
   the online and target networks.  This often reduces over‑estimation bias
   present in vanilla DQN.

3. **Residual Gradient with Annealed Target** – our proposed algorithm.
   It relies on the ``scRL`` class defined in ``scRL.py``.  The agent uses a
   frozen random network ``R_net`` as a noisy base and gradually anneals two
   parameters ``zeta`` and ``gamma`` from zero to one.  During training, the
   agent's target is a convex combination of the random base output and the
   standard Bellman target ``r + gamma * max_a' Q(s',a')``.  This code
   strictly follows the design of the ``scRL`` class: no additional target
   networks or tricks are introduced.

The environment and the neural networks are intentionally kept small so the
experiment can run on modest hardware without external RL libraries.  In
this version we use the built‑in ``Taxi-v3`` environment, which has a
500‑state discrete observation space and six actions.  Each move incurs a
−1 penalty, a successful drop‑off yields +20 reward, and illegal
pick‑up/drop‑off actions cost −10.  These shaped rewards make Taxi easier
to learn than extremely sparse tasks such as large FrozenLake maps.

Note: This script is a *pre‑experiment* – its purpose is to demonstrate the
feasibility of the proposed algorithm with neural networks, rather than
provide definitive performance metrics.  Training for thousands of episodes
may be slow without GPU acceleration, but the code structure makes it easy
to adjust the number of episodes.
"""

from __future__ import annotations

import random
from collections import deque
from typing import List, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Import gymnasium or gym for the Taxi environment.  We try gymnasium first
# because it follows the newer API (returns ``(state, info)`` from
# ``reset()`` and ``(state, reward, terminated, truncated, info)`` from
# ``step()``).  If gymnasium is not available, we fall back to gym.  This
# allows the experiment to run on a wide variety of installations.  If
# neither is installed, the code will raise an ImportError when ``main()``
# attempts to create the environment.
try:
    import gymnasium as gym  # type: ignore
except ImportError:
    import gym  # type: ignore

# Import our residual gradient implementation.  Ensure that scRL.py is in
# the same directory.  If you move the file, update this import.
from scRL import scRL, ReplayBuffer as scReplayBuffer


###############################################################################
# Environment definition
###############################################################################

class FrozenLakeEnvCustom:
    """A deterministic FrozenLake environment defined by an arbitrary map.

    Each cell in the map is a character:
        'S' – starting position
        'F' – frozen, normal tile
        'H' – hole (terminates episode, reward 0)
        'G' – goal (terminates episode, reward 1)

    The agent starts at the unique 'S'.  Stepping into a hole or the goal
    ends the episode.  If the agent attempts to move off the map it stays
    in the same position.  There is no slip: the transition is deterministic.
    """

    def __init__(self, desc: List[str]):
        self.desc = [list(row) for row in desc]
        self.n_rows = len(self.desc)
        self.n_cols = len(self.desc[0])
        self.nS = self.n_rows * self.n_cols
        self.nA = 4  # 0:left,1:down,2:right,3:up
        self.start_state = None
        self.goal_state = None
        self.terminal_states: set[int] = set()
        for r in range(self.n_rows):
            for c in range(self.n_cols):
                s = r * self.n_cols + c
                cell = self.desc[r][c]
                if cell == 'S':
                    self.start_state = s
                if cell == 'G':
                    self.goal_state = s
                    self.terminal_states.add(s)
                if cell == 'H':
                    self.terminal_states.add(s)
        if self.start_state is None:
            raise ValueError("Map must contain a starting 'S' cell")
        if self.goal_state is None:
            raise ValueError("Map must contain a goal 'G' cell")
        # Precompute deterministic transitions
        self.P: List[List[Tuple[int, float, bool]]] = [
            [None for _ in range(self.nA)] for _ in range(self.nS)
        ]
        for s in range(self.nS):
            r, c = divmod(s, self.n_cols)
            for a in range(self.nA):
                # Terminal states stay in place
                if s in self.terminal_states:
                    reward = 1.0 if s == self.goal_state else 0.0
                    self.P[s][a] = (s, reward, True)
                    continue
                # Compute next row/col based on action
                nr, nc = r, c
                if a == 0:  # left
                    nc = max(c - 1, 0)
                elif a == 1:  # down
                    nr = min(r + 1, self.n_rows - 1)
                elif a == 2:  # right
                    nc = min(c + 1, self.n_cols - 1)
                elif a == 3:  # up
                    nr = max(r - 1, 0)
                ns = nr * self.n_cols + nc
                # Determine reward and done
                if ns in self.terminal_states:
                    reward = 1.0 if ns == self.goal_state else 0.0
                    done = True
                else:
                    reward = 0.0
                    done = False
                self.P[s][a] = (ns, reward, done)
        # Initialize state
        self._state = self.start_state
        self._done = False

    def reset(self) -> Tuple[int, dict]:
        """Reset the environment and return the initial state.

        Returns (state, info).  The info dict is empty for compatibility
        with gymnasium's API.
        """
        self._state = self.start_state
        self._done = False
        return self._state, {}

    def step(self, action: int) -> Tuple[int, float, bool, bool, dict]:
        """Take an action in the environment.

        Returns (next_state, reward, terminated, truncated, info).  In this
        deterministic environment there is no time limit so ``truncated`` is
        always False.  ``terminated`` is True when the agent reaches a hole
        or the goal.
        """
        if self._done:
            # Already terminated: stay in terminal state
            ns, reward, done = self.P[self._state][action]
            return ns, reward, True, False, {}
        ns, reward, done = self.P[self._state][action]
        self._state = ns
        self._done = done
        return ns, reward, done, False, {}

    @property
    def observation_space(self):
        class Space:
            def __init__(self, n):
                self.n = n
        return Space(self.nS)

    @property
    def action_space(self):
        class Space:
            def __init__(self, n):
                self.n = n
            def sample(self):
                return random.randrange(n)
        return Space(self.nA)


###############################################################################
# Neural network architecture
###############################################################################

class QNetwork(nn.Module):
    """A simple feedforward network that maps a one‑hot encoded state to Q values.

    The network expects input of shape (batch_size, nS) and outputs
    Q values of shape (batch_size, nA).  Two hidden layers with ReLU
    activations are used.  Keeping the network small encourages faster
    convergence on simple environments.
    """

    def __init__(self, nS: int, nA: int, hidden_dim: int = 128):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(nS, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, nA),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


###############################################################################
# Replay buffer for DQN/DDQN
###############################################################################

class ReplayBuffer:
    """A simple experience replay buffer for DQN/DDQN agents."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def add(self, state: int, action: int, reward: float, next_state: int, done: bool):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(states, dtype=torch.long),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(next_states, dtype=torch.long),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


###############################################################################
# Utility functions
###############################################################################

def one_hot(indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Return a one‑hot tensor given indices of shape (batch,)."""
    return torch.nn.functional.one_hot(indices, num_classes=num_classes).float()

def evaluate_policy(env: Any, Q_net: QNetwork, episodes: int = 5, device: str = "cpu",
                    max_steps: int | None = None) -> float:
    """
    Evaluate a given policy network by running greedy episodes in the provided
    environment.  The agent acts greedily with respect to ``Q_net`` and
    returns the proportion of episodes that end in a positive reward at
    termination.  This generic evaluator works with both custom FrozenLake
    environments and Gym/Gymnasium environments like Taxi‑v3.

    Parameters
    ----------
    env : Any
        The environment to evaluate in.  It must support the Gymnasium API
        for ``reset()`` and ``step()``.  Observation and action spaces
        should be discrete so that states can be one‑hot encoded.
    Q_net : QNetwork
        The trained network to evaluate.
    episodes : int
        Number of evaluation episodes to average over.
    device : str
        Device on which the network resides.
    max_steps : int | None
        Optional upper bound on the number of steps per episode.  When
        provided, evaluation episodes will truncate once this many steps
        have been taken without reaching a terminal state.

    Returns
    -------
    float
        Fraction of episodes that ended in a positive reward at termination.
    """
    successes = 0
    # Determine number of states and actions from the environment.  For
    # FrozenLakeEnvCustom, ``nS`` and ``nA`` are defined; for gym
    # environments, ``observation_space.n`` and ``action_space.n`` are used.
    nS = getattr(env, "nS", getattr(env.observation_space, "n", None))
    nA = getattr(env, "nA", getattr(env.action_space, "n", None))
    if nS is None or nA is None:
        raise ValueError("Environment must have discrete observation and action spaces")
    for _ in range(episodes):
        # Gymnasium returns (state, info); gym returns just state
        reset_out = env.reset()
        if isinstance(reset_out, tuple):
            state = reset_out[0]
        else:
            state = reset_out
        done = False
        steps = 0
        step_limit = max_steps if max_steps is not None else float("inf")
        while not done and steps < step_limit:
            # convert current state to one‑hot
            state_tensor = one_hot(torch.tensor([state], dtype=torch.long), nS).to(device)
            with torch.no_grad():
                q_vals = Q_net(state_tensor)
            action = int(torch.argmax(q_vals).item())
            # gymnasium returns terminated and truncated separately; gym returns done only
            step_out = env.step(action)
            if len(step_out) == 5:
                # (next_state, reward, terminated, truncated, info)
                next_state, reward, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                # (next_state, reward, done, info)
                next_state, reward, done, info = step_out
            state = next_state
            steps += 1
            if done and reward > 0:
                successes += 1
                break
    return successes / float(episodes)


###############################################################################
# Training functions for each algorithm
###############################################################################

def train_dqn(env: FrozenLakeEnvCustom, episodes: int, device: str = "cpu",
              gamma: float = 0.99, batch_size: int = 64,
              capacity: int = 50000, hidden_dim: int = 128,
              learning_rate: float = 1e-3, update_target_every: int = 1000,
              eps_start: float = 1.0, eps_end: float = 0.05, eps_decay: float = 0.995,
              log_interval: int | None = None, eval_episodes: int = 5,
              max_steps_per_episode: int | None = None):
    """Train a vanilla DQN agent on the given environment.

    Returns the average success rate over the last 100 episodes.

    Parameters
    ----------
    env: FrozenLakeEnvCustom
        The environment to train on.
    episodes: int
        Total number of episodes to train.
    device: str
        Device to run the computations on ('cpu' or 'cuda').
    gamma: float
        Discount factor.
    batch_size: int
        Mini‑batch size for experience replay.
    capacity: int
        Capacity of the replay buffer.
    hidden_dim: int
        Number of hidden units in each fully connected layer.
    learning_rate: float
        Learning rate for the optimizer.
    update_target_every: int
        Number of gradient steps between target network updates.
    eps_start, eps_end, eps_decay: float
        Parameters for the epsilon‑greedy schedule.
    max_steps_per_episode: int | None
        Optional cap on the number of environment steps per episode.  When set,
        episodes will truncate once this many steps have been taken without
        reaching a terminal state, preventing very long or infinite episodes.
    """
    # Determine number of states and actions from the environment.  Use
    # env.nS/nA if present; otherwise fallback to observation/action space
    try:
        nS = env.nS  # type: ignore[attr-defined]
        nA = env.nA  # type: ignore[attr-defined]
    except AttributeError:
        nS = env.observation_space.n  # type: ignore[assignment]
        nA = env.action_space.n  # type: ignore[assignment]
    Q = QNetwork(nS, nA, hidden_dim).to(device)
    Q_target = QNetwork(nS, nA, hidden_dim).to(device)
    Q_target.load_state_dict(Q.state_dict())
    optimizer = optim.Adam(Q.parameters(), lr=learning_rate)
    buffer = ReplayBuffer(capacity)
    epsilon = eps_start
    total_steps = 0
    success_history: List[int] = []
    # For logging: history of (episode_index, evaluation_success_rate)
    eval_history: List[tuple[int, float]] = []
    # Define a small negative step penalty to encourage shorter episodes.  This penalty
    # is subtracted from the reward at each timestep (including the terminal step),
    # shrinking but not nullifying the goal reward.  Using a tiny magnitude prevents
    # the shaping from dominating the sparse reward.  Adjust STEP_PENALTY as desired.
    STEP_PENALTY = -0.01
    for ep in range(episodes):
        # Reset environment; handle gymnasium vs gym return signature
        reset_out = env.reset()
        if isinstance(reset_out, tuple):
            state = reset_out[0]
        else:
            state = reset_out
        done = False
        # track if reached goal for success count
        reached_goal = False
        # step counter to allow early truncation if specified
        steps = 0
        step_limit = max_steps_per_episode if max_steps_per_episode is not None else float('inf')
        while not done:
            # epsilon‑greedy action
            if random.random() < epsilon:
                action = random.randrange(nA)
            else:
                # convert single state to one‑hot tensor
                state_tensor = one_hot(torch.tensor([state], dtype=torch.long), nS).to(device)
                with torch.no_grad():
                    q_vals = Q(state_tensor)
                action = int(torch.argmax(q_vals).item())
            # take step
            # Step in environment.  Gymnasium returns 5 values, gym returns 4.
            step_out = env.step(action)
            if len(step_out) == 5:
                next_state, reward, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                # gym returns (next_state, reward, done, info)
                next_state, reward, done, info = step_out
            # apply small step penalty to every step (including terminal)
            reward += STEP_PENALTY
            if done and reward > 0:
                reached_goal = True
            buffer.add(state, action, reward, next_state, done)
            state = next_state
            # learn
            if len(buffer) >= batch_size:
                states_b, actions_b, rewards_b, next_states_b, dones_b = buffer.sample(batch_size)
                # Move tensors to the correct device.  actions_b, rewards_b and dones_b
                # must be on the same device as the Q network outputs.  The one‑hot
                # encoding of states is created on CPU and then transferred to device.
                actions_b = actions_b.to(device)
                rewards_b = rewards_b.to(device)
                dones_b = dones_b.to(device)
                # convert states to one‑hot and transfer to device
                states_onehot = one_hot(states_b, nS).to(device)
                next_onehot = one_hot(next_states_b, nS).to(device)
                # Compute Q(s,a) and the TD target
                q_values = Q(states_onehot).gather(1, actions_b.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    max_next = Q_target(next_onehot).max(dim=1)[0]
                    targets = rewards_b + gamma * (1.0 - dones_b) * max_next
                loss = nn.functional.mse_loss(q_values, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_steps += 1
                # update target network
                if total_steps % update_target_every == 0:
                    Q_target.load_state_dict(Q.state_dict())
            # decay epsilon
            epsilon = max(eps_end, epsilon * eps_decay)
            # increment step counter and possibly truncate the episode
            steps += 1
            if steps >= step_limit:
                # truncate episode early
                done = True
                reached_goal = False
        # record success for the last 100 episodes
        # periodic evaluation logging
        if log_interval is not None and (ep + 1) % log_interval == 0:
            # evaluate the greedy policy with the same step cap to avoid infinite evaluation
            rate = evaluate_policy(env, Q, episodes=eval_episodes, device=device,
                                   max_steps=max_steps_per_episode)
            print(f"[DQN] Episode {ep+1}: evaluation success rate = {rate:.3f}")
            eval_history.append((ep + 1, rate))
        # accumulate success for final 100 episodes
        if ep >= episodes - 100:
            success_history.append(1 if reached_goal else 0)
    # compute final success rate
    final_rate = float(sum(success_history)) / max(len(success_history), 1)
    return final_rate, eval_history


def train_ddqn(env: FrozenLakeEnvCustom, episodes: int, device: str = "cpu",
               gamma: float = 0.99, batch_size: int = 64,
               capacity: int = 50000, hidden_dim: int = 128,
               learning_rate: float = 1e-3, update_target_every: int = 1000,
               eps_start: float = 1.0, eps_end: float = 0.05, eps_decay: float = 0.995,
               log_interval: int | None = None, eval_episodes: int = 5,
               max_steps_per_episode: int | None = None):
    """Train a Double DQN agent on the given environment.

    The parameters mirror those of ``train_dqn``.  The only difference
    is in how the target is computed: the online network selects the
    best next action, while the target network evaluates that action.
    Returns the average success rate over the last 100 episodes.

    Parameters
    ----------
    max_steps_per_episode: int | None
        Optional cap on the number of environment steps per episode.  When set,
        episodes will truncate once this many steps have been taken without
        reaching a terminal state, preventing very long or infinite episodes.
    """
    # Determine number of states and actions from the environment
    try:
        nS = env.nS  # type: ignore[attr-defined]
        nA = env.nA  # type: ignore[attr-defined]
    except AttributeError:
        nS = env.observation_space.n  # type: ignore[assignment]
        nA = env.action_space.n  # type: ignore[assignment]
    Q = QNetwork(nS, nA, hidden_dim).to(device)
    Q_target = QNetwork(nS, nA, hidden_dim).to(device)
    Q_target.load_state_dict(Q.state_dict())
    optimizer = optim.Adam(Q.parameters(), lr=learning_rate)
    buffer = ReplayBuffer(capacity)
    epsilon = eps_start
    total_steps = 0
    success_history: List[int] = []
    eval_history: List[tuple[int, float]] = []
    # Define a small negative step penalty similar to train_dqn.  This penalty
    # helps to discourage long, aimless trajectories by subtracting a tiny
    # constant from the reward at each step.  See STEP_PENALTY in train_dqn.
    STEP_PENALTY = -0.01
    for ep in range(episodes):
        # Reset environment; handle gymnasium vs gym return signature
        reset_out = env.reset()
        if isinstance(reset_out, tuple):
            state = reset_out[0]
        else:
            state = reset_out
        done = False
        reached_goal = False
        steps = 0
        step_limit = max_steps_per_episode if max_steps_per_episode is not None else float('inf')
        while not done:
            if random.random() < epsilon:
                action = random.randrange(nA)
            else:
                state_tensor = one_hot(torch.tensor([state], dtype=torch.long), nS).to(device)
                with torch.no_grad():
                    q_vals = Q(state_tensor)
                action = int(torch.argmax(q_vals).item())
            # Step in environment.  Gymnasium returns (ns, reward, terminated, truncated, info)
            # while gym returns (ns, reward, done, info).
            step_out = env.step(action)
            if len(step_out) == 5:
                next_state, reward, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                next_state, reward, done, info = step_out
            # apply step penalty
            reward += STEP_PENALTY
            if done and reward > 0:
                reached_goal = True
            buffer.add(state, action, reward, next_state, done)
            state = next_state
            # learning step
            if len(buffer) >= batch_size:
                states_b, actions_b, rewards_b, next_states_b, dones_b = buffer.sample(batch_size)
                # Move tensor components to the proper device.  actions_b, rewards_b
                # and dones_b must be on the same device as the network outputs.
                actions_b = actions_b.to(device)
                rewards_b = rewards_b.to(device)
                dones_b = dones_b.to(device)
                # Convert states to one‑hot and transfer to device
                states_onehot = one_hot(states_b, nS).to(device)
                next_onehot = one_hot(next_states_b, nS).to(device)
                # Q(s,a)
                q_values = Q(states_onehot).gather(1, actions_b.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    # Double DQN: use online network to select next action, target network to evaluate
                    next_action_online = Q(next_onehot).argmax(dim=1)
                    next_q_values = Q_target(next_onehot).gather(1, next_action_online.unsqueeze(1)).squeeze(1)
                    targets = rewards_b + gamma * (1.0 - dones_b) * next_q_values
                loss = nn.functional.mse_loss(q_values, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_steps += 1
                if total_steps % update_target_every == 0:
                    Q_target.load_state_dict(Q.state_dict())
            epsilon = max(eps_end, epsilon * eps_decay)
            # increment step counter and possibly truncate episode
            steps += 1
            if steps >= step_limit:
                done = True
                reached_goal = False
        # periodic evaluation logging
        if log_interval is not None and (ep + 1) % log_interval == 0:
            rate = evaluate_policy(env, Q, episodes=eval_episodes, device=device,
                                   max_steps=max_steps_per_episode)
            print(f"[DDQN] Episode {ep+1}: evaluation success rate = {rate:.3f}")
            eval_history.append((ep + 1, rate))
        if ep >= episodes - 100:
            success_history.append(1 if reached_goal else 0)
    return float(sum(success_history)) / max(len(success_history), 1), eval_history


def train_scrl(env: FrozenLakeEnvCustom, episodes: int, device: str = "cpu",
               batch_size: int = 64, capacity: int = 50000,
               hidden_dim: int = 128, Q_lr: float = 1e-3, R_lr: float = 1e-3,
               gamma_max: float = 0.99, anneal_fraction: float = 0.5,
               eps_start: float = 0.3, eps_end: float = 0.05,
               eps_decay: float = 0.995,
               log_interval: int | None = None, eval_episodes: int = 5,
               max_steps_per_episode: int | None = None):
    """Train the residual gradient agent with annealed target as defined in scRL.

    The ``scRL`` class is responsible for computing the mixed target and
    updating the Q network.  Here we manage the interaction with the
    environment, schedule ``zeta`` and ``gamma`` linearly over a fraction
    of the training episodes, and populate a replay buffer shared with scRL.

    Returns the average success rate over the last 100 episodes.

    Parameters
    ----------
    max_steps_per_episode: int | None, optional
        Maximum number of environment steps allowed per episode.  If set,
        episodes will be truncated once this many steps have been taken
        without reaching a terminal state, which prevents very long or
        infinite episodes during training and evaluation.
    """
    # Determine number of states and actions from the environment
    try:
        nS = env.nS  # type: ignore[attr-defined]
        nA = env.nA  # type: ignore[attr-defined]
    except AttributeError:
        nS = env.observation_space.n  # type: ignore[assignment]
        nA = env.action_space.n  # type: ignore[assignment]
    # Build a Q network with the same input size as DQN (one‑hot state)
    Q_net = QNetwork(nS, nA, hidden_dim).to(device)
    # Create scRL instance with Q_net; R_net will be copied internally
    agent = scRL(Q_net, Q_lr=Q_lr, R_lr=R_lr, device=device)
    agent.copy_R_to_Q()  # start Q from R
    # Initialise annealing parameters
    agent.zeta = 0.0
    agent.change_gamma(0.0, change_to=True)
    # Replay buffer for scRL stores one‑hot states
    buffer = scReplayBuffer(capacity, device)
    epsilon = eps_start
    success_history: List[int] = []
    eval_history: List[tuple[int, float]] = []
    # Determine number of episodes over which to anneal zeta and gamma
    T_anneal = int(anneal_fraction * episodes)
    T_anneal = max(T_anneal, 1)
    # Use the same small step penalty as other algorithms.  The negative
    # step reward is applied to every interaction so that long wandering
    # sequences are discouraged.  See STEP_PENALTY definition in train_dqn.
    STEP_PENALTY = -0.01
    for ep in range(episodes):
        # Compute annealing fraction for this episode
        frac = min((ep + 1) / T_anneal, 1.0)
        agent.zeta = frac
        agent.change_gamma(gamma_max * frac, change_to=True)
        # Reset environment; handle gymnasium vs gym return signature
        reset_out = env.reset()
        if isinstance(reset_out, tuple):
            state = reset_out[0]
        else:
            state = reset_out
        done = False
        reached_goal = False
        # step counter for truncation
        steps = 0
        step_limit = max_steps_per_episode if max_steps_per_episode is not None else float('inf')
        while not done:
            # Convert current discrete state to one‑hot numpy array
            state_onehot = np.eye(nS, dtype=np.float32)[state]
            if random.random() < epsilon:
                action = random.randrange(nA)
            else:
                state_tensor = torch.FloatTensor(state_onehot).unsqueeze(0).to(device)
                with torch.no_grad():
                    q_vals = agent.Q_net(state_tensor)
                action = int(torch.argmax(q_vals).item())
            # Step in environment.  Gymnasium returns (ns, reward, terminated, truncated, info)
            # while gym returns (ns, reward, done, info).
            step_out = env.step(action)
            if len(step_out) == 5:
                next_state, reward, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            else:
                next_state, reward, done, info = step_out
            # apply step penalty
            reward += STEP_PENALTY
            if done and reward > 0:
                reached_goal = True
            next_onehot = np.eye(nS, dtype=np.float32)[next_state]
            # Add transition with unit weight
            buffer.add(state_onehot, action, reward, next_onehot, done, 1.0)
            # Perform one gradient step on Q_net using the residual gradient target
            agent.train_Q_net(1, buffer, batch_size)
            # Decay epsilon
            epsilon = max(eps_end, epsilon * eps_decay)
            # Move to next state
            state = next_state
            # increment step counter and possibly truncate episode
            steps += 1
            if steps >= step_limit:
                done = True
                reached_goal = False
        # record success over last 100 episodes
        # periodic evaluation logging
        if log_interval is not None and (ep + 1) % log_interval == 0:
            # evaluate using greedy policy on agent.Q_net
            rate = evaluate_policy(env, agent.Q_net, episodes=eval_episodes, device=device,
                                   max_steps=max_steps_per_episode)
            print(f"[scRL] Episode {ep+1}: evaluation success rate = {rate:.3f}")
            eval_history.append((ep + 1, rate))
        if ep >= episodes - 100:
            success_history.append(1 if reached_goal else 0)
    return float(sum(success_history)) / max(len(success_history), 1), eval_history


###############################################################################
# Main experiment driver
###############################################################################

def main():
    """
    Entry point for running the experiment on the Taxi‑v3 environment.

    We instantiate the Gym/Gymnasium Taxi environment and train three
    agents—DQN, Double DQN, and our residual gradient (scRL) algorithm—on it.
    Because Taxi has a denser reward structure than FrozenLake, it can be
    solved in fewer episodes, making it a suitable pre‑experiment.  You can
    adjust the ``episode_counts`` list to run longer or shorter trainings.
    """
    # Create the Taxi environment.  If gymnasium is installed, this will
    # return a new-style environment; otherwise gym will supply the classic
    # API.  We intentionally omit ``render_mode`` to avoid rendering during
    # training.
    env = gym.make("Taxi-v3")  # type: ignore[call-arg]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Define episode counts for quick testing.  Adjust these to longer runs
    # (e.g. a few thousand) for a more thorough experiment.  Running very
    # long experiments may be slow without a GPU.
    episode_counts = [500]  # Example: run 500 episodes for each algorithm
    results = {}
    for episodes in episode_counts:
        print(f"\nTraining with {episodes} episodes on Taxi-v3 (device={device})")
        # Choose log interval: roughly 1/10 of total episodes, but at least 1
        log_interval = max(episodes // 10, 1)
        # Determine a reasonable step cap to prevent infinite episodes.  In Taxi,
        # episodes are naturally terminated upon successful dropoff or illegal
        # actions, but we still cap to avoid very long wandering.  Using twice
        # the number of states is a conservative upper bound.
        try:
            nS = env.observation_space.n  # type: ignore[attr-defined]
        except Exception:
            nS = getattr(env, "nS", None)
        max_steps = nS * 2 if nS is not None else 200
        # DQN
        dqn_rate, dqn_history = train_dqn(env, episodes, device=device, log_interval=log_interval,
                                          eval_episodes=5, max_steps_per_episode=max_steps)
        print(f"DQN final success rate: {dqn_rate * 100:.2f}%")
        # DDQN
        ddqn_rate, ddqn_history = train_ddqn(env, episodes, device=device, log_interval=log_interval,
                                              eval_episodes=5, max_steps_per_episode=max_steps)
        print(f"DDQN final success rate: {ddqn_rate * 100:.2f}%")
        # scRL (ours)
        scrl_rate, scrl_history = train_scrl(env, episodes, device=device, log_interval=log_interval,
                                              eval_episodes=5, max_steps_per_episode=max_steps)
        print(f"scRL final success rate: {scrl_rate * 100:.2f}%")
        results[episodes] = {
            "DQN": dqn_rate,
            "DDQN": ddqn_rate,
            "scRL": scrl_rate,
        }
        # Plot training progress for this episode count
        try:
            import matplotlib.pyplot as plt  # type: ignore
            plt.figure(figsize=(8, 5))
            if dqn_history:
                x = [ep for ep, _ in dqn_history]
                y = [rate for _, rate in dqn_history]
                plt.plot(x, y, label="DQN")
            if ddqn_history:
                x = [ep for ep, _ in ddqn_history]
                y = [rate for _, rate in ddqn_history]
                plt.plot(x, y, label="DDQN")
            if scrl_history:
                x = [ep for ep, _ in scrl_history]
                y = [rate for _, rate in scrl_history]
                plt.plot(x, y, label="scRL")
            plt.xlabel("Episode")
            plt.ylabel("Evaluation success rate")
            plt.title(f"Training progress over {episodes} episodes on Taxi-v3")
            plt.legend()
            plt.tight_layout()
            plot_filename = f"progress_{episodes}.png"
            plt.savefig(plot_filename)
            plt.close()
            print(f"Saved progress plot to {plot_filename}")
        except Exception as e:
            print(f"Could not create plot: {e}")
    # Summarise results
    print("\nSummary:")
    for episodes, rates in results.items():
        print(f"Episodes: {episodes}")
        for algo, rate in rates.items():
            print(f"  {algo}: {rate*100:.2f}% success over last 100 episodes")


if __name__ == "__main__":
    main()