#!/usr/bin/env python
"""
Script to compare the proposed scRL algorithm against DQN and SARSA baselines
on the MiniGrid KeyCorridor environment.  This file can be executed directly
from the command line.  It logs training progress to a CSV file and saves
plots of the average reward, success rate and scRL training loss over time.

Usage example:

```
python keycorridor_experiment.py \
    --env-id MiniGrid-KeyCorridorS3R1-v0 \
    --episodes 1000 \
    --eval-interval 50 \
    --seeds 0 1 2 \
    --buffer-size 10000 \
    --batch-size 64 \
    --lr 1e-3 
```

The hyper‑parameters such as the number of episodes, learning rate and
annealing schedule can all be modified via the command line.  The
script outputs a CSV file containing the evaluation statistics and
plots of the reward and success curves.
"""

import argparse
import csv
import datetime
import os
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    # Prefer gymnasium if available
    import gymnasium as gym
except ImportError:
    import gym

try:
    # We prefer image observations for CNN-based agents.
    # ImgObsWrapper converts the default dict obs to a single image Box.
    from minigrid.wrappers import ImgObsWrapper
except ImportError:
    # If minigrid is not installed, the script will not run.
    ImgObsWrapper = None  # type: ignore

# scRL implementation imported from a local file
from scRL import scRL, ReplayBuffer  # type: ignore


class ConvFCQNet(nn.Module):
    """One Conv layer + MLP head Q-network.

    Designed for MiniGrid image observations (H,W,C) where H=W=7 and C=3.
    We transpose to (C,H,W) during preprocessing.
    """

    def __init__(
        self,
        in_channels: int,
        action_dim: int,
        conv_channels: int = 32,
        conv_kernel: int = 2,
        hidden_dims: List[int] | None = None,
        in_h: int = 7,
        in_w: int = 7,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, conv_channels, kernel_size=conv_kernel, stride=1),
            nn.ReLU(),
        )
        # Compute flattened dim
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, in_h, in_w)
            n_flat = int(self.conv(dummy).view(1, -1).shape[1])
        layers: List[nn.Module] = []
        dims = [n_flat] + list(hidden_dims)
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(dims[-1], action_dim))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,C,H,W) or (C,H,W)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        z = self.conv(x)
        z = z.flatten(1)
        return self.head(z)


def preprocess_obs(obs) -> np.ndarray:
    """Convert MiniGrid obs to float32 CHW in [0,1]."""
    # If dict obs, take image
    if isinstance(obs, dict) and "image" in obs:
        obs_img = obs["image"]
    else:
        obs_img = obs
    # Ensure HWC
    arr = np.asarray(obs_img)
    if arr.ndim == 3 and arr.shape[-1] in (1, 3):
        arr = arr.transpose(2, 0, 1)  # CHW
    arr = arr.astype(np.float32) / 255.0
    return arr


class SarsaAgent:
    """Simple SARSA agent with a neural network function approximator."""

    def __init__(
        self,
        input_shape_chw: tuple[int, int, int],
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        device: str = "cpu",
    ):
        c, h, w = input_shape_chw
        self.q_net = ConvFCQNet(c, action_dim, hidden_dims=[256, 256], in_h=h, in_w=w).to(device)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.gamma = gamma
        self.eps = epsilon_start
        self.eps_end = epsilon_end
        self.eps_decay = epsilon_decay
        self.device = device

    def select_action(self, state: np.ndarray, action_space) -> int:
        """Choose an action ε‑greedily."""
        if random.random() < self.eps:
            return action_space.sample()
        s_tensor = torch.tensor(state, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            q = self.q_net(s_tensor)
            return int(torch.argmax(q).item())

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        next_action: int,
        done: bool,
    ) -> float:
        """Perform one SARSA update step."""
        s_tensor = torch.tensor(state, dtype=torch.float32).to(self.device)
        ns_tensor = torch.tensor(next_state, dtype=torch.float32).to(self.device)
        q_sa = self.q_net(s_tensor)[0, action]
        with torch.no_grad():
            q_next = 0.0 if done else self.q_net(ns_tensor)[0, next_action]
        target = reward + self.gamma * q_next
        loss = (q_sa - target).pow(2)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        # Epsilon decay
        if self.eps > self.eps_end:
            self.eps *= self.eps_decay
        return float(loss.item())


def make_env(env_id: str, seed: int):
    """Create the MiniGrid environment.

    We wrap with ImgObsWrapper so the observation becomes an image Box.
    """
    env = gym.make(env_id)
    if ImgObsWrapper is not None:
        env = ImgObsWrapper(env)
    # Seed environment and action space
    if hasattr(env, "reset"):
        try:
            env.reset(seed=seed)
        except TypeError:
            # Some older Gym versions use env.seed
            env.seed(seed)
    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)
    return env


def evaluate_agent(env, agent, n_eval_episodes: int = 10, alg: str = "scRL"):
    """Run a few episodes to estimate the average reward and success rate."""
    rewards: List[float] = []
    successes = 0
    for _ in range(n_eval_episodes):
        obs, info = env.reset()
        obs = preprocess_obs(obs)
        done = False
        total = 0.0
        while not done:
            if alg == "scRL":
                # scRL uses Q_net
                s_tensor = torch.tensor(obs, dtype=torch.float32).to(agent.device)
                with torch.no_grad():
                    action = int(torch.argmax(agent.Q_net(s_tensor)).item())
            elif alg == "SARSA":
                s_tensor = torch.tensor(obs, dtype=torch.float32).to(agent.device)
                with torch.no_grad():
                    action = int(torch.argmax(agent.q_net(s_tensor)).item())
            else:  # DQN baseline from SB3
                action, _ = agent.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            obs = preprocess_obs(obs)
            total += float(reward)
            if done or truncated:
                break
        rewards.append(total)
        # In MiniGrid, a positive reward signifies success
        if total > 0:
            successes += 1
    avg_reward = float(np.mean(rewards))
    std_reward = float(np.std(rewards))
    success_rate = successes / float(n_eval_episodes)
    return avg_reward, std_reward, success_rate


def train_scRL(args, seed: int, results: List[Dict], losses: List[Dict]):
    """Train the scRL agent and record evaluation statistics."""
    env = make_env(args.env_id, seed)
    # Observation is an image (H,W,C). We'll store CHW.
    obs_shape = env.observation_space.shape  # HWC
    if len(obs_shape) != 3:
        raise ValueError(f"Expected image obs with shape (H,W,C), got {obs_shape}")
    h, w, c = obs_shape
    action_dim = env.action_space.n
    q_net = ConvFCQNet(c, action_dim, conv_channels=args.conv_channels, conv_kernel=args.conv_kernel,
                      hidden_dims=args.hidden_dims, in_h=h, in_w=w).to(args.device)
    agent = scRL(q_net, Q_lr=args.lr, R_lr=args.lr, device=args.device)
    # Initialize Q_net from R_net
    agent.copy_R_to_Q()
    buffer = ReplayBuffer(args.buffer_size, device=args.device)
    # Exploration epsilon for data collection
    eps = args.epsilon_start
    # Determine episode length for progress reporting
    max_steps_per_episode = getattr(env.env, "max_steps", 100)
    # Main training loop
    for ep in range(1, args.episodes + 1):
        obs, info = env.reset()
        obs = preprocess_obs(obs)
        done = False
        total_reward = 0.0
        while not done:
            # ε‑greedy exploration over current Q network
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                s_tensor = torch.tensor(obs, dtype=torch.float32).to(args.device)
                with torch.no_grad():
                    action = int(torch.argmax(agent.Q_net(s_tensor)).item())
            next_obs, reward, done, truncated, info = env.step(action)
            next_obs = preprocess_obs(next_obs)
            episode_done = bool(done or truncated)
            buffer.add(obs, action, float(reward), next_obs, episode_done, weight=1.0)
            total_reward += float(reward)
            obs = next_obs
            # Update scRL whenever enough samples are available
            if len(buffer) >= args.batch_size:
                loss = agent.train_Q_net(args.train_steps, buffer, args.batch_size)
                losses.append({"algorithm": "scRL", "seed": seed, "episode": ep, "loss": loss})
        # Update ε for exploration
        if eps > args.epsilon_end:
            eps *= args.epsilon_decay
        # Linearly anneal γ and ζ
        if args.episodes_anneal > 0:
            frac = min(1.0, ep / float(args.episodes_anneal))
            agent.gamma = args.gamma_start + frac * (args.gamma_end - args.gamma_start)
            agent.zeta = args.zeta_start + frac * (args.zeta_end - args.zeta_start)
        # Periodic evaluation
        if ep % args.eval_interval == 0:
            avg_r, std_r, success_rate = evaluate_agent(env, agent, n_eval_episodes=args.eval_episodes, alg="scRL")
            results.append(
                {
                    "algorithm": "scRL",
                    "seed": seed,
                    "episode": ep,
                    "avg_reward": avg_r,
                    "std_reward": std_r,
                    "success_rate": success_rate,
                }
            )
            print(f"[scRL] Seed {seed} Episode {ep}: avg_reward={avg_r:.3f}, success_rate={success_rate:.3f}")
    env.close()
    return agent


def train_sarsa(args, seed: int, results: List[Dict], losses: List[Dict]):
    """Train the SARSA agent and record evaluation statistics."""
    env = make_env(args.env_id, seed)
    obs_shape = env.observation_space.shape  # HWC
    if len(obs_shape) != 3:
        raise ValueError(f"Expected image obs with shape (H,W,C), got {obs_shape}")
    h, w, c = obs_shape
    input_shape_chw = (c, h, w)
    action_dim = env.action_space.n
    agent = SarsaAgent(
        input_shape_chw,
        action_dim,
        lr=args.lr,
        gamma=args.sarsa_gamma,
        epsilon_start=args.sarsa_epsilon_start,
        epsilon_end=args.sarsa_epsilon_end,
        epsilon_decay=args.sarsa_epsilon_decay,
        device=args.device,
    )
    # Training loop
    for ep in range(1, args.episodes + 1):
        obs, info = env.reset()
        obs = preprocess_obs(obs)
        done = False
        # Choose the initial action
        action = agent.select_action(obs, env.action_space)
        total_reward = 0.0
        while not done:
            next_obs, reward, done, truncated, info = env.step(action)
            next_obs = preprocess_obs(next_obs)
            # Choose next action
            next_action = agent.select_action(next_obs, env.action_space)
            # Perform SARSA update
            loss = agent.update(obs, action, float(reward), next_obs, next_action, bool(done or truncated))
            losses.append({"algorithm": "SARSA", "seed": seed, "episode": ep, "loss": loss})
            total_reward += float(reward)
            obs = next_obs
            action = next_action
            if done or truncated:
                break
        # Periodic evaluation
        if ep % args.eval_interval == 0:
            avg_r, std_r, success_rate = evaluate_agent(env, agent, n_eval_episodes=args.eval_episodes, alg="SARSA")
            results.append(
                {
                    "algorithm": "SARSA",
                    "seed": seed,
                    "episode": ep,
                    "avg_reward": avg_r,
                    "std_reward": std_r,
                    "success_rate": success_rate,
                }
            )
            print(f"[SARSA] Seed {seed} Episode {ep}: avg_reward={avg_r:.3f}, success_rate={success_rate:.3f}")
    env.close()
    return agent


def train_dqn(args, seed: int, results: List[Dict]):
    """Train a DQN agent using Stable Baselines3 and record evaluation statistics."""
    env = make_env(args.env_id, seed)
    try:
        from stable_baselines3 import DQN
        from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
    except ImportError as err:
        raise ImportError("stable_baselines3 must be installed to run the DQN baseline") from err
    # SB3 expects a vectorised environment
    vec_env = DummyVecEnv([lambda: env])
    # SB3 CNN policies expect channel-first images.
    vec_env = VecTransposeImage(vec_env)
    total_timesteps = args.episodes * getattr(env.env, "max_steps", 100)
    # Configure DQN hyperparameters.  exploration_fraction and eps values
    # determine how the ε value decays over time internally.
    model = DQN(
        "CnnPolicy",
        vec_env,
        learning_rate=args.lr,
        gamma=args.dqn_gamma,
        batch_size=args.batch_size,
        learning_starts=1000,
        target_update_interval=args.target_update_interval,
        train_freq=(1, "step"),
        exploration_fraction=args.dqn_exploration_fraction,
        exploration_initial_eps=args.dqn_exploration_initial_eps,
        exploration_final_eps=args.dqn_exploration_final_eps,
        seed=seed,
        verbose=0,
    )
    # Evaluate periodically by slicing the total training into chunks
    # The number of evaluation checkpoints is episodes/eval_interval
    n_evals = max(1, args.episodes // args.eval_interval)
    timesteps_per_eval = total_timesteps // n_evals
    timesteps_done = 0
    for eval_idx in range(1, n_evals + 1):
        next_timesteps = timesteps_per_eval
        # Train the model for a chunk of timesteps
        model.learn(total_timesteps=next_timesteps, reset_num_timesteps=False, progress_bar=False)
        timesteps_done += next_timesteps
        # Evaluate the model
        avg_r, std_r, success_rate = evaluate_agent(env, model, n_eval_episodes=args.eval_episodes, alg="DQN")
        results.append(
            {
                "algorithm": "DQN",
                "seed": seed,
                "timesteps": timesteps_done,
                "avg_reward": avg_r,
                "std_reward": std_r,
                "success_rate": success_rate,
            }
        )
        print(f"[DQN] Seed {seed} timesteps {timesteps_done}: avg_reward={avg_r:.3f}, success_rate={success_rate:.3f}")
    env.close()
    return model


def save_csv(results: List[Dict], filepath: str) -> None:
    """Write a list of result dictionaries to a CSV file."""
    if not results:
        return
    keys = list(results[0].keys())
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def plot_results(results: List[Dict], losses: List[Dict], out_dir: str) -> None:
    """Generate plots of average reward, success rate and scRL loss."""
    import matplotlib.pyplot as plt  # Lazy import to avoid requiring matplotlib when not plotting
    # Organise results by algorithm
    algo_res: Dict[str, List[Dict]] = {}
    for row in results:
        algo = row["algorithm"]
        algo_res.setdefault(algo, []).append(row)
    # Plot average reward
    plt.figure()
    for algo, rows in algo_res.items():
        if "episode" in rows[0]:
            x = [r["episode"] for r in rows]
        else:
            x = [r["timesteps"] for r in rows]
        y = [r["avg_reward"] for r in rows]
        plt.plot(x, y, label=f"{algo} avg_reward")
    plt.xlabel("Episode" if any("episode" in r for r in results) else "Timesteps")
    plt.ylabel("Average reward")
    plt.title("Average reward during training")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "avg_reward_curve.png"))
    plt.close()
    # Plot success rate
    plt.figure()
    for algo, rows in algo_res.items():
        if "success_rate" not in rows[0]:
            continue
        if "episode" in rows[0]:
            x = [r["episode"] for r in rows]
        else:
            x = [r["timesteps"] for r in rows]
        y = [r["success_rate"] for r in rows]
        plt.plot(x, y, label=f"{algo} success_rate")
    plt.xlabel("Episode" if any("episode" in r for r in results) else "Timesteps")
    plt.ylabel("Success rate")
    plt.title("Success rate during training")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "success_rate_curve.png"))
    plt.close()
    # Plot scRL loss if available
    scrl_losses = [row for row in losses if row["algorithm"] == "scRL"]
    if scrl_losses:
        plt.figure()
        x = [row["episode"] for row in scrl_losses]
        y = [row["loss"] for row in scrl_losses]
        plt.plot(x, y, label="scRL loss")
        plt.xlabel("Episode")
        plt.ylabel("Loss")
        plt.title("scRL training loss")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(out_dir, "scRL_loss_curve.png"))
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare scRL, DQN and SARSA on MiniGrid KeyCorridor"
    )
    parser.add_argument("--env-id", type=str, default="MiniGrid-KeyCorridorS3R1-v0", help="Environment id")
    parser.add_argument("--episodes", type=int, default=500, help="Total number of training episodes per algorithm")
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=50,
        help="Evaluate every N episodes (for scRL/SARSA) or fraction of timesteps (for DQN)",
    )
    parser.add_argument("--eval-episodes", type=int, default=10, help="Number of episodes for evaluation")
    parser.add_argument(
        "--seeds", type=int, nargs="*", default=[0], help="List of random seeds to run"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for all networks")
    parser.add_argument("--buffer-size", type=int, default=10000, help="Experience replay buffer size for scRL")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini‑batch size for scRL and DQN")
    parser.add_argument("--train-steps", type=int, default=1, help="Gradient steps per environment step for scRL")
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="*",
        default=[256, 256],
        help="Hidden layer sizes for the MLP Q networks",
    )
    parser.add_argument("--conv-channels", type=int, default=32, help="Conv output channels (single conv layer)")
    parser.add_argument("--conv-kernel", type=int, default=2, help="Conv kernel size (single conv layer)")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run the networks on")
    # Annealing schedule for scRL
    parser.add_argument("--gamma-start", type=float, default=0.0, help="Initial gamma value for scRL")
    parser.add_argument("--gamma-end", type=float, default=0.99, help="Final gamma value for scRL")
    parser.add_argument("--zeta-start", type=float, default=0.0, help="Initial zeta value for scRL")
    parser.add_argument("--zeta-end", type=float, default=1.0, help="Final zeta value for scRL")
    parser.add_argument(
        "--episodes-anneal",
        type=int,
        default=250,
        help="Number of episodes over which to linearly anneal gamma and zeta",
    )
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Initial ε for scRL exploration")
    parser.add_argument("--epsilon-end", type=float, default=0.1, help="Final ε for scRL exploration")
    parser.add_argument(
        "--epsilon-decay", type=float, default=0.995, help="Decay rate for scRL ε"
    )
    # SARSA specific parameters
    parser.add_argument("--sarsa-gamma", type=float, default=0.99, help="Discount factor for SARSA")
    parser.add_argument("--sarsa-epsilon-start", type=float, default=1.0, help="Initial ε for SARSA exploration")
    parser.add_argument("--sarsa-epsilon-end", type=float, default=0.1, help="Final ε for SARSA exploration")
    parser.add_argument(
        "--sarsa-epsilon-decay", type=float, default=0.995, help="Decay rate for SARSA ε"
    )
    # DQN specific parameters
    parser.add_argument("--dqn-gamma", type=float, default=0.99, help="Discount factor for DQN")
    parser.add_argument(
        "--target-update-interval", type=int, default=1000, help="Target network update frequency for DQN"
    )
    parser.add_argument(
        "--dqn-exploration-fraction",
        type=float,
        default=0.1,
        help="Fraction of total timesteps over which exploration rate is annealed for DQN",
    )
    parser.add_argument(
        "--dqn-exploration-initial-eps", type=float, default=1.0, help="Initial exploration ε for DQN"
    )
    parser.add_argument(
        "--dqn-exploration-final-eps", type=float, default=0.05, help="Final exploration ε for DQN"
    )
    args = parser.parse_args()
    # Prepare output directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("results", timestamp)
    os.makedirs(out_dir, exist_ok=True)
    # Containers for logs
    results: List[Dict] = []
    losses: List[Dict] = []
    # Iterate over seeds
    for seed in args.seeds:
        # Set random seeds for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        # Train scRL
        print(f"Training scRL (seed={seed})")
        train_scRL(args, seed, results, losses)
        # Train SARSA
        print(f"Training SARSA (seed={seed})")
        train_sarsa(args, seed, results, losses)
        # Train DQN (requires stable_baselines3)
        print(f"Training DQN (seed={seed})")
        train_dqn(args, seed, results)
    # Save results to CSV
    csv_path = os.path.join(out_dir, "training_results.csv")
    save_csv(results, csv_path)
    # Generate plots
    plot_results(results, losses, out_dir)
    print(f"Training complete. Results saved to {out_dir}")


if __name__ == "__main__":
    main()