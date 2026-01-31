"""
tabular_experiment_complex.py
=============================

This script extends the simple tabular Q‑learning experiment from
``tabular_experiment.py`` to handle **larger, more challenging grid
environments**.  In particular, it introduces support for arbitrary
FrozenLake maps via a ``map_desc`` argument to the environment
constructor and then runs the same suite of algorithms (baseline
Q‑learning, the proposed annealed‑target variant and two ablations)
on a predefined 8×8 FrozenLake map from Gymnasium's documentation.

Like the original script, this file is self‑contained and does not
depend on Gymnasium.  The environment logic, learning loop and
evaluation all live in this single file, making it easy to modify
maps or algorithm parameters.

To execute the experiment, simply run this module as a script:

    python tabular_experiment_complex.py

The code will print a summary of success rates across multiple
random seeds.  You can adjust the ``EPISODES`` and ``SEEDS``
constants near the bottom of the file to explore different
training lengths or random initialisations.
"""

from __future__ import annotations

import numpy as np

###############################################################################
# Environment definition
###############################################################################

class FrozenLakeEnv:
    """A FrozenLake‑like environment for arbitrary maps.

    Supports *slippery* dynamics: on every step, with probability
    ``slip_prob`` the agent's chosen action is replaced by a different
    random action (uniform over the other 3 actions). Set
    ``slip_prob=0.0`` for deterministic dynamics.

    The map is specified as a list of strings where each character
    represents a tile:

        'S' – starting position (exactly one in the map)
        'F' – frozen safe tile
        'H' – hole (terminates the episode with zero reward)
        'G' – goal (terminates the episode with reward 1)

    Movement actions are encoded as integers in ``[0, 3]`` and
    correspond to left, down, right and up respectively.  Attempting
    to move off the grid leaves the agent in the same state.
    """

    ACTIONS = {
        0: (0, -1),  # left
        1: (1, 0),   # down
        2: (0, 1),   # right
        3: (-1, 0),  # up
    }

    def __init__(self, map_desc: list[str], *, slip_prob: float = 0.0):
        assert map_desc, "map_desc must be a non‑empty list of strings"
        assert 0.0 <= slip_prob <= 1.0, "slip_prob must be in [0, 1]"
        self.MAP = map_desc
        self.slip_prob = float(slip_prob)
        self.n_rows = len(self.MAP)
        self.n_cols = len(self.MAP[0])
        for row in self.MAP:
            assert len(row) == self.n_cols, "All rows must be equal length"

        # Identify start, goal and terminal states
        self.nS = self.n_rows * self.n_cols
        self.nA = 4
        self.start_state: int | None = None
        self.goal_state: int | None = None
        self.terminal_states: set[int] = set()
        for r, row in enumerate(self.MAP):
            for c, cell in enumerate(row):
                idx = r * self.n_cols + c
                if cell == 'S':
                    self.start_state = idx
                if cell == 'G':
                    self.goal_state = idx
                    self.terminal_states.add(idx)
                if cell == 'H':
                    self.terminal_states.add(idx)
        assert self.start_state is not None, "Map must contain a start tile 'S'"
        assert self.goal_state is not None, "Map must contain a goal tile 'G'"

        # Precompute transitions for each state and action
        self.P = np.empty((self.nS, self.nA), dtype=object)
        for s in range(self.nS):
            for a in range(self.nA):
                self.P[s, a] = self._compute_transition(s, a)
        self._state = self.start_state
        self._done = False
        # RNG used for slip sampling (can be overridden via reset(rng=...)).
        self._rng: np.random.Generator = np.random.default_rng()

    def _compute_transition(self, s: int, a: int):
        """Return (next_state, reward, done) for state s and action a."""
        if s in self.terminal_states:
            # Stay in terminal state if already there
            reward = 1.0 if s == self.goal_state else 0.0
            return (s, reward, True)
        row, col = divmod(s, self.n_cols)
        dr, dc = self.ACTIONS[a]
        r2 = min(max(row + dr, 0), self.n_rows - 1)
        c2 = min(max(col + dc, 0), self.n_cols - 1)
        next_state = r2 * self.n_cols + c2
        cell = self.MAP[r2][c2]
        if cell == 'H':
            return (next_state, 0.0, True)
        if cell == 'G':
            return (next_state, 1.0, True)
        return (next_state, 0.0, False)

    def reset(self, *, seed: int | None = None, rng: np.random.Generator | None = None):
        """Reset to the start state.

        If ``rng`` is provided, it will be used for stochastic transitions
        (slip sampling). Otherwise, if ``seed`` is provided, a new RNG is
        created from that seed.
        """
        if rng is not None:
            self._rng = rng
        elif seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = self.start_state  # type: ignore[assignment]
        self._done = False
        return self._state

    def step(self, action: int):
        if self._done:
            # Already terminated; keep state and return zero reward to avoid accidental reward leakage.
            return self._state, 0.0, True, False, {}

        # Slippery dynamics: with probability slip_prob, execute a different random action.
        if self.slip_prob > 0.0 and self._rng.random() < self.slip_prob:
            # Choose uniformly among the other 3 actions.
            other_actions = [a for a in range(self.nA) if a != action]
            action = int(self._rng.choice(other_actions))

        next_state, reward, done = self.P[self._state, action]
        self._state = next_state
        self._done = done
        return next_state, reward, done, False, {}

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
        return Space(self.nA)

###############################################################################
# RL experiment logic
###############################################################################

def linear_anneal(t: int, T: int, maxv: float) -> float:
    """Linearly anneal from 0 up to ``maxv`` over ``T`` steps."""
    return maxv * min(1.0, t / float(T))


def run_episode(env: FrozenLakeEnv, Q: np.ndarray, algo: str, episode: int,
                T_anneal: int, alpha: float, eps: float, eps_end: float,
                eps_decay: float, gamma_max: float, R: np.ndarray,
                rng: np.random.Generator,
                max_steps: int | None = None) -> tuple[float, float, float]:
    """Execute one episode and update the Q table.

    Parameters
    ----------
    env : FrozenLakeEnv
        The environment in which the episode takes place.
    Q : np.ndarray
        The current Q‑value table.
    algo : str
        The algorithm variant ("baseline", "ours", etc.).
    episode : int
        The current episode number (starting from 1).
    T_anneal : int
        Number of episodes over which to anneal parameters for "ours".
    alpha : float
        Learning rate.
    eps : float
        Current epsilon for epsilon‑greedy exploration.
    eps_end : float
        Minimum epsilon allowed.
    eps_decay : float
        Factor to decay epsilon each episode.
    gamma_max : float
        Final discount factor for the Q‑learning target.
    R : np.ndarray
        Random base table used by the annealed‑target variant.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    total_reward : float
        Sum of rewards collected in this episode.
    next_eps : float
        Updated epsilon after decay.
    success : float
        Indicator (1 or 0) signalling if the goal was reached.
    """
    # Use the same RNG as the agent so environment stochasticity is reproducible per seed.
    state = env.reset(rng=rng)
    done = False
    total_reward = 0.0
    success = 0.0
    steps = 0
    while not done and (max_steps is None or steps < max_steps):
        # epsilon‑greedy action selection
        if rng.random() < eps:
            action = rng.integers(env.nA)
        else:
            action = int(np.argmax(Q[state]))
        next_state, reward, done, _, _ = env.step(action)
        total_reward += reward
        # compute target depending on algorithm
        if algo == "baseline":
            zeta = 1.0
            gamma = gamma_max
            target = reward + (gamma * np.max(Q[next_state]) if not done else 0.0)
        elif algo == "ours":
            zeta = linear_anneal(episode, T_anneal, 1.0)
            gamma = linear_anneal(episode, T_anneal, gamma_max)
            bootstrap = np.max(Q[next_state]) if not done else 0.0
            target = (1.0 - zeta) * R[state, action] + zeta * (reward + gamma * bootstrap)
        elif algo == "ablation_anneal_noR":
            zeta = 1.0
            gamma = linear_anneal(episode, T_anneal, gamma_max)
            target = reward + (gamma * np.max(Q[next_state]) if not done else 0.0)
        elif algo == "ablation_R_noanneal":
            # Constant mixing of the random base R (no annealing).
            # This isolates the effect of including R in the target.
            zeta_const = 0.3
            zeta = zeta_const
            gamma = gamma_max
            bootstrap = np.max(Q[next_state]) if not done else 0.0
            target = (1.0 - zeta) * R[state, action] + zeta * (reward + gamma * bootstrap)
        else:
            raise ValueError(f"Unknown algorithm {algo}")
        # Q update
        Q[state, action] += alpha * (target - Q[state, action])
        state = next_state
        steps += 1
        if done and reward > 0:
            success = 1.0
    # decay epsilon for next episode
    eps = max(eps_end, eps * eps_decay)
    return total_reward, eps, success


def run_experiment(env: FrozenLakeEnv, algo: str, episodes: int, seeds: list[int],
                   T_anneal: int, alpha: float, eps_start: float,
                   eps_end: float, eps_decay: float, gamma_max: float,
                   R_scale: float, eps_start_ours: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Run a single algorithm across multiple seeds and return statistics.

    This function collects success rates over a sliding window of
    100 episodes for each seed and computes the mean and standard
    deviation across seeds.  You can supply a lower initial
    epsilon for the "ours" algorithm via ``eps_start_ours`` to
    reflect that its randomness comes primarily from the annealed
    random base ``R`` rather than from epsilon‑greedy exploration.
    """
    curves = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        Q = np.zeros((env.nS, env.nA), dtype=np.float64)
        # random base table
        R_table = rng.normal(loc=0.0, scale=R_scale, size=(env.nS, env.nA))
        if algo in ["ours", "ablation_R_noanneal"]:
            Q[:, :] = R_table
        eps = eps_start_ours if algo == "ours" and eps_start_ours is not None else eps_start
        success_hist: list[float] = []
        success_curve: list[float] = []
        for ep in range(1, episodes + 1):
            _, eps, success = run_episode(env, Q, algo, ep, T_anneal, alpha,
                                          eps, eps_end, eps_decay, gamma_max,
                                          R_table, rng,
                                          max_steps=env.nS * 4)
            success_hist.append(success)
            if ep % 100 == 0:
                window = success_hist[-100:]
                success_curve.append(float(np.mean(window)))
        curves.append(np.array(success_curve))
    curves = np.stack(curves, axis=0)
    mean = curves.mean(axis=0)
    std = curves.std(axis=0)
    return mean, std


def main() -> None:
    # 8×8 FrozenLake map from Gymnasium documentation
    lake_16x16 = [
        "SFFFFFFFFFFFFFFF",
        "HHHHHHHHHHHHHHHF",
        "FFFFFFFFFFFFFFHF",
        "FHHHHHHHHHHHHHHF",
        "FHFFFFFFFFFFFFFF",
        "FHFHHHHHHHHHHHHF",
        "FHFFFFFFFFFFFFFF",
        "FHFHHHHHHHHHHHHF",
        "FHFFFFFFFFFFFFFF",
        "FHFHHHHHHHHHHHHF",
        "FHFFFFFFFFFFFFFF",
        "FHFHHHHHHHHHHHHF",
        "FHFFFFFFFFFFFFFF",
        "FHHHHHHHHHHHHHHF",
        "FFFFFFFFFFFFFFHF",
        "FHHHHHHHHHHHHHFG",
    ]

    # Make the lake slippery: 0.3 probability to slip each step.
    env = FrozenLakeEnv(lake_16x16, slip_prob=0.3)
    # Hyperparameters
    EPISODES = 10000   # reduce episodes further for a quick demonstration
    T_ANNEAL = 5000  # annealing period adjusted proportionally
    ALPHA = 0.2
    EPS_START = 1.0
    EPS_END = 0.05
    EPS_DECAY = 0.995
    GAMMA_MAX = 0.99
    R_SCALE = 0.1
    SEEDS = [123,234]  # fewer seeds to reduce computation time
    ALGOS = ["baseline", "ours", "ablation_anneal_noR", "ablation_R_noanneal"]
    # Custom lower epsilon for our algorithm – set to 0.3 by default
    EPS_START_OURS = 0.3
    print(f"Running tabular experiments on a {env.n_rows}x{env.n_cols} deterministic FrozenLake")
    print(f"Algorithms: {ALGOS}")
    print(f"Seeds: {SEEDS}\n")
    for algo in ALGOS:
        mean, std = run_experiment(env, algo, EPISODES, SEEDS, T_ANNEAL, ALPHA,
                                    EPS_START, EPS_END, EPS_DECAY, GAMMA_MAX,
                                    R_SCALE, eps_start_ours=EPS_START_OURS)
        final_mean = mean[-1] if len(mean) > 0 else 0.0
        final_std = std[-1] if len(std) > 0 else 0.0
        print(f"Algorithm: {algo}")
        print(f"Final success rate over last 100 episodes: {final_mean*100:.2f}% ± {final_std*100:.2f}%")
        print("Success curve (per 100 episodes):")
        print(list(np.round(mean, 4)))
        print()


if __name__ == "__main__":
    main()