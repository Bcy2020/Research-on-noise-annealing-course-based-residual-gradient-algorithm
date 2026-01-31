"""keycorridor_s3r1_tabular.py
================================

Tabular RL experiments on **MiniGrid-KeyCorridorS3R1-v0** using a compact,
interpretable *state abstraction (Tier A)*.

Why this file exists
--------------------
You said your compute is limited, so instead of training big CNN policies on
pixel observations, we build a small discrete state space and run tabular
Q-learning variants (baseline + your annealed-target algorithm + ablations).

Dependencies
------------
    pip install gymnasium minigrid numpy

State abstraction (Tier A)
--------------------------
We encode each environment state as:
    (room_id, phase, agent_dir)

Where:
  - room_id in {0,1,2} for S3R1 (num_cols=3, num_rows=1)
  - phase in {0,1,2}
      0: no key yet
      1: has key but the (locked) door is not open
      2: locked door is open
  - agent_dir in {0,1,2,3}

This yields at most 3*3*4 = 36 discrete states.

Algorithms
----------
baseline:
  Q-learning target: r + gamma_max * max_a' Q(s',a')

ours:
  y = (1-zeta_t) * R(s,a) + zeta_t * (r + gamma_t * max_a' Q(s',a'))
  with zeta_t, gamma_t linearly annealed from 0 to 1 / gamma_max over
  T_anneal steps.

ablation_anneal_noR:
  anneal gamma_t, but no R mixing (zeta=1)

ablation_R_noanneal:
  constant mixing of R with a fixed zeta_const, no annealing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Optional parallelism
# ---------------------------------------------------------------------------
# Gym / MiniGrid environments are not picklable; for multiprocessing we create
# envs inside each worker process. The worker wrapper must live at module scope
# to be picklable on Windows (spawn).
from typing import Any

def _train_one_seed_worker(kwargs: dict[str, Any]):
    """Multiprocessing worker wrapper around `train_one_seed`."""
    return train_one_seed(**kwargs)



def _lazy_import_env():
    """Import gymnasium/minigrid lazily so importing this module doesn't fail
    if the user hasn't installed deps yet."""
    import gymnasium as gym  # type: ignore
    import minigrid  # noqa: F401  # type: ignore
    return gym


@dataclass
class Schedules:
    """Annealing schedules defined over *environment interaction steps*."""

    T_anneal: int
    gamma_max: float
    zeta_max: float = 1.0

    def gamma(self, t: int) -> float:
        if self.T_anneal <= 0:
            return self.gamma_max
        return self.gamma_max * min(1.0, t / float(self.T_anneal))

    def zeta(self, t: int) -> float:
        if self.T_anneal <= 0:
            return self.zeta_max
        return self.zeta_max * min(1.0, t / float(self.T_anneal))


@dataclass
class EpsSchedule:
    """Epsilon schedule shared by all algorithms for fairness."""

    eps_start: float = 1.0
    eps_end: float = 0.05
    decay_steps: int = 200_000  # linear decay over this many env-steps

    def value(self, t: int) -> float:
        if self.decay_steps <= 0:
            return self.eps_end
        frac = min(1.0, t / float(self.decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)


class KeyCorridorAbstraction:
    """Extract Tier-A abstract states from the *unwrapped* KeyCorridor env."""

    def __init__(self, env_unwrapped):
        self.uw = env_unwrapped
        self.num_rows = int(getattr(self.uw, "num_rows"))
        self.num_cols = int(getattr(self.uw, "num_cols"))
        self.room_size = int(getattr(self.uw, "room_size"))

        # Map Room.top -> room_id (stable across resets)
        self._room_top_to_id: Dict[Tuple[int, int], int] = {}
        for j in range(self.num_rows):
            for i in range(self.num_cols):
                room = self.uw.get_room(i, j)
                top = tuple(room.top)  # (x,y)
                self._room_top_to_id[top] = j * self.num_cols + i

        # Identify the locked door position once per reset.
        self.locked_door_pos: Optional[Tuple[int, int]] = None
        self.refresh_cached_objects()

    def refresh_cached_objects(self) -> None:
        """Re-scan grid to locate the locked door (if any)."""
        self.locked_door_pos = None
        grid = self.uw.grid
        Door = None
        try:
            from minigrid.core.world_object import Door as _Door  # type: ignore
            Door = _Door
        except Exception:
            # If minigrid internals change, we can still fall back to duck-typing.
            Door = None

        for x in range(self.uw.width):
            for y in range(self.uw.height):
                obj = grid.get(x, y)
                if obj is None:
                    continue
                # Prefer explicit class check, but allow duck-typing.
                if Door is not None and isinstance(obj, Door):
                    if getattr(obj, "is_locked", False):
                        self.locked_door_pos = (x, y)
                        return
                else:
                    if getattr(obj, "type", None) == "door" and getattr(obj, "is_locked", False):
                        self.locked_door_pos = (x, y)
                        return

    def room_id(self) -> int:
        x, y = self.uw.agent_pos
        room = self.uw.room_from_pos(x, y)
        top = tuple(room.top)
        return self._room_top_to_id[top]

    def has_key(self) -> bool:
        carr = getattr(self.uw, "carrying", None)
        return carr is not None and getattr(carr, "type", None) == "key"

    def locked_door_open(self) -> bool:
        if self.locked_door_pos is None:
            # Might happen if the env variant has no locked door; treat as open.
            return True
        x, y = self.locked_door_pos
        obj = self.uw.grid.get(x, y)
        return bool(getattr(obj, "is_open", False))

    def phase(self) -> int:
        """0=no key, 1=has key but door closed, 2=door open."""
        if not self.has_key():
            return 0
        return 2 if self.locked_door_open() else 1

    def encode(self) -> int:
        """Encode (room_id, phase, dir) into a compact integer."""
        rid = self.room_id()
        ph = self.phase()
        d = int(self.uw.agent_dir)
        # dims: room_id in [0, num_rows*num_cols), phase in [0,3), dir in [0,4)
        return (rid * 3 + ph) * 4 + d

    @property
    def n_states(self) -> int:
        return (self.num_rows * self.num_cols) * 3 * 4


def make_env(seed: int | None = None):
    gym = _lazy_import_env()
    env = gym.make("MiniGrid-KeyCorridorS3R1-v0")
    env.reset(seed=seed)
    return env


def evaluate_greedy(env_seed: int, Q: np.ndarray, n_states: int, *,
                    n_eval_episodes: int = 50,
                    max_steps_per_episode: int = 256) -> Tuple[float, float]:
    """Evaluate greedy policy in a fresh env.

    Returns: (success_rate, avg_return)
    """
    gym = _lazy_import_env()
    env = gym.make("MiniGrid-KeyCorridorS3R1-v0")
    # IMPORTANT: in MiniGrid, some internal structures (like room_grid) are
    # created during reset(), so we must reset before building our abstraction.
    env.reset(seed=env_seed)
    uw = env.unwrapped
    abs_enc = KeyCorridorAbstraction(uw)

    successes = 0
    returns = []

    # Use a reproducible evaluation seed stream
    rng = np.random.default_rng(env_seed)
    for ep in range(n_eval_episodes):
        s_eval = int(rng.integers(0, 2**31 - 1))
        env.reset(seed=s_eval)
        abs_enc.refresh_cached_objects()
        ep_ret = 0.0
        terminated = truncated = False
        for _t in range(max_steps_per_episode):
            s = abs_enc.encode()
            a = int(np.argmax(Q[s]))
            _obs, r, terminated, truncated, _info = env.step(a)
            ep_ret += float(r)
            if terminated or truncated:
                break
        returns.append(ep_ret)
        if ep_ret > 0:
            successes += 1

    env.close()
    return successes / float(n_eval_episodes), float(np.mean(returns))


def train_one_seed(
    *,
    seed: int,
    algo: str,
    total_steps: int,
    alpha: float,
    schedules: Schedules,
    eps_sched: EpsSchedule,
    R_scale: float = 0.1,
    zeta_const: float = 0.3,
    eval_every: int = 10_000,
    n_eval_episodes: int = 50,
    max_steps_per_episode: int = 256,
) -> Tuple[List[dict], dict]:
    """Train one run (one seed) and return (log_rows, final_metrics)."""

    gym = _lazy_import_env()
    env = gym.make("MiniGrid-KeyCorridorS3R1-v0")
    env.reset(seed=seed)
    uw = env.unwrapped
    abs_enc = KeyCorridorAbstraction(uw)
    nA = int(env.action_space.n)
    nS = abs_enc.n_states

    rng = np.random.default_rng(seed)

    # Tables
    R = rng.normal(loc=0.0, scale=R_scale, size=(nS, nA)).astype(np.float64)
    if algo in ("ours", "ablation_R_noanneal"):
        Q = R.copy()
    else:
        Q = np.zeros((nS, nA), dtype=np.float64)

    # Training
    log_rows: List[dict] = []

    # Reset already called; ensure caches match current episode
    abs_enc.refresh_cached_objects()

    for t in range(1, total_steps + 1):
        eps = eps_sched.value(t)
        s = abs_enc.encode()

        # epsilon-greedy
        if rng.random() < eps:
            a = int(rng.integers(0, nA))
        else:
            a = int(np.argmax(Q[s]))

        _obs, r, terminated, truncated, _info = env.step(a)
        abs_enc.refresh_cached_objects()  # door status might change
        sp = abs_enc.encode() if not (terminated or truncated) else abs_enc.encode()

        # Bootstrap term (standard Q-learning)
        bootstrap = 0.0
        if not (terminated or truncated):
            bootstrap = float(np.max(Q[sp]))

        # Compute target
        if algo == "baseline":
            gamma = schedules.gamma_max
            target = float(r) + gamma * bootstrap
        elif algo == "ours":
            gamma = schedules.gamma(t)
            zeta = schedules.zeta(t)
            target = (1.0 - zeta) * float(R[s, a]) + zeta * (float(r) + gamma * bootstrap)
        elif algo == "ablation_anneal_noR":
            gamma = schedules.gamma(t)
            target = float(r) + gamma * bootstrap
        elif algo == "ablation_R_noanneal":
            gamma = schedules.gamma_max
            zeta = zeta_const
            target = (1.0 - zeta) * float(R[s, a]) + zeta * (float(r) + gamma * bootstrap)
        else:
            raise ValueError(f"Unknown algo: {algo}")

        # TD update
        Q[s, a] += alpha * (target - Q[s, a])

        # Episode boundary
        if terminated or truncated:
            env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            abs_enc.refresh_cached_objects()

        # Periodic evaluation
        if (t % eval_every) == 0 or t == total_steps:
            succ, avg_ret = evaluate_greedy(
                env_seed=seed + t,
                Q=Q,
                n_states=nS,
                n_eval_episodes=n_eval_episodes,
                max_steps_per_episode=max_steps_per_episode,
            )
            log_rows.append({
                "seed": seed,
                "algo": algo,
                "step": t,
                "total_steps": total_steps,
                "success_rate": succ,
                "avg_return": avg_ret,
                "alpha": alpha,
                "eps": eps,
                "eps_start": eps_sched.eps_start,
                "eps_end": eps_sched.eps_end,
                "eps_decay_steps": eps_sched.decay_steps,
                "T_anneal": schedules.T_anneal,
                "gamma_max": schedules.gamma_max,
                "R_scale": R_scale,
                "zeta_const": zeta_const,
            })

    env.close()

    final = log_rows[-1].copy() if log_rows else {
        "seed": seed,
        "algo": algo,
        "step": total_steps,
        "total_steps": total_steps,
        "success_rate": 0.0,
        "avg_return": 0.0,
    }
    return log_rows, final


def run_many_seeds(
    *,
    algo: str,
    seeds: List[int],
    total_steps: int = 200_000,
    alpha: float = 0.2,
    T_anneal: Optional[int] = None,
    gamma_max: float = 0.99,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_steps: Optional[int] = None,
    R_scale: float = 0.1,
    zeta_const: float = 0.3,
    eval_every: int = 10_000,
    n_eval_episodes: int = 50,
    max_steps_per_episode: int = 256,
    n_jobs: int = 1,
) -> Tuple[List[dict], List[dict]]:
    """Run multiple independent seeds and return (all_log_rows, final_rows)."""

    if T_anneal is None:
        T_anneal = total_steps // 2
    if eps_decay_steps is None:
        eps_decay_steps = int(total_steps * 0.8)

    schedules = Schedules(T_anneal=T_anneal, gamma_max=gamma_max)
    eps_sched = EpsSchedule(eps_start=eps_start, eps_end=eps_end, decay_steps=eps_decay_steps)


    all_logs: List[dict] = []
    finals: List[dict] = []

    # Build per-seed job kwargs
    jobs = []
    for sd in seeds:
        jobs.append(dict(
            seed=sd,
            algo=algo,
            total_steps=total_steps,
            alpha=alpha,
            schedules=schedules,
            eps_sched=eps_sched,
            R_scale=R_scale,
            zeta_const=zeta_const,
            eval_every=eval_every,
            n_eval_episodes=n_eval_episodes,
            max_steps_per_episode=max_steps_per_episode,
        ))

    n_jobs = int(n_jobs) if n_jobs is not None else 1
    if n_jobs <= 1 or len(jobs) <= 1:
        for kw in jobs:
            logs, fin = train_one_seed(**kw)
            all_logs.extend(logs)
            finals.append(fin)
        return all_logs, finals

    # Parallel over seeds (one process per seed). Use spawn for safety with Gym.
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(jobs)), mp_context=ctx) as ex:
        futs = [ex.submit(_train_one_seed_worker, kw) for kw in jobs]
        for fut in as_completed(futs):
            logs, fin = fut.result()
            all_logs.extend(logs)
            finals.append(fin)

    # Deterministic ordering (useful for diffs)
    all_logs.sort(key=lambda r: (int(r.get("seed", 0)), int(r.get("step", 0))))
    finals.sort(key=lambda r: int(r.get("seed", 0)))

    return all_logs, finals
