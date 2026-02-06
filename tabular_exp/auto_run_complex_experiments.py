#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_run_complex_experiments.py
===============================

Automated experiment runner for the harder FrozenLake environment.

Sweep:
  episodes = 2000, 3000, ..., 10000
For each (episodes, algorithm):
  run N repeats (N in [3,5]) with randomly generated seeds (printed + logged)

Outputs:
  - raw_runs_<timestamp>.csv    (one row per repeat)
  - summary_<timestamp>.csv     (mean/std aggregated across repeats)

Important:
- EPS_START_OURS is NOT changed (default 0.3), as you requested.
- The fixed backend prevents infinite episodes via max_steps = 4 * n_states.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def import_backend():
    """
    Prefer the fixed backend name; fall back to the original if the user didn't rename files.
    """
    try:
        import tabular_experiment_complex_fixed as backend  # type: ignore
        return backend, "tabular_experiment_complex_fixed"
    except Exception:
        import tabular_experiment_complex as backend  # type: ignore
        return backend, "tabular_experiment_complex"


LAKE_16x16 = [
    "SFFFFFFFFFFFFFFF",
    "HHHHFFFFFHHHHHHF",
    "FFFFFFFFFFFFFFHF",
    "FHHHHHHFFFFFHHHF",
    "FHFFFFFFFFFFFFFF",
    "FHFHHFFFFFFHHHHF",
    "FHFFFFFFFFFFFFFF",
    "FHFHHHFFFFFFFHHF",
    "FHFFFFFFFFFFFFFF",
    "FHFHHFFFFFHHHHHF",
    "FHFFFFFFFFFFFFFF",
    "FHFHHHFHHFFFFFHF",
    "FHFFFFFHFHFFHHHH",
    "FHHHFFFFFHFFHHHF",
    "FFFFFFFFFFFFFFHF",
    "FHHHFFFFFHFHHHFG",
]


def mean_std(xs: List[float]) -> Tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    m = float(np.mean(xs))
    s = float(np.std(xs, ddof=1)) if len(xs) >= 2 else 0.0
    return m, s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=str, default="results_complex",
                        help="Directory to save csv outputs.")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Repeats per (episodes, algorithm), must be 3-5.")
    parser.add_argument("--master_seed", type=int, default=20260206,
                        help="Master RNG seed for generating per-run seeds.")
    parser.add_argument("--episodes_start", type=int, default=2000)
    parser.add_argument("--episodes_end", type=int, default=10000)
    parser.add_argument("--episodes_step", type=int, default=1000)
    args = parser.parse_args()

    if not (3 <= args.repeats <= 5):
        raise ValueError("--repeats must be in [3, 5].")

    backend, backend_name = import_backend()
    env = backend.FrozenLakeEnv(LAKE_16x16,slip_prob=0)

    # Hyperparameters (keep consistent with your complex script)
    ALPHA = 0.2
    EPS_START = 1.0
    EPS_END = 0.05
    EPS_DECAY = 0.995
    GAMMA_MAX = 0.99
    R_SCALE = 0.1

    # Keep EPS_START_OURS unchanged (per your requirement)
    EPS_START_OURS = 0.3

    ALGOS = ["baseline", "ours", "ablation_anneal_noR", "ablation_R_noanneal"]

    episodes_list = list(range(args.episodes_start, args.episodes_end + 1, args.episodes_step))
    rng = np.random.default_rng(args.master_seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    raw_path = outdir / f"raw_runs_{stamp}.csv"
    summary_path = outdir / f"summary_{stamp}.csv"

    raw_header = [
        "timestamp", "backend", "map_rows", "map_cols",
        "episodes", "T_anneal", "algo", "repeat", "seed",
        "alpha", "eps_start", "eps_start_ours", "eps_end", "eps_decay",
        "gamma_max", "R_scale",
        "final_success_last100", "auc_mean_curve"
    ]

    # summary aggregation containers
    # key=(episodes, algo) -> dict with lists
    agg: Dict[Tuple[int, str], Dict[str, List[float] | List[int]]] = {}

    print(f"[backend] {backend_name}")
    print(f"[env] {env.n_rows}x{env.n_cols}, nS={env.nS}, nA={env.nA}")
    print(f"[sweep] episodes={episodes_list}")
    print(f"[repeats] {args.repeats} per (episodes, algo)")
    print(f"[EPS_START_OURS] {EPS_START_OURS} (kept unchanged)")
    print()

    with open(raw_path, "w", newline="", encoding="utf-8") as f_raw:
        w_raw = csv.DictWriter(f_raw, fieldnames=raw_header)
        w_raw.writeheader()

        for episodes in episodes_list:
            T_ANNEAL = episodes // 2

            for algo in ALGOS:
                seeds = rng.integers(low=0, high=2**31 - 1, size=args.repeats, dtype=np.int64).tolist()
                print(f"episodes={episodes:5d} algo={algo:18s} seeds={seeds}")

                key = (episodes, algo)
                if key not in agg:
                    agg[key] = {"final": [], "auc": [], "seeds": []}

                for rep_idx, seed in enumerate(seeds, start=1):
                    mean_curve, _std_curve = backend.run_experiment(
                        env=env,
                        algo=algo,
                        episodes=episodes,
                        seeds=[int(seed)],
                        T_anneal=T_ANNEAL,
                        alpha=ALPHA,
                        eps_start=EPS_START,
                        eps_end=EPS_END,
                        eps_decay=EPS_DECAY,
                        gamma_max=GAMMA_MAX,
                        R_scale=R_SCALE,
                        eps_start_ours=EPS_START_OURS,
                    )
                    final_success = float(mean_curve[-1]) if len(mean_curve) else 0.0
                    auc = float(mean_curve.mean()) if len(mean_curve) else 0.0

                    agg[key]["final"].append(final_success)  # type: ignore[arg-type]
                    agg[key]["auc"].append(auc)              # type: ignore[arg-type]
                    agg[key]["seeds"].append(int(seed))      # type: ignore[arg-type]

                    row = {
                        "timestamp": stamp,
                        "backend": backend_name,
                        "map_rows": env.n_rows,
                        "map_cols": env.n_cols,
                        "episodes": episodes,
                        "T_anneal": T_ANNEAL,
                        "algo": algo,
                        "repeat": rep_idx,
                        "seed": int(seed),
                        "alpha": ALPHA,
                        "eps_start": EPS_START,
                        "eps_start_ours": EPS_START_OURS,
                        "eps_end": EPS_END,
                        "eps_decay": EPS_DECAY,
                        "gamma_max": GAMMA_MAX,
                        "R_scale": R_SCALE,
                        "final_success_last100": final_success,
                        "auc_mean_curve": auc,
                    }
                    w_raw.writerow(row)

    # Write summary
    summary_header = [
        "timestamp", "backend", "map_rows", "map_cols",
        "episodes", "algo", "repeats", "seeds",
        "final_success_mean", "final_success_std",
        "auc_mean", "auc_std"
    ]

    with open(summary_path, "w", newline="", encoding="utf-8") as f_sum:
        w_sum = csv.DictWriter(f_sum, fieldnames=summary_header)
        w_sum.writeheader()

        for (episodes, algo), d in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1])):
            finals = d["final"]  # type: ignore[assignment]
            aucs = d["auc"]      # type: ignore[assignment]
            seeds_list = d["seeds"]  # type: ignore[assignment]

            f_mean, f_std = mean_std(finals)  # type: ignore[arg-type]
            a_mean, a_std = mean_std(aucs)    # type: ignore[arg-type]

            w_sum.writerow({
                "timestamp": stamp,
                "backend": backend_name,
                "map_rows": env.n_rows,
                "map_cols": env.n_cols,
                "episodes": episodes,
                "algo": algo,
                "repeats": len(seeds_list),  # type: ignore[arg-type]
                "seeds": ",".join(map(str, seeds_list)),  # type: ignore[arg-type]
                "final_success_mean": f_mean,
                "final_success_std": f_std,
                "auc_mean": a_mean,
                "auc_std": a_std,
            })

    print("\nSaved:")
    print(f"  raw    -> {raw_path}")
    print(f"  summary-> {summary_path}")


if __name__ == "__main__":
    main()
