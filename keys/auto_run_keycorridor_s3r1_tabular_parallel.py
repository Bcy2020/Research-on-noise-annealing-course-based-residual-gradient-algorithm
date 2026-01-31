#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""auto_run_keycorridor_s3r1_tabular.py
=========================================

Automated experiment runner for **MiniGrid-KeyCorridorS3R1-v0** using the
tabular Tier-A abstraction in `keycorridor_s3r1_tabular.py`.

What it does
------------
* Runs a fixed set of algorithms on S3R1.
* Uses the SAME epsilon schedule for all algorithms (eps from 1.0 down to 0.05)
  for fairness, as you requested.
* Generates random seeds (printed + saved).
* Saves:
    - raw_logs_<timestamp>.csv   : evaluation points during training
    - final_<timestamp>.csv      : final evaluation row per (algo, seed)
    - summary_<timestamp>.csv    : mean/std of final success across seeds

Dependencies
------------
    pip install gymnasium minigrid numpy

Example
-------
    python auto_run_keycorridor_s3r1_tabular.py --total_steps 200000 --seeds 10
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import csv
import math

from keycorridor_s3r1_tabular_parallel import run_many_seeds


ALGOS = [
    "baseline",
    "ours",
    "ablation_anneal_noR",
    "ablation_R_noanneal",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, default="results_keycorridor_s3r1")
    p.add_argument("--total_steps", type=int, default=200_000)
    p.add_argument("--seeds", type=int, default=10, help="number of random seeds")
    p.add_argument("--jobs", type=int, default=8,
                  help="Parallel worker processes (recommend <= CPU cores).")
    p.add_argument("--master_seed", type=int, default=20260131)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--gamma_max", type=float, default=0.99)
    p.add_argument("--T_anneal", type=int, default=None)

    # epsilon schedule (shared)
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.05)
    p.add_argument("--eps_decay_steps", type=int, default=None)

    # your method knobs
    p.add_argument("--R_scale", type=float, default=0.1)
    p.add_argument("--zeta_const", type=float, default=0.3)

    # evaluation
    p.add_argument("--eval_every", type=int, default=10_000)
    p.add_argument("--n_eval_episodes", type=int, default=50)
    p.add_argument("--max_steps_per_episode", type=int, default=256)

    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    rng = np.random.default_rng(args.master_seed)
    seeds = rng.integers(low=0, high=2**31 - 1, size=args.seeds, dtype=np.int64).tolist()
    print(f"Seeds ({len(seeds)}): {seeds}")

    all_rows = []
    final_rows = []

    for algo in ALGOS:
        print(f"\n=== Running algo: {algo} ===")
        logs, finals = run_many_seeds(
            algo=algo,
            seeds=[int(s) for s in seeds],
            total_steps=args.total_steps,
            alpha=args.alpha,
            T_anneal=args.T_anneal,
            gamma_max=args.gamma_max,
            eps_start=args.eps_start,
            eps_end=args.eps_end,
            eps_decay_steps=args.eps_decay_steps,
            R_scale=args.R_scale,
            zeta_const=args.zeta_const,
            eval_every=args.eval_every,
            n_eval_episodes=args.n_eval_episodes,
            max_steps_per_episode=args.max_steps_per_episode,
            n_jobs=args.jobs,
        )
        all_rows.extend(logs)
        final_rows.extend(finals)

    # Write raw logs
    raw_path = outdir / f"raw_logs_{stamp}.csv"
    raw_header = []
    for row in all_rows:
        for k in row.keys():
            if k not in raw_header:
                raw_header.append(k)
    # add metadata columns
    raw_header.extend(["timestamp", "master_seed", "seed_list"])
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=raw_header)
        w.writeheader()
        for row in all_rows:
            row2 = dict(row)
            row2["timestamp"] = stamp
            row2["master_seed"] = args.master_seed
            row2["seed_list"] = ",".join(map(str, seeds))
            w.writerow(row2)

    # Write finals
    final_path = outdir / f"final_{stamp}.csv"
    final_header = []
    for row in final_rows:
        for k in row.keys():
            if k not in final_header:
                final_header.append(k)
    final_header.extend(["timestamp", "master_seed", "seed_list"])
    with open(final_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=final_header)
        w.writeheader()
        for row in final_rows:
            row2 = dict(row)
            row2["timestamp"] = stamp
            row2["master_seed"] = args.master_seed
            row2["seed_list"] = ",".join(map(str, seeds))
            w.writerow(row2)

    # Compute and write summary (mean/std across seeds for each algo)
    by_algo = {}
    for row in final_rows:
        a = row["algo"]
        by_algo.setdefault(a, {"success": [], "ret": [], "seeds": []})
        by_algo[a]["success"].append(float(row.get("success_rate", 0.0)))
        by_algo[a]["ret"].append(float(row.get("avg_return", 0.0)))
        by_algo[a]["seeds"].append(int(row.get("seed")))

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    def std(xs):
        if len(xs) < 2:
            return 0.0
        m = mean(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

    summary_path = outdir / f"summary_{stamp}.csv"
    summary_header = [
        "algo", "n_seeds", "seeds",
        "final_success_mean", "final_success_std",
        "final_return_mean", "final_return_std",
        "timestamp"
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_header)
        w.writeheader()
        for algo in sorted(by_algo.keys()):
            xs = by_algo[algo]["success"]
            rs = by_algo[algo]["ret"]
            sds = by_algo[algo]["seeds"]
            w.writerow({
                "algo": algo,
                "n_seeds": len(sds),
                "seeds": ",".join(map(str, sds)),
                "final_success_mean": mean(xs),
                "final_success_std": std(xs),
                "final_return_mean": mean(rs),
                "final_return_std": std(rs),
                "timestamp": stamp,
            })

    print("\nSaved:")
    print(f"  {raw_path}")
    print(f"  {final_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
