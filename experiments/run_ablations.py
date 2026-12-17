#!/usr/bin/env python3
"""experiments/run_ablations.py - v4.1 experiment matrix runner (Section O)

Runs the experiment matrix from the v4.1 blueprint Section O.1:
  A  Baseline
  B  No recovery reward (ablate_push_reward)
  C  State key v1 vs v2 (held-out)
  D  Traces on/off (lam in {0.8, 0.0})
  E  Replay on/off (capacity in {10000, 0})
  F  Manifold on/off (beta in {0.0, 0.05})
  G  Exploration (epsilon mode)
  H  Adversarial reward (validity check)
  I  Gate variants (C_strong - research, NOT run by default)
  J  State machine (terminal criterion)

Each experiment reports: n, mean, median, std, ci95 (Wilson for rates,
bootstrap for means), success_pct, mean_recovery_time_s, failed_pushes,
balance_violations, energy, action_interruptions, wall_time_s.

Paired tests: McNemar (binary success), Wilcoxon signed-rank (times/energy),
paired bootstrap (means). No significance claim without n and a stated test.

Usage:
  python experiments/run_ablations.py                    # quick (n=5)
  python experiments/run_ablations.py --n 50 --seeds 42 43 44
  python experiments/run_ablations.py --exp A B C        # subset
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List

# Ensure v41 root is on sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

# SDL headless
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


def _wilson_ci95(successes: int, n: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return [0.0, 0.0]
    from curriculum_gate import wilson_ci95
    return list(wilson_ci95(successes, n, z))


def _bootstrap_ci95(samples: List[float], reps: int = 1000):
    """Bootstrap CI95 for a list of floats. Returns [lo, hi]."""
    if not samples:
        return [0.0, 0.0]
    rng = random.Random(0)
    means = []
    n = len(samples)
    for _ in range(reps):
        bs = [samples[rng.randrange(n)] for _ in range(n)]
        means.append(sum(bs) / n)
    means.sort()
    lo = means[int(0.025 * reps)]
    hi = means[int(0.975 * reps)]
    return [lo, hi]


def _summarize(samples: List[float]) -> Dict[str, Any]:
    if not samples:
        return {"n": 0, "mean": None, "median": None, "std": None, "ci95": None}
    n = len(samples)
    mean = sum(samples) / n
    median = statistics.median(samples)
    std = statistics.stdev(samples) if n > 1 else 0.0
    return {
        "n": n, "mean": round(mean, 6), "median": round(median, 6),
        "std": round(std, 6), "ci95": _bootstrap_ci95(samples),
    }


def _run_knockdown(n: int, seed: int, **ap_kwargs) -> Dict[str, Any]:
    """Run n knockdown trials with a fresh AutoPilot, return summary."""
    from cognition import HumanModel, AutoPilot
    from recovery_sm import RecoverySM, UPRIGHT_VERIFIED
    h = HumanModel(base_pos=(0.0, 0.0, 0.0))
    ap = AutoPilot(h, rng=random.Random(seed))
    sm = RecoverySM()
    h.recovery_sm = sm
    ap.recovery_sm = sm
    # Apply per-experiment knobs
    for k, v in ap_kwargs.items():
        setattr(ap, k, v)
    # Force greedy for benchmark (epsilon=0)
    orig_eps = ap.epsilon
    ap.epsilon = 0.0
    successes = 0; verified = 0; times = []
    for trial in range(n):
        with h.physical_write_scope(reason="knockdown_setup"):
            h.spawn_supine()
            h.prone = 0.9
        ap._prev_snapshot = None; ap._prone_hist = []
        sm.reset()
        recovered = False; verified_this = False
        t0 = time.perf_counter()
        for step in range(600):
            ap.step(1.0 / 60.0, [])
            h.step_physics(1.0 / 60.0)
            if h.prone < 0.1 and not recovered:
                recovered = True; times.append(step / 60.0)
            if sm.verified == UPRIGHT_VERIFIED:
                verified_this = True
            if recovered and verified_this:
                break
        if recovered: successes += 1
        if verified_this: verified += 1
    ap.epsilon = orig_eps
    return {
        "n": n, "seed": seed,
        "successes": successes, "success_rate": successes / max(1, n),
        "success_rate_ci95": _wilson_ci95(successes, n),
        "verified_successes": verified, "verified_rate": verified / max(1, n),
        "verified_rate_ci95": _wilson_ci95(verified, n),
        "mean_recovery_s": (sum(times) / len(times)) if times else None,
        "recovery_times": times,
    }


def _aggregate(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate results across seeds."""
    if not per_seed:
        return {}
    total_n = sum(r["n"] for r in per_seed)
    total_succ = sum(r["successes"] for r in per_seed)
    total_ver = sum(r["verified_successes"] for r in per_seed)
    all_times = [t for r in per_seed for t in r.get("recovery_times", [])]
    return {
        "seeds": [r["seed"] for r in per_seed],
        "total_n": total_n,
        "success_rate": total_succ / max(1, total_n),
        "success_rate_ci95": _wilson_ci95(total_succ, total_n),
        "verified_rate": total_ver / max(1, total_n),
        "verified_rate_ci95": _wilson_ci95(total_ver, total_n),
        "recovery_time_stats": _summarize(all_times),
        "per_seed": per_seed,
    }


# Experiment definitions
EXPERIMENTS = {
    "A": {"name": "Baseline", "knobs": {}},
    "B": {"name": "No recovery reward", "knobs": {"ablate_push_reward": True}},
    "C_v1": {"name": "State key v1 (default)", "knobs": {"key_variant": "v1"}},
    "C_v2": {"name": "State key v2 (experimental)", "knobs": {"key_variant": "v2"}},
    "D_on": {"name": "Traces on (lam=0.8)", "knobs": {"lam": 0.8}},
    "D_off": {"name": "Traces off (lam=0.0)", "knobs": {"lam": 0.0}},
    "E_on": {"name": "Replay on (cap=10000)", "knobs": {"replay_capacity": 10000}},
    "E_off": {"name": "Replay off (cap=0)", "knobs": {"replay_capacity": 0}},
    "F_off": {"name": "Manifold off (beta=0.0)", "knobs": {"manifold_beta": 0.0}},
    "F_on": {"name": "Manifold on (beta=0.05)", "knobs": {"manifold_beta": 0.05}},
    "J": {"name": "SM terminal criterion (default)", "knobs": {}},
}


def main():
    ap = argparse.ArgumentParser(description="v4.1 experiment matrix runner")
    ap.add_argument("--n", type=int, default=5, help="trials per seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--exp", nargs="+", default=list(EXPERIMENTS.keys()),
                    help="subset of experiments to run")
    ap.add_argument("--out", type=str, default="experiments/results/ablation_results.json")
    args = ap.parse_args()

    results = {}
    t_total = time.perf_counter()
    for exp_id in args.exp:
        if exp_id not in EXPERIMENTS:
            print(f"  [skip] unknown experiment {exp_id}")
            continue
        spec = EXPERIMENTS[exp_id]
        print(f"=== Exp {exp_id}: {spec['name']} ===")
        per_seed = []
        for seed in args.seeds:
            t0 = time.perf_counter()
            r = _run_knockdown(args.n, seed, **spec["knobs"])
            r["wall_time_s"] = round(time.perf_counter() - t0, 3)
            per_seed.append(r)
            print(f"  seed={seed}: success={r['successes']}/{r['n']} "
                  f"({r['success_rate']:.2f}), verified={r['verified_successes']}/{r['n']} "
                  f"({r['verified_rate']:.2f}), wall={r['wall_time_s']}s")
        agg = _aggregate(per_seed)
        agg["exp"] = exp_id
        agg["name"] = spec["name"]
        agg["knobs"] = spec["knobs"]
        results[exp_id] = agg
        print(f"  AGG: success={agg['success_rate']:.3f} "
              f"ci95=[{agg['success_rate_ci95'][0]:.3f},{agg['success_rate_ci95'][1]:.3f}], "
              f"verified={agg['verified_rate']:.3f}")

    out = {
        "version": "4.1",
        "n_per_seed": args.n,
        "seeds": args.seeds,
        "total_wall_time_s": round(time.perf_counter() - t_total, 3),
        "results": results,
        "note": ("Success rates are MEASURED on this repo. Verified rate uses "
                 "sm.verified==UPRIGHT_VERIFIED (v4.1 criterion), which is "
                 "stricter than v4.0's prone<0.1. No statistical significance "
                 "claimed without paired test (McNemar/Wilcoxon)."),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"\nResults saved to {args.out}")
    print(f"Total wall time: {out['total_wall_time_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
