#!/usr/bin/env python3
"""analysis.py — Science-grade analytics for ProtoAGI v3.1+ results.

Converts raw telemetry, dyad, autopilot, and quantum logs into reproducible
statistical summaries, time-series diagnostics, correlation matrices, and
publication-ready figures.

Truth domains: MEASURED (from logged data) / COMPUTED (derived metrics).
No claims of consciousness, clinical validity, or real-world transfer.

Usage:
  python analysis.py --telemetry telemetry.csv --dyad dyad_log.csv [options]
  python analysis.py --auto   # looks for default logs in cwd
"""

from __future__ import annotations
import argparse, json, os, sys, warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def safe_read_csv(path: Optional[str]) -> Optional[pd.DataFrame]:
    if not path or not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        return df
    except Exception as e:
        print(f"[WARN] Failed to read {path}: {e}", file=sys.stderr)
        return None


def descriptive(series: pd.Series) -> Dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return {"n": 0}
    n = len(s)
    mean = float(s.mean())
    std = float(s.std(ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 0 else 0.0
    ci95 = 1.96 * sem
    try:
        q25 = float(s.quantile(0.25))
        q75 = float(s.quantile(0.75))
    except Exception:
        q25 = q75 = float("nan")
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "sem": round(sem, 6),
        "ci95_low": round(mean - ci95, 6),
        "ci95_high": round(mean + ci95, 6),
        "median": round(float(s.median()), 6),
        "min": round(float(s.min()), 6),
        "max": round(float(s.max()), 6),
        "q25": round(q25, 6) if not np.isnan(q25) else None,
        "q75": round(q75, 6) if not np.isnan(q75) else None,
    }



def corr_matrix(df: pd.DataFrame, cols: List[str]) -> Optional[pd.DataFrame]:
    sub = df[[c for c in cols if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    if sub.shape[1] < 2 or sub.dropna().shape[0] < 10:
        return None
    return sub.corr(method="pearson").round(4)


def trend_slope(y: pd.Series, x: Optional[pd.Series] = None) -> Dict:
    y = pd.to_numeric(y, errors="coerce").dropna()
    if len(y) < 5:
        return {"slope": None, "p": None, "r": None}
    if x is None:
        x = np.arange(len(y))
    else:
        x = pd.to_numeric(x, errors="coerce").loc[y.index]
    slope, intercept, r, p, se = stats.linregress(x, y)
    return {
        "slope_per_unit": round(float(slope), 8),
        "r": round(float(r), 4),
        "p_value": float(p),
        "significant_05": bool(p < 0.05),
    }


# ---------------------------------------------------------------------------
# Core analyses
# ---------------------------------------------------------------------------
def analyze_telemetry(df: pd.DataFrame) -> Dict:
    out = {"source": "telemetry", "n_rows": len(df)}
    numeric_cols = [
        "energy", "fatigue", "pred_err", "entropy", "kappa", "coherence",
        "prone", "balance_offset", "balance_vel", "com_height", "reward", "epsilon",
        "collisions", "constraints",
    ]
    out["descriptives"] = {c: descriptive(df[c]) for c in numeric_cols if c in df.columns}
    if "sim_time" in df.columns:
        out["duration_s"] = round(float(df["sim_time"].max() - df["sim_time"].min()), 2)
    # Learning / stability trends
    trends = {}
    for col in ["pred_err", "kappa", "reward", "balance_offset", "prone"]:
        if col in df.columns:
            trends[col] = trend_slope(df[col], df.get("sim_time"))
    out["trends"] = trends
    # Correlation
    corr_cols = ["pred_err", "kappa", "entropy", "reward", "prone", "balance_offset", "coherence"]
    cm = corr_matrix(df, corr_cols)
    if cm is not None:
        out["correlation"] = cm.to_dict()
    return out


def analyze_dyad(df: pd.DataFrame) -> Dict:
    out = {"source": "dyad", "n_rows": len(df)}
    numeric = [
        "d", "joint_progress", "fairness", "trust_to_other", "tom_err",
        "gaze_on_other", "joint_attention",
    ]
    out["descriptives"] = {}
    for c in numeric:
        if c in df.columns:
            out["descriptives"][c] = descriptive(df[c])

    # Safety metrics
    if "boundary_violation" in df.columns:
        bv = pd.to_numeric(df["boundary_violation"], errors="coerce").fillna(0)
        out["boundary_violations_total"] = int(bv.sum())
        out["boundary_violation_rate"] = round(float(bv.mean()), 6)
    if "stop_active" in df.columns:
        sa = pd.to_numeric(df["stop_active"], errors="coerce").fillna(0)
        out["stop_active_fraction"] = round(float(sa.mean()), 6)
    # Turn fairness
    if "turn_holder" in df.columns:
        counts = df["turn_holder"].value_counts(normalize=True).to_dict()
        out["turn_share"] = {str(k): round(float(v), 4) for k, v in counts.items()}
    # Joint progress trend
    if "joint_progress" in df.columns:
        out["joint_progress_trend"] = trend_slope(df["joint_progress"], df.get("sim_time"))
    if "fairness" in df.columns:
        out["fairness_trend"] = trend_slope(df["fairness"], df.get("sim_time"))
    # Correlation of social variables
    social_cols = ["d", "joint_progress", "fairness", "trust_to_other", "tom_err"]
    cm = corr_matrix(df, social_cols)
    if cm is not None:
        out["correlation"] = cm.to_dict()
    return out


def analyze_autopilot(df: pd.DataFrame) -> Dict:
    out = {"source": "autopilot", "n_rows": len(df)}
    if "reward" in df.columns:
        out["reward"] = descriptive(df["reward"])
        out["reward_trend"] = trend_slope(df["reward"], df.get("sim_time"))
    if "epsilon" in df.columns:
        out["epsilon"] = descriptive(df["epsilon"])
    if "action_name" in df.columns:
        out["action_distribution"] = df["action_name"].value_counts(normalize=True).round(4).to_dict()
    if "recovery_progress" in df.columns:
        out["recovery_progress"] = descriptive(df["recovery_progress"])
    return out


def analyze_quantum(df: pd.DataFrame) -> Dict:
    out = {"source": "quantum", "n_rows": len(df)}
    for col in ["p1", "decoherence", "purity", "entropy"]:
        if col in df.columns:
            out[col] = descriptive(df[col])
    if "decoherence" in df.columns and "sim_time" in df.columns:
        out["decoherence_trend"] = trend_slope(df["decoherence"], df["sim_time"])
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def save_plots(telemetry: Optional[pd.DataFrame], dyad: Optional[pd.DataFrame], outdir: Path):
    if not HAS_MPL:
        return []
    outdir.mkdir(parents=True, exist_ok=True)
    saved = []

    if telemetry is not None and "sim_time" in telemetry.columns:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        fig.suptitle("ProtoAGI Telemetry Time Series")
        for ax, col, title in zip(
            axes.flat,
            ["pred_err", "kappa", "balance_offset", "reward"],
            ["Prediction Error", "Kappa (calibration)", "Balance Offset", "Reward"],
        ):
            if col in telemetry.columns:
                ax.plot(telemetry["sim_time"], telemetry[col], linewidth=0.8)
                ax.set_title(title)
                ax.set_xlabel("sim time (s)")
                ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p = outdir / "telemetry_timeseries.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    if dyad is not None and "sim_time" in dyad.columns:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        fig.suptitle("Dyad Social Metrics")
        for ax, col, title in zip(
            axes.flat,
            ["joint_progress", "fairness", "trust_to_other", "d"],
            ["Joint Progress", "Fairness", "Trust (E1→E2)", "Inter-agent Distance"],
        ):
            if col in dyad.columns:
                ax.plot(dyad["sim_time"], pd.to_numeric(dyad[col], errors="coerce"), linewidth=0.8)
                ax.set_title(title)
                ax.set_xlabel("sim time (s)")
                ax.grid(True, alpha=0.3)
        plt.tight_layout()
        p = outdir / "dyad_timeseries.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(str(p))

    # Correlation heatmap (telemetry)
    if telemetry is not None:
        cols = ["pred_err", "kappa", "entropy", "reward", "prone", "balance_offset"]
        cm = corr_matrix(telemetry, cols)
        if cm is not None:
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(len(cm.columns)))
            ax.set_yticks(range(len(cm.index)))
            ax.set_xticklabels(cm.columns, rotation=45, ha="right")
            ax.set_yticklabels(cm.index)
            fig.colorbar(im, ax=ax)
            ax.set_title("Telemetry Correlation Matrix")
            p = outdir / "telemetry_correlation.png"
            fig.savefig(p, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved.append(str(p))

    return saved


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def generate_report(results: Dict, plots: List[str], outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    report_path = outdir / "analysis_report.json"
    with open(report_path, "w") as f:
        json.dump({"results": results, "plots": plots, "version": "1.0"}, f, indent=2)

    # Human-readable summary
    txt = outdir / "analysis_summary.txt"
    lines = ["ProtoAGI Science-Grade Analysis Summary", "=" * 50, ""]
    for key, data in results.items():
        if data is None:
            continue
        lines.append(f"## {key.upper()}")
        lines.append(f"Rows: {data.get('n_rows', 'N/A')}")
        if "descriptives" in data:
            for metric, stats_d in data["descriptives"].items():
                if stats_d.get("n", 0) > 0:
                    lines.append(
                        f"  {metric}: mean={stats_d['mean']:.4f} ± {stats_d['std']:.4f} "
                        f"(95% CI [{stats_d['ci95_low']:.4f}, {stats_d['ci95_high']:.4f}], n={stats_d['n']})"
                    )
        if "boundary_violations_total" in data:
            lines.append(f"  Boundary violations: {data['boundary_violations_total']} "
                         f"(rate={data.get('boundary_violation_rate', 0):.6f})")
        if "joint_progress_trend" in data:
            t = data["joint_progress_trend"]
            lines.append(f"  Joint progress trend: slope={t.get('slope_per_unit')}, p={t.get('p_value')}")
        lines.append("")
    if plots:
        lines.append("Plots generated:")
        for p in plots:
            lines.append(f"  - {p}")
    with open(txt, "w") as f:
        f.write("\n".join(lines))
    return report_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Science-grade ProtoAGI result analytics")
    parser.add_argument("--telemetry", default="telemetry.csv")
    parser.add_argument("--dyad", default="dyad_log.csv")
    parser.add_argument("--autopilot", default="autopilot_log.csv")
    parser.add_argument("--quantum", default="quantum_log.csv")
    parser.add_argument("--outdir", default="analysis_output")
    parser.add_argument("--auto", action="store_true", help="Use default filenames in cwd")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    results = {}

    tel = safe_read_csv(args.telemetry)
    if tel is not None:
        results["telemetry"] = analyze_telemetry(tel)
    else:
        results["telemetry"] = None
        print("[INFO] No telemetry.csv found", file=sys.stderr)

    dy = safe_read_csv(args.dyad)
    if dy is not None:
        results["dyad"] = analyze_dyad(dy)
    else:
        results["dyad"] = None

    ap = safe_read_csv(args.autopilot)
    if ap is not None:
        results["autopilot"] = analyze_autopilot(ap)
    else:
        results["autopilot"] = None

    q = safe_read_csv(args.quantum)
    if q is not None:
        results["quantum"] = analyze_quantum(q)
    else:
        results["quantum"] = None

    plots = save_plots(tel, dy, outdir)
    report = generate_report(results, plots, outdir)

    print(f"Analysis complete.")
    print(f"  JSON report : {report}")
    print(f"  Text summary: {outdir / 'analysis_summary.txt'}")
    if plots:
        print(f"  Plots       : {len(plots)} figure(s) in {outdir}")
    else:
        print("  Plots       : matplotlib unavailable or insufficient data")


if __name__ == "__main__":
    main()
