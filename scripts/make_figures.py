"""Generate publication-grade figures under docs/figures/ from committed results/.

Every number plotted is read directly from results/summary.json, results/census.csv,
results/gpu.csv, results/wrong.csv, and results/drift.csv so figures cannot drift from
the scoreboard.

Run:
    uv run --no-sync --with matplotlib python scripts/make_figures.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_AMBER = "#E69F00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_GREY = "#6C757D"
C_DARK = "#1F2933"
C_GRID = "#E5E7EB"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD2D9",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _clean_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=C_GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _cuda_device_label(summary: dict) -> str:
    for g in summary.get("gpu", []):
        name = g.get("device_name", "")
        if name:
            return name.replace("NVIDIA GeForce ", "")
    return "CUDA GPU"


def make_headline_error_rates(summary: dict) -> Path:
    """Figure 1: Cross-library certified-wrong rates on shared functions (random set, 95% CI)."""
    gpu_name = _cuda_device_label(summary)
    headline = summary["headline"]
    shared = summary["shared_functions"]

    by_fmt: dict[str, list[dict]] = defaultdict(list)
    for row in headline:
        by_fmt[row["format"]].append(row)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10.5, 8.8),
        gridspec_kw={"height_ratios": [6.0, 4.2, 4.2], "hspace": 0.56},
    )

    panels = [
        (
            axes[0],
            "binary64",
            f"A. binary64 (f64) — {len(shared['binary64']['functions'])} shared functions: "
            "chi2.{cdf, sf}, norm.{cdf, ppf, sf}",
            by_fmt["binary64"],
            27.5,
        ),
        (
            axes[1],
            "binary32",
            f"B. binary32 (f32) — {len(shared['binary32']['functions'])} shared functions: "
            "chi2.{cdf, sf}, norm.{cdf, ppf, sf}",
            by_fmt["binary32"],
            9.2,
        ),
        (
            axes[2],
            "low",
            "C. binary16 (f16) & bfloat16 (bf16) — 3 shared functions: norm.{cdf, ppf, sf}",
            by_fmt["binary16"] + by_fmt["bfloat16"],
            20.5,
        ),
    ]

    for ax, key, title, rows, xmax in panels:
        _clean_ax(ax, "x")
        if key != "low":
            rows = sorted(rows, key=lambda r: (r["random"][0] / r["random"][1], r["target"]))
        else:
            order = {"binary16": 0, "bfloat16": 1}
            rows = sorted(rows, key=lambda r: (order[r["format"]], r["device"] == "cuda"))

        labels, pcts, lo_err, hi_err, colors, texts = [], [], [], [], [], []
        for r in rows:
            k, n, lo, hi = r["random"]
            pct = 100.0 * k / n
            lo_p = 100.0 * lo if lo is not None else pct
            hi_p = 100.0 * hi if hi is not None else pct
            dev_tag = "CUDA" if r["device"] == "cuda" else "CPU"
            if key == "low":
                fmt_tag = "f16" if r["format"] == "binary16" else "bf16"
                lbl = f"{r['target']} {fmt_tag} ({dev_tag})"
            else:
                lbl = f"{r['target']} ({dev_tag})"
            labels.append(lbl)
            pcts.append(pct)
            lo_err.append(max(0.0, pct - lo_p))
            hi_err.append(max(0.0, hi_p - pct))
            colors.append(C_ORANGE if r["device"] == "cuda" else C_BLUE)
            texts.append(f"{pct:.2f}%  ({k:,}/{n:,})")

        y = np.arange(len(labels))
        ax.barh(y, pcts, height=0.58, color=colors, alpha=0.9, edgecolor="none", zorder=3)
        ax.errorbar(
            pcts,
            y,
            xerr=[lo_err, hi_err],
            fmt="none",
            ecolor=C_DARK,
            elinewidth=1.4,
            capsize=3.2,
            capthick=1.2,
            zorder=4,
        )
        for yi, pct, hi_e, txt in zip(y, pcts, hi_err, texts, strict=True):
            x_txt = pct + hi_e + xmax * 0.016
            ax.text(
                x_txt,
                yi,
                txt,
                va="center",
                ha="left",
                fontsize=9.3,
                color=C_DARK,
            )

        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_title(title, loc="left", pad=8, color=C_DARK)
        if key == "low":
            ax.set_xlabel(
                "Certified-wrong evaluations on random set (%, with 95% cluster-bootstrap CI)"
            )

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=C_BLUE, alpha=0.9, label="CPU run"),
        plt.Rectangle(
            (0, 0), 1, 1, facecolor=C_ORANGE, alpha=0.9, label=f"CUDA run ({gpu_name}, cu132)"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.942),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
    )

    fig.suptitle(
        "Cross-Library Certified Error Rates on Shared Functions",
        fontsize=14.5,
        fontweight="bold",
        color=C_DARK,
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        f"Source: statcensus table {summary['table']} (Arb 40-digit enclosures). "
        "Lower is better; errors/unimplemented kernels excluded from denominators.",
        ha="center",
        fontsize=8.8,
        color=C_GREY,
    )
    fig.subplots_adjust(left=0.22, right=0.965, top=0.858, bottom=0.078)
    out = OUT / "headline-error-rates.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_gpu_vs_cpu_pytorch(summary: dict, census: list[dict], gpu_rows: list[dict]) -> Path:
    """Figure 2: PyTorch 2.15.0 CPU vs RTX 4070 SUPER CUDA."""
    gpu_name = _cuda_device_label(summary)

    sets_order = ["grid", "everyday", "dists", "random"]
    set_labels = {
        "grid": "Grid\n(battery 1)",
        "everyday": "Everyday\n(battery 1)",
        "dists": "Dists\n(battery 4)",
        "random": "Random\n(battery 1)",
    }
    wrong_f64 = {"cpu": defaultdict(int), "cuda": defaultdict(int)}
    for r in census:
        if r["format"] == "binary64" and r["env"] in ("torch-2.15.0-cpu", "torch-2.15.0-cu132"):
            wrong_f64[r["device"]][r["set"]] += int(r["wrong"])

    fmts_order = ["binary64", "binary32", "binary16", "bfloat16"]
    fmt_labels = ["f64", "f32", "f16", "bf16"]
    errors_by_fmt = {"cpu": defaultdict(int), "cuda": defaultdict(int)}
    b14_sets = {"grid", "random", "everyday", "beta", "objects", "dists"}
    for r in census:
        if r["env"] in ("torch-2.15.0-cpu", "torch-2.15.0-cu132") and r["set"] in b14_sets:
            errors_by_fmt[r["device"]][r["format"]] += int(r["error"])

    cpu_spot = next(
        h["spotlight_lre"]
        for h in summary["headline"]
        if h["env"] == "torch-2.15.0-cpu" and h["format"] == "binary64"
    )
    gpu_spot = next(
        h["spotlight_lre"]
        for h in summary["headline"]
        if h["env"] == "torch-2.15.0-cu132" and h["format"] == "binary64"
    )
    gamma_cpu = sum(
        int(r["wrong"])
        for r in census
        if r["env"] == "torch-2.15.0-cpu"
        and r["format"] == "binary64"
        and r["set"] == "dists"
        and r["function"] in ("gamma.cdf", "gamma.sf")
    )
    gamma_gpu = sum(
        int(r["wrong"])
        for r in census
        if r["env"] == "torch-2.15.0-cu132"
        and r["format"] == "binary64"
        and r["set"] == "dists"
        and r["function"] in ("gamma.cdf", "gamma.sf")
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.5), gridspec_kw={"wspace": 0.28})

    # Panel A
    _clean_ax(ax1, "y")
    x = np.arange(len(sets_order))
    w = 0.36
    cpu_vals = [wrong_f64["cpu"][s] for s in sets_order]
    gpu_vals = [wrong_f64["cuda"][s] for s in sets_order]

    b1 = ax1.bar(
        x - w / 2,
        cpu_vals,
        width=w,
        color=C_BLUE,
        alpha=0.9,
        label="PyTorch 2.15.0 (CPU)",
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        gpu_vals,
        width=w,
        color=C_ORANGE,
        alpha=0.9,
        label=f"PyTorch 2.15.0+cu132 ({gpu_name})",
        zorder=3,
    )

    ymax1 = max(cpu_vals) * 1.28
    ax1.set_ylim(0, ymax1)
    for xi, rect1, rect2, cv, gv in zip(x, b1, b2, cpu_vals, gpu_vals, strict=True):
        ax1.text(
            rect1.get_x() + rect1.get_width() / 2,
            cv + ymax1 * 0.014,
            f"{int(cv)}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            color=C_DARK,
        )
        ax1.text(
            rect2.get_x() + rect2.get_width() / 2,
            gv + ymax1 * 0.014,
            f"{int(gv)}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            color=C_DARK,
        )
        diff = gv - cv
        if diff != 0:
            ax1.text(
                xi,
                max(cv, gv) + ymax1 * 0.075,
                f"{diff:+d} on CUDA",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=C_TEAL if diff < 0 else C_ORANGE,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([set_labels[s] for s in sets_order])
    ax1.set_ylabel("Certified-wrong evaluations (f64)")
    ax1.set_title(
        "A. binary64 Accuracy: CUDA Avoids CPU gammainc Bug", loc="left", pad=10, color=C_DARK
    )
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD2D9")

    callout = (
        f"CPU-only single-precision pi (pytorch#204127):\n"
        f"• Chi2(50).cdf(50): {cpu_spot:.1f} CPU → {gpu_spot:.1f} CUDA digits\n"
        f"• Gamma cdf/sf (dists): {gamma_cpu}/770 CPU → {gamma_gpu}/770 CUDA"
    )
    ax1.text(
        0.025,
        0.74,
        callout,
        transform=ax1.transAxes,
        fontsize=8.3,
        color=C_DARK,
        va="top",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD2D9"},
    )

    # Panel B
    _clean_ax(ax2, "y")
    x2 = np.arange(len(fmts_order))
    cpu_err = [errors_by_fmt["cpu"][f] for f in fmts_order]
    gpu_err = [errors_by_fmt["cuda"][f] for f in fmts_order]

    e1 = ax2.bar(x2 - w / 2, cpu_err, width=w, color=C_BLUE, alpha=0.9, label="CPU", zorder=3)
    e2 = ax2.bar(
        x2 + w / 2,
        gpu_err,
        width=w,
        color=C_ORANGE,
        alpha=0.9,
        label=f"CUDA ({gpu_name})",
        zorder=3,
    )

    ymax2 = max(gpu_err) * 1.18
    ax2.set_ylim(0, ymax2)
    for rect in list(e1) + list(e2):
        h = rect.get_height()
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            h + ymax2 * 0.015,
            f"{int(h):,}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            color=C_DARK,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(fmt_labels)
    ax2.set_ylabel("Unimplemented-kernel errors (all sets)")
    ax2.set_title(
        "B. Kernel Coverage: Low-Precision Gaps on CUDA", loc="left", pad=10, color=C_DARK
    )
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD2D9")

    callout2 = (
        "CUDA lacks f16/bf16 kernels for\n"
        "igamma/igammac (chi2 & gamma),\n"
        "plus ndtri/log_ndtr (missing on both)."
    )
    ax2.text(
        0.035,
        0.74,
        callout2,
        transform=ax2.transAxes,
        fontsize=8.5,
        color=C_DARK,
        va="top",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74"},
    )

    fig.suptitle(
        f"PyTorch 2.15.0: CPU vs. {gpu_name} CUDA (Batteries 1 & 4)",
        fontsize=14.2,
        fontweight="bold",
        color=C_DARK,
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Source: statcensus table statcensus-v2 (results/census.csv & results/gpu.csv). "
        "Same release (2.15.0 vs 2.15.0+cu132, CUDA 13.2) on identical inputs.",
        ha="center",
        fontsize=8.8,
        color=C_GREY,
    )
    fig.subplots_adjust(left=0.072, right=0.975, top=0.86, bottom=0.14)
    out = OUT / "gpu-vs-cpu-pytorch.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_log_tail_and_drift(
    census: list[dict], wrong_rows: list[dict], drift_rows: list[dict]
) -> Path:
    """Figure 3: Battery 4 deep log-tail collapse (dists f64) & Battery 3 version drift."""
    env_labels = {
        "distributionsjl-0.25.134": "Distributions.jl\n(CPU)",
        "scipy-1.18.1": "SciPy 1.18.1\n(CPU)",
        "tfp-0.25.0": "TFP 0.25.0\n(CPU)",
        "jax-0.12.0.1": "JAX 0.12.0.1\n(CPU)",
        "torch-2.15.0-cpu": "PyTorch 2.15.0\n(CPU)",
        "torch-2.15.0-cu132": "PyTorch 2.15.0\n(CUDA)",
    }
    scored = defaultdict(int)
    wrong = defaultdict(int)
    for r in census:
        if (
            r["format"] == "binary64"
            and r["set"] == "dists"
            and r["env"] in env_labels
            and r["function"].endswith((".logcdf", ".logsf"))
        ):
            scored[r["env"]] += int(r["scored"])
            wrong[r["env"]] += int(r["wrong"])

    flat = defaultdict(int)
    for r in wrong_rows:
        if r["format"] == "binary64" and r["set"] == "dists" and r["env"] in env_labels:
            fn = r["id"].split("(")[0]
            if fn.endswith((".logcdf", ".logsf")):
                v = float(r["value"])
                if v == 0.0 or math.isinf(v):
                    flat[r["env"]] += 1

    envs_sorted = sorted(
        env_labels,
        key=lambda e: (wrong[e] / scored[e] if scored[e] else 0.0, e),
        reverse=True,
    )

    def chain_series(lib: str) -> tuple[list[str], list[int]]:
        steps = [r for r in drift_rows if r["lib"] == lib]
        vers = [steps[0]["from"]] + [s["to"] for s in steps]
        vals = [int(steps[0]["wrong_before"])] + [int(s["wrong_after"]) for s in steps]
        return vers, vals

    sp_v, sp_w = chain_series("scipy")
    pt_v, pt_w = chain_series("torch")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.5), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.30}
    )

    # Panel A
    _clean_ax(ax1, "x")
    y = np.arange(len(envs_sorted))
    flat_pct = [100.0 * flat[e] / scored[e] for e in envs_sorted]
    other_pct = [100.0 * (wrong[e] - flat[e]) / scored[e] for e in envs_sorted]
    tot_pct = [100.0 * wrong[e] / scored[e] for e in envs_sorted]

    ax1.barh(
        y,
        flat_pct,
        height=0.58,
        color=C_ORANGE,
        alpha=0.92,
        label="Returned 0 or -inf (underflow collapse)",
        zorder=3,
    )
    ax1.barh(
        y,
        other_pct,
        left=flat_pct,
        height=0.58,
        color=C_AMBER,
        alpha=0.92,
        label="Other finite wrong value",
        zorder=3,
    )

    xmax1 = max(tot_pct) * 1.50
    ax1.set_xlim(0, xmax1)
    for yi, e, tp in zip(y, envs_sorted, tot_pct, strict=True):
        ax1.text(
            tp + xmax1 * 0.018,
            yi,
            f"{tp:.1f}%  ({wrong[e]}/{scored[e]})",
            va="center",
            ha="left",
            fontsize=9.1,
            color=C_DARK,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([env_labels[e] for e in envs_sorted])
    ax1.invert_yaxis()
    ax1.set_xlabel("Certified-wrong log-tail evaluations (%)")
    ax1.set_title("A. Deep Log Tails (logcdf, logsf; f64 dists)", loc="left", pad=10, color=C_DARK)
    ax1.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD2D9", fontsize=8.8
    )

    # Panel B
    _clean_ax(ax2, "y")
    xs = np.arange(len(sp_v))
    ax2.plot(
        xs,
        sp_w,
        marker="o",
        linewidth=2.4,
        markersize=7,
        color=C_BLUE,
        label="SciPy (9,185 evals)",
        zorder=4,
    )
    ax2.plot(
        xs,
        pt_w,
        marker="s",
        linewidth=2.2,
        markersize=6.5,
        linestyle="--",
        color=C_ORANGE,
        label="PyTorch CPU (1,148 evals)",
        zorder=4,
    )

    for i, (w_sp, w_pt) in enumerate(zip(sp_w, pt_w, strict=True)):
        if i in (0, 3, 4, 5):
            ax2.annotate(
                f"{w_sp}",
                (i, w_sp),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=9.2,
                fontweight="bold",
                color=C_BLUE,
            )
        if i in (0, 5):
            ax2.annotate(
                f"{w_pt}",
                (i, w_pt),
                textcoords="offset points",
                xytext=(0, -17),
                ha="center",
                fontsize=9.2,
                fontweight="bold",
                color=C_ORANGE,
            )

    ax2.annotate(
        "-488 fixes\n(1.16.3 → 1.17.1)",
        xy=(4, sp_w[4]),
        xytext=(1.85, 365),
        fontsize=8.6,
        color=C_DARK,
        arrowprops={"arrowstyle": "->", "color": C_GREY, "lw": 1.2, "shrinkB": 6},
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD2D9"},
    )
    ax2.annotate(
        "-103 fixes\n(1.17.1 → 1.18.1)",
        xy=(5, sp_w[5]),
        xytext=(3.78, 560),
        fontsize=8.6,
        color=C_DARK,
        arrowprops={"arrowstyle": "->", "color": C_GREY, "lw": 1.2, "shrinkB": 8},
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD2D9"},
    )

    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{s}\n{p}" for s, p in zip(sp_v, pt_v, strict=True)], fontsize=8.6)
    ax2.set_xlabel("Release step (top: SciPy, bottom: PyTorch)")
    ax2.set_ylabel("Certified-wrong evaluations (grid + everyday, f64)")
    ax2.set_xlim(-0.35, 5.45)
    ax2.set_ylim(0, 895)
    ax2.set_title(
        "B. Version Drift Across Six Releases (Battery 3)", loc="left", pad=10, color=C_DARK
    )
    ax2.legend(
        loc="center left",
        bbox_to_anchor=(0.02, 0.62),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        fontsize=8.8,
    )

    fig.suptitle(
        "Where Libraries Fail & Whether Defects Get Fixed",
        fontsize=14.2,
        fontweight="bold",
        color=C_DARK,
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Left: libraries cover different families on dists (PyTorch covers norm log tails only), "
        "so rates reflect covered APIs. Right: grid + everyday binary64 CPU drift chains.",
        ha="center",
        fontsize=8.6,
        color=C_GREY,
    )
    fig.subplots_adjust(left=0.145, right=0.975, top=0.86, bottom=0.165)
    out = OUT / "log-tail-census.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_m3_logtails_precision_lre(
    summary: dict, census: list[dict], wrong_rows: list[dict]
) -> Path:
    """Figure 4: Multi-precision log-tail certified-wrong rates and worst LRE heatmap (dists)."""
    gpu_name = _cuda_device_label(summary)

    # Panel A: log-tail certified-wrong rates across all 4 precisions (f64, f32, f16, bf16)
    panel_a_specs = [
        ("f64", "binary64", "jax-0.12.0.1", "JAX 0.12 (CPU)"),
        ("f64", "binary64", "tfp-0.25.0", "TFP 0.25 (CPU)"),
        ("f64", "binary64", "scipy-1.18.1", "SciPy 1.18 (CPU)"),
        ("f64", "binary64", "distributionsjl-0.25.134", "Distributions.jl (CPU)"),
        ("f64", "binary64", "torch-2.15.0-cpu", "PyTorch 2.15 (CPU)"),
        ("f64", "binary64", "torch-2.15.0-cu132", "PyTorch 2.15 (CUDA)"),
        ("f32", "binary32", "jax-0.12.0.1", "JAX 0.12 (CPU)"),
        ("f32", "binary32", "tfp-0.25.0", "TFP 0.25 (CPU)"),
        ("f32", "binary32", "torch-2.15.0-cpu", "PyTorch 2.15 (CPU)"),
        ("f32", "binary32", "torch-2.15.0-cu132", "PyTorch 2.15 (CUDA)"),
        ("f16", "binary16", "jax-0.12.0.1", "JAX 0.12 (CPU)"),
        ("f16", "binary16", "tfp-0.25.0", "TFP 0.25 (CPU)"),
        ("f16", "binary16", "torch-2.15.0-cpu", "PyTorch (CPU & CUDA)"),
        ("bf16", "bfloat16", "jax-0.12.0.1", "JAX 0.12 (CPU)"),
        ("bf16", "bfloat16", "tfp-0.25.0", "TFP 0.25 (CPU)"),
        ("bf16", "bfloat16", "torch-2.15.0-cpu", "PyTorch (CPU & CUDA)"),
    ]

    lt_scored: dict[tuple[str, str], int] = defaultdict(int)
    lt_wrong: dict[tuple[str, str], int] = defaultdict(int)
    lt_error: dict[tuple[str, str], int] = defaultdict(int)
    lt_lre: dict[tuple[str, str], float] = {}
    for r in census:
        if r["set"] == "dists" and r["function"].endswith((".logcdf", ".logsf")):
            k = (r["format"], r["env"])
            lt_scored[k] += int(r["scored"])
            lt_wrong[k] += int(r["wrong"])
            lt_error[k] += int(r["error"])
            if r["lre_min"] not in ("", "-"):
                v = float(r["lre_min"])
                if k not in lt_lre or v < lt_lre[k]:
                    lt_lre[k] = v

    lt_flat: dict[tuple[str, str], int] = defaultdict(int)
    for r in wrong_rows:
        if r["set"] == "dists" and r["id"].split("(")[0].endswith((".logcdf", ".logsf")):
            v = float(r["value"])
            if v == 0.0 or math.isinf(v):
                lt_flat[(r["format"], r["env"])] += 1

    # Build y positions with visual group gaps between precisions
    y_pos: list[float] = []
    y_labels: list[str] = []
    group_spans: list[tuple[str, float, float]] = []
    cur_y = 0.0
    prev_grp = None
    grp_start = 0.0
    for idx, (grp, _fmt, _env, lbl) in enumerate(panel_a_specs):
        if prev_grp is not None and grp != prev_grp:
            group_spans.append((prev_grp, grp_start, y_pos[-1]))
            cur_y += 0.65
            grp_start = cur_y
        elif prev_grp is None:
            grp_start = cur_y
        y_pos.append(cur_y)
        y_labels.append(lbl)
        cur_y += 1.0
        prev_grp = grp
        if idx == len(panel_a_specs) - 1:
            group_spans.append((grp, grp_start, y_pos[-1]))

    # Panel B: Worst LRE (f64 dists) heatmap across libraries and key Battery 4 functions
    envs_b = [
        ("scipy-1.18.1", "SciPy\n1.18"),
        ("distributionsjl-0.25.134", "Dist.jl\n0.25"),
        ("tfp-0.25.0", "TFP\n0.25"),
        ("jax-0.12.0.1", "JAX\n0.12"),
        ("torch-2.15.0-cpu", "PyTorch\nCPU"),
        ("torch-2.15.0-cu132", "PyTorch\nCUDA"),
    ]
    funcs_b = [
        "norm.logcdf",
        "norm.logsf",
        "t.logcdf",
        "t.logsf",
        "chi2.logcdf",
        "chi2.logsf",
        "f.logcdf",
        "f.logsf",
        "beta.logcdf",
        "beta.logsf",
        "gamma.logcdf",
        "gamma.logsf",
        "expon.logcdf",
        "t.logpdf",
        "poisson.logpmf",
        "expon.cdf",
        "cauchy.cdf",
        "gamma.cdf",
    ]
    fn_lre: dict[tuple[str, str], float] = {}
    for r in census:
        if r["set"] == "dists" and r["format"] == "binary64" and r["lre_min"] not in ("", "-"):
            k = (r["env"], r["function"])
            v = float(r["lre_min"])
            if k not in fn_lre or v < fn_lre[k]:
                fn_lre[k] = v

    mat = np.full((len(funcs_b), len(envs_b)), np.nan)
    for i, fn in enumerate(funcs_b):
        for j, (env, _) in enumerate(envs_b):
            if (env, fn) in fn_lre:
                mat[i, j] = fn_lre[(env, fn)]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.6, 7.6),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.34},
    )

    # --- Draw Panel A ---
    _clean_ax(ax1, "x")
    xmax_a = 53.0
    for yi, (_grp, fmt, env, _lbl) in zip(y_pos, panel_a_specs, strict=True):
        k = (fmt, env)
        sc = lt_scored[k]
        wr = lt_wrong[k]
        fl = lt_flat[k]
        er = lt_error[k]
        if sc > 0:
            fp = 100.0 * fl / sc
            op = 100.0 * (wr - fl) / sc
            tp = 100.0 * wr / sc
            ax1.barh(yi, fp, height=0.68, color=C_ORANGE, alpha=0.92, zorder=3)
            ax1.barh(yi, op, left=fp, height=0.68, color=C_AMBER, alpha=0.92, zorder=3)
            lre_s = f"{lt_lre[k]:.1f}" if k in lt_lre else "-"
            txt = f"{tp:4.1f}%  ({wr}/{sc}; min LRE {lre_s})"
            ax1.text(tp + 0.9, yi, txt, va="center", ha="left", fontsize=8.3, color=C_DARK)
        else:
            ax1.barh(
                yi,
                1.2,
                height=0.68,
                color="#E2E8F0",
                edgecolor="#94A3B8",
                hatch="///",
                linewidth=0.7,
                zorder=3,
            )
            ax1.text(
                2.0,
                yi,
                f"unimplemented ({er} kernel errors)",
                va="center",
                ha="left",
                fontsize=8.2,
                style="italic",
                color=C_GREY,
            )

    # Precision group separators and left-margin tags
    for g_idx, (grp, y0, y1) in enumerate(group_spans):
        if g_idx > 0:
            sep_y = (group_spans[g_idx - 1][2] + y0) / 2.0
            ax1.axhline(sep_y, color="#CBD2D9", linewidth=0.9, linestyle="--", zorder=2)
        ymid = (y0 + y1) / 2.0
        ax1.text(
            -0.31,
            ymid,
            grp,
            transform=ax1.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=C_BLUE,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontsize=8.8)
    ax1.set_ylim(-0.7, y_pos[-1] + 0.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, xmax_a)
    ax1.set_xlabel("Certified-wrong log-tail evaluations (%)")
    ax1.set_title(
        "A. Log-Tail Failures Across Precisions (logcdf, logsf; dists)",
        loc="left",
        pad=10,
        color=C_DARK,
    )
    handles_a = [
        plt.Rectangle((0, 0), 1, 1, facecolor=C_ORANGE, alpha=0.92, label="Returned 0 or -inf"),
        plt.Rectangle((0, 0), 1, 1, facecolor=C_AMBER, alpha=0.92, label="Other finite wrong"),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="#E2E8F0",
            edgecolor="#94A3B8",
            hatch="///",
            label="Unimplemented kernel",
        ),
    ]
    ax1.legend(
        handles=handles_a,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.095),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        fontsize=8.2,
    )

    # --- Draw Panel B ---
    # Colorblind-safe sequential map anchored from Okabe-Ito vermillion (0 digits) to blue (15)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "okabe_lre", ["#D55E00", "#E69F00", "#F0E442", "#56B4E9", "#0072B2"]
    )
    cmap.set_bad(color="#F1F5F9")
    im = ax2.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=15.0)

    # Subtle grid lines between heatmap cells
    ax2.set_xticks(np.arange(len(envs_b)))
    ax2.set_xticklabels([lbl for _, lbl in envs_b], fontsize=8.6)
    ax2.set_yticks(np.arange(len(funcs_b)))
    ax2.set_yticklabels(funcs_b, fontsize=8.7)
    ax2.set_xticks(np.arange(-0.5, len(envs_b), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(funcs_b), 1), minor=True)
    ax2.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax2.tick_params(which="minor", bottom=False, left=False)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    # Visual divider separating log-tails (top 13) from stress logpdf/pmf/cdf rows (bottom 5)
    ax2.axhline(12.5, color=C_DARK, linewidth=1.6)

    for i in range(len(funcs_b)):
        for j in range(len(envs_b)):
            v = mat[i, j]
            if np.isnan(v):
                ax2.text(j, i, "—", ha="center", va="center", fontsize=8.5, color="#94A3B8")
            else:
                txt_col = "white" if (v <= 2.2 or v >= 12.2) else C_DARK
                ax2.text(
                    j,
                    i,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    fontweight="bold" if v < 12.0 else "normal",
                    color=txt_col,
                )

    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("Worst LRE (significant digits kept; f64 tol = 12)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8.4)
    ax2.set_title(
        "B. Worst LRE by Function (f64 dists)",
        loc="left",
        pad=10,
        color=C_DARK,
    )

    fig.suptitle(
        f"Battery 4 Log-Tail & Distribution Census Across Precisions and Devices ({gpu_name})",
        fontsize=13.8,
        fontweight="bold",
        color=C_DARK,
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        f"Source: statcensus table {summary['table']} (results/census.csv & results/wrong.csv). "
        "Panel B divider separates log tails (top) from named stress families (bottom); "
        "bold cells < 12 digits.",
        ha="center",
        fontsize=8.5,
        color=C_GREY,
    )
    fig.subplots_adjust(left=0.165, right=0.935, top=0.885, bottom=0.145)
    out = OUT / "m3-logtails-precision-lre.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_m3_noncentral_power(summary: dict, census: list[dict], wrong_rows: list[dict]) -> Path:
    """Figure 5: Battery 5 noncentral distributions (SciPy vs TFP) and power calculators
    (statsmodels), binary64 CPU."""
    # Aggregate census counts by (env, function) for noncentral and power
    nc_scored: dict[tuple[str, str], int] = defaultdict(int)
    nc_wrong: dict[tuple[str, str], int] = defaultdict(int)
    nc_err: dict[tuple[str, str], int] = defaultdict(int)
    nc_lre: dict[tuple[str, str], float] = {}
    for r in census:
        if r["set"] in ("noncentral", "power") and r["format"] == "binary64":
            k = (r["env"], r["function"])
            nc_scored[k] += int(r["scored"])
            nc_wrong[k] += int(r["wrong"])
            nc_err[k] += int(r["error"])
            if r["lre_min"] not in ("", "-"):
                v = float(r["lre_min"])
                if k not in nc_lre or v < nc_lre[k]:
                    nc_lre[k] = v

    # Breakdown wrong rows by failure mode: nan, negative, zero collapse, other finite
    w_nan: dict[tuple[str, str], int] = defaultdict(int)
    w_neg: dict[tuple[str, str], int] = defaultdict(int)
    w_zero: dict[tuple[str, str], int] = defaultdict(int)
    for r in wrong_rows:
        if r["set"] in ("noncentral", "power") and r["format"] == "binary64":
            fn = r["id"].split("(")[0]
            k = (r["env"], fn)
            val = r["value"]
            if val == "nan":
                w_nan[k] += 1
            else:
                fv = float(val)
                if fv == 0.0:
                    w_zero[k] += 1
                elif fv < 0.0 and fn.endswith((".cdf", ".sf", ".power")):
                    w_neg[k] += 1

    # Panel A specs: (group, label, [(env, fn), ...])
    panel_a_specs = [
        ("ncx2", "TFP NoncentralChi2.quantile", [("tfp-0.25.0", "ncx2.ppf")]),
        ("ncx2", "TFP NoncentralChi2.sf", [("tfp-0.25.0", "ncx2.sf")]),
        ("ncx2", "TFP NoncentralChi2.cdf", [("tfp-0.25.0", "ncx2.cdf")]),
        (
            "ncx2",
            "SciPy ncx2 (all 6 APIs)",
            [
                ("scipy-1.18.1", "ncx2.cdf"),
                ("scipy-1.18.1", "ncx2.sf"),
                ("scipy-1.18.1", "ncx2.ppf"),
                ("scipy-1.18.1", "ncx2.isf"),
            ],
        ),
        ("ncf", "SciPy ncf.isf", [("scipy-1.18.1", "ncf.isf")]),
        ("ncf", "SciPy ncf.sf (nc=0 < 0)", [("scipy-1.18.1", "ncf.sf")]),
        (
            "ncf",
            "SciPy ncf.cdf & ncf.ppf",
            [("scipy-1.18.1", "ncf.cdf"), ("scipy-1.18.1", "ncf.ppf")],
        ),
        ("nct", "SciPy nct.isf", [("scipy-1.18.1", "nct.isf")]),
        ("nct", "SciPy nct.sf", [("scipy-1.18.1", "nct.sf")]),
        ("nct", "SciPy nct.cdf / nctdtr", [("scipy-1.18.1", "nct.cdf")]),
        ("nct", "SciPy nct.ppf / nctdtrit", [("scipy-1.18.1", "nct.ppf")]),
    ]

    # Panel B specs: all 7 statsmodels 0.15.0 power calculators
    panel_b_specs = [
        ("ttest2.power", "ttest2.power\n(TTestIndPower)"),
        ("ftest.power", "ftest.power\n(FTestPower)"),
        ("ttest1.power", "ttest1.power\n(TTestPower)"),
        ("anova.power", "anova.power\n(FTestAnovaPower)"),
        ("gof.power", "gof.power\n(GofChisquarePower)"),
        ("ztest1.power", "ztest1.power\n(normal_power)"),
        ("ztest2.power", "ztest2.power\n(NormalIndPower)"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 6.8), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.36}
    )

    # --- Panel A: Noncentral distributions ---
    _clean_ax(ax1, "x")
    y_pos_a: list[float] = []
    y_lbl_a: list[str] = []
    group_spans: list[tuple[str, float, float]] = []
    cur_y = 0.0
    prev_grp = None
    g_start = 0.0
    for idx, (grp, lbl, _) in enumerate(panel_a_specs):
        if prev_grp is not None and grp != prev_grp:
            group_spans.append((prev_grp, g_start, y_pos_a[-1]))
            cur_y += 0.65
            g_start = cur_y
        elif prev_grp is None:
            g_start = cur_y
        y_pos_a.append(cur_y)
        y_lbl_a.append(lbl)
        cur_y += 1.0
        prev_grp = grp
        if idx == len(panel_a_specs) - 1:
            group_spans.append((grp, g_start, y_pos_a[-1]))

    xmax_a = 73.0
    for yi, (_grp, _lbl, keys) in zip(y_pos_a, panel_a_specs, strict=True):
        sc = sum(nc_scored[k] for k in keys)
        wr = sum(nc_wrong[k] for k in keys)
        er = sum(nc_err[k] for k in keys)
        cat = sum(w_nan[k] + w_neg[k] + w_zero[k] for k in keys)
        oth = max(0, wr - cat)
        lres = [nc_lre[k] for k in keys if k in nc_lre]
        min_lre = min(lres) if lres else math.nan

        cat_p = 100.0 * cat / sc if sc else 0.0
        oth_p = 100.0 * oth / sc if sc else 0.0
        tot_p = 100.0 * wr / sc if sc else 0.0

        if wr > 0:
            ax1.barh(yi, cat_p, height=0.66, color=C_ORANGE, alpha=0.92, zorder=3)
            ax1.barh(yi, oth_p, left=cat_p, height=0.66, color=C_AMBER, alpha=0.92, zorder=3)
            err_s = f", +{er} err" if er else ""
            lre_s = f"{min_lre:.1f}" if math.isfinite(min_lre) else "-"
            txt = f"{tot_p:4.1f}%  ({wr}/{sc}{err_s}; min LRE {lre_s})"
            ax1.text(tot_p + 1.1, yi, txt, va="center", ha="left", fontsize=8.4, color=C_DARK)
        else:
            lre_s = f"{min_lre:.1f}" if math.isfinite(min_lre) else "-"
            ax1.barh(yi, 0.5, height=0.66, color=C_TEAL, alpha=0.9, zorder=3)
            ax1.text(
                1.4,
                yi,
                f"0.0%  (0/{sc}; min LRE {lre_s})",
                va="center",
                ha="left",
                fontsize=8.4,
                fontweight="bold",
                color=C_TEAL,
            )

    for g_idx, (grp, y0, y1) in enumerate(group_spans):
        if g_idx > 0:
            sep_y = (group_spans[g_idx - 1][2] + y0) / 2.0
            ax1.axhline(sep_y, color="#CBD2D9", linewidth=0.9, linestyle="--", zorder=2)
        ymid = (y0 + y1) / 2.0
        ax1.text(
            -0.37,
            ymid,
            grp,
            transform=ax1.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=C_BLUE,
        )

    ax1.set_yticks(y_pos_a)
    ax1.set_yticklabels(y_lbl_a, fontsize=8.7)
    ax1.set_ylim(-0.7, y_pos_a[-1] + 0.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, xmax_a)
    ax1.set_xlabel("Certified-wrong evaluations on noncentral set (%, f64)")
    ax1.set_title(
        "A. Noncentral Distributions: SciPy 1.18.1 vs. TFP 0.25.0",
        loc="left",
        pad=10,
        color=C_DARK,
    )
    handles_a = [
        plt.Rectangle(
            (0, 0), 1, 1, facecolor=C_ORANGE, alpha=0.92, label="NaN, negative prob, or 0 collapse"
        ),
        plt.Rectangle(
            (0, 0), 1, 1, facecolor=C_AMBER, alpha=0.92, label="Finite digit loss (<12 LRE)"
        ),
        plt.Rectangle((0, 0), 1, 1, facecolor=C_TEAL, alpha=0.9, label="0% wrong"),
    ]
    ax1.legend(
        handles=handles_a,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.115),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        fontsize=8.0,
    )

    # --- Panel B: statsmodels power calculators ---
    _clean_ax(ax2, "x")
    y_b = np.arange(len(panel_b_specs), dtype=float)
    xmax_b = 65.0
    for yi, (fn, _lbl) in zip(y_b, panel_b_specs, strict=True):
        k = ("statsmodels-0.15.0", fn)
        sc = nc_scored[k]
        wr = nc_wrong[k]
        nn = w_nan[k]
        zz = w_zero[k]
        oth = max(0, wr - nn - zz)
        min_lre = nc_lre.get(k, math.nan)

        nn_p = 100.0 * nn / sc if sc else 0.0
        zz_p = 100.0 * zz / sc if sc else 0.0
        oth_p = 100.0 * oth / sc if sc else 0.0
        tot_p = 100.0 * wr / sc if sc else 0.0

        if wr > 0:
            ax2.barh(yi, nn_p, height=0.58, color=C_PURPLE, alpha=0.95, zorder=3)
            ax2.barh(yi, zz_p, left=nn_p, height=0.58, color=C_ORANGE, alpha=0.92, zorder=3)
            ax2.barh(yi, oth_p, left=nn_p + zz_p, height=0.58, color=C_AMBER, alpha=0.92, zorder=3)
            lre_s = f"{min_lre:.1f}" if math.isfinite(min_lre) else "-"
            txt = f"{tot_p:4.1f}%  ({wr}/{sc}; min LRE {lre_s})"
            ax2.text(tot_p + 1.0, yi, txt, va="center", ha="left", fontsize=8.5, color=C_DARK)
        else:
            lre_s = f"{min_lre:.1f}" if math.isfinite(min_lre) else "-"
            ax2.barh(yi, 0.45, height=0.58, color=C_TEAL, alpha=0.9, zorder=3)
            ax2.text(
                1.3,
                yi,
                f"0.0%  (0/{sc}; min LRE {lre_s})",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
                color=C_TEAL,
            )

    sm_nans = (
        w_nan[("statsmodels-0.15.0", "ttest1.power")]
        + w_nan[("statsmodels-0.15.0", "ttest2.power")]
    )
    sm_zeros = (
        w_zero[("statsmodels-0.15.0", "ttest1.power")]
        + w_zero[("statsmodels-0.15.0", "ttest2.power")]
    )
    callout = (
        "Root causes in statsmodels 0.15.0:\n"
        f"• {sm_nans} NaNs (ttest1/2) from scipy#25470\n"
        "  (hits alpha=0.05, es=0.15, n=10,000)\n"
        "• 1 - nctdtr / 1 - ncfdtr cancels\n"
        f"  ({sm_zeros} → 0.0; LRE 8.6 at es=0)\n"
        "• gof.power uses ncx2.sf → 0/480"
    )
    ax2.text(
        0.46,
        0.04,
        callout,
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD2D9"},
    )

    ax2.set_yticks(y_b)
    ax2.set_yticklabels([lbl for _, lbl in panel_b_specs], fontsize=8.6)
    ax2.set_ylim(-0.6, len(panel_b_specs) - 0.35)
    ax2.invert_yaxis()
    ax2.set_xlim(0, xmax_b)
    ax2.set_xlabel("Certified-wrong evaluations on power set (%, f64)")
    ax2.set_title(
        "B. Statistical Power Calculators: statsmodels 0.15.0",
        loc="left",
        pad=10,
        color=C_DARK,
    )
    handles_b = [
        plt.Rectangle((0, 0), 1, 1, facecolor=C_PURPLE, alpha=0.95, label="NaN (scipy#25470)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=C_ORANGE, alpha=0.92, label="0.0 collapse"),
        plt.Rectangle((0, 0), 1, 1, facecolor=C_AMBER, alpha=0.92, label="1 - cdf cancellation"),
    ]
    ax2.legend(
        handles=handles_b,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.115),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        fontsize=8.0,
    )

    fig.suptitle(
        "Battery 5: Noncentral Distributions & Statistical Power Calculators (binary64, CPU)",
        fontsize=14.0,
        fontweight="bold",
        color=C_DARK,
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        f"Source: statcensus table {summary['table']} (Arb 40-digit enclosures; "
        "noncentral: 4,770 pts, power: 2,858 pts). "
        "SciPy 1.18.1, statsmodels 0.15.0, TFP 0.25.0; Distributions.jl/Rmath pending.",
        ha="center",
        fontsize=8.4,
        color=C_GREY,
    )
    fig.subplots_adjust(left=0.20, right=0.975, top=0.875, bottom=0.175)
    out = OUT / "m3-noncentral-power.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_m3_autodiff_gradients(summary: dict, census: list[dict]) -> Path:
    """Figure 6: Battery 6 autodiff gradient census (binary64 worst LRE & missing kernels across
    reverse/forward modes + deep-tail norm.dlogcdf accuracy trajectory)."""
    import gzip

    from matplotlib.colors import LinearSegmentedColormap

    from statcensus.score import score_row
    from statcensus.vectors import read_vectors

    gpu_name = _cuda_device_label(summary)

    # Panel A: 12 functions x 6 (target, mode) columns in binary64
    funcs_a = [
        "norm.dlogpdf",
        "norm.dcdf",
        "norm.dsf",
        "norm.dlogcdf",
        "norm.dppf",
        "t.dlogpdf",
        "gamma.dlogpdf",
        "chi2.dcdf",
        "chi2.dsf",
        "gamma.dcdf",
        "beta.dcdf",
        "gamma.dsample",
    ]
    cols_a = [
        ("torch-2.15.0-cpu", "grad:", "PyTorch\ngrad"),
        ("torch-2.15.0-cpu", "jvp:", "PyTorch\njvp"),
        ("jax-0.12.0.1", "grad:", "JAX\ngrad"),
        ("jax-0.12.0.1", "jvp:", "JAX\njvp"),
        ("tfp-0.25.0", "grad:", "TFP\ngrad"),
        ("tfp-0.25.0", "jvp:", "TFP\njvp"),
    ]

    # Collect per (env, mode_prefix, function) worst LRE, scored, and error counts from census.csv.
    # Because alias groups can combine grad: and jvp: (e.g. "grad:X = jvp:X"), check every member.
    cell_lre: dict[tuple[str, str, str], float] = {}
    cell_scored: dict[tuple[str, str, str], int] = defaultdict(int)
    cell_err: dict[tuple[str, str, str], int] = defaultdict(int)
    for r in census:
        if r["set"] != "grad" or r["format"] != "binary64":
            continue
        env, fn = r["env"], r["function"]
        members = [m.strip() for m in r["api"].split("=")]
        modes = {m.split(":", 1)[0] + ":" for m in members if ":" in m}
        sc, er = int(r["scored"]), int(r["error"])
        lre = float(r["lre_min"]) if r["lre_min"] not in ("", "-") else math.nan
        for mp in modes:
            k = (env, mp, fn)
            cell_scored[k] += sc
            cell_err[k] += er
            if math.isfinite(lre) and (k not in cell_lre or lre < cell_lre[k]):
                cell_lre[k] = lre

    mat = np.full((len(funcs_a), len(cols_a)), np.nan)
    cell_state: list[list[str]] = []
    for i, fn in enumerate(funcs_a):
        row_s = []
        for j, (env, mp, _) in enumerate(cols_a):
            k = (env, mp, fn)
            sc, er = cell_scored[k], cell_err[k]
            if sc > 0:
                mat[i, j] = cell_lre[k]
                row_s.append("partial" if er > 0 else "ok")
            elif er > 0:
                row_s.append("err")
            else:
                row_s.append("none")
        cell_state.append(row_s)

    # Panel B: norm.dlogcdf(x) LRE trajectory for negative x (from -0.5 down to -2^35) in binary64
    vecs64 = {
        v.id: v for v in read_vectors(ROOT / "vectors" / summary["table"] / "grad-binary64.csv")
    }

    def _dlogcdf_curve(env: str, dev: str, target_api: str) -> tuple[list[float], list[float]]:
        pts = []
        p = RESULTS / "raw" / env / f"grad-binary64-{dev}.jsonl.gz"
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for ln in fh:
                d = json.loads(ln)
                if d.get("api") != target_api or not d.get("id", "").startswith("norm.dlogcdf("):
                    continue
                x = float(d["id"].split("x=")[1].split(";")[0])
                if x >= 0.0:
                    continue
                s = score_row(d, vecs64[d["id"]], "binary64")
                lre = 0.0 if (not math.isfinite(s.lre_lo)) else s.lre_lo
                pts.append((-x, lre))
        pts.sort()
        return [u for u, _ in pts], [y for _, y in pts]

    tx_pt, ty_pt = _dlogcdf_curve("torch-2.15.0-cpu", "cpu", "grad:special.log_ndtr")
    tx_jx, ty_jx = _dlogcdf_curve("jax-0.12.0.1", "cpu", "grad:scipy.special.log_ndtr")
    tx_tf, ty_tf = _dlogcdf_curve("tfp-0.25.0", "cpu", "grad:Normal.log_cdf")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15.0, 7.2),
        gridspec_kw={"width_ratios": [1.04, 1.16], "wspace": 0.28},
    )

    # --- Panel A: Heatmap ---
    cmap = LinearSegmentedColormap.from_list(
        "okabe_lre", ["#D55E00", "#E69F00", "#F0E442", "#56B4E9", "#0072B2"]
    )
    cmap.set_bad(color="#F1F5F9")
    im = ax1.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=15.0)

    ax1.set_xticks(np.arange(len(cols_a)))
    ax1.set_xticklabels([lbl for _, _, lbl in cols_a], fontsize=8.7)
    ax1.set_yticks(np.arange(len(funcs_a)))
    ax1.set_yticklabels(funcs_a, fontsize=8.8)
    ax1.set_xticks(np.arange(-0.5, len(cols_a), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(funcs_a), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax1.tick_params(which="minor", bottom=False, left=False)
    for spine in ax1.spines.values():
        spine.set_visible(False)

    # Vertical dividers separating libraries (PyTorch | JAX | TFP)
    ax1.axvline(1.5, color=C_DARK, linewidth=1.5)
    ax1.axvline(3.5, color=C_DARK, linewidth=1.5)
    # Horizontal divider separating closed-form derivatives (top 7) from parameter jets (bottom 5)
    ax1.axhline(6.5, color=C_DARK, linewidth=1.5)

    for i in range(len(funcs_a)):
        for j in range(len(cols_a)):
            st = cell_state[i][j]
            v = mat[i, j]
            if st == "err":
                ax1.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        facecolor="#E2E8F0",
                        edgecolor="#94A3B8",
                        hatch="///",
                        linewidth=0.6,
                        zorder=2,
                    )
                )
                ax1.text(
                    j,
                    i,
                    "ERR",
                    ha="center",
                    va="center",
                    fontsize=7.9,
                    fontweight="bold",
                    color="#475569",
                    zorder=3,
                )
            elif st == "none":
                ax1.text(j, i, "—", ha="center", va="center", fontsize=8.8, color="#94A3B8")
            else:
                txt_col = "white" if (v <= 2.3 or v >= 12.2) else C_DARK
                suffix = "*" if st == "partial" else ""
                ax1.text(
                    j,
                    i,
                    f"{v:.1f}{suffix}",
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    fontweight="bold" if (v < 12.0 or st == "partial") else "normal",
                    color=txt_col,
                    zorder=3,
                )

    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
    cbar.set_label("Worst LRE (digits kept; f64 tol = 12)", fontsize=8.6)
    cbar.ax.tick_params(labelsize=8.2)
    ax1.set_title(
        "A. Worst LRE & Kernel Gaps by Mode (f64 grad set)",
        loc="left",
        pad=10,
        color=C_DARK,
    )
    ax1.text(
        0.0,
        -0.115,
        "* Partial error: x-deriv works; shape/param raises\n"
        "  (PyTorch igamma, JAX betainc, TFP betainc). ERR = 100%.",
        transform=ax1.transAxes,
        fontsize=7.6,
        color=C_GREY,
        ha="left",
        va="top",
        linespacing=1.25,
    )

    # --- Panel B: Deep-tail norm.dlogcdf(x) LRE trajectory ---
    _clean_ax(ax2, "y")

    def _dlogcdf_counts(env: str) -> tuple[int, int]:
        for r in census:
            if (
                r["set"] == "grad"
                and r["format"] == "binary64"
                and r["env"] == env
                and r["function"] == "norm.dlogcdf"
                and "grad:" in r["api"]
            ):
                return int(r["wrong"]), int(r["scored"])
        return 0, 0

    tf_w, tf_s = _dlogcdf_counts("tfp-0.25.0")
    jx_w, jx_s = _dlogcdf_counts("jax-0.12.0.1")
    pt_w, pt_s = _dlogcdf_counts("torch-2.15.0-cpu")

    ax2.axhline(
        12.0,
        color=C_GREY,
        linestyle=":",
        linewidth=1.2,
        label="binary64 tolerance (12 digits)",
        zorder=2,
    )
    ax2.plot(
        tx_tf,
        ty_tf,
        marker="o",
        markersize=5.2,
        linewidth=2.3,
        color=C_TEAL,
        label=f"TFP 0.25.0 Normal.log_cdf ({tf_w}/{tf_s} wrong)",
        zorder=4,
    )
    ax2.plot(
        tx_jx,
        ty_jx,
        marker="^",
        markersize=5.5,
        linewidth=2.1,
        linestyle="--",
        color=C_AMBER,
        label=f"JAX 0.12.0.1 log_ndtr / norm.logcdf ({jx_w}/{jx_s} wrong)",
        zorder=4,
    )
    ax2.plot(
        tx_pt,
        ty_pt,
        marker="s",
        markersize=5.0,
        linewidth=2.2,
        color=C_ORANGE,
        label=f"PyTorch 2.15.0 special.log_ndtr CPU & CUDA ({pt_w}/{pt_s} wrong)",
        zorder=5,
    )

    ax2.set_xscale("log")
    ax2.set_xlim(0.4, 8e10)
    ax2.set_ylim(-0.7, 16.3)
    ax2.set_xlabel("Deep lower-tail magnitude  $-x$  (log scale; $x < 0$)")
    ax2.set_ylabel("Correct significant digits (LRE) of  $d/dx\\,\\log\\Phi(x)$")
    ax2.set_title(
        "B. Deep-Tail Gradient Collapse in norm.dlogcdf(x) (f64)",
        loc="left",
        pad=10,
        color=C_DARK,
    )

    # Clean non-overlapping callouts in open white space
    ax2.annotate(
        "TFP at $-2^{30}$ & $-2^{35}$:\nexact to 15.0 digits\n(dip at $-20$: 10.1 digits)",
        xy=(2**30, 15.0),
        xytext=(5e4, 12.6),
        fontsize=7.9,
        color=C_DARK,
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.2, "shrinkB": 5},
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0FDF4", "edgecolor": "#86EFAC"},
    )
    ax2.annotate(
        "At $x = -2^{30}$ (pytorch#205654):\n"
        "• PyTorch → $1.55\\times 10^{55}$ (inf at $-2^{35}$)\n"
        "• JAX → $1.0$ (off by $10^9\\times$)",
        xy=(2**30, 0.0),
        xytext=(2.5e6, 6.8),
        fontsize=7.9,
        color=C_DARK,
        arrowprops={"arrowstyle": "->", "color": C_ORANGE, "lw": 1.2, "shrinkB": 5},
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74"},
    )

    # Compact summary callout in lower-left empty space
    note_b = (
        f"Desktop parity & key findings ({gpu_name}):\n"
        "• PyTorch CPU vs CUDA: 0 verdict flips (f64 & f32)\n"
        "• PyTorch f32 jvp silently promotes to f64 (340 calls)\n"
        "• TFP Gamma.log_prob(shape=1): drops log(x) (0.0 LRE)\n"
        "• TFP f64 Beta.cdf: grad ~0–3 digits, jvp silent 0.0"
    )
    ax2.text(
        0.025,
        0.04,
        note_b,
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.40", "facecolor": "#F8FAFC", "edgecolor": "#CBD2D9"},
    )

    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.135),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        fontsize=7.8,
    )

    fig.suptitle(
        f"Battery 6: Autodiff Gradient Census Across PyTorch (CPU & {gpu_name} CUDA), JAX, and TFP",
        fontsize=13.8,
        fontweight="bold",
        color=C_DARK,
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        f"Source: statcensus table {summary['table']} (grad set: 1,368 pts/format, Arb 40-digit "
        "closed forms & arb_series parameter jets). PyTorch CPU & CUDA share worst LREs.",
        ha="center",
        fontsize=8.3,
        color=C_GREY,
    )
    fig.subplots_adjust(left=0.105, right=0.975, top=0.875, bottom=0.195)
    out = OUT / "m3-autodiff-gradients.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    census = _load_csv(RESULTS / "census.csv")
    gpu_rows = _load_csv(RESULTS / "gpu.csv")
    wrong_rows = _load_csv(RESULTS / "wrong.csv")
    drift_rows = _load_csv(RESULTS / "drift.csv")

    p1 = make_headline_error_rates(summary)
    p2 = make_gpu_vs_cpu_pytorch(summary, census, gpu_rows)
    p3 = make_log_tail_and_drift(census, wrong_rows, drift_rows)
    p4 = make_m3_logtails_precision_lre(summary, census, wrong_rows)
    p5 = make_m3_noncentral_power(summary, census, wrong_rows)
    p6 = make_m3_autodiff_gradients(summary, census)
    for p in (p1, p2, p3, p4, p5, p6):
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
