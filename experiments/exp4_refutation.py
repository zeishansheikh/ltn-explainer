"""Experiment 4: Reasoning by Refutation (A | B |= A) from SPEC.md Sec. 5 & 6 E4, Paper Sec. 3.4 & 4.8."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ltn_mini.operators import Or


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility (AGENTS rule 5)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def elu_soft_constraint(
    g_k: torch.Tensor,
    q: float = 0.95,
    alpha: float = 0.05,
    beta: float = 10.0,
) -> torch.Tensor:
    """Compute the ELU soft penalty ``elu(alpha, beta*(q - G(K)))`` from SPEC Sec. 5 and Paper Eq. (24).

    Returns ``beta * (q - g_k)`` when ``g_k <= q`` and ``alpha * (exp(q - g_k) - 1)`` otherwise.
    Continuous at ``g_k = q`` (value 0) with finite gradients everywhere.
    """
    x = q - g_k
    return torch.where(g_k <= q, beta * x, alpha * (torch.exp(x) - 1.0))


def refutation_decision(g_k: float, g_phi: float, q: float = 0.95) -> dict[str, Any]:
    """Apply the three-case refutation decision rule from SPEC Sec. 5 and Paper Eq. (23)."""
    if g_k < q:
        return {
            "status": "consequence_holds",
            "entailed": True,
            "reason": f"G*(K) = {g_k:.4f} < q = {q:.2f}; no grounding satisfies K >= q, so consequence holds.",
        }
    if g_phi >= q:
        return {
            "status": "assumed_to_hold",
            "entailed": True,
            "reason": f"G*(K) = {g_k:.4f} >= q and G*(phi) = {g_phi:.4f} >= q; no counterexample found (assumed to hold).",
        }
    return {
        "status": "refuted",
        "entailed": False,
        "reason": f"G*(K) = {g_k:.4f} >= q and G*(phi) = {g_phi:.4f} < q; counterexample found, consequence does NOT hold.",
    }


def _optimize_run(
    mode: str,
    epochs: int,
    lr: float,
    q: float,
    alpha: float,
    beta: float,
    seed: int,
    random_init: bool = False,
) -> dict[str, Any]:
    """Run one optimization trajectory from a=b=0 (or U(0,1) if random_init) for Option 1 or Option 2."""
    set_seed(seed)
    if random_init:
        init_a_val = float(torch.rand(()).item())
        init_b_val = float(torch.rand(()).item())
    else:
        init_a_val = 0.0
        init_b_val = 0.0
    a = torch.nn.Parameter(torch.tensor(init_a_val, dtype=torch.float32))
    b = torch.nn.Parameter(torch.tensor(init_b_val, dtype=torch.float32))
    optimizer = torch.optim.Adam([a, b], lr=lr)

    history_epochs: list[int] = [0]
    history_a: list[float] = [float(a.item())]
    history_b: list[float] = [float(b.item())]
    with torch.no_grad():
        init_gk = float(Or(a, b, eps=0.0).item())
        init_gphi = float(a.item())
        init_loss = float(1.0 - init_gk) if mode == "query_after_learning" else float(init_gphi + elu_soft_constraint(torch.tensor(init_gk), q=q, alpha=alpha, beta=beta).item())
    history_gk: list[float] = [init_gk]
    history_gphi: list[float] = [init_gphi]
    history_loss: list[float] = [init_loss]

    for ep in range(1, epochs + 1):
        optimizer.zero_grad()
        g_k = Or(a, b, eps=0.0)  # Probabilistic sum S_P (eps=0), Paper Eq. (61)
        g_phi = a
        if mode == "query_after_learning":
            loss = 1.0 - g_k
        elif mode == "refutation":
            loss = g_phi + elu_soft_constraint(g_k, q=q, alpha=alpha, beta=beta)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            a.clamp_(0.0, 1.0)
            b.clamp_(0.0, 1.0)

        history_epochs.append(ep)
        history_a.append(float(a.item()))
        history_b.append(float(b.item()))
        with torch.no_grad():
            cur_gk = float(Or(a, b, eps=0.0).item())
        history_gk.append(cur_gk)
        history_gphi.append(float(a.item()))
        history_loss.append(float(loss.item()))

    final_a = history_a[-1]
    final_b = history_b[-1]
    final_gk = history_gk[-1]
    final_gphi = history_gphi[-1]
    final_loss = history_loss[-1]

    return {
        "seed": seed,
        "init": {"a": history_a[0], "b": history_b[0]},
        "final": {
            "a": final_a,
            "b": final_b,
            "g_k": final_gk,
            "g_phi": final_gphi,
            "loss": final_loss,
        },
        "history": {
            "epoch": history_epochs,
            "a": history_a,
            "b": history_b,
            "g_k": history_gk,
            "g_phi": history_gphi,
            "loss": history_loss,
        },
    }


def _downsample_history(hist: dict[str, list[float | int]], stride: int = 10) -> dict[str, list[float | int]]:
    """Keep epoch 0, every ``stride``-th epoch, and the final epoch for compact JSON storage."""
    n = len(hist["epoch"])
    idxs = sorted(set(list(range(0, n, stride)) + [n - 1]))
    return {k: [vals[i] for i in idxs] for k, vals in hist.items()}


def make_plots(
    opt1_runs: list[dict[str, Any]],
    opt2_run: dict[str, Any],
    q: float,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate loss/satisfaction curves and 2-D ``(a, b)`` trajectory plot over the ``G(K)`` landscape."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Loss and satisfaction vs epoch for both options (Paper Figs. 22 & 23)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    opt1_h = opt1_runs[0]["history"]
    opt2_h = opt2_run["history"]

    # Top-left: Option 1 Loss
    for idx, r in enumerate(opt1_runs):
        axes[0, 0].plot(
            r["history"]["epoch"], r["history"]["loss"],
            color="#1f77b4", alpha=0.45, linewidth=1.6,
            label="10 runs (loss = 1 - G(K))" if idx == 0 else "",
        )
    axes[0, 0].set_title("Option 1 (Querying After Learning): Loss")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(loc="upper right")

    # Top-right: Option 2 Loss
    axes[0, 1].plot(opt2_h["epoch"], opt2_h["loss"], color="#d62728", linewidth=2.0, label="G(phi) + elu penalty")
    axes[0, 1].set_title("Option 2 (Refutation): Loss")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend(loc="upper right")

    # Bottom-left: Option 1 G(K) and G(phi)
    axes[1, 0].plot(opt1_h["epoch"], opt1_h["g_k"], color="#2ca02c", linewidth=2.0, label="G(K) = a + b - ab")
    axes[1, 0].plot(opt1_h["epoch"], opt1_h["g_phi"], color="#ff7f0e", linestyle="--", linewidth=2.0, label="G(phi) = a")
    axes[1, 0].axhline(q, color="black", linestyle=":", linewidth=1.2, label=f"Threshold q = {q}")
    axes[1, 0].set_title("Option 1: Converges to a=1, b=1 (Misses Counterexample)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Truth / Satisfaction")
    axes[1, 0].set_ylim(-0.05, 1.08)
    axes[1, 0].legend(loc="lower right")

    # Bottom-right: Option 2 G(K) and G(phi)
    axes[1, 1].plot(opt2_h["epoch"], opt2_h["g_k"], color="#2ca02c", linewidth=2.0, label="G(K) = a + b - ab")
    axes[1, 1].plot(opt2_h["epoch"], opt2_h["g_phi"], color="#ff7f0e", linestyle="--", linewidth=2.0, label="G(phi) = a")
    axes[1, 1].axhline(q, color="black", linestyle=":", linewidth=1.2, label=f"Threshold q = {q}")
    axes[1, 1].set_title("Option 2: Converges to a=0, b=1 (Refutes A|B |= A)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Truth / Satisfaction")
    axes[1, 1].set_ylim(-0.05, 1.08)
    axes[1, 1].legend(loc="center right")

    fig.suptitle("Experiment 4: Reasoning by Querying-After-Learning vs Refutation (A | B |= A)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = out_dir / "loss_and_sat_vs_epoch.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)

    # 2. 2-D (a, b) trajectories over G(K) = a + b - ab landscape
    grid_a = np.linspace(0.0, 1.0, 200)
    grid_b = np.linspace(0.0, 1.0, 200)
    aa, bb = np.meshgrid(grid_a, grid_b)
    zz = aa + bb - aa * bb

    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    cf = ax.contourf(aa, bb, zz, levels=20, cmap="YlGnBu", alpha=0.85)
    fig.colorbar(cf, ax=ax, label="G(K) = a + b - ab")
    cs = ax.contour(aa, bb, zz, levels=[q], colors=["black"], linestyles=["--"], linewidths=[2.0])
    ax.clabel(cs, fmt={q: f"G(K)={q:.2f}"}, fontsize=9)

    ax.plot(opt1_h["a"], opt1_h["b"], color="#1f77b4", linewidth=2.8, label="Option 1 trajectory (10 runs -> G1)")
    ax.plot(opt2_h["a"], opt2_h["b"], color="#d62728", linewidth=2.8, label="Option 2 refutation trajectory (-> G3)")

    ax.scatter([0.0], [0.0], color="white", edgecolors="black", s=90, zorder=6, label="Init (a=0, b=0)")
    ax.scatter([1.0], [1.0], color="#1f77b4", edgecolors="black", marker="s", s=100, zorder=6, label="G1 (1, 1): misses counterexample")
    ax.scatter([0.0], [1.0], color="#d62728", edgecolors="black", marker="*", s=180, zorder=6, label="G3 (0, 1): counterexample found")

    ax.set_title("2-D Parameter Trajectories over G(K) = G(A | B)")
    ax.set_xlabel("a = G(A) = G(phi)")
    ax.set_ylabel("b = G(B)")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    p2 = out_dir / "trajectory_2d.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)

    return p1, p2


def _rel_or_str(path: Path) -> str:
    """Return path relative to REPO_ROOT if inside it, else string path."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def run_experiment(
    runs: int = 10,
    epochs: int = 5000,
    lr: float = 0.001,
    q: float = 0.95,
    alpha: float = 0.05,
    beta: float = 10.0,
    seed_start: int = 0,
    out_dir: Path = REPO_ROOT / "results" / "exp4",
    random_init: bool = False,
) -> dict[str, Any]:
    """Run Option 1 (10 runs) and Option 2 (refutation), save summary JSON and plots."""
    opt1_runs = [
        _optimize_run(
            "query_after_learning",
            epochs=epochs,
            lr=lr,
            q=q,
            alpha=alpha,
            beta=beta,
            seed=seed_start + i,
            random_init=random_init,
        )
        for i in range(runs)
    ]
    if random_init:
        opt2_runs = [
            _optimize_run(
                "refutation",
                epochs=epochs,
                lr=lr,
                q=q,
                alpha=alpha,
                beta=beta,
                seed=seed_start + i,
                random_init=True,
            )
            for i in range(runs)
        ]
    else:
        opt2_runs = [
            _optimize_run(
                "refutation",
                epochs=epochs,
                lr=lr,
                q=q,
                alpha=alpha,
                beta=beta,
                seed=seed_start,
                random_init=False,
            )
        ]
    opt2_run = opt2_runs[0]

    opt1_min_phi_run = min(opt1_runs, key=lambda r: r["final"]["g_phi"])
    opt1_decision = refutation_decision(
        opt1_min_phi_run["final"]["g_k"],
        opt1_min_phi_run["final"]["g_phi"],
        q=q,
    )
    opt2_min_phi_run = min(opt2_runs, key=lambda r: r["final"]["g_phi"])
    opt2_decision = refutation_decision(
        opt2_min_phi_run["final"]["g_k"],
        opt2_min_phi_run["final"]["g_phi"],
        q=q,
    )

    p1, p2 = make_plots(opt1_runs, opt2_run, q=q, out_dir=out_dir)

    summary: dict[str, Any] = {
        "experiment": "E4_reasoning_by_refutation",
        "kb": "A | B",
        "query": "A",
        "or_operator": "probabilistic_sum (eps=0)",
        "bounds_method": "projected_clamp_[0,1]",
        "hyperparameters": {
            "runs_option1": runs,
            "runs_option2": len(opt2_runs),
            "epochs": epochs,
            "lr": lr,
            "q": q,
            "alpha": alpha,
            "beta": beta,
            "seed_start": seed_start,
            "random_init": random_init,
            "init_a": "U(0,1)" if random_init else 0.0,
            "init_b": "U(0,1)" if random_init else 0.0,
        },
        "option1_query_after_learning": {
            "runs": [
                {"seed": r["seed"], "init": r["init"], "final": r["final"]}
                for r in opt1_runs
            ],
            "all_missed_counterexample": all(r["final"]["g_phi"] >= q for r in opt1_runs),
            "decision": opt1_decision,
            "representative_history": _downsample_history(opt1_runs[0]["history"], stride=max(1, epochs // 250)),
        },
        "option2_refutation": {
            "seed": opt2_run["seed"],
            "init": opt2_run["init"],
            "final": opt2_run["final"],
            "runs": [{"seed": r["seed"], "init": r["init"], "final": r["final"]} for r in opt2_runs],
            "decision": opt2_decision,
            "history": _downsample_history(opt2_run["history"], stride=max(1, epochs // 250)),
        },
        "plots": [_rel_or_str(p1), _rel_or_str(p2)],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    """CLI entry point for Experiment 4 (Reasoning by Refutation)."""
    parser = argparse.ArgumentParser(description="Experiment 4: Reasoning by Refutation (A | B |= A).")
    parser.add_argument("--runs", type=int, default=10, help="Number of Option 1 runs (default: 10).")
    parser.add_argument("--epochs", type=int, default=5000, help="Adam epochs per run (default: 5000).")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate (default: 0.001).")
    parser.add_argument("--q", type=float, default=0.95, help="Truth threshold q (default: 0.95).")
    parser.add_argument("--alpha", type=float, default=0.05, help="ELU alpha for G(K) > q (default: 0.05).")
    parser.add_argument("--beta", type=float, default=10.0, help="ELU slope beta for G(K) <= q (default: 10.0).")
    parser.add_argument("--seed_start", type=int, default=0, help="Starting random seed (default: 0).")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "exp4")
    parser.add_argument("--quick", action="store_true", help="Quick smoke mode (500 epochs, 2 runs).")
    parser.add_argument("--random_init", action="store_true", help="Initialize a, b ~ U(0, 1) per seed instead of 0.")
    args = parser.parse_args()

    runs = 2 if args.quick else args.runs
    epochs = 500 if args.quick else args.epochs

    summary = run_experiment(
        runs=runs,
        epochs=epochs,
        lr=args.lr,
        q=args.q,
        alpha=args.alpha,
        beta=args.beta,
        seed_start=args.seed_start,
        out_dir=args.out,
        random_init=args.random_init,
    )

    opt1_runs = summary["option1_query_after_learning"]["runs"]
    opt1_dec = summary["option1_query_after_learning"]["decision"]
    opt2_runs = summary["option2_refutation"]["runs"]
    opt2_dec = summary["option2_refutation"]["decision"]

    print(f"Option 1 ({len(opt1_runs)} runs, {epochs} epochs, random_init={args.random_init}):")
    for r in opt1_runs:
        fin = r["final"]
        ini = r["init"]
        print(
            f"  seed={r['seed']:2d} init=({ini['a']:.3f},{ini['b']:.3f}) -> "
            f"a={fin['a']:.6f}, b={fin['b']:.6f}, G(K)={fin['g_k']:.6f}, G(phi)={fin['g_phi']:.6f}"
        )
    print(f"  Decision (Option 1): [{opt1_dec['status']}] {opt1_dec['reason']}")

    print(f"\nOption 2 ({len(opt2_runs)} run(s), {epochs} epochs, random_init={args.random_init}):")
    for r in opt2_runs:
        fin = r["final"]
        ini = r["init"]
        print(
            f"  seed={r['seed']:2d} init=({ini['a']:.3f},{ini['b']:.3f}) -> "
            f"a={fin['a']:.6f}, b={fin['b']:.6f}, G(K)={fin['g_k']:.6f}, G(phi)={fin['g_phi']:.6f}, loss={fin['loss']:.6f}"
        )
    print(f"  Decision (Option 2): [{opt2_dec['status']}] {opt2_dec['reason']}")
    print(f"\nSaved summary and plots to {args.out}")


if __name__ == "__main__":
    main()
