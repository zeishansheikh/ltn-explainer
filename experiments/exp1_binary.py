"""Experiment 1: Binary classification on the unit square (SPEC Sec. 6 E1, Paper Sec. 4.1)."""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from ltn_mini.operators import Not
from ltn_mini.quantifiers import forall
from ltn_mini.sat import sat_agg, sat_loss


class BinaryPredicateA(nn.Module):
    """Predicate A(x) = sigmoid(MLP(x)) with Dense(16, elu) -> Dense(16, elu) -> Dense(1) (SPEC Sec. 6 E1, Table A.3)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ELU(),
            nn.Linear(16, 16),
            nn.ELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate A(x) in [0, 1] for points ``x`` of shape ``(N, 2)`` (Paper Sec. 4.1)."""
        return self.net(x).squeeze(-1)


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility (AGENTS rule 5)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_dataset(
    n_points: int,
    seed: int,
    radius: float = 0.09,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate uniform points in [0, 1]^2 with 50/50 train/test split (SPEC Sec. 6 E1, Paper Sec. 4.1)."""
    gen = torch.Generator().manual_seed(seed)
    points = torch.rand((n_points, 2), generator=gen, dtype=torch.float32)
    center = torch.tensor([0.5, 0.5], dtype=torch.float32)
    labels = torch.linalg.norm(points - center, dim=1) < radius
    n_train = n_points // 2
    return points[:n_train], labels[:n_train], points[n_train:], labels[n_train:]


def evaluate_split(
    model: BinaryPredicateA,
    x: torch.Tensor,
    y: torch.Tensor,
    p: float = 2.0,
    eps: float = 1e-4,
) -> tuple[float, float]:
    """Compute classification accuracy (threshold 0.5) and SatAgg on a split (Paper Sec. 4.1)."""
    model.eval()
    with torch.no_grad():
        preds = model(x)
        acc = ((preds >= 0.5) == y).float().mean().item()
        pos_sat = forall(preds[y], dim=0, p=p, eps=eps)
        neg_sat = forall(Not(preds[~y]), dim=0, p=p, eps=eps)
        sat = sat_agg([pos_sat, neg_sat], p=p, eps=eps).item()
    return acc, sat


def run_single(
    seed: int,
    n_points: int,
    epochs: int,
    batch_size: int,
    lr: float = 0.001,
    p: float = 2.0,
    eps: float = 1e-4,
) -> dict:
    """Train one seed of Experiment 1 and return per-epoch metrics and trained model (SPEC Sec. 6 E1)."""
    set_seed(seed)
    x_train, y_train, x_test, y_test = make_dataset(n_points=n_points, seed=seed)

    model = BinaryPredicateA()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_train = x_train.shape[0]
    train_acc_hist: list[float] = []
    test_acc_hist: list[float] = []
    train_sat_hist: list[float] = []
    test_sat_hist: list[float] = []

    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]

            optimizer.zero_grad()
            preds = model(xb)
            ax_pos = forall(preds[yb], dim=0, p=p, eps=eps)
            ax_neg = forall(Not(preds[~yb]), dim=0, p=p, eps=eps)
            loss = sat_loss([ax_pos, ax_neg], p=p, eps=eps)
            loss.backward()
            optimizer.step()

        tr_acc, tr_sat = evaluate_split(model, x_train, y_train, p=p, eps=eps)
        te_acc, te_sat = evaluate_split(model, x_test, y_test, p=p, eps=eps)
        train_acc_hist.append(tr_acc)
        test_acc_hist.append(te_acc)
        train_sat_hist.append(tr_sat)
        test_sat_hist.append(te_sat)

    return {
        "seed": seed,
        "train_acc": train_acc_hist,
        "test_acc": test_acc_hist,
        "train_sat": train_sat_hist,
        "test_sat": test_sat_hist,
        "model": model,
        "data": (x_train, y_train, x_test, y_test),
    }


def compute_mean_ci95(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and 95% confidence interval half-width along axis 0."""
    mean = arr.mean(axis=0)
    n = arr.shape[0]
    if n <= 1:
        return mean, np.zeros_like(mean)
    std = arr.std(axis=0, ddof=1)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci = t_crit * std / np.sqrt(n)
    return mean, ci


def save_plots(
    out_dir: Path,
    train_acc: np.ndarray,
    test_acc: np.ndarray,
    train_sat: np.ndarray,
    test_sat: np.ndarray,
    model: BinaryPredicateA,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Save accuracy, satisfaction, and unit-square predicate heatmap plots under ``out_dir``."""
    epochs = np.arange(1, train_acc.shape[1] + 1)

    for metric_name, tr_arr, te_arr, ylabel, fname in [
        ("Accuracy", train_acc, test_acc, "Accuracy", "accuracy_vs_epoch.png"),
        ("Satisfaction", train_sat, test_sat, "SatAgg", "satisfaction_vs_epoch.png"),
    ]:
        tr_mean, tr_ci = compute_mean_ci95(tr_arr)
        te_mean, te_ci = compute_mean_ci95(te_arr)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, tr_mean, label="Train", color="#1f77b4")
        ax.fill_between(epochs, tr_mean - tr_ci, tr_mean + tr_ci, color="#1f77b4", alpha=0.2)
        ax.plot(epochs, te_mean, label="Test", color="#ff7f0e", linestyle="--")
        ax.fill_between(epochs, te_mean - te_ci, te_mean + te_ci, color="#ff7f0e", alpha=0.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Exp 1 Binary Classification: {metric_name} (mean ± 95% CI)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)

    # Heatmap of A(x) over [0, 1]^2 + scatter of test points
    x_train, y_train, x_test, y_test = data
    grid_1d = np.linspace(0.0, 1.0, 200, dtype=np.float32)
    gx, gy = np.meshgrid(grid_1d, grid_1d)
    grid_pts = torch.from_numpy(np.stack([gx.ravel(), gy.ravel()], axis=1))
    model.eval()
    with torch.no_grad():
        zz = model(grid_pts).numpy().reshape(200, 200)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    im = axes[0].imshow(zz, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="viridis")
    circle0 = plt.Circle((0.5, 0.5), 0.09, color="white", fill=False, linestyle="--", linewidth=1.5, label="r = 0.09")
    axes[0].add_patch(circle0)
    axes[0].set_title("Learned Predicate A(x) over [0, 1]^2")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].legend(loc="upper right")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    with torch.no_grad():
        test_preds = model(x_test).numpy()
    sc = axes[1].scatter(x_test[:, 0].numpy(), x_test[:, 1].numpy(), c=test_preds, vmin=0, vmax=1, cmap="viridis", s=14)
    circle1 = plt.Circle((0.5, 0.5), 0.09, color="red", fill=False, linestyle="--", linewidth=1.5, label="True boundary")
    axes[1].add_patch(circle1)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].set_aspect("equal")
    axes[1].set_title(f"Test Predictions (n={len(x_test)}, pos={int(y_test.sum())})")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")
    axes[1].legend(loc="upper right")
    fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "predicate_heatmap.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Experiment 1."""
    parser = argparse.ArgumentParser(description="LTN Experiment 1: Binary classification on [0, 1]^2.")
    parser.add_argument("--n_points", type=int, default=1000, help="Total points (50/50 train/test split).")
    parser.add_argument("--epochs", type=int, default=1000, help="Training epochs per run.")
    parser.add_argument("--runs", type=int, default=10, help="Number of random seeds.")
    parser.add_argument("--seed", type=int, default=0, help="Starting random seed.")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--out", type=str, default="results/exp1", help="Output directory.")
    parser.add_argument("--quick", action="store_true", help="Smoke test mode: 100 epochs, 2 runs.")
    return parser.parse_args()


def main() -> None:
    """Run Experiment 1 across seeds, save JSON/CSV/plots and checkpoint (SPEC Sec. 6 E1)."""
    args = parse_args()
    if args.quick:
        args.epochs = 100
        args.runs = 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    seeds = [args.seed + i for i in range(args.runs)]
    runs_out = [
        run_single(
            seed=s,
            n_points=args.n_points,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        for s in seeds
    ]
    elapsed = time.time() - t0

    train_acc = np.array([r["train_acc"] for r in runs_out], dtype=np.float64)
    test_acc = np.array([r["test_acc"] for r in runs_out], dtype=np.float64)
    train_sat = np.array([r["train_sat"] for r in runs_out], dtype=np.float64)
    test_sat = np.array([r["test_sat"] for r in runs_out], dtype=np.float64)

    tr_acc_mean, tr_acc_ci = compute_mean_ci95(train_acc)
    te_acc_mean, te_acc_ci = compute_mean_ci95(test_acc)
    tr_sat_mean, tr_sat_ci = compute_mean_ci95(train_sat)
    te_sat_mean, te_sat_ci = compute_mean_ci95(test_sat)

    # Save per-epoch CSV summary
    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_acc_mean", "train_acc_ci95",
            "test_acc_mean", "test_acc_ci95",
            "train_sat_mean", "train_sat_ci95",
            "test_sat_mean", "test_sat_ci95",
        ])
        for ep in range(args.epochs):
            writer.writerow([
                ep + 1,
                float(tr_acc_mean[ep]), float(tr_acc_ci[ep]),
                float(te_acc_mean[ep]), float(te_acc_ci[ep]),
                float(tr_sat_mean[ep]), float(tr_sat_ci[ep]),
                float(te_sat_mean[ep]), float(te_sat_ci[ep]),
            ])

    # Save summary JSON
    summary = {
        "experiment": "exp1_binary",
        "config": {
            "n_points": args.n_points,
            "epochs": args.epochs,
            "runs": args.runs,
            "seeds": seeds,
            "batch_size": args.batch_size,
            "lr": 0.001,
            "p": 2.0,
            "eps": 1e-4,
            "quick": args.quick,
            "elapsed_sec": round(elapsed, 3),
        },
        "final": {
            "train_acc_mean": float(tr_acc_mean[-1]),
            "train_acc_ci95": float(tr_acc_ci[-1]),
            "train_acc_std": float(train_acc[:, -1].std(ddof=1)) if args.runs > 1 else 0.0,
            "test_acc_mean": float(te_acc_mean[-1]),
            "test_acc_ci95": float(te_acc_ci[-1]),
            "test_acc_std": float(test_acc[:, -1].std(ddof=1)) if args.runs > 1 else 0.0,
            "train_sat_mean": float(tr_sat_mean[-1]),
            "train_sat_ci95": float(tr_sat_ci[-1]),
            "train_sat_std": float(train_sat[:, -1].std(ddof=1)) if args.runs > 1 else 0.0,
            "test_sat_mean": float(te_sat_mean[-1]),
            "test_sat_ci95": float(te_sat_ci[-1]),
            "test_sat_std": float(test_sat[:, -1].std(ddof=1)) if args.runs > 1 else 0.0,
        },
        "per_run_final": [
            {
                "seed": r["seed"],
                "train_acc": float(r["train_acc"][-1]),
                "test_acc": float(r["test_acc"][-1]),
                "train_sat": float(r["train_sat"][-1]),
                "test_sat": float(r["test_sat"][-1]),
            }
            for r in runs_out
        ],
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save best-run checkpoint (by test satisfaction)
    best_idx = int(np.argmax(test_sat[:, -1]))
    best_run = runs_out[best_idx]
    torch.save(
        {
            "state_dict": best_run["model"].state_dict(),
            "seed": best_run["seed"],
            "n_points": args.n_points,
            "epochs": args.epochs,
        },
        ckpt_dir / "exp1_binary.pt",
    )

    save_plots(
        out_dir=out_dir,
        train_acc=train_acc,
        test_acc=test_acc,
        train_sat=train_sat,
        test_sat=test_sat,
        model=best_run["model"],
        data=best_run["data"],
    )

    fin = summary["final"]
    print(f"Exp 1 finished in {elapsed:.2f}s ({args.runs} runs, {args.epochs} epochs, n_points={args.n_points})")
    print(f"Train Acc: {fin['train_acc_mean']:.4f} ± {fin['train_acc_ci95']:.4f} (95% CI)")
    print(f"Test  Acc: {fin['test_acc_mean']:.4f} ± {fin['test_acc_ci95']:.4f} (95% CI)")
    print(f"Train Sat: {fin['train_sat_mean']:.4f} ± {fin['train_sat_ci95']:.4f} (95% CI)")
    print(f"Test  Sat: {fin['test_sat_mean']:.4f} ± {fin['test_sat_ci95']:.4f} (95% CI)")


if __name__ == "__main__":
    main()
