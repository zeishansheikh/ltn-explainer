"""Experiment 3 (Baseline): Siamese CNN classifying MNIST pair sums into 19 classes (SPEC Sec. 6 E3, Table A.3)."""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.exp3_digits import (
    MNISTConvEncoder,
    build_addition_pairs,
    load_mnist_tensors,
    resolve_device,
    set_seed,
)


class SiameseAdditionCNN(nn.Module):
    """Siamese baseline CNN: MNISTConv x 2 -> Dense(84, elu) -> Dense(19) (SPEC Sec. 6 E3, Table A.3)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = MNISTConvEncoder()
        self.head = nn.Sequential(
            nn.Linear(200, 84),
            nn.ELU(),
            nn.Linear(84, 19),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return logits over sums 0..18 of shape ``(B, 19)``."""
        feat = torch.cat([self.encoder(x), self.encoder(y)], dim=-1)
        return self.head(feat)


@torch.no_grad()
def evaluate_baseline(
    model: SiameseAdditionCNN,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    test_n: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """Compute held-out addition accuracy over 19 sum classes."""
    model.eval()
    correct = 0
    total = test_x.shape[0]
    for start in range(0, total, batch_size):
        xb = test_x[start : start + batch_size].to(device)
        yb = test_y[start : start + batch_size].to(device)
        nb = test_n[start : start + batch_size].to(device)
        preds = model(xb, yb).argmax(dim=-1)
        correct += int((preds == nb).sum().item())
    return correct / total


def run_single(
    seed: int,
    train_imgs: torch.Tensor,
    train_labels: torch.Tensor,
    test_imgs: torch.Tensor,
    test_labels: torch.Tensor,
    n_train_pairs: int,
    n_test_pairs: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    setting: str,
    out_dir: Path,
    ckpt_dir: Path,
) -> dict | None:
    """Run one seed of the Siamese CNN baseline and save run JSON + checkpoint."""
    run_path = out_dir / setting / f"run_{seed}.json"
    if run_path.exists():
        print(f"[SKIP] {run_path} already exists (resume).")
        return None

    run_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    set_seed(seed)

    tr_x, tr_y, tr_n = build_addition_pairs(train_imgs, train_labels, n_train_pairs, seed=seed)
    te_x, te_y, te_n = build_addition_pairs(test_imgs, test_labels, n_test_pairs, seed=seed + 10000)

    train_loader = DataLoader(
        TensorDataset(tr_x, tr_y, tr_n),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = SiameseAdditionCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history: list[dict] = []
    for ep in range(epochs):
        model.train()
        loss_sum = 0.0
        n_batches = 0

        for xb, yb, nb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            nb = nb.to(device)

            optimizer.zero_grad()
            logits = model(xb, yb)
            loss = criterion(logits, nb)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item())
            n_batches += 1

        avg_loss = loss_sum / max(n_batches, 1)
        add_acc = evaluate_baseline(model, te_x, te_y, te_n, device)
        history.append(
            {
                "epoch": ep + 1,
                "train_loss": avg_loss,
                "train_sat": None,
                "test_add_acc": add_acc,
                "test_digit_acc": None,
            }
        )
        print(f"[{setting} seed={seed}] epoch {ep+1}/{epochs} loss={avg_loss:.4f} add_acc={add_acc:.4f}")

    elapsed = time.time() - t0
    ckpt_path = ckpt_dir / f"{setting}_seed_{seed}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "setting": setting,
            "seed": seed,
            "final": history[-1],
        },
        ckpt_path,
    )

    payload = {
        "setting": setting,
        "model_type": "baseline_cnn",
        "seed": seed,
        "hyperparameters": {
            "n_train_pairs": n_train_pairs,
            "n_test_pairs": n_test_pairs,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
        },
        "history": history,
        "final": history[-1],
        "elapsed_sec": round(elapsed, 3),
        "torch_version": torch.__version__,
        "device": str(device),
    }
    with open(run_path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Experiment 3 (Baseline Siamese CNN)."""
    parser = argparse.ArgumentParser(description="Baseline Siamese CNN for Experiment 3: Single-digit addition.")
    parser.add_argument("--n_train", type=int, default=30000, help="Number of training image pairs (30000 or 3000).")
    parser.add_argument("--n_test", type=int, default=10000, help="Number of test image pairs.")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs.")
    parser.add_argument("--seed_start", type=int, default=0, help="First random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, mps.")
    parser.add_argument("--out", type=str, default="results/exp3", help="Base output directory.")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints", help="Checkpoint output directory.")
    parser.add_argument("--mnist_root", type=str, default="data", help="MNIST dataset directory.")
    parser.add_argument("--smoke", action="store_true", help="Smoke test: 2000 pairs, 1 epoch, 1 run.")
    return parser.parse_args()


def main() -> None:
    """Entry point for Experiment 3 Siamese CNN baseline training."""
    args = parse_args()
    if args.smoke:
        args.n_train = 2000
        args.epochs = 1
        args.runs = 1

    device = resolve_device(args.device)
    setting = f"smoke_baseline_{args.n_train}" if args.smoke else f"baseline_{args.n_train}"
    print(f"Exp 3 (Baseline CNN) | setting={setting} | device={device} | torch={torch.__version__}")

    train_imgs, train_labels, test_imgs, test_labels = load_mnist_tensors(args.mnist_root)
    out_dir = Path(args.out)
    ckpt_dir = Path(args.checkpoints_dir)

    for i in range(args.runs):
        seed = args.seed_start + i
        run_single(
            seed=seed,
            train_imgs=train_imgs,
            train_labels=train_labels,
            test_imgs=test_imgs,
            test_labels=test_labels,
            n_train_pairs=args.n_train,
            n_test_pairs=args.n_test,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            setting=setting,
            out_dir=out_dir,
            ckpt_dir=ckpt_dir,
        )


if __name__ == "__main__":
    main()
