"""Experiment 3 (LTN): Single-digit MNIST addition without digit labels (SPEC Sec. 6 E3, Paper Sec. 4.4)."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from ltn_mini.logic import Node
from ltn_mini.operators import And as op_and
from ltn_mini.parser import SymbolTable, parse_formula
from ltn_mini.quantifiers import exists_masked, forall


class MNISTConvEncoder(nn.Module):
    """MNISTConv feature extractor from Paper Table A.3: Conv(6,5)* -> MP(2,2) -> Conv(16,5)* -> MP(2,2) -> Dense(100)*."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ELU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ELU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 100),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 1, 28, 28)`` images into 100-D feature vectors."""
        return self.features(x)


class DigitCNN(nn.Module):
    """Digit classifier CNN outputting logits for digits 0..9 (SPEC Sec. 6 E3, Table A.3)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = MNISTConvEncoder()
        self.head = nn.Sequential(
            nn.Linear(100, 84),
            nn.ELU(),
            nn.Linear(84, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized logits of shape ``(B, 10)``."""
        return self.head(self.encoder(x))

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities ``softmax(CNN(x))`` of shape ``(B, 10)`` (SPEC Sec. 6 E3)."""
        return F.softmax(self.forward(x), dim=-1)


def resolve_device(device_arg: str) -> torch.device:
    """Resolve 'auto', 'cpu', 'cuda', or 'mps' into a PyTorch device."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility (AGENTS rule 5)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_mnist_tensors(mnist_root: str | Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load MNIST train (60000) and test (10000) images in [0, 1] and integer labels."""
    root = Path(mnist_root)
    transform = transforms.ToTensor()
    try:
        train_ds = datasets.MNIST(root=str(root), train=True, download=True, transform=transform)
        test_ds = datasets.MNIST(root=str(root), train=False, download=True, transform=transform)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load MNIST from '{root}'. Run scripts/download_data.py with internet, "
            f"or pass --mnist_root pointing to an existing MNIST dataset directory. Original error: {exc}"
        ) from exc

    train_imgs = train_ds.data.unsqueeze(1).float() / 255.0
    train_labels = train_ds.targets.long()
    test_imgs = test_ds.data.unsqueeze(1).float() / 255.0
    test_labels = test_ds.targets.long()
    return train_imgs, train_labels, test_imgs, test_labels


def build_addition_pairs(
    images: torch.Tensor,
    labels: torch.Tensor,
    n_pairs: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``n_pairs`` seeded random image pairs ``(x, y)`` with sum labels ``n = d1 + d2`` (SPEC Sec. 6 E3)."""
    gen = torch.Generator().manual_seed(seed)
    n_imgs = images.shape[0]
    if 2 * n_pairs <= n_imgs:
        perm = torch.randperm(n_imgs, generator=gen)
        idx_x = perm[:n_pairs]
        idx_y = perm[n_pairs : 2 * n_pairs]
    else:
        # Sample two independent permutations (repeating safely if n_pairs > n_imgs).
        idx_x = torch.randint(0, n_imgs, (n_pairs,), generator=gen)
        idx_y = torch.randint(0, n_imgs, (n_pairs,), generator=gen)

    x_pairs = images[idx_x]
    y_pairs = images[idx_y]
    sum_labels = (labels[idx_x] + labels[idx_y]).long()
    return x_pairs, y_pairs, sum_labels


def get_p_exists(mode: str, epoch_idx: int, total_epochs: int) -> float:
    """Compute existential exponent p_exists for ``epoch_idx`` in ``0..total_epochs-1`` (SPEC Sec. 6 E3)."""
    if mode == "const1":
        return 1.0
    if mode == "const2":
        return 2.0
    if mode == "schedule":
        if total_epochs <= 1:
            return 1.0
        return 1.0 + 5.0 * (epoch_idx / (total_epochs - 1))
    raise ValueError(f"Unknown p_exists mode: {mode!r}")


def build_digit_addition_formula() -> Node:
    """Build the generic E3 LTN formula using ltn_mini.parser (SPEC Sec. 6 E3)."""
    sym = SymbolTable()
    sym.add_variable("x", "images")
    sym.add_variable("y", "images")
    sym.add_variable("n", "results")
    sym.add_variable("d1", "digits")
    sym.add_variable("d2", "digits")
    sym.add_predicate("digit", ("images", "digits"))
    return parse_formula(
        "forall Diag(x, y, n): exists d1, d2 [d1 + d2 = n]: digit(x, d1) & digit(y, d2)",
        sym,
    )


def sat_generic_from_probs(
    probs_x: torch.Tensor,
    probs_y: torch.Tensor,
    n_sum: torch.Tensor,
    p_exists: float,
    p_forall: float = 2.0,
    eps: float = 1e-4,
    formula: Node | None = None,
) -> torch.Tensor:
    """Evaluate E3 axiom satisfaction via generic ltn_mini.logic on digit probability tables (SPEC Sec. 6 E3)."""
    node = build_digit_addition_formula() if formula is None else formula
    batch = probs_x.shape[0]
    device = probs_x.device
    digits = torch.arange(10, device=device)

    # Index images by position so digit(img_idx, d) selects from probs_x / probs_y.
    def digit_pred(img_indices: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        is_x = img_indices < batch
        local_idx = torch.where(is_x, img_indices, img_indices - batch).long()
        table = torch.where(is_x.unsqueeze(-1), probs_x[local_idx], probs_y[local_idx])
        return table[torch.arange(local_idx.shape[0], device=device), d.long()]

    env = {
        "x": torch.arange(batch, device=device),
        "y": torch.arange(batch, 2 * batch, device=device),
        "n": n_sum.to(device=device),
        "d1": digits,
        "d2": digits,
        "digit": digit_pred,
    }
    val = node.evaluate(env, trace=None, eps=eps, forall_p=p_forall, exists_p=p_exists)
    return val.tensor.reshape(())


def sat_vectorized_from_probs(
    probs_x: torch.Tensor,
    probs_y: torch.Tensor,
    n_sum: torch.Tensor,
    p_exists: float,
    p_forall: float = 2.0,
    eps: float = 1e-4,
    pair_sum_grid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate E3 axiom satisfaction via vectorized 10x10 conjunction grid + masked exists (SPEC Sec. 6 E3)."""
    device = probs_x.device
    if pair_sum_grid is None:
        d = torch.arange(10, device=device)
        pair_sum_grid = d.unsqueeze(1) + d.unsqueeze(0)  # (10, 10)

    # (B, 10, 1) & (B, 1, 10) -> (B, 10, 10)
    conj_grid = op_and(probs_x.unsqueeze(2), probs_y.unsqueeze(1), eps=eps)
    mask = pair_sum_grid.unsqueeze(0) == n_sum.view(-1, 1, 1)
    ex_vals = exists_masked(conj_grid, mask, dim=(1, 2), p=p_exists, eps=eps)
    return forall(ex_vals, dim=0, p=p_forall, eps=eps)


@torch.no_grad()
def evaluate_ltn(
    model: DigitCNN,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    test_n: torch.Tensor,
    mnist_test_imgs: torch.Tensor,
    mnist_test_labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[float, float]:
    """Compute held-out pair addition accuracy and single-digit MNIST test accuracy."""
    model.eval()

    # Addition accuracy on test pairs (argmax(CNN(x)) + argmax(CNN(y)) == n)
    add_correct = 0
    add_total = test_x.shape[0]
    for start in range(0, add_total, batch_size):
        xb = test_x[start : start + batch_size].to(device)
        yb = test_y[start : start + batch_size].to(device)
        nb = test_n[start : start + batch_size].to(device)
        pred_sum = model(xb).argmax(dim=-1) + model(yb).argmax(dim=-1)
        add_correct += int((pred_sum == nb).sum().item())

    # Single-digit accuracy on MNIST test set (diagnostic only)
    dig_correct = 0
    dig_total = mnist_test_imgs.shape[0]
    for start in range(0, dig_total, batch_size):
        xb = mnist_test_imgs[start : start + batch_size].to(device)
        lb = mnist_test_labels[start : start + batch_size].to(device)
        dig_correct += int((model(xb).argmax(dim=-1) == lb).sum().item())

    return add_correct / add_total, dig_correct / dig_total


def make_setting_name(p_exists_mode: str, n_train: int, eps: float, smoke: bool) -> str:
    """Construct canonical setting name matching Prompt 5/6 conventions."""
    base = f"ltn_{p_exists_mode}_{n_train}" if eps > 0 else f"ltn_nonstable_{n_train}"
    return f"smoke_{base}" if smoke else base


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
    p_exists_mode: str,
    p_forall: float,
    eps: float,
    device: torch.device,
    setting: str,
    out_dir: Path,
    ckpt_dir: Path,
) -> dict | None:
    """Run one seed of LTN single-digit addition and save run JSON + checkpoint."""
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

    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    d = torch.arange(10, device=device)
    pair_sum_grid = d.unsqueeze(1) + d.unsqueeze(0)

    history: list[dict] = []
    for ep in range(epochs):
        p_ex = get_p_exists(p_exists_mode, ep, epochs)
        model.train()
        sat_sum = 0.0
        n_batches = 0

        for xb, yb, nb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            nb = nb.to(device)

            optimizer.zero_grad()
            px = model.probs(xb)
            py = model.probs(yb)
            sat = sat_vectorized_from_probs(
                px, py, nb, p_exists=p_ex, p_forall=p_forall, eps=eps, pair_sum_grid=pair_sum_grid
            )
            loss = 1.0 - sat
            loss.backward()
            optimizer.step()

            sat_sum += float(sat.item())
            n_batches += 1

        avg_sat = sat_sum / max(n_batches, 1)
        add_acc, dig_acc = evaluate_ltn(model, te_x, te_y, te_n, test_imgs, test_labels, device)
        history.append(
            {
                "epoch": ep + 1,
                "p_exists": p_ex,
                "train_sat": avg_sat,
                "train_loss": 1.0 - avg_sat,
                "test_add_acc": add_acc,
                "test_digit_acc": dig_acc,
            }
        )
        print(
            f"[{setting} seed={seed}] epoch {ep+1}/{epochs} "
            f"(p_ex={p_ex:.2f}) sat={avg_sat:.4f} add_acc={add_acc:.4f} digit_acc={dig_acc:.4f}"
        )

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
        "model_type": "ltn",
        "seed": seed,
        "hyperparameters": {
            "n_train_pairs": n_train_pairs,
            "n_test_pairs": n_test_pairs,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "p_forall": p_forall,
            "p_exists_mode": p_exists_mode,
            "eps": eps,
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
    """Parse CLI arguments for Experiment 3 (LTN)."""
    parser = argparse.ArgumentParser(description="LTN Experiment 3: Single-digit MNIST addition.")
    parser.add_argument("--n_train", type=int, default=30000, help="Number of training image pairs (30000 or 3000).")
    parser.add_argument("--n_test", type=int, default=10000, help="Number of test image pairs.")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument(
        "--p_exists",
        choices=["schedule", "const1", "const2"],
        default="schedule",
        help="Exists exponent mode.",
    )
    parser.add_argument("--eps", type=float, default=1e-4, help="Stable product epsilon (0 for non-stable ablation).")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs.")
    parser.add_argument("--seed_start", type=int, default=0, help="First random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, mps.")
    parser.add_argument("--out", type=str, default="results/exp3", help="Base output directory.")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints", help="Checkpoint output directory.")
    parser.add_argument("--mnist_root", type=str, default="data", help="MNIST dataset directory.")
    parser.add_argument("--smoke", action="store_true", help="Smoke test: 2000 pairs, 1 epoch, 1 run.")
    return parser.parse_args()


def main() -> None:
    """Entry point for Experiment 3 LTN training."""
    args = parse_args()
    if args.smoke:
        args.n_train = 2000
        args.epochs = 1
        args.runs = 1

    device = resolve_device(args.device)
    setting = make_setting_name(args.p_exists, args.n_train, args.eps, args.smoke)
    print(f"Exp 3 (LTN) | setting={setting} | device={device} | torch={torch.__version__}")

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
            p_exists_mode=args.p_exists,
            p_forall=2.0,
            eps=args.eps,
            device=device,
            setting=setting,
            out_dir=out_dir,
            ckpt_dir=ckpt_dir,
        )


if __name__ == "__main__":
    main()
