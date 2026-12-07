"""Single Kaggle entry point running the full Experiment 3 study and ablations (SPEC Sec. 6 E3)."""

import argparse
import sys
import time
import zipfile
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

import torch

from experiments.exp3_baseline_cnn import run_single as run_baseline_single
from experiments.exp3_digits import (
    load_mnist_tensors,
    resolve_device,
    run_single as run_ltn_single,
)

# Canonical settings for Experiment 3 + ablations (Prompt 6)
ALL_SETTINGS: dict[str, dict] = {
    "ltn_schedule_30000": {"kind": "ltn", "p_exists": "schedule", "n_train": 30000, "eps": 1e-4},
    "ltn_schedule_3000": {"kind": "ltn", "p_exists": "schedule", "n_train": 3000, "eps": 1e-4},
    "ltn_const1_30000": {"kind": "ltn", "p_exists": "const1", "n_train": 30000, "eps": 1e-4},
    "ltn_const1_3000": {"kind": "ltn", "p_exists": "const1", "n_train": 3000, "eps": 1e-4},
    "ltn_const2_30000": {"kind": "ltn", "p_exists": "const2", "n_train": 30000, "eps": 1e-4},
    "ltn_const2_3000": {"kind": "ltn", "p_exists": "const2", "n_train": 3000, "eps": 1e-4},
    "baseline_30000": {"kind": "baseline", "n_train": 30000},
    "baseline_3000": {"kind": "baseline", "n_train": 3000},
    "ltn_nonstable_3000": {"kind": "ltn", "p_exists": "schedule", "n_train": 3000, "eps": 0.0},
}


def format_eta(seconds: float) -> str:
    """Format remaining seconds cleanly as Xh Ym Zs."""
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def resolve_mnist_root(mnist_root_arg: str | None, out_root: Path) -> Path:
    """Pick MNIST directory: explicit --mnist_root, existing repo data/, or out_root/data."""
    if mnist_root_arg is not None:
        return Path(mnist_root_arg)
    local_data = BUNDLE_ROOT / "data"
    if (local_data / "MNIST").exists():
        return local_data
    return out_root / "data"


def load_mnist_with_kaggle_help(mnist_root: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load MNIST via torchvision or fail with clear Kaggle Internet / --mnist_root instructions."""
    try:
        return load_mnist_tensors(mnist_root)
    except Exception as exc:
        msg = (
            f"\n[ERROR] Failed to load/download MNIST at '{mnist_root}'.\n"
            "You have two options on Kaggle:\n"
            "  Option 1 (Internet ON): Turn ON Internet in Kaggle Notebook Settings -> torchvision downloads MNIST automatically.\n"
            "  Option 2 (Offline): Add an MNIST Kaggle Dataset as input and pass --mnist_root /kaggle/input/<mnist-dataset-dir>.\n"
            f"Original error: {exc}"
        )
        raise RuntimeError(msg) from exc


def run_smoke_check(
    train_imgs: torch.Tensor,
    train_labels: torch.Tensor,
    test_imgs: torch.Tensor,
    test_labels: torch.Tensor,
    device: torch.device,
    out_root: Path,
) -> None:
    """Run a fast 1-epoch 2000-pair smoke test before launching full runs."""
    smoke_out = out_root / "_smoke_results"
    smoke_ckpt = out_root / "_smoke_checkpoints"
    t0 = time.time()
    print("--- Running initial smoke test (2000 pairs, 1 epoch) ---")
    run_ltn_single(
        seed=9999,
        train_imgs=train_imgs,
        train_labels=train_labels,
        test_imgs=test_imgs,
        test_labels=test_labels,
        n_train_pairs=2000,
        n_test_pairs=2000,
        epochs=1,
        batch_size=32,
        lr=0.001,
        p_exists_mode="schedule",
        p_forall=2.0,
        eps=1e-4,
        device=device,
        setting="smoke_check",
        out_dir=smoke_out,
        ckpt_dir=smoke_ckpt,
    )
    print(f"--- Smoke test passed in {time.time() - t0:.2f}s ---\n")


def zip_outputs(out_root: Path) -> Path:
    """Zip ``out_root/results`` and ``out_root/checkpoints`` into ``out_root/kaggle_outputs.zip``."""
    zip_path = out_root / "kaggle_outputs.zip"
    folders = [out_root / "results", out_root / "checkpoints"]
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in folders:
            if not folder.exists():
                continue
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(out_root)))
                    file_count += 1
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Zipped {file_count} output file(s) -> {zip_path} ({size_mb:.2f} MB)")
    return zip_path


def parse_only_settings(only_args: list[str] | None) -> list[str]:
    """Parse --only setting names (supports space- or comma-separated lists)."""
    if not only_args:
        return list(ALL_SETTINGS.keys())
    selected: list[str] = []
    for item in only_args:
        for part in item.split(","):
            name = part.strip()
            if not name:
                continue
            if name not in ALL_SETTINGS:
                valid = ", ".join(ALL_SETTINGS.keys())
                raise ValueError(f"Unknown setting {name!r} in --only. Valid settings: {valid}")
            if name not in selected:
                selected.append(name)
    if not selected:
        raise ValueError("--only produced an empty list of settings")
    return selected


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Kaggle Experiment 3 runner."""
    parser = argparse.ArgumentParser(description="Run full LTN Experiment 3 study and ablations.")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Run only specified setting(s), e.g. --only ltn_schedule_3000 baseline_3000",
    )
    parser.add_argument("--runs", type=int, default=15, help="Runs per setting (default 15, seeds 0..14).")
    parser.add_argument("--seed_start", type=int, default=0, help="First seed (default 0).")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs per run (default 15).")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size (default 32).")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate (default 0.001).")
    parser.add_argument("--n_test", type=int, default=10000, help="Held-out test pairs (default 10000).")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, mps.")
    parser.add_argument(
        "--out",
        type=str,
        default="/kaggle/working",
        help="Base output root containing results/exp3 and checkpoints (default /kaggle/working).",
    )
    parser.add_argument("--mnist_root", type=str, default=None, help="Optional MNIST root directory.")
    parser.add_argument("--skip_smoke", action="store_true", help="Skip the initial 1-minute smoke test.")
    return parser.parse_args()


def main() -> None:
    """Execute selected E3 settings, resume finished runs, print ETA, and zip outputs."""
    args = parse_args()
    settings = parse_only_settings(args.only)
    device = resolve_device(args.device)
    out_root = Path(args.out)
    results_dir = out_root / "results" / "exp3"
    ckpt_dir = out_root / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Torch: {torch.__version__} | Device: {device} | CUDA available: {torch.cuda.is_available()}")
    print(f"Output root: {out_root}")
    print(f"Settings ({len(settings)}): {', '.join(settings)}")
    print(f"Runs per setting: {args.runs} (seeds {args.seed_start}..{args.seed_start + args.runs - 1}), epochs={args.epochs}\n")

    mnist_root = resolve_mnist_root(args.mnist_root, out_root)
    train_imgs, train_labels, test_imgs, test_labels = load_mnist_with_kaggle_help(mnist_root)

    if not args.skip_smoke:
        run_smoke_check(train_imgs, train_labels, test_imgs, test_labels, device, out_root)

    jobs: list[tuple[str, int]] = [
        (setting_name, args.seed_start + i)
        for setting_name in settings
        for i in range(args.runs)
    ]
    total_jobs = len(jobs)
    executed_times: list[float] = []

    for idx, (setting_name, seed) in enumerate(jobs, start=1):
        cfg = ALL_SETTINGS[setting_name]
        run_json = results_dir / setting_name / f"run_{seed}.json"
        if run_json.exists():
            print(f"[{idx}/{total_jobs}] [SKIP] {setting_name} seed={seed} (already exists)")
            continue

        print(f"[{idx}/{total_jobs}] Starting {setting_name} seed={seed} ...")
        t_run = time.time()
        if cfg["kind"] == "ltn":
            run_ltn_single(
                seed=seed,
                train_imgs=train_imgs,
                train_labels=train_labels,
                test_imgs=test_imgs,
                test_labels=test_labels,
                n_train_pairs=cfg["n_train"],
                n_test_pairs=args.n_test,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                p_exists_mode=cfg["p_exists"],
                p_forall=2.0,
                eps=cfg["eps"],
                device=device,
                setting=setting_name,
                out_dir=results_dir,
                ckpt_dir=ckpt_dir,
            )
        else:
            run_baseline_single(
                seed=seed,
                train_imgs=train_imgs,
                train_labels=train_labels,
                test_imgs=test_imgs,
                test_labels=test_labels,
                n_train_pairs=cfg["n_train"],
                n_test_pairs=args.n_test,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
                setting=setting_name,
                out_dir=results_dir,
                ckpt_dir=ckpt_dir,
            )

        dt = time.time() - t_run
        executed_times.append(dt)
        remaining = sum(
            1
            for s_rem, seed_rem in jobs[idx:]
            if not (results_dir / s_rem / f"run_{seed_rem}.json").exists()
        )
        avg_dt = sum(executed_times) / len(executed_times)
        eta_str = format_eta(avg_dt * remaining)
        print(f"[{idx}/{total_jobs}] Finished {setting_name} seed={seed} in {dt:.1f}s | remaining={remaining} | ETA={eta_str}\n")

    zip_outputs(out_root)


if __name__ == "__main__":
    main()
