"""Build ltn_bundle.zip for Kaggle execution (PLAN Sec. 4, Prompt 6)."""

import argparse
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def collect_bundle_files(repo_root: Path) -> list[Path]:
    """Collect source and spec files for Kaggle without data, checkpoints, or caches."""
    files: list[Path] = []

    ltn_dir = repo_root / "ltn_mini"
    for p in sorted(ltn_dir.rglob("*.py")):
        if "__pycache__" not in p.parts:
            files.append(p)

    required = [
        repo_root / "experiments" / "exp3_digits.py",
        repo_root / "experiments" / "exp3_baseline_cnn.py",
        repo_root / "kaggle" / "exp3_kaggle_run.py",
        repo_root / "requirements.lock.txt",
        repo_root / "SPEC.md",
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Required bundle file missing: {p}")
        files.append(p)

    return files


def make_bundle(out_path: str | Path = "ltn_bundle.zip", repo_root: Path = REPO_ROOT) -> Path:
    """Create ``ltn_bundle.zip`` containing only code, lockfile, and SPEC.md."""
    dest = Path(out_path)
    if not dest.is_absolute():
        dest = repo_root / dest

    files = collect_bundle_files(repo_root)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            arcname = file_path.relative_to(repo_root)
            zf.write(file_path, arcname=str(arcname))

    size_bytes = dest.stat().st_size
    print(f"Created {dest} ({size_bytes:,} bytes / {size_bytes / 1024:.2f} KB)")
    print("Files in bundle:")
    with zipfile.ZipFile(dest, "r") as zf:
        for info in zf.infolist():
            print(f"  - {info.filename} ({info.file_size:,} bytes)")
    return dest


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for make_kaggle_bundle.py."""
    parser = argparse.ArgumentParser(description="Create ltn_bundle.zip for Kaggle.")
    parser.add_argument("--out", type=str, default="ltn_bundle.zip", help="Output zip path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    make_bundle(out_path=args.out)
