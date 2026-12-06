"""Download MNIST dataset into data/ using torchvision."""

from pathlib import Path
from torchvision import datasets, transforms


def download_mnist(data_dir: str | Path = "data") -> tuple[int, int]:
    """Download MNIST train and test splits into ``data_dir`` (SPEC Sec. 6, E3).

    Args:
        data_dir: Directory where MNIST data will be stored.

    Returns:
        Tuple of ``(train_size, test_size)``.
    """
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    transform = transforms.ToTensor()
    train_ds = datasets.MNIST(root=str(root), train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root=str(root), train=False, download=True, transform=transform)
    return len(train_ds), len(test_ds)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    train_size, test_size = download_mnist(repo_root / "data")
    print(f"MNIST train size: {train_size}")
    print(f"MNIST test size: {test_size}")
