# DECISIONS.md

Log of every disagreement between `SPEC.md` and `paper/ltn.pdf`, assumption, and deviation from the paper.

| date | topic | decision | reason |
|---|---|---|---|
| 2026-12-06 | Local PyTorch wheel (`requirements.lock.txt`) | Installed `torch==2.15.0+cpu` and `torchvision==0.29.2+cpu` from `https://download.pytorch.org/whl/cpu` in `.venv` while keeping `requirements.txt` unpinned (`torch`, `torchvision`). | Local machine has no NVIDIA GPU (`nvidia-smi` unavailable) and PyPI CUDA wheels (~2.5 GB) were too slow; `requirements.txt` remains unpinned for Kaggle GPU runs. |
