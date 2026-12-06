# DECISIONS.md

Log of every disagreement between `SPEC.md` and `paper/ltn.pdf`, assumption, and deviation from the paper.

| date | topic | decision | reason |
|---|---|---|---|
| 2026-12-06 | Local PyTorch wheel (`requirements.lock.txt`) | Installed `torch==2.15.0+cpu` and `torchvision==0.29.2+cpu` from `https://download.pytorch.org/whl/cpu` in `.venv` while keeping `requirements.txt` unpinned (`torch`, `torchvision`). | Local machine has no NVIDIA GPU (`nvidia-smi` unavailable) and PyPI CUDA wheels (~2.5 GB) were too slow; `requirements.txt` remains unpinned for Kaggle GPU runs. |
| 2026-12-06 | E1 Axiom (26) `[¬]` in `SPEC.md` §6 | Confirmed `∀x− ¬A(x−)` against `paper/ltn.pdf` Sec. 4.1 (p. 20, Eq. 26 & expanded `SatAgg` formula `1 - sigmoid(MLP_theta(v))`). | Resolved `[¬]` placeholder in `SPEC.md` using the paper PDF. |
