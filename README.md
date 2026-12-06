# Logic Tensor Networks (PyTorch Implementation)

Implementation of *Logic Tensor Networks* (Badreddine et al., Artificial Intelligence 2022, [arXiv:2012.13635](https://arxiv.org/abs/2012.13635)) from scratch in PyTorch, with an explainable Streamlit UI.

## Virtual Environment Setup

Requires **Python >= 3.10**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

To reproduce the exact pinned dependency versions used during development:

```bash
pip install -r requirements.lock.txt
```

## Quick Verification (Bootstrap)

```bash
python scripts/download_data.py
pytest
```
