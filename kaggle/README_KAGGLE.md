# Running Experiment 3 (MNIST Digit Addition) on Kaggle

This guide walks you through running the full 15-seed Experiment 3 study and ablations on Kaggle GPU, then bringing the results back into your local repository.

---

## Step 1 — Create a Kaggle account & verify phone
1. Go to [kaggle.com](https://www.kaggle.com) and sign up / sign in.
2. In **Account Settings → Phone Verification**, verify your phone number.  
   *(Kaggle requires phone verification before you can enable GPU accelerators or Internet access in notebooks.)*

---

## Step 2 — Build `ltn_bundle.zip` locally
On your own machine, from the repository root:

```bash
source .venv/bin/activate
python kaggle/make_kaggle_bundle.py
```

This creates `ltn_bundle.zip` containing `ltn_mini/`, `experiments/exp3_digits.py`, `experiments/exp3_baseline_cnn.py`, `kaggle/exp3_kaggle_run.py`, `requirements.lock.txt`, and `SPEC.md` (no `data/` or `checkpoints/`).

---

## Step 3 — Upload `ltn_bundle.zip` as a Kaggle Dataset
1. On Kaggle, click **Datasets → New Dataset**.
2. Name it e.g. `ltn-explainer-bundle`.
3. Upload `ltn_bundle.zip` and click **Create** (keep it Private).  
   *(Kaggle automatically unpacks zip uploads into `/kaggle/input/ltn-explainer-bundle/`.)*

---

## Step 4 — Create a Kaggle Notebook & configure GPU / Internet
1. Click **Code → New Notebook**.
2. Click **Add Input → Datasets** and select `ltn-explainer-bundle`.
3. Open the right-hand **Notebook Options / Settings** panel:
   - **Accelerator**: select **GPU T4 x2** (or **GPU P100**).
   - **Internet**: toggle **ON** (so `torchvision` can download MNIST).  
     *(If you prefer Internet OFF, also add a Kaggle MNIST dataset via Add Input and pass `--mnist_root /kaggle/input/<mnist-folder>`.)*

---

## Step 5 — Notebook cells to run

### Cell 1 — Verify GPU and bundle files
```python
import glob, os, shutil, zipfile

!nvidia-smi

INPUT_DIR = "/kaggle/input/ltn-explainer-bundle"
SRC_DIR = "/kaggle/working/src"

# Handle both auto-unpacked folders and raw zip files
if os.path.exists(os.path.join(INPUT_DIR, "ltn_bundle.zip")):
    os.makedirs(SRC_DIR, exist_ok=True)
    with zipfile.ZipFile(os.path.join(INPUT_DIR, "ltn_bundle.zip"), "r") as zf:
        zf.extractall(SRC_DIR)
else:
    if os.path.exists(SRC_DIR):
        shutil.rmtree(SRC_DIR)
    shutil.copytree(INPUT_DIR, SRC_DIR)

print("Copied files:", sorted(os.listdir(SRC_DIR)))
```

### Cell 2 — Run the experiment
Available `--only` settings:
- `ltn_schedule_30000`, `ltn_schedule_3000`
- `ltn_const1_30000`, `ltn_const1_3000`
- `ltn_const2_30000`, `ltn_const2_3000`
- `baseline_30000`, `baseline_3000`
- `ltn_nonstable_3000` (ablation with `eps=0`)

To run everything in one session (135 total runs of 15 epochs; ~45–90 min on Kaggle T4 GPU):
```bash
!python /kaggle/working/src/kaggle/exp3_kaggle_run.py
```

Or **split across multiple sessions** using `--only` (recommended so you never hit Kaggle's session timeout):
```bash
# Session 1: main 30000 and 3000 schedules + baselines
!python /kaggle/working/src/kaggle/exp3_kaggle_run.py --only ltn_schedule_30000 ltn_schedule_3000 baseline_30000 baseline_3000

# Session 2: p_exists ablations (const1, const2) and non-stable ablation
!python /kaggle/working/src/kaggle/exp3_kaggle_run.py --only ltn_const1_30000 ltn_const1_3000 ltn_const2_30000 ltn_const2_3000 ltn_nonstable_3000
```

If you uploaded an MNIST dataset with Internet OFF, add `--mnist_root`:
```bash
!python /kaggle/working/src/kaggle/exp3_kaggle_run.py --mnist_root /kaggle/input/your-mnist-dataset --only ltn_schedule_3000
```

---

## Step 6 — How to resume after a timeout or interruption
1. Every finished run immediately writes `/kaggle/working/results/exp3/<setting>/run_<seed>.json`.
2. Before stopping or if a session is interrupted, save the partial `/kaggle/working/results` folder (or **Save Version → Save & Run All** / download `kaggle_outputs.zip`).
3. If continuing in a new session from previously saved outputs:
   - Upload your previous `kaggle_outputs.zip` (or copy it into `/kaggle/working/`), unzip it in `/kaggle/working/` so `results/exp3/...` and `checkpoints/...` exist there, and re-run the **exact same command**.
   - Any `<setting>/run_<seed>.json` already on disk prints `[SKIP]` and resumes from the next unfinished seed!

---

## Step 7 — Download `kaggle_outputs.zip` and unzip locally
1. When the script finishes, it creates `/kaggle/working/kaggle_outputs.zip` containing `results/exp3/...` and `checkpoints/...`.
2. In Kaggle's right sidebar under **Output → `/kaggle/working`**, click the three dots next to `kaggle_outputs.zip` → **Download** (or commit/save notebook output and download from the Output tab).
3. Move `kaggle_outputs.zip` into your local repository root (`KRR/`) and unzip it **right in the repo root**:

```bash
cd /path/to/KRR
unzip -o ~/Downloads/kaggle_outputs.zip
ls results/exp3 checkpoints
```

Your JSON files will now be in `results/exp3/<setting>/run_<seed>.json` and weights in `checkpoints/*.pt`.

---

## Troubleshooting

- **CUDA Out of Memory (OOM)**:
  - Our batch size (`32`) and tiny `MNISTConv` (~45k params) use `< 300 MB` VRAM, so OOM is rare. If another process fills GPU memory, restart the Kaggle kernel (**Run → Restart & Clear Cell Outputs**) or reduce `--batch_size 16` (note: paper uses `32`).
- **MNIST Download Failure (`HTTP Error` / `URLError` / `RuntimeError`)**:
  - Make sure **Internet** is toggled **ON** in Notebook Settings (requires phone verification).
  - Alternatively, attach a public Kaggle MNIST dataset in torchvision format and pass `--mnist_root /kaggle/input/<dataset-name>`. Note that torchvision expects `<mnist_root>/MNIST/raw/*.gz` (or extracted `*-ubyte` files inside `MNIST/raw/`).
- **PyTorch / Package Version Mismatch**:
  - Kaggle pre-installs CUDA-enabled PyTorch (`torch` + `torchvision`). Differences in minor PyTorch versions (e.g. `2.4+cu121` vs `2.15+cpu` in `requirements.lock.txt`) are normal and checkpoints saved via `state_dict()` (`torch.save({"state_dict": model.state_dict(), ...})`) load cleanly across PyTorch versions on CPU/GPU. Do **not** run `pip install -r requirements.lock.txt` on Kaggle, as that would overwrite Kaggle's GPU PyTorch with `+cpu`.
- **`ModuleNotFoundError: No module named 'ltn_mini'`**:
  - Make sure you run `python /kaggle/working/src/kaggle/exp3_kaggle_run.py` (which adds `/kaggle/working/src` to `sys.path`) rather than running from a different directory with an uncopied `/kaggle/input` path if the dataset lacked directory structure.
