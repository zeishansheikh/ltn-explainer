"""Aggregate Experiment 3 (Single-Digit MNIST Addition) runs, generate summaries, plots, and pick UI checkpoint.

Implements the evaluation and selection protocol from SPEC.md Sec. 6 E3 and Paper Sec. 4.4:
- Reports mean +- std over all 15 runs and over the best 10 of 15 runs.
- Primary best-10 selection uses a TRAINING metric (final train_sat for LTN, lowest final train_loss
  for Siamese CNN baseline) to avoid selecting on the test set.
- Also reports an "optimistic" best-10 ranked by final test addition accuracy for transparency.
- Handles NaN divergence without dropping runs, tracks stuck runs (non-NaN final test_add_acc < 0.5),
  and includes a device sensitivity breakdown for ltn_schedule_30000 (cpu n=13 vs cuda n=2).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent

# Canonical order of Experiment 3 settings:
# (setting_name, n_pairs, display_label, family, paper_test_acc_pct)
EXPECTED_SETTINGS: list[tuple[str, int, str, str, float | None]] = [
    ("ltn_schedule_3000", 3000, "LTN (schedule 1->6)", "ltn", 93.49),
    ("ltn_const1_3000", 3000, "LTN (const p=1)", "ltn", None),
    ("ltn_const2_3000", 3000, "LTN (const p=2)", "ltn", None),
    ("ltn_nonstable_3000", 3000, "LTN (non-stable eps=0)", "ltn", None),
    ("baseline_3000", 3000, "Siamese CNN baseline", "baseline", 70.59),
    ("ltn_schedule_30000", 30000, "LTN (schedule 1->6)", "ltn", 98.04),
    ("ltn_const1_30000", 30000, "LTN (const p=1)", "ltn", None),
    ("ltn_const2_30000", 30000, "LTN (const p=2)", "ltn", None),
    ("baseline_30000", 30000, "Siamese CNN baseline", "baseline", 95.95),
]

STUCK_ACC_THRESHOLD = 0.5


@dataclass
class RunRecord:
    """Normalized record for a single Experiment 3 run JSON."""

    setting: str
    family: str
    seed: int
    device: str
    torch_version: str
    history: list[dict[str, Any]]
    final_test_add_acc: float
    final_test_digit_acc: float | None
    final_train_sat: float | None
    final_train_loss: float
    is_nan: bool
    nan_epoch: int | None
    peak_add_acc_before_nan: float
    is_stuck: bool


def _is_nonfinite(val: Any) -> bool:
    """Return True if a numeric value is NaN or +/-Inf (returns False for None)."""
    if val is None:
        return False
    return not math.isfinite(float(val))


def safe_mean_std(values: list[float | None]) -> tuple[float, float, int]:
    """Compute finite sample mean and std (ddof=1), ignoring None and NaN/Inf safely."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan"), 0
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n >= 2 else 0.0
    return mean, std, n


def parse_run_json(path: Path, setting: str, family: str) -> RunRecord:
    """Load one ``run_*.json`` file and extract NaN, peak, stuck, and final metrics."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    history: list[dict[str, Any]] = data.get("history", [])
    final: dict[str, Any] = data.get("final", {})

    nan_epoch: int | None = None
    for row in history:
        if any(
            _is_nonfinite(row.get(k))
            for k in ("train_sat", "train_loss", "test_add_acc", "test_digit_acc")
        ):
            nan_epoch = int(row["epoch"])
            break

    final_add = float(final["test_add_acc"])
    final_dig_raw = final.get("test_digit_acc")
    final_dig = None if final_dig_raw is None else float(final_dig_raw)
    final_sat_raw = final.get("train_sat")
    final_sat = None if final_sat_raw is None else float(final_sat_raw)
    final_loss = float(final["train_loss"])

    is_nan = (
        nan_epoch is not None
        or _is_nonfinite(final_add)
        or _is_nonfinite(final_dig)
        or _is_nonfinite(final_sat)
        or _is_nonfinite(final_loss)
    )

    pre_nan_accs: list[float] = []
    for row in history:
        ep = int(row["epoch"])
        if nan_epoch is not None and ep >= nan_epoch:
            break
        acc = row.get("test_add_acc")
        if acc is not None and math.isfinite(float(acc)):
            pre_nan_accs.append(float(acc))
    if not pre_nan_accs:
        # Fallback to any finite epoch if divergence happened at epoch 1.
        pre_nan_accs = [
            float(row["test_add_acc"])
            for row in history
            if row.get("test_add_acc") is not None and math.isfinite(float(row["test_add_acc"]))
        ]
    peak_acc = max(pre_nan_accs) if pre_nan_accs else float("nan")

    is_stuck = (not is_nan) and math.isfinite(final_add) and (final_add < STUCK_ACC_THRESHOLD)

    return RunRecord(
        setting=setting,
        family=family,
        seed=int(data["seed"]),
        device=str(data.get("device", "unknown")),
        torch_version=str(data.get("torch_version", "unknown")),
        history=history,
        final_test_add_acc=final_add,
        final_test_digit_acc=final_dig,
        final_train_sat=final_sat,
        final_train_loss=final_loss,
        is_nan=is_nan,
        nan_epoch=nan_epoch,
        peak_add_acc_before_nan=peak_acc,
        is_stuck=is_stuck,
    )


def load_all_settings(results_dir: Path) -> dict[str, list[RunRecord]]:
    """Load all expected Experiment 3 settings from ``results_dir``, ignoring ``smoke_*``."""
    loaded: dict[str, list[RunRecord]] = {}
    for setting, _n_pairs, _label, family, _paper in EXPECTED_SETTINGS:
        if setting.startswith("smoke_"):
            continue
        setting_dir = results_dir / setting
        if not setting_dir.is_dir():
            raise FileNotFoundError(f"Missing expected setting directory: {setting_dir}")
        run_files = sorted(
            setting_dir.glob("run_*.json"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        if not run_files:
            raise FileNotFoundError(f"No run_*.json files found in {setting_dir}")
        loaded[setting] = [parse_run_json(p, setting, family) for p in run_files]
    return loaded


def select_best_k(runs: list[RunRecord], family: str, by: str, k: int = 10) -> list[RunRecord]:
    """Select top-k non-NaN runs ranked by a training metric ('train') or test accuracy ('test')."""
    eligible = [r for r in runs if not r.is_nan]
    if by == "train":
        if family == "ltn":
            eligible = [r for r in eligible if r.final_train_sat is not None and math.isfinite(r.final_train_sat)]
            eligible.sort(key=lambda r: float(r.final_train_sat), reverse=True)  # type: ignore[arg-type]
        else:
            eligible = [r for r in eligible if math.isfinite(r.final_train_loss)]
            eligible.sort(key=lambda r: r.final_train_loss, reverse=False)
    elif by == "test":
        eligible = [r for r in eligible if math.isfinite(r.final_test_add_acc)]
        eligible.sort(key=lambda r: r.final_test_add_acc, reverse=True)
    else:
        raise ValueError(f"Unknown ranking mode: {by}")
    return eligible[: min(k, len(eligible))]


def summarize_setting(
    setting: str,
    n_pairs: int,
    label: str,
    family: str,
    paper_pct: float | None,
    runs: list[RunRecord],
) -> dict[str, Any]:
    """Compute all-run, primary best-10, optimistic best-10, NaN, and stuck statistics."""
    n_runs = len(runs)
    nan_runs = [r for r in runs if r.is_nan]
    n_nan = len(nan_runs)
    nan_rate = n_nan / n_runs if n_runs else 0.0
    n_stuck = sum(1 for r in runs if r.is_stuck)

    dev_counts: dict[str, int] = {}
    tv_counts: dict[str, int] = {}
    for r in runs:
        dev_counts[r.device] = dev_counts.get(r.device, 0) + 1
        tv_counts[r.torch_version] = tv_counts.get(r.torch_version, 0) + 1
    devices_str = ", ".join(f"{d} ({c}/{n_runs})" for d, c in sorted(dev_counts.items()))
    torch_str = ", ".join(f"{tv} ({c}/{n_runs})" for tv, c in sorted(tv_counts.items()))

    all_add_m, all_add_s, _ = safe_mean_std([r.final_test_add_acc for r in runs])
    all_dig_m, all_dig_s, _ = safe_mean_std([r.final_test_digit_acc for r in runs])
    all_sat_m, all_sat_s, _ = safe_mean_std([r.final_train_sat for r in runs])
    all_loss_m, all_loss_s, _ = safe_mean_std([r.final_train_loss for r in runs])

    b10_train = select_best_k(runs, family=family, by="train", k=10)
    b10_tr_m, b10_tr_s, b10_tr_n = safe_mean_std([r.final_test_add_acc for r in b10_train])
    b10_tr_dig_m, b10_tr_dig_s, _ = safe_mean_std([r.final_test_digit_acc for r in b10_train])
    b10_tr_sat_m, b10_tr_sat_s, _ = safe_mean_std([r.final_train_sat for r in b10_train])

    b10_opt = select_best_k(runs, family=family, by="test", k=10)
    b10_opt_m, b10_opt_s, b10_opt_n = safe_mean_std([r.final_test_add_acc for r in b10_opt])

    nan_epochs = [r.nan_epoch for r in nan_runs if r.nan_epoch is not None]
    if nan_epochs:
        nan_ep_min = min(nan_epochs)
        nan_ep_med = float(statistics.median(nan_epochs))
        nan_ep_max = max(nan_epochs)
        peak_m, peak_s, _ = safe_mean_std([r.peak_add_acc_before_nan for r in nan_runs])
    else:
        nan_ep_min = None
        nan_ep_med = None
        nan_ep_max = None
        peak_m, peak_s = float("nan"), float("nan")

    diff_b10 = (b10_tr_m * 100.0 - paper_pct) if (paper_pct is not None and math.isfinite(b10_tr_m)) else None
    diff_all = (all_add_m * 100.0 - paper_pct) if (paper_pct is not None and math.isfinite(all_add_m)) else None

    return {
        "setting": setting,
        "n_pairs": n_pairs,
        "label": label,
        "family": family,
        "devices": devices_str,
        "torch_versions": torch_str,
        "n_runs": n_runs,
        "n_nan": n_nan,
        "nan_rate": nan_rate,
        "n_stuck": n_stuck,
        "all_add_mean": all_add_m,
        "all_add_std": all_add_s,
        "all_dig_mean": all_dig_m,
        "all_dig_std": all_dig_s,
        "all_sat_mean": all_sat_m,
        "all_sat_std": all_sat_s,
        "all_loss_mean": all_loss_m,
        "all_loss_std": all_loss_s,
        "b10_train_n": b10_tr_n,
        "b10_train_add_mean": b10_tr_m,
        "b10_train_add_std": b10_tr_s,
        "b10_train_dig_mean": b10_tr_dig_m,
        "b10_train_dig_std": b10_tr_dig_s,
        "b10_train_sat_mean": b10_tr_sat_m,
        "b10_train_sat_std": b10_tr_sat_s,
        "b10_opt_n": b10_opt_n,
        "b10_opt_add_mean": b10_opt_m,
        "b10_opt_add_std": b10_opt_s,
        "paper_pct": paper_pct,
        "diff_from_paper_b10_pp": diff_b10,
        "diff_from_paper_all_pp": diff_all,
        "nan_ep_min": nan_ep_min,
        "nan_ep_median": nan_ep_med,
        "nan_ep_max": nan_ep_max,
        "peak_before_nan_mean": peak_m,
        "peak_before_nan_std": peak_s,
    }


def _fmt_pct(mean: float, std: float) -> str:
    """Format fractional accuracy mean/std as percentage ``XX.XX ± YY.YY``."""
    if not math.isfinite(mean):
        return "N/A"
    return f"{mean * 100.0:.2f} ± {std * 100.0:.2f}"


def _fmt_unit(mean: float, std: float) -> str:
    """Format unit-interval scalar mean/std as ``0.XXXX ± 0.YYYY``."""
    if not math.isfinite(mean):
        return "—"
    return f"{mean:.4f} ± {std:.4f}"


def write_summary_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Write aggregated Experiment 3 metrics to ``summary.csv``."""
    fieldnames = [
        "setting",
        "n_pairs",
        "label",
        "family",
        "devices",
        "torch_versions",
        "n_runs",
        "n_nan",
        "nan_rate",
        "n_stuck",
        "all_add_mean",
        "all_add_std",
        "all_dig_mean",
        "all_dig_std",
        "all_sat_mean",
        "all_sat_std",
        "all_loss_mean",
        "all_loss_std",
        "b10_train_n",
        "b10_train_add_mean",
        "b10_train_add_std",
        "b10_train_dig_mean",
        "b10_train_dig_std",
        "b10_train_sat_mean",
        "b10_train_sat_std",
        "b10_opt_n",
        "b10_opt_add_mean",
        "b10_opt_add_std",
        "paper_pct",
        "diff_from_paper_b10_pp",
        "diff_from_paper_all_pp",
        "nan_ep_min",
        "nan_ep_median",
        "nan_ep_max",
        "peak_before_nan_mean",
        "peak_before_nan_std",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary_md(
    rows: list[dict[str, Any]],
    runs_by_setting: dict[str, list[RunRecord]],
    stable_nan_flags: list[str],
    out_path: Path,
) -> None:
    """Write ``results/exp3/summary.md`` with main table, selection caveats, ablation, and device sensitivity."""
    lines: list[str] = [
        "# Experiment 3 Summary — Single-Digit MNIST Addition (`SPEC.md` §6 E3)",
        "",
        "Sample standard deviations use `ddof=1`. Stuck runs are defined as non-NaN runs with final `test_add_acc < 0.50`.",
        "",
    ]

    if stable_nan_flags:
        lines.extend([
            "> **WARNING — Possible Bug Flagged:** NaN values detected in stable (`eps > 0`) or baseline runs:",
            *[f"> - {msg}" for msg in stable_nan_flags],
            "",
        ])

    lines.extend([
        "## Main Comparison Table (All 15 Runs vs Best-10 Selection)",
        "",
        "Selection note: The paper reports the mean of the best 10 out of 15 runs without specifying the ranking metric. "
        "Our **primary** Best-10 column ranks non-NaN runs by a **training metric** (`train_sat` descending for LTN; `train_loss` ascending for Baseline) "
        "to avoid test-set leakage. The **optimistic** Best-10 column ranks by final `test_add_acc`.",
        "",
        "| Setting | Pairs | Device(s) | Runs | NaN (rate) | Stuck (<50%) | All 15 Test Acc (%) | Best-10 [Train Metric] (%) | Best-10 [Optimistic Test] (%) | Paper (%) | Diff vs Paper (Best-10 / All, pp) | All 15 Digit Acc (%) | All 15 Train Sat |",
        "|---|---:|---|---:|---:|---:|---|---|---|---|---|---|---|",
    ])

    for row in rows:
        nan_cell = f"{row['n_nan']} ({row['nan_rate'] * 100.0:.0f}%)"
        all_cell = _fmt_pct(row["all_add_mean"], row["all_add_std"])
        b10_tr_cell = (
            _fmt_pct(row["b10_train_add_mean"], row["b10_train_add_std"])
            if row["b10_train_n"] > 0
            else "N/A (all NaN)"
        )
        b10_opt_cell = (
            _fmt_pct(row["b10_opt_add_mean"], row["b10_opt_add_std"])
            if row["b10_opt_n"] > 0
            else "N/A (all NaN)"
        )
        paper_cell = f"{row['paper_pct']:.2f}" if row["paper_pct"] is not None else "—"
        if row["diff_from_paper_b10_pp"] is not None and row["diff_from_paper_all_pp"] is not None:
            diff_cell = f"{row['diff_from_paper_b10_pp']:+.2f} / {row['diff_from_paper_all_pp']:+.2f}"
        else:
            diff_cell = "—"
        dig_cell = _fmt_pct(row["all_dig_mean"], row["all_dig_std"]) if row["family"] == "ltn" else "—"
        sat_cell = _fmt_unit(row["all_sat_mean"], row["all_sat_std"]) if row["family"] == "ltn" else "—"
        lines.append(
            f"| `{row['setting']}` | {row['n_pairs']} | {row['devices']} | {row['n_runs']} | "
            f"{nan_cell} | {row['n_stuck']} | {all_cell} | {b10_tr_cell} | {b10_opt_cell} | "
            f"{paper_cell} | {diff_cell} | {dig_cell} | {sat_cell} |"
        )

    # Non-stable ablation detail
    nonstable_row = next(r for r in rows if r["setting"] == "ltn_nonstable_3000")
    lines.extend([
        "",
        "## Non-Stable Product Ablation (`ltn_nonstable_3000`, `eps = 0`)",
        "",
        f"- **Divergence rate:** {nonstable_row['n_nan']}/{nonstable_row['n_runs']} ({nonstable_row['nan_rate'] * 100.0:.0f}%) runs diverged to `NaN` during training (`train_sat = NaN`, `train_loss = NaN`).",
        f"- **Divergence epoch distribution (first NaN epoch):** min = `{nonstable_row['nan_ep_min']}`, median = `{nonstable_row['nan_ep_median']:.1f}`, max = `{nonstable_row['nan_ep_max']}`.",
        f"- **Final logged accuracy (epoch 15, post-divergence):** addition `{_fmt_pct(nonstable_row['all_add_mean'], nonstable_row['all_add_std'])}%`, "
        f"digit `{_fmt_pct(nonstable_row['all_dig_mean'], nonstable_row['all_dig_std'])}%` (because `argmax` of `NaN` logits defaults to class `0`, matching ~9.8% digit-0 frequency in MNIST test).",
        f"- **Peak test addition accuracy before divergence:** `{_fmt_pct(nonstable_row['peak_before_nan_mean'], nonstable_row['peak_before_nan_std'])}%`.",
    ])

    # Device sensitivity check for ltn_schedule_30000
    sched_30k = runs_by_setting["ltn_schedule_30000"]
    cpu_runs = [r for r in sched_30k if r.device == "cpu"]
    cuda_runs = [r for r in sched_30k if r.device == "cuda"]
    cpu_add_m, cpu_add_s, _ = safe_mean_std([r.final_test_add_acc for r in cpu_runs])
    cpu_dig_m, cpu_dig_s, _ = safe_mean_std([r.final_test_digit_acc for r in cpu_runs])
    cpu_sat_m, cpu_sat_s, _ = safe_mean_std([r.final_train_sat for r in cpu_runs])
    cuda_add_m, cuda_add_s, _ = safe_mean_std([r.final_test_add_acc for r in cuda_runs])
    cuda_dig_m, cuda_dig_s, _ = safe_mean_std([r.final_test_digit_acc for r in cuda_runs])
    cuda_sat_m, cuda_sat_s, _ = safe_mean_std([r.final_train_sat for r in cuda_runs])
    all_30k_row = next(r for r in rows if r["setting"] == "ltn_schedule_30000")

    lines.extend([
        "",
        "## Device Sensitivity Check (`ltn_schedule_30000`)",
        "",
        "`ltn_schedule_30000` mixed `cpu` (`torch 2.14.1+cpu`, seeds 0–12) and `cuda` (`torch 2.14.1+cu130`, seeds 13–14). "
        "**Caveat:** `n = 2` CUDA runs is too small for statistical conclusions; main table statistics use all 15 runs.",
        "",
        "| Subset | n | Torch Version | Test Add Acc (%) | Test Digit Acc (%) | Final Train Sat |",
        "|---|---:|---|---|---|---|",
        f"| All runs | {len(sched_30k)} | mixed | {_fmt_pct(all_30k_row['all_add_mean'], all_30k_row['all_add_std'])} | {_fmt_pct(all_30k_row['all_dig_mean'], all_30k_row['all_dig_std'])} | {_fmt_unit(all_30k_row['all_sat_mean'], all_30k_row['all_sat_std'])} |",
        f"| `cpu` only | {len(cpu_runs)} | `2.14.1+cpu` | {_fmt_pct(cpu_add_m, cpu_add_s)} | {_fmt_pct(cpu_dig_m, cpu_dig_s)} | {_fmt_unit(cpu_sat_m, cpu_sat_s)} |",
        f"| `cuda` only (`n=2` caveat) | {len(cuda_runs)} | `2.14.1+cu130` | {_fmt_pct(cuda_add_m, cuda_add_s)} | {_fmt_pct(cuda_dig_m, cuda_dig_s)} | {_fmt_unit(cuda_sat_m, cuda_sat_s)} |",
        "",
        "## Welch Two-Sample t-Test (LTN Schedule vs Siamese Baseline, All 15 Runs)",
        "",
        "Two-sided Welch's t-test (unequal variances) on final `test_add_acc` across all 15 runs:",
        "",
        "| Pairs | LTN Schedule (%) | Baseline (%) | Diff (pp) | Welch t | df | p-value | Caveat |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ])

    for n_pairs, ltn_name, base_name, caveat in [
        (3000, "ltn_schedule_3000", "baseline_3000", "Device-matched (`15/15 cpu`)"),
        (30000, "ltn_schedule_30000", "baseline_30000", "**Not device-matched** (`13/15 cpu, 2/15 cuda` vs `15/15 cuda`)"),
    ]:
        ltn_accs = np.asarray([r.final_test_add_acc for r in runs_by_setting[ltn_name]], dtype=np.float64)
        base_accs = np.asarray([r.final_test_add_acc for r in runs_by_setting[base_name]], dtype=np.float64)
        res = stats.ttest_ind(ltn_accs, base_accs, equal_var=False)
        v1 = float(np.var(ltn_accs, ddof=1)) / len(ltn_accs)
        v2 = float(np.var(base_accs, ddof=1)) / len(base_accs)
        df_welch = (v1 + v2) ** 2 / ((v1 ** 2) / (len(ltn_accs) - 1) + (v2 ** 2) / (len(base_accs) - 1))
        diff_pp = (float(np.mean(ltn_accs)) - float(np.mean(base_accs))) * 100.0
        lines.append(
            f"| {n_pairs} | {_fmt_pct(float(np.mean(ltn_accs)), float(np.std(ltn_accs, ddof=1)))} | "
            f"{_fmt_pct(float(np.mean(base_accs)), float(np.std(base_accs, ddof=1)))} | "
            f"{diff_pp:+.2f} | {float(res.statistic):.3f} | {df_welch:.2f} | {float(res.pvalue):.4g} | {caveat} |"
        )
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _epoch_matrix(runs: list[RunRecord], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-epoch mean and std (nanmean/nanstd) arrays across runs for a history metric."""
    n_epochs = max(len(r.history) for r in runs)
    mat = np.full((len(runs), n_epochs), np.nan, dtype=np.float64)
    epochs = np.arange(1, n_epochs + 1, dtype=np.int64)
    for i, r in enumerate(runs):
        for j, row in enumerate(r.history):
            val = row.get(key)
            if val is not None and math.isfinite(float(val)):
                mat[i, j] = float(val)
    mean = np.nanmean(mat, axis=0)
    counts = np.sum(np.isfinite(mat), axis=0)
    std = np.zeros(n_epochs, dtype=np.float64)
    for j in range(n_epochs):
        if counts[j] >= 2:
            std[j] = float(np.nanstd(mat[:, j], ddof=1))
    return epochs, mean, std


def make_plots(
    runs_by_setting: dict[str, list[RunRecord]],
    summary_rows: list[dict[str, Any]],
    plots_dir: Path,
) -> list[Path]:
    """Generate the five Experiment 3 diagnostic PNG plots under ``results/exp3/plots/``."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    created: list[Path] = []

    # 1. Accuracy vs epoch (mean +- std band) for LTN variants vs baseline at 3000 & 30000
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    panel_specs = [
        (3000, ["ltn_schedule_3000", "ltn_const1_3000", "ltn_const2_3000", "baseline_3000"], 93.49, 70.59),
        (30000, ["ltn_schedule_30000", "ltn_const1_30000", "ltn_const2_30000", "baseline_30000"], 98.04, 95.95),
    ]
    colors = {
        "schedule": "#1f77b4",
        "const1": "#2ca02c",
        "const2": "#ff7f0e",
        "baseline": "#7f7f7f",
    }
    labels = {
        "schedule": "LTN (schedule 1->6)",
        "const1": "LTN (const p=1)",
        "const2": "LTN (const p=2)",
        "baseline": "Siamese Baseline",
    }
    for ax, (n_pairs, s_list, paper_ltn, paper_base) in zip(axes, panel_specs):
        for s in s_list:
            key = "baseline" if s.startswith("baseline") else s.split("_")[1]
            ep, m, sd = _epoch_matrix(runs_by_setting[s], "test_add_acc")
            m_pct, sd_pct = m * 100.0, sd * 100.0
            ax.plot(ep, m_pct, label=labels[key], color=colors[key], linewidth=2)
            ax.fill_between(ep, np.clip(m_pct - sd_pct, 0, 100), np.clip(m_pct + sd_pct, 0, 100), color=colors[key], alpha=0.15)
        ax.axhline(paper_ltn, color="#1f77b4", linestyle="--", linewidth=1.2, label=f"Paper LTN ({paper_ltn:.2f}%)")
        ax.axhline(paper_base, color="#7f7f7f", linestyle=":", linewidth=1.4, label=f"Paper Baseline ({paper_base:.2f}%)")
        ax.set_title(f"{n_pairs:,} Training Pairs (all 15 runs, mean ± std)")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 103)
        ax.set_xticks(range(1, 16, 2))
    axes[0].set_ylabel("Test Addition Accuracy (%)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Experiment 3: Test Addition Accuracy vs Epoch", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = plots_dir / "accuracy_vs_epoch.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    created.append(p1)

    # 2. Satisfaction vs epoch for schedule / const1 / const2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, n_pairs in zip(axes, [3000, 30000]):
        for variant in ("schedule", "const1", "const2"):
            s = f"ltn_{variant}_{n_pairs}"
            ep, m, sd = _epoch_matrix(runs_by_setting[s], "train_sat")
            ax.plot(ep, m, label=labels[variant], color=colors[variant], linewidth=2)
            ax.fill_between(ep, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=colors[variant], alpha=0.18)
        ax.set_title(f"{n_pairs:,} Training Pairs (mean ± std)")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 0.85)
        ax.set_xticks(range(1, 16, 2))
    axes[0].set_ylabel("Train Satisfiability (SatAgg)")
    axes[1].legend(loc="upper left", fontsize=9)
    fig.suptitle("Experiment 3: Training Satisfiability vs Epoch (Schedule vs Constant p)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p2 = plots_dir / "satisfaction_vs_epoch.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    created.append(p2)

    # 3. Bar chart of final accuracies with error bars (All 15 vs Best-10 train vs Paper)
    bar_settings = [
        "ltn_schedule_3000", "ltn_const1_3000", "ltn_const2_3000", "baseline_3000",
        "ltn_schedule_30000", "ltn_const1_30000", "ltn_const2_30000", "baseline_30000",
    ]
    row_map = {r["setting"]: r for r in summary_rows}
    x = np.arange(len(bar_settings))
    w = 0.27
    all_means = [row_map[s]["all_add_mean"] * 100.0 for s in bar_settings]
    all_stds = [row_map[s]["all_add_std"] * 100.0 for s in bar_settings]
    b10_means = [row_map[s]["b10_train_add_mean"] * 100.0 for s in bar_settings]
    b10_stds = [row_map[s]["b10_train_add_std"] * 100.0 for s in bar_settings]
    paper_vals = [row_map[s]["paper_pct"] if row_map[s]["paper_pct"] is not None else np.nan for s in bar_settings]

    fig, ax = plt.subplots(figsize=(12, 5.0))
    ax.bar(x - w, all_means, w, yerr=all_stds, capsize=3, label="All 15 runs (mean ± std)", color="#4c72b0")
    ax.bar(x, b10_means, w, yerr=b10_stds, capsize=3, label="Best-10 [train metric] (mean ± std)", color="#55a868")
    for idx, pv in enumerate(paper_vals):
        if math.isfinite(pv):
            ax.bar(idx + w, pv, w, color="#c44e52", label="Paper (SPEC E3)" if idx == 0 else "")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in bar_settings], fontsize=9)
    ax.set_ylabel("Final Test Addition Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.axvline(3.5, color="black", linestyle="--", alpha=0.4)
    ax.set_title("Final Test Addition Accuracy: All 15 vs Best-10 (Train-Selected) vs Paper")
    ax.legend(loc="upper center", ncol=3, fontsize=9)
    fig.tight_layout()
    p3 = plots_dir / "final_accuracy_bars.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    created.append(p3)

    # 4. Stable vs non-stable ablation (including epoch of divergence)
    stable_runs = runs_by_setting["ltn_schedule_3000"]
    nonstable_runs = runs_by_setting["ltn_nonstable_3000"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ep_s, m_s, sd_s = _epoch_matrix(stable_runs, "test_add_acc")
    axes[0].plot(ep_s, m_s * 100.0, color="#1f77b4", linewidth=2.5, label="Stable (eps=1e-4, mean ± std)")
    axes[0].fill_between(ep_s, np.clip((m_s - sd_s) * 100.0, 0, 100), np.clip((m_s + sd_s) * 100.0, 0, 100), color="#1f77b4", alpha=0.2)

    div_epochs: list[int] = []
    peak_accs: list[float] = []
    for idx, r in enumerate(nonstable_runs):
        eps_r = [int(h["epoch"]) for h in r.history]
        accs_r = [float(h["test_add_acc"]) * 100.0 for h in r.history]
        axes[0].plot(eps_r, accs_r, color="#d62728", alpha=0.45, linewidth=1.2, label="Non-stable (eps=0, 15 runs)" if idx == 0 else "")
        if r.nan_epoch is not None:
            div_epochs.append(r.nan_epoch)
            axes[0].scatter([r.nan_epoch], [r.history[r.nan_epoch - 1]["test_add_acc"] * 100.0], color="#8b0000", s=24, zorder=5)
        peak_accs.append(r.peak_add_acc_before_nan * 100.0)
    axes[0].set_title("Stable vs Non-Stable Accuracy Trajectories (3,000 pairs)")
    axes[0].set_xlabel("Epoch (red dots = first NaN epoch)")
    axes[0].set_ylabel("Test Addition Accuracy (%)")
    axes[0].set_xticks(range(1, 16, 2))
    axes[0].set_ylim(-2, 103)
    axes[0].legend(loc="lower left", fontsize=8.5)

    bins = np.arange(min(div_epochs) - 0.5, max(div_epochs) + 1.5, 1.0)
    axes[1].hist(div_epochs, bins=bins, color="#d62728", edgecolor="black", alpha=0.75)
    med_ep = float(statistics.median(div_epochs))
    axes[1].axvline(med_ep, color="black", linestyle="--", linewidth=1.5, label=f"Median = epoch {med_ep:.0f} (range {min(div_epochs)}–{max(div_epochs)})")
    axes[1].set_title(
        f"Non-Stable Divergence Epochs (15/15 NaN)\nPeak Acc Before NaN: {np.mean(peak_accs):.1f}%",
        fontsize=10.5,
    )
    axes[1].set_xlabel("First Epoch with NaN Train Loss/Sat")
    axes[1].set_ylabel("Number of Runs")
    axes[1].set_xticks(range(min(div_epochs), max(div_epochs) + 1))
    axes[1].legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    p4 = plots_dir / "stable_vs_nonstable_ablation.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    created.append(p4)

    # 5. Stuck runs plot (threshold 50% across settings + const2 trajectories)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    rng = np.random.default_rng(42)
    non_nan_settings = [s for s, *_ in EXPECTED_SETTINGS if s != "ltn_nonstable_3000"]
    for idx, s in enumerate(non_nan_settings):
        runs = runs_by_setting[s]
        accs = [r.final_test_add_acc * 100.0 for r in runs]
        stuck_flags = [r.is_stuck for r in runs]
        jitter = rng.uniform(-0.18, 0.18, size=len(runs))
        for j, (acc, st) in enumerate(zip(accs, stuck_flags)):
            axes[0].scatter(
                idx + jitter[j],
                acc,
                color="#d62728" if st else "#1f77b4",
                alpha=0.8,
                s=32,
                edgecolors="white",
                linewidths=0.4,
            )
        n_st = sum(stuck_flags)
        axes[0].text(idx, 103.5, f"{n_st}/15", ha="center", va="bottom", fontsize=8, color="#d62728" if n_st > 0 else "#333333")

    axes[0].axhline(STUCK_ACC_THRESHOLD * 100.0, color="#d62728", linestyle="--", linewidth=1.4, label="Stuck threshold (50%)")
    axes[0].set_xticks(range(len(non_nan_settings)))
    axes[0].set_xticklabels([s.replace("_", "\n") for s in non_nan_settings], fontsize=8)
    axes[0].set_ylabel("Final Test Addition Accuracy (%)")
    axes[0].set_ylim(0, 112)
    axes[0].set_title("Per-Seed Final Accuracy & Stuck Counts (< 50%)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    for s, ls_style in [("ltn_const2_3000", "-"), ("ltn_const2_30000", "--")]:
        for r in runs_by_setting[s]:
            eps_r = [int(h["epoch"]) for h in r.history]
            accs_r = [float(h["test_add_acc"]) * 100.0 for h in r.history]
            axes[1].plot(
                eps_r,
                accs_r,
                color="#d62728" if r.is_stuck else "#2ca02c",
                linestyle=ls_style,
                alpha=0.65,
                linewidth=1.4,
            )
    axes[1].plot([], [], color="#2ca02c", label="Converged (>= 50%)")
    axes[1].plot([], [], color="#d62728", label="Stuck (< 50%)")
    axes[1].plot([], [], color="black", linestyle="-", label="3,000 pairs (7/15 stuck)")
    axes[1].plot([], [], color="black", linestyle="--", label="30,000 pairs (6/15 stuck)")
    axes[1].axhline(STUCK_ACC_THRESHOLD * 100.0, color="#d62728", linestyle=":", linewidth=1.2)
    axes[1].set_title("Constant p=2 Trajectories: Stuck vs Converged")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Test Addition Accuracy (%)")
    axes[1].set_xticks(range(1, 16, 2))
    axes[1].set_ylim(0, 103)
    axes[1].legend(loc="center right", fontsize=8.5)

    fig.tight_layout()
    p5 = plots_dir / "stuck_runs.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    created.append(p5)

    return created


def select_ui_checkpoint(
    runs: list[RunRecord],
    ckpt_dir: Path,
    dest_path: Path,
) -> RunRecord:
    """Pick the non-NaN ``ltn_schedule_3000`` run with highest final train satisfaction and copy to ``dest_path``."""
    eligible = [
        r for r in runs
        if (not r.is_nan) and r.final_train_sat is not None and math.isfinite(r.final_train_sat)
    ]
    if not eligible:
        raise RuntimeError("No eligible non-NaN ltn_schedule_3000 runs found for UI checkpoint selection.")
    winner = max(eligible, key=lambda r: float(r.final_train_sat))  # type: ignore[arg-type]
    src_path = ckpt_dir / f"ltn_schedule_3000_seed_{winner.seed}.pt"
    if not src_path.is_file():
        raise FileNotFoundError(f"Expected checkpoint not found: {src_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dest_path)
    return winner


def main() -> None:
    """Run Experiment 3 aggregation, write CSV/MD summaries and plots, and copy best UI checkpoint."""
    parser = argparse.ArgumentParser(description="Aggregate Experiment 3 results and generate summaries/plots.")
    parser.add_argument("--results_dir", type=Path, default=REPO_ROOT / "results" / "exp3")
    parser.add_argument("--ckpt_dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--skip_checkpoint_copy", action="store_true")
    args = parser.parse_args()

    runs_by_setting = load_all_settings(args.results_dir)
    summary_rows: list[dict[str, Any]] = []
    stable_nan_flags: list[str] = []

    for setting, n_pairs, label, family, paper_pct in EXPECTED_SETTINGS:
        runs = runs_by_setting[setting]
        row = summarize_setting(setting, n_pairs, label, family, paper_pct, runs)
        summary_rows.append(row)
        if setting != "ltn_nonstable_3000" and row["n_nan"] > 0:
            stable_nan_flags.append(f"`{setting}` had {row['n_nan']}/{row['n_runs']} NaN runs!")

    csv_path = args.results_dir / "summary.csv"
    md_path = args.results_dir / "summary.md"
    plots_dir = args.results_dir / "plots"

    write_summary_csv(summary_rows, csv_path)
    write_summary_md(summary_rows, runs_by_setting, stable_nan_flags, md_path)
    plot_paths = make_plots(runs_by_setting, summary_rows, plots_dir)

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    for p in plot_paths:
        print(f"Wrote {p}")

    if not args.skip_checkpoint_copy:
        dest = args.ckpt_dir / "digit_cnn_best.pt"
        winner = select_ui_checkpoint(runs_by_setting["ltn_schedule_3000"], args.ckpt_dir, dest)
        print(
            f"Selected UI checkpoint: ltn_schedule_3000 seed={winner.seed} "
            f"(train_sat={winner.final_train_sat:.6f}, test_add_acc={winner.final_test_add_acc:.4f}, "
            f"test_digit_acc={winner.final_test_digit_acc:.4f}) -> {dest}"
        )


if __name__ == "__main__":
    main()
