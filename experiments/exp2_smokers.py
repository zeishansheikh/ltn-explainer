"""Experiment 2: Smokers-Friends-Cancer semi-supervised embedding learning (SPEC Sec. 6 E2, Paper Sec. 4.7)."""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

from ltn_mini.knowledge_base import KnowledgeBase

PEOPLE = list("abcdefghijklmn")
X1 = list("abcdefgh")
X2 = list("ijklmn")
SMOKERS = set("aefgjn")
CANCER = set("ae")
FRIENDS = {
    ("a", "b"), ("a", "e"), ("a", "f"), ("a", "g"),
    ("b", "c"), ("c", "d"), ("e", "f"), ("g", "h"),
    ("i", "j"), ("j", "m"), ("k", "l"), ("m", "n"),
}

PHI1_STR = "forall p: Cancer(p) -> Smokes(p)"
PHI2_STR = "forall p, q: (Cancer(p) | Cancer(q)) -> Friends(p, q)"


class UnaryPredicateMLP(nn.Module):
    """Unary predicate sigmoid(Dense(8, elu) -> Dense(8, elu) -> Dense(1)) on R^5 embeddings (SPEC E2, Table A.3)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 8),
            nn.ELU(),
            nn.Linear(8, 8),
            nn.ELU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return truth values in [0, 1] for embeddings ``x`` of shape ``(B, 5)``."""
        return self.net(x).squeeze(-1)


class BinaryPredicateMLP(nn.Module):
    """Binary predicate sigmoid(Dense(8, elu) -> Dense(8, elu) -> Dense(1)) on concatenated embeddings (SPEC E2)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 8),
            nn.ELU(),
            nn.Linear(8, 8),
            nn.ELU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return truth values in [0, 1] for embedding pairs ``(x, y)`` of shape ``(B, 5)``."""
        return self.net(torch.cat([x, y], dim=-1)).squeeze(-1)


class SmokersModel(nn.Module):
    """Container holding learnable R^5 person embeddings and Smokes/Friends/Cancer MLPs (SPEC Sec. 6 E2)."""

    def __init__(self, n_people: int = 14, emb_dim: int = 5) -> None:
        super().__init__()
        # Uniform U(0, 1) initialization per SPEC Sec. 6 E2 and PLAN Sec. 9.
        self.embeddings = nn.Parameter(torch.rand((n_people, emb_dim), dtype=torch.float32))
        self.smokes = UnaryPredicateMLP()
        self.friends = BinaryPredicateMLP()
        self.cancer = UnaryPredicateMLP()


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility (AGENTS rule 5)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_smokers_kb(model: SmokersModel) -> KnowledgeBase:
    """Construct the complete Smokers-Friends-Cancer KnowledgeBase (SPEC Sec. 6 E2, Paper Eqs. 46-57)."""
    kb = KnowledgeBase(sat_p=2.0, eps=1e-4)
    kb.add_domain("people")

    for idx, name in enumerate(PEOPLE):
        kb.add_constant(name, "people", lambda i=idx: model.embeddings[i])

    # Training variables x, y and query variables p, q all range over all 14 people.
    for vname in ("x", "y", "p", "q"):
        kb.add_variable(vname, "people", lambda: model.embeddings)

    kb.add_predicate("Smokes", ("people",), model.smokes)
    kb.add_predicate("Friends", ("people", "people"), model.friends)
    kb.add_predicate("Cancer", ("people",), model.cancer)

    # Facts (46)-(51)
    for u, v in sorted(FRIENDS):
        kb.add_axiom(f"Friends({u}, {v})", label="(46)", tag="fact")

    for i, u in enumerate(PEOPLE):
        for v in PEOPLE[i + 1 :]:
            if (u, v) not in FRIENDS:
                kb.add_axiom(f"~Friends({u}, {v})", label="(47)", tag="fact")

    for u in PEOPLE:
        if u in SMOKERS:
            kb.add_axiom(f"Smokes({u})", label="(48)", tag="fact")
        else:
            kb.add_axiom(f"~Smokes({u})", label="(49)", tag="fact")

    for u in X1:
        if u in CANCER:
            kb.add_axiom(f"Cancer({u})", label="(50)", tag="fact")
        else:
            kb.add_axiom(f"~Cancer({u})", label="(51)", tag="fact")

    # General rules (52)-(57)
    kb.add_axiom("forall x: ~Friends(x, x)", label="(52)", tag="rule", p=6.0)
    kb.add_axiom("forall x, y: Friends(x, y) -> Friends(y, x)", label="(53)", tag="rule", p=6.0)
    kb.add_axiom("forall x: exists y: Friends(x, y)", label="(54)", tag="rule", p=2.0)
    kb.add_axiom("forall x, y: (Friends(x, y) & Smokes(x)) -> Smokes(y)", label="(55)", tag="rule", p=2.0)
    kb.add_axiom("forall x: Smokes(x) -> Cancer(x)", label="(56)", tag="rule", p=2.0)
    kb.add_axiom("forall x: ~Cancer(x) -> ~Smokes(x)", label="(57)", tag="rule", p=2.0)
    return kb


def eval_queries_no_trace(kb: KnowledgeBase, exists_p: float) -> tuple[float, float, float]:
    """Evaluate SatAgg and queries phi1, phi2 (forall p=5) without tracing (SPEC Sec. 5, 6 E2)."""
    with torch.no_grad():
        sat = kb.sat(exists_p=exists_p).item()
        v1, _ = kb.query(PHI1_STR, trace=False, forall_p=5.0, exists_p=exists_p)
        v2, _ = kb.query(PHI2_STR, trace=False, forall_p=5.0, exists_p=exists_p)
    return sat, float(v1.tensor.item()), float(v2.tensor.item())


def run_single(seed: int, epochs: int, lr: float = 0.001, log_every: int = 10) -> dict:
    """Train one seed of Experiment 2 and return history, KB, and model (SPEC Sec. 6 E2)."""
    set_seed(seed)
    model = SmokersModel()
    kb = build_smokers_kb(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    with torch.no_grad():
        before_axioms = [float(v.item()) for v in kb.axiom_values(exists_p=1.0)]
        sat0, phi1_0, phi2_0 = eval_queries_no_trace(kb, exists_p=1.0)

    history: list[dict] = [
        {"epoch": 0, "exists_p": 1.0, "sat": sat0, "phi1": phi1_0, "phi2": phi2_0}
    ]

    for epoch in range(1, epochs + 1):
        exists_p = 1.0 if epoch <= 200 else 6.0
        model.train()
        optimizer.zero_grad()
        # Training strictly runs with trace=None inside kb.loss().
        loss = kb.loss(exists_p=exists_p)
        loss.backward()
        optimizer.step()

        if epoch % log_every == 0 or epoch == epochs:
            model.eval()
            sat_val, phi1_val, phi2_val = eval_queries_no_trace(kb, exists_p=exists_p)
            history.append(
                {"epoch": epoch, "exists_p": exists_p, "sat": sat_val, "phi1": phi1_val, "phi2": phi2_val}
            )

    model.eval()
    final_exists_p = 1.0 if epochs <= 200 else 6.0
    with torch.no_grad():
        after_axioms = [float(v.item()) for v in kb.axiom_values(exists_p=final_exists_p)]

    return {
        "seed": seed,
        "model": model,
        "kb": kb,
        "history": history,
        "before_axioms": before_axioms,
        "after_axioms": after_axioms,
        "final_exists_p": final_exists_p,
    }


def save_outputs(result: dict, out_dir: Path, ckpt_path: Path, epochs: int) -> dict:
    """Save CSV tables, JSON summaries, example traces, plots, and checkpoint for Experiment 2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    model: SmokersModel = result["model"]
    kb: KnowledgeBase = result["kb"]
    history: list[dict] = result["history"]
    final_exists_p: float = result["final_exists_p"]

    # 1. Per-epoch CSV
    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "exists_p", "sat", "phi1", "phi2"])
        writer.writeheader()
        writer.writerows(history)

    # 2. Before / after axiom values JSON (for UI Knowledge Base page)
    axiom_records = []
    for ax, bef, aft in zip(kb.axioms, result["before_axioms"], result["after_axioms"]):
        axiom_records.append(
            {
                "label": ax.label,
                "text": ax.formula.pretty(),
                "tag": ax.tag,
                "p": ax.p if ax.p is not None else 2.0,
                "before": bef,
                "after": aft,
            }
        )

    axiom_payload = {
        "seed": result["seed"],
        "epochs": epochs,
        "sat_before": history[0]["sat"],
        "sat_after": history[-1]["sat"],
        "phi1_before": history[0]["phi1"],
        "phi1_after": history[-1]["phi1"],
        "phi2_before": history[0]["phi2"],
        "phi2_after": history[-1]["phi2"],
        "axioms": axiom_records,
    }
    with open(out_dir / "axiom_values.json", "w") as f:
        json.dump(axiom_payload, f, indent=2)

    # 3. Learned truth values for Smokes, Cancer, and 14x14 Friends matrix
    with torch.no_grad():
        emb = model.embeddings.detach()
        smokes_vals = model.smokes(emb).cpu().numpy()
        cancer_vals = model.cancer(emb).cpu().numpy()
        # Evaluate Friends on all 14x14 pairs via aligned grid
        x_exp = emb.unsqueeze(1).expand(14, 14, 5).reshape(196, 5)
        y_exp = emb.unsqueeze(0).expand(14, 14, 5).reshape(196, 5)
        friends_mat = model.friends(x_exp, y_exp).reshape(14, 14).cpu().numpy()

    with open(out_dir / "truth_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["person", "group", "given_smokes", "learned_smokes", "given_cancer", "learned_cancer"])
        for i, p in enumerate(PEOPLE):
            grp = "X1" if p in X1 else "X2"
            g_sm = 1.0 if p in SMOKERS else 0.0
            g_ca = (1.0 if p in CANCER else 0.0) if p in X1 else ""
            writer.writerow([p, grp, g_sm, round(float(smokes_vals[i]), 6), g_ca, round(float(cancer_vals[i]), 6)])

    with open(out_dir / "friends_matrix.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["person"] + PEOPLE)
        for i, p in enumerate(PEOPLE):
            writer.writerow([p] + [round(float(v), 6) for v in friends_mat[i]])

    # 4. Run final queries with trace=True and save example traces
    with torch.no_grad():
        v1, tr1 = kb.query(PHI1_STR, trace=True, forall_p=5.0, exists_p=final_exists_p)
        v2, tr2 = kb.query(PHI2_STR, trace=True, forall_p=5.0, exists_p=final_exists_p)
    with open(out_dir / "example_traces.json", "w") as f:
        json.dump(
            {
                "phi1": {"query": PHI1_STR, "forall_p": 5.0, "value": float(v1.tensor.item()), "trace": tr1},
                "phi2": {"query": PHI2_STR, "forall_p": 5.0, "value": float(v2.tensor.item()), "trace": tr2},
            },
            f,
            indent=2,
        )

    # 5. Checkpoint (embeddings + MLPs)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "seed": result["seed"],
            "epochs": epochs,
            "people": PEOPLE,
            "sat_after": history[-1]["sat"],
            "phi1_after": history[-1]["phi1"],
            "phi2_after": history[-1]["phi2"],
        },
        ckpt_path,
    )

    # 6. Plots: SatAgg vs epoch, phi1/phi2 vs epoch, Friends heatmap (+ Smokes/Cancer), PCA embeddings
    ep_arr = [h["epoch"] for h in history]
    sat_arr = [h["sat"] for h in history]
    phi1_arr = [h["phi1"] for h in history]
    phi2_arr = [h["phi2"] for h in history]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ep_arr, sat_arr, color="#1f77b4", linewidth=2, label="SatAgg (K)")
    if epochs > 200:
        ax.axvline(200, color="gray", linestyle="--", linewidth=1, label="p_exists: 1 -> 6")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SatAgg")
    ax.set_title("Exp 2 Smokers-Friends-Cancer: Satisfiability over Epochs")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "sat_vs_epoch.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ep_arr, phi1_arr, color="#2ca02c", linewidth=2, label="phi1: forall p (Cancer(p) -> Smokes(p))")
    ax.plot(ep_arr, phi2_arr, color="#d62728", linewidth=2, label="phi2: forall p,q ((C(p)|C(q)) -> F(p,q))")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Truth Value (forall p=5)")
    ax.set_title("Exp 2: Queries phi1 and phi2 over Epochs")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "queries_vs_epoch.png", dpi=150)
    plt.close(fig)

    # Friends heatmap + Smokes/Cancer bar comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.3, 1.0]})
    im = axes[0].imshow(friends_mat, vmin=0, vmax=1, cmap="YlGnBu")
    axes[0].set_xticks(range(14))
    axes[0].set_xticklabels(PEOPLE)
    axes[0].set_yticks(range(14))
    axes[0].set_yticklabels(PEOPLE)
    axes[0].set_title("Learned Friends(x, y) Matrix")
    axes[0].axvline(7.5, color="red", linestyle="--", linewidth=1)
    axes[0].axhline(7.5, color="red", linestyle="--", linewidth=1)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    sc_mat = np.stack([smokes_vals, cancer_vals], axis=1)
    im2 = axes[1].imshow(sc_mat, vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Smokes(x)", "Cancer(x)"])
    axes[1].set_yticks(range(14))
    axes[1].set_yticklabels([f"{p} ({'X1' if p in X1 else 'X2'})" for p in PEOPLE])
    axes[1].set_title("Learned Smokes & Cancer")
    for r in range(14):
        for c in range(2):
            axes[1].text(c, r, f"{sc_mat[r, c]:.2f}", ha="center", va="center", color="black", fontsize=7)
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "friends_heatmap.png", dpi=150)
    plt.close(fig)

    # PCA of embeddings colored by group (X1 vs X2) and smoking status
    pca = PCA(n_components=2, random_state=result["seed"])
    coords = pca.fit_transform(emb.cpu().numpy())
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for i, p in enumerate(PEOPLE):
        color = "#1f77b4" if p in X1 else "#ff7f0e"
        marker = "^" if p in SMOKERS else "o"
        ax.scatter(coords[i, 0], coords[i, 1], c=color, marker=marker, s=90, edgecolors="black", linewidths=0.7)
        ax.annotate(p, (coords[i, 0], coords[i, 1]), xytext=(5, 4), textcoords="offset points", fontsize=9, fontweight="bold")
    # Legend entries
    ax.scatter([], [], c="#1f77b4", marker="o", label="Group X1 (a-h)")
    ax.scatter([], [], c="#ff7f0e", marker="o", label="Group X2 (i-n)")
    ax.scatter([], [], c="gray", marker="^", label="Smoker")
    ax.scatter([], [], c="gray", marker="o", label="Non-smoker")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("Exp 2: PCA of Learned R^5 Person Embeddings")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "embeddings_pca.png", dpi=150)
    plt.close(fig)

    summary = {
        "experiment": "exp2_smokers",
        "seed": result["seed"],
        "epochs": epochs,
        "lr": 0.001,
        "sat_p": 2.0,
        "eps": 1e-4,
        "query_forall_p": 5.0,
        "sat_before": history[0]["sat"],
        "sat_after": history[-1]["sat"],
        "phi1_before": history[0]["phi1"],
        "phi1_after": history[-1]["phi1"],
        "phi2_before": history[0]["phi2"],
        "phi2_after": history[-1]["phi2"],
        "learned_smokes": {p: float(smokes_vals[i]) for i, p in enumerate(PEOPLE)},
        "learned_cancer": {p: float(cancer_vals[i]) for i, p in enumerate(PEOPLE)},
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Experiment 2."""
    parser = argparse.ArgumentParser(description="LTN Experiment 2: Smokers-Friends-Cancer.")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=3, help="Starting random seed.")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs (best/last saved for UI).")
    parser.add_argument("--out", type=str, default="results/exp2", help="Output directory.")
    parser.add_argument("--quick", action="store_true", help="Quick smoke mode: 100 epochs, 1 run.")
    return parser.parse_args()


def main() -> None:
    """Run Experiment 2 and save all tables, traces, plots, and checkpoint (SPEC Sec. 6 E2)."""
    args = parse_args()
    if args.quick:
        args.epochs = 100
        args.runs = 1

    out_dir = Path(args.out)
    ckpt_path = Path("checkpoints/smokers.pt")

    t0 = time.time()
    all_runs = [run_single(seed=args.seed + i, epochs=args.epochs) for i in range(args.runs)]
    elapsed = time.time() - t0

    # Pick the run with highest final satisfaction for the saved artifacts/UI checkpoint.
    best_run = max(all_runs, key=lambda r: r["history"][-1]["sat"])
    summary = save_outputs(best_run, out_dir=out_dir, ckpt_path=ckpt_path, epochs=args.epochs)

    if args.runs > 1:
        multi = {
            "runs": args.runs,
            "seeds": [r["seed"] for r in all_runs],
            "sat_after_mean": float(np.mean([r["history"][-1]["sat"] for r in all_runs])),
            "sat_after_std": float(np.std([r["history"][-1]["sat"] for r in all_runs], ddof=1)),
            "phi1_after_mean": float(np.mean([r["history"][-1]["phi1"] for r in all_runs])),
            "phi2_after_mean": float(np.mean([r["history"][-1]["phi2"] for r in all_runs])),
        }
        summary["multi_run"] = multi
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    print(f"Exp 2 finished in {elapsed:.2f}s ({args.runs} run(s), {args.epochs} epochs, best seed={best_run['seed']})")
    print(f"SatAgg: {summary['sat_before']:.4f} -> {summary['sat_after']:.4f}")
    print(f"phi1 (forall p: Cancer(p) -> Smokes(p)): {summary['phi1_before']:.4f} -> {summary['phi1_after']:.4f}")
    print(f"phi2 (forall p,q: (Cancer(p)|Cancer(q)) -> Friends(p,q)): {summary['phi2_before']:.4f} -> {summary['phi2_after']:.4f}")


if __name__ == "__main__":
    main()
