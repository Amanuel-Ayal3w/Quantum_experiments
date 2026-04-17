"""
Star Classification Experiment: VQC vs Classical FFNN

Trains both a Variational Quantum Circuit and a Classical FFNN on the
SDSS star_classification.csv dataset using engineered non-Euclidean +
photometric features.

Binary task:  STAR (class 0)  vs  non-STAR [GALAXY + QSO] (class 1)

Usage
-----
    python experiment_stars.py
"""

import sys
import os
import time
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # headless-safe backend
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from pennylane import numpy as pnp

from Embedding import EmbeddingLayer
from Ansatz import AnsatzLayer
from VQCModel import VQCModel
from Optimizer import Trainer
from ClassicalBaseline import ClassicalBaseline


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ======================================================================
# 1.  Load & engineer features
# ======================================================================

def load_star_data(csv_path=None, n_subsample=500, seed=42):
    """
    Load star_classification.csv, engineer features, subsample, and split.

    Returns
    -------
    dict with keys:
        X_train, X_val, X_test           -- classical features  (7-d)
        Xq_train, Xq_val, Xq_test       -- quantum features    (4-d, [0, pi])
        y_train, y_val, y_test           -- binary labels
        feature_names_classical          -- list[str]
        feature_names_quantum            -- list[str]
    """
    if csv_path is None:
        csv_path = os.path.join(SCRIPT_DIR, "..", "data", "star_classification.csv")

    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"  Total rows: {len(df):,}")

    # ---- binary target: STAR=0, non-STAR=1 ----------------------------
    df["label"] = (df["class"] != "STAR").astype(float)

    # ---- stratified subsample ------------------------------------------
    rng = np.random.default_rng(seed)
    idx_star     = df.index[df["label"] == 0].to_numpy()
    idx_nonstar  = df.index[df["label"] == 1].to_numpy()
    n_per_class  = n_subsample // 2
    pick_star    = rng.choice(idx_star,    min(len(idx_star),    n_per_class), replace=False)
    pick_nonstar = rng.choice(idx_nonstar, min(len(idx_nonstar), n_per_class), replace=False)
    sampled = df.loc[np.concatenate([pick_star, pick_nonstar])].reset_index(drop=True)
    print(f"  Subsampled to {len(sampled)} rows "
          f"(STAR={int((sampled['label'] == 0).sum())}, "
          f"non-STAR={int((sampled['label'] == 1).sum())})")

    # ---- feature engineering -------------------------------------------
    alpha_rad     = sampled["alpha"].values * np.pi / 180.0
    delta_scaled  = (sampled["delta"].values + 90.0) * np.pi / 180.0
    log_redshift  = np.log1p(np.abs(sampled["redshift"].values))

    u_g = sampled["u"].values - sampled["g"].values
    g_r = sampled["g"].values - sampled["r"].values
    r_i = sampled["r"].values - sampled["i"].values
    i_z = sampled["i"].values - sampled["z"].values

    # Classical features (7-d)
    X_classical = np.column_stack([
        alpha_rad, delta_scaled, log_redshift,
        u_g, g_r, r_i, i_z,
    ])
    feature_names_classical = [
        "alpha_rad", "delta_scaled", "log_redshift",
        "u-g", "g-r", "r-i", "i-z",
    ]

    # Quantum features (4-d) — normalised to [0, pi]
    q_feats_raw = np.column_stack([alpha_rad, delta_scaled, log_redshift, g_r])
    q_min = q_feats_raw.min(axis=0)
    q_max = q_feats_raw.max(axis=0)
    X_quantum = (q_feats_raw - q_min) / (q_max - q_min + 1e-12) * np.pi
    feature_names_quantum = ["alpha_rad", "delta_scaled", "log_redshift", "g-r"]

    y = sampled["label"].values

    # ---- train / val / test  (60 / 20 / 20) ----------------------------
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    idx_train, idx_tmp = train_test_split(
        idx, test_size=0.4, random_state=seed, stratify=y
    )
    y_tmp = y[idx_tmp]
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=0.5, random_state=seed, stratify=y_tmp
    )

    data = {}
    for name, arr in [("X", X_classical), ("Xq", X_quantum), ("y", y)]:
        data[f"{name}_train"] = arr[idx_train]
        data[f"{name}_val"]   = arr[idx_val]
        data[f"{name}_test"]  = arr[idx_test]

    data["feature_names_classical"] = feature_names_classical
    data["feature_names_quantum"]   = feature_names_quantum

    print(f"  Split: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")
    return data


# ======================================================================
# 2.  VQC construction
# ======================================================================

def build_vqc_model(n_qubits=4, n_layers=3):
    embedding = EmbeddingLayer(method="angle")
    ansatz = AnsatzLayer(method="strong", n_layers=n_layers)
    model = VQCModel(
        n_qubits=n_qubits,
        embedding=embedding,
        ansatz=ansatz,
        measurement="expval",
        dropout_rate=0.0,
    )
    return model, ansatz


# ======================================================================
# 3.  Train VQC
# ======================================================================

def train_vqc(data, model, ansatz, epochs=50, stepsize=0.1, batch_size=25):
    n_qubits = model.n_qubits

    # Convert labels from {0,1} → {-1,+1} for expval in [-1,1]
    def to_signed(y):
        return pnp.array(2.0 * y - 1.0, requires_grad=False)

    Xq_train = pnp.array(data["Xq_train"], requires_grad=False)
    yq_train = to_signed(data["y_train"])
    Xq_val   = pnp.array(data["Xq_val"],   requires_grad=False)
    yq_val   = to_signed(data["y_val"])
    Xq_test  = pnp.array(data["Xq_test"],  requires_grad=False)

    trainer = Trainer(
        model,
        optimizer_type="adam",
        stepsize=stepsize,
        batch_size=batch_size,
    )

    weight_shape = ansatz.get_weight_shape(n_qubits)
    vqc_param_count = int(np.prod(weight_shape))

    print("\n" + "=" * 55)
    print("  VQC Training  (angle embedding, 4 qubits)")
    print(f"  Ansatz: StronglyEntanglingLayers × {ansatz.n_layers} layers")
    print(f"  Weight shape: {weight_shape}  →  {vqc_param_count} trainable params")
    print("=" * 55)
    t0 = time.time()

    results = trainer.fit(
        Xq_train, yq_train,
        epochs=epochs,
        X_val=Xq_val, Y_val=yq_val,
        patience=10,
        verbose_every=5,
    )
    elapsed = time.time() - t0
    print(f"  VQC training time: {elapsed:.1f}s")

    weights = results["weights"]
    model.eval()

    # Evaluate on test set
    preds_raw   = np.array([float(model.forward(x, weights)) for x in Xq_test])
    preds_class = (preds_raw > 0.0).astype(int)
    y_test      = data["y_test"].astype(int)
    acc         = np.mean(preds_class == y_test)
    print(f"  VQC test accuracy: {acc:.2%}")

    return results, acc, vqc_param_count


# ======================================================================
# 4.  Train Classical FFNN
# ======================================================================

def train_classical(data, epochs=50):
    n_input = data["X_train"].shape[1]
    baseline = ClassicalBaseline(n_input=n_input, hidden_size=32, lr=0.01)
    cls_param_count = baseline.param_count()

    print(f"\n{'=' * 55}")
    print(f"  Classical FFNN  ({cls_param_count} params, {n_input}-d input)")
    print(f"  Architecture: {n_input} → 32 → 32 → 1 (sigmoid)")
    print(f"{'=' * 55}")
    t0 = time.time()

    cls_results = baseline.fit(
        data["X_train"].astype(np.float32),
        data["y_train"].astype(np.float32),
        epochs=epochs,
        X_val=data["X_val"].astype(np.float32),
        Y_val=data["y_val"].astype(np.float32),
        verbose_every=40,
    )
    elapsed = time.time() - t0
    print(f"  FFNN training time: {elapsed:.1f}s")

    preds = baseline.predict_classes(data["X_test"].astype(np.float32))
    acc   = np.mean(preds == data["y_test"].astype(int))
    print(f"  FFNN test accuracy: {acc:.2%}")

    return cls_results, acc, cls_param_count


# ======================================================================
# 5.  Plotting
# ======================================================================

def plot_results(vqc_results, cls_results, vqc_acc, cls_acc, data,
                 vqc_params=36, cls_params=1345):
    """
    Create a 1×3 figure:
      [0] Feature distribution (alpha vs delta, coloured by class)
      [1] Loss curves (VQC + Classical, train & val)
      [2] Accuracy bar chart
    """
    save_path = os.path.join(SCRIPT_DIR, "stars_results.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle("Star Classification: VQC vs Classical FFNN",
                 fontsize=14, fontweight="bold", y=0.98)

    # ---- (0) Feature scatter -----------------------------------------
    ax = axes[0]
    X_all = np.vstack([data["X_train"], data["X_val"], data["X_test"]])
    y_all = np.concatenate([data["y_train"], data["y_val"], data["y_test"]])
    colors = ["#2196F3" if lbl == 0 else "#FF5722" for lbl in y_all]
    ax.scatter(X_all[:, 0], X_all[:, 1], c=colors, s=12, alpha=0.7, edgecolors="none")
    ax.set_xlabel("α (radians)")
    ax.set_ylabel("δ (scaled)")
    ax.set_title("Dataset: STAR (blue) vs non-STAR (red)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2196F3", label="STAR"),
                       Patch(color="#FF5722", label="GALAXY+QSO")],
              loc="upper right", fontsize=8)

    # ---- (1) Loss curves ---------------------------------------------
    ax = axes[1]
    vqc_train = vqc_results["train_history"]
    vqc_val   = vqc_results["val_history"]
    cls_train = cls_results["train_history"]
    cls_val   = cls_results["val_history"]

    vqc_epochs = np.arange(1, len(vqc_train) + 1)
    cls_epochs = np.arange(1, len(cls_train) + 1)

    ax.plot(vqc_epochs, vqc_train, label="VQC train", color="#1565C0", linewidth=1.5)
    if vqc_val:
        ax.plot(vqc_epochs[:len(vqc_val)], vqc_val, label="VQC val", color="#1565C0",
                linestyle="--", linewidth=1.2, alpha=0.7)

    ax.plot(cls_epochs, cls_train, label="FFNN train", color="#E65100", linewidth=1.5)
    if cls_val:
        ax.plot(cls_epochs[:len(cls_val)], cls_val, label="FFNN val", color="#E65100",
                linestyle="--", linewidth=1.2, alpha=0.7)

    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_xlim(1, max(len(vqc_train), len(cls_train)))
    ax.set_ylabel("Cost / Loss")
    ax.set_title("Training & Validation Loss")

    # Combined legend
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color="#1565C0", lw=1.5, label="VQC train"),
        Line2D([0], [0], color="#1565C0", lw=1.2, ls="--", label="VQC val"),
        Line2D([0], [0], color="#E65100", lw=1.5, label="FFNN train"),
        Line2D([0], [0], color="#E65100", lw=1.2, ls="--", label="FFNN val"),
    ]
    ax.legend(handles=legend_items, fontsize=8, loc="upper right")

    # ---- (2) Accuracy bar chart --------------------------------------
    ax = axes[2]
    bars = ax.bar(
        [f"VQC\n({vqc_params} params)", f"FFNN\n({cls_params} params)"],
        [vqc_acc, cls_acc],
        color=["#1565C0", "#E65100"],
        width=0.5,
        edgecolor="white",
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Accuracy Comparison")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, label="Random baseline")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, [vqc_acc, cls_acc]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.1%}", ha="center", fontweight="bold", fontsize=12)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nResults figure saved → {save_path}")


def plot_dataset_txyz(data):
        """
        Save a dataset visualizer in t-xyz space as a single PNG.

        Mapping used:
            t -> log_redshift
            x -> alpha_rad
            y -> delta_scaled
            z -> g-r
        """
        save_path = os.path.join(SCRIPT_DIR, "stars_txyz.png")

        # Rebuild full quantum feature matrix [alpha_rad, delta_scaled, log_redshift, g-r]
        Xq_all = np.vstack([data["Xq_train"], data["Xq_val"], data["Xq_test"]])
        y_all = np.concatenate([data["y_train"], data["y_val"], data["y_test"]]).astype(int)

        x = Xq_all[:, 0]
        y = Xq_all[:, 1]
        t = Xq_all[:, 2]
        z = Xq_all[:, 3]

        fig = plt.figure(figsize=(8.5, 7.0))
        ax = fig.add_subplot(111, projection="3d")

        # Show class by marker color and encode t in marker size for a simple t-xyz view.
        is_star = y_all == 0
        is_nonstar = y_all == 1

        size_base = 16.0
        size_scale = 22.0
        sizes = size_base + size_scale * (t / (np.pi + 1e-12))

        ax.scatter(x[is_star], y[is_star], z[is_star],
                             s=sizes[is_star], c="#1E88E5", alpha=0.72, edgecolors="none", label="STAR")
        ax.scatter(x[is_nonstar], y[is_nonstar], z[is_nonstar],
                             s=sizes[is_nonstar], c="#F4511E", alpha=0.72, edgecolors="none", label="GALAXY+QSO")

        ax.set_title("Dataset Visualizer in t-xyz Space")
        ax.set_xlabel("x = alpha_rad (scaled)")
        ax.set_ylabel("y = delta_scaled")
        ax.set_zlabel("z = g-r (scaled)")
        ax.legend(loc="upper left", fontsize=9)

        note = "t = log_redshift (encoded in point size)"
        fig.text(0.5, 0.02, note, ha="center", fontsize=9)

        plt.tight_layout(rect=[0, 0.04, 1, 1])
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"t-xyz dataset figure saved → {save_path}")


# ======================================================================
# 6.  Main
# ======================================================================

def main():
    data = load_star_data(n_subsample=500, seed=42)

    # Shared architecture used for VQC training
    model, ansatz = build_vqc_model(n_qubits=4, n_layers=3)

    # Train both models
    vqc_res, vqc_acc, vqc_params = train_vqc(data, model, ansatz, epochs=50, stepsize=0.1, batch_size=25)
    cls_res, cls_acc, cls_params = train_classical(data, epochs=50)

    # Summary
    print(f"\n{'=' * 55}")
    print(f"  FINAL RESULTS")
    print(f"{'=' * 55}")
    print(f"  VQC  accuracy: {vqc_acc:.2%}  ({vqc_params} params)")
    print(f"  FFNN accuracy: {cls_acc:.2%}  ({cls_params} params)")
    print(f"  Parameter ratio: FFNN uses {cls_params / vqc_params:.1f}× more params")
    print(f"{'=' * 55}")

    # Plot everything
    plot_results(vqc_res, cls_res, vqc_acc, cls_acc, data,
                 vqc_params=vqc_params, cls_params=cls_params)
    plot_dataset_txyz(data)


if __name__ == "__main__":
    main()
