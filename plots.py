"""
Generate publication-style plots from results/results.json.

Plots:
1. PINN training / validation loss
2. PINN validation MSE
3. Test-set performance
4. Uncertainty decomposition ablation
5. Conformal vs fixed threshold
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

RESULTS_FILE = Path("results") / "results.json"
PLOTS_DIR = Path("results") / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Load results
# ============================================================

if not RESULTS_FILE.exists():
    raise FileNotFoundError(
        f"Results file not found: {RESULTS_FILE.resolve()}"
    )

with open(RESULTS_FILE, "r") as f:
    results = json.load(f)


# ============================================================
# Helper
# ============================================================

def save_plot(filename):
    path = PLOTS_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {path}")


# ============================================================
# 1. TRAINING / VALIDATION LOSS
# ============================================================

history = results.get("training_history")

if history:
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])

    epochs = range(1, len(train_loss) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_loss,
        marker="o",
        label="Training loss",
    )

    plt.plot(
        epochs,
        val_loss,
        marker="o",
        label="Validation loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Evidential PINN Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("training_validation_loss.png")


# ============================================================
# 2. VALIDATION MSE
# ============================================================

if history and history.get("val_mse"):

    val_mse = history["val_mse"]
    epochs = range(1, len(val_mse) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        val_mse,
        marker="o",
        label="Validation MSE",
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Validation MSE During PINN Training")
    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("validation_mse.png")


# ============================================================
# 3. TEST SET PERFORMANCE
# ============================================================

test = results.get("test_metrics")

if test:

    labels = [
        "Precision",
        "Recall",
        "F1",
        "AUC-PR",
    ]

    values = [
        test["precision"],
        test["recall"],
        test["f1"],
        test["auc_pr"],
    ]

    plt.figure(figsize=(9, 5))

    bars = plt.bar(labels, values)

    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Test Set Performance — Conformal Threshold")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    plt.grid(axis="y", alpha=0.3)

    save_plot("test_set_performance.png")


# ============================================================
# 4. ABLATION 1 — UNCERTAINTY DECOMPOSITION
# ============================================================

ablation_unc = results.get("ablation_uncertainty")

if ablation_unc:

    methods = list(ablation_unc.keys())

    labels = [
        "Decomposed\n(epistemic only)",
        "Combined\n(epistemic + aleatoric)",
    ]

    f1 = [
        ablation_unc[m]["f1"]
        for m in methods
    ]

    recall = [
        ablation_unc[m]["recall"]
        for m in methods
    ]

    auc_pr = [
        ablation_unc[m]["auc_pr"]
        for m in methods
    ]

    x = range(len(methods))
    width = 0.25

    plt.figure(figsize=(9, 5))

    plt.bar(
        [i - width for i in x],
        f1,
        width,
        label="F1",
    )

    plt.bar(
        x,
        recall,
        width,
        label="Recall",
    )

    plt.bar(
        [i + width for i in x],
        auc_pr,
        width,
        label="AUC-PR",
    )

    plt.xticks(list(x), labels)

    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Ablation 1 — Uncertainty Decomposition")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_plot("ablation_uncertainty_decomposition.png")


# ============================================================
# 5. ABLATION 2 — CONFORMAL VS FIXED THRESHOLD
# ============================================================

ablation_threshold = results.get("ablation_threshold")

if ablation_threshold:

    methods = list(ablation_threshold.keys())

    labels = []

    for method in methods:
        if method == "conformal":
            labels.append("Conformal")
        elif method.startswith("fixed_tau_"):
            tau = method.replace("fixed_tau_", "")
            labels.append(f"τ = {tau}")

    f1 = [
        ablation_threshold[m]["f1"]
        for m in methods
    ]

    recall = [
        ablation_threshold[m]["recall"]
        for m in methods
    ]

    miss_rate = [
        ablation_threshold[m]["miss_rate"] * 100
        for m in methods
    ]

    x = range(len(methods))
    width = 0.25

    plt.figure(figsize=(11, 5))

    plt.bar(
        [i - width for i in x],
        f1,
        width,
        label="F1",
    )

    plt.bar(
        x,
        recall,
        width,
        label="Recall",
    )

    plt.bar(
        [i + width for i in x],
        miss_rate,
        width,
        label="Miss rate (%)",
    )

    plt.xticks(
        list(x),
        labels,
        rotation=15,
    )

    plt.ylabel("Value")
    plt.title("Ablation 2 — Conformal vs Fixed Threshold")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    save_plot("ablation_conformal_vs_fixed.png")


# ============================================================
# 6. THRESHOLD VS F1 / RECALL
# ============================================================

if ablation_threshold:

    thresholds = []
    f1_values = []
    recall_values = []

    for method, metrics in ablation_threshold.items():

        if method == "conformal":
            continue

        if method.startswith("fixed_tau_"):
            tau = float(method.replace("fixed_tau_", ""))

            thresholds.append(tau)
            f1_values.append(metrics["f1"])
            recall_values.append(metrics["recall"])

    plt.figure(figsize=(9, 5))

    plt.plot(
        thresholds,
        f1_values,
        marker="o",
        label="F1",
    )

    plt.plot(
        thresholds,
        recall_values,
        marker="o",
        label="Recall",
    )

    plt.xlabel("Fixed decision threshold")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.title("Effect of Fixed Decision Threshold")

    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("threshold_vs_f1_recall.png")


# ============================================================
# Done
# ============================================================

print("\n==========================================")
print("Plot generation complete.")
print(f"Output directory: {PLOTS_DIR.resolve()}")
print("==========================================")