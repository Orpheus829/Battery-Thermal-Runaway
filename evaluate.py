"""
Evaluation: ablations, metrics, results table.
Three ablations the paper stands or falls on:
  1. Decomposed uncertainty vs single sigma²
  2. Conformal tau vs fixed threshold
  3. CNN+LSTM vs LSTM-only
"""

import numpy as np
import json
import os
from typing import Dict, List, Optional
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve,
    average_precision_score, f1_score
)


def detection_metrics(
    y_true: np.ndarray,
    P_risk: np.ndarray,
    tau: float,
) -> Dict[str, float]:
    """Full detection metrics at threshold tau."""
    preds = (P_risk >= tau).astype(int)
    tp = ((preds == 1) & (y_true == 1)).sum()
    fp = ((preds == 1) & (y_true == 0)).sum()
    fn = ((preds == 0) & (y_true == 1)).sum()
    tn = ((preds == 0) & (y_true == 0)).sum()

    n_tr = y_true.sum()
    return {
        "tau":       float(tau),
        "miss_rate": float(fn / (n_tr + 1e-8)),
        "fpr":       float(fp / (fp + tn + 1e-8)),
        "precision": float(tp / (tp + fp + 1e-8)),
        "recall":    float(tp / (tp + fn + 1e-8)),
        "f1":        float(f1_score(y_true, preds, zero_division=0)),
        "auc_roc":   float(roc_auc_score(y_true, P_risk)) if y_true.sum() > 0 else 0.0,
        "auc_pr":    float(average_precision_score(y_true, P_risk)) if y_true.sum() > 0 else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def ablation_uncertainty_decomposition(
    y_true: np.ndarray,
    E_AE: np.ndarray,
    sigma2_epistemic: np.ndarray,
    sigma2_aleatoric: np.ndarray,
    dT_dt: np.ndarray,
    tau_conformal: float,
) -> Dict[str, Dict]:
    """
    Ablation 1: Decomposed (sigma2_epi) vs combined (sigma2_epi + sigma2_alea).
    Tests whether separating sources matters.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    results = {}

    for name, sigma2 in [
        ("decomposed_epistemic_only", sigma2_epistemic),
        ("combined_epi_plus_alea",    sigma2_epistemic + sigma2_aleatoric),
    ]:
        X_feat = np.stack([
            np.log1p(E_AE),
            np.log1p(sigma2),
            dT_dt,
        ], axis=1)

        # Simple 80/20 split for ablation (not conformal — just comparison)
        n = len(y_true)
        split = int(0.8 * n)
        idx = np.random.permutation(n)
        tr_idx, va_idx = idx[:split], idx[split:]

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_feat[tr_idx])
        X_va = scaler.transform(X_feat[va_idx])

        clf = LogisticRegression(max_iter=500)
        clf.fit(X_tr, y_true[tr_idx])
        P = clf.predict_proba(X_va)[:, 1]

        results[name] = detection_metrics(y_true[va_idx], P, tau=0.5)

    return results


def ablation_conformal_vs_fixed(
    y_true: np.ndarray,
    P_risk: np.ndarray,
    tau_conformal: float,
    fixed_thresholds: List[float] = None,
) -> Dict[str, Dict]:
    """
    Ablation 2: Conformal tau vs hand-picked fixed thresholds.
    """
    if fixed_thresholds is None:
        fixed_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

    results = {}
    results["conformal"] = detection_metrics(y_true, P_risk, tau_conformal)

    for tau in fixed_thresholds:
        results[f"fixed_tau_{tau}"] = detection_metrics(y_true, P_risk, tau)

    return results


def print_results_table(results: Dict[str, Dict], title: str = "Results"):
    """Print a clean results table."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    print(f"{'Method':<30} {'F1':>6} {'Recall':>8} {'Miss%':>8} {'AUC-PR':>8}")
    print(f"{'-'*70}")
    for name, m in results.items():
        print(f"{name:<30} {m.get('f1',0):>6.3f} "
              f"{m.get('recall',0):>8.3f} "
              f"{m.get('miss_rate',0)*100:>7.1f}% "
              f"{m.get('auc_pr',0):>8.3f}")
    print(f"{'='*70}\n")


def save_results(results: Dict, path: str):
    """Save results dict as JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Eval] Results saved to {path}")
