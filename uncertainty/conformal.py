"""
Conformally calibrated risk score — Layer 6.

P_risk(t) = sigma(w · [E_AE, sigma2_epistemic, dT_dt])

Threshold tau chosen via split-conformal procedure on held-out
calibration set such that:
  P(missed detection) <= alpha   [distribution-free guarantee]

This replaces hand-tuned thresholds with a statistical guarantee.
"""

import numpy as np
from typing import Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle


class RiskScorer:
    """
    Logistic regression risk scorer combining:
      - E_AE_total : overall autoencoder reconstruction error
      - sigma2_epistemic : PINN epistemic uncertainty
      - dT_dt : temperature rate of change
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=1000, C=1.0)
        self.fitted = False

    def _build_features(
        self,
        E_AE: np.ndarray,
        sigma2_epi: np.ndarray,
        dT_dt: np.ndarray,
    ) -> np.ndarray:
        """Stack into feature matrix (N, 3)."""
        return np.stack([
            np.log1p(E_AE),          # log-transform skewed AE error
            np.log1p(sigma2_epi),    # log-transform uncertainty
            dT_dt,
        ], axis=1)

    def fit(
        self,
        E_AE: np.ndarray,
        sigma2_epi: np.ndarray,
        dT_dt: np.ndarray,
        labels: np.ndarray,
    ) -> "RiskScorer":
        X = self._build_features(E_AE, sigma2_epi, dT_dt)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, labels)
        self.fitted = True
        return self

    def predict_proba(
        self,
        E_AE: np.ndarray,
        sigma2_epi: np.ndarray,
        dT_dt: np.ndarray,
    ) -> np.ndarray:
        """Returns P_risk in [0, 1], shape (N,)."""
        assert self.fitted
        X = self._build_features(E_AE, sigma2_epi, dT_dt)
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"scaler": self.scaler, "model": self.model}, f)

    def load(self, path: str) -> "RiskScorer":
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.scaler = d["scaler"]
        self.model = d["model"]
        self.fitted = True
        return self


class ConformalCalibrator:
    """
    Split-conformal threshold calibration.

    Given a calibration set of (P_risk, label) pairs,
    finds tau such that P(missed detection) <= alpha,
    with no distributional assumptions.

    Reference: Angelopoulos & Bates (2021), "A Gentle Introduction to
    Conformal Prediction and Distribution-Free Uncertainty Quantification"
    """

    def __init__(self, alpha: float = 0.05):
        """alpha: desired missed-detection rate (e.g., 0.05 = 5%)"""
        self.alpha = alpha
        self.tau = None

    def calibrate(
        self,
        P_risk_calib: np.ndarray,
        labels_calib: np.ndarray,
    ) -> float:
        """
        Compute conformal threshold tau.

        P_risk_calib : risk scores on calibration set, shape (N,)
        labels_calib : binary labels, shape (N,)   1=TR, 0=healthy

        Returns tau such that:
          empirical missed-detection rate on calibration set <= alpha
        """
        # Only use positive examples (TR events) for conformal threshold
        # We want: P(P_risk < tau | TR event) <= alpha
        # i.e., tau is the (alpha)-quantile of P_risk on TR events
        tr_scores = P_risk_calib[labels_calib == 1]

        if len(tr_scores) == 0:
            print("[Conformal] Warning: no TR events in calibration set")
            self.tau = 0.5
            return self.tau

        # Conformal quantile: (1-alpha) quantile with finite-sample correction
        n = len(tr_scores)
        # Finite-sample correction per Venn-Abers / standard conformal
        q_level = np.ceil((n + 1) * (1.0 - self.alpha)) / n
        q_level = min(q_level, 1.0)

        # tau = score below which at most alpha fraction of TR events fall
        self.tau = float(np.quantile(tr_scores, 1.0 - q_level))
        self.tau = max(0.0, min(1.0, self.tau))

        # Report empirical coverage
        missed = (tr_scores < self.tau).mean()
        print(f"[Conformal] tau={self.tau:.4f}  "
              f"empirical miss-rate={missed:.3f}  "
              f"target alpha={self.alpha}  "
              f"n_TR_calib={len(tr_scores)}")

        return self.tau

    def predict(self, P_risk: np.ndarray) -> np.ndarray:
        """Binary decision: 1 if P_risk >= tau."""
        assert self.tau is not None, "Run calibrate() first"
        return (P_risk >= self.tau).astype(int)

    def coverage_report(
        self,
        P_risk: np.ndarray,
        labels: np.ndarray,
    ) -> dict:
        """Evaluation metrics on a test set."""
        preds = self.predict(P_risk)
        tp = ((preds == 1) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        tn = ((preds == 0) & (labels == 0)).sum()

        n_tr = labels.sum()
        miss_rate = fn / (n_tr + 1e-8)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        return {
            "tau": self.tau,
            "miss_rate": float(miss_rate),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp), "fp": int(fp),
            "fn": int(fn), "tn": int(tn),
            "coverage_guarantee": f"P(miss) <= {self.alpha}",
        }
