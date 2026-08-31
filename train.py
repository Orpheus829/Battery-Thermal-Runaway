"""
Main entry point — run the full pipeline end to end.

Usage:
  python train.py                     # uses configs/config.yaml
  python train.py --no-cnn            # ablation: LSTM-only
  python train.py --lambda-phys 0.0  # ablation: no physics loss
"""

import os
import sys
import argparse
import numpy as np
import torch
import yaml
import json

# Make src importable
sys.path.insert(0, os.path.dirname(__file__))

from data.preprocessor import Normalizer
from bernardi_ode import BernardiODE
from models.evidential_pinn import EvidentialPINN
from models.train_pinn import train_pinn
from models.autoencoder import LSTMAutoencoder, train_autoencoder, compute_anomaly_scores
from uncertainty.fusion import AdaptiveFusion
from uncertainty.conformal import RiskScorer, ConformalCalibrator
from evaluate import (detection_metrics, ablation_conformal_vs_fixed,
                                      ablation_uncertainty_decomposition,
                                      print_results_table, save_results)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--no-cnn", action="store_true",
                        help="Ablation: disable CNN, LSTM-only")
    parser.add_argument("--lambda-phys", type=float, default=None,
                        help="Override physics loss weight")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Resolve base path
    base = os.path.dirname(__file__)
    ornl_dir = os.path.join(base, cfg["data"]["ornl_dir"])
    nasa_dir  = os.path.join(base, cfg["data"]["nasa_dir"])
    nrel_path = os.path.join(base, cfg["data"]["nrel_path"])
    results_dir = os.path.join(base, cfg["results_dir"])
    os.makedirs(results_dir, exist_ok=True)

    lambda_phys = args.lambda_phys if args.lambda_phys is not None \
                  else cfg["model"]["lambda_physics"]
    use_cnn = not args.no_cnn

    print(f"\n{'='*60}")
    print(f"  Battery Thermal Runaway Prediction Pipeline")
    print(f"  CNN={'OFF (ablation)' if not use_cnn else 'ON'}  "
          f"lambda_phys={lambda_phys}  device={args.device}")
    print(f"{'='*60}\n")

    # ── Step 1: Load data ─────────────────────────────────────────
    print(">> Step 1: Loading datasets (from cache)")
    cache_dir = os.path.join(base, cfg["data"]["processed_dir"])

    # Load numpy cache (built by preprocess.py)
    ornl_X_all = np.load(os.path.join(cache_dir, "ornl_X.npy"))
    ornl_y_all = np.load(os.path.join(cache_dir, "ornl_y.npy"))
    with open(os.path.join(cache_dir, "ornl_paths.txt")) as f:
        ornl_paths_all = f.read().splitlines()
    nasa_X_all = np.load(os.path.join(cache_dir, "nasa_X.npy"))
    with open(os.path.join(cache_dir, "r_int.txt")) as f:
        r_int = float(f.read().strip())

    print(f"  ORNL: {ornl_X_all.shape}  TR={ornl_y_all.mean():.3f}")
    print(f"  NASA: {nasa_X_all.shape}  R_int={r_int:.4f} Ω")

    # ── Step 2: Physics baseline setup ───────────────────────────
    print("\n>> Step 2: Setting up Bernardi ODE")
    ode = BernardiODE(
        mCp=cfg["physics"]["mCp"],
        h_conv=cfg["physics"]["h_conv"],
        A_surf=cfg["physics"]["A_surf"],
        R_int=r_int,
        T_ambient=cfg["physics"]["T_ambient"],
    )
    print(f"   {ode.summary()}")

    # ── Step 3: ORNL split (already windowed from cache) ─────────
    print("\n>> Step 3: Splitting ORNL data")
    rng = np.random.RandomState(cfg["data"]["random_seed"])

    # Stratified shuffle split on flat windows
    tr_idx = np.where(ornl_y_all == 1)[0]
    no_idx = np.where(ornl_y_all == 0)[0]
    rng.shuffle(tr_idx); rng.shuffle(no_idx)

    n_test = int(len(tr_idx) * 0.1)
    n_val  = int(len(tr_idx) * cfg["data"]["val_split"])

    te_idx = np.concatenate([tr_idx[:n_test], no_idx[:n_test]])
    va_idx = np.concatenate([tr_idx[n_test:n_test+n_val],
                             no_idx[n_test:n_test+n_val]])
    tr_idx_f = np.concatenate([tr_idx[n_test+n_val:],
                                no_idx[n_test+n_val:]])

    ornl_X_tr, ornl_y_tr = ornl_X_all[tr_idx_f], ornl_y_all[tr_idx_f]
    ornl_X_va, ornl_y_va = ornl_X_all[va_idx],   ornl_y_all[va_idx]
    ornl_X_te, ornl_y_te = ornl_X_all[te_idx],   ornl_y_all[te_idx]

    # Subsample training data for CPU
    max_samples = cfg["data"].get("max_train_samples")
    if max_samples is not None and len(ornl_X_tr) > max_samples:
        idx = rng.choice(len(ornl_X_tr), max_samples, replace=False)
        ornl_X_tr = ornl_X_tr[idx]
        ornl_y_tr = ornl_y_tr[idx]

    nasa_X = nasa_X_all

    print(f"  Train={ornl_X_tr.shape} TR={ornl_y_tr.mean():.3f}")
    print(f"  Val  ={ornl_X_va.shape} TR={ornl_y_va.mean():.3f}")
    print(f"  Test ={ornl_X_te.shape} TR={ornl_y_te.mean():.3f}")

    # ── Step 4: Normalize ─────────────────────────────────────────
    print("\n>> Step 4: Normalizing")
    n_features = min(ornl_X_tr.shape[-1], nasa_X.shape[-1])
    ornl_X_tr = ornl_X_tr[:, :, :n_features]
    ornl_X_va = ornl_X_va[:, :, :n_features]
    ornl_X_te = ornl_X_te[:, :, :n_features]
    nasa_X    = nasa_X[:, :, :n_features]

    normalizer = Normalizer()
    ornl_X_tr = normalizer.fit_transform(ornl_X_tr)
    ornl_X_va = normalizer.transform(ornl_X_va)
    ornl_X_te = normalizer.transform(ornl_X_te)
    nasa_X    = normalizer.transform(nasa_X)
    normalizer.save(os.path.join(results_dir, "normalizer.pkl"))

    # Targets: TC1 at last timestep (index 2 = temperature column)
    y_tr = ornl_X_tr[:, -1, 2]
    y_va = ornl_X_va[:, -1, 2]

    # Combined train set for PINN: ORNL + some NASA
    n_nasa_sample = min(len(ornl_X_tr) * 2, len(nasa_X))
    idx_nasa = np.random.choice(len(nasa_X), n_nasa_sample, replace=False)
    X_train_full = np.concatenate([ornl_X_tr, nasa_X[idx_nasa]], axis=0)
    y_train_full = np.concatenate([y_tr,
        nasa_X[idx_nasa, -1, 2]], axis=0)

    # ── Step 5: Train Evidential PINN ────────────────────────────
    print(f"\n>> Step 5: Training Evidential PINN "
          f"({'CNN+LSTM' if use_cnn else 'LSTM-only'})")
    pinn = EvidentialPINN(
        n_features=n_features,
        cnn_filters=cfg["model"]["cnn_filters"],
        cnn_kernel=cfg["model"]["cnn_kernel"],
        lstm_hidden=cfg["model"]["lstm_hidden"],
        lstm_layers=cfg["model"]["lstm_layers"],
        dropout=cfg["model"]["dropout"],
        evidential_hidden=cfg["model"]["evidential_hidden"],
        use_cnn=use_cnn,
    )

    pinn_save = os.path.join(results_dir, "pinn_best.pt")
    history = train_pinn(
        pinn, X_train_full, y_train_full, ornl_X_va, y_va,
        ode=ode,
        epochs=cfg["training"]["epochs"],
        batch_size=cfg["training"]["batch_size"],
        lr=cfg["training"]["lr"],
        lambda_phys=lambda_phys,
        lr_patience=cfg["training"]["lr_patience"],
        grad_clip=cfg["training"]["grad_clip"],
        device=args.device,
        save_path=pinn_save,
    )

    # ── Step 6: Train Autoencoder on healthy data ─────────────────
    print("\n>> Step 6: Training LSTM Autoencoder (healthy data only)")
    ae = LSTMAutoencoder(
        n_features=n_features,
        lstm_hidden=cfg["autoencoder"]["lstm_hidden"],
        lstm_layers=cfg["autoencoder"]["lstm_layers"],
        latent_dim=cfg["autoencoder"]["latent_dim"],
    )

    # Use NASA healthy + ORNL sub-threshold (no TR) windows
    norm_windows = ornl_X_tr[ornl_y_tr == 0]
    X_ae_train = np.concatenate([nasa_X, norm_windows], axis=0)

    # Subsample AE training data for CPU
    max_ae_samples = cfg["data"].get("max_ae_samples")
    if max_ae_samples is not None and len(X_ae_train) > max_ae_samples:
        idx = np.random.choice(
            len(X_ae_train),
            max_ae_samples,
            replace=False
        )
        X_ae_train = X_ae_train[idx]

    print(f"   AE training set: {X_ae_train.shape}")

    ae = train_autoencoder(ae, X_ae_train,
        epochs=cfg["autoencoder"]["epochs"],
        batch_size=cfg["autoencoder"]["batch_size"],
        lr=cfg["autoencoder"]["lr"],
        device=args.device)
    torch.save(ae.state_dict(), os.path.join(results_dir, "ae_best.pt"))

    # ── Step 7: Extract features for risk scoring ─────────────────
    print("\n>> Step 7: Extracting features for risk scorer")

    def extract_features(X, labels, model_pinn, model_ae, device):
        model_pinn.eval()
        X_t = torch.FloatTensor(X).to(device)
        with torch.no_grad():
            out = model_pinn.predict(X_t)
            sigma2_epi  = out["sigma2_epistemic"].cpu().numpy()
            sigma2_alea = out["sigma2_aleatoric"].cpu().numpy()

        E_total, E_per_ch = compute_anomaly_scores(model_ae, X, device=device)
        dT_dt = np.diff(X[:, :, 2], axis=1).mean(axis=1)  # mean dT/dt per window

        return E_total, sigma2_epi, sigma2_alea, dT_dt

    # Training features (for risk scorer fitting)
    E_tr, s2_epi_tr, s2_alea_tr, dTdt_tr = extract_features(
        ornl_X_tr, ornl_y_tr, pinn, ae, args.device)

    # Validation features (for conformal calibration)
    E_va, s2_epi_va, s2_alea_va, dTdt_va = extract_features(
        ornl_X_va, ornl_y_va, pinn, ae, args.device)

    # Test features (held-out, final eval only)
    E_te, s2_epi_te, s2_alea_te, dTdt_te = extract_features(
        ornl_X_te, ornl_y_te, pinn, ae, args.device)

    # ── Step 8: Train risk scorer ─────────────────────────────────
    print("\n>> Step 8: Training risk scorer")
    scorer = RiskScorer()
    scorer.fit(E_tr, s2_epi_tr, dTdt_tr, ornl_y_tr)
    scorer.save(os.path.join(results_dir, "risk_scorer.pkl"))

    # Risk scores on val (calibration) and test sets
    P_risk_va = scorer.predict_proba(E_va, s2_epi_va, dTdt_va)
    P_risk_te = scorer.predict_proba(E_te, s2_epi_te, dTdt_te)

    # ── Step 9: Conformal calibration ────────────────────────────
    print("\n>> Step 9: Conformal calibration")
    conformal = ConformalCalibrator(alpha=cfg["conformal"]["alpha"])
    tau = conformal.calibrate(P_risk_va, ornl_y_va)

    # ── Step 10: Evaluate on held-out test set ───────────────────
    print("\n>> Step 10: Evaluation on held-out test set")

    test_metrics = conformal.coverage_report(P_risk_te, ornl_y_te)

    test_metrics["auc_pr"] = detection_metrics(
    ornl_y_te, P_risk_te, tau)["auc_pr"]

    print_results_table({"conformal_threshold": test_metrics},
                        title="Test Set — Conformal Threshold")

    # ── Ablation 1: Decomposed vs combined uncertainty ────────────
    print(">> Ablation 1: Decomposed vs combined uncertainty")
    abl1 = ablation_uncertainty_decomposition(
        ornl_y_va, E_va, s2_epi_va, s2_alea_va, dTdt_va, tau)
    print_results_table(abl1, "Ablation 1: Uncertainty Decomposition")

    # ── Ablation 2: Conformal vs fixed threshold ──────────────────
    print(">> Ablation 2: Conformal vs fixed threshold")
    abl2 = ablation_conformal_vs_fixed(ornl_y_te, P_risk_te, tau)
    print_results_table(abl2, "Ablation 2: Conformal vs Fixed Threshold")

    # ── Save everything ───────────────────────────────────────────
    all_results = {
        "config": {
            "use_cnn": use_cnn,
            "lambda_phys": lambda_phys,
            "n_features": n_features,
        },
        "test_metrics": test_metrics,
        "tau_conformal": tau,
        "ablation_uncertainty": abl1,
        "ablation_threshold": abl2,
        "training_history": history,
    }
    save_results(all_results, os.path.join(results_dir, "results.json"))

    print("\n✓ Pipeline complete.")
    print(f"  Miss rate : {test_metrics['miss_rate']*100:.1f}%  "
          f"(target ≤ {cfg['conformal']['alpha']*100:.0f}%)")
    print(f"  F1        : {test_metrics['f1']:.3f}")
    print(f"  AUC-PR    : {test_metrics.get('auc_pr', 0.0):.3f}")
    print(f"  tau       : {tau:.4f}  [conformal, distribution-free guarantee]")


if __name__ == "__main__":
    main()
