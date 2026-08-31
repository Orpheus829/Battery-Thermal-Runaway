"""
Smoke test — verifies the full pipeline works end to end
in under 2 minutes using a small data subset.

Usage: python smoke_test.py
"""

import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))

from bernardi_ode import BernardiODE
from models.evidential_pinn import EvidentialPINN, evidential_loss, decompose_uncertainty
from models.autoencoder import LSTMAutoencoder, train_autoencoder, compute_anomaly_scores
from models.train_pinn import train_pinn
from uncertainty.fusion import AdaptiveFusion
from uncertainty.conformal import RiskScorer, ConformalCalibrator
from evaluate import detection_metrics, ablation_conformal_vs_fixed, print_results_table
from data.preprocessor import Normalizer

CACHE_DIR = "data/processed"
N_FEATURES = 5
WINDOW = 50
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

print("=" * 55)
print("  Battery TR Pipeline — Smoke Test")
print("=" * 55)

# ── Load from cache ───────────────────────────────────────────
assert os.path.exists(os.path.join(CACHE_DIR, "ornl_X.npy")), \
    "Run preprocess.py first to build the data cache."

X_all = np.load(os.path.join(CACHE_DIR, "ornl_X.npy"))
y_all = np.load(os.path.join(CACHE_DIR, "ornl_y.npy"))
X_nasa = np.load(os.path.join(CACHE_DIR, "nasa_X.npy"))
with open(os.path.join(CACHE_DIR, "r_int.txt")) as f:
    r_int = float(f.read())

n_f = min(X_all.shape[-1], X_nasa.shape[-1], N_FEATURES)
X_all  = X_all[:, :, :n_f]
X_nasa = X_nasa[:, :, :n_f]
print(f"[Data] ORNL={X_all.shape} TR={y_all.mean():.3f} NASA={X_nasa.shape}")

# ── Subsample ─────────────────────────────────────────────────
rng = np.random.RandomState(SEED)
tr_idx = rng.choice(np.where(y_all==1)[0], min(300, (y_all==1).sum()), replace=False)
no_idx = rng.choice(np.where(y_all==0)[0], min(700, (y_all==0).sum()), replace=False)
all_idx = np.concatenate([tr_idx, no_idx])
rng.shuffle(all_idx)

n_te = int(len(all_idx)*0.15)
n_va = int(len(all_idx)*0.20)
te_idx = all_idx[:n_te]
va_idx = all_idx[n_te:n_te+n_va]
tr_idx2 = all_idx[n_te+n_va:]

X_tr, y_tr = X_all[tr_idx2], y_all[tr_idx2]
X_va, y_va = X_all[va_idx],  y_all[va_idx]
X_te, y_te = X_all[te_idx],  y_all[te_idx]

# ── Normalize ─────────────────────────────────────────────────
norm = Normalizer()
X_tr = norm.fit_transform(X_tr)
X_va = norm.transform(X_va)
X_te = norm.transform(X_te)
X_nasa_n = norm.transform(X_nasa[:500, :, :n_f])

# ── Physics ODE ───────────────────────────────────────────────
ode = BernardiODE(R_int=r_int)
print(f"[ODE] {ode.summary()}")

# ── PINN (3 epochs for speed) ─────────────────────────────────
print("\n[PINN] Training (3 epochs — smoke test only)...")
pinn = EvidentialPINN(n_features=n_f, use_cnn=True)
hist = train_pinn(pinn, X_tr, X_tr[:,-1,2], X_va, X_va[:,-1,2],
    ode=ode, epochs=3, batch_size=64, lr=0.001,
    lambda_phys=0.1, lr_patience=5, device="cpu", verbose=True)

# ── Autoencoder (3 epochs) ────────────────────────────────────
print("\n[AE] Training (3 epochs — smoke test only)...")
X_ae = np.concatenate([X_nasa_n, X_tr[y_tr==0][:300]], axis=0)
ae = LSTMAutoencoder(n_features=n_f)
ae = train_autoencoder(ae, X_ae, epochs=3, batch_size=64, verbose=True)

# ── Feature extraction ────────────────────────────────────────
def get_features(X):
    pinn.eval()
    with torch.no_grad():
        out = pinn.predict(torch.FloatTensor(X))
    E, _ = compute_anomaly_scores(ae, X)
    s2   = out["sigma2_epistemic"].numpy()
    dTdt = np.diff(X[:, :, 2], axis=1).mean(axis=1)
    return E, s2, dTdt

E_tr, s2_tr, dt_tr = get_features(X_tr)
E_va, s2_va, dt_va = get_features(X_va)
E_te, s2_te, dt_te = get_features(X_te)

# ── Risk scorer ───────────────────────────────────────────────
scorer = RiskScorer()
scorer.fit(E_tr, s2_tr, dt_tr, y_tr)

P_va = scorer.predict_proba(E_va, s2_va, dt_va)
P_te = scorer.predict_proba(E_te, s2_te, dt_te)

# ── Conformal calibration ─────────────────────────────────────
conf = ConformalCalibrator(alpha=0.05)
tau  = conf.calibrate(P_va, y_va)

# ── Results ───────────────────────────────────────────────────
report  = conf.coverage_report(P_te, y_te)
ablation = ablation_conformal_vs_fixed(y_te, P_te, tau)
print_results_table({"conformal": report} | ablation, "Smoke Test Results")

# ── Fusion module sanity check ────────────────────────────────
fusion = AdaptiveFusion()
s2_t = torch.FloatTensor(s2_te)
T_ML = torch.FloatTensor(X_te[:, -1, 2])
T_ph = T_ML + torch.randn_like(T_ML) * 0.05
T_final, alpha = fusion(s2_t, T_ML, T_ph)
print(f"[Fusion] alpha range: [{alpha.min():.3f}, {alpha.max():.3f}]  "
      f"T_final mean: {T_final.mean():.3f}")

print("\n✓ Smoke test PASSED — all modules verified end to end.")
print(f"  miss_rate={report['miss_rate']*100:.1f}%  "
      f"F1={report['f1']:.3f}  tau={tau:.4f}")
print("\nRun 'python train.py' for full training with proper epochs.")
