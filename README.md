# Battery Thermal Runaway Prediction

Physics-informed neural network with uncertainty quantification for battery thermal runaway prediction. Trained on real public datasets — no simulation required.

## What this does

Predicts thermal runaway risk from battery sensor streams (V, I, T, SOC) with:
- **Evidential PINN** (CNN-LSTM + Normal-Inverse-Gamma head) — calibrated epistemic uncertainty without Monte Carlo sampling
- **Bernardi ODE** physics baseline — runs live at inference, no simulator dependency
- **Adaptive fusion** — automatically trusts physics more when the neural net is uncertain
- **LSTM autoencoder** — per-channel anomaly detection trained on healthy data only
- **Conformal risk score** — distribution-free missed-detection guarantee (P(miss) ≤ 5%)

## Datasets

| Dataset | Role | Source |
|---|---|---|
| ORNL Mendeley 2024 | TR trajectory labels (44 TR events) | data.mendeley.com |
| NASA PCoE | Healthy-operation manifold | data.gov / Kaggle |
| NREL Failure Databank | T_crit calibration anchor | NREL open |

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Step 1 — one-time preprocessing (converts xlsx → numpy cache, ~3 min)
python preprocess.py

# Step 2 — train full pipeline (~15-20 min CPU, faster with GPU)
python train.py

# Step 3 — run ablations
python train.py --no-cnn            # LSTM-only (no CNN)
python train.py --lambda-phys 0.0  # no physics loss
```

Results are saved to `results/results.json`.

## Repo structure

```
battery_tr/
├── configs/config.yaml        # all hyperparameters
├── preprocess.py              # one-time xlsx → numpy cache
├── train.py                   # main entry point
├── requirements.txt
├── data/
│   ├── raw/ornl/              # ORNL xlsx files (210 cells)
│   ├── raw/nasa/              # NASA PCoE CSVs
│   ├── raw/nrel/              # NREL failure databank xlsx
│   └── processed/             # numpy cache (built by preprocess.py)
└── src/
    ├── data/
    │   ├── ornl_loader.py     # ORNL + SNL column-convention handling
    │   ├── nasa_loader.py     # healthy discharge cycles, R_int fitting
    │   └── preprocessor.py   # normalization, stratified split
    ├── physics/
    │   └── bernardi_ode.py    # lumped thermal ODE, physics residual
    ├── models/
    │   ├── evidential_pinn.py # CNN-LSTM + NIG evidential head + physics loss
    │   ├── autoencoder.py     # LSTM AE, per-channel reconstruction error
    │   └── train_pinn.py      # training loop, early stopping, checkpointing
    ├── uncertainty/
    │   ├── fusion.py          # learned alpha(sigma²_epistemic)
    │   └── conformal.py       # split-conformal calibration + coverage report
    └── evaluation/
        └── evaluate.py        # ablations + results table
```

## Key results (fill in after training)

| Method | F1 | Miss rate | AUC-PR |
|---|---|---|---|
| Conformal threshold (ours) | — | — | — |
| Fixed threshold τ=0.5 | — | — | — |
| LSTM-only (no CNN) | — | — | — |
| No physics loss (λ=0) | — | — | — |

## Ablations

Three non-negotiable ablations baked into the eval pipeline:

1. **Decomposed vs combined uncertainty** — does separating σ²_epistemic from σ²_aleatoric improve detection?
2. **Conformal vs fixed threshold** — does the statistical guarantee hold vs hand-tuned τ?
3. **CNN+LSTM vs LSTM-only** — does the CNN block earn its parameters?

## CV one-liner

> *Physics-informed neural network with uncertainty quantification for battery thermal runaway prediction, trained on real public datasets (ORNL + NASA PCoE). Evidential regression head provides calibrated epistemic uncertainty; conformal calibration gives distribution-free missed-detection guarantee. Automatic fallback to physics baseline when model uncertainty is high.*
