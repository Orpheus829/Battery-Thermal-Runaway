"""
NASA PCoE Battery Dataset loader — healthy-operation data only.
Used exclusively for: (1) autoencoder healthy-manifold training,
                      (2) Bernardi ODE R_int fitting.
Columns: Voltage_measured, Current_measured, Temperature_measured,
         Current_load, Voltage_load, Time
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from typing import Tuple, List


NASA_COLS = {
    "voltage":     "Voltage_measured",
    "current":     "Current_measured",
    "temperature": "Temperature_measured",
    "time":        "Time",
}


def load_discharge_cycles(
    nasa_dir: str,
    max_cycles: int = None,
) -> List[pd.DataFrame]:
    """
    Load NASA PCoE discharge cycles from metadata + per-cycle CSVs.
    Returns list of DataFrames, one per discharge cycle.
    """
    meta_path = os.path.join(nasa_dir, "metadata.csv")
    meta = pd.read_csv(meta_path)
    discharge = meta[meta["type"] == "discharge"].copy()

    if max_cycles:
        discharge = discharge.head(max_cycles)

    data_dir = os.path.join(nasa_dir, "data")
    cycles = []

    for _, row in discharge.iterrows():
        fpath = os.path.join(data_dir, row["filename"])
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_csv(fpath)
            df = df.rename(columns={v: k for k, v in NASA_COLS.items()
                                    if v in df.columns})
            df = df.dropna(subset=["voltage", "temperature"]).reset_index(drop=True)
            if len(df) < 20:
                continue
            # Tag metadata
            df["battery_id"] = row.get("battery_id", "unknown")
            df["ambient_temp"] = row.get("ambient_temperature", 25)
            cycles.append(df)
        except Exception as e:
            continue

    print(f"[NASA] Loaded {len(cycles)} discharge cycles from {nasa_dir}")
    return cycles


def engineer_features_nasa(df: pd.DataFrame, window: int = 11) -> pd.DataFrame:
    """Add dT/dt and I²R features to a NASA discharge cycle."""
    df = df.copy()

    dt = df["time"].diff().median() if "time" in df.columns else 1.0

    if len(df) > window:
        smooth_T = savgol_filter(df["temperature"].values, window_length=window,
                                 polyorder=2, deriv=1, delta=dt)
        df["dT_dt"] = smooth_T
    else:
        df["dT_dt"] = 0.0

    # I²R: use measured current and estimate R_int ~ 0.05 Ω (refined later)
    if "current" in df.columns:
        df["i2r"] = df["current"].abs() ** 2 * 0.05
    else:
        df["i2r"] = 0.0

    return df


def fit_r_int(cycles: List[pd.DataFrame]) -> float:
    """
    Estimate R_int from NASA discharge curves via pulse-response method.
    Uses voltage drop at cycle start as proxy: R_int ≈ ΔV / ΔI
    Returns mean R_int in Ohms.
    """
    r_ints = []
    for df in cycles:
        if "voltage" not in df.columns or "current" not in df.columns:
            continue
        if len(df) < 5:
            continue
        # Voltage at rest (start) vs under load (first 5 steps)
        V_rest = df["voltage"].iloc[0]
        V_load = df["voltage"].iloc[1:5].mean()
        I_load = df["current"].iloc[1:5].abs().mean()
        if I_load > 0.01:
            r_ints.append((V_rest - V_load) / I_load)

    r_int = float(np.median(r_ints)) if r_ints else 0.05
    print(f"[NASA] Fitted R_int = {r_int:.4f} Ω (from {len(r_ints)} cycles)")
    return max(r_int, 0.001)   # floor at 1 mΩ


def build_healthy_windows(
    cycles: List[pd.DataFrame],
    window_size: int = 50,
    step_size: int = 10,
    feature_cols: List[str] = None,
) -> np.ndarray:
    """
    Sliding windows over all discharge cycles.
    Returns X: (N, window_size, n_features) — all healthy (label=0).
    """
    if feature_cols is None:
        feature_cols = ["voltage", "current", "temperature", "dT_dt", "i2r"]

    windows = []
    for df in cycles:
        df = engineer_features_nasa(df)
        avail = [c for c in feature_cols if c in df.columns]
        arr = df[avail].values.astype(np.float32)
        T = len(arr)
        for start in range(0, T - window_size + 1, step_size):
            windows.append(arr[start:start + window_size])

    X = np.stack(windows, axis=0)
    print(f"[NASA healthy windows] X={X.shape}")
    return X
