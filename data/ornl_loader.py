"""
ORNL Mechanically Induced Thermal Runaway dataset loader.
210 xlsx files — each is one cell indentation test.
Columns: Time (sec), Penetrator Force (N), Cell Voltage (V),
         Displacement (mm), TC1–TC4 (°C)
TR label: TC1 > threshold (default 100°C)
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from typing import Tuple, List, Dict


# ── Column aliases ────────────────────────────────────────────────────────────
ORNL_COLS = {
    "time":    "Time (sec)",
    "force":   "Penetrator Force (N)",
    "voltage": "Cell Voltage (V)",
    "disp":    "Displacement (mm)",
    "tc1":     "TC1 (°C)",
    "tc2":     "TC2 (°C)",
    "tc3":     "TC3 (°C)",
    "tc4":     "TC4 (°C)",
}

# SNL (Sandia) files embedded in the ORNL dataset use different naming
SNL_COLS = {
    "time":    "Test Time [s]",
    "force":   "Penetrator Force [mm]",
    "voltage": "vCell [V]",
    "disp":    "Displacement [mm]",
    "tc1":     "TC1 near positive terminal [C]",
    "tc2":     "TC2 near negative terminal [C]",
    "tc3":     "TC3 bottom - bottom [C]",
    "tc4":     "TC4 bottom - top [C]",
}


def load_single_ornl(path: str) -> pd.DataFrame:
    """Load one ORNL xlsx file and return a cleaned DataFrame.
    Auto-detects column naming convention (original ORNL vs SNL format).
    """
    df = pd.read_excel(path)

    # Detect which naming convention this file uses
    if "TC1 (°C)" in df.columns:
        col_map = ORNL_COLS
    elif "TC1 near positive terminal [C]" in df.columns:
        col_map = SNL_COLS
    else:
        # Try best-effort matching
        col_map = ORNL_COLS

    rename = {v: k for k, v in col_map.items() if v in df.columns}
    df = df.rename(columns=rename)

    # Drop rows with all-NaN after renaming
    key_cols = [c for c in ["time", "voltage", "tc1"] if c in df.columns]
    df = df.dropna(subset=key_cols).reset_index(drop=True)

    return df


def engineer_features(df: pd.DataFrame, window: int = 11) -> pd.DataFrame:
    """Add dT/dt and I²R proxy features."""
    df = df.copy()

    # dT/dt via Savitzky-Golay (robust to noise)
    if "tc1" in df.columns and len(df) > window:
        dt = df["time"].diff().median()          # median timestep (s)
        smooth_T = savgol_filter(df["tc1"].values, window_length=window,
                                 polyorder=2, deriv=1, delta=dt)
        df["dT_dt"] = smooth_T
    else:
        df["dT_dt"] = 0.0

    # I²R proxy: use dV/dt as a current proxy (no current sensor in ORNL)
    # dV/dt captures internal resistance effects under mechanical stress
    if "voltage" in df.columns and len(df) > window:
        dt = df["time"].diff().median()
        dV_dt = savgol_filter(df["voltage"].values, window_length=window,
                              polyorder=2, deriv=1, delta=dt)
        df["i2r"] = np.abs(dV_dt)               # |dV/dt| as proxy
    else:
        df["i2r"] = 0.0

    return df


def label_tr(df: pd.DataFrame, threshold: float = 100.0) -> np.ndarray:
    """Binary label: 1 if TC1 exceeds threshold at any point in window."""
    return (df["tc1"].values > threshold).astype(np.float32)


def load_all_ornl(
    ornl_dir: str,
    tr_threshold: float = 100.0,
    window_size: int = 50,
    step_size: int = 10,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str]]:
    """
    Load all ORNL files. Returns:
      - sequences: list of (T, 5) arrays [voltage, i2r, tc1, dT_dt, force_norm]
      - labels:    list of (T,) binary arrays
      - paths:     list of file paths (for stratified splitting)
    """
    files = sorted(glob.glob(os.path.join(ornl_dir, "*.xlsx")))
    sequences, labels, paths = [], [], []

    feat_cols = ["voltage", "i2r", "tc1", "dT_dt", "force"]

    for path in files:
        try:
            df = load_single_ornl(path)
            if len(df) < window_size:
                continue
            df = engineer_features(df)

            # Normalize force to [0,1] per-file
            if "force" in df.columns:
                fmax = df["force"].abs().max()
                df["force"] = df["force"] / (fmax + 1e-8)
            else:
                df["force"] = 0.0

            # Select available features
            avail = [c for c in feat_cols if c in df.columns]
            arr = df[avail].values.astype(np.float32)
            lbl = label_tr(df, tr_threshold)

            sequences.append(arr)
            labels.append(lbl)
            paths.append(path)

        except Exception as e:
            print(f"  [ORNL] skipped {os.path.basename(path)}: {e}")

    print(f"[ORNL] Loaded {len(sequences)} files")
    tr_count = sum(1 for l in labels if l.max() > 0)
    print(f"[ORNL] TR events (TC1 > {tr_threshold}°C): {tr_count} / {len(sequences)}")
    return sequences, labels, paths


def sliding_windows(
    sequences: List[np.ndarray],
    labels: List[np.ndarray],
    window_size: int = 50,
    step_size: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert variable-length sequences to fixed-size windows.
    Window label = 1 if ANY timestep in window is TR.
    Returns X: (N, window_size, features), y: (N,)
    """
    X_list, y_list = [], []

    for seq, lbl in zip(sequences, labels):
        T = len(seq)
        for start in range(0, T - window_size + 1, step_size):
            end = start + window_size
            X_list.append(seq[start:end])
            y_list.append(1.0 if lbl[start:end].max() > 0 else 0.0)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.float32)
    print(f"[ORNL windows] X={X.shape}  y={y.shape}  "
          f"TR windows={int(y.sum())} ({100*y.mean():.1f}%)")
    return X, y
