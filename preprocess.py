"""
One-time preprocessing script: converts all ORNL xlsx files to a
numpy cache for fast subsequent loading. Run this once before train.py.

Usage: python preprocess.py
"""

import os, sys, glob, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from data.ornl_loader import load_single_ornl, engineer_features, label_tr
from data.nasa_loader import load_discharge_cycles, build_healthy_windows, fit_r_int

CACHE_DIR = "data/processed"
os.makedirs(CACHE_DIR, exist_ok=True)

def preprocess_ornl(ornl_dir: str, window_size: int = 50,
                    step_size: int = 10, tr_threshold: float = 100.0):
    cache_X = os.path.join(CACHE_DIR, "ornl_X.npy")
    cache_y = os.path.join(CACHE_DIR, "ornl_y.npy")
    cache_p = os.path.join(CACHE_DIR, "ornl_paths.txt")

    if os.path.exists(cache_X):
        print("[Cache] ORNL cache found, skipping")
        return

    files = sorted(glob.glob(os.path.join(ornl_dir, "*.xlsx")))
    feat_cols = ["voltage", "i2r", "tc1", "dT_dt", "force"]

    all_X, all_y, all_paths = [], [], []
    t0 = time.time()

    for i, path in enumerate(files):
        try:
            df = load_single_ornl(path)
            if len(df) < window_size:
                continue
            df = engineer_features(df, window=11)

            if "force" in df.columns:
                fmax = df["force"].abs().max()
                df["force"] = df["force"] / (fmax + 1e-8)
            else:
                df["force"] = 0.0

            avail = [c for c in feat_cols if c in df.columns]
            arr = df[avail].values.astype(np.float32)
            lbl = label_tr(df, tr_threshold)

            T = len(arr)
            for start in range(0, T - window_size + 1, step_size):
                end = start + window_size
                all_X.append(arr[start:end])
                all_y.append(1.0 if lbl[start:end].max() > 0 else 0.0)
                all_paths.append(os.path.basename(path))

            if (i + 1) % 20 == 0:
                elapsed = time.time() - t0
                print(f"  {i+1}/{len(files)} files  "
                      f"({elapsed:.0f}s)  windows so far: {len(all_X)}")

        except Exception as e:
            print(f"  skip {os.path.basename(path)}: {e}")

    X = np.stack(all_X).astype(np.float32)
    y = np.array(all_y, dtype=np.float32)

    np.save(cache_X, X)
    np.save(cache_y, y)
    with open(cache_p, "w") as f:
        f.write("\n".join(all_paths))

    print(f"[Cache] ORNL saved: X={X.shape}  TR={y.mean():.3f}")
    print(f"        time: {time.time()-t0:.1f}s")


def preprocess_nasa(nasa_dir: str, window_size: int = 50,
                    step_size: int = 10):
    cache_X = os.path.join(CACHE_DIR, "nasa_X.npy")
    cache_r = os.path.join(CACHE_DIR, "r_int.txt")

    if os.path.exists(cache_X):
        print("[Cache] NASA cache found, skipping")
        return

    t0 = time.time()
    cycles = load_discharge_cycles(nasa_dir, max_cycles=None)
    r_int  = fit_r_int(cycles)
    X      = build_healthy_windows(cycles, window_size, step_size)

    np.save(cache_X, X)
    with open(cache_r, "w") as f:
        f.write(str(r_int))

    print(f"[Cache] NASA saved: X={X.shape}  r_int={r_int:.4f}")
    print(f"        time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    import yaml
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    print("=== Preprocessing datasets (one-time) ===")
    preprocess_ornl(cfg["data"]["ornl_dir"],
                    cfg["data"]["window_size"],
                    cfg["data"]["step_size"],
                    cfg["data"]["tr_threshold_c"])
    preprocess_nasa(cfg["data"]["nasa_dir"],
                    cfg["data"]["window_size"],
                    cfg["data"]["step_size"])
    print("\nDone. Run train.py next.")
