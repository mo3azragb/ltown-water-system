"""Runs the trained CNN-LSTM on one simulated run.
python -m simulation.predict --validate 20   -> test the model against the simulator.
"""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulation.sim_ltown_wntr import (
    DEFAULT_INP,
    DEFAULT_OUT_DIR,
    MODEL_DIR,
    simulate_random_run,
)
from train_dl_svm_enhanced import (
    ROLL_7D,
    SEQ_LEN,
    LeakCNNLSTMAttention,
    build_features,
    ewma_smooth,
    predict_dl_model,
)

SIM_OUT_DIR = DEFAULT_OUT_DIR
_BUNDLE_CACHE = {}


def _get_bundle(model_dir: str = MODEL_DIR):
    bundle_path = os.path.join(model_dir, "cnn_lstm_attention_bundle.pt")
    mtime = os.path.getmtime(bundle_path)
    cached = _BUNDLE_CACHE.get(bundle_path)
    if cached and cached[0] == mtime:
        return cached[1]
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    _BUNDLE_CACHE[bundle_path] = (mtime, bundle)
    return bundle


def _read_scada_df(path: str, pre: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", decimal=",")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",", decimal=".")

    ts_col = "Timestamp" if "Timestamp" in df.columns else df.columns[0]
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.drop(columns=[ts_col])
    df.index = pd.DatetimeIndex(ts, name="Timestamp")
    df = df[~df.index.isna()]

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )

    return df.add_prefix(pre)


def predict_run(prefix: str, out_dir: str = SIM_OUT_DIR, model_dir: str = MODEL_DIR) -> dict:
    bundle = _get_bundle(model_dir)

    X_df = build_features(
        _read_scada_df(os.path.join(out_dir, f"{prefix}_SCADA_Pressures.csv"), "P_"),
        _read_scada_df(os.path.join(out_dir, f"{prefix}_SCADA_Flows.csv"), "F_"),
        _read_scada_df(os.path.join(out_dir, f"{prefix}_SCADA_Levels.csv"), "L_"),
        _read_scada_df(os.path.join(out_dir, f"{prefix}_SCADA_Demands.csv"), "D_"),
    )

    missing = set(bundle["feature_names"]) - set(X_df.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)[:10]}")

    bundle_seq = int(bundle.get("seq_len", SEQ_LEN))
    if bundle_seq != SEQ_LEN:
        raise ValueError(f"Bundle seq_len ({bundle_seq}) != runtime SEQ_LEN ({SEQ_LEN})")

    if len(X_df) < ROLL_7D + SEQ_LEN:
        raise ValueError(f"Not enough history: got {len(X_df)} rows, need >= {ROLL_7D + SEQ_LEN}")

    X = X_df[bundle["feature_names"]].iloc[ROLL_7D:].to_numpy(np.float32)

    device = torch.device("cpu")
    probs = []
    for m in bundle["models"]:
        net = LeakCNNLSTMAttention(bundle["n_features"]).to(device)
        net.load_state_dict(m["state_dict"])
        probs.append(predict_dl_model(net, m["imputer"], m["scaler"], X, device))

    span = int(bundle.get("headline_steps", 12))
    th = float(bundle.get("decision_th", 0.5))
    sm = ewma_smooth(np.mean(probs, axis=0), span)

    result = {
        "probability": float(sm[-1]),
        "raw_probability": float(np.mean(probs, axis=0)[-1]),
        "is_leak": bool(sm[-1] >= th),
        "threshold": th,
        "span": span,
    }

    out_path = os.path.join(out_dir, f"{prefix}_prediction.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", type=int, default=20)
    ap.add_argument("--days", type=int, default=10)
    args = ap.parse_args()

    rows = []
    for i in range(args.validate):
        prefix, truth = simulate_random_run(
            DEFAULT_INP,
            SIM_OUT_DIR,
            days=args.days,
            leak_prob=float(i % 2),
            seed=1000 + i,
        )
        r = predict_run(prefix)
        rows.append((truth["label_leak"], r["is_leak"]))
        print(
            f"{i + 1:02d} | truth={truth['label_leak']} pred={r['is_leak']} "
            f"prob={r['probability']:.4f} pipe={truth['pipe_id']}"
        )

    t = pd.DataFrame(rows, columns=["truth", "model"])
    print("\n" + pd.crosstab(t["truth"], t["model"]).to_string())
    print("accuracy:", round(float((t["truth"] == t["model"]).mean()), 4))
