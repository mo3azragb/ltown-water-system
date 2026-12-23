import glob
import json
import os
import sys
import threading
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulation.predict import SIM_OUT_DIR, predict_run
from simulation.sim_ltown_wntr import (
    DEFAULT_INP,
    MAP_PATH,
    MODEL_DIR,
    simulate_random_run,
)

app = FastAPI(title="L-TOWN Simulation API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_RUN_LOCK = threading.Lock()


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_csv_flexible(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", decimal=",")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",", decimal=".")
    return df


def _latest_prefix():
    """Latest run that has a finished prediction."""
    files = glob.glob(os.path.join(SIM_OUT_DIR, "*_prediction.json"))
    if not files:
        return None
    latest = max(files, key=os.path.getmtime)
    return os.path.basename(latest)[: -len("_prediction.json")]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "inp_file": os.path.exists(DEFAULT_INP),
        "map_file": os.path.exists(MAP_PATH),
        "model": os.path.exists(os.path.join(MODEL_DIR, "cnn_lstm_attention_bundle.pt")),
    }


@app.post("/sim/run")
def run_sim(
    days: int = Query(10, ge=9, le=14),
    leak_prob: float = Query(0.5, ge=0.0, le=1.0),
    include_truth: bool = Query(False),
):
    if not _RUN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A simulation run is already in progress.")
    try:
        prefix, truth = simulate_random_run(DEFAULT_INP, SIM_OUT_DIR, days, leak_prob)
        prediction = predict_run(prefix, out_dir=SIM_OUT_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        _RUN_LOCK.release()

    payload = {
        "status": "completed",
        "prefix": prefix,
        "prediction": prediction,
    }
    if include_truth:
        payload["truth"] = truth
    return payload


@app.get("/sim/readings")
def get_readings(
    kind: str = Query("Pressures", pattern="^(Pressures|Flows|Levels|Demands)$"),
    limit: int = Query(20, ge=1, le=500),
):
    prefix = _latest_prefix()
    if not prefix:
        return {"count": 0, "prefix": None, "readings": []}
    path = os.path.join(SIM_OUT_DIR, f"{prefix}_SCADA_{kind}.csv")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Missing file: {os.path.basename(path)}")
    df = _read_csv_flexible(path).tail(limit)
    return {
        "count": len(df),
        "prefix": prefix,
        "file": os.path.basename(path),
        "readings": df.to_dict(orient="records"),
    }


@app.get("/sim/map-state")
def get_map_state(include_debug: bool = Query(False)):
    prefix = _latest_prefix()
    if not prefix:
        return {
            "prefix": None,
            "is_leak": None,
            "probability": None,
            "network_status": "unknown",
            "pipe_states": {},
            "node_states": {},
            "equipment_alerts": [],
        }

    pred_path = os.path.join(SIM_OUT_DIR, f"{prefix}_prediction.json")
    if not os.path.exists(pred_path):
        raise HTTPException(status_code=404, detail=f"Missing prediction for {prefix}")

    truth_path = os.path.join(SIM_OUT_DIR, f"{prefix}_truth.json")
    truth = _load(truth_path) if os.path.exists(truth_path) else {"has_leak": False, "pipe_id": None}
    pred = _load(pred_path)

    is_leak = bool(pred.get("is_leak", False))
    pipe_id = truth.get("pipe_id")
    pipe_states = {pipe_id: "leak"} if (is_leak and pipe_id) else {}

    payload = {
        "prefix": prefix,
        "is_leak": is_leak,
        "probability": pred.get("probability"),
        "network_status": "red" if is_leak else "green",
        "pipe_states": pipe_states,
        "node_states": {},
        "equipment_alerts": [],
        "decision_source": "cnn_lstm_attention",
        "location_source": "simulation_truth",
    }
    if include_debug:
        payload["truth"] = truth
        payload["model_correct"] = is_leak == truth.get("label_leak")
    return payload


