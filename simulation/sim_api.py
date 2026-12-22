import glob
import os
import subprocess
import sys
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SIM_SCRIPT = os.path.join(BASE_DIR, "sim_ltown_wntr.py")
SIM_OUT_DIR = os.path.join(BASE_DIR, "sim_output")

app = FastAPI(title="L-TOWN Simulation API")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "sim_script": os.path.exists(SIM_SCRIPT),
        "inp_file": os.path.exists(os.path.join(BASE_DIR, "L-TOWN.inp")),
    }


@app.post("/sim/run")
def run_sim():
    proc = subprocess.run([sys.executable, SIM_SCRIPT], cwd=BASE_DIR, capture_output=True, text=True)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=proc.stderr[-500:])
    return {"status": "completed", "output": proc.stdout[-500:]}


@app.get("/sim/readings")
def get_readings(limit: int = Query(default=20, ge=1, le=500)):
    csv_files = sorted(glob.glob(os.path.join(SIM_OUT_DIR, "*.csv")), key=os.path.getmtime, reverse=True)
    if not csv_files:
        return {"count": 0, "readings": []}
    df = pd.read_csv(csv_files[0]).tail(limit)
    return {"count": len(df), "file": os.path.basename(csv_files[0]), "readings": df.to_dict(orient="records")}
