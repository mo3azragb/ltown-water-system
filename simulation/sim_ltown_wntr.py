import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import wntr

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ROOT_DIR = ROOT
SIM_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.environ.get("LTOWN_MODEL_DIR", os.path.join(ROOT_DIR, "model"))
MAP_PATH = os.environ.get("LTOWN_MAP_PATH", os.path.join(ROOT_DIR, "map", "ltown_map.json"))
DEFAULT_INP = os.path.join(SIM_DIR, "L-TOWN.inp")
DEFAULT_OUT_DIR = os.path.join(SIM_DIR, "sim_output")

LEAK_THRESHOLD_M3H = 50.0


def load_sensors(model_dir: str = MODEL_DIR) -> dict:
    """Exactly the sensors the model was trained on."""
    sensors_path = os.path.join(model_dir, "raw_sensor_columns.json")
    if not os.path.exists(sensors_path):
        raise FileNotFoundError(
            f"Missing {sensors_path}. Extract it from cnn_lstm_attention_bundle.pt or set LTOWN_MODEL_DIR."
        )
    with open(sensors_path, encoding="utf-8") as f:
        cols = json.load(f)
    return {k: [c[2:] for c in v] for k, v in cols.items()}


def save_csv(df: pd.DataFrame, path: str) -> None:
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%d %H:%M:%S")
    out.index.name = "Timestamp"
    out.to_csv(path, sep=";", decimal=",")


def require(names, available, what: str) -> None:
    missing = [n for n in names if n not in available]
    if missing:
        raise ValueError(f"{what} missing from network: {missing[:10]} (total {len(missing)})")


def _compute_tank_levels(results, wn, tank_names) -> pd.DataFrame:
    """Tank water level = head - elevation (matches tank sensors L_*)."""
    head_df = results.node["head"]
    data = {}
    for t in tank_names:
        if t not in head_df.columns:
            raise ValueError(f"Tank '{t}' missing from WNTR head results")
        elev = float(wn.get_node(t).elevation)
        data[t] = head_df[t].to_numpy() - elev
    return pd.DataFrame(data, index=head_df.index)


def simulate_random_run(
    inp_path: str = DEFAULT_INP,
    out_dir: str = DEFAULT_OUT_DIR,
    days: int = 10,
    leak_prob: float = 0.5,
    model_dir: str = MODEL_DIR,
    map_path: str = MAP_PATH,
    seed=None,
):
    if days < 9:
        raise ValueError("days must be >= 9: the model needs 7 days of history")
    os.makedirs(out_dir, exist_ok=True)

    seed = int(time.time_ns() % 2**31) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    step = 300

    wn = wntr.network.WaterNetworkModel(inp_path)
    s = load_sensors(model_dir)
    require(s["pressures"], wn.node_name_list, "pressure sensors")
    require(s["flows"], wn.link_name_list, "flow sensors")
    require(s["levels"], wn.tank_name_list, "tanks")
    require(s["demands"], wn.node_name_list, "AMR nodes")

    wn.options.time.duration = days * 86400
    wn.options.time.hydraulic_timestep = step
    wn.options.time.report_timestep = step

    truth = {"has_leak": bool(rng.random() < leak_prob), "pipe_id": None}
    leak_node = None

    if truth["has_leak"]:
        pipes = [p for p in wn.pipe_name_list if p not in s["flows"]]
        if os.path.exists(map_path):
            with open(map_path, encoding="utf-8") as f:
                map_pipes = set(json.load(f).get("pipes", {}).keys())
            pipes = [p for p in pipes if p in map_pipes]
            if not pipes:
                raise ValueError("No pipe IDs in the map match the network file")

        pipe = str(rng.choice(pipes))
        leak_node = "LEAK_NODE"
        wn = wntr.morph.split_pipe(wn, pipe, "LEAK_PIPE_B", leak_node)

        diameter = float(rng.uniform(0.03, 0.045))
        area = np.pi * diameter**2 / 4.0
        start = int(rng.uniform(7.5, days - 1) * 86400) // step * step
        wn.get_node(leak_node).add_leak(
            wn,
            area=area,
            start_time=start,
            end_time=days * 86400 + step,
        )
        truth.update(
            pipe_id=pipe,
            leak_node=leak_node,
            diameter_m=diameter,
            start_hour=start / 3600.0,
        )

    res = wntr.sim.WNTRSimulator(wn).run_sim()
    idx = pd.Timestamp("2026-01-01") + pd.to_timedelta(res.node["pressure"].index, unit="s")
    idx = pd.DatetimeIndex(idx, name="Timestamp")

    def frame(table, cols, factor=1.0):
        out = table[cols] * factor
        out.index = idx
        return out

    p = frame(res.node["pressure"], s["pressures"]) + rng.normal(0.0, 0.01, (len(idx), len(s["pressures"])))
    f = frame(res.link["flowrate"], s["flows"], 3600.0) * (1.0 + rng.normal(0.0, 0.005, (len(idx), len(s["flows"]))))

    lv_raw = _compute_tank_levels(res, wn, s["levels"])
    lv_raw.index = idx
    lv = lv_raw + rng.normal(0.0, 0.01, lv_raw.shape)

    d = frame(res.node["demand"], s["demands"], 3_600_000.0).clip(lower=0.0)

    if leak_node and "leak_demand" in res.node and leak_node in res.node["leak_demand"].columns:
        max_leak_m3h = float((res.node["leak_demand"][leak_node] * 3600.0).max())
        last_leak_m3h = float(res.node["leak_demand"][leak_node].iloc[-1] * 3600.0)
    else:
        max_leak_m3h = 0.0
        last_leak_m3h = 0.0

    truth["leak_flow_m3h"] = last_leak_m3h
    truth["max_leak_flow_m3h"] = max_leak_m3h
    truth["label_leak"] = bool(max_leak_m3h > LEAK_THRESHOLD_M3H)

    prefix = f"rand_{seed}"
    for name, df in [("Pressures", p), ("Flows", f), ("Levels", lv), ("Demands", d)]:
        save_csv(df, os.path.join(out_dir, f"{prefix}_SCADA_{name}.csv"))

    with open(os.path.join(out_dir, f"{prefix}_truth.json"), "w", encoding="utf-8") as fh:
        json.dump(truth, fh, indent=2)

    latest = {
        "timestamp": str(idx[-1]),
        "pipe_id": truth["pipe_id"],
    }
    for key, pre, df in [
        ("pressures", "P_", p),
        ("flows", "F_", f),
        ("levels", "L_", lv),
        ("demands", "D_", d),
    ]:
        latest[key] = {pre + k: round(float(v), 4) for k, v in df.iloc[-1].items()}

    with open(os.path.join(out_dir, "latest_reading_input.json"), "w", encoding="utf-8") as fh:
        json.dump(latest, fh, indent=2)

    return prefix, truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=DEFAULT_INP)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--leak-prob", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--full-json", action="store_true", help="Print full latest reading JSON")
    a = ap.parse_args()

    prefix, _ = simulate_random_run(a.inp, a.out_dir, a.days, a.leak_prob, seed=a.seed)
    with open(os.path.join(a.out_dir, "latest_reading_input.json"), encoding="utf-8") as fh:
        reading = json.load(fh)

    if a.full_json:
        reading.pop("demands", None)
        print(json.dumps(reading, indent=2))
    else:
        pressures = list(reading.get("pressures", {}).values())
        p_avg = round(sum(pressures) / len(pressures), 2) if pressures else None
        summary = {
            "prefix": prefix,
            "timestamp": reading.get("timestamp"),
            "pipe_id": reading.get("pipe_id"),
            "levels": reading.get("levels", {}),
            "flows": reading.get("flows", {}),
            "pressures_count": len(pressures),
            "pressures_avg": p_avg,
        }
        print(json.dumps(summary, indent=2))

