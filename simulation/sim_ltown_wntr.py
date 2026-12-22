import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import wntr


def parse_sensors_from_inp(inp_path: str):
    press_sensors, flow_sensors, tank_sensors, amr_nodes = [], [], [], []
    section = None

    with open(inp_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line.upper()
                continue

            parts = line.split(";", 1)
            tokens = parts[0].split()
            if not tokens:
                continue
            obj_id = tokens[0]
            comment = parts[1].upper() if len(parts) > 1 else ""

            if section == "[JUNCTIONS]":
                if "PRESSURE SENSOR" in comment:
                    press_sensors.append(obj_id)
                if "AMR" in comment:
                    amr_nodes.append(obj_id)
            elif section in ("[PIPES]", "[PUMPS]", "[VALVES]"):
                if "FLOW SENSOR" in comment:
                    flow_sensors.append(obj_id)
            elif section == "[TANKS]":
                tank_sensors.append(obj_id)

    return {
        "pressures": press_sensors,
        "flows": flow_sensors,
        "levels": tank_sensors,
        "amr": amr_nodes,
    }


def save_battledim_csv(df: pd.DataFrame, path: str, sep=";", decimal=","):
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%d %H:%M:%S")
    out.index.name = "Timestamp"
    out.to_csv(path, sep=sep, decimal=decimal)


def simulate_random_run(
    inp_path: str = "L-TOWN.inp",
    out_dir: str = "sim_output",
    days: int = 3,
    timestep_sec: int = 300,
    leak_prob: float = 0.9,
):
    os.makedirs(out_dir, exist_ok=True)

    seed = int(time.time_ns() % 2**31)
    rng = np.random.default_rng(seed)

    wn = wntr.network.WaterNetworkModel(inp_path)
    sensors = parse_sensors_from_inp(inp_path)

    wn.options.time.duration = int(days * 24 * 3600)
    wn.options.time.hydraulic_timestep = timestep_sec
    wn.options.time.report_timestep = timestep_sec

    has_leak = bool(rng.random() < leak_prob)
    if has_leak:
        candidates = [c for c in sensors["pressures"] if c in wn.node_name_list]
        if not candidates:
            candidates = list(wn.node_name_list)
        leak_node = str(rng.choice(candidates))
        leak_area_m2 = float(rng.uniform(0.001, 0.006))

        max_hours = days * 24.0
        leak_start_hour = float(rng.uniform(6.0, max(12.0, max_hours * 0.5)))
        leak_end_hour = float(min(max_hours, leak_start_hour + rng.uniform(12.0, 36.0)))

        wn.get_node(leak_node).add_leak(
            wn,
            area=leak_area_m2,
            start_time=int(leak_start_hour * 3600),
            end_time=int(leak_end_hour * 3600),
        )

    sim = wntr.sim.EpanetSimulator(wn)
    results = sim.run_sim()

    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    sec_index = results.node["pressure"].index.to_numpy()
    dt_idx = pd.DatetimeIndex(
        [start_ts + pd.Timedelta(seconds=int(s)) for s in sec_index],
        name="Timestamp",
    )

    noise_std_p = float(rng.uniform(0.08, 0.25))
    noise_rel_f = float(rng.uniform(0.01, 0.04))
    noise_std_l = float(rng.uniform(0.01, 0.05))

    p_all = results.node["pressure"].copy()
    p_all.index = dt_idx
    p_cols = [c for c in sensors["pressures"] if c in p_all.columns] or p_all.columns[:33].tolist()
    pressures = p_all[p_cols].copy() + rng.normal(0.0, noise_std_p, size=(len(dt_idx), len(p_cols)))

    f_all = results.link["flowrate"].copy() * 3600.0
    f_all.index = dt_idx
    f_cols = [c for c in sensors["flows"] if c in f_all.columns] or f_all.columns[:3].tolist()
    flows = f_all[f_cols].copy() * (1.0 + rng.normal(0.0, noise_rel_f, size=(len(dt_idx), len(f_cols))))

    t_cols = [c for c in sensors["levels"] if c in results.node["head"].columns]
    levels = pd.DataFrame(index=dt_idx)
    for t in t_cols:
        elev = wn.get_node(t).elevation
        levels[t] = results.node["head"][t].to_numpy() - elev
    levels += rng.normal(0.0, noise_std_l, size=levels.shape)

    d_all = results.node["demand"].copy() * 3600.0
    d_all.index = dt_idx
    d_cols = [c for c in sensors["amr"] if c in d_all.columns] or p_cols
    demands = d_all[d_cols].clip(lower=0.0)

    prefix = f"rand_{seed}"
    save_battledim_csv(pressures, os.path.join(out_dir, f"{prefix}_SCADA_Pressures.csv"))
    save_battledim_csv(flows, os.path.join(out_dir, f"{prefix}_SCADA_Flows.csv"))
    save_battledim_csv(levels, os.path.join(out_dir, f"{prefix}_SCADA_Levels.csv"))
    save_battledim_csv(demands, os.path.join(out_dir, f"{prefix}_SCADA_Demands.csv"))

    rand_idx = int(rng.integers(0, len(dt_idx)))
    t = dt_idx[rand_idx]

    model_input = {
        "timestamp": t.strftime("%Y-%m-%d %H:%M:%S"),
        "pressures": {f"P_{k}": round(float(v), 4) for k, v in pressures.loc[t].items()},
        "flows": {f"F_{k}": round(float(v), 4) for k, v in flows.loc[t].items()},
        "levels": {f"L_{k}": round(float(v), 4) for k, v in levels.loc[t].items()},
        "demands": {f"D_{k}": round(float(v), 4) for k, v in demands.loc[t].items()},
    }

    input_path = os.path.join(out_dir, "latest_reading_input.json")
    with open(input_path, "w", encoding="utf-8") as f:
        json.dump(model_input, f, indent=2)

    print(json.dumps({
        "timestamp": model_input["timestamp"],
        "pressures": dict(list(model_input["pressures"].items())[:5]),
        "flows": model_input["flows"],
        "levels": model_input["levels"],
        "saved_to": input_path,
    }, indent=2))

    return model_input


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="L-TOWN.inp")
    ap.add_argument("--out-dir", default="sim_output")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--leak-prob", type=float, default=0.5)
    args = ap.parse_args()

    simulate_random_run(
        inp_path=args.inp,
        out_dir=args.out_dir,
        days=args.days,
        leak_prob=args.leak_prob,
    )
