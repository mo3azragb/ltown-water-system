# L-TOWN Water System

---

## Project Structure

```text
ltown-water-system/
├── map/
│   └── ltown_map.json                  # Network layout (nodes & pipes) for frontend visualization
├── simulation/
│   ├── L-TOWN.inp                      # EPANET/WNTR network model file
│   ├── sim_ltown_wntr.py               # Water network simulation engine (WNTR)
│   ├── predict.py                      # Inference bridge between WNTR outputs and the AI model
│   ├── sim_api.py                      # FastAPI service exposing simulation & map endpoints
│   └── requirements.txt                # Python dependencies for simulation & API
├── model/
│   ├── cnn_lstm_attention_bundle.pt    # Trained CNN-LSTM-Attention model bundle
│   ├── cnn_thresholds_report.json      # Decision threshold report
│   ├── oof_dl_svm_enhanced.npz         # Out-of-fold evaluation artifacts
│   ├── raw_sensor_columns.json         # Expected raw sensor feature columns
│   └── results_dl_svm_enhanced.csv     # Training/evaluation summary metrics
├── train_dl_svm_enhanced.py            # Model training & experimentation script
└── .gitignore                          # Ignores cache, temporary simulation outputs, etc.
```

---

## Getting Started

### Prerequisites
- Python **3.11** (recommended)
- `pip`

### Installation
Clone the repository and install the dependencies:

```bash
git clone [https://github.com/mo3azragb/ltown-water-system.git](https://github.com/mo3azragb/ltown-water-system.git)
cd ltown-water-system
pip install -r simulation/requirements.txt
```

---

## Running the Simulation & Inference API

Start the FastAPI server from the repository root on port `8001`:

```bash
python -m uvicorn simulation.sim_api:app --host 127.0.0.1 --port 8001
```

Once running, open the interactive API documentation (Swagger UI):
- **Swagger Docs:** `http://127.0.0.1:8001/docs`
- **Health Check:** `http://127.0.0.1:8001/health`

> **For LAN / Demo Sharing:** Run with `--host 0.0.0.0 --port 8001` and share your machine's `IPv4` address (e.g., `http://192.168.1.X:8001/docs`).

---

## Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Check API status and availability of model/simulation assets |
| `POST` | `/sim/run` | Run a WNTR simulation and execute `predict.py` inference in one call |
| `GET` | `/sim/map-state` | Return latest `network_status` (`green`/`red`/`unknown`) and `pipe_states` for map coloring |
| `GET` | `/sim/readings` | Retrieve latest SCADA/simulation sensor readings |

---

## Team Responsibilities

- **AI / ML (Completed):** WNTR simulation integration, `CNN-LSTM-Attention` bundle in `model/`, `predict.py` JSON inference layer, and FastAPI service (`sim_api.py`).
- **Frontend:** Render `map/ltown_map.json` (`nodes` and `pipes`), map pipe IDs to `pipe_states` from `/sim/map-state`, trigger `POST /sim/run`, and display alerts/charts.
- **Backend / Integration:** Connect the application layer to `sim_api.py`, handle environment configuration (`API_BASE_URL`), and verify CORS across ports (e.g., `5173` or `3000`).

---

## Roadmap

- [x] Export L-TOWN network topology to `map/ltown_map.json`
- [x] Build WNTR simulation engine (`sim_ltown_wntr.py`)
- [x] Train and add `CNN-LSTM-Attention` model artifacts to `model/`
- [x] Integrate simulation outputs with AI inference via `predict.py`
- [x] Expose simulation, prediction, and map state via FastAPI (`sim_api.py`)
- [ ] Wire live map coloring and polling in the frontend

