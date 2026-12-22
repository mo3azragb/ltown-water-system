# L-TOWN Water System

A unified repository for the **L-TOWN water distribution network** simulation, interactive map data, and FastAPI backend service — designed to support collaboration between the **Frontend**, **Backend**, and **ML/AI** teams.

---

## Project Structure

```text
ltown-water-system/
├── map/
│   └── ltown_map.json          # Network layout (nodes & pipes) for frontend visualization
├── simulation/
│   ├── L-TOWN.inp              # EPANET/WNTR network model file
│   ├── sim_ltown_wntr.py       # Water network simulation engine (WNTR)
│   ├── sim_api.py              # FastAPI service exposing simulation endpoints
│   └── requirements.txt        # Python dependencies for simulation & API
├── model/                      # (Planned) Leak detection & localization models
└── .gitignore                  # Ignores cache, outputs, and large model binaries
```

---

## Getting Started

### Prerequisites
- Python **3.11** (recommended)
- `pip`

### Installation
Clone the repository and install the simulation/API dependencies:

```bash
git clone [https://github.com/mo3azragb/ltown-water-system.git](https://github.com/mo3azragb/ltown-water-system.git)
cd ltown-water-system/simulation
pip install -r requirements.txt
```

---

## Running the Simulation API

Start the FastAPI server locally:

```bash
python -m uvicorn sim_api:app --host 127.0.0.1 --port 8000
```

Once running, open the interactive API documentation (Swagger UI):
- **Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

> **For LAN / Demo Sharing:** If other team members on the same network need to access your local server, run with `--host 0.0.0.0` and share your machine's `IPv4` address (e.g., `http://192.168.1.X:8000/docs`).

---

## Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Check if the API server is running |
| `GET` | `/sim/readings` | Retrieve latest simulation readings |
| `POST` | `/sim/run` | Trigger a new WNTR simulation run |

---

## For Frontend & Backend Teams

- **Frontend:** Use `map/ltown_map.json` directly in your project (e.g., place it in `public/ltown_map.json`) to render the static network topology (`nodes` and `pipes`).
- **Backend:** Connect to `sim_api.py` to fetch dynamic simulation readings and trigger runs. Ensure **CORS** is enabled if the frontend calls the API from a different port (e.g., `5173` or `3000`).

---

## Roadmap

- [x] Export L-TOWN network topology to `map/ltown_map.json`
- [x] Build WNTR simulation engine (`sim_ltown_wntr.py`)
- [x] Expose simulation via FastAPI (`sim_api.py`)
- [x] Organize unified repository on GitHub
- [ ] Add leak detection & localization models to `model/`
- [ ] Integrate model predictions with the API and dashboard
