# FIREGUARD AI

**Autonomous Wildfire Digital Twin, Prediction and Containment Intelligence**

---

## 1. Overview
FIREGUARD AI is an end-to-end wildfire digital twin, physics-inspired propagation simulator, and autonomous firefighting containment optimizer built on a canonical **64 × 64** spatial grid (**100m × 100m** cells, **40.96 km²**, **10-minute** time steps).

## 2. Problem Statement
Wildfire response teams face rapidly shifting wind, complex terrain, and finite suppression resources. Static maps and reactive nearest-unit dispatch often fail to protect high-value assets or anticipate wind-driven flanks.

## 3. Proposed Solution
FIREGUARD AI integrates multi-source geospatial ingestion, transparent risk/ML intelligence, a vectorized 8-neighbour cellular automata fire engine, A*-routed virtual firefighting agents, and paired-seed strategy optimisation.

## 4. Architecture Diagram
```mermaid
flowchart LR
  U[GeoTIFF / CSV / NetCDF Uploads] --> G[Geospatial & Weather Core]
  G --> G64[64x64 @ 100m Grid]
  G64 --> R[Ignition Risk & XGBoost]
  G64 --> S[Wildfire Simulator]
  S --> A[A* Agent Coordinator]
  A --> O[Strategy A/B/C Optimizer]
  R & S & A & O --> API[FastAPI Backend]
  API --> UI[React + Vite Command Centre]
```

## 5. Technology Stack
- **Backend**: Python 3.11, FastAPI, NumPy, Pandas, SciPy, Rasterio, GeoPandas, PyProj, NetCDF4, scikit-learn, XGBoost, Pytest.
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Lucide Icons, HTML5 Canvas.
- **CI/CD & Containers**: GitHub Actions, Docker, Docker Compose.

## 6. Repository Structure
```text
FIREGUARD-AI/
├── .github/workflows/ci.yml
├── .env.example
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── docker-compose.yml
├── start.ps1
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── schemas/contracts.py
│   │   ├── core/ (geospatial, weather, validation, connectors, demo_bundle, fire_engine, ignition_risk, uncertainty, vulnerability, containment_agents, strategy_optimizer)
│   │   └── api/ (routes_datasets, routes_prediction, routes_simulation, routes_agents, routes_optimization, routes_demo)
│   └── tests/
└── frontend/
    ├── package.json
    └── src/ (App.tsx, api/client.ts, components/DigitalTwinCanvas.tsx, DatasetManager.tsx, AgentMonitor.tsx, GuidedDemo.tsx)
```

## 7. Dataset Sources & Attribution
1. **NASA FIRMS (VIIRS 375m)**: https://firms.modaps.eosdis.nasa.gov/active_fire/ (CSV upload or `FIRMS_MAP_KEY` API).
2. **Copernicus DEM (30m)**: https://dataspace.copernicus.eu/ (GeoTIFF upload; slope & aspect derived).
3. **ESA WorldCover (10m)**: https://esa-worldcover.org/en/data-access (GeoTIFF upload; nearest-neighbor resampled to fuel classes `0–4`).
4. **NASA POWER & ERA5**: https://power.larc.nasa.gov/ & https://cds.climate.copernicus.eu/ (CSV / NetCDF).
5. **NASA MODIS MCD64A1**: https://lpdaac.usgs.gov/ (optional historical burned-area validation).

## 8. Data Preprocessing Methodology
All uploads are preserved raw in `backend/data/raw_uploads/`. Tabular files are validated for duplicates, missing values, invalid coordinates, and IQR outliers without silently discarding records.

## 9. Grid Construction Methodology
Inputs are reprojected to a configurable metric CRS (default `EPSG:32643` for Nilgiris, Tamil Nadu) and resampled (`bilinear` for continuous DEM, `nearest` for categorical land cover) onto a `64 × 64` grid (`100m × 100m`).

## 10. AI Prediction Methodology
- **XGBoost Classifier**: Trained *only* when sufficient reliable labels exist, using spatially separated block validation (rows `0..47` train vs. `48..63` test).
- **Heuristic Risk Index**: When labels are insufficient, falls back to a clearly labelled `HEURISTIC_RISK_INDEX`.

## 11. Fire Propagation Methodology
Vectorized 8-neighbour cellular automata (`10-min` steps) combining base spread probability, wind alignment, slope factor, fuel class, moisture damping, and suppression. *Note: This is a physics-inspired probabilistic simulation, not a calibrated operational physics model.*

## 12. Autonomous Agent Architecture
Virtual units (`AVAILABLE`, `DISPATCHED`, `EN_ROUTE`, `SUPPRESSING`, `COOLDOWN`, `REFILLING`, `OUT_OF_SERVICE`) route via A* (`100m` orthogonal / `141.42m` diagonal) with strict per-step speed limits and finite suppression resources.

## 13. Optimisation Objective & Constraints
Minimises:
`J = w1 * burned_area + w2 * containment_time + w3 * resource_consumption + w4 * unit_travel_distance + w5 * asset_exposure`
across **Strategy A (No Intervention)**, **Strategy B (Baseline Dispatch)**, and **Strategy C (FIREGUARD Optimised)**.

## 14. Evaluation Methodology
Paired runs using identical initial conditions and `random_seed` compare Strategy A, B, and C without hardcoded improvement claims.

## 15. Installation & 16. Environment Setup
```powershell
cp .env.example .env
cd backend && python -m pip install -r requirements.txt scikit-learn xgboost
cd ../frontend && npm install
```

## 17. Backend & 18. Frontend Startup
Run both with one command on Windows:
```powershell
.\start.ps1
```
Or manually: `uvicorn app.main:app --reload --port 8000` (backend) and `npm run dev` (frontend).

## 19. Demo Instructions
Open the **Guided Demo** tab in the UI, click **Reset Demo** (loads `DEMO DATA` without touching uploaded real datasets), and click **Run Full Demo Comparison** to generate and export `fireguard_demo_evaluation_report.json`.

## 20. API Documentation
Interactive OpenAPI docs available at `http://127.0.0.1:8000/docs` covering `/api/datasets/*`, `/api/predict/*`, `/api/sim/*`, `/api/agents/*`, `/api/optimize/*`, and `/api/demo/*`.

## 21. Testing Instructions
```powershell
cd backend
python -m pytest tests/ -v
```
```powershell
cd frontend
npm run build
```

## 22. Limitations & Future Scope
- Physics-inspired spread model is not yet calibrated against historical Nilgiris fire perimeters.
- Real-time road routing requires user-uploaded road GeoJSONs; otherwise terrain accessibility estimates are used.

---

## 23. THE BLACKOUT Mission (FIREGUARD SENTINEL)
- **Objective**: Reconstruct hidden `64 × 64` wildfire states from delayed (`max 12` steps), incomplete, and conflicting sensor packets (`DRONE_A`, `DRONE_B`, `SAT_A`, `GROUND_A`), forecast `+30m` / `+60m` newly affected areas, and allocate `U1`–`U6`.
- **Bayesian Reconstruction & LOSO Reliability**: Per-cell DBN (`UNBURNED`, `BURNING`, `BURNED`) with reliability-weighted log-odds fusion, 12-step bounded-lag OOSM replay, immutable checkpoint snapshots, and Leave-One-Source-Out (LOSO) shadow states.
- **Strict Blind Isolation**: Only packets with `available_step <= cutoff_step` are used; `BLIND01` and `BLIND02` are run in forward-only inference mode with zero ground-truth access.
- **CAL01 Temporal Holdout Metrics** (Fit `[18, 30, 42]`, Eval `[54, 66]`):
  - CP 54 `affected_now`: `Brier = 0.35583`, `PR-AUC = 0.6034`, `IoU = 0.5003`
  - CP 66 `affected_now`: `Brier = 0.22734`, `PR-AUC = 0.7855`, `IoU = 0.6878`
- **Measured Runtime**: Cold-start 66-step reconstruction + `M=100` MC forecast takes `~9.1–9.3 s` per scenario; cached checkpoint queries take `~0.3–0.7 ms`.

---

## 24. ADAPTION AI INTEGRATION
- **Platform**: [Adaption AI](https://adaptionlabs.ai/) ([Docs](https://docs.adaptionlabs.ai/)) — optional external enhancement for operator-intelligence dataset preparation (`CAL01` only) and grounded situational explanations.
- **Environment Variables**: `ADAPTION_ENABLED=false`, `ADAPTION_API_KEY=` (never committed or exposed to React).
- **Offline Fallback**: When Adaption is disabled, unconfigured, or offline, the system displays `LOCAL AI MODE — ADAPTION UNAVAILABLE` and continues running all Bayesian, simulation, and `U1`–`U6` containment workflows locally.
- **Training/Evaluation Separation**: `prepare_cal01_operator_dataset()` strictly accepts `CAL01` only and rejects `BLIND01` / `BLIND02`.
- **Verified Cloud Execution (`CAL01` Operator Dataset)**:
  - Source Dataset ID: `44a0f8ac-80e0-441f-8303-36c3749bbb78` (`fireguard_cal01_operator`, 3 `CAL01` records)
  - Operation: `client.datasets.adapt(..., training_type="instruction_dataset", column_mapping={"prompt": "instruction", "completion": "completion"})`
  - Run ID: `dataset-4abe1811-9c72-4786-bdd4-6cb27b58d26c-1798130435418`
  - Adapted Dataset ID: `4abe1811-9c72-4786-bdd4-6cb27b58d26c` (`status='succeeded'`, `3/3` rows, `BLIND_LEAK=False`)
  - Adaption-Reported Quality: `7.0 (Grade B)` → `9.3 (Grade A)` (`+32.9%` operator-explanation quality; numerical Bayesian predictions remain independent)
