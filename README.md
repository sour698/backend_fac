# FactoryPulse AI — Backend

Predictive maintenance & anomaly detection API built with FastAPI.  
Ships with pre-trained sklearn models; deployable to **Render** in under 5 minutes.

---

## Project layout

```
factorypulse-backend/
├── app.py              ← FastAPI application (single file)
├── models/
│   ├── failure_model.pkl   ← RandomForestClassifier (200 trees)
│   ├── iso_forest.pkl      ← IsolationForest (anomaly detection)
│   ├── label_encoder.pkl   ← LabelEncoder for machine Type (H/L/M)
│   └── scaler.pkl          ← StandardScaler for feature normalisation
├── requirements.txt
├── render.yaml         ← Render infrastructure-as-code
├── Procfile            ← Gunicorn start command
└── README.md
```

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| GET  | `/`               | Health ping |
| GET  | `/health`         | Model & session status |
| POST | `/upload`         | Upload CSV → predictions + anomalies |
| GET  | `/dashboard-data` | Aggregated KPIs + per-row detail |
| GET  | `/predictions`    | Raw prediction arrays for current session |
| POST | `/predict`        | Single-row real-time prediction |
| POST | `/chat`           | AI chat assistant (Anthropic-powered) |
| DELETE | `/session`      | Reset in-memory session |

### POST `/upload`
- **Content-Type**: `multipart/form-data`
- **Fields**: `file` (CSV), `user_id` (optional string, default `"default"`)
- **Required CSV columns**: `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`
- **Optional CSV columns**: `Type` (H/L/M), `cycle_time`, `idle_time`

### POST `/predict`
```json
{
  "air_temperature": 298.1,
  "process_temperature": 308.6,
  "rotational_speed": 1551,
  "torque": 42.8,
  "tool_wear": 0,
  "machine_type": "M",
  "cycle_time": 0,
  "idle_time": 0
}
```

### POST `/chat`
```json
{
  "question": "How many failures were predicted?",
  "user_id": "default"
}
```
Requires `ANTHROPIC_API_KEY` env var; falls back to rule-based answers if absent.

---

## Deploy to Render

### Option A — render.yaml (recommended)

1. Push this folder to a GitHub repo.
2. In the [Render dashboard](https://dashboard.render.com/), click **New → Blueprint**.
3. Connect your repo — Render reads `render.yaml` automatically.
4. Go to **Environment → Add Secret**: `ANTHROPIC_API_KEY = sk-ant-...`
5. Click **Deploy**.

### Option B — Manual Web Service

1. Push to GitHub.
2. Render dashboard → **New → Web Service** → connect repo.
3. Set:
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:$PORT --workers 2 --timeout 120`
4. Add env var `ANTHROPIC_API_KEY`.
5. Deploy.

> **Free tier note**: Render free services spin down after 15 min of inactivity.  
> The first request after sleep takes ~30 s (cold start). Upgrade to Starter ($7/mo) to avoid this.

---

## Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs

---

## Model notes

| Model | Type | Features | Target |
|-------|------|----------|--------|
| `failure_model.pkl` | RandomForestClassifier (200 trees) | 10 engineered features | Binary failure (0/1) |
| `iso_forest.pkl` | IsolationForest (contamination=4%) | Same 10 features | Anomaly score |
| `scaler.pkl` | StandardScaler | Same 10 features | — |
| `label_encoder.pkl` | LabelEncoder | `Type` column | H→2, L→0, M→1 |

**Feature order** (must match scaler training):
```
Air temperature [K], Process temperature [K], Rotational speed [rpm],
Torque [Nm], Tool wear [min], idle_time, cycle_time,
Type_encoded, Temp_delta, Power
```

The models were trained with **scikit-learn 1.7.x** — `requirements.txt` pins to the same version.
