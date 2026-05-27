"""
FactoryPulse AI — Production Backend
FastAPI server that loads pre-trained ML models, accepts CSV uploads,
runs failure predictions, anomaly detection, and serves a rule-based
chat assistant. No external API keys required.
Deploy-ready for Render (or any WSGI/ASGI host).
"""

import io
import math
import traceback
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
MODELS_DIR = BASE / "models"

# ── Load ML Models ────────────────────────────────────────────────────────────
def _load(path: Path):
    if path.exists():
        try:
            return joblib.load(path)
        except Exception as e:
            print(f"[WARN] Could not load {path.name}: {e}")
    return None


failure_model = _load(MODELS_DIR / "failure_model.pkl")
iso_forest    = _load(MODELS_DIR / "iso_forest.pkl")
label_encoder = _load(MODELS_DIR / "label_encoder.pkl")
scaler        = _load(MODELS_DIR / "scaler.pkl")

print("[Models]", {
    "failure_model": failure_model is not None,
    "iso_forest":    iso_forest    is not None,
    "label_encoder": label_encoder is not None,
    "scaler":        scaler        is not None,
})

# ── Feature configuration (order must match scaler training) ──────────────────
# Derived from scaler.feature_names_in_
FEATURE_ORDER = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "idle_time",
    "cycle_time",
    "Type_encoded",
    "Temp_delta",
    "Power",
]

# Raw columns required from the uploaded CSV (before engineering)
RAW_REQUIRED = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# ── In-memory session store ───────────────────────────────────────────────────
_sessions: dict = {}

def get_session(user_id: str = "default") -> dict:
    if user_id not in _sessions:
        _sessions[user_id] = {
            "df": None,
            "filename": None,
            "predictions": None,
            "anomalies": None,
            "summary": None,
        }
    return _sessions[user_id]


# ── Feature Engineering ───────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Temperature delta
    if "Temp_delta" not in df.columns:
        if {"Process temperature [K]", "Air temperature [K]"}.issubset(df.columns):
            df["Temp_delta"] = df["Process temperature [K]"] - df["Air temperature [K]"]
        else:
            df["Temp_delta"] = 0.0

    # Mechanical power (W)
    if "Power" not in df.columns:
        if {"Torque [Nm]", "Rotational speed [rpm]"}.issubset(df.columns):
            df["Power"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * math.pi / 60
        else:
            df["Power"] = 0.0

    # Encode machine type
    if "Type_encoded" not in df.columns:
        if "Type" in df.columns and label_encoder is not None:
            try:
                df["Type_encoded"] = label_encoder.transform(df["Type"].astype(str))
            except Exception:
                df["Type_encoded"] = 0
        else:
            df["Type_encoded"] = 0

    # Synthetic timing columns (filled with 0 when absent)
    for col in ("cycle_time", "idle_time"):
        if col not in df.columns:
            df[col] = 0

    return df


# ── Statistical Summary ───────────────────────────────────────────────────────
def build_summary(df: pd.DataFrame) -> dict:
    summary: dict = {
        "rows": len(df),
        "columns": list(df.columns),
        "numeric_stats": {},
        "categorical_stats": {},
    }
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            desc = df[col].describe().to_dict()
            summary["numeric_stats"][col] = {
                k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v))
                for k, v in desc.items()
            }
        else:
            vc = df[col].value_counts().head(10).to_dict()
            summary["categorical_stats"][col] = {str(k): int(v) for k, v in vc.items()}
    return summary


# ── JSON Sanitiser ────────────────────────────────────────────────────────────
def clean_for_json(obj):
    if isinstance(obj, (float, np.floating)):
        return 0.0 if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        cleaned = [clean_for_json(v) for v in obj]
        return cleaned if isinstance(obj, list) else tuple(cleaned)
    return obj


# ── Core Processing Pipeline ──────────────────────────────────────────────────
def process_dataframe(df: pd.DataFrame, filename: str, user_id: str = "default") -> dict:
    df_eng = engineer_features(df)
    df_eng.fillna(0, inplace=True)

    missing = [c for c in FEATURE_ORDER if c not in df_eng.columns]
    available = [c for c in FEATURE_ORDER if c in df_eng.columns]

    predictions = None
    anomalies   = None

    if not missing:
        X = df_eng[FEATURE_ORDER].apply(pd.to_numeric, errors="coerce").fillna(0)
        X_arr = X.values

        X_scaled = scaler.transform(X_arr) if scaler is not None else X_arr

        # Failure prediction
        if failure_model is not None:
            preds = failure_model.predict(X_scaled)
            proba = (
                failure_model.predict_proba(X_scaled)
                if hasattr(failure_model, "predict_proba")
                else None
            )
            predictions = {
                "labels":          [int(p) for p in preds],
                "failure_count":   int(sum(preds)),
                "no_failure_count": int(len(preds) - sum(preds)),
                "failure_rate":    round(float(sum(preds)) / len(preds) * 100, 2),
                "probabilities":   (
                    [round(float(p[1]), 4) for p in proba]
                    if proba is not None else None
                ),
            }
            df_eng["_predicted_failure"]    = preds
            if proba is not None:
                df_eng["_failure_probability"] = [round(float(p[1]), 4) for p in proba]

        # Anomaly detection
        if iso_forest is not None:
            anom_preds = iso_forest.predict(X_arr)  # IsoForest uses raw features
            anomalies = {
                "anomaly_count": int((anom_preds == -1).sum()),
                "normal_count":  int((anom_preds ==  1).sum()),
                "anomaly_rate":  round(float((anom_preds == -1).sum()) / len(anom_preds) * 100, 2),
                "labels":        [int(p) for p in anom_preds],
            }
            df_eng["_anomaly"] = anom_preds

    summary = build_summary(df_eng)

    # Persist in session
    session = get_session(user_id)
    session.update({
        "df":          df_eng,
        "filename":    filename,
        "predictions": predictions,
        "anomalies":   anomalies,
        "summary":     summary,
    })

    return {
        "success":            True,
        "filename":           filename,
        "rows":               len(df_eng),
        "columns":            list(df_eng.columns),
        "predictions":        predictions,
        "anomalies":          anomalies,
        "summary":            summary,
        "missing_features":   missing,
        "available_features": available,
    }


# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="FactoryPulse AI Backend",
    description="Predictive maintenance & anomaly detection for manufacturing.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup Event ────────────────────────────────────────────────────────────
@app.on_event("startup")
async def on_startup():
    import sys
    print(f"[startup] Python {sys.version}", flush=True)
    print("[startup] Models loaded:", {
        "failure_model": failure_model is not None,
        "iso_forest":    iso_forest    is not None,
        "label_encoder": label_encoder is not None,
        "scaler":        scaler        is not None,
    }, flush=True)


# ── Health & Root ─────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {"message": "FactoryPulse AI Backend is running", "status": "healthy"}


@app.get("/health")
async def health(user: str = "default"):
    session = get_session(user)
    return {
        "status": "ok",
        "models": {
            "failure_model": failure_model is not None,
            "iso_forest":    iso_forest    is not None,
            "label_encoder": label_encoder is not None,
            "scaler":        scaler        is not None,
        },
        "dataset_loaded": session["df"] is not None,
    }


# ── Upload ────────────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_csv(
    file: UploadFile = File(...),
    user_id: str = Form("default"),
):
    """
    Accept a CSV upload, run feature engineering → failure prediction →
    anomaly detection, persist to session, return full result.
    """
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")

    try:
        raw = await file.read()
        df  = pd.read_csv(io.BytesIO(raw))

        # Validate at least the core raw columns are present
        missing_raw = [c for c in RAW_REQUIRED if c not in df.columns]
        if missing_raw:
            return {
                "success": False,
                "error": f"CSV is missing required columns: {missing_raw}",
            }

        result = process_dataframe(df, file.filename, user_id=user_id)
        return clean_for_json(result)

    except pd.errors.EmptyDataError:
        return {"success": False, "error": "Uploaded CSV is empty."}
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


# ── Dashboard Data ────────────────────────────────────────────────────────────
@app.get("/dashboard-data")
async def dashboard_data(user: str = "default"):
    """Aggregated KPIs for the dashboard widgets."""
    session = get_session(user)
    df = session["df"]

    if df is None:
        return {"has_data": False}

    try:
        total = len(df)
        preds = session["predictions"]
        anom  = session["anomalies"]

        failure_count = preds["failure_count"] if preds else 0
        efficiency    = max(0.0, 100 - (failure_count / total * 100)) if total else 95.0
        defect_rate   = (failure_count / total * 100)                 if total else 0.0

        energy_usage = (
            round(float(df["Power"].sum()) / 1000, 1)
            if "Power" in df.columns else 0.0
        )

        # Per-row detail for charts (up to 500 rows to keep payload sane)
        sample = df.head(500)
        row_detail = []
        for i, row in sample.iterrows():
            entry = {
                "index":      int(i),
                "failure":    int(row.get("_predicted_failure", 0)),
                "anomaly":    int(row.get("_anomaly", 1)),
                "prob":       float(row.get("_failure_probability", 0.0)),
                "torque":     float(row.get("Torque [Nm]", 0)),
                "rpm":        float(row.get("Rotational speed [rpm]", 0)),
                "tool_wear":  float(row.get("Tool wear [min]", 0)),
                "power":      float(row.get("Power", 0)),
                "temp_delta": float(row.get("Temp_delta", 0)),
                "air_temp":   float(row.get("Air temperature [K]", 0)),
            }
            row_detail.append(entry)

        return clean_for_json({
            "has_data": True,
            "stats": {
                "totalProduction":  total,
                "machineEfficiency": round(efficiency, 1),
                "energyUsage":      energy_usage,
                "defectRate":       round(defect_rate, 2),
                "failureCount":     failure_count,
                "anomalyCount":     anom["anomaly_count"] if anom else 0,
            },
            "filename":   session["filename"],
            "row_detail": row_detail,
            "predictions": preds,
            "anomalies":   anom,
        })

    except Exception as e:
        traceback.print_exc()
        return {"has_data": False, "error": str(e)}


# ── Predictions Export ────────────────────────────────────────────────────────
@app.get("/predictions")
async def get_predictions(user: str = "default"):
    """Return full predictions payload for the current session."""
    session = get_session(user)
    if session["df"] is None:
        raise HTTPException(status_code=404, detail="No dataset loaded.")
    return clean_for_json({
        "predictions": session["predictions"],
        "anomalies":   session["anomalies"],
        "rows":        len(session["df"]),
    })


# ── Single-Row Predict ────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    air_temperature:    float
    process_temperature: float
    rotational_speed:   float
    torque:             float
    tool_wear:          float
    machine_type:       Optional[str] = "M"   # H | L | M
    cycle_time:         Optional[float] = 0.0
    idle_time:          Optional[float] = 0.0


@app.post("/predict")
async def predict_single(req: PredictRequest):
    """
    Run failure prediction & anomaly detection on a single set of sensor readings.
    Useful for real-time dashboards or API consumers.
    """
    if failure_model is None:
        raise HTTPException(status_code=503, detail="Failure model not loaded.")

    # Build a one-row DataFrame so engineer_features works normally
    row = pd.DataFrame([{
        "Air temperature [K]":     req.air_temperature,
        "Process temperature [K]": req.process_temperature,
        "Rotational speed [rpm]":  req.rotational_speed,
        "Torque [Nm]":             req.torque,
        "Tool wear [min]":         req.tool_wear,
        "Type":                    req.machine_type,
        "cycle_time":              req.cycle_time,
        "idle_time":               req.idle_time,
    }])

    row = engineer_features(row)
    row.fillna(0, inplace=True)

    missing = [c for c in FEATURE_ORDER if c not in row.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing engineered features: {missing}")

    X     = row[FEATURE_ORDER].values.astype(float)
    X_sc  = scaler.transform(X) if scaler else X

    failure_pred  = int(failure_model.predict(X_sc)[0])
    failure_proba = (
        round(float(failure_model.predict_proba(X_sc)[0][1]), 4)
        if hasattr(failure_model, "predict_proba") else None
    )
    anomaly = int(iso_forest.predict(X)[0]) if iso_forest else None

    return clean_for_json({
        "failure_predicted":    failure_pred,
        "failure_probability":  failure_proba,
        "anomaly":              anomaly,        # -1 = anomalous, 1 = normal
        "engineered": {
            "Temp_delta": float(row["Temp_delta"].iloc[0]),
            "Power":      float(row["Power"].iloc[0]),
        },
    })


# ── Chat ──────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    user_id:  Optional[str] = "default"


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Rule-based chat assistant that answers questions about the loaded dataset.
    No external API keys required.
    """
    session = get_session(req.user_id)
    if session["df"] is None:
        return {"answer": "Please upload a CSV file first so I can analyse your data."}

    answer = _rule_based_answer(session, req.question.lower())
    return {"answer": answer}


# ── Clear Session ─────────────────────────────────────────────────────────────
@app.delete("/session")
async def clear_session(user: str = "default"):
    """Reset the in-memory session for a given user."""
    if user in _sessions:
        del _sessions[user]
    return {"cleared": True, "user": user}


# ── Helpers ───────────────────────────────────────────────────────────────────
def _rule_based_answer(session: dict, q: str) -> str:
    """
    Keyword-driven chat engine. Covers the most common analytical questions
    a factory operator would ask about their sensor/prediction data.
    """
    preds    = session["predictions"]
    anom     = session["anomalies"]
    df       = session["df"]
    summary  = session["summary"]
    filename = session["filename"]
    rows     = len(df)

    numeric  = summary.get("numeric_stats", {})
    cat      = summary.get("categorical_stats", {})

    # ── Greetings ──────────────────────────────────────────────────────────────
    if any(w in q for w in ("hello", "hi", "hey", "help", "what can you")):
        return (
            "Hi! I can answer questions about your dataset. Try asking:\n"
            "• How many failures were predicted?\n"
            "• What is the anomaly rate?\n"
            "• Show torque / RPM / tool wear / temperature stats\n"
            "• Which machine type fails most?\n"
            "• What is the average power?\n"
            "• How many rows are in the dataset?"
        )

    # ── Dataset basics ─────────────────────────────────────────────────────────
    if any(w in q for w in ("how many row", "how many record", "dataset size",
                             "total record", "total row", "sample size")):
        return f"The dataset contains {rows:,} rows."

    if any(w in q for w in ("column", "feature", "field", "variable")):
        cols = [c for c in df.columns if not c.startswith("_")]
        return f"The dataset has {len(cols)} columns: {', '.join(cols)}."

    if any(w in q for w in ("file", "filename", "what file", "which file")):
        return f"The loaded file is: {filename} ({rows:,} rows)."

    # ── Failure predictions ────────────────────────────────────────────────────
    if any(w in q for w in ("failure", "fail", "defect", "breakdown")):
        if preds is None:
            return "No failure predictions are available — the required features may be missing."
        fc = preds["failure_count"]
        nfc = preds["no_failure_count"]
        rate = preds["failure_rate"]

        if any(w in q for w in ("rate", "percent", "%", "proportion")):
            return f"The predicted failure rate is {rate}% ({fc:,} failures out of {rows:,} records)."

        if any(w in q for w in ("count", "how many", "number of", "total")):
            return f"{fc:,} records are predicted to fail, {nfc:,} are healthy."

        if "probability" in q or "prob" in q or "confidence" in q:
            if preds.get("probabilities"):
                probs = preds["probabilities"]
                avg_p = sum(probs) / len(probs)
                max_p = max(probs)
                return (
                    f"Average failure probability: {avg_p:.1%}. "
                    f"Highest probability in dataset: {max_p:.1%}."
                )

        if "high risk" in q or "critical" in q or "dangerous" in q:
            if preds.get("probabilities") and "_failure_probability" in df.columns:
                high = (df["_failure_probability"] >= 0.7).sum()
                return f"{high:,} records have a failure probability ≥ 70% (high risk)."

        return (
            f"Failure predictions: {fc:,} failures ({rate}%) and "
            f"{nfc:,} normal records out of {rows:,} total."
        )

    # ── Anomaly detection ──────────────────────────────────────────────────────
    if any(w in q for w in ("anomal", "outlier", "unusual", "abnormal")):
        if anom is None:
            return "No anomaly data available for the current dataset."
        ac   = anom["anomaly_count"]
        nc   = anom["normal_count"]
        rate = anom["anomaly_rate"]
        return (
            f"{ac:,} anomalies detected ({rate}% of records). "
            f"{nc:,} records are normal."
        )

    # ── Machine type ───────────────────────────────────────────────────────────
    if any(w in q for w in ("machine type", "type", "which type", "h type", "l type", "m type")):
        if "Type" in cat:
            dist = cat["Type"]
            breakdown = ", ".join(f"{k}: {v:,}" for k, v in dist.items())
            answer = f"Machine type distribution — {breakdown}."
            if "_predicted_failure" in df.columns and "Type" in df.columns:
                for t in ["H", "L", "M"]:
                    mask = df["Type"] == t
                    if mask.any():
                        fr = df.loc[mask, "_predicted_failure"].mean() * 100
                        answer += f"\n  Type {t} failure rate: {fr:.1f}%"
            return answer
        return "No 'Type' column found in the dataset."

    # ── Per-column numeric stats ───────────────────────────────────────────────
    SENSOR_ALIASES = {
        "torque":        "Torque [Nm]",
        "rpm":           "Rotational speed [rpm]",
        "rotational":    "Rotational speed [rpm]",
        "speed":         "Rotational speed [rpm]",
        "tool wear":     "Tool wear [min]",
        "tool":          "Tool wear [min]",
        "wear":          "Tool wear [min]",
        "air temp":      "Air temperature [K]",
        "air temperature": "Air temperature [K]",
        "process temp":  "Process temperature [K]",
        "process temperature": "Process temperature [K]",
        "temperature":   "Air temperature [K]",
        "temp delta":    "Temp_delta",
        "delta":         "Temp_delta",
        "power":         "Power",
        "cycle time":    "cycle_time",
        "cycle":         "cycle_time",
        "idle time":     "idle_time",
        "idle":          "idle_time",
    }

    matched_col = None
    for alias, col in SENSOR_ALIASES.items():
        if alias in q:
            matched_col = col
            break

    if matched_col and matched_col in numeric:
        s = numeric[matched_col]
        mean_ = s.get("mean", 0)
        std_  = s.get("std", 0)
        min_  = s.get("min", 0)
        max_  = s.get("max", 0)
        p25   = s.get("25%", 0)
        p75   = s.get("75%", 0)

        if any(w in q for w in ("average", "mean")):
            return f"Average {matched_col}: {mean_:.2f}"
        if "min" in q:
            return f"Minimum {matched_col}: {min_:.2f}"
        if "max" in q:
            return f"Maximum {matched_col}: {max_:.2f}"
        if any(w in q for w in ("std", "standard deviation", "deviation", "spread")):
            return f"Standard deviation of {matched_col}: {std_:.2f}"
        if any(w in q for w in ("range", "between")):
            return f"{matched_col} ranges from {min_:.2f} to {max_:.2f}."

        return (
            f"{matched_col} — mean: {mean_:.2f}, std: {std_:.2f}, "
            f"min: {min_:.2f}, max: {max_:.2f}, "
            f"25th pct: {p25:.2f}, 75th pct: {p75:.2f}."
        )

    # ── Summary / overview ─────────────────────────────────────────────────────
    if any(w in q for w in ("summary", "overview", "report", "describe", "tell me about")):
        parts = [f"Dataset: {filename} — {rows:,} rows."]
        if preds:
            parts.append(f"Failures: {preds['failure_count']:,} ({preds['failure_rate']}%).")
        if anom:
            parts.append(f"Anomalies: {anom['anomaly_count']:,} ({anom['anomaly_rate']}%).")
        if "Power" in numeric:
            total_kw = df["Power"].sum() / 1000
            parts.append(f"Total energy: {total_kw:,.1f} kW.")
        return " ".join(parts)

    # ── Energy / power ─────────────────────────────────────────────────────────
    if any(w in q for w in ("energy", "total power", "kwh", "consumption")):
        if "Power" in df.columns:
            total_kw = df["Power"].sum() / 1000
            avg_w    = df["Power"].mean()
            return f"Total energy in dataset: {total_kw:,.1f} kW. Average power per record: {avg_w:,.1f} W."
        return "Power data is not available."

    # ── Efficiency ─────────────────────────────────────────────────────────────
    if any(w in q for w in ("efficiency", "healthy", "normal", "good")):
        if preds:
            eff = 100 - preds["failure_rate"]
            return f"Machine efficiency (non-failure rate): {eff:.1f}%."
        return "No prediction data available to calculate efficiency."

    # ── Default ────────────────────────────────────────────────────────────────
    cols_hint = ", ".join([c for c in df.columns if not c.startswith("_")][:6])
    return (
        f"I have {rows:,} rows loaded from '{filename}'. "
        f"I can answer questions about failures, anomalies, machine types, "
        f"and sensor stats ({cols_hint}…). What would you like to know?"
    )


if __name__ == "__main__":
    import uvicorn, os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
