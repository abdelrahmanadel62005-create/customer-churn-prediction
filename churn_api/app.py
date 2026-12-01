import json
import os
import pickle
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, List, Literal

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from phase2_features import add_features, to_model_features, numeric_cols, binary_cols, category_cols

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("CHURN_MODEL_DIR", HERE / "models"))
MAX_BATCH = 1000
RAW_COLUMNS = numeric_cols + binary_cols + category_cols

model = pipeline = None
FEATURES: List[str] = []
MODEL_NAME = ""
MODEL_VERSION = "unregistered"
THRESHOLD = 0.5
load_error = None
try:
    with open(MODEL_DIR / "pipeline_v2.pkl", "rb") as f:
        pipeline = pickle.load(f)
    info = json.loads((MODEL_DIR / "model_info.json").read_text())
    FEATURES, MODEL_NAME = info["features"], info["model_name"]
    MODEL_VERSION = str(info.get("registry_version", "unregistered"))
    THRESHOLD = float(os.getenv("CHURN_THRESHOLD", info["threshold"]))
    model = xgb.XGBClassifier()
    model.load_model(MODEL_DIR / "final_model.json")
except Exception as exc:
    model = None
    load_error = f"{type(exc).__name__}: {exc}"


LOG_DIR = Path(os.getenv("CHURN_LOG_DIR", HERE / "logs"))
LOGGING_ON = os.getenv("CHURN_LOGGING", "1") != "0"
_log_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append_log(name: str, records: List[dict]) -> None:
    if not LOGGING_ON or not records:
        return
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        lines = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        with _log_lock, open(LOG_DIR / name, "a", encoding="utf-8") as f:
            f.write(lines)
    except OSError as exc:
        print(f"WARNING: could not write {name}: {exc}")


Count = Annotated[int, Field(ge=0, le=1000)]
Binary = Annotated[int, Field(ge=0, le=1, description="0 = no, 1 = yes")]
CONTRACTS = ("month_to_month", "one_year", "two_year")


class Customer(BaseModel):
    model_config = ConfigDict(
        extra="ignore",
        allow_inf_nan=False,
        json_schema_extra={"example": {
            "contract": "month_to_month", "customer_satisfaction": 2, "num_complaints": 5,
            "num_service_calls": 7, "late_payments": 4, "num_services": 1,
            "has_tech_support": 0, "has_online_security": 0,
        }},
    )

    contract: Literal["month_to_month", "one_year", "two_year"]
    customer_satisfaction: float = Field(ge=1, le=10, description="Score from 1 to 10")
    num_complaints: Count
    num_service_calls: Count
    late_payments: Count
    num_services: Annotated[int, Field(ge=0, le=100)]
    has_tech_support: Binary
    has_online_security: Binary

    @field_validator("contract", mode="before")
    @classmethod
    def normalise_contract(cls, v):
        if not isinstance(v, str):
            raise ValueError("must be text: " + ", ".join(CONTRACTS))
        return v.strip().lower().replace("-", "_").replace(" ", "_")

    @field_validator("customer_satisfaction", "num_complaints", "num_service_calls", "late_payments",
                     "num_services", "has_tech_support", "has_online_security", mode="before")
    @classmethod
    def must_be_json_number(cls, v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("must be a number (not text, true/false or null)")
        return v


INPUT_FIELDS = list(Customer.model_fields)
CustomerBatch = Annotated[List[Customer], Field(min_length=1, max_length=MAX_BATCH)]


class Prediction(BaseModel):
    churn_probability: float
    prediction: int
    result: str
    prediction_id: str = Field(description="Send this id to POST /feedback once the real outcome is known")


class Feedback(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"prediction_id": "3f2b9c...", "churned": 1}})
    prediction_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    churned: Binary


app = FastAPI(title="Customer Churn API", version="2.1 (Phase 3 model, with monitoring logs)")


def _num(x) -> str:
    return str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)


def _friendly_message(err: dict) -> str:
    t, ctx = err.get("type", ""), err.get("ctx") or {}
    if t == "missing":
        return "This field is required."
    if t == "literal_error":
        return "Must be one of: " + ", ".join(CONTRACTS) + "."
    if t in ("greater_than_equal", "greater_than"):
        return f"Must be at least {_num(ctx.get('ge', ctx.get('gt')))}."
    if t in ("less_than_equal", "less_than"):
        return f"Must be at most {_num(ctx.get('le', ctx.get('lt')))}."
    if t in ("int_from_float", "int_parsing", "int_type"):
        return "Must be a whole number."
    if t in ("float_parsing", "float_type", "finite_number"):
        return "Must be a finite number."
    if t == "json_invalid":
        return "Request body is not valid JSON."
    if t in ("model_type", "model_attributes_type", "dict_type"):
        return "Expected a JSON object with the customer's fields."
    if t == "list_type":
        return "Expected a JSON list of customer objects."
    if t == "too_short":
        return "Send at least one customer."
    if t == "too_long":
        return f"Send at most {MAX_BATCH} customers per request."
    msg = err.get("msg", "Invalid value.")
    msg = msg.removeprefix("Value error, ")
    return msg[:1].upper() + msg[1:] + ("" if msg.endswith(".") else ".")


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        loc = [p for p in err.get("loc", ()) if p != "body"]
        item = {"message": _friendly_message(err)}
        if loc and isinstance(loc[0], int):
            item["customer_index"] = loc.pop(0)
        if loc:
            item["field"] = ".".join(str(p) for p in loc)
        if err.get("type") != "missing" and "input" in err and not isinstance(err["input"], (dict, list)):
            item["received"] = err["input"]
        details.append(item)
    _append_log("invalid_requests.jsonl", [{
        "ts": _now(), "path": request.url.path,
        "fields": sorted({d.get("field", "(body)") for d in details}), "n_errors": len(details),
    }])
    return JSONResponse(status_code=422, content={
        "error": "Invalid input",
        "required_fields": INPUT_FIELDS,
        "details": details,
    })


def _require_model():
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {load_error}")


def _predict(customers: List[Customer], source: str) -> List[Prediction]:
    inputs = [c.model_dump() for c in customers]
    raw = pd.DataFrame(inputs)
    for col in RAW_COLUMNS:
        if col not in raw.columns:
            raw[col] = np.nan
    X = to_model_features(add_features(raw[RAW_COLUMNS]), pipeline)[FEATURES]
    proba = model.predict_proba(X)[:, 1].astype(float).round(4)
    results = [
        Prediction(
            churn_probability=float(p),
            prediction=int(p >= THRESHOLD),
            result="Churn" if p >= THRESHOLD else "No Churn",
            prediction_id=uuid.uuid4().hex,
        )
        for p in proba
    ]
    ts, request_id = _now(), uuid.uuid4().hex
    _append_log("predictions.jsonl", [
        {"ts": ts, "request_id": request_id, "prediction_id": r.prediction_id, "source": source,
         "model_version": MODEL_VERSION,
         "threshold": THRESHOLD, **inp, "churn_probability": r.churn_probability, "prediction": r.prediction}
        for inp, r in zip(inputs, results)
    ])
    return results


@app.get("/", include_in_schema=False)
def form_page():
    return FileResponse(HERE / "static" / "index.html", media_type="text/html; charset=utf-8")


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail={"status": "error", "model_loaded": False,
                                                     "error": load_error})
    return {"status": "ok", "model_loaded": True, "model": MODEL_NAME, "model_version": MODEL_VERSION,
            "threshold": round(THRESHOLD, 4), "required_fields": INPUT_FIELDS, "logging": LOGGING_ON}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    _require_model()
    return _predict([customer], source="predict")[0]


@app.post("/predict/batch", response_model=List[Prediction])
def predict_batch(customers: CustomerBatch):
    _require_model()
    return _predict(customers, source="batch")


@app.post("/feedback", status_code=202)
def feedback(item: Feedback):
    _append_log("feedback.jsonl", [{"ts": _now(), "prediction_id": item.prediction_id, "churned": item.churned}])
    return {"status": "recorded", "prediction_id": item.prediction_id}
