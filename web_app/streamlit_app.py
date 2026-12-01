import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

API_DIR = Path(__file__).resolve().parent.parent / "churn_api"
MODEL_DIR = API_DIR / "models"
sys.path.insert(0, str(API_DIR))

from phase2_features import add_features, binary_cols, category_cols, numeric_cols, to_model_features

RAW_COLUMNS = numeric_cols + binary_cols + category_cols
CONTRACTS = {"Month-to-month": "month_to_month", "One year": "one_year", "Two year": "two_year"}
EXAMPLES = {
    "unhappy": {"contract": "Month-to-month", "customer_satisfaction": 2, "num_complaints": 5,
                "num_service_calls": 7, "late_payments": 4, "num_services": 1,
                "has_tech_support": False, "has_online_security": False},
    "happy": {"contract": "Two year", "customer_satisfaction": 9, "num_complaints": 0,
              "num_service_calls": 0, "late_payments": 0, "num_services": 5,
              "has_tech_support": True, "has_online_security": True},
}


@st.cache_resource
def load_model():
    with open(MODEL_DIR / "pipeline_v2.pkl", "rb") as f:
        pipeline = pickle.load(f)
    info = json.loads((MODEL_DIR / "model_info.json").read_text())
    model = xgb.XGBClassifier()
    model.load_model(MODEL_DIR / "final_model.json")
    return pipeline, model, info


def predict(customer, pipeline, model, info):
    raw = pd.DataFrame([customer])
    for col in RAW_COLUMNS:
        if col not in raw.columns:
            raw[col] = np.nan
    X = to_model_features(add_features(raw[RAW_COLUMNS]), pipeline)[info["features"]]
    proba = round(float(model.predict_proba(X)[0, 1]), 4)
    return proba, int(proba >= info["threshold"])


def use_example(name):
    for key, value in EXAMPLES[name].items():
        st.session_state[key] = value


st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
pipeline, model, info = load_model()
threshold = float(info["threshold"])

st.title("Customer Churn Prediction")
st.write("Enter the customer's details to see how likely they are to leave. "
         f"Model: {info['model_name']}, decision threshold {threshold:.4f}.")

for key, value in EXAMPLES["unhappy"].items():
    st.session_state.setdefault(key, value)

left, right = st.columns(2)
left.button("Example: unhappy customer", on_click=use_example, args=("unhappy",), use_container_width=True)
right.button("Example: happy customer", on_click=use_example, args=("happy",), use_container_width=True)

with st.form("customer"):
    contract = st.selectbox("Contract", list(CONTRACTS), key="contract")
    customer_satisfaction = st.slider("Customer satisfaction (1 = very unhappy, 10 = very happy)", 1, 10,
                                      key="customer_satisfaction")
    c1, c2 = st.columns(2)
    num_complaints = c1.number_input("Complaints", min_value=0, max_value=1000, step=1, key="num_complaints")
    num_service_calls = c2.number_input("Service calls", min_value=0, max_value=1000, step=1,
                                        key="num_service_calls")
    late_payments = c1.number_input("Late payments", min_value=0, max_value=1000, step=1, key="late_payments")
    num_services = c2.number_input("Number of services", min_value=0, max_value=100, step=1, key="num_services")
    has_tech_support = c1.checkbox("Has tech support", key="has_tech_support")
    has_online_security = c2.checkbox("Has online security", key="has_online_security")
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    customer = {
        "contract": CONTRACTS[contract],
        "customer_satisfaction": float(customer_satisfaction),
        "num_complaints": int(num_complaints),
        "num_service_calls": int(num_service_calls),
        "late_payments": int(late_payments),
        "num_services": int(num_services),
        "has_tech_support": int(has_tech_support),
        "has_online_security": int(has_online_security),
    }
    proba, prediction = predict(customer, pipeline, model, info)
    if prediction:
        st.error(f"### Likely to churn\nChurn probability: **{proba:.1%}**")
    else:
        st.success(f"### Likely to stay\nChurn probability: **{proba:.1%}**")
    st.progress(proba, text=f"{proba:.1%} (the customer is flagged as churn at {threshold:.1%} or more)")
