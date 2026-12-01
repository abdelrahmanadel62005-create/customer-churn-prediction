import numpy as np
import pandas as pd

target = "churn"

numeric_cols = ["age", "annual_income", "dependents", "tenure", "monthlycharges", "totalcharges",
                "num_services", "customer_satisfaction", "num_complaints", "num_service_calls",
                "late_payments", "avg_monthly_gb", "days_since_last_interaction", "credit_score"]

service_cols = ["has_phone_service", "has_internet_service", "has_online_security", "has_online_backup",
                "has_device_protection", "has_tech_support", "has_streaming_tv", "has_streaming_movies"]

binary_cols = ["senior_citizen", "paperless_billing"] + service_cols

category_cols = ["gender", "education", "marital_status", "contract", "payment_method"]

addon_cols = service_cols[2:]
skewed_cols = ["annual_income", "totalcharges", "avg_monthly_gb", "days_since_last_interaction"]

new_numeric = ["active_services", "complaints_per_month", "calls_per_month", "late_payments_per_month",
               "charge_ratio", "m2m_x_complaints"]

numeric_v2 = ["age", "log_annual_income", "dependents", "tenure", "monthlycharges", "log_totalcharges",
              "num_services", "customer_satisfaction", "num_complaints", "num_service_calls", "late_payments",
              "log_avg_monthly_gb", "log_days_since_last_interaction", "credit_score"] + new_numeric
binary_v2 = binary_cols + ["addons_without_internet"]
category_v2 = category_cols + ["tenure_group"]


def add_features(data):
    data = data.copy()
    months = data["tenure"].replace(0, 1)

    data["tenure_group"] = pd.cut(data["tenure"], bins=[-1, 6, 12, 24, 48, np.inf],
                                  labels=["0-6", "7-12", "13-24", "25-48", "49+"]).astype(str)

    data["active_services"] = data[service_cols].sum(axis=1)

    data["addons_without_internet"] = ((data["has_internet_service"] == 0) &
                                       (data[addon_cols].sum(axis=1) > 0)).astype(int)

    data["complaints_per_month"] = data["num_complaints"] / months
    data["calls_per_month"] = data["num_service_calls"] / months
    data["late_payments_per_month"] = data["late_payments"] / months

    average_charge = (data["totalcharges"] / months).replace(0, np.nan)
    data["charge_ratio"] = data["monthlycharges"] / average_charge

    data["m2m_x_complaints"] = (data["contract"] == "month_to_month").astype(int) * data["num_complaints"]

    for col in skewed_cols:
        data["log_" + col] = np.log(data[col] + 1)

    return data


def model_feature_names(pipeline):
    ohe = pipeline.named_transformers["categorical"].named_steps["ohe"]
    return numeric_v2 + list(ohe.get_feature_names_out(category_v2)) + binary_v2


def to_model_features(data_v2, pipeline):
    return pd.DataFrame(pipeline.transform(data_v2), columns=model_feature_names(pipeline), index=data_v2.index)
