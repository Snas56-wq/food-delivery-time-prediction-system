"""Optional local Streamlit interface for the trained regression model.
This application is for a local project demonstration; deployment is not required.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_delivery_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(page_title="Smart Food Delivery Time Prediction", page_icon="🍔", layout="centered")
st.title("🍔 Smart Food Delivery Time Prediction")
st.write(
    "Enter delivery conditions to estimate the delivery duration using the best-performing "
    "regression model trained in this project."
)
st.caption("Academic Machine Learning project · Local demonstration only")

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.warning("The trained model is not available yet.")
    st.code("python download_dataset.py\npython train_model.py", language="bash")
    st.stop()


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


model, metadata = load_artifacts()
labels = {
    "distance_km": "Delivery distance (km)",
    "Delivery_person_Age": "Delivery partner age (years)",
    "Delivery_person_Ratings": "Delivery partner rating (1–5)",
    "Vehicle_condition": "Vehicle condition (dataset scale)",
    "multiple_deliveries": "Additional deliveries handled together",
    "order_hour": "Order hour (0–23)",
    "Weather_conditions": "Weather condition",
    "Road_traffic_density": "Road traffic density",
    "Type_of_order": "Order category",
    "Type_of_vehicle": "Vehicle type",
    "Festival": "Festival day",
    "City": "City category",
}

st.subheader("Delivery information")
values = {}
with st.form("prediction_form"):
    for feature in metadata["numeric_features"]:
        summary = metadata["numeric_summary"].get(feature, {})
        minimum = float(summary.get("min", 0))
        maximum = float(summary.get("max", max(minimum + 1, 100)))
        default = float(summary.get("median", minimum))
        if maximum <= minimum:
            maximum = minimum + 1.0
        default = min(max(default, minimum), maximum)
        step = 0.1 if feature in {"distance_km", "Delivery_person_Ratings"} else 1.0
        values[feature] = st.number_input(
            labels.get(feature, feature), min_value=minimum, max_value=maximum,
            value=default, step=step, help="Input range is based on the training dataset."
        )

    for feature in metadata["categorical_features"]:
        options = metadata["categorical_options"].get(feature, []) or ["Unknown"]
        values[feature] = st.selectbox(labels.get(feature, feature), options=options)

    submitted = st.form_submit_button("Estimate delivery time", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([values], columns=metadata["feature_columns"])
    estimate = max(0.0, float(model.predict(row)[0]))
    st.success(f"Estimated delivery duration: **{estimate:.1f} minutes**")
    st.info("This is an estimate from historical records, not a live tracking result or guaranteed arrival time.")

with st.expander("Model information"):
    st.write(f"**Selected algorithm:** {metadata.get('best_model', 'Not available')}")
    st.write(f"**Training records used:** {metadata.get('dataset_rows_used', 'Not available'):,}")
    st.write("**Prediction target:** Total delivery duration in minutes.")
    st.write("The dataset does not contain live traffic, live weather, food preparation time or courier experience in years.")
