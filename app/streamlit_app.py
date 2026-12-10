"""Local Streamlit decision-support interface for Xente fraud screening."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.fraud_detection import predict_transaction

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "final_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(page_title="Transaction Fraud Decision Support", page_icon="🛡️", layout="centered")
st.title("Transaction Fraud Decision Support")
st.caption("Educational decision-support prototype — not an autonomous blocking system.")


@st.cache_resource
def load_bundle():
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.warning("The local model has not been trained yet.")
    st.code("python -m src.run_experiments --data data/training.csv", language="bash")
    st.stop()

model, metadata = load_bundle()

with st.form("transaction-form"):
    st.subheader("Transaction details")
    left, right = st.columns(2)
    with left:
        provider = st.selectbox("Provider", [f"ProviderId_{i}" for i in range(1, 7)])
        product = st.selectbox(
            "Product",
            [
                "ProductId_1", "ProductId_2", "ProductId_3", "ProductId_4",
                "ProductId_5", "ProductId_6", "ProductId_7", "ProductId_8",
                "ProductId_9", "ProductId_10", "ProductId_11", "ProductId_12",
                "ProductId_13", "ProductId_14", "ProductId_15", "ProductId_16",
                "ProductId_19", "ProductId_20", "ProductId_21", "ProductId_22",
                "ProductId_23", "ProductId_24", "ProductId_27",
            ],
            index=5,
        )
        product_category = st.selectbox(
            "Product category",
            [
                "airtime", "financial_services", "utility_bill", "data_bundles",
                "tv", "ticket", "movies", "transport", "other",
            ],
        )
        channel = st.selectbox("Channel", ["ChannelId_1", "ChannelId_2", "ChannelId_3", "ChannelId_5"])
    with right:
        amount = st.number_input("Amount (can be negative)", value=1000.0, step=100.0)
        value = st.number_input("Transaction value (non-negative)", value=1000.0, min_value=0.0, step=100.0)
        strategy = st.selectbox("Pricing strategy", [0, 1, 2, 3, 4], index=2)
        transaction_time = st.datetime_input(
            "Transaction start time (UTC)",
            value=datetime(2019, 1, 15, 12, 0),
            min_value=datetime(2018, 1, 1),
            max_value=datetime(2035, 12, 31),
            help="Naive date/time input is interpreted as UTC, matching the model pipeline.",
        )

    threshold_default = float(metadata["threshold"])
    threshold = st.slider(
        "Decision threshold (change for a what-if analysis)",
        min_value=0.05,
        max_value=0.95,
        value=min(0.95, max(0.05, threshold_default)),
        step=0.05,
        help="Selected from a validation set with an explicit false-negative/false-positive cost ratio.",
    )
    submitted = st.form_submit_button("Estimate fraud risk", type="primary")

if submitted:
    transaction = pd.DataFrame(
        [
            {
                "ProviderId": provider,
                "ProductId": product,
                "ProductCategory": product_category,
                "ChannelId": channel,
                "Amount": amount,
                "Value": value,
                "PricingStrategy": strategy,
                "TransactionStartTime": pd.Timestamp(transaction_time).isoformat(),
            }
        ]
    )
    try:
        label, score = predict_transaction(
            model,
            transaction,
            features=metadata["features"],
            threshold=threshold,
        )
    except (ValueError, KeyError) as error:
        st.error(f"Could not evaluate this transaction: {error}")
    else:
        st.metric("Model score (not calibrated)", f"{score:.3f}")
        st.caption(
            "This is an uncalibrated model score, not a trustworthy probability of fraud. "
            "It is useful for ranking/review only."
        )
        if label:
            st.error("Flag for human review — do not automatically block based on this prototype.")
        else:
            st.success("Below the selected review threshold.")
        st.write(
            f"Decision threshold: **{threshold:.2f}** · "
            f"False-negative cost used during validation: **{metadata['false_negative_cost']:.0f}×** "
            "the false-positive cost."
        )

with st.expander("Limitations and responsible use"):
    st.markdown(
        """
        - Training data are historical Xente challenge transactions from 2018–2019; current fraud patterns may differ.
        - Only 193 of 95,662 transactions are labeled fraudulent (about 0.20%). Metrics and threshold estimates therefore have substantial uncertainty.
        - The displayed score has not been calibrated and must not be interpreted as a probability.
        - The threshold is a human-review aid. False positives can burden customers; false negatives can cause financial loss.
        - The input data are incomplete proxies for real transaction context; no identity or account history is used.
        - Monitor drift, review disputed cases, and revalidate on a newer chronologically separated dataset before any operational use.
        """
    )
