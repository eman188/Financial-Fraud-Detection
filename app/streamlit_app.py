"""Local Streamlit decision-support interface for Xente fraud screening."""

from __future__ import annotations

import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.fraud_detection import (
    RAW_INPUT_COLUMNS,
    TARGET_COLUMN,
    predict_transaction,
    score_transactions,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "final_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_ROWS = 100_000

st.set_page_config(
    page_title="Fraud Review | Xente Transactions",
    page_icon="🛡️",
    layout="wide",
)
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #f3f6fa; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppDeployButton"] { display: none; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .block-container { max-width: 1180px; padding-top: 1.4rem; padding-bottom: 3rem; }
    .hero { padding: 1.5rem 1.8rem; border-radius: 18px;
      background: linear-gradient(120deg, #10263f 0%, #173d5b 70%, #126e78 100%);
      color: #f7fbff; margin-bottom: 1.2rem; }
    .hero .eyebrow { color: #8ee3d1; font-size: .76rem; font-weight: 700; letter-spacing: .12em; }
    .hero h1 { color: white; margin: .35rem 0 .25rem 0; font-size: 2rem; }
    .hero p { color: #d6e5ef; margin: 0; font-size: 1rem; }
    .note { color: #536579; font-size: .88rem; }
    .schema-note { margin: -.2rem 0 1rem; padding: .65rem .85rem; background: #e7f5f5;
      border-left: 4px solid #137c82; border-radius: 6px; color: #234857; }
    [data-testid="stMetric"] { background: white; padding: .9rem 1rem;
      border: 1px solid #e2e9f0; border-radius: 12px;
      box-shadow: 0 2px 8px rgba(15, 35, 55, .04); }
    [data-testid="stForm"] { background: white; border: 1px solid #e2e9f0;
      border-radius: 14px; padding: 1rem; }
    div[data-testid="stTabs"] button { font-weight: 650; }
    div[data-testid="stTabs"] button[aria-selected="true"] { color: #116e75; }
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: #137c82; }
    </style>
    <div class="hero">
      <div class="eyebrow">TRANSACTION RISK WORKBENCH</div>
      <h1>Fraud review</h1>
      <p>Enter 8 source fields; the timestamp creates 5 calendar features, giving the model 12 inputs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def transaction_template() -> pd.DataFrame:
    return pd.DataFrame(
        [{
            "ProviderId": "ProviderId_3",
            "ProductId": "ProductId_15",
            "ProductCategory": "financial_services",
            "ChannelId": "ChannelId_3",
            "Amount": 1000.0,
            "Value": 1000.0,
            "PricingStrategy": 2,
            "TransactionStartTime": "2019-01-15T12:00:00Z",
        }],
        columns=list(RAW_INPUT_COLUMNS),
    )


def parse_pricing_strategy(value: str):
    try:
        number = float(value)
    except ValueError:
        return value.strip()
    return int(number) if number.is_integer() else number


def render_prediction(label: int, score: float, threshold: float):
    with st.container(border=True):
        score_col, decision_col, threshold_col = st.columns([1, 1.25, 1])
        score_col.metric("Model score · uncalibrated", f"{score:.3f}")
        if label:
            decision_col.error("Flag for review")
            decision_col.caption("Send to an analyst; do not block automatically.")
        else:
            decision_col.success("Below review threshold")
            decision_col.caption("The model did not flag this transaction.")
        threshold_col.metric("Review threshold", f"{threshold:.2f}")
        st.caption(
            "The displayed score is a ranking score, not a reliable probability of fraud. "
            "The threshold was selected on validation data."
        )


if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.warning("The local model has not been trained yet.")
    st.code("python -m src.run_experiments --data data/training.csv", language="bash")
    st.stop()

model, metadata = load_bundle()

with st.sidebar:
    st.subheader("Decision settings")
    default_threshold = float(metadata["threshold"])
    threshold = st.slider(
        "Review threshold",
        min_value=0.05,
        max_value=0.95,
        value=min(0.95, max(0.05, default_threshold)),
        step=0.05,
        help="Changing this affects the review decision, not the saved model score.",
    )
    st.caption(
        f"Validation cost assumption: one missed fraud = "
        f"{metadata['false_negative_cost']:.0f} manual reviews."
    )
    st.divider()
    st.caption("Historical training data: 2018–2019 · 0.20% fraud prevalence")

single_tab, batch_tab = st.tabs(["Single transaction", "Upload a CSV"])

with single_tab:
    st.markdown("#### Enter transaction fields")
    st.markdown(
        '<div class="note">Category fields accept new values; they are not limited to training-set choices.</div>',
        unsafe_allow_html=True,
    )
    with st.form("single-transaction", border=False):
        left, right = st.columns(2)
        with left:
            provider = st.text_input("ProviderId", value="ProviderId_3")
            product = st.text_input("ProductId", value="ProductId_15")
            category = st.text_input("ProductCategory", value="financial_services")
            channel = st.text_input("ChannelId", value="ChannelId_3")
        with right:
            amount = st.number_input("Amount (signed)", value=1000.0, step=100.0)
            value = st.number_input("Value", min_value=0.0, value=1000.0, step=100.0)
            pricing = st.text_input("PricingStrategy", value="2")
            transaction_time = st.datetime_input(
                "Transaction start time (UTC)",
                value=datetime(2019, 1, 15, 12, 0),
                min_value=datetime(2018, 1, 1),
                max_value=datetime(2035, 12, 31),
                help="The value is interpreted as UTC.",
            )
        submitted = st.form_submit_button(
            "Score transaction", type="primary", use_container_width=True
        )

    if submitted:
        row = pd.DataFrame(
            [{
                "ProviderId": provider.strip(),
                "ProductId": product.strip(),
                "ProductCategory": category.strip(),
                "ChannelId": channel.strip(),
                "Amount": amount,
                "Value": value,
                "PricingStrategy": parse_pricing_strategy(pricing),
                "TransactionStartTime": pd.Timestamp(transaction_time).isoformat(),
            }]
        )
        try:
            label, score = predict_transaction(
                model, row, features=metadata["features"], threshold=threshold
            )
        except (KeyError, ValueError) as error:
            st.error(f"Could not score this transaction: {error}")
        else:
            render_prediction(label, score, threshold)

with batch_tab:
    st.markdown("#### Score your own transaction file")
    st.write(
        "Upload a CSV with one transaction per row. Extra columns are preserved in the output "
        "but are not used as model inputs. The file is processed locally and is not saved."
    )
    st.caption("Required columns: " + ", ".join(RAW_INPUT_COLUMNS))
    st.caption(
        "These 8 raw columns are transformed into 12 model inputs; "
        "TransactionStartTime supplies Hour, DayOfWeek, DayOfMonth, Month, and IsWeekend."
    )
    st.download_button(
        "Download CSV template",
        data=transaction_template().to_csv(index=False).encode("utf-8"),
        file_name="transaction_template.csv",
        mime="text/csv",
        key="download-template",
    )
    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="transaction-csv",
        max_upload_size=10,
    )

    if uploaded is not None:
        if uploaded.size > MAX_UPLOAD_BYTES:
            st.error("This demo accepts files up to 10 MB.")
        else:
            try:
                batch = pd.read_csv(BytesIO(uploaded.getvalue()))
                if len(batch) > MAX_ROWS:
                    raise ValueError(f"Upload no more than {MAX_ROWS:,} rows at a time.")
                scored = score_transactions(
                    model, batch, features=metadata["features"], threshold=threshold
                )
            except (
                ValueError,
                KeyError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
                UnicodeDecodeError,
            ) as error:
                st.error(f"Could not score this CSV: {error}")
            else:
                output = batch.copy()
                output["FraudScore"] = scored["risk_score"].to_numpy()
                output["ReviewDecision"] = scored["decision"].to_numpy()
                flagged_count = int((scored["decision"] == "Review").sum())
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric("Rows scored", f"{len(output):,}")
                metric_col2.metric("Flagged for review", f"{flagged_count:,}")
                metric_col3.metric("Threshold", f"{threshold:.2f}")
                st.dataframe(output, use_container_width=True, hide_index=True)

                if TARGET_COLUMN in batch.columns:
                    labels = pd.to_numeric(batch[TARGET_COLUMN], errors="coerce")
                    if labels.notna().all() and set(labels.unique()).issubset({0, 1}):
                        st.warning(
                            "Evaluation is valid only for labeled data independent of training/model selection. "
                            "Scores on training data are optimistic."
                        )
                        predicted = (scored["risk_score"].to_numpy() >= threshold).astype(int)
                        p_col, r_col, f_col = st.columns(3)
                        p_col.metric(
                            "Precision",
                            f"{precision_score(labels, predicted, zero_division=0):.3f}",
                        )
                        r_col.metric(
                            "Recall",
                            f"{recall_score(labels, predicted, zero_division=0):.3f}",
                        )
                        f_col.metric(
                            "F1", f"{f1_score(labels, predicted, zero_division=0):.3f}"
                        )
                        if labels.nunique() == 2:
                            ap = average_precision_score(labels, scored["risk_score"])
                            st.caption(f"Average precision: {ap:.3f}")

                st.download_button(
                    "Download scored CSV",
                    data=output.to_csv(index=False).encode("utf-8"),
                    file_name="scored_transactions.csv",
                    mime="text/csv",
                    key="download-scored-results",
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
