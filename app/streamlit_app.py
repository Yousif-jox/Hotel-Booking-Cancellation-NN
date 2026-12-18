"""Interactive Streamlit live demo for the frozen hotel-cancellation model.

Usage:
    streamlit run app/streamlit_app.py

Requires local generated artifacts (not committed to Git):
    models/week12/deep_adam_1e4.keras
    experiments/week12/data/preprocessor.joblib
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import HotelCancellationPredictor

DEFAULT_MODEL = ROOT / "models" / "week12" / "deep_adam_1e4.keras"
DEFAULT_PREPROCESSOR = ROOT / "experiments" / "week12" / "data" / "preprocessor.joblib"
SUCCESS_SAMPLE = ROOT / "app" / "samples" / "unseen_success.csv"
FAILURE_SAMPLE = ROOT / "app" / "samples" / "failure_case.csv"

st.set_page_config(
    page_title="Hotel Booking Cancellation Predictor",
    page_icon="🏨",
    layout="wide",
)


@st.cache_resource
def load_predictor(model_path: str, preprocessor_path: str, threshold: float) -> HotelCancellationPredictor:
    return HotelCancellationPredictor(
        model_path=model_path,
        preprocessor_path=preprocessor_path,
        threshold=threshold,
    )


def score_dataframe(predictor: HotelCancellationPredictor, df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    preds = predictor.predict(df)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    probs = preds["cancellation_probability"].to_numpy()
    labels = preds["predicted_is_canceled"].to_numpy()
    preds["confidence"] = np.where(labels == 1, probs, 1.0 - probs)
    return preds, elapsed_ms


st.title("🏨 Hotel Booking Cancellation Predictor")
st.caption(
    "AIE231 – Neural Networks (AIU)  |  Frozen model: `deep_adam_1e4` "
    "(128–64–32 MLP, 122,625 params, sealed test F1 = 0.7943, ROC-AUC = 0.9298)"
)

with st.sidebar:
    st.header("Model Settings")
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05)
    if DEFAULT_MODEL.exists():
        size_mb = DEFAULT_MODEL.stat().st_size / (1024 * 1024)
        st.metric("Model size on disk", f"{size_mb:.2f} MB")
    else:
        st.error(f"Missing model: `{DEFAULT_MODEL.relative_to(ROOT)}`")
    if not DEFAULT_PREPROCESSOR.exists():
        st.error(f"Missing preprocessor: `{DEFAULT_PREPROCESSOR.relative_to(ROOT)}`")
    st.markdown("---")
    st.markdown(
        "**Leakage policy:** only 24 booking-creation features are accepted. "
        "Target and post-booking fields are rejected at runtime."
    )

if not DEFAULT_MODEL.exists() or not DEFAULT_PREPROCESSOR.exists():
    st.warning(
        "Generate local artifacts first:\n"
        "1. `python -m src.data_nn --data data/raw/hotel_bookings.csv --output experiments/week12/data`\n"
        "2. Place or train `models/week12/deep_adam_1e4.keras`."
    )
    st.stop()

predictor = load_predictor(str(DEFAULT_MODEL), str(DEFAULT_PREPROCESSOR), threshold)

tab_samples, tab_custom, tab_csv = st.tabs([
    "1. Unseen Samples & Failure Case",
    "2. Live Custom Booking",
    "3. Upload Raw CSV",
])

with tab_samples:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("✅ Unseen Success Samples")
        st.write("Three held-out test rows predicted accurately by the frozen model.")
        if st.button("Run unseen_success.csv", use_container_width=True):
            df_ok = pd.read_csv(SUCCESS_SAMPLE)
            preds, ms = score_dataframe(predictor, df_ok)
            display = pd.concat(
                [df_ok[["hotel", "lead_time", "deposit_type", "market_segment", "adr"]],
                 preds[["predicted_label", "cancellation_probability", "confidence"]].round(4)],
                axis=1,
            )
            st.dataframe(display, use_container_width=True)
            st.success(f"Scored {len(df_ok)} rows in {ms:.1f} ms")

    with col_b:
        st.subheader("⚠️ Documented Failure Case")
        st.write(
            "Two extreme misclassifications from error analysis: "
            "row **12144** (stayed, true=0) and row **16261** (canceled, true=1)."
        )
        if st.button("Run failure_case.csv", use_container_width=True):
            df_fail = pd.read_csv(FAILURE_SAMPLE)
            preds, ms = score_dataframe(predictor, df_fail)
            display = pd.concat(
                [
                    pd.DataFrame({"actual_label": ["not_canceled (0)", "canceled (1)"]}),
                    df_fail[["hotel", "lead_time", "deposit_type", "market_segment", "adr"]],
                    preds[["predicted_label", "cancellation_probability", "confidence"]].round(4),
                ],
                axis=1,
            )
            st.dataframe(display, use_container_width=True)
            st.error(
                "Honest failure demo: both mistakes occur on ambiguous **No Deposit** bookings "
                "using booking-creation features only — showing why human staff must stay in the loop."
            )
            st.caption(f"Scored {len(df_fail)} rows in {ms:.1f} ms")

with tab_custom:
    st.subheader("Score a Custom Unseen Booking Live")
    with st.form("custom_booking"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            hotel = st.selectbox("hotel", ["City Hotel", "Resort Hotel"])
            lead_time = st.number_input("lead_time (days)", 0, 700, 45)
            arrival_date_year = st.selectbox("arrival_date_year", [2015, 2016, 2017], index=2)
            arrival_date_month = st.selectbox(
                "arrival_date_month",
                ["January", "February", "March", "April", "May", "June",
                 "July", "August", "September", "October", "November", "December"],
                index=6,
            )
            arrival_date_week_number = st.number_input("arrival_date_week_number", 1, 53, 28)
            arrival_date_day_of_month = st.number_input("arrival_date_day_of_month", 1, 31, 15)
        with c2:
            stays_in_weekend_nights = st.number_input("stays_in_weekend_nights", 0, 20, 1)
            stays_in_week_nights = st.number_input("stays_in_week_nights", 0, 50, 2)
            adults = st.number_input("adults", 0, 10, 2)
            children = st.number_input("children", 0, 10, 0)
            babies = st.number_input("babies", 0, 5, 0)
            meal = st.selectbox("meal", ["BB", "HB", "FB", "SC", "Undefined"])
        with c3:
            country = st.text_input("country (ISO3)", "PRT")
            market_segment = st.selectbox(
                "market_segment",
                ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"],
            )
            distribution_channel = st.selectbox(
                "distribution_channel", ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
            )
            is_repeated_guest = st.selectbox("is_repeated_guest", [0, 1])
            previous_cancellations = st.number_input("previous_cancellations", 0, 30, 0)
            previous_bookings_not_canceled = st.number_input("previous_bookings_not_canceled", 0, 100, 0)
        with c4:
            reserved_room_type = st.selectbox("reserved_room_type", ["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"])
            deposit_type = st.selectbox("deposit_type", ["No Deposit", "Non Refund", "Refundable"])
            agent = st.text_input("agent (ID or blank)", "9")
            company = st.text_input("company (ID or blank)", "")
            customer_type = st.selectbox("customer_type", ["Transient", "Transient-Party", "Contract", "Group"])
            adr = st.number_input("adr (avg daily rate)", 0.0, 1000.0, 105.0, step=5.0)

        submitted = st.form_submit_button("Predict Cancellation Risk", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "hotel": hotel,
            "lead_time": lead_time,
            "arrival_date_year": arrival_date_year,
            "arrival_date_month": arrival_date_month,
            "arrival_date_week_number": arrival_date_week_number,
            "arrival_date_day_of_month": arrival_date_day_of_month,
            "stays_in_weekend_nights": stays_in_weekend_nights,
            "stays_in_week_nights": stays_in_week_nights,
            "adults": adults,
            "children": float(children),
            "babies": babies,
            "meal": meal,
            "country": country.strip() or np.nan,
            "market_segment": market_segment,
            "distribution_channel": distribution_channel,
            "is_repeated_guest": is_repeated_guest,
            "previous_cancellations": previous_cancellations,
            "previous_bookings_not_canceled": previous_bookings_not_canceled,
            "reserved_room_type": reserved_room_type,
            "deposit_type": deposit_type,
            "agent": float(agent) if agent.strip().isdigit() else np.nan,
            "company": float(company) if company.strip().isdigit() else np.nan,
            "customer_type": customer_type,
            "adr": float(adr),
        }])
        preds, ms = score_dataframe(predictor, row)
        prob = float(preds.loc[0, "cancellation_probability"])
        label = str(preds.loc[0, "predicted_label"])
        conf = float(preds.loc[0, "confidence"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prediction", label.replace("_", " ").title())
        m2.metric("Cancellation Prob.", f"{prob:.2%}")
        m3.metric("Confidence", f"{conf:.2%}")
        m4.metric("Latency", f"{ms:.1f} ms")
        st.progress(min(max(prob, 0.0), 1.0))

with tab_csv:
    st.subheader("Batch-Score a Raw Booking CSV")
    uploaded = st.file_uploader("Upload CSV (24 allowed booking-creation columns)", type=["csv"])
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        try:
            preds, ms = score_dataframe(predictor, raw_df)
            combined = pd.concat([raw_df.reset_index(drop=True), preds.round(4)], axis=1)
            st.dataframe(combined, use_container_width=True)
            st.info(f"Scored {len(raw_df)} rows in {ms:.1f} ms ({ms / max(len(raw_df), 1):.1f} ms/row).")
        except ValueError as exc:
            st.error(f"Input rejected: {exc}")
