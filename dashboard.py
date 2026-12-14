from pathlib import Path
from src.feature_engineering import FEATURE_COLUMNS

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from sqlalchemy import text
from src.database import get_engine


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

API = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="GNSS Signal Intelligence",
    page_icon="🛰️",
    layout="wide"
)

st.title("GNSS Signal Intelligence")

st.caption(
    "Receiver telemetry analysis and experimental "
    "ML/DL interference scenario classification"
)


@st.cache_data(ttl=60)
def query_database(query):

    engine = get_engine()

    try:
        with engine.connect() as conn:
            return pd.read_sql(text(query), conn)
    finally:
        engine.dispose()


@st.cache_data
def load_features():

    features = pd.read_csv(
        DATA / "ml_features.csv"
    )

    metadata = pd.read_csv(
        DATA / "window_metadata.csv"
    )

    sequences = np.load(
        DATA / "dl_sequences.npy"
    )

    splits = np.load(
        DATA / "split_indices.npz"
    )

    return (
        features,
        metadata,
        sequences,
        splits["test_idx"]
    )


try:
    health = requests.get(
        API + "/health", timeout=3
    ).json()

    api_online = health.get("status") == "healthy"

except requests.RequestException:
    api_online = False


st.sidebar.header("System status")

if api_online:
    st.sidebar.success("FastAPI connected")
else:
    st.sidebar.error("FastAPI offline")


page = st.sidebar.radio(
    "Navigation",
    [
        "Mission overview",
        "Signal explorer",
        "Model performance",
        "Interference inference"
    ]
)


if page == "Mission overview":

    summary = query_database("""
        SELECT
            label,
            COUNT(*) AS observations,
            COUNT(DISTINCT recording_id) AS recordings,
            COUNT(DISTINCT group_id) AS scenarios
        FROM gnss_observations
        GROUP BY label
        ORDER BY observations DESC
    """)

    windows = query_database("""
        SELECT label, COUNT(*) AS windows
        FROM window_metadata
        GROUP BY label
    """)

    a, b, c, d = st.columns(4)

    a.metric(
        "GNSS observations",
        f"{summary['observations'].sum():,}"
    )

    b.metric(
        "Recordings",
        int(summary["recordings"].sum())
    )

    c.metric(
        "Scenario groups",
        int(summary["scenarios"].sum())
    )

    d.metric(
        "Feature windows",
        f"{windows['windows'].sum():,}"
    )

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            px.pie(
                summary,
                names="label",
                values="observations",
                hole=0.45,
                title="Interference scenario distribution"
            ),
            use_container_width=True
        )

    with right:

        st.plotly_chart(
            px.bar(
                windows,
                x="label",
                y="windows",
                color="label",
                title="ML and DL feature windows"
            ),
            use_container_width=True
        )

    st.subheader("Dataset inventory")

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Experimental findings")

    st.write(
        "The dataset contains four interference "
        "scenario categories. Models are evaluated "
        "using independent scenario groups rather "
        "than randomly divided windows."
    )

    st.warning(
        "Research prototype. No verified normal-signal "
        "class is available. Not intended for operational "
        "navigation or safety-critical decisions."
    )


elif page == "Signal explorer":

    st.header("GNSS receiver telemetry")

    df = query_database("""
        SELECT
            recording_id,
            time,
            label,
            "agcCnt_01",
            "agcCnt_02",
            "noisePerMS_01",
            "noisePerMS_02",
            "jamInd_01",
            "jamInd_02",
            "numSV",
            "hAcc"
        FROM gnss_observations
        ORDER BY recording_id, time
    """)

    label = st.selectbox(
        "Interference scenario",
        sorted(df["label"].unique())
    )

    filtered = df[df["label"] == label]

    recording = st.selectbox(
        "Recording",
        filtered["recording_id"].unique()
    )

    filtered = filtered[
        filtered["recording_id"] == recording
    ]

    channels = st.multiselect(
        "Receiver measurements",
        [
            "agcCnt_01",
            "agcCnt_02",
            "noisePerMS_01",
            "noisePerMS_02",
            "jamInd_01",
            "jamInd_02",
            "numSV",
            "hAcc"
        ],
        default=[
            "agcCnt_01",
            "agcCnt_02"
        ]
    )

    for channel in channels:

        st.plotly_chart(
            px.line(
                filtered,
                x="time",
                y=channel,
                title=channel
            ),
            use_container_width=True
        )

    st.caption(
        "These are receiver telemetry measurements, "
        "not raw RF waveform samples."
    )

    st.dataframe(
        filtered,
        use_container_width=True
    )


elif page == "Model performance":

    st.header("ML and DL evaluation")

    comparison = pd.read_csv(
        REPORTS / "model_comparison.csv"
    )

    validation = pd.read_csv(
        REPORTS / "ml_validation_results.csv"
    )

    for index, row in comparison.iterrows():

        if row["model"] in validation["model"].values:

            comparison.loc[
                index, "validation_macro_f1"
            ] = validation.loc[
                validation["model"] == row["model"],
                "macro_f1"
            ].iloc[0]

    metrics = comparison.melt(
        id_vars="model",
        value_vars=[
            "accuracy",
            "balanced_accuracy",
            "macro_f1"
        ],
        var_name="metric",
        value_name="score"
    )

    st.plotly_chart(
        px.bar(
            metrics,
            x="metric",
            y="score",
            color="model",
            barmode="group",
            title="Held-out scenario evaluation",
            range_y=[0, 1]
        ),
        use_container_width=True
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Confusion matrices")

    st.image(
        str(REPORTS / "confusion_matrices.png")
    )

    st.subheader("CNN training curves")

    st.image(
        str(REPORTS / "cnn_training_curves.png")
    )


elif page == "Interference inference":

    st.header("Interactive interference classification")

    if not api_online:
        st.error("Start the FastAPI inference service.")
        st.stop()

    features, metadata, sequences, test_indices = (
        load_features()
    )

    selected = st.selectbox(
        "Select a held-out test window",
        test_indices.tolist(),
        format_func=lambda idx: (
            f"Window "
            f"{metadata.iloc[idx]['window_id']}"
        )
    )

    st.info(
        f"Actual scenario: "
        f"{metadata.iloc[selected]['label']}"
    )

    st.caption(
        f"Recording: "
        f"{metadata.iloc[selected]['recording_id']}"
    )

    model = st.selectbox(
        "Classification model",
        ["Gradient Boosting", "1D CNN"]
    )

    sequence = sequences[selected]

    telemetry = pd.DataFrame(
        sequence,
        columns=FEATURE_COLUMNS
    )

    selected_channels = st.multiselect(
        "Select measurement channels",
        FEATURE_COLUMNS,
        default=FEATURE_COLUMNS[:4]
    )

    if selected_channels:

        telemetry_long = (
            telemetry[selected_channels]
            .rename_axis("Time step")
            .reset_index()
            .melt(
                id_vars="Time step",
                var_name="Measurement",
                value_name="Value"
            )
        )

        fig = px.line(
            telemetry_long,
            x="Time step",
            y="Value",
            color="Measurement",
            facet_row="Measurement",
            title="Receiver telemetry — selected window"
        )

        fig.update_yaxes(matches=None)

        fig.update_layout(
            height=max(
                350,
                180 * len(selected_channels)
            ),
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
    if st.button(
        "Classify interference",
        type="primary"
    ):

        try:

            if model == "Gradient Boosting":

                columns = requests.get(
                    API + "/features",
                    timeout=10
                ).json()["features"]

                payload = {
                    "features": {
                        c: float(
                            features.iloc[selected][c]
                        )
                        for c in columns
                    }
                }

                endpoint = "/predict/ml"

            else:

                payload = {
                    "sequence": sequence.tolist()
                }

                endpoint = "/predict/dl"

            response = requests.post(
                API + endpoint,
                json=payload,
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

            a, b = st.columns(2)

            a.metric(
                "Predicted scenario",
                result["prediction"]
            )

            b.metric(
                "Model confidence",
                f"{result['confidence']:.2%}"
            )

            actual = metadata.iloc[selected]["label"]

            if result["prediction"] == actual:
                st.success("Correct classification")
            else:
                st.warning("Incorrect classification")

            probabilities = pd.DataFrame({
                "class": list(
                    result["probabilities"].keys()
                ),
                "probability": list(
                    result["probabilities"].values()
                )
            })

            st.plotly_chart(
                px.bar(
                    probabilities,
                    x="class",
                    y="probability",
                    color="class",
                    range_y=[0, 1],
                    title="Class probability estimates"
                ),
                use_container_width=True
            )

        except requests.RequestException as exc:

            st.error(f"Inference failed: {exc}")


st.sidebar.divider()

st.sidebar.caption(
    "GNSS Signal Intelligence · Research prototype"
)
