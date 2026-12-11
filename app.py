"""Streamlit dashboard for AirGuard AI predictions."""

import html
from io import BytesIO
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from airguard_ai.config import REPORT_DIR
from airguard_ai.data.data_loader import load_data
from airguard_ai.data.features import DATE_FEATURES, build_features
from airguard_ai.prediction.predict import load_model, predict, predict_csv


LOGGER = logging.getLogger(__name__)
METRICS_PATH = REPORT_DIR / "training_metrics.json"
MODEL_NAME = "AirGuard-AI-Classification"
METRIC_KEYS = {
    "Accuracy": "accuracy",
    "Weighted precision": "precision_weighted",
    "Weighted recall": "recall_weighted",
    "Weighted F1": "f1_weighted",
}
CLASS_COLORS = {
    "Good": "#22C55E",
    "Satisfactory": "#86EFAC",
    "Moderate": "#EAB308",
    "Poor": "#F97316",
    "Very Poor": "#EF4444",
    "Severe": "#7F1D1D",
}
CLASS_MESSAGES = {
    "Good": "Air quality is good; outdoor activity is generally suitable.",
    "Satisfactory": "Air quality is satisfactory; sensitive individuals may monitor conditions.",
    "Moderate": "Sensitive groups may consider limiting prolonged outdoor exertion.",
    "Poor": "Air quality is poor; consider reducing prolonged outdoor exertion.",
    "Very Poor": "Air quality is very poor; limit outdoor exposure where possible.",
    "Severe": "Air quality is severe; avoid outdoor exertion and follow local guidance.",
}


@st.cache_resource
def get_model() -> Any:
    """Load and cache the configured fitted prediction pipeline."""
    return load_model()


@st.cache_data
def load_default_features() -> pd.DataFrame:
    """Build feature values from the actual raw dataset for UI defaults."""
    raw_data = load_data()
    features, _ = build_features(raw_data)
    return features


@st.cache_data
def load_training_metrics() -> dict[str, Any]:
    """Read the recorded holdout metrics for the sidebar and model details."""
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(f"Training metrics report not found: {METRICS_PATH}")

    with METRICS_PATH.open("r", encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)

    missing = [key for key in METRIC_KEYS.values() if key not in metrics]
    if missing:
        raise ValueError(f"Metrics report is missing values: {missing}")
    return metrics


def _dataset_defaults(
    model: Any,
    feature_data: pd.DataFrame,
) -> tuple[dict[str, float | str], dict[str, list[str]]]:
    """Calculate numeric defaults and categorical choices from raw data."""
    expected_columns = list(model.feature_names_in_)
    missing_columns = [
        column for column in expected_columns if column not in feature_data.columns
    ]
    if missing_columns:
        raise ValueError(
            "The raw dataset is missing model feature(s): "
            f"{missing_columns}"
        )

    preprocessor = model.named_steps.get("preprocessor")
    if preprocessor is None:
        raise ValueError("The saved model does not contain its fitted preprocessor.")

    numeric_columns: set[str] = set()
    categorical_columns: set[str] = set()
    for name, _, columns in preprocessor.transformers_:
        if name == "numeric":
            numeric_columns.update(columns)
        elif name == "categorical":
            categorical_columns.update(columns)

    defaults: dict[str, float | str] = {}
    choices: dict[str, list[str]] = {}
    for column in expected_columns:
        if column in numeric_columns:
            values = pd.to_numeric(feature_data[column], errors="coerce").dropna()
            if values.empty:
                raise ValueError(
                    f"No numeric values in the raw dataset for '{column}'."
                )
            defaults[column] = float(values.median())
        elif column in categorical_columns:
            values = feature_data[column].dropna().astype(str)
            if values.empty:
                raise ValueError(
                    f"No categorical values in the raw dataset for '{column}'."
                )
            choices[column] = sorted(values.unique().tolist())
            defaults[column] = str(values.mode().iloc[0])
        else:
            raise ValueError(
                f"Feature '{column}' is not covered by the saved preprocessor."
            )

    if all(column in expected_columns for column in DATE_FEATURES):
        observed_dates = feature_data.loc[:, list(DATE_FEATURES)].dropna()
        if not observed_dates.empty:
            common_date = observed_dates.value_counts().index[0]
            for column, value in zip(DATE_FEATURES, common_date):
                defaults[column] = float(value)

    return defaults, choices


def _apply_styles() -> None:
    """Add lightweight polish on top of the configured dark theme."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.8rem; padding-bottom: 3rem; }
        .hero {
            padding: 2rem 2.2rem;
            border: 1px solid rgba(147, 197, 197, 0.24);
            border-radius: 22px;
            background: linear-gradient(115deg, #12303A 0%, #0E5964 52%, #0E7C86 100%);
            box-shadow: 0 16px 42px rgba(0, 0, 0, 0.20);
            margin-bottom: 1.5rem;
        }
        .hero h1 { margin: 0; font-size: clamp(2.2rem, 5vw, 3.2rem); }
        .hero p { margin: .55rem 0 0; color: #D7ECEC; font-size: 1.08rem; }
        .result-card {
            border-radius: 18px;
            border: 1px solid rgba(234, 244, 244, 0.12);
            border-left: 8px solid var(--class-color);
            background: linear-gradient(120deg, #12303A, #102831);
            padding: 1.35rem 1.6rem;
            margin: .6rem 0 1.2rem;
        }
        .result-label { color: #B9D2D5; font-size: .9rem; letter-spacing: .08em; text-transform: uppercase; }
        .result-class { color: var(--class-color); font-size: 2.1rem; font-weight: 750; margin: .18rem 0; }
        .result-message { color: #EAF4F4; margin: 0; }
        div.stButton > button[kind="primary"],
        div.stFormSubmitButton > button[kind="primary"] {
            min-height: 2.9rem;
            font-weight: 700;
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _probability_figure(
    probabilities: dict[str, float],
    class_names: list[str],
) -> go.Figure:
    """Create a horizontal chart in the classifier's class order."""
    names = [name for name in class_names if name in probabilities]
    values = [probabilities[name] for name in names]
    colors = [CLASS_COLORS.get(name, "#0E7C86") for name in names]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{value:.1%}" for value in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.update_layout(
        height=max(250, 48 * len(names)),
        margin=dict(l=8, r=34, t=12, b=12),
        xaxis=dict(title=None, range=[0, 1], tickformat=".0%", gridcolor="#29434A"),
        yaxis=dict(title=None, autorange="reversed"),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#EAF4F4"),
    )
    return figure


def _render_metrics(metrics: dict[str, Any] | None) -> None:
    """Display the metrics available in the saved training report."""
    if metrics is None:
        st.warning("Training metrics are unavailable; check the reports directory.")
        return

    columns = st.columns(4)
    for column, (label, key) in zip(columns, METRIC_KEYS.items()):
        column.metric(label, f"{float(metrics[key]):.1%}")


def _render_sidebar(metrics: dict[str, Any] | None) -> None:
    """Show project information and recorded metrics in the sidebar."""
    with st.sidebar:
        st.markdown("## AirGuard AI")
        st.caption("Predictive air-pollution intelligence")
        st.markdown(f"**Registered model**  \n`{MODEL_NAME}`")
        st.markdown("**Holdout metrics**")
        if metrics is None:
            st.warning("Metrics report is unavailable.")
        else:
            for label, key in METRIC_KEYS.items():
                st.metric(label, f"{float(metrics[key]):.1%}")

        st.divider()
        st.markdown("**Quick start**")
        st.caption(
            "Use Single prediction to enter one observation. "
            "Use Batch prediction to upload a CSV with the trained feature columns."
        )
        st.caption("Defaults and City choices are derived from the project dataset.")


def _render_single_prediction(
    model: Any,
    feature_data: pd.DataFrame,
    defaults: dict[str, float | str],
    categorical_choices: dict[str, list[str]],
) -> None:
    """Render the feature form and single-record result."""
    st.markdown("### Air-quality estimate")
    st.caption("Enter the pollutant readings and location for one observation.")

    with st.container(border=True):
        with st.form("single_prediction"):
            columns = st.columns(2, gap="large")
            sample: dict[str, Any] = {}
            for index, (feature, default) in enumerate(defaults.items()):
                with columns[index % 2]:
                    if feature in categorical_choices:
                        options = categorical_choices[feature]
                        sample[feature] = st.selectbox(
                            feature,
                            options=options,
                            index=options.index(str(default)),
                            key=f"single-{feature}",
                        )
                        continue

                    values = pd.to_numeric(feature_data[feature], errors="coerce").dropna()
                    lower = float(values.min())
                    upper = float(values.max())
                    if feature == "month":
                        lower, upper = 1.0, 12.0
                    elif feature == "day":
                        lower, upper = 1.0, 31.0

                    if feature in DATE_FEATURES:
                        sample[feature] = st.number_input(
                            feature,
                            min_value=int(lower),
                            max_value=int(upper),
                            value=int(default),
                            step=1,
                            format="%d",
                            key=f"single-{feature}",
                        )
                    else:
                        sample[feature] = st.number_input(
                            feature,
                            min_value=lower,
                            max_value=upper,
                            value=float(default),
                            step=0.1,
                            format="%.2f",
                            key=f"single-{feature}",
                        )

            submitted = st.form_submit_button(
                "Predict air quality",
                type="primary",
                width="stretch",
            )

    if not submitted:
        return

    try:
        result = predict(sample, model=model)
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        LOGGER.error("Single-record prediction failed: %s", error)
        st.error(f"Prediction failed: {error}")
        return

    predicted_class = str(result["predicted_class"])
    confidence = result.get("prediction_probability")
    class_color = CLASS_COLORS.get(predicted_class, "#0E7C86")
    safe_class = html.escape(predicted_class)
    health_message = html.escape(
        CLASS_MESSAGES.get(predicted_class, "Predicted class from the trained model.")
    )
    confidence_text = (
        f"{float(confidence):.1%}" if confidence is not None else "Unavailable"
    )
    st.markdown(
        f"""
        <div class="result-card" style="--class-color: {class_color};">
            <div class="result-label">Predicted air-quality class</div>
            <div class="result-class">{safe_class}</div>
            <p class="result-message">{health_message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.metric("Prediction confidence", confidence_text)

    if "class_probabilities" in result:
        st.markdown("#### Class probabilities")
        figure = _probability_figure(
            result["class_probabilities"],
            [str(label) for label in model.named_steps["classifier"].classes_],
        )
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def _style_prediction_classes(
    results: pd.DataFrame,
) -> Any:
    """Apply class-specific styling to the predicted class column."""
    def class_style(value: Any) -> str:
        color = CLASS_COLORS.get(str(value), "#0E7C86")
        return f"background-color: {color}; color: #0B1F26; font-weight: 700;"

    return results.style.map(class_style, subset=["predicted_class"])


def _render_batch_prediction(model: Any) -> None:
    """Render CSV upload, preview, progress, chart, and downloadable results."""
    st.markdown("### Score a group of observations")
    st.caption(
        "Upload a CSV with exactly the trained model's feature columns. "
        "The prediction pipeline validates the schema before scoring."
    )
    uploaded_file = st.file_uploader(
        "Choose a feature CSV",
        type=["csv"],
        key="batch-csv",
    )
    uploaded_bytes: bytes | None = None

    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        try:
            preview = pd.read_csv(BytesIO(uploaded_bytes))
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            st.error(f"Could not read the uploaded CSV: {error}")
        else:
            st.caption(f"Preview — {len(preview):,} rows, {len(preview.columns)} columns")
            st.dataframe(preview.head(8), width="stretch", hide_index=True)

    run_batch = st.button(
        "Run batch predictions",
        type="primary",
        disabled=uploaded_bytes is None,
        key="run-batch-predictions",
    )
    if run_batch and uploaded_bytes is not None:
        st.session_state.pop("batch_prediction_results", None)
        try:
            with st.spinner("Scoring records with the saved model..."):
                with tempfile.TemporaryDirectory(prefix="airguard-ai-") as directory:
                    csv_path = Path(directory) / "uploaded_features.csv"
                    csv_path.write_bytes(uploaded_bytes)
                    results = predict_csv(csv_path, model=model)
            st.session_state["batch_prediction_results"] = results
        except (
            FileNotFoundError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            UnicodeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as error:
            LOGGER.error("Batch prediction failed: %s", error)
            st.error(f"Batch prediction failed: {error}")

    results = st.session_state.get("batch_prediction_results")
    if not isinstance(results, pd.DataFrame):
        return

    st.markdown("#### Prediction results")
    st.dataframe(
        _style_prediction_classes(results),
        width="stretch",
        hide_index=True,
    )

    class_names = [
        str(label) for label in model.named_steps["classifier"].classes_
    ]
    distribution = (
        results["predicted_class"]
        .value_counts()
        .reindex(class_names, fill_value=0)
        .rename_axis("Air-quality class")
        .reset_index(name="Records")
    )
    chart = go.Figure(
        go.Bar(
            x=distribution["Air-quality class"],
            y=distribution["Records"],
            marker_color=[
                CLASS_COLORS.get(name, "#0E7C86")
                for name in distribution["Air-quality class"]
            ],
            text=distribution["Records"],
            textposition="outside",
        )
    )
    chart.update_layout(
        height=330,
        margin=dict(l=8, r=12, t=12, b=12),
        xaxis_title=None,
        yaxis_title="Records",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#EAF4F4"),
        yaxis=dict(gridcolor="#29434A"),
    )
    st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
    st.download_button(
        "Download predictions CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="airguard_predictions.csv",
        mime="text/csv",
        key="download-batch-predictions",
    )


def _render_about(model: Any, metrics: dict[str, Any] | None) -> None:
    """Explain the trained estimator, input schema, and recorded metrics."""
    st.markdown("### Model overview")
    classifier = model.named_steps.get("classifier")
    classifier_name = (
        classifier.__class__.__name__ if classifier is not None else "Classifier"
    )
    st.write(
        f"The `{MODEL_NAME}` model uses a fitted preprocessing pipeline and "
        f"a **{classifier_name}** classifier to predict the dataset's "
        "air-quality category."
    )

    st.markdown("#### Model inputs")
    feature_names = [str(name) for name in model.feature_names_in_]
    st.write(", ".join(f"`{name}`" for name in feature_names))

    if "AQI" not in feature_names and "AQI_Bucket" not in feature_names:
        st.info(
            "AQI and the target label are excluded from model inputs to prevent "
            "target leakage."
        )

    st.markdown("#### Recorded holdout metrics")
    _render_metrics(metrics)
    st.caption(f"Values are read from `{METRICS_PATH.relative_to(REPORT_DIR.parent)}`.")


def main() -> None:
    """Render the AirGuard AI dashboard."""
    st.set_page_config(
        page_title="AirGuard AI",
        page_icon="🍃",
        layout="wide",
    )
    _apply_styles()
    st.markdown(
        """
        <section class="hero">
            <h1>AirGuard AI</h1>
            <p>Air-quality classification powered by Random Forest + MLflow</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = get_model()
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        LOGGER.error("Could not load AirGuard AI model: %s", error)
        st.error(f"The trained model could not be loaded: {error}")
        st.stop()

    try:
        metrics = load_training_metrics()
    except (FileNotFoundError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        LOGGER.error("Could not load the training metrics report: %s", error)
        metrics = None
        st.warning(f"Training metrics could not be loaded: {error}")
    _render_sidebar(metrics)

    try:
        feature_data = load_default_features()
        defaults, categorical_choices = _dataset_defaults(model, feature_data)
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        LOGGER.error("Could not load dataset-based form defaults: %s", error)
        st.error(f"Prediction inputs could not be initialized: {error}")
        st.stop()

    single_tab, batch_tab, about_tab = st.tabs(
        ["Single prediction", "Batch prediction", "About model"]
    )
    with single_tab:
        _render_single_prediction(
            model,
            feature_data,
            defaults,
            categorical_choices,
        )
    with batch_tab:
        _render_batch_prediction(model)
    with about_tab:
        _render_about(model, metrics)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()
