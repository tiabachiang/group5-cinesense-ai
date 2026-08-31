import re
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
IMAGES_DIR = BASE_DIR / "images"
MODEL_PATH = ARTIFACT_DIR / "lstm_glove_imdb.keras"
LOGO_PATH = IMAGES_DIR / "logo.png"
THRESHOLD = 0.50
BATCH_SIZE = 512
MAX_BATCH_ROWS = 100_000

st.set_page_config(
    page_title="CineSense AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #f5f7fa;
        border-right: 1px solid #d9e0e8;
    }
    [data-testid="stSidebar"] [data-testid="stImage"] img {
        max-width: 230px;
        margin: 0 auto 0.5rem auto;
        display: block;
    }
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"The original model was not found at: {MODEL_PATH}. "
            "Place lstm_glove_imdb.keras inside the artifacts folder."
        )
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model, THRESHOLD, MODEL_PATH.name


def clean_text(text: str) -> str:
    """Apply the same regex cleaning used during Group 5 model training."""
    text = str(text).lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_probabilities(model, reviews: list[str]) -> np.ndarray:
    """Predict positive-class probabilities in memory-safe batches."""
    probabilities = []
    for start in range(0, len(reviews), BATCH_SIZE):
        tensor = tf.constant(reviews[start : start + BATCH_SIZE], dtype=tf.string)
        output = model(tensor, training=False)
        probabilities.append(tf.reshape(output, [-1]).numpy())

    if not probabilities:
        return np.array([], dtype=np.float32)

    return np.clip(
        np.concatenate(probabilities).astype(float),
        0.0,
        1.0,
    )


def predict_one(model, review: str, threshold: float):
    cleaned = clean_text(review)
    positive_probability = float(predict_probabilities(model, [cleaned])[0])
    if positive_probability >= threshold:
        label, confidence = "Positive", positive_probability
    else:
        label, confidence = "Negative", 1.0 - positive_probability
    return label, confidence, positive_probability, cleaned


@st.cache_data(show_spinner=False)
def read_uploaded_file(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    suffix = Path(file_name).suffix.lower()
    buffer = BytesIO(file_bytes)

    if suffix == ".csv":
        try:
            return pd.read_csv(buffer)
        except UnicodeDecodeError:
            buffer.seek(0)
            return pd.read_csv(buffer, encoding="latin-1")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(buffer)
    if suffix == ".txt":
        text = file_bytes.decode("utf-8", errors="replace")
        reviews = [line.strip() for line in text.splitlines() if line.strip()]
        return pd.DataFrame({"review": reviews})
    raise ValueError("Supported formats are CSV, XLSX, XLS and TXT.")


def process_batch(model, source_df, review_column, threshold):
    results = source_df.copy()
    original_reviews = results[review_column]
    valid_mask = (
        original_reviews.notna()
        & original_reviews.astype(str).str.strip().ne("")
    )

    results["clean_review"] = original_reviews.fillna("").astype(str).apply(clean_text)
    results["positive_probability"] = np.nan
    results["negative_probability"] = np.nan
    results["prediction"] = "Invalid/Empty"
    results["confidence"] = np.nan

    valid_reviews = results.loc[valid_mask, "clean_review"].tolist()
    if valid_reviews:
        positive_probability = predict_probabilities(model, valid_reviews)
        negative_probability = 1.0 - positive_probability
        prediction = np.where(
            positive_probability >= threshold,
            "Positive",
            "Negative",
        )
        confidence = np.where(
            prediction == "Positive",
            positive_probability,
            negative_probability,
        )
        results.loc[valid_mask, "positive_probability"] = positive_probability
        results.loc[valid_mask, "negative_probability"] = negative_probability
        results.loc[valid_mask, "prediction"] = prediction
        results.loc[valid_mask, "confidence"] = confidence

    return results


def clear_single_analysis():
    """Clear the current single review and its stored result."""
    st.session_state["single_review_text"] = ""
    st.session_state.pop("single_result", None)


def clear_batch_analysis():
    """Clear the uploaded batch file and any stored batch results."""
    st.session_state.pop("batch_results", None)
    st.session_state.pop("batch_source_name", None)
    st.session_state["batch_upload_version"] = (
        st.session_state.get("batch_upload_version", 0) + 1
    )


try:
    model, threshold, model_filename = load_artifacts()
except Exception as exc:
    st.error("The sentiment-analysis artifacts could not be loaded.")
    st.code(str(exc))
    st.stop()


# Left frame / sidebar
with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.markdown("# 🎬 CineSense AI")

    st.markdown("### Analysis mode")
    analysis_mode = st.radio(
        "Select how you want to analyse reviews:",
        options=["Single Review Analysis", "Batch Review Analysis"],
        index=0,
    )
    st.divider()
    st.caption("CineSenseAI")
    st.caption("Powered by GloVe Embeddings + LSTM")

    with st.expander("About the Model"):
        st.write(f"Model: `{model_filename}`")
        st.write("Model Type: `Long Short-Term Memory (LSTM)`")
        st.write("Text Representation: `GloVe Word Embeddings`")
        st.write(f"Classification Threshold: `{threshold:.2f}`")
        st.write("Dataset: `Stanford IMDB Movie Review Dataset`")


st.title("Movie Review Sentiment Analyser")
st.write(
    "AI-powered movie review sentiment classification. "
    )


if analysis_mode == "Single Review Analysis":
    st.subheader("Analyse a Single Review")
    review = st.text_area(
        "Enter Movie Review",
        height=200,
        placeholder="Type or paste a movie review to analyse its sentiment...",
        key="single_review_text",
    )

    analyse_col, new_analysis_col = st.columns([3, 1])

    analyse_clicked = analyse_col.button(
        "Analyse Sentiment",
        type="primary",
        use_container_width=True,
    )

    new_analysis_col.button(
        "New Review",
        use_container_width=True,
        on_click=clear_single_analysis,
    )

    if analyse_clicked:
        if not review.strip():
            st.warning("Please enter a movie review.")
            st.session_state.pop("single_result", None)
        else:
            try:
                label, confidence, positive_probability, cleaned = predict_one(
                    model, review, threshold
                )

                st.session_state["single_result"] = {
                    "label": label,
                    "confidence": confidence,
                    "positive_probability": positive_probability,
                    "cleaned": cleaned,
                }
            except Exception as exc:
                st.error("The review could not be analysed.")
                st.code(str(exc))

    if "single_result" in st.session_state:
        result = st.session_state["single_result"]

        if result["label"] == "Positive":
            st.success(f"Prediction: {result['label']}")
        else:
            st.error(f"Prediction: {result['label']}")

        col1, col2, col3 = st.columns(3)
        col1.metric("Confidence", f"{result['confidence']:.1%}")
        col2.metric(
            "Positive probability",
            f"{result['positive_probability']:.1%}",
        )
        col3.metric(
            "Negative probability",
            f"{1.0 - result['positive_probability']:.1%}",
        )
        st.progress(float(result["confidence"]))

        with st.expander("Prediction details"):
            st.write(f"Cleaned review: `{result['cleaned']}`")
            st.write(f"Classification threshold: `{threshold:.3f}`")


else:
    st.subheader("Batch processing from a file")
    st.write(
        "Upload a CSV/Excel review file or a TXT file with one review per line. "
            )
    uploaded_file = st.file_uploader(
        "Upload review file",
        type=["csv", "xlsx", "xls", "txt"],
        key=f"batch_upload_{st.session_state.get('batch_upload_version', 0)}",
    )

    if uploaded_file is not None:
        try:
            batch_df = read_uploaded_file(
                uploaded_file.name,
                uploaded_file.getvalue(),
            )
            if batch_df.empty:
                st.warning("The uploaded file contains no review records.")
                st.stop()
            if len(batch_df) > MAX_BATCH_ROWS:
                st.error(
                    f"The file contains {len(batch_df):,} rows. "
                    f"The maximum supported batch is {MAX_BATCH_ROWS:,} rows."
                )
                st.stop()

            candidate_columns = batch_df.columns.astype(str).tolist()
            preferred_names = {
                "review", "clean_review", "review_text", "text", "comment"
            }
            default_index = next(
                (
                    index
                    for index, column in enumerate(candidate_columns)
                    if column.strip().lower() in preferred_names
                ),
                0,
            )
            review_column = st.selectbox(
                "Select the column containing the movie reviews",
                options=candidate_columns,
                index=default_index,
            )
            st.caption(
                f"Loaded {len(batch_df):,} rows and "
                f"{len(batch_df.columns):,} columns."
            )
            st.dataframe(batch_df.head(10), use_container_width=True)

            batch_process_col, batch_new_col = st.columns([3, 1])

            process_clicked = batch_process_col.button(
                "Analyse Batch",
                type="primary",
                use_container_width=True,
            )

            batch_new_col.button(
                "New Batch Analysis",
                use_container_width=True,
                on_click=clear_batch_analysis,
            )

            if process_clicked:
                with st.spinner("Analysing movie reviews..."):
                    results_df = process_batch(
                        model,
                        batch_df,
                        review_column,
                        threshold,
                    )
                st.session_state["batch_results"] = results_df
                st.session_state["batch_source_name"] = Path(
                    uploaded_file.name
                ).stem
        except Exception as exc:
            st.error("The uploaded file could not be processed.")
            st.code(str(exc))

    if "batch_results" in st.session_state:
        results_df = st.session_state["batch_results"]
        st.success("Batch processing completed.")

        positive_count = int((results_df["prediction"] == "Positive").sum())
        negative_count = int((results_df["prediction"] == "Negative").sum())
        invalid_count = int((results_df["prediction"] == "Invalid/Empty").sum())

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total rows", f"{len(results_df):,}")
        col2.metric("Positive", f"{positive_count:,}")
        col3.metric("Negative", f"{negative_count:,}")
        col4.metric("Invalid/empty", f"{invalid_count:,}")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "positive_probability": st.column_config.NumberColumn(
                    "Positive probability", format="%.4f"
                ),
                "negative_probability": st.column_config.NumberColumn(
                    "Negative probability", format="%.4f"
                ),
                "confidence": st.column_config.NumberColumn(
                    "Confidence", format="%.4f"
                ),
            },
        )

        source_name = st.session_state.get("batch_source_name", "movie_reviews")
        st.download_button(
            "Download Results (CSV)",
            data=results_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{source_name}_sentiment_predictions.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )


st.divider()
st.caption(
    "CineSense AI  · Powered by GloVe + LSTM · "
    "Trained on Stanford IMDB Movie Review Dataset"
)
