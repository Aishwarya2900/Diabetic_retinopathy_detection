
from pathlib import Path
from io import BytesIO
from datetime import datetime

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "diabetic_retinopathy_resnet50.keras"
)


# =====================================================
# CLASS NAMES
# Must match the training label order
# =====================================================

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


# =====================================================
# SESSION STATE
# =====================================================

if "classification_history" not in st.session_state:
    st.session_state.classification_history = []

if "latest_batch_results" not in st.session_state:
    st.session_state.latest_batch_results = []


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource(show_spinner="Loading ResNet50 model...")
def load_model():

    from tensorflow.keras.applications.resnet50 import preprocess_input

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects={
            "preprocess_input": preprocess_input,
            "function": preprocess_input
        },
        compile=False,
        safe_mode=False
    )

    return model


# =====================================================
# IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =====================================================
# CLASSIFICATION FUNCTION
# =====================================================

def predict_image(model, image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    scores = np.asarray(
        predictions,
        dtype=np.float32
    ).reshape(-1)

    if len(scores) != 5:
        raise ValueError(
            f"Expected 5 class outputs, received {len(scores)}."
        )

    # Convert logits to probabilities when required.

    if (
        np.any(scores < 0)
        or np.any(scores > 1)
        or not np.isclose(
            np.sum(scores),
            1.0,
            atol=0.01
        )
    ):

        shifted_scores = scores - np.max(scores)

        exp_scores = np.exp(shifted_scores)

        scores = exp_scores / np.sum(exp_scores)

    predicted_index = int(np.argmax(scores))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(scores[predicted_index]) * 100

    return predicted_class, confidence, scores


# =====================================================
# HEADER
# =====================================================

left, center, right = st.columns([1, 5, 1])

with center:

    st.title("DIABETIC RETINOPATHY DETECTION")

    st.caption(
        "AI-Based Retinal Image Classification Using ResNet50"
    )

st.divider()


# =====================================================
# NAVIGATION
# =====================================================

page = st.radio(
    "Navigation",
    ["Home", "Classification Summary"],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.header("Retinal Image Classification")

    st.write(
        "Upload one or multiple retinal fundus images "
        "for five-class diabetic retinopathy classification."
    )

    uploaded_files = st.file_uploader(
        "Upload Retinal Images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="retinal_image_uploader"
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} image(s) uploaded successfully."
        )

        st.subheader("Uploaded Images")

        preview_columns = st.columns(
            min(len(uploaded_files), 3)
        )

        for index, uploaded_file in enumerate(uploaded_files):

            with preview_columns[index % len(preview_columns)]:

                preview_image = Image.open(
                    BytesIO(uploaded_file.getvalue())
                ).convert("RGB")

                st.image(
                    preview_image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

        st.divider()

        classify_button = st.button(
            "🔍 Classify Images",
            type="primary",
            use_container_width=True
        )

        # =============================================
        # CLASSIFICATION RESULTS
        # =============================================

        if classify_button:

            try:

                model = load_model()

                batch_results = []

                st.header("Classification Results")

                progress_bar = st.progress(0.0)

                status_text = st.empty()

                for index, uploaded_file in enumerate(uploaded_files):

                    status_text.write(
                        f"Classifying image {index + 1} "
                        f"of {len(uploaded_files)}..."
                    )

                    image = Image.open(
                        BytesIO(uploaded_file.getvalue())
                    ).convert("RGB")

                    predicted_class, confidence, scores = predict_image(
                        model,
                        image
                    )

                    st.divider()

                    st.subheader(
                        f"Image {index + 1}: {uploaded_file.name}"
                    )

                    image_col, result_col = st.columns([1, 2])

                    # DISPLAY IMAGE

                    with image_col:

                        st.image(
                            image,
                            caption=uploaded_file.name,
                            use_container_width=True
                        )

                    # DISPLAY PREDICTION

                    with result_col:

                        st.subheader("Classification Result")

                        st.success(
                            f"Predicted Class: {predicted_class}"
                        )

                        st.metric(
                            label="Model Confidence",
                            value=f"{confidence:.2f}%"
                        )

                        st.markdown(
                            "### Scores for All Five Classes"
                        )

                        for class_name, score in zip(
                            CLASS_NAMES,
                            scores
                        ):

                            percentage = float(score) * 100

                            st.write(
                                f"**{class_name}: {percentage:.2f}%**"
                            )

                            st.progress(
                                float(np.clip(score, 0, 1))
                            )

                    # STORE RESULTS

                    result_record = {

                        "Image Name": uploaded_file.name,

                        "Predicted Class": predicted_class,

                        "Confidence (%)": round(
                            confidence, 2
                        ),

                        "No DR (%)": round(
                            float(scores[0]) * 100, 2
                        ),

                        "Mild (%)": round(
                            float(scores[1]) * 100, 2
                        ),

                        "Moderate (%)": round(
                            float(scores[2]) * 100, 2
                        ),

                        "Severe (%)": round(
                            float(scores[3]) * 100, 2
                        ),

                        "Proliferative DR (%)": round(
                            float(scores[4]) * 100, 2
                        ),

                        "Classified At": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    }

                    batch_results.append(result_record)

                    progress_bar.progress(
                        (index + 1) / len(uploaded_files)
                    )

                # SAVE RESULTS IN SESSION

                st.session_state.latest_batch_results = batch_results

                st.session_state.classification_history.extend(
                    batch_results
                )

                status_text.success(
                    "Image classification completed."
                )

                st.success(
                    "Results saved successfully! "
                    "Open Classification Summary to view the analysis."
                )

            except Exception as error:

                st.error(
                    f"Model loading or classification error: {error}"
                )

    else:

        st.info(
            "Upload retinal fundus images to start classification."
        )

    # SHOW LATEST RESULTS WHEN RETURNING TO HOME

    if (
        st.session_state.latest_batch_results
        and not uploaded_files
    ):

        st.divider()

        st.subheader("Latest Classification Results")

        latest_df = pd.DataFrame(
            st.session_state.latest_batch_results
        )

        st.dataframe(
            latest_df,
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# CLASSIFICATION SUMMARY PAGE
# =====================================================

elif page == "Classification Summary":

    st.header("Classification Summary")

    history = st.session_state.classification_history

    if history:

        results_df = pd.DataFrame(history)

        total_images = len(results_df)

        # COUNT PREDICTIONS FOR EACH CLASS

        class_counts = (
            results_df["Predicted Class"]
            .value_counts()
            .reindex(CLASS_NAMES, fill_value=0)
        )

        # =============================================
        # SUMMARY METRICS
        # =============================================

        st.subheader("Overall Performance Summary")

        metric_columns = st.columns(3)

        metric_columns[0].metric(
            "Total Images Classified",
            total_images
        )

        metric_columns[1].metric(
            "Most Frequent Predicted Class",
            class_counts.idxmax()
        )

        metric_columns[2].metric(
            "Average Model Confidence",
            f"{results_df['Confidence (%)'].mean():.2f}%"
        )

        st.divider()

        # =============================================
        # CLASS-WISE DISTRIBUTION
        # =============================================

        st.subheader("Class-wise Image Distribution")

        summary_df = pd.DataFrame({

            "Class": CLASS_NAMES,

            "Number of Images": [
                int(class_counts[name])
                for name in CLASS_NAMES
            ]

        })

        st.bar_chart(
            summary_df.set_index("Class"),
            y="Number of Images",
            use_container_width=True
        )

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # =============================================
        # CLASSIFICATION RESULTS TABLE
        # =============================================

        st.subheader("Classification Results")

        display_columns = [

            "Image Name",

            "Predicted Class",

            "Confidence (%)",

            "Classified At"

        ]

        st.dataframe(
            results_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # =============================================
        # DETAILED CLASS SCORES
        # =============================================

        st.subheader("Detailed Class Scores")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        # =============================================
        # CSV DOWNLOAD
        # =============================================

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Classification Summary (CSV)",
            data=csv_data,
            file_name="diabetic_retinopathy_classification_summary.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        # =============================================
        # CLEAR SUMMARY
        # =============================================

        if st.button(
            "Clear Classification Summary",
            type="secondary"
        ):

            st.session_state.classification_history = []

            st.session_state.latest_batch_results = []

            st.rerun()

    else:

        st.info(
            "No classification results are available yet. "
            "Go to Home, upload retinal images, "
            "and click Classify Images first."
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "DIABETIC RETINOPATHY DETECTION | RESNET50 | "
    "Academic demonstration only — not a medical diagnosis."
)
