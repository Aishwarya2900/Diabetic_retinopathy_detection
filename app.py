
import io
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image
from huggingface_hub import hf_hub_download
from tensorflow.keras.applications.resnet50 import preprocess_input


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

IMG_SIZE = 224

HF_REPO_ID = "aishwarya-hs/Diabetic_retinopathy_detection"
MODEL_FILENAME = "diabetic_retinopathy_resnet50.keras"

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


# =========================================================
# 2. SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "classification_history" not in st.session_state:
    st.session_state.classification_history = []

if "latest_batch_results" not in st.session_state:
    st.session_state.latest_batch_results = []


# =========================================================
# 3. CUSTOM THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #071426;
    color: #FFFFFF;
}

[data-testid="stHeader"] {
    background-color: #071426;
}

h1, h2, h3, h4, p, label {
    color: #FFFFFF;
}

.main-title {
    text-align: center;
    color: #20CFC1;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #B8C7D9;
    font-size: 17px;
    margin-bottom: 30px;
}

.section-title {
    color: #20CFC1;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
}

.result-card {
    background-color: #14243B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #20CFC1;
    margin-bottom: 15px;
}

.metric-card {
    background-color: #14243B;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #263B56;
}

div.stButton > button {
    background-color: #20CFC1;
    color: #071426;
    border: none;
    border-radius: 8px;
    font-weight: bold;
    padding: 10px 20px;
}

div.stButton > button:hover {
    background-color: #16AFA4;
    color: white;
}

[data-testid="stFileUploader"] {
    background-color: #14243B;
    border-radius: 12px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD MODEL FROM HUGGING FACE
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model():

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model"
    )

    custom_objects = {
        "preprocess_input": preprocess_input,
        "function": preprocess_input
    }

    try:
        model = tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False,
            safe_mode=False
        )

    except TypeError:
        # Compatibility fallback for older TensorFlow/Keras.
        model = tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False
        )

    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            "The loaded model does not have five output classes."
        )

    return model


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def prepare_image(image):

    image = image.convert("RGB")

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_tensor = tf.convert_to_tensor(image_array)

    image_tensor = tf.image.resize(
        image_tensor,
        (IMG_SIZE, IMG_SIZE),
        antialias=True
    )

    # Same external ResNet50 preprocessing as the
    # training notebook.
    image_tensor = preprocess_input(image_tensor)

    image_tensor = tf.expand_dims(
        image_tensor,
        axis=0
    )

    return image_tensor


# =========================================================
# 6. PREDICTION FUNCTION
# =========================================================

def classify_image(model, image):

    processed_image = prepare_image(image)

    scores = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(scores))

    result = {
        "Predicted Severity": CLASS_NAMES[predicted_index],
        "Top Score (%)": round(
            float(scores[predicted_index]) * 100, 2
        )
    }

    for index, class_name in enumerate(CLASS_NAMES):

        result[f"{class_name} (%)"] = round(
            float(scores[index]) * 100, 2
        )

    return result


# =========================================================
# 7. NAVIGATION
# =========================================================

st.markdown(
    '<h1 class="main-title">DIABETIC RETINOPATHY DETECTION</h1>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI-Based Retinal Image Classification Using ResNet50</p>',
    unsafe_allow_html=True
)

selected_page = st.radio(
    "Navigation",
    ["Home", "Classification Summary"],
    horizontal=True,
    label_visibility="collapsed",
    index=(
        0 if st.session_state.page == "Home" else 1
    )
)

st.session_state.page = selected_page

st.divider()


# =========================================================
# 8. HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    st.markdown(
        '<h3 class="section-title">Retinal Image Classification</h3>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload one or more retinal fundus images "
        "to view the five-class model predictions."
    )

    uploaded_files = st.file_uploader(
        "Upload retinal fundus images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.info(
            f"{len(uploaded_files)} image(s) uploaded."
        )

        preview_columns = st.columns(
            min(len(uploaded_files), 3)
        )

        for index, uploaded_file in enumerate(uploaded_files):

            image = Image.open(
                io.BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            with preview_columns[index % len(preview_columns)]:

                st.image(
                    image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

        if st.button(
            "CLASSIFY ALL IMAGES",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Loading ResNet50 model and classifying images..."
                ):

                    model = load_model()

                    batch_results = []

                    progress_bar = st.progress(0)

                    for index, uploaded_file in enumerate(uploaded_files):

                        image_bytes = uploaded_file.getvalue()

                        image = Image.open(
                            io.BytesIO(image_bytes)
                        ).convert("RGB")

                        result = classify_image(
                            model,
                            image
                        )

                        result["Image"] = uploaded_file.name

                        batch_results.append(result)

                        progress_bar.progress(
                            (index + 1) / len(uploaded_files)
                        )

                    progress_bar.empty()

                    st.session_state.latest_batch_results = (
                        batch_results
                    )

                    st.session_state.classification_history.extend(
                        batch_results
                    )

                st.success("Classification completed successfully!")

            except Exception as error:

                st.error(
                    f"Model loading or classification error: {error}"
                )

    # DISPLAY LATEST RESULTS

    if st.session_state.latest_batch_results:

        st.divider()

        st.markdown(
            '<h3 class="section-title">Classification Results</h3>',
            unsafe_allow_html=True
        )

        for result in st.session_state.latest_batch_results:

            with st.container(border=True):

                st.markdown(
                    f"### {result['Image']}"
                )

                st.success(
                    f"Predicted Class: {result['Predicted Severity']}"
                )

                st.metric(
                    "Highest Model Score",
                    f"{result['Top Score (%)']:.2f}%"
                )

                st.write("Scores for all five classes")

                for class_name in CLASS_NAMES:

                    score = result[
                        f"{class_name} (%)"
                    ]

                    st.write(
                        f"**{class_name}: {score:.2f}%**"
                    )

                    st.progress(
                        float(score) / 100
                    )

        st.info(
            "Open Classification Summary to view the "
            "combined results of all images classified "
            "during this app session."
        )

    else:

        st.info(
            "Upload JPG, JPEG or PNG images to begin classification."
        )


# =========================================================
# 9. CLASSIFICATION SUMMARY PAGE
# =========================================================

elif st.session_state.page == "Classification Summary":

    st.markdown(
        '<h3 class="section-title">Classification Summary</h3>',
        unsafe_allow_html=True
    )

    history = st.session_state.classification_history

    if not history:

        st.info(
            "No classification results are available yet. "
            "Go to Home and classify some retinal images first."
        )

    else:

        results_df = pd.DataFrame(history)

        total_images = len(results_df)

        st.subheader("Overall Summary")

        metric_columns = st.columns(3)

        with metric_columns[0]:

            st.metric(
                "Total Images Classified",
                total_images
            )

        with metric_columns[1]:

            st.metric(
                "Number of Classes",
                len(CLASS_NAMES)
            )

        with metric_columns[2]:

            st.metric(
                "Unique Predicted Classes",
                results_df["Predicted Severity"].nunique()
            )

        st.divider()

        # CLASS-WISE COUNTS

        st.subheader("Class-wise Prediction Counts")

        class_counts = (
            results_df["Predicted Severity"]
            .value_counts()
            .reindex(CLASS_NAMES, fill_value=0)
        )

        counts_df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Number of Images": class_counts.values
        })

        st.bar_chart(
            counts_df.set_index("Class")
        )

        st.dataframe(
            counts_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # COMPLETE RESULTS TABLE

        st.subheader("Complete Classification Results")

        display_columns = [
            "Image",
            "Predicted Severity",
            "Top Score (%)"
        ]

        st.dataframe(
            results_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ALL FIVE CLASS SCORES

        st.subheader("Detailed Five-Class Scores")

        score_columns = [
            f"{name} (%)"
            for name in CLASS_NAMES
        ]

        st.dataframe(
            results_df[
                ["Image", "Predicted Severity"] + score_columns
            ],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # CSV DOWNLOAD

        st.subheader("Download Classification Report")

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Complete CSV Report",
            data=csv_data,
            file_name="diabetic_retinopathy_results.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        if st.button(
            "Clear Classification Summary",
            use_container_width=True
        ):

            st.session_state.classification_history = []
            st.session_state.latest_batch_results = []

            st.rerun()


# =========================================================
# 10. FOOTER
# =========================================================

st.divider()

st.caption(
    "Academic Project | ResNet50 | Five-Class Retinal Image Classification"
)

st.caption(
    "Educational demonstration only. Model scores are not "
    "calibrated clinical probabilities and must not be used "
    "for diagnosis or treatment decisions. Consult a qualified "
    "eye-care professional for medical assessment."
)
