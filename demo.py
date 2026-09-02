"""Streamlit demo for Refrigerator Items Classification."""

import io
import json
from pathlib import Path

import streamlit as st
from PIL import Image

from src.inference.predict import RefrigeratorPredictor
from src.utils.config import load_config


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Refrigerator Items Classifier",
        page_icon="🧊",
        layout="wide",
    )

    st.title("🧊 Refrigerator Items Classifier")
    st.markdown("Upload an image to classify refrigerator-related items using AI.")

    # Load config
    config = load_config("inference")
    confidence_threshold = config.get("confidence_threshold", 0.3)

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top-K Predictions", 1, 10, 5)
        confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, confidence_threshold)

    # Load model
    @st.cache_resource
    def load_predictor():
        try:
            predictor = RefrigeratorPredictor()
            predictor.load_model()
            return predictor
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return None

    predictor = load_predictor()

    if predictor is None:
        st.error("Model not loaded. Please check the model path.")
        return

    # File upload
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "bmp", "gif"],
    )

    if uploaded_file is not None:
        # Display image
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with col2:
            st.subheader("Predictions")

            # Make prediction
            result = predictor.predict(image, top_k=top_k)

            # Display result
            if result["is_confident"]:
                st.success(f"**Predicted:** {result['predicted_class']}")
            else:
                st.warning(f"**Low Confidence:** {result['predicted_class']}")

            st.metric("Confidence", f"{result['confidence']:.2%}")

            # Display top-k predictions
            st.subheader(f"Top-{top_k} Predictions")
            for pred in result["top_k"]:
                bar_value = pred["confidence"]
                st.progress(bar_value, text=f"{pred['class']}: {bar_value:.2%}")

    # Batch prediction
    st.divider()
    st.subheader("Batch Prediction")

    batch_files = st.file_uploader(
        "Upload multiple images...",
        type=["jpg", "jpeg", "png", "bmp", "gif"],
        accept_multiple_files=True,
    )

    if batch_files and len(batch_files) > 0:
        results = []
        for file in batch_files:
            image = Image.open(file)
            result = predictor.predict(image, top_k=3)
            result["filename"] = file.name
            results.append(result)

        # Display results table
        import pandas as pd
        df = pd.DataFrame([
            {
                "File": r.get("filename", "unknown"),
                "Prediction": r.get("predicted_class", "N/A"),
                "Confidence": f"{r.get('confidence', 0):.2%}",
            }
            for r in results
        ])
        st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()
