import os
import tempfile
import time

import cv2
import numpy as np
import streamlit as st

from inference import RPPGInference


st.set_page_config(layout="wide")
st.title("rPPG Heart Rate Estimator")

if "mode" not in st.session_state:
    st.session_state.mode = "Upload"

st.session_state.mode = st.radio(
    "Mode",
    ["Upload", "Webcam"],
    index=0 if st.session_state.mode == "Upload" else 1,
    horizontal=True,
)

mode = st.session_state.mode
inference = RPPGInference("models_trained/best_model.pt")

if mode == "Upload":
    st.subheader("Upload Video")
    uploaded_file = st.file_uploader("Choose a video", type=["mp4", "avi"])

    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
            tfile.write(uploaded_file.getbuffer())
            temp_path = tfile.name

        progress_bar = st.progress(0)
        status = st.empty()

        def progress_callback(p):
            progress_bar.progress(min(int(p * 100), 100))
            status.text(f"Processing frames... {int(p * 100)}%")

        try:
            with st.spinner("Processing video..."):
                signal = inference.extract_signal_from_video(
                    temp_path,
                    progress_callback=progress_callback,
                )
                hr = inference.predict_hr(signal)

            progress_bar.empty()
            status.empty()

            if hr is None:
                st.error("Failed to extract signal")
            else:
                st.metric("Average Heart Rate", f"{np.mean(hr):.1f} BPM")
                st.subheader("Heart Rate Over Time")
                st.line_chart(hr)

            st.video(temp_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

elif mode == "Webcam":
    st.subheader("Webcam Recording")
    duration = st.slider("Recording Duration (seconds)", 5, 20, 10)

    if st.button("Start Recording"):
        cap = cv2.VideoCapture(0)

        frames = []
        start_time = time.time()
        frame_placeholder = st.empty()

        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                break

            frames.append(frame)
            frame_placeholder.image(frame, channels="BGR")

        cap.release()

        progress_bar = st.progress(0)
        status = st.empty()

        def progress_callback(p):
            progress_bar.progress(min(int(p * 100), 100))
            status.text(f"Processing frames... {int(p * 100)}%")

        signal = inference.extract_signal_from_frames(
            frames,
            progress_callback=progress_callback,
        )
        hr = inference.predict_hr(signal)

        progress_bar.empty()
        status.empty()

        if hr is None:
            st.error("Failed to extract signal")
        else:
            st.metric("Average Heart Rate", f"{np.mean(hr):.1f} BPM")
            st.subheader("Heart Rate Over Time")
            st.line_chart(hr)
