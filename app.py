import streamlit as st
import os
from predict import predict_video

st.title("🎥 Deepfake Video Detector")

uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi"])

if uploaded_file is not None:
    temp_path = os.path.join("temp", uploaded_file.name)

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    st.video(temp_path)

    if st.button("Analyze Video"):
        result = predict_video(temp_path)

        if result == "FAKE":
            st.error("⚠️ This video is FAKE (AI Generated)")
        else:
            st.success("✅ This video is REAL")