import streamlit as st
import time
from predict import predict

# PAGE CONFIG
st.set_page_config(
    page_title="Deepfake Audio Detector",
    page_icon="🎙️",
    layout="centered"
)

# GLOBAL STYLES
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(120deg, #e0c3fc 0%, #8ec5fc 100%);
    }
    /* Make the top Streamlit header transparent to blend with the background */
    [data-testid="stHeader"] {
        background-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown("""
<div style="text-align:center; padding:20px;">
    <h1 style="color:#6c63ff;">🎙️ Deepfake Audio Detector</h1>
    <p style="color:#4a5568; font-weight: 500;">Upload audio to detect whether it's REAL or FAKE</p>
</div>
""", unsafe_allow_html=True)

# FILE UPLOAD
uploaded_file = st.file_uploader(
    "Upload Audio File",
    type=["wav", "mp3", "ogg"],
)

# PREDICTION
if uploaded_file is not None:

    # play audio
    st.audio(uploaded_file)

    # save temp file
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.read())

    # loading animation
    with st.spinner("🧠 Analyzing audio..."):
        time.sleep(0.5)
        result, confidence, real_prob, fake_prob = predict("temp.wav")

    # result styling
    if result == "REAL":
        st.markdown(f"""
<div style="
    background: rgba(255, 255, 255, 0.9);
    border: 2px solid #20bf6b;
    border-left: 10px solid #20bf6b;
    box-shadow: 0 8px 32px 0 rgba(32, 191, 107, 0.3);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    padding: 25px;
    border-radius: 12px;
    text-align:center;
    margin-top:20px;
">
    <h2 style="color:#20bf6b; margin-bottom: 10px;"> REAL AUDIO</h2>
    <p style="color:#2d3748; font-size: 18px; margin: 0;">Confidence Score: <b>{confidence:.2f}%</b></p>
</div>
        """, unsafe_allow_html=True)

    else:
        st.markdown(f"""
<div style="
    background: rgba(255, 255, 255, 0.9);
    border: 2px solid #eb3b5a;
    border-left: 10px solid #eb3b5a;
    box-shadow: 0 8px 32px 0 rgba(235, 59, 90, 0.3);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    padding: 25px;
    border-radius: 12px;
    text-align:center;
    margin-top:20px;
">
    <h2 style="color:#eb3b5a; margin-bottom: 10px;"> FAKE AUDIO</h2>
    <p style="color:#2d3748; font-size: 18px; margin: 0;">Confidence Score: <b>{confidence:.2f}%</b></p>
</div>
        """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="
        text-align:center;
        padding:40px;
        border: 2px dashed #444;
        border-radius: 15px;
        margin-top:20px;
    ">
        <h3 style="color:#4a5568;"> Upload an audio file to begin</h3>
    </div>
    """, unsafe_allow_html=True)

# FOOTER
st.markdown("""
<hr>
<p style="text-align:center; color:#4a5568; font-weight: 500;">
Deepfake Audio Detection • CNN Model • Streamlit App
</p>
""", unsafe_allow_html=True)
