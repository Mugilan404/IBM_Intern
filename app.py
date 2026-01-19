import streamlit as st
import whisper
import os
from datetime import datetime

# Page config
st.set_page_config(
    page_title="AI Speech to Text",
    page_icon="🎤",
    layout="centered"
)

st.title("🎤 AI Speech to Text System")
st.write("Upload an MP3 file and get the transcribed text output.")

# Load Whisper model
@st.cache_resource
def load_model():
    return whisper.load_model("base")

model = load_model()

# Upload audio file
uploaded_file = st.file_uploader(
    "Upload Audio File",
    type=["mp3", "wav", "m4a"]
)

if uploaded_file:
    st.audio(uploaded_file)

    # Save uploaded file
    os.makedirs("output", exist_ok=True)
    audio_path = f"output/{uploaded_file.name}"

    with open(audio_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.button("🧠 Transcribe Audio"):
        with st.spinner("Transcribing... Please wait"):
            result = model.transcribe(audio_path)
            text_output = result["text"]

        # Display transcription
        st.subheader("📝 Transcription Output")
        st.text_area("Text", text_output, height=200)

        # Save transcription as text file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        text_file_path = f"output/transcription_{timestamp}.txt"

        with open(text_file_path, "w", encoding="utf-8") as f:
            f.write(text_output)

        # Download button
        with open(text_file_path, "rb") as f:
            st.download_button(
                label="⬇️ Download Transcription (.txt)",
                data=f,
                file_name="transcription.txt",
                mime="text/plain"
            )

        st.success("✅ Transcription completed successfully!")
