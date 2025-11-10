
import streamlit as st
import whisper
import ffmpeg
import tempfile
import os

# Load Whisper model once at startup
model = whisper.load_model("tiny")

st.title("🎬 Whisper Subtitle Generator (Streamlit Version)")
st.write(
    "Upload a short video (≤5 min, ≤720p). The app extracts audio using ffmpeg "
    "and generates an `.srt` subtitle file using OpenAI’s Whisper model."
)

uploaded_video = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi", "mkv"])

if uploaded_video is not None:
    with st.spinner("Processing video, please wait… ⏳"):
        try:
            # Save uploaded file
            tmp_dir = tempfile.gettempdir()
            video_path = os.path.join(tmp_dir, "input.mp4")
            with open(video_path, "wb") as f:
                f.write(uploaded_video.read())

            # Extract audio
            audio_path = os.path.join(tmp_dir, "audio.wav")
            (
                ffmpeg
                .input(video_path)
                .output(audio_path, ac=1, ar=16000)
                .run(quiet=True, overwrite_output=True)
            )

            # Transcribe
            result = model.transcribe(audio_path, chunk_length=30)
            segments = result["segments"]

            # Write SRT file
            srt_path = os.path.join(tmp_dir, "subtitles.srt")
            with open(srt_path, "w", encoding="utf-8") as f:
                for i, seg in enumerate(segments, 1):
                    start, end, text = seg["start"], seg["end"], seg["text"].strip()
                    def fmt(t):
                        h, m, s = int(t//3600), int((t%3600)//60), t%60
                        return f"{h:02d}:{m:02d}:{s:06.3f}".replace('.',',')
                    f.write(f"{i}\n{fmt(start)} --> {fmt(end)}\n{text}\n\n")

            st.success("✅ Subtitles generated successfully!")
            st.download_button("Download subtitles (.srt)", open(srt_path, "rb"), file_name="subtitles.srt")

        except Exception as e:
            st.error(f"❌ Error: {e}")
