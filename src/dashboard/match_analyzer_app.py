import sys
from pathlib import Path
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.process_match import download_video, process_video


st.set_page_config(
    page_title="Football Intelligence AI | Match Analyser",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football Intelligence AI")
st.subheader("Automated Match Analyser")
st.write("Paste a permitted YouTube match link to start your analysis.")

url = st.text_input(
    "YouTube match URL",
    placeholder="https://www.youtube.com/watch?v=..."
)

st.info(
    "Use footage you own or are authorised to download and analyse. "
    "Only individual YouTube videos are supported, not playlists."
)

if st.button("Download & Analyse Match", type="primary", disabled=not url.strip()):
    try:
        st.subheader("1. Downloading video")
        download_bar = st.progress(0)

        video_path, title = download_video(
            url,
            progress=download_bar.progress
        )

        st.success(f"Downloaded: {title}")

        st.subheader("2. Analysing match")
        analysis_bar = st.progress(0)

        result = process_video(
            video_path,
            title,
            progress=analysis_bar.progress
        )

        st.success("Match processing completed!")

        st.header(result["title"])

        a, b, c, d = st.columns(4)
        a.metric("Frames", f'{result["frames"]:,}')
        b.metric("Detections", f'{result["detections"]:,}')
        c.metric("Track IDs", f'{result["unique_ids"]:,}')
        d.metric("Video FPS", f'{result["fps"]:.1f}')

        st.subheader("3. Detection summary")

        if result["summary"]:
            summary = pd.DataFrame(result["summary"]).T
            summary.index.name = "Class"
            st.dataframe(summary, use_container_width=True)

        st.subheader("4. Annotated match video")
        st.video(result["video"])

        st.download_button(
            "Download tracking CSV",
            data=Path(result["csv"]).read_bytes(),
            file_name=Path(result["csv"]).name,
            mime="text/csv"
        )

        st.download_button(
            "Download annotated video",
            data=Path(result["video"]).read_bytes(),
            file_name=Path(result["video"]).name,
            mime="video/mp4"
        )

        st.success(f"All outputs saved in: {result['folder']}")

    except Exception as e:
        st.error(f"Processing failed: {e}")
        st.exception(e)

st.divider()
st.caption(
    "Football Intelligence AI | YOLO26n + ByteTrack | "
    "Automated Video Processing"
)
