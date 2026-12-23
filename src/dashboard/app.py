import streamlit as st

st.set_page_config(
    page_title="Football Intelligence AI",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football Intelligence AI")
st.subheader("Your unified football analysis workspace")

st.markdown("""
Welcome to Football Intelligence AI.

Use the navigation menu in the sidebar to access:

- **Tactical Dashboard:** Review existing tracking, team classification,
  heatmaps and tactical metrics.
- **YouTube Match Analyzer:** Submit an authorised match video URL
  and run the detection and tracking pipeline.

Select a page from the sidebar to get started.
""")
