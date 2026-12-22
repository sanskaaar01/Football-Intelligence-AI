from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

ROOT = Path(__file__).resolve().parents[2]

METRICS = ROOT / "outputs/metrics/tactical_metrics.csv"
TRACKING = ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
TEAMS = ROOT / "outputs/metrics/tactical_team_classification.csv"
VIDEO = ROOT / "outputs/tracking/tactical_match/tactical_match_team_labels.mp4"

st.set_page_config(
    page_title="Football Intelligence AI",
    page_icon="⚽",
    layout="wide"
)

# ---------- STYLE ----------
st.markdown("""
<style>
.stApp {background-color: #0b1220;}
.block-container {padding-top: 2rem; max-width: 1500px;}
h1, h2, h3 {color: #f1f5f9;}
[data-testid="stMetric"] {
    background: #151f30;
    border: 1px solid #27364b;
    padding: 16px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("⚽ Football Intelligence AI")
st.caption("MATCH INTELLIGENCE  /  PLAYER TRACKING  /  TACTICAL ANALYSIS")

# ---------- LOAD DATA ----------
required = [METRICS, TRACKING, TEAMS]
missing = [p for p in required if not p.exists()]

if missing:
    st.error("Missing project files:")
    for p in missing:
        st.write(str(p))
    st.stop()

metrics = pd.read_csv(METRICS)
tracking = pd.read_csv(TRACKING)
teams = pd.read_csv(TEAMS)

team_map = dict(zip(teams["track_id"], teams["team"]))

players = tracking[
    tracking["class_name"] == "Player"
].copy()

players["team"] = players["track_id"].map(team_map)

classified = players[
    players["team"].isin(["Team A - White", "Team B - Gold"])
].copy()

unknown = players[players["team"].isna()]

COLORS = {
    "Team A - White": "#60A5FA",
    "Team B - Gold": "#FBBF24"
}

# ---------- SIDEBAR ----------
st.sidebar.title("Match Controls")

max_frame = int(metrics["frame"].max())

selected_frame = st.sidebar.slider(
    "Match timeline",
    0,
    max_frame,
    375
)

selected_team = st.sidebar.selectbox(
    "Team filter",
    ["Both teams", "Team A - White", "Team B - Gold"]
)

# ---------- KPI CARDS ----------
st.subheader("Match Overview")

a, b, c, d = st.columns(4)

a.metric("Frames analysed", f"{metrics['frame'].nunique():,}")
b.metric("Tracked detections", f"{len(tracking):,}")
c.metric("Classified tracks", f"{teams['track_id'].nunique():,}")
d.metric("Unknown track IDs", f"{unknown['track_id'].nunique():,}")

st.divider()

# ---------- FOOTBALL PITCH ----------
st.subheader("1. Live Tactical Positioning")

st.caption(
    f"Frame {selected_frame}  |  "
    f"Timestamp: {selected_frame / 25:.1f} seconds"
)

frame_data = classified[
    classified["frame"] == selected_frame
].copy()

if selected_team != "Both teams":
    frame_data = frame_data[
        frame_data["team"] == selected_team
    ]

fig = go.Figure()

# Pitch background
fig.add_shape(
    type="rect",
    x0=0, y0=0, x1=105, y1=68,
    line=dict(color="#F8FAFC", width=3),
    fillcolor="#176B3A",
    layer="below"
)

# Halfway line
fig.add_shape(
    type="line",
    x0=52.5, y0=0, x1=52.5, y1=68,
    line=dict(color="white", width=2)
)

# Centre circle
fig.add_shape(
    type="circle",
    x0=52.5-9.15, y0=34-9.15,
    x1=52.5+9.15, y1=34+9.15,
    line=dict(color="white", width=2)
)

# Centre spot
fig.add_trace(go.Scatter(
    x=[52.5], y=[34],
    mode="markers",
    marker=dict(size=5, color="white"),
    showlegend=False,
    hoverinfo="skip"
))

# Penalty areas
for x0, x1 in [(0, 16.5), (88.5, 105)]:
    fig.add_shape(
        type="rect",
        x0=x0, y0=13.84, x1=x1, y1=54.16,
        line=dict(color="white", width=2),
        fillcolor="rgba(0,0,0,0)"
    )

# Goal areas
for x0, x1 in [(0, 5.5), (99.5, 105)]:
    fig.add_shape(
        type="rect",
        x0=x0, y0=24.84, x1=x1, y1=43.16,
        line=dict(color="white", width=2),
        fillcolor="rgba(0,0,0,0)"
    )

# Penalty spots
fig.add_trace(go.Scatter(
    x=[11, 94],
    y=[34, 34],
    mode="markers",
    marker=dict(size=5, color="white"),
    showlegend=False,
    hoverinfo="skip"
))

# Penalty arcs
for x, direction in [(11, 1), (94, -1)]:
    fig.add_shape(
        type="path",
        path=(
            f"M {x} 24.85 "
            f"Q {x + direction*7} 34 {x} 43.15"
        ),
        line=dict(color="white", width=2)
    )

# Player positions
for team, color in COLORS.items():
    subset = frame_data[frame_data["team"] == team]

    if subset.empty:
        continue

    # Visual projection only, not calibrated pitch coordinates
    pitch_x = subset["foot_x"] / 1920 * 105
    pitch_y = subset["foot_y"] / 1080 * 68

    fig.add_trace(go.Scatter(
        x=pitch_x,
        y=pitch_y,
        mode="markers+text",
        text=subset["track_id"].astype(str),
        textposition="top center",
        name=team,
        marker=dict(
            size=16,
            color=color,
            line=dict(color="white", width=1.5)
        ),
        customdata=subset[["confidence"]].to_numpy(),
        hovertemplate=(
            "Player ID: %{text}<br>"
            "Pitch X: %{x:.1f}<br>"
            "Pitch Y: %{y:.1f}<br>"
            "Confidence: %{customdata[0]:.2f}"
            "<extra></extra>"
        )
    ))

fig.update_layout(
    height=650,
    plot_bgcolor="#176B3A",
    paper_bgcolor="#0b1220",
    font=dict(color="white"),
    xaxis=dict(
        range=[-2, 107],
        showgrid=False,
        zeroline=False,
        visible=False,
        scaleanchor="y",
        scaleratio=1
    ),
    yaxis=dict(
        range=[70, -2],
        showgrid=False,
        zeroline=False,
        visible=False
    ),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    margin=dict(l=10, r=10, t=45, b=10)
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Experimental image-to-pitch projection. Camera calibration "
    "is required for accurate pitch coordinates."
)

# ---------- TACTICAL METRICS ----------
st.divider()
st.subheader("2. Tactical Metric Comparison")

metric_options = {
    "Team Width": "team_width_normalized",
    "Team Length": "team_length_normalized",
    "Compactness": "compactness_normalized",
    "Defensive Line Y": "defensive_line_y"
}

metric_name = st.selectbox(
    "Select tactical metric",
    list(metric_options.keys())
)

filtered = metrics.copy()

if selected_team != "Both teams":
    filtered = filtered[filtered["team"] == selected_team]

chart = px.line(
    filtered,
    x="timestamp_seconds",
    y=metric_options[metric_name],
    color="team",
    color_discrete_map=COLORS,
    title=f"{metric_name} over match time"
)

chart.update_layout(
    template="plotly_dark",
    height=420,
    paper_bgcolor="#0b1220",
    plot_bgcolor="#111c2d"
)

st.plotly_chart(chart, use_container_width=True)

# ---------- TEAM COMPARISON ----------
st.subheader("3. Average Team Metrics")

summary = metrics.groupby("team")[
    [
        "team_width_normalized",
        "team_length_normalized",
        "compactness_normalized",
        "defensive_line_y"
    ]
].mean().reset_index()

summary.columns = [
    "Team", "Width", "Length", "Compactness", "Defensive Line Y"
]

st.dataframe(
    summary.round(4),
    use_container_width=True,
    hide_index=True
)

# ---------- TRACKING ----------
st.divider()
st.subheader("4. Player Tracking Statistics")

track_summary = classified.groupby(
    ["track_id", "team"]
).agg(
    detections=("frame", "count"),
    average_confidence=("confidence", "mean"),
    first_frame=("frame", "min"),
    last_frame=("frame", "max")
).reset_index()

track_summary["duration_seconds"] = (
    track_summary["last_frame"] - track_summary["first_frame"]
) / 25

st.dataframe(
    track_summary.sort_values(
        "detections", ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

# ---------- DATA QUALITY ----------
st.divider()
st.subheader("5. Data Quality")

q1, q2 = st.columns(2)

q1.metric("Unknown detections", f"{len(unknown):,}")
q2.metric("Unknown track IDs", f"{unknown['track_id'].nunique():,}")

st.warning(
    "Player identities and team assignments are experimental. "
    "Unknown tracks are excluded from team-level analysis."
)

# ---------- VIDEO ----------
st.divider()
st.subheader("6. Match Video")

if VIDEO.exists():
    st.video(str(VIDEO))
else:
    st.info(
        "Team-labelled video not found. "
        "Open the annotated video from the tracking output folder."
    )

# ---------- EXPORT ----------
st.divider()
st.subheader("7. Export Reports")

x, y = st.columns(2)

x.download_button(
    "Download Tactical Metrics",
    metrics.to_csv(index=False).encode("utf-8"),
    "tactical_metrics.csv",
    "text/csv"
)

y.download_button(
    "Download Player Tracking",
    track_summary.to_csv(index=False).encode("utf-8"),
    "player_tracking_summary.csv",
    "text/csv"
)

st.caption("Football Intelligence AI | Research Prototype")
