from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[2]

TRACKING_FILE = ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv"
QUALITY_FILE = ROOT / "outputs/metrics/player_track_quality_report.csv"
TEAMS_FILE = ROOT / "outputs/metrics/tactical_team_classification.csv"

st.set_page_config(
    page_title="Football Intelligence AI | Position Audit",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football Intelligence AI")
st.subheader("Player Position Audit")
st.caption("Inspect tracked player positions, team assignments and extreme positions.")

@st.cache_data
def load_data():
    tracking = pd.read_csv(TRACKING_FILE)
    quality = pd.read_csv(QUALITY_FILE)
    teams = pd.read_csv(TEAMS_FILE)

    tracking["track_id"] = pd.to_numeric(tracking["track_id"], errors="coerce")
    tracking["frame"] = pd.to_numeric(tracking["frame"], errors="coerce")

    players = tracking[
        tracking["class_name"].astype(str).str.lower().str.contains("player")
    ].copy()

    players["x"] = (
        pd.to_numeric(players["x1"], errors="coerce") +
        pd.to_numeric(players["x2"], errors="coerce")
    ) / 2 / 1920

    players["y"] = pd.to_numeric(players["y2"], errors="coerce") / 1080

    players = players.dropna(subset=["track_id", "frame", "x", "y"])

    teams["track_id"] = pd.to_numeric(teams["track_id"], errors="coerce")
    players = players.merge(
        teams[["track_id", "team"]].drop_duplicates("track_id"),
        on="track_id",
        how="left"
    )

    quality["track_id"] = pd.to_numeric(quality["track_id"], errors="coerce")

    players = players.merge(
        quality[["track_id", "quality_status"]].drop_duplicates("track_id"),
        on="track_id",
        how="left"
    )

    return players, quality

try:
    players, quality = load_data()
except Exception as e:
    st.error(f"Could not load project data: {e}")
    st.stop()

# Sidebar controls
st.sidebar.header("Audit controls")

frame = st.sidebar.slider(
    "Select match frame",
    min_value=0,
    max_value=749,
    value=375,
    step=1
)

reliable_only = st.sidebar.checkbox(
    "Show reliable track candidates only",
    value=True
)

show_ids = st.sidebar.checkbox("Show player IDs", value=True)
show_extremes = st.sidebar.checkbox("Highlight extreme positions", value=True)

selected_teams = st.sidebar.multiselect(
    "Teams",
    ["Team A - White", "Team B - Gold"],
    default=["Team A - White", "Team B - Gold"]
)

current = players[players["frame"] == frame].copy()

if reliable_only:
    current = current[
        current["quality_status"] == "Reliable candidate"
    ]

current = current[current["team"].isin(selected_teams)]

# Team colours
COLORS = {
    "Team A - White": "#60A5FA",
    "Team B - Gold": "#F59E0B"
}

# KPIs
white = current[current["team"] == "Team A - White"]
gold = current[current["team"] == "Team B - Gold"]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Current frame", frame)
c2.metric("White players", len(white))
c3.metric("Gold players", len(gold))
c4.metric("Total players", len(current))

st.divider()

# Football pitch visualization in normalized image coordinates
fig = go.Figure()

# Pitch background
fig.add_shape(
    type="rect",
    x0=0, y0=0, x1=1, y1=1,
    fillcolor="#237A43",
    line=dict(color="white", width=2)
)

# Halfway line
fig.add_shape(
    type="line",
    x0=0.5, y0=0, x1=0.5, y1=1,
    line=dict(color="white", width=2)
)

# Centre circle
fig.add_shape(
    type="circle",
    x0=0.39, y0=0.39, x1=0.61, y1=0.61,
    line=dict(color="white", width=2)
)

# Penalty areas - illustrative overlays, not calibrated pitch markings
for x0, x1 in [(0, 0.16), (0.84, 1)]:
    fig.add_shape(
        type="rect",
        x0=x0, y0=0.25, x1=x1, y1=0.75,
        line=dict(color="white", width=2),
        fillcolor="rgba(0,0,0,0)"
    )

for team, color in COLORS.items():
    group = current[current["team"] == team]

    if group.empty:
        continue

    hover = [
        f"Track ID: {int(row.track_id)}<br>"
        f"Team: {row.team}<br>"
        f"Frame: {frame}<br>"
        f"Position: ({row.x:.3f}, {row.y:.3f})<br>"
        f"Quality: {row.quality_status}"
        for row in group.itertuples()
    ]

    fig.add_trace(go.Scatter(
        x=group["x"],
        y=group["y"],
        mode="markers+text" if show_ids else "markers",
        text=group["track_id"].astype(int).astype(str) if show_ids else None,
        textposition="top center",
        textfont=dict(size=11, color="white"),
        marker=dict(
            size=15,
            color=color,
            line=dict(color="white", width=1.5)
        ),
        name=team,
        hovertext=hover,
        hoverinfo="text"
    ))

    if show_extremes and len(group) >= 2:
        extreme = pd.concat([
            group.loc[[group["x"].idxmin()]],
            group.loc[[group["x"].idxmax()]]
        ]).drop_duplicates("track_id")

        fig.add_trace(go.Scatter(
            x=extreme["x"],
            y=extreme["y"],
            mode="markers",
            marker=dict(
                size=27,
                color="rgba(0,0,0,0)",
                line=dict(color="#EF4444", width=3)
            ),
            name=f"{team} extremes",
            hovertext=[
                f"Extreme position | Track ID {int(tid)}"
                for tid in extreme["track_id"]
            ],
            hoverinfo="text"
        ))

fig.update_layout(
    height=650,
    plot_bgcolor="#237A43",
    paper_bgcolor="#14251D",
    font=dict(color="white"),
    xaxis=dict(
        range=[0, 1],
        visible=False,
        scaleanchor="y",
        scaleratio=1
    ),
    yaxis=dict(
        range=[1, 0],
        visible=False
    ),
    legend=dict(orientation="h", y=1.05),
    margin=dict(l=10, r=10, t=50, b=10)
)

st.plotly_chart(fig, use_container_width=True)

# Team statistics
st.subheader("Team Shape Statistics")

rows = []

for team in selected_teams:
    group = current[current["team"] == team]

    if len(group) == 0:
        continue

    rows.append({
        "Team": team,
        "Players": len(group),
        "Width": round(group["x"].max() - group["x"].min(), 4),
        "Length": round(group["y"].max() - group["y"].min(), 4),
        "Centroid X": round(group["x"].mean(), 4),
        "Centroid Y": round(group["y"].mean(), 4)
    })

if rows:
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.warning("No players available for this frame and filter selection.")

# Player details
st.subheader("Player Tracking Details")

if not current.empty:
    details = current[[
        "track_id", "team", "x", "y", "quality_status"
    ]].copy()

    details = details.rename(columns={
        "track_id": "Track ID",
        "team": "Team",
        "x": "Normalized X",
        "y": "Normalized Y",
        "quality_status": "Tracking Quality"
    })

    st.dataframe(
        details.sort_values("Team"),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download current frame data",
        data=details.to_csv(index=False),
        file_name=f"position_audit_frame_{frame}.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Football Intelligence AI | Experimental image-space analysis. "
    "Coordinates are normalized video positions, not calibrated pitch metres."
)
