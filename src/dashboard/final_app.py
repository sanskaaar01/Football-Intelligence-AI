from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "tracking": ROOT / "outputs/tracking/tactical_match/tactical_match_tracking_data.csv",
    "teams": ROOT / "outputs/metrics/tactical_team_classification.csv",
    "quality": ROOT / "outputs/metrics/player_track_quality_report.csv",
    "shape": ROOT / "outputs/metrics/team_shape_reliable_only.csv",
    "summary": ROOT / "outputs/metrics/team_shape_reliable_summary.csv",
    "heat_a": ROOT / "outputs/plots/experimental_heatmaps/team_a__white_heatmap.png",
    "heat_b": ROOT / "outputs/plots/experimental_heatmaps/team_b__gold_heatmap.png",
    "team_video": ROOT / "outputs/tracking/tactical_match/tactical_match_team_labels.mp4",
    "raw_video": ROOT / "data/raw/tactical_match.mp4",
}

st.set_page_config(
    page_title="Football Intelligence AI",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
[data-testid="stMetric"] {
    background: #17212b;
    border: 1px solid #293847;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


def find_col(df, candidates, required=True):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(
            f"Missing expected column. Available: {list(df.columns)}"
        )
    return None


@st.cache_data
def load_data():
    for key in ["tracking", "teams", "quality"]:
        if not FILES[key].exists():
            raise FileNotFoundError(f"Missing required file: {FILES[key]}")

    tracking = pd.read_csv(FILES["tracking"])
    teams = pd.read_csv(FILES["teams"])
    quality = pd.read_csv(FILES["quality"])

    frame_col = find_col(tracking, ["frame", "frame_id"])
    id_col = find_col(tracking, ["track_id", "tracker_id", "id"])
    class_col = find_col(tracking, ["class_name", "class", "name"])
    conf_col = find_col(tracking, ["confidence", "conf"], False)

    x1 = find_col(tracking, ["x1", "xmin", "left"])
    y1 = find_col(tracking, ["y1", "ymin", "top"])
    x2 = find_col(tracking, ["x2", "xmax", "right"])
    y2 = find_col(tracking, ["y2", "ymax", "bottom"])

    team_id = find_col(teams, ["track_id", "tracker_id", "id"])
    team_name = find_col(teams, ["team", "team_name", "assigned_team"])

    quality_id = find_col(quality, ["track_id", "tracker_id", "id"])
    quality_col = find_col(quality, ["quality_status", "status"])

    tracking = tracking.rename(columns={
        frame_col: "frame",
        id_col: "track_id",
        class_col: "class_name",
        x1: "x1",
        y1: "y1",
        x2: "x2",
        y2: "y2"
    })

    if conf_col:
        tracking = tracking.rename(columns={conf_col: "confidence"})
    else:
        tracking["confidence"] = np.nan

    tracking["frame"] = pd.to_numeric(tracking["frame"], errors="coerce")
    tracking["track_id"] = pd.to_numeric(tracking["track_id"], errors="coerce")

    players = tracking[
        tracking["class_name"].astype(str).str.lower().str.contains("player")
    ].copy()

    for c in ["x1", "y1", "x2", "y2", "confidence"]:
        players[c] = pd.to_numeric(players[c], errors="coerce")

    players["x"] = ((players["x1"] + players["x2"]) / 2) / 1920
    players["y"] = players["y2"] / 1080

    team_lookup = teams[[team_id, team_name]].copy()
    team_lookup.columns = ["track_id", "team"]
    team_lookup["track_id"] = pd.to_numeric(
        team_lookup["track_id"], errors="coerce"
    )
    team_lookup = team_lookup.dropna(subset=["track_id"])
    team_lookup = team_lookup.drop_duplicates("track_id")

    quality_lookup = quality[[quality_id, quality_col]].copy()
    quality_lookup.columns = ["track_id", "quality_status"]
    quality_lookup["track_id"] = pd.to_numeric(
        quality_lookup["track_id"], errors="coerce"
    )
    quality_lookup = quality_lookup.dropna(subset=["track_id"])
    quality_lookup = quality_lookup.drop_duplicates("track_id")

    players = players.merge(team_lookup, on="track_id", how="left")
    players = players.merge(quality_lookup, on="track_id", how="left")

    players["team"] = players["team"].fillna("Unknown")
    players["quality_status"] = players["quality_status"].fillna("Review")

    return tracking, players, teams, quality


try:
    tracking, players, teams, quality = load_data()
except Exception as e:
    st.error(f"Unable to load project data: {e}")
    st.stop()


# Sidebar
st.sidebar.title("⚽ Football Intelligence AI")
st.sidebar.caption("Match analysis platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Match Explorer",
        "Player Tracking",
        "Team Analysis",
        "Heatmaps",
        "Data Quality",
        "Video",
        "Downloads"
    ]
)

max_frame = int(tracking["frame"].max())
total_frames = max_frame + 1
total_detections = len(tracking)
unique_tracks = tracking["track_id"].nunique()
classified_tracks = players[
    players["team"] != "Unknown"
]["track_id"].nunique()

st.sidebar.divider()
st.sidebar.caption("Project status")
st.sidebar.success("Detection and tracking pipeline available")
st.sidebar.caption("Pitch calibration: unvalidated")
st.sidebar.caption("Tactical measurements: experimental")


# Helpers
def team_color(team):
    if "White" in str(team):
        return "#60A5FA"
    if "Gold" in str(team):
        return "#F59E0B"
    return "#A0A0A0"


def make_position_plot(data, title="Player Positions"):
    fig = go.Figure()

    fig.add_shape(
        type="rect", x0=0, y0=0, x1=1, y1=1,
        fillcolor="#237A43",
        line=dict(color="white", width=2)
    )
    fig.add_shape(
        type="line", x0=.5, y0=0, x1=.5, y1=1,
        line=dict(color="white", width=2)
    )
    fig.add_shape(
        type="circle", x0=.39, y0=.39, x1=.61, y1=.61,
        line=dict(color="white", width=2)
    )

    for team, group in data.groupby("team"):
        fig.add_trace(go.Scatter(
            x=group["x"],
            y=group["y"],
            mode="markers+text",
            text=group["track_id"].astype(int).astype(str),
            textposition="top center",
            textfont=dict(size=13, color="white"),
            marker=dict(
                size=23,
                color=team_color(team),
                line=dict(color="white", width=1)
            ),
            name=team,
            hovertemplate=(
                "ID: %{text}<br>X: %{x:.3f}<br>Y: %{y:.3f}"
                "<extra>" + str(team) + "</extra>"
            )
        ))

    fig.update_layout(
        title=title,
        height=600,
        plot_bgcolor="#237A43",
        paper_bgcolor="#14251D",
        font=dict(color="white"),
        xaxis=dict(range=[0, 1], visible=False, scaleanchor="y"),
        yaxis=dict(range=[1, 0], visible=False),
        legend=dict(orientation="h"),
        margin=dict(l=10, r=10, t=50, b=10)
    )
    return fig


# OVERVIEW
if page == "Overview":
    st.title("Football Intelligence AI")
    st.caption("Computer vision, player tracking and tactical analysis")

    a, b, c, d = st.columns(4)
    a.metric("Video frames", f"{total_frames:,}")
    b.metric("Tracked detections", f"{total_detections:,}")
    c.metric("Unique track IDs", f"{unique_tracks:,}")
    d.metric("Classified player IDs", f"{classified_tracks:,}")

    st.divider()
    st.subheader("Project pipeline")

    pipeline = [
        ("Object Detection", "YOLO26n trained and evaluated"),
        ("Dataset Improvement", "Soccana curated dataset"),
        ("Player Tracking", "ByteTrack tracking pipeline"),
        ("Team Classification", "Jersey-colour heuristic"),
        ("Tactical Analysis", "Image-space team metrics"),
        ("Dashboard", "Interactive Streamlit application")
    ]

    for name, description in pipeline:
        st.markdown(f"**✓ {name}** — {description}")

    st.divider()
    st.subheader("Team overview")

    team_counts = players[
        players["team"] != "Unknown"
    ].groupby("team")["track_id"].nunique()

    cols = st.columns(2)
    for i, team in enumerate(["Team A - White", "Team B - Gold"]):
        cols[i].metric(
            team,
            int(team_counts.get(team, 0)),
            "Classified track IDs"
        )

    st.info(
        "Track IDs are not confirmed unique footballer identities. "
        "Image-space measurements are not real pitch coordinates."
    )


# MATCH EXPLORER
elif page == "Match Explorer":
    st.title("Match Explorer")

    frame = st.slider("Select frame", 0, max_frame, min(375, max_frame))
    current = players[players["frame"] == frame].copy()

    st.caption(f"Frame {frame} of {max_frame}")

    player_count = len(current)
    reliable_count = (
        current["quality_status"] == "Reliable candidate"
    ).sum()

    st.info(
        f"Displaying {player_count} player detections | "
        f"{reliable_count} reliable candidates | "
        f"{current['team'].nunique()} assigned team labels"
    )

    st.plotly_chart(
        make_position_plot(current, f"Player Positions — Frame {frame}"),
        use_container_width=True
    )

    st.subheader("Frame statistics")
    a, b, c = st.columns(3)
    a.metric("Players", len(current))
    a.metric("White", int((current["team"] == "Team A - White").sum()))
    b.metric("Gold", int((current["team"] == "Team B - Gold").sum()))
    c.metric("Unknown", int((current["team"] == "Unknown").sum()))

    st.dataframe(
        current[[
            "track_id", "team", "x", "y",
            "confidence", "quality_status"
        ]].sort_values("team"),
        use_container_width=True,
        hide_index=True
    )


# PLAYER TRACKING
elif page == "Player Tracking":
    st.title("Player Tracking")

    available_ids = sorted(
        players["track_id"].dropna().astype(int).unique().tolist()
    )

    selected_id = st.selectbox("Select track ID", available_ids)

    track = players[
        players["track_id"] == selected_id
    ].sort_values("frame")

    if track.empty:
        st.warning("No data for this track.")
    else:
        first = int(track["frame"].min())
        last = int(track["frame"].max())

        a, b, c = st.columns(3)
        a.metric("Track ID", selected_id)
        b.metric("Detections", len(track))
        c.metric("Duration", f"{last-first+1} frames")

        st.write("Team:", track["team"].iloc[0])
        st.write("Quality:", track["quality_status"].iloc[0])

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=track["frame"],
            y=track["x"],
            mode="lines",
            name="Horizontal position"
        ))
        fig.add_trace(go.Scatter(
            x=track["frame"],
            y=track["y"],
            mode="lines",
            name="Vertical position"
        ))
        fig.update_layout(
            title="Normalized position over time",
            xaxis_title="Frame",
            yaxis_title="Normalized coordinate",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(track[[
            "frame", "x", "y", "confidence"
        ]], use_container_width=True)


# TEAM ANALYSIS
elif page == "Team Analysis":
    st.title("Team Shape Analysis")
    st.caption("Normalized image-space measurements — not pitch metres.")

    if FILES["shape"].exists():
        shape = pd.read_csv(FILES["shape"])
    else:
        shape = pd.DataFrame()

    if shape.empty:
        st.warning("Reliable team-shape dataset is not available.")
    else:
        metric = st.selectbox(
            "Select metric",
            [
                "team_width",
                "team_length",
                "compactness",
                "centroid_x",
                "centroid_y"
            ]
        )

        fig = px.line(
            shape,
            x="frame",
            y=metric,
            color="team",
            title=f"{metric.replace('_', ' ').title()} over time"
        )
        st.plotly_chart(fig, use_container_width=True)

        summary = shape.groupby("team").agg(
            average_players=("player_count", "mean"),
            average_width=("team_width", "mean"),
            average_length=("team_length", "mean"),
            average_compactness=("compactness", "mean")
        ).round(4)

        st.subheader("Team comparison")
        st.dataframe(summary, use_container_width=True)

        st.download_button(
            "Download team-shape data",
            shape.to_csv(index=False),
            "team_shape_analysis.csv",
            "text/csv"
        )

    st.warning(
        "These measurements remain experimental because tracking "
        "identities and camera calibration have not been fully validated."
    )


# HEATMAPS
elif page == "Heatmaps":
    st.title("Player Position Heatmaps")
    st.caption("Experimental heatmaps from estimated pitch projections.")

    col1, col2 = st.columns(2)

    for column, key, title in [
        (col1, "heat_a", "Team A — White"),
        (col2, "heat_b", "Team B — Gold")
    ]:
        with column:
            st.subheader(title)
            if FILES[key].exists():
                st.image(str(FILES[key]), use_container_width=True)
            else:
                st.warning("Heatmap file not found.")

    st.warning(
        "These images use an unvalidated camera homography. "
        "Do not interpret them as accurate physical pitch locations."
    )


# DATA QUALITY
elif page == "Data Quality":
    st.title("Data Quality & Tracking Validation")

    status_counts = quality["quality_status"].value_counts()

    a, b = st.columns(2)
    a.metric(
        "Reliable candidates",
        int(status_counts.get("Reliable candidate", 0))
    )
    b.metric("Tracks needing review", int(status_counts.get("Review", 0)))

    fig = px.pie(
        names=status_counts.index,
        values=status_counts.values,
        title="Track quality distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Track quality report")
    st.dataframe(quality, use_container_width=True, hide_index=True)

    st.subheader("Team assignment distribution")
    st.dataframe(
        quality.groupby(["team", "quality_status"]).size()
        .reset_index(name="tracks"),
        use_container_width=True
    )

    st.info(
        "Reliable candidate is a screening label based on duration, "
        "coverage and confidence. It does not prove identity continuity."
    )


# VIDEO
elif page == "Video":
    st.title("Match Video")

    if FILES["team_video"].exists():
        st.subheader("Team-labelled tracking video")
        st.video(str(FILES["team_video"]))
    elif FILES["raw_video"].exists():
        st.subheader("Original tactical match")
        st.video(str(FILES["raw_video"]))
        st.info("Team-labelled video is not available yet.")
    else:
        st.warning("No video file found.")

    st.caption("Tracking IDs may switch or fragment during the match.")


# DOWNLOADS
elif page == "Downloads":
    st.title("Reports & Exports")

    export_files = [
        ("Tracking data", FILES["tracking"]),
        ("Team classification", FILES["teams"]),
        ("Track quality report", FILES["quality"]),
        ("Reliable team shape", FILES["shape"]),
        ("Team shape summary", FILES["summary"])
    ]

    for label, path in export_files:
        if path.exists():
            st.download_button(
                f"Download {label}",
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                key=label
            )
        else:
            st.caption(f"{label}: file unavailable")

    st.divider()
    st.subheader("Project limitations")
    st.markdown("""
    - Player IDs are not verified real-world identities.
    - Team classification uses jersey-colour heuristics.
    - Tracking may fragment or switch identities.
    - Pitch calibration is unvalidated.
    - Heatmaps are experimental.
    - Tactical dimensions are normalized image-space values.
    """)


st.divider()
st.caption(
    "Football Intelligence AI | Computer Vision & Tactical Analytics | "
    "Experimental Research Build"
)
