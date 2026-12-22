from pathlib import Path

path = Path("src/dashboard/final_app.py")
code = path.read_text(encoding="utf-8")

# Fix heatmap filenames
code = code.replace(
    "team_a_white_heatmap.png",
    "team_a__white_heatmap.png"
)
code = code.replace(
    "team_b_gold_heatmap.png",
    "team_b__gold_heatmap.png"
)

# Make player markers larger and easier to see
code = code.replace(
    'size=14,\n                color=team_color(team),',
    'size=23,\n                color=team_color(team),'
)

# Improve player ID labels
code = code.replace(
    'textposition="top center",\n            marker=dict(',
    'textposition="top center",\n            textfont=dict(size=13, color="white"),\n            marker=dict('
)

# Add explicit frame-level diagnostics
old = '''    current = players[players["frame"] == frame].copy()

    st.caption(f"Frame {frame} of {max_frame}")

    st.plotly_chart('''

new = '''    current = players[players["frame"] == frame].copy()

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

    st.plotly_chart('''

if old not in code:
    raise RuntimeError(
        "Could not find the expected Match Explorer section. "
        "No changes were written."
    )

code = code.replace(old, new)

path.write_text(code, encoding="utf-8")

print("DASHBOARD PATCH APPLIED")
print("Heatmap filenames corrected.")
print("Player markers enlarged.")
print("Player ID labels improved.")
print("Frame-level detection count added.")
