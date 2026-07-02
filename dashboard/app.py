"""
Bhaskara Vision -- Farm Monitoring Dashboard

Run with: streamlit run dashboard/app.py

Currently wired to synthetic/demo data so it's fully clickable and
demo-ready immediately. Swap the load_demo_data() calls for real
outputs from preprocessing.py + crop_classifier.py + irrigation_advisor.py
once you're pulling real Sentinel data.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium

from advisory_engine.irrigation_advisor import recommend_irrigation, farm_level_summary


st.set_page_config(page_title="Bhaskara Vision", page_icon="🛰️", layout="wide")


def load_demo_fields():
    """Synthetic field data standing in for real classified/stress-scored fields."""
    rng = np.random.default_rng(7)
    crops = ["rice", "wheat", "maize", "cotton", "sugarcane", "soybean"]
    stages = ["germination", "vegetative", "reproductive", "maturation"]

    fields = []
    for i in range(12):
        fields.append({
            "field_id": f"F{i+1:03d}",
            "crop_type": rng.choice(crops),
            "growth_stage": rng.choice(stages),
            "stress_index": round(rng.uniform(0, 1), 2),
            "lat": 12.9716 + rng.uniform(-0.01, 0.01),
            "lon": 77.5946 + rng.uniform(-0.01, 0.01),
            "area_ha": round(rng.uniform(0.5, 4), 1),
        })
    return pd.DataFrame(fields)


def stress_color(stress_index: float) -> str:
    if stress_index < 0.2: return "#2e7d32"
    if stress_index < 0.4: return "#9ccc65"
    if stress_index < 0.6: return "#ffb300"
    if stress_index < 0.8: return "#f4511e"
    return "#c62828"


def main():
    st.title("🛰️ Bhaskara Vision")
    st.caption("AI-driven crop stress detection & irrigation advisory")

    df = load_demo_fields()

    advisories = [
        recommend_irrigation(row.field_id, row.crop_type, row.growth_stage,
                              row.stress_index, row.area_ha)
        for row in df.itertuples()
    ]
    summary = farm_level_summary(advisories)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Fields", summary["total_fields"])
    col2.metric("Need Irrigation", summary["fields_needing_irrigation"])
    col3.metric("Total Volume (m³)", f"{summary['total_irrigation_volume_m3']:,.0f}")
    urgent = summary["most_urgent_field"]
    col4.metric("Most Urgent", urgent.field_id if urgent else "None")

    st.divider()

    map_col, list_col = st.columns([2, 1])

    with map_col:
        st.subheader("Field Stress Map")
        m = folium.Map(location=[12.9716, 77.5946], zoom_start=15, tiles="CartoDB positron")
        for row in df.itertuples():
            folium.CircleMarker(
                location=[row.lat, row.lon],
                radius=12,
                color=stress_color(row.stress_index),
                fill=True,
                fill_color=stress_color(row.stress_index),
                fill_opacity=0.8,
                popup=f"{row.field_id} | {row.crop_type} | stress: {row.stress_index}",
            ).add_to(m)
        st_folium(m, width=700, height=450)

    with list_col:
        st.subheader("Irrigation Recommendations")
        for adv in sorted(advisories, key=lambda a: -a.stress_index):
            if adv.stress_category == "No Stress":
                continue
            with st.container(border=True):
                st.markdown(f"**{adv.field_id}** — {adv.crop_type.title()} ({adv.growth_stage})")
                st.markdown(f":orange[{adv.stress_category}] · index {adv.stress_index}")
                st.caption(adv.action_text)

    st.divider()
    st.subheader("All Fields")
    st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()
