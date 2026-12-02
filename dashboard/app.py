"""Streamlit dashboard over the frozen forecasts. Run: streamlit run dashboard/app.py"""

import pandas as pd
import streamlit as st

from indiarain.serve import replay

st.set_page_config(page_title="India next-day rain benchmark", layout="wide")
st.title("Next-day rain over India: frozen test-year forecasts (2015-2024)")
st.caption("Replay of what the frozen models predicted. No live data, nothing trained here. "
           "Target: IMD rainfall >= 2.5 mm on the next IMD day.")
tab1, tab2 = st.tabs(["Forecast for a station-day", "Leaderboard"])
with tab1:
    c1, c2, c3 = st.columns(3)
    station = c1.selectbox("Station", replay.stations())
    lo, hi = replay.date_range(station)
    date = c2.date_input("Issue date", pd.Timestamp("2020-07-15"), min_value=pd.Timestamp(lo), max_value=pd.Timestamp(hi))
    cost = c3.select_slider("Cost of a missed wet day vs a false alarm", [1, 5, 20], value=5)
    f = replay.forecast(station, str(date), miss_cost=float(cost))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Consensus probability of rain", f"{f['consensus']:.0%}")
    m2.metric("Model disagreement (std)", f"{f['disagreement']:.3f}")
    m3.metric("90% conformal set", " / ".join(f["conformal"]["set"]))
    m4.metric("Warning at this cost ratio", "ISSUE" if f["alert"]["issue_warning"] else "no warning")
    st.write(f["confidence"])
    st.bar_chart(pd.Series({**f["probabilities"], **f["reference"]}, name="P(rain tomorrow)"))
    st.write(f"Observed: {'wet' if f['observed']['wet'] else 'dry'} ({f['observed']['rain_mm']:.1f} mm)")
with tab2:
    st.dataframe(pd.DataFrame(replay.leaderboard()), width="stretch")
    st.caption("Calibrated forecasts, Brier score on 2015-2024 (lower is better).")
