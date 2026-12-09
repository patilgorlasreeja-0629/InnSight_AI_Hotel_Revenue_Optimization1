import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pricing_engine import (
    DEFAULT_CONFIG, FEATURE_LABELS, load_model_bundle,
    load_booking_data, get_global_feature_importance, generate_30day_pricing_and_xai
)

st.set_page_config(page_title="InnSight AI — Revenue Optimization", page_icon="🏨", layout="wide")

@st.cache_resource
def get_bundle():
    return load_model_bundle("demand_model.pkl")

@st.cache_data
def get_history():
    return load_booking_data("hotel_bookings.csv")

bundle = get_bundle()
df_hist = get_history()
total_rooms = int(bundle.get("total_rooms", 150))
metrics = bundle.get("metrics", {})

st.sidebar.title("InnSight AI Controls")
min_p = st.sidebar.slider("Min Room Price ($)", 70, 180, int(DEFAULT_CONFIG.get("MIN_PRICE")), 5)
max_p = st.sidebar.slider("Max Room Price ($)", 220, 450, int(DEFAULT_CONFIG.get("MAX_PRICE")), 10)
swing = st.sidebar.slider("Max Daily Price Swing (%)", 5, 30, int(DEFAULT_CONFIG.get("MAX_DAILY_SWING") * 100), 1) / 100.0
comp_cap = st.sidebar.slider("Max Competitor Premium (%)", 5, 40, int((DEFAULT_CONFIG.get("COMP_MAX_PREMIUM") - 1.0) * 100), 1)

next_start = df_hist["date"].max() + pd.Timedelta(days=1)
f_dates = list(str((next_start + pd.Timedelta(days=i)).date()) for i in range(30))
sel_hols = st.sidebar.multiselect("Scheduled Holidays", options=f_dates, default=f_dates[:1])
sel_evts = st.sidebar.multiselect("Scheduled Local Events", options=f_dates, default=f_dates[8:9] + f_dates[15:16])

cfg = {
    "MIN_PRICE": float(min_p), "MAX_PRICE": float(max_p), "MAX_DAILY_SWING": float(swing),
    "COMP_MAX_PREMIUM": 1.0 + (comp_cap / 100.0), "BASE_ELASTICITY": DEFAULT_CONFIG.get("BASE_ELASTICITY")
}
forecast_df = generate_30day_pricing_and_xai(df_hist, bundle, config=cfg, future_events=sel_evts, future_holidays=sel_hols)

st.title("InnSight AI — Intelligent Hotel Revenue Optimization System")
st.caption(f"Capacity: {total_rooms} Rooms | Model Test R2: {metrics.get('R2', 'N/A')} | MAE: {metrics.get('MAE', 'N/A')} Rooms")

base_rev = forecast_df["baseline_revenue"].sum()
opt_rev = forecast_df["estimated_room_revenue"].sum()
lift = opt_rev - base_rev

c1, c2, c3, c4 = st.columns(4)
c1.metric("30-Day Optimized Revenue", f"${opt_rev:,.0f}", f"+${lift:,.0f} ({(lift/base_rev)*100:+.1f}%)")
c2.metric("Avg Daily RevPAR", f"${forecast_df['estimated_revpar'].mean():.2f}")
c3.metric("Avg Recommended ADR", f"${forecast_df['recommended_price'].mean():.2f}")
c4.metric("Avg Expected Occupancy", f"{forecast_df['expected_occupancy'].mean():.1f}%")

tab1, tab2, tab3 = st.tabs(("30-Day Pricing Plan", "Explainable AI (XAI)", "Historical EDA"))
with tab1:
    fig_p = go.Figure()
    fig_p.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["current_price"], name="Current ($)", line=dict(dash="dash", color="gray")))
    fig_p.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["competitor_price"], name="Competitor ($)", line=dict(dash="dot", color="orange")))
    fig_p.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["recommended_price"], name="Recommended ($)", mode="lines+markers", line=dict(color="#10b981", width=3)))
    st.plotly_chart(fig_p, use_container_width=True)
    show_cols = list(("date", "day_of_week", "season", "demand_tier", "predicted_demand", "expected_occupancy", "current_price", "competitor_price", "recommended_price", "price_change_percentage", "estimated_room_revenue", "estimated_revpar", "recommendation_reason"))
    st.dataframe(forecast_df.loc[:, show_cols], use_container_width=True)

with tab2:
    chosen = st.selectbox("Select Date to Inspect:", forecast_df["date"].tolist())
    row = forecast_df[forecast_df["date"] == chosen].iloc.item(0) if hasattr(forecast_df[forecast_df["date"] == chosen].iloc, 'item') else forecast_df[forecast_df["date"] == chosen].to_dict("records")[0]
    st.info(f"Demand Reasoning ({row.get('demand_tier')}): {row.get('demand_explanation')}")
    st.success(f"Pricing Rules: {row.get('recommendation_reason')}")
    lc = pd.Series(row.get("local_contribs"))
    top_c = lc.reindex(lc.abs().sort_values(ascending=True).tail(8).index)
    fig_x = px.bar(x=top_c.values, y=list(FEATURE_LABELS.get(k, k) for k in top_c.index), orientation="h", color=top_c.values > 0, color_discrete_map={True: "#10b981", False: "#ef4444"}, labels={"x": "Room Shift", "y": "Feature"}, title=f"Local RF Feature Impact ({chosen})")
    fig_x.update_layout(showlegend=False)
    st.plotly_chart(fig_x, use_container_width=True)

with tab3:
    fig_h = px.line(df_hist.tail(365), x="date", y="room_revenue", color="season", title="Trailing 365-Day Room Revenue by Season")
    st.plotly_chart(fig_h, use_container_width=True)
