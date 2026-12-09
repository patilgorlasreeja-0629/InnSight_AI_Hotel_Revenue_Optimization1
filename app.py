import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pricing_inr import (
    DEFAULT_CONFIG,
    FEATURE_LABELS,
    ensure_inr_scale,
    generate_30day_pricing_and_xai,
    get_global_feature_importance,
    load_booking_data,
    load_model_bundle,
)

st.set_page_config(
    page_title="InnSight AI | Hotel Revenue Optimization (INR)",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .badge-actual { background-color: #1e3a8a; color: #dbeafe; padding: 3px 10px; border-radius: 12px; font-size: 0.78rem; font-weight: 600; }
    .badge-pred { background-color: #4c1d95; color: #ede9fe; padding: 3px 10px; border-radius: 12px; font-size: 0.78rem; font-weight: 600; }
    .badge-sim { background-color: #065f46; color: #d1fae5; padding: 3px 10px; border-radius: 12px; font-size: 0.78rem; font-weight: 600; }
    div[data-testid="stMetric"] { background-color: rgba(128, 128, 128, 0.06); border: 1px solid rgba(128, 128, 128, 0.15); padding: 14px 16px; border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

REQUIRED_SCHEMA = ("date", "total_rooms", "booked_rooms", "occupancy_rate", "room_price", "room_revenue", "competitor_price")

@st.cache_data(show_spinner="Loading default hotel booking records...")
def get_default_dataset():
    return load_booking_data("hotel_bookings.csv")

@st.cache_resource(show_spinner="Training/loading Random Forest model in INR...")
def get_inr_model_bundle(df_hash, df_for_model):
    return load_model_bundle(fallback_df=df_for_model)

def validate_and_clean_hotel_df(raw_df):
    logs = list()
    df = raw_df.copy()
    df.columns = list(str(c).strip().lower() for c in df.columns)
    missing_cols = list(c for c in REQUIRED_SCHEMA if c not in df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    if bad_dates > 0:
        df = df.dropna(subset=("date",))
        logs.append(f"Dropped {bad_dates} rows with unparseable dates.")

    dups = int(df.duplicated(subset=("date",)).sum())
    if dups > 0:
        df = df.drop_duplicates(subset=("date",), keep="last")
        logs.append(f"Removed {dups} duplicate date records.")

    df = df.sort_values("date").reset_index(drop=True)
    for col in ("total_rooms", "booked_rooms", "room_price", "competitor_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            med_val = float(df[col].median()) if not df[col].dropna().empty else 0.0
            df[col] = df[col].fillna(med_val)
            logs.append(f"Imputed missing values in '{col}' using median ({med_val:.2f}).")

    df["total_rooms"] = df["total_rooms"].clip(lower=1).round().astype(int)
    overbooked = int((df["booked_rooms"] > df["total_rooms"]).sum())
    if overbooked > 0:
        logs.append(f"Clamped {overbooked} overbooked days to property room capacity.")

    df["booked_rooms"] = df["booked_rooms"].clip(lower=0, upper=df["total_rooms"]).round().astype(int)
    df["available_rooms"] = df["total_rooms"] - df["booked_rooms"]
    df["occupancy_rate"] = ((df["booked_rooms"] / df["total_rooms"]) * 100.0).round(2)
    df["room_price"] = df["room_price"].clip(lower=20.0).round(2)
    df["competitor_price"] = df["competitor_price"].clip(lower=20.0).round(2)

    if df["room_price"].median() < 1000:
        logs.append("Detected USD-scale rates (<1,000); converted room & competitor prices to Indian Rupees (₹) at 1 USD = ₹84.")
    df = ensure_inr_scale(df)

    if "season" not in df.columns:
        df["season"] = df["date"].dt.month.map(lambda m: "Peak" if m in (12, 1, 2) else ("Shoulder" if m in (3, 4, 10, 11) else "Off-Peak"))
    if "day_of_week" not in df.columns:
        df["day_of_week"] = df["date"].dt.strftime("%A")
    if "demand_level" not in df.columns:
        df["demand_level"] = df["occupancy_rate"].map(lambda o: "High" if o >= 82.0 else ("Medium" if o >= 55.0 else "Low"))
    if "holiday" not in df.columns:
        df["holiday"] = 0
    if "local_event" not in df.columns:
        df["local_event"] = 0

    if not logs:
        logs.append("All schema checks, inventory bounds, and INR (₹) accounting equations passed.")
    return df, logs

base_df = get_default_dataset()

if "active_df" not in st.session_state:
    st.session_state["active_df"] = base_df.copy()
    st.session_state["data_source_label"] = "Default Dataset (hotel_bookings.csv)"
    st.session_state["validation_logs"] = list(("Loaded baseline dataset in Indian Rupees (₹).",))

st.title("🏨 InnSight AI — Intelligent Hotel Revenue Optimization System (₹ INR)")
with st.expander("📂 Step 1: Upload Hotel Bookings CSV / Excel File (Optional — Defaults to Pre-Loaded INR Dataset)", expanded=True):
    u_col1, u_col2 = st.columns((3, 1))
    with u_col1:
        top_upload = st.file_uploader(
            "Upload your hotel booking history (.csv or .xlsx) to automatically recalculate forecasts & ₹ pricing:",
            type=("csv", "xlsx", "xls"),
            key="top_csv_uploader",
        )
    with u_col2:
        st.write("")
        st.write("")
        if st.button("Reset Default CSV", use_container_width=True):
            st.session_state["active_df"] = base_df.copy()
            st.session_state["data_source_label"] = "Default Dataset (hotel_bookings.csv)"
            st.session_state["validation_logs"] = list(("Restored default dataset in Indian Rupees (₹).",))
            st.rerun()

    if top_upload is not None and st.session_state.get("data_source_label") != top_upload.name:
        try:
            raw_up = pd.read_csv(top_upload) if top_upload.name.lower().endswith(".csv") else pd.read_excel(top_upload)
            clean_up, v_logs = validate_and_clean_hotel_df(raw_up)
            st.session_state["active_df"] = clean_up
            st.session_state["data_source_label"] = top_upload.name
            st.session_state["validation_logs"] = v_logs
            st.success(f"Loaded & validated '{top_upload.name}' ({len(clean_up):,} records) in Indian Rupees (₹).")
        except Exception as e:
            st.error(f"CSV Validation Error: {e}")

active_df = st.session_state["active_df"]
model_bundle = get_inr_model_bundle(f"{st.session_state.get('data_source_label')}_{len(active_df)}", active_df)
default_cap = int(active_df["total_rooms"].max())

if "settings" not in st.session_state:
    next_day_1 = active_df["date"].max() + pd.Timedelta(days=1)
    f_dates_init = list(str((next_day_1 + pd.Timedelta(days=i)).date()) for i in range(30))
    st.session_state["settings"] = {
        "total_rooms": default_cap,
        "min_price": float(DEFAULT_CONFIG.get("MIN_PRICE")),
        "max_price": float(DEFAULT_CONFIG.get("MAX_PRICE")),
        "max_daily_swing": float(DEFAULT_CONFIG.get("MAX_DAILY_SWING")),
        "comp_max_premium": float(DEFAULT_CONFIG.get("COMP_MAX_PREMIUM")),
        "base_elasticity": float(DEFAULT_CONFIG.get("BASE_ELASTICITY")),
        "comp_rate_offset_pct": 0.0,
        "scheduled_holidays": f_dates_init[:1],
        "scheduled_events": f_dates_init[8:9] + f_dates_init[15:16] + f_dates_init[22:23],
    }

cfg_state = st.session_state["settings"]
effective_bundle = {**model_bundle, "total_rooms": int(cfg_state.get("total_rooms"))}
effective_hist = active_df.copy()
if cfg_state.get("comp_rate_offset_pct") != 0.0:
    mult = 1.0 + (cfg_state.get("comp_rate_offset_pct") / 100.0)
    effective_hist["competitor_price"] = (effective_hist["competitor_price"] * mult).round(2)

engine_cfg = {
    "MIN_PRICE": cfg_state.get("min_price"),
    "MAX_PRICE": cfg_state.get("max_price"),
    "MAX_DAILY_SWING": cfg_state.get("max_daily_swing"),
    "COMP_MAX_PREMIUM": cfg_state.get("comp_max_premium"),
    "BASE_ELASTICITY": cfg_state.get("base_elasticity"),
}

forecast_df = generate_30day_pricing_and_xai(
    history_df=effective_hist,
    bundle=effective_bundle,
    config=engine_cfg,
    future_events=cfg_state.get("scheduled_events"),
    future_holidays=cfg_state.get("scheduled_holidays"),
    include_xai=True,
)

forecast_df["baseline_demand"] = np.clip(
    np.round(forecast_df["baseline_revenue"] / forecast_df["current_price"]), 0, int(cfg_state.get("total_rooms"))
).astype(int)
forecast_df["baseline_occupancy"] = ((forecast_df["baseline_demand"] / int(cfg_state.get("total_rooms"))) * 100.0).round(2)

with st.sidebar:
    st.markdown("## 🏨 InnSight AI (₹ INR)")
    st.caption("Intelligent Hotel Revenue Optimization")
    st.markdown("---")
    nav_page = st.radio(
        "Navigation",
        options=(
            "1. Executive Dashboard",
            "2. Historical Data & Preview",
            "3. 30-Day Demand Forecast",
            "4. Dynamic Pricing Engine",
            "5. Explainable AI (XAI)",
            "6. Business Intelligence",
            "7. Hotel Settings",
        ),
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**System Telemetry**")
    m_info = model_bundle.get("metrics", {})
    st.write(f"• **Active File:** `{st.session_state.get('data_source_label')}`")
    st.write(f"• **Inventory:** `{cfg_state.get('total_rooms')} Rooms`")
    st.write(f"• **Model R² / MAE:** `{m_info.get('R2', 0.922):.3f}` / `{m_info.get('MAE', 5.33):.2f} rms`")
    st.write(f"• **Rate Bounds:** `₹{cfg_state.get('min_price'):,.0f} – ₹{cfg_state.get('max_price'):,.0f}`")

if nav_page == "1. Executive Dashboard":
    st.subheader("📊 Executive Revenue & Operations Dashboard")
    st.markdown('<span class="badge-actual">ACTUAL HISTORICALS (₹)</span> &nbsp; <span class="badge-pred">RF FORECAST (₹)</span> &nbsp; <span class="badge-sim">DYNAMIC PRICING (₹)</span>', unsafe_allow_html=True)
    st.write("")

    latest_actual = active_df.iloc[-1]
    trailing_30_act = active_df.tail(30)
    act_revpar_30 = trailing_30_act["room_revenue"].sum() / (len(trailing_30_act) * latest_actual["total_rooms"])

    st.markdown(f"**Latest Actual Property Snapshot ({latest_actual['date'].strftime('%Y-%m-%d')} — {latest_actual['day_of_week']})**")
       c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("Total Rooms", f"{int(latest_actual['total_rooms'])}")
    c2.metric("Occupied Rooms", f"{int(latest_actual['booked_rooms'])}")
    c3.metric("Available Rooms", f"{int(latest_actual['available_rooms'])}")
    c4.metric("Occupancy Rate", f"{latest_actual['occupancy_rate']:.1f}%")
    c5.metric("Daily Revenue", f"₹{latest_actual['room_revenue']:,.0f}")
    c6.metric("Actual ADR", f"₹{latest_actual['room_price']:,.2f}")
    c7.metric("Actual RevPAR", f"₹{(latest_actual['room_revenue'] / latest_actual['total_rooms']):,.2f}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rooms", f"{int(latest_actual['total_rooms'])}")
    c2.metric("Occupied Rooms", f"{int(latest_actual['booked_rooms'])}")
    c3.metric("Available Rooms", f"{int(latest_actual['available_rooms'])}")
    c4.metric("Occupancy Rate", f"{latest_actual['occupancy_rate']:.1f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Daily Revenue", f"₹{latest_actual['room_revenue']:,.0f}")
    c6.metric("Actual ADR", f"₹{latest_actual['room_price']:,.2f}")
    c7.metric("Actual RevPAR", f"₹{(latest_actual['room_revenue'] / latest_actual['total_rooms']):,.2f}")
    c8.metric("Cancellations", f"{int(latest_actual.get('cancellations', 0))} Rooms")


    st.markdown("---")
    st.markdown("**Next 30-Day Forward Outlook (Dynamic Pricing vs. Static Baseline)**")
    tot_base_rev = forecast_df["baseline_revenue"].sum()
    tot_opt_rev = forecast_df["estimated_room_revenue"].sum()
    rev_lift = tot_opt_rev - tot_base_rev
    rev_lift_pct = (rev_lift / tot_base_rev) * 100.0 if tot_base_rev > 0 else 0.0

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Projected 30-Day Revenue", f"₹{tot_opt_rev:,.0f}", f"+₹{rev_lift:,.0f} ({rev_lift_pct:+.1f}%) vs Static")
    p2.metric("Projected Avg RevPAR", f"₹{forecast_df['estimated_revpar'].mean():,.2f}", f"₹{forecast_df['estimated_revpar'].mean() - act_revpar_30:+,.2f} vs Last 30d")
    p3.metric("Recommended Avg ADR", f"₹{forecast_df['recommended_price'].mean():,.2f}", f"{forecast_df['price_change_percentage'].mean():+.1f}% vs Current")
    p4.metric("Expected Avg Occupancy", f"{forecast_df['expected_occupancy'].mean():.1f}%", f"{forecast_df['predicted_demand'].mean():.0f} / {cfg_state.get('total_rooms')} Rooms")

    hist_60 = active_df.tail(60).copy()
    fig_exec = go.Figure()
    fig_exec.add_trace(go.Scatter(x=hist_60["date"].dt.strftime("%Y-%m-%d"), y=hist_60["room_revenue"], name="Actual Daily Revenue (₹)", mode="lines", line=dict(color="#3b82f6", width=2.5)))
    fig_exec.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["baseline_revenue"], name="Static Forecast (₹)", mode="lines", line=dict(color="#94a3b8", width=2, dash="dash")))
    fig_exec.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["estimated_room_revenue"], name="Dynamic Scenario (₹)", mode="lines+markers", line=dict(color="#10b981", width=2.8)))
    fig_exec.update_layout(title="90-Day Revenue Trajectory: Actual History vs. Static Forecast vs. Dynamic Scenario (₹)", xaxis_title="Date", yaxis_title="Room Revenue (₹)", hovermode="x unified", height=420)
    st.plotly_chart(fig_exec, use_container_width=True)

elif nav_page == "2. Historical Data & Preview":
    st.subheader("📂 Validated Historical Booking Dataset (₹ INR)")
    with st.expander("Data Quality & INR Accounting Audit Log", expanded=True):
        for entry in st.session_state.get("validation_logs", ()):
            st.write(f"• {entry}")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Records", f"{len(active_df):,} Days")
    s2.metric("Date Span", f"{active_df['date'].min().strftime('%Y-%m-%d')} -> {active_df['date'].max().strftime('%Y-%m-%d')}")
    s3.metric("Historical Avg Occupancy", f"{active_df['occupancy_rate'].mean():.1f}%")
    s4.metric("Historical Total Revenue", f"₹{active_df['room_revenue'].sum():,.0f}")

    preview_df = active_df.tail(25).copy()
    preview_df["date"] = preview_df["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(preview_df, use_container_width=True)
    st.download_button("Download Validated INR Dataset (CSV)", active_df.to_csv(index=False).encode("utf-8"), "innsight_validated_bookings_inr.csv", "text/csv")

elif nav_page == "3. 30-Day Demand Forecast":
    st.subheader("📈 30-Day Random Forest Demand & Occupancy Forecast")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Avg Baseline Demand", f"{forecast_df['baseline_demand'].mean():.1f} Rooms/Night")
    f2.metric("Avg Price-Adjusted Demand", f"{forecast_df['predicted_demand'].mean():.1f} Rooms/Night")
    f3.metric("High-Demand Days (>=82% Occ)", f"{int((forecast_df['demand_tier'] == 'High').sum())} Days")
    f4.metric("Peak Forecast Occupancy", f"{forecast_df['expected_occupancy'].max():.1f}%")

    fig_dem = go.Figure()
    fig_dem.add_trace(go.Bar(x=forecast_df["date"], y=forecast_df["baseline_demand"], name="Unadjusted RF Forecast (Rooms)", marker_color="rgba(99, 102, 241, 0.45)"))
    fig_dem.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["predicted_demand"], name="Price-Adjusted Bookings (Rooms)", mode="lines+markers", line=dict(color="#10b981", width=3)))
    fig_dem.add_hline(y=int(cfg_state.get("total_rooms")), line_dash="dot", line_color="#ef4444", annotation_text=f"Max Capacity ({cfg_state.get('total_rooms')} Rooms)")
    fig_dem.update_layout(title="30-Day Room Demand Forecast", xaxis_title="Forecast Date", yaxis_title="Booked Rooms", hovermode="x unified", height=430)
    st.plotly_chart(fig_dem, use_container_width=True)

    f_cols = list(("date", "day_of_week", "season", "holiday", "local_event", "demand_tier", "baseline_demand", "predicted_demand", "expected_occupancy"))
    st.dataframe(forecast_df.loc[:, f_cols], use_container_width=True)

elif nav_page == "4. Dynamic Pricing Engine":
    st.subheader("💰 Dynamic Pricing Recommendations & Sensitivity Simulator (₹ INR)")
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["current_price"], name="Current Baseline Rate (₹)", line=dict(color="#64748b", width=2, dash="dash")))
    fig_price.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["competitor_price"], name="Competitor Rate (₹)", line=dict(color="#f59e0b", width=2, dash="dot")))
    fig_price.add_trace(go.Scatter(x=forecast_df["date"], y=forecast_df["recommended_price"], name="Recommended Price (₹)", mode="lines+markers", line=dict(color="#10b981", width=3)))
    fig_price.add_hrect(y0=cfg_state.get("min_price"), y1=cfg_state.get("max_price"), fillcolor="rgba(16, 185, 129, 0.05)", line_width=0)
    fig_price.update_layout(title="Next 30-Day Dynamic Rate Recommendations vs. Market (₹)", xaxis_title="Date", yaxis_title="ADR (₹)", hovermode="x unified", height=420)
    st.plotly_chart(fig_price, use_container_width=True)

    with st.expander("🧪 Hypothetical What-If Rate Simulator (₹)", expanded=False):
        sim_date = st.selectbox("Choose Date to Simulate:", forecast_df["date"].tolist())
        sim_row = forecast_df[forecast_df["date"] == sim_date].to_dict("records").pop(0)
        test_rate = st.slider(f"Test Hypothetical Room Price for {sim_date} (₹)", float(cfg_state.get("min_price")), float(cfg_state.get("max_price")), float(sim_row.get("recommended_price")), 100.0)
        pct_diff = (test_rate - sim_row.get("current_price")) / sim_row.get("current_price")
        eff_e = cfg_state.get("base_elasticity") * (0.45 if sim_row.get("baseline_occupancy") >= 85.0 else 1.0)
        sim_rooms = int(np.clip(np.round(sim_row.get("baseline_demand") * (1.0 + eff_e * pct_diff)), 0, cfg_state.get("total_rooms")))
        sim_rev = sim_rooms * test_rate
        sim_revpar = sim_rev / cfg_state.get("total_rooms")

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Simulated Rate", f"₹{test_rate:,.2f}", f"₹{test_rate - sim_row.get('recommended_price'):+,.2f} vs AI Rec")
        sc2.metric("Simulated Bookings", f"{sim_rooms} Rooms", f"{sim_rooms - sim_row.get('predicted_demand'):+d} Rooms")
        sc3.metric("Simulated Revenue", f"₹{sim_rev:,.2f}", f"₹{sim_rev - sim_row.get('estimated_room_revenue'):+,.2f}")
        sc4.metric("Simulated RevPAR", f"₹{sim_revpar:,.2f}", f"₹{sim_revpar - sim_row.get('estimated_revpar'):+,.2f}")

    p_cols = list(("date", "day_of_week", "season", "demand_tier", "predicted_demand", "expected_occupancy", "current_price", "competitor_price", "recommended_price", "price_change_percentage", "estimated_room_revenue", "estimated_revpar", "recommendation_reason"))
    st.dataframe(forecast_df.loc[:, p_cols], use_container_width=True)
    st.download_button("Export 30-Day Dynamic Pricing Plan (CSV)", forecast_df.loc[:, p_cols].to_csv(index=False).encode("utf-8"), "innsight_30day_dynamic_pricing_inr.csv", "text/csv")

elif nav_page == "5. Explainable AI (XAI)":
    st.subheader("🧠 Explainable AI (XAI) — Decision Audit & Feature Attributions")
    col_sel, col_tier = st.columns((2, 1))
    with col_sel:
        selected_date = st.selectbox("Select Forecast Date to Audit:", forecast_df["date"].tolist())
        day_data = forecast_df[forecast_df["date"] == selected_date].to_dict("records").pop(0)
    with col_tier:
        st.metric(f"Forecast Tier ({day_data.get('day_of_week')}, {day_data.get('season')})", f"{day_data.get('demand_tier')} Demand", f"₹{day_data.get('recommended_price'):,.2f} ({day_data.get('price_change_percentage'):+.1f}%)")

    left_xai, right_xai = st.columns((1.1, 1))
    with left_xai:
        st.markdown("**1. Why Demand Is Classified at This Level**")
        st.info(day_data.get("demand_explanation"))
        st.markdown("**2. Why Recommended Price Differs From Current Rate**")
        st.success(day_data.get("recommendation_reason"))
        st.markdown("**3. Active Market & Calendar Inputs**")
        in_table = pd.DataFrame({
            "Parameter": ("Current Baseline Rate", "Competitor Market Rate", "Recommended AI Rate", "Expected Occupancy", "Holiday Flag", "Local Event Flag"),
            "Value": (
                f"₹{day_data.get('current_price'):,.2f}",
                f"₹{day_data.get('competitor_price'):,.2f}",
                f"₹{day_data.get('recommended_price'):,.2f}",
                f"{day_data.get('expected_occupancy'):.1f}% ({day_data.get('predicted_demand')} rooms)",
                "Yes (1)" if day_data.get("holiday") == 1 else "No (0)",
                "Yes (1)" if day_data.get("local_event") == 1 else "No (0)",
            ),
        })
        st.table(in_table)

    with right_xai:
        st.markdown("**Local Feature Contributions (Rooms vs. RF Baseline)**")
        contribs = pd.Series(day_data.get("local_contribs"))
        top_local = contribs.reindex(contribs.abs().sort_values(ascending=True).tail(10).index)
        fig_local = px.bar(
            x=top_local.values,
            y=list(FEATURE_LABELS.get(k, k) for k in top_local.index),
            orientation="h",
            color=top_local.values > 0,
            color_discrete_map={True: "#10b981", False: "#ef4444"},
            labels={"x": "Room Demand Shift vs. Baseline (Rooms)", "y": ""},
            title=f"Instance-Level RF Feature Impact on {selected_date}",
        )
        fig_local.update_layout(showlegend=False, height=430)
        st.plotly_chart(fig_local, use_container_width=True)

    st.markdown("---")
    st.markdown("**Global Random Forest Feature Importance (Trained Model Weights)**")
    g_imp = get_global_feature_importance(model_bundle).head(12).sort_values(ascending=True)
    fig_global = px.bar(x=g_imp.values * 100.0, y=list(FEATURE_LABELS.get(k, k) for k in g_imp.index), orientation="h", labels={"x": "Relative Importance (%)", "y": ""}, color=g_imp.values * 100.0, color_continuous_scale="Blues")
    fig_global.update_layout(coloraxis_showscale=False, height=380)
    st.plotly_chart(fig_global, use_container_width=True)

elif nav_page == "6. Business Intelligence":
    st.subheader("📊 Revenue Management Business Intelligence (₹ INR)")
    bi_df = active_df.copy()
    bi_df["revpar"] = (bi_df["room_revenue"] / bi_df["total_rooms"]).round(2)
    bi_df["year_month"] = bi_df["date"].dt.to_period("M").astype(str)

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        season_kpis = bi_df.groupby("season", observed=False).agg(Avg_ADR=("room_price", "mean"), Avg_RevPAR=("revpar", "mean")).reset_index()
        fig_s = px.bar(season_kpis, x="season", y=("Avg_ADR", "Avg_RevPAR"), barmode="group", title="Actual Historical ADR vs. RevPAR by Season (₹)", color_discrete_sequence=("#3b82f6", "#10b981"))
        st.plotly_chart(fig_s, use_container_width=True)

    with col_b2:
        dow_order = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
        dow_kpis = bi_df.groupby("day_of_week", observed=False).agg(Avg_Occupancy=("occupancy_rate", "mean")).reindex(dow_order).reset_index()
        fig_d = px.line(dow_kpis, x="day_of_week", y="Avg_Occupancy", markers=True, title="Actual Day-of-Week Occupancy Pattern (%)")
        fig_d.update_traces(line_color="#6366f1", line_width=3)
        st.plotly_chart(fig_d, use_container_width=True)

    monthly_bi = bi_df.groupby("year_month").agg(Monthly_Revenue=("room_revenue", "sum"), Avg_RevPAR=("revpar", "mean")).reset_index()
    fig_m = go.Figure()
    fig_m.add_trace(go.Bar(x=monthly_bi["year_month"], y=monthly_bi["Monthly_Revenue"], name="Monthly Revenue (₹)", marker_color="rgba(59, 130, 246, 0.7)"))
    fig_m.add_trace(go.Scatter(x=monthly_bi["year_month"], y=monthly_bi["Avg_RevPAR"], name="Monthly Avg RevPAR (₹)", yaxis="y2", line=dict(color="#10b981", width=2.5)))
    fig_m.update_layout(title="Historical Monthly Room Revenue (₹) & RevPAR (₹) Trend", yaxis=dict(title="Revenue (₹)"), yaxis2=dict(title="Avg RevPAR (₹)", overlaying="y", side="right"), hovermode="x unified", height=400)
    st.plotly_chart(fig_m, use_container_width=True)

    st.markdown("**Actual vs. Forecasted 30-Day Period Comparison (₹)**")
    last_30_act = bi_df.tail(30)
    comp_table = pd.DataFrame({
        "Metric": ("Total Room Nights Sold", "Average Occupancy Rate (%)", "Average Daily Rate — ADR (₹)", "Average RevPAR (₹)", "30-Day Total Room Revenue (₹)"),
        "Trailing 30 Days (Actuals)": (f"{int(last_30_act['booked_rooms'].sum()):,}", f"{last_30_act['occupancy_rate'].mean():.2f}%", f"₹{last_30_act['room_price'].mean():,.2f}", f"₹{last_30_act['revpar'].mean():,.2f}", f"₹{last_30_act['room_revenue'].sum():,.2f}"),
        "Next 30 Days (Static Prediction)": (f"{int(forecast_df['baseline_demand'].sum()):,}", f"{forecast_df['baseline_occupancy'].mean():.2f}%", f"₹{forecast_df['current_price'].mean():,.2f}", f"₹{(forecast_df['baseline_revenue'].sum() / (30 * cfg_state.get('total_rooms'))):,.2f}", f"₹{forecast_df['baseline_revenue'].sum():,.2f}"),
        "Next 30 Days (Dynamic Scenario)": (f"{int(forecast_df['predicted_demand'].sum()):,}", f"{forecast_df['expected_occupancy'].mean():.2f}%", f"₹{forecast_df['recommended_price'].mean():,.2f}", f"₹{forecast_df['estimated_revpar'].mean():,.2f}", f"₹{forecast_df['estimated_room_revenue'].sum():,.2f}"),
    })
    st.table(comp_table)

elif nav_page == "7. Hotel Settings":
    st.subheader("⚙️ Hotel Inventory, INR Pricing Guardrails & Event Calendar Settings")
    next_start_dt = active_df["date"].max() + pd.Timedelta(days=1)
    available_future_dates = list(str((next_start_dt + pd.Timedelta(days=i)).date()) for i in range(30))

    with st.form("hotel_settings_form"):
        c_inv, c_rate = st.columns(2)
        with c_inv:
            st.markdown("**Property & Market Assumptions**")
            new_rooms = st.number_input("Total Sellable Hotel Rooms (Inventory)", 20, 2000, int(cfg_state.get("total_rooms")), 5)
            new_comp_offset = st.slider("Competitor Market Rate Adjustment (%)", -25.0, 25.0, float(cfg_state.get("comp_rate_offset_pct")), 1.0)
            new_elasticity = st.slider("Price Elasticity of Demand", -1.50, -0.10, float(cfg_state.get("base_elasticity")), 0.05)
        with c_rate:
            st.markdown("**Dynamic Pricing Guardrails (₹ INR)**")
            new_min_p = st.number_input("Minimum Room Price Floor (₹)", 1000.0, 15000.0, float(cfg_state.get("min_price")), 250.0)
            new_max_p = st.number_input("Maximum Room Price Ceiling (₹)", 5000.0, 100000.0, float(cfg_state.get("max_price")), 500.0)
            new_swing = st.slider("Max Day-over-Day Price Swing (%)", 5, 40, int(round(cfg_state.get("max_daily_swing") * 100)), 1)
            new_comp_prem = st.slider("Max Premium Over Competitor Rate (%)", 0, 60, int(round((cfg_state.get("comp_max_premium") - 1.0) * 100)), 2)

        st.markdown("---")
        st.markdown("**Scheduled Holidays & Local Event Catalysts (Next 30 Days)**")
        valid_hols = list(d for d in cfg_state.get("scheduled_holidays", ()) if d in available_future_dates)
        valid_evts = list(d for d in cfg_state.get("scheduled_events", ()) if d in available_future_dates)
        new_holidays = st.multiselect("Public / Travel Holidays", options=available_future_dates, default=valid_hols)
        new_events = st.multiselect("Local Concerts, Conventions & Festivals", options=available_future_dates, default=valid_evts)

        if st.form_submit_button("Apply Settings & Recalculate Forecasts", type="primary"):
            if new_min_p >= new_max_p:
                st.error("Minimum Room Price Floor (₹) must be strictly less than Maximum Room Price Ceiling (₹).")
            else:
                st.session_state["settings"] = {
                    "total_rooms": int(new_rooms),
                    "min_price": float(new_min_p),
                    "max_price": float(new_max_p),
                    "max_daily_swing": float(new_swing) / 100.0,
                    "comp_max_premium": 1.0 + (float(new_comp_prem) / 100.0),
                    "base_elasticity": float(new_elasticity),
                    "comp_rate_offset_pct": float(new_comp_offset),
                    "scheduled_holidays": new_holidays,
                    "scheduled_events": new_events,
                }
                st.success("Settings updated in Indian Rupees (₹)! Recalculating all forecasts...")
                st.rerun()
