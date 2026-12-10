from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DEFAULT_CONFIG = {
    "MIN_PRICE": 3500.0,
    "MAX_PRICE": 25000.0,
    "MAX_DAILY_SWING": 0.15,
    "COMP_MAX_PREMIUM": 1.22,
    "BASE_ELASTICITY": -0.65,
}

FEATURE_COLS = [
    "year", "month", "day", "day_of_week_num", "day_of_year",
    "is_weekend", "month_sin", "month_cos", "season_encoded",
    "room_price", "competitor_price", "price_spread", "price_index",
    "holiday", "local_event",
    "occ_lag_1", "occ_lag_7", "occ_lag_14", "occ_roll_7_mean", "occ_roll_14_mean",
]

FEATURE_LABELS = {
    "occ_lag_1": "Yesterday Occupancy (%)",
    "occ_lag_7": "Same-Weekday Last Week Occ (%)",
    "occ_lag_14": "2-Weeks-Ago Occupancy (%)",
    "occ_roll_7_mean": "7-Day Rolling Avg Occupancy (%)",
    "occ_roll_14_mean": "14-Day Rolling Avg Occupancy (%)",
    "room_price": "Published Room Rate (₹)",
    "competitor_price": "Competitor Market Rate (₹)",
    "price_spread": "Price Spread vs. Competitor (₹)",
    "price_index": "Price Index (Hotel / Competitor)",
    "is_weekend": "Weekend Stay Night (Fri/Sat)",
    "holiday": "Public / Travel Holiday Flag",
    "local_event": "Local Event / Conference Flag",
    "season_encoded": "Seasonal Demand Tier",
    "month": "Calendar Month",
    "month_sin": "Seasonal Cycle (Sin)",
    "month_cos": "Seasonal Cycle (Cos)",
    "day_of_week_num": "Day of Week",
    "day_of_year": "Day of Year",
    "day": "Day of Month",
    "year": "Calendar Year",
}

def get_season_info(month):
    if month in (12, 1, 2):
        return 2, "Peak"
    if month in (3, 4, 10, 11):
        return 1, "Shoulder"
    return 0, "Off-Peak"

def ensure_inr_scale(df):
    """Converts USD-scale rates (<1000) to Indian Rupees (1 USD = 84 INR) if needed."""
    out = df.copy()
    if out["room_price"].median() < 1000:
        out["room_price"] = (out["room_price"] * 84.0).round(2)
        out["competitor_price"] = (out["competitor_price"] * 84.0).round(2)
    out["room_revenue"] = (out["booked_rooms"] * out["room_price"]).round(2)
    return out

def load_booking_data(csv_path="hotel_bookings.csv"):
    p = Path(csv_path) if Path(csv_path).exists() else Path(__file__).resolve().parent / csv_path
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return ensure_inr_scale(df)

def _train_bundle_from_df(df):
    df = ensure_inr_scale(df).copy()
    df["year"], df["month"], df["day"] = df["date"].dt.year, df["date"].dt.month, df["date"].dt.day
    df["day_of_week_num"], df["day_of_year"] = df["date"].dt.dayofweek, df["date"].dt.dayofyear
    df["is_weekend"] = df["day_of_week_num"].isin((4, 5)).astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12).round(4)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12).round(4)
    df["season_encoded"] = df["month"].apply(lambda m: get_season_info(m)[0])
    df["price_spread"] = (df["room_price"] - df["competitor_price"]).round(2)
    df["price_index"] = (df["room_price"] / df["competitor_price"]).round(4)
    df["occ_lag_1"] = df["occupancy_rate"].shift(1)
    df["occ_lag_7"] = df["occupancy_rate"].shift(7)
    df["occ_lag_14"] = df["occupancy_rate"].shift(14)
    df["occ_roll_7_mean"] = df["occupancy_rate"].shift(1).rolling(7).mean().round(2)
    df["occ_roll_14_mean"] = df["occupancy_rate"].shift(1).rolling(14).mean().round(2)

    df_m = df.dropna(subset=("occ_lag_14", "occ_roll_14_mean")).reset_index(drop=True)
    split = int(len(df_m) * 0.80)
    train_df, test_df = df_m.iloc[:split], df_m.iloc[split:]
    model = RandomForestRegressor(
        n_estimators=200, max_depth=14, min_samples_split=5,
        min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=-1
    )
    model.fit(train_df[FEATURE_COLS], train_df["booked_rooms"])
    cap = int(df["total_rooms"].max())
    preds = np.clip(np.round(model.predict(test_df[FEATURE_COLS])), 0, cap)
    return {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "total_rooms": cap,
        "metrics": {
            "MAE": round(float(mean_absolute_error(test_df["booked_rooms"], preds)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(test_df["booked_rooms"], preds))), 3),
            "R2": round(float(r2_score(test_df["booked_rooms"], preds)), 4),
        },
    }

def load_model_bundle(model_path="demand_model.pkl", fallback_df=None):
    if fallback_df is not None:
        return _train_bundle_from_df(fallback_df)
    p = Path(model_path) if Path(model_path).exists() else Path(__file__).resolve().parent / model_path
    try:
        if p.exists():
            b = joblib.load(p)
            return b
    except Exception:
        pass
    return _train_bundle_from_df(load_booking_data("hotel_bookings.csv"))

def compute_rf_instance_contributions(model, X_single_df, feature_names):
    X_arr = X_single_df.loc[:, feature_names].to_numpy(dtype=np.float32)
    n_trees = len(model.estimators_)
    total_bias, total_contrib = 0.0, np.zeros(len(feature_names), dtype=float)
    for est in model.estimators_:
        tree = est.tree_
        ind = tree.decision_path(X_arr)
        nodes = ind.indices[int(ind.indptr.item(0)):int(ind.indptr.item(1))]
        total_bias += float(tree.value[0, 0, 0])
        for i in range(len(nodes) - 1):
            c_node, n_node = int(nodes.item(i)), int(nodes.item(i + 1))
            f_idx = int(tree.feature.item(c_node))
            if f_idx >= 0:
                total_contrib[f_idx] += float(tree.value[n_node, 0, 0]) - float(tree.value[c_node, 0, 0])
    return round(total_bias / n_trees, 2), pd.Series(total_contrib / n_trees, index=feature_names).round(2)

def get_global_feature_importance(bundle):
    return pd.Series(bundle.get("model").feature_importances_, index=bundle.get("feature_cols")).sort_values(ascending=False)

def generate_30day_pricing_and_xai(history_df, bundle, config=None, future_events=None, future_holidays=None, include_xai=True):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    model, feat_cols = bundle.get("model"), bundle.get("feature_cols")
    capacity = int(bundle.get("total_rooms", 150))
    evts, hols = set(future_events or ()), set(future_holidays or ())

    hist = ensure_inr_scale(history_df.sort_values("date").copy())
    last_date = hist["date"].max()
    occ_buf = list(hist["occupancy_rate"].tail(14).values)
    rec30 = hist.tail(30)
    base_p = float(rec30["room_price"].median())
    base_cp = float(rec30["competitor_price"].median())
    prev_p = float(hist["room_price"].iloc[-1])

    rows = []
    for step in range(1, 31):
        dt = last_date + pd.Timedelta(days=step)
        d_str, m, dow = str(dt.date()), dt.month, dt.dayofweek
        is_wknd, (s_code, s_name) = int(dow in (4, 5)), get_season_info(m)
        is_hol, is_evt = int(d_str in hols), int(d_str in evts)

        s_mult = 1.08 if s_name == "Peak" else (1.00 if s_name == "Shoulder" else 0.92)
        w_mult = 1.06 if is_wknd else 1.00
        cur_p = round(base_p * s_mult * w_mult, 2)
        comp_p = round(base_cp * s_mult * w_mult * (1.10 if (is_hol or is_evt) else 1.0), 2)

        row_d = {
            "year": dt.year, "month": m, "day": dt.day, "day_of_week_num": dow, "day_of_year": dt.dayofyear,
            "is_weekend": is_wknd, "month_sin": round(np.sin(2 * np.pi * m / 12), 4),
            "month_cos": round(np.cos(2 * np.pi * m / 12), 4), "season_encoded": s_code,
            "room_price": cur_p, "competitor_price": comp_p, "price_spread": round(cur_p - comp_p, 2),
            "price_index": round(cur_p / comp_p, 4), "holiday": is_hol, "local_event": is_evt,
            "occ_lag_1": occ_buf[-1], "occ_lag_7": occ_buf[-7], "occ_lag_14": occ_buf[-14],
            "occ_roll_7_mean": round(float(np.mean(occ_buf[-7:])), 2),
            "occ_roll_14_mean": round(float(np.mean(occ_buf[-14:])), 2),
        }
        X_step = pd.DataFrame([row_d]).loc[:, feat_cols]
        base_rooms = int(np.clip(np.round(model.predict(X_step).item(0)), 0, capacity))
        base_occ = round((base_rooms / capacity) * 100.0, 2)
        tier = "High" if base_occ >= 82.0 else ("Medium" if base_occ >= 55.0 else "Low")

        adj, rules = 1.0, []
        if base_occ >= 88.0:
            adj += 0.14; rules.append(f"+14% compression ({base_occ:.1f}% occ)")
        elif base_occ >= 75.0:
            adj += 0.07; rules.append(f"+7% strong demand ({base_occ:.1f}% occ)")
        elif base_occ < 55.0:
            adj -= 0.10; rules.append(f"-10% low-occ stimulus ({base_occ:.1f}% occ)")
        if is_evt and is_hol:
            adj += 0.12; rules.append("+12% holiday+event surge")
        elif is_evt:
            adj += 0.08; rules.append("+8% local event lift")
        elif is_hol:
            adj += 0.09; rules.append("+9% holiday premium")
        if is_wknd:
            adj += 0.05; rules.append("+5% weekend premium")
        if s_name == "Peak":
            adj += 0.03; rules.append("+3% Peak season")
        elif s_name == "Off-Peak" and base_occ < 65.0:
            adj -= 0.04; rules.append("-4% Off-Peak stimulus")

        raw_t = round(cur_p * adj, 2)
        if raw_t < comp_p * 0.94 and base_occ >= 70.0:
            raw_t = round(comp_p * 0.98, 2); rules.append("Aligned to competitor rate")
        elif raw_t > comp_p * cfg.get("COMP_MAX_PREMIUM") and base_occ < 90.0:
            raw_t = round(comp_p * cfg.get("COMP_MAX_PREMIUM"), 2); rules.append("Capped at competitor ceiling")

        sw = cfg.get("MAX_DAILY_SWING")
        sm = float(np.clip(raw_t, prev_p * (1.0 - sw), prev_p * (1.0 + sw)))
        if round(sm, 2) != raw_t:
            rules.append(f"Smoothed (+/-{int(sw*100)}% daily cap)")
        rec_p = round(float(np.clip(sm, cfg.get("MIN_PRICE"), cfg.get("MAX_PRICE"))), 2)

        pct_chg = (rec_p - cur_p) / cur_p
        elast = cfg.get("BASE_ELASTICITY") * (0.45 if base_occ >= 85.0 else 1.0)
        opt_rooms = int(np.clip(np.round(base_rooms * (1.0 + elast * pct_chg)), 0, capacity))
        opt_occ = round((opt_rooms / capacity) * 100.0, 2)
        opt_rev = round(opt_rooms * rec_p, 2)

        d_why, l_dict = "", {}
        if include_xai:
            bias, lc = compute_rf_instance_contributions(model, X_step, feat_cols)
            l_dict = lc.to_dict()
            top_p = lc[lc > 0].sort_values(ascending=False).head(3)
            top_n = lc[lc < 0].sort_values(ascending=True).head(3)
            if tier == "High":
                drv = ", ".join(f"{FEATURE_LABELS.get(k, k)}={row_d.get(k)} (+{v:.1f})" for k, v in top_p.items())
                d_why = f"HIGH demand ({base_occ:.1f}% base occ) above RF baseline ({bias:.1f} rooms) due to: {drv}."
            elif tier == "Low":
                drv = ", ".join(f"{FEATURE_LABELS.get(k, k)}={row_d.get(k)} ({v:.1f})" for k, v in top_n.items())
                d_why = f"LOW demand ({base_occ:.1f}% base occ) below RF baseline ({bias:.1f} rooms) due to: {drv}."
            else:
                d_why = f"MEDIUM demand ({base_occ:.1f}% base occ, {base_rooms}/{capacity} rooms) near RF baseline ({bias:.1f} rooms)."

        p_why = f"₹{cur_p:,.2f} -> ₹{rec_p:,.2f} ({pct_chg*100:+.1f}%): " + ("; ".join(rules) if rules else "Market parity") + "."
        occ_buf.append(opt_occ)
        prev_p = rec_p
                rows.append({
            "date": d_str, "day_of_week": dt.strftime("%a"), "season": s_name,
            "holiday": is_hol, "local_event": is_evt, "demand_tier": tier,
            "predicted_demand": opt_rooms, "expected_occupancy": opt_occ, "current_price": cur_p,
            "competitor_price": comp_p, "recommended_price": rec_p, "price_change_percentage": round(pct_chg * 100, 2),
            "baseline_revenue": round(base_rooms * cur_p, 2), "estimated_room_revenue": opt_rev,
            "estimated_revpar": round(opt_rev / capacity, 2), "demand_explanation": d_why,
            "recommendation_reason": p_why, "local_contribs": l_dict
        })

    return pd.DataFrame(rows)
