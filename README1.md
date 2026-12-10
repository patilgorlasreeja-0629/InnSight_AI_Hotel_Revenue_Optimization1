# 🏨 InnSight AI — Intelligent Hotel Revenue Optimization System

**Live Application:** https://streamlit.app

**InnSight AI** is an end-to-end machine learning revenue management platform built to forecast daily hotel room demand, optimize dynamic room rates (ADR) in Indian Rupees (`₹`), maximize RevPAR, and explain every pricing decision using instance-level Random Forest feature attributions.

## ✨ Key Features
- **Executive Operations Dashboard:** Real-time property snapshot (total rooms, occupied rooms, available rooms, occupancy rate, daily revenue, ADR, and RevPAR) alongside a 30-day forward revenue projection.
- **CSV / Excel Data Ingestion & Validation:** Self-service upload with automated schema checks, capacity bounds enforcement, and accounting validation.
- **30-Day Random Forest Demand Forecasting:** Leak-free autoregressive time-series model leveraging historical occupancy lags (`occ_lag_1`, `occ_lag_7`, `occ_lag_14`, rolling 7/14-day windows), cyclical seasonality, competitor rates, weekends, holidays, and local events.
- **Guardrailed Dynamic Pricing & Simulator:** Combines price-elasticity modeling with configurable rate floors/ceilings, competitor positioning caps, a `±15%` max day-over-day volatility cap, and a single-date What-If rate simulator.
- **Explainable AI (XAI) Decision Audit:** Decomposes individual daily predictions across Random Forest decision paths to show exact signed room shifts per feature alongside deterministic pricing rule breakdowns.
- **Business Intelligence & Live Settings:** Seasonal ADR vs. RevPAR analytics, day-of-week occupancy curves, and live controls for property inventory, rate guardrails, and upcoming event calendars.

## 📁 Repository Structure
- `app.py` — Interactive multi-view Streamlit web application
- `innsight_core.py` — Modular demand forecasting, dynamic pricing, and XAI engine
- `demand_model.pkl` — Trained Random Forest Regressor model artifact
- `hotel_bookings.csv` — Validated historical hotel booking dataset
- `requirements.txt` — Python dependencies for Streamlit Community Cloud

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
