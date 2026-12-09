# InnSight AI — Intelligent Hotel Revenue Optimization System

End-to-end machine learning hotel demand forecasting, dynamic pricing optimization, and Explainable AI (XAI) application built for GitHub and Streamlit Community Cloud.

## Repository Files
- `app.py` — Standalone Streamlit web dashboard
- `pricing_engine.py` — Independently importable demand forecasting, dynamic pricing, and XAI engine
- `demand_model.pkl` — Serialized Random Forest model bundle
- `hotel_bookings.csv` — Cleaned, validated, and feature-engineered dataset
- `requirements.txt` — Production Python dependencies

## Deployment
1. **Run Locally:**
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
2. **Deploy on Streamlit Cloud:**
   Push all files to a GitHub repository, connect the repo on [share.streamlit.io](https://streamlit.io), set the main file path to `app.py`, and click **Deploy**.
