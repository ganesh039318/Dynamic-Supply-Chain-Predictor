
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Dynamic Supply Chain Predictor",
    page_icon="📦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
PREDICTIONS_FILE = BASE_DIR / "data" / "inventory_predictions.csv"
API_URL = "http://127.0.0.1:5000/predict"

st.title("📦 Dynamic Supply Chain & Inventory Predictor")
st.caption("AI-powered demand forecasting and inventory risk monitoring")

st.sidebar.header("Dashboard Navigation")
page = st.sidebar.radio("Choose section", ["Overview", "Live Prediction"])


def load_csv(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as exc:
            st.error(f"Could not read {path.name}: {exc}")
    return pd.DataFrame()


if page == "Overview":
    st.subheader("Inventory Overview")
    df = load_csv(PREDICTIONS_FILE)

    if df.empty:
        st.warning("Inventory predictions file was not found or is empty.")
    else:
        status_col = "Stock Status"
        demand_col = "Predicted Demand"
        inventory_col = "Inventory Level"
        order_col = "Recommended Order"

        if status_col not in df.columns:
            st.error(f"Missing expected column: {status_col}")
        else:
            total_items = len(df)
            stockout_count = int((df[status_col] == "Stockout Risk").sum())
            overstock_count = int((df[status_col] == "Overstock Risk").sum())
            balanced_count = int((df[status_col] == "Balanced").sum())

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Records", f"{total_items:,}")
            c2.metric("Stockout Risk", f"{stockout_count:,}")
            c3.metric("Overstock Risk", f"{overstock_count:,}")
            c4.metric("Balanced", f"{balanced_count:,}")

            st.markdown("### Stock Status Distribution")
            status_counts = (
                df[status_col].value_counts()
                .reindex(["Stockout Risk", "Overstock Risk", "Balanced"])
                .fillna(0).astype(int)
            )
            st.bar_chart(status_counts)

            if demand_col in df.columns and inventory_col in df.columns:
                st.markdown("### Inventory vs Predicted Demand")
                st.line_chart(df[[inventory_col, demand_col]].head(100))

            st.markdown("### Inventory Prediction Records")
            search = st.text_input("Search by Store ID, Product ID or Category")
            filtered = df.copy()

            searchable = [
                c for c in ["Store ID", "Product ID", "Category"]
                if c in filtered.columns
            ]

            if search and searchable:
                mask = pd.Series(False, index=filtered.index)
                for col in searchable:
                    mask |= filtered[col].astype(str).str.contains(
                        search, case=False, na=False
                    )
                filtered = filtered[mask]

            st.dataframe(filtered, use_container_width=True, hide_index=True)

            if order_col in df.columns:
                st.metric(
                    "Total Recommended Units to Order",
                    f"{int(df[order_col].sum()):,}"
                )


elif page == "Live Prediction":
    st.subheader("Run a New Demand Prediction")
    st.info("Make sure Flask API is running at http://127.0.0.1:5000")

    with st.form("prediction_form"):
        st.markdown("### Product and Store Details")

        c1, c2 = st.columns(2)

        with c1:
            date = st.date_input("Date")
            store_id = st.selectbox(
                "Store ID", ["S1", "S2", "S3", "S4", "S5"]
            )
            product_id = st.selectbox(
                "Product ID", [f"P{i}" for i in range(1, 21)]
            )
            category = st.selectbox(
                "Category",
                ["Electronics", "Clothing", "Groceries", "Furniture", "Toys"]
            )
            region = st.selectbox(
                "Region", ["North", "South", "East", "West", "Central"]
            )
            inventory = st.number_input(
                "Inventory Level", min_value=0.0, value=50.0
            )
            price = st.number_input(
                "Price", min_value=0.0, value=100.0
            )

        with c2:
            discount = st.number_input(
                "Discount (%)", min_value=0.0, max_value=100.0, value=0.0
            )
            weather = st.selectbox(
                "Weather Condition",
                ["Sunny", "Rainy", "Cloudy", "Snowy"]
            )
            promotion = st.selectbox("Promotion", [0, 1])
            competitor_price = st.number_input(
                "Competitor Pricing", min_value=0.0, value=100.0
            )
            seasonality = st.selectbox(
                "Seasonality", ["Spring", "Summer", "Autumn", "Winter"]
            )
            epidemic = st.selectbox("Epidemic", [0, 1])

        submitted = st.form_submit_button(
            "Predict Demand", use_container_width=True
        )

    if submitted:
        payload = {
            "Date": date.strftime("%Y-%m-%d"),
            "Store ID": store_id,
            "Product ID": product_id,
            "Category": category,
            "Region": region,
            "Inventory Level": inventory,
            "Price": price,
            "Discount": discount,
            "Weather Condition": weather,
            "Promotion": promotion,
            "Competitor Pricing": competitor_price,
            "Seasonality": seasonality,
            "Epidemic": epidemic
        }

        try:
            with st.spinner("Predicting demand..."):
                response = requests.post(
                    API_URL, json=payload, timeout=30
                )

            if response.ok:
                result = response.json()

                st.success("Prediction completed successfully!")

                r1, r2, r3 = st.columns(3)
                r1.metric(
                    "Predicted Demand",
                    result["predicted_demand"]
                )
                r2.metric(
                    "Recommended Order",
                    result["recommended_order"]
                )
                r3.metric(
                    "Inventory Level",
                    result["inventory_level"]
                )

                status = result["stock_status"]

                if status == "Stockout Risk":
                    st.error(f"⚠️ {status}")
                elif status == "Overstock Risk":
                    st.warning(f"📦 {status}")
                else:
                    st.success(f"✅ {status}")

            else:
                st.error(f"API Error ({response.status_code}): {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("Flask API is not running. Start python app.py first.")
        except requests.exceptions.RequestException as exc:
            st.error(f"Request failed: {exc}")
        except (KeyError, ValueError) as exc:
            st.error(f"Invalid API response: {exc}")
