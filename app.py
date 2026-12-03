from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the trained model and preprocessing pipeline
model_path = os.path.join(BASE_DIR, "models", "random_forest_model.pkl")
preprocessor_path = os.path.join(BASE_DIR, "models", "preprocessor.pkl")

model = joblib.load(model_path)
preprocessor = joblib.load(preprocessor_path)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Dynamic Supply Chain & Inventory Predictor API",
        "status": "Running"
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Send a valid JSON object"}), 400

        required_fields = [
            "Date", "Store ID", "Product ID", "Category",
            "Region", "Inventory Level", "Price", "Discount",
            "Weather Condition", "Promotion", "Competitor Pricing",
            "Seasonality", "Epidemic"
        ]

        missing_fields = [
            field for field in required_fields if field not in data
        ]

        if missing_fields:
            return jsonify({
                "error": "Missing required fields",
                "fields": missing_fields
            }), 400

        date = pd.to_datetime(data["Date"], errors="raise")

        input_data = pd.DataFrame([{
            "Store ID": str(data["Store ID"]),
            "Product ID": str(data["Product ID"]),
            "Category": str(data["Category"]),
            "Region": str(data["Region"]),
            "Inventory Level": float(data["Inventory Level"]),
            "Price": float(data["Price"]),
            "Discount": float(data["Discount"]),
            "Weather Condition": str(data["Weather Condition"]),
            "Promotion": int(data["Promotion"]),
            "Competitor Pricing": float(data["Competitor Pricing"]),
            "Seasonality": str(data["Seasonality"]),
            "Epidemic": int(data["Epidemic"]),
            "Year": date.year,
            "Month": date.month,
            "Day": date.day,
            "DayOfWeek": date.dayofweek,
            "IsWeekend": int(date.dayofweek >= 5)
        }])

        encoded_input = preprocessor.transform(input_data)
        predicted_demand = float(model.predict(encoded_input)[0])
        inventory_level = float(data["Inventory Level"])

        if inventory_level < predicted_demand:
            stock_status = "Stockout Risk"
        elif inventory_level > predicted_demand * 1.5:
            stock_status = "Overstock Risk"
        else:
            stock_status = "Balanced"

        recommended_order = max(
            0, int(np.ceil(predicted_demand - inventory_level))
        )

        return jsonify({
            "predicted_demand": round(predicted_demand, 2),
            "inventory_level": inventory_level,
            "stock_status": stock_status,
            "recommended_order": recommended_order
        })

    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed: " + str(error)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
