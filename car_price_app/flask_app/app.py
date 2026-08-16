import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ----------------------------------------------------------------------------
# Load model once at startup
# ----------------------------------------------------------------------------
MODEL = joblib.load("car_price_model.pkl")

PRE = MODEL.named_steps["preprocessor"]
ENCODER = PRE.named_transformers_["cat"].named_steps["encoder"]
CAT_COLS = PRE.transformers[1][2]  # ['name','fuel','seller_type','transmission','owner','max_power']
CATS = dict(zip(CAT_COLS, [list(c) for c in ENCODER.categories_]))

NAMES = sorted(CATS["name"])
BRANDS = sorted({n.split(" ")[0] for n in NAMES})
FUELS = CATS["fuel"]
SELLERS = CATS["seller_type"]
TRANSMISSIONS = CATS["transmission"]
OWNERS = CATS["owner"]

POWER_NUMERIC = []
for p in CATS["max_power"]:
    try:
        POWER_NUMERIC.append((float(p), p))
    except ValueError:
        continue
POWER_NUMERIC.sort()


def nearest_power_string(value):
    if not POWER_NUMERIC:
        return str(value)
    closest = min(POWER_NUMERIC, key=lambda pair: abs(pair[0] - value))
    return closest[1]


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        brands=BRANDS,
        names_by_brand={b: [n for n in NAMES if n.split(" ")[0] == b] for b in BRANDS},
        fuels=FUELS,
        sellers=SELLERS,
        transmissions=TRANSMISSIONS,
        owners=OWNERS,
    )


@app.route("/api/models/<brand>")
def models_for_brand(brand):
    matched = [n for n in NAMES if n.split(" ")[0] == brand]
    return jsonify(matched)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        km_driven = float(data["km_driven"])
        mileage = float(data["mileage"])
        engine = float(data["engine"])
        seats = int(data["seats"])
        car_age = float(data["car_age"])
        name = data["name"]
        fuel = data["fuel"]
        seller_type = data["seller_type"]
        transmission = data["transmission"]
        owner = data["owner"]
        max_power = float(data["max_power"])

        power_str = nearest_power_string(max_power)

        row = pd.DataFrame([{
            "km_driven": km_driven,
            "mileage(km/ltr/kg)": mileage,
            "engine": engine,
            "seats": seats,
            "car_age": car_age,
            "name": name,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "max_power": power_str,
        }])

        prediction = float(MODEL.predict(row)[0])
        prediction = max(0.0, prediction)

        return jsonify({
            "success": True,
            "predicted_price": round(prediction, 2),
            "predicted_price_lakh": round(prediction / 100000, 2),
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
