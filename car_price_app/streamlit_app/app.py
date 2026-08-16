import re
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Indian Used Car Price Predictor",
    page_icon="🚗",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main { background-color: #0e1117; }
    .price-box {
        background: linear-gradient(135deg, #1f6feb 0%, #0d47a1 100%);
        padding: 28px 20px;
        border-radius: 14px;
        text-align: center;
        margin-top: 10px;
        margin-bottom: 10px;
    }
    .price-box h1 { color: white; font-size: 42px; margin: 0; }
    .price-box p { color: #d7e4ff; margin: 4px 0 0 0; font-size: 14px; }
    .stButton>button {
        width: 100%;
        background-color: #1f6feb;
        color: white;
        font-weight: 600;
        padding: 0.6em 0;
        border-radius: 8px;
        border: none;
    }
    .stButton>button:hover { background-color: #1158c7; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Load model (cached so it only loads once per session)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    MODEL_PATH = Path(__file__).parent / "car_price_model.pkl"
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_categories(_model):
    """Pull the exact category values the model was trained on, straight
    out of the fitted OneHotEncoder, so the dropdowns always match what
    the pipeline expects."""
    pre = _model.named_steps["preprocessor"]
    encoder = pre.named_transformers_["cat"].named_steps["encoder"]
    cat_cols = pre.transformers[1][2]  # ['name','fuel','seller_type','transmission','owner','max_power']
    cats = dict(zip(cat_cols, [list(c) for c in encoder.categories_]))

    names = sorted(cats["name"])
    brands = sorted({n.split(" ")[0] for n in names})

    # max_power was one-hot encoded as strings in training (a data-prep quirk).
    # Build a clean numeric list we can snap user input to, for best accuracy.
    power_numeric = []
    for p in cats["max_power"]:
        try:
            power_numeric.append((float(p), p))
        except ValueError:
            continue  # skips ' ' and 'missing'
    power_numeric.sort()

    return {
        "names": names,
        "brands": brands,
        "fuels": cats["fuel"],
        "sellers": cats["seller_type"],
        "transmissions": cats["transmission"],
        "owners": cats["owner"],
        "power_numeric": power_numeric,  # list of (float_value, original_string)
    }


def nearest_power_string(value, power_numeric):
    """Snap a user-entered horsepower number to the closest value the
    encoder actually saw during training, and return its original string form."""
    if not power_numeric:
        return str(value)
    closest = min(power_numeric, key=lambda pair: abs(pair[0] - value))
    return closest[1]


model = load_model()
cats = get_categories(model)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🚗 Indian Used Car Price Predictor")
st.caption("Fill in your car's details and get an instant, data-driven resale price estimate.")
st.divider()

# ----------------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------------
with st.form("car_form"):
    st.subheader("Car identity")
    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Brand", cats["brands"], index=cats["brands"].index("Maruti") if "Maruti" in cats["brands"] else 0)
    with col2:
        models_for_brand = [n for n in cats["names"] if n.split(" ")[0] == brand]
        car_name = st.selectbox("Model & variant", models_for_brand)

    st.subheader("Usage & condition")
    col3, col4, col5 = st.columns(3)
    with col3:
        car_age = st.number_input("Car age (years)", min_value=0, max_value=35, value=5, step=1)
    with col4:
        km_driven = st.number_input("Kilometers driven", min_value=0, max_value=1_000_000, value=45000, step=1000)
    with col5:
        owner = st.selectbox("Ownership", cats["owners"])

    st.subheader("Specifications")
    col6, col7, col8 = st.columns(3)
    with col6:
        fuel = st.selectbox("Fuel type", cats["fuels"])
    with col7:
        transmission = st.selectbox("Transmission", cats["transmissions"])
    with col8:
        seller_type = st.selectbox("Seller type", cats["sellers"])

    col9, col10, col11 = st.columns(3)
    with col9:
        engine = st.number_input("Engine (CC)", min_value=600, max_value=6000, value=1200, step=50)
    with col10:
        mileage = st.number_input("Mileage (km/l or km/kg)", min_value=0.0, max_value=40.0, value=18.0, step=0.1)
    with col11:
        seats = st.selectbox("Seats", [2, 4, 5, 6, 7, 8, 9, 10], index=2)

    max_power = st.slider("Max power (bhp)", min_value=30.0, max_value=400.0, value=80.0, step=0.5)

    submitted = st.form_submit_button("🔮 Predict Price")

# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
if submitted:
    power_str = nearest_power_string(max_power, cats["power_numeric"])

    input_row = pd.DataFrame([{
        "km_driven": km_driven,
        "mileage(km/ltr/kg)": mileage,
        "engine": engine,
        "seats": seats,
        "car_age": car_age,
        "name": car_name,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "max_power": power_str,
    }])

    with st.spinner("Crunching the numbers..."):
        prediction = model.predict(input_row)[0]
        prediction = max(0, float(prediction))

    st.markdown(
        f"""
        <div class="price-box">
            <p>Estimated Selling Price</p>
            <h1>₹ {prediction:,.0f}</h1>
            <p>≈ ₹ {prediction/100000:,.2f} Lakh</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("See the exact values sent to the model"):
        st.dataframe(input_row.T.rename(columns={0: "value"}))

    st.info(
        "This is an estimate from a machine learning model trained on historical listings. "
        "Actual market price can vary with condition, location, demand, and negotiation.",
        icon="ℹ️",
    )

st.divider()
st.caption("Built with XGBoost + scikit-learn, served via Streamlit.")
