# Indian Used Car Price Predictor

A web app that predicts the resale price of a used car in India from an XGBoost
regression pipeline (scikit-learn preprocessing + XGBoost model), wrapped in
**two** deployable interfaces:

- `streamlit_app/` — a Streamlit UI (fastest to deploy, free hosting on Streamlit Community Cloud)
- `flask_app/` — a Flask web app + JSON API (deployable anywhere that runs Python/gunicorn: Render, Railway, PythonAnywhere, a VPS, etc.)

Both call the exact same model file (`car_price_model.pkl`) and produce identical predictions.

---

## 1. Run locally

### Streamlit
```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```
Opens at `http://localhost:8501`

### Flask
```bash
cd flask_app
pip install -r requirements.txt
python app.py
```
Opens at `http://localhost:5000`

---

## 2. Deploy — Streamlit (recommended, easiest & free)

1. Push this folder to a GitHub repo (make sure `streamlit_app/app.py`,
   `streamlit_app/requirements.txt`, and `streamlit_app/car_price_model.pkl`
   are all committed).
2. Go to **share.streamlit.io** → "New app" → connect your GitHub repo.
3. Set **Main file path** to `streamlit_app/app.py`.
4. Click Deploy. You'll get a public URL like
   `https://your-app-name.streamlit.app` in a couple of minutes.

That's it — free hosting, HTTPS, and auto-redeploys on every git push.

---

## 3. Deploy — Flask (Render.com example, also free tier)

1. Push this folder to GitHub.
2. Go to **render.com** → "New" → "Web Service" → connect your repo.
3. Settings:
   - **Root directory:** `flask_app`
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `gunicorn app:app`
4. Deploy. Render gives you a public URL like `https://your-app.onrender.com`.

The same steps work on Railway.app, Fly.io, or PythonAnywhere with minor
UI differences. For a VPS (e.g. AWS EC2 / DigitalOcean), just install the
requirements and run:
```bash
gunicorn --bind 0.0.0.0:8000 app:app
```
behind Nginx as a reverse proxy.

---

## 4. Project structure

```
car_price_app/
├── streamlit_app/
│   ├── app.py                # Streamlit UI + prediction logic
│   ├── requirements.txt
│   └── car_price_model.pkl
├── flask_app/
│   ├── app.py                 # Flask routes + /predict JSON API
│   ├── requirements.txt
│   ├── car_price_model.pkl
│   ├── templates/index.html   # Frontend page
│   └── static/style.css       # Styling
└── README.md
```

## 5. How predictions work

The model is a scikit-learn `Pipeline`:
1. **ColumnTransformer** — median-imputes numeric columns
   (`km_driven`, `mileage`, `engine`, `seats`, `car_age`), and imputes +
   one-hot encodes categorical columns (`name`, `fuel`, `seller_type`,
   `transmission`, `owner`, `max_power`).
2. **XGBRegressor** — predicts `selling_price` in ₹ from the transformed features.

Both apps read the categories the encoder was actually trained on
(car names, fuel types, etc.) directly out of the pickled model, so the
dropdowns always stay in sync with what the model expects — no hardcoded
lists to maintain.

`max_power` was one-hot encoded as text in the original training data
(a data-prep quirk from the source dataset), so both apps snap the user's
numeric bhp input to the closest value the encoder actually saw, for the
most accurate prediction.
