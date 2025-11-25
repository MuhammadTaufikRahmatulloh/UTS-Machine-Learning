import io
import os

from flask import Flask, render_template, request, send_file
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

app = Flask(__name__)

# Load model
_loaded = joblib.load("rf_hotel_is_canceled.joblib")

# Extract model if saved in dict
if isinstance(_loaded, dict):
    model = None
    for k in ("model", "clf", "estimator", "classifier", "pipeline", "random_forest"):
        if k in _loaded and hasattr(_loaded[k], "predict"):
            model = _loaded[k]
            break
    if model is None:
        for v in _loaded.values():
            if hasattr(v, "predict"):
                model = v
                break
    if model is None:
        model = _loaded
else:
    model = _loaded

# Load feature names
try:
    feature_names = model.feature_names_in_
except:
    feature_names = None


@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None

    if request.method == "POST":
        lead_time = int(request.form["lead_time"])
        weekend = int(request.form["weekend"])
        week_nights = int(request.form["week_nights"])
        adults = int(request.form["adults"])
        children = int(request.form["children"])
        meal = request.form["meal"]

        df = pd.DataFrame([{
            "lead_time": lead_time,
            "stays_in_weekend_nights": weekend,
            "stays_in_week_nights": week_nights,
            "adults": adults,
            "children": children,
            "meal": meal
        }])

        df = pd.get_dummies(df)

        if feature_names is not None:
            df = df.reindex(columns=feature_names, fill_value=0)

        pred = model.predict(df)[0]

        prediction_text = (
            "⚠ Booking kemungkinan dibatalkan."
            if pred == 1 else
            "✔ Booking tidak dibatalkan."
        )

    return render_template("index.html", prediction=prediction_text)


def _prepare_eval_data():
    csv_candidates = ["booking_hotel.csv", "hotel_bookings.csv"]
    df = None
    for p in csv_candidates:
        try:
            df = pd.read_csv(p, encoding='latin1')
            break
        except:
            continue

    if df is None:
        raise FileNotFoundError("CSV dataset tidak ditemukan.")

    features = ['lead_time', 'stays_in_weekend_nights', 'stays_in_week_nights', 'adults', 'children', 'meal']

    if 'is_canceled' not in df.columns:
        raise ValueError("Dataset tidak memiliki kolom is_canceled")

    data = df[features + ["is_canceled"]].fillna(0)
    X = pd.get_dummies(data.drop("is_canceled", axis=1))
    y = data["is_canceled"].astype(int)

    if feature_names is not None:
        X = X.reindex(columns=feature_names, fill_value=0)

    if not hasattr(model, "predict"):
        raise TypeError("Model tidak memiliki method predict()")

    y_pred = model.predict(X)
    y_prob = None

    try:
        y_prob = model.predict_proba(X)[:, 1]
    except:
        pass

    return X, y, y_pred, y_prob


def _fig_to_response(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


# ===============================
# VISUALISASI ROUTE (DISESUAIKAN)
# ===============================

@app.route("/plot/output.png")
def plot_confusion():
    X, y, y_pred, _ = _prepare_eval_data()

    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return _fig_to_response(fig)


@app.route("/plot/roc.png")
def plot_roc():
    X, y, y_pred, y_prob = _prepare_eval_data()

    fpr, tpr, _ = roc_curve(y, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")

    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()

    return _fig_to_response(fig)


@app.route("/plot/prc.png")
def plot_prc():
    X, y, y_pred, y_prob = _prepare_eval_data()

    precision, recall, _ = precision_recall_curve(y, y_prob)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)

    ax.set_title("Precision–Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    return _fig_to_response(fig)


@app.route("/plot/donut.png")
def plot_donut():
    X, y, y_pred, y_prob = _prepare_eval_data()

    counts = y.value_counts().sort_index()
    sizes = counts.reindex([0, 1]).fillna(0).values
    labels = ["Not Canceled (0)", "Canceled (1)"]

    fig, ax = plt.subplots(figsize=(5, 5))
    wedges, texts, autotexts = ax.pie(
        sizes, autopct='%1.1f%%', startangle=90, pctdistance=0.85
    )

    centre_circle = plt.Circle((0, 0), 0.70, fc='white')
    fig.gca().add_artist(centre_circle)

    ax.set_title("Persentase Pembatalan Hotel")
    ax.legend(wedges, labels, title="Kategori", loc="center left",
              bbox_to_anchor=(1, 0, 0.5, 1))

    return _fig_to_response(fig)


# ===============================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
