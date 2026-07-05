"""
app.py
Flask web application for the Student Placement Predictor.
Loads a pre-trained RandomForestClassifier and serves a simple
form-based UI to predict whether a student will be placed.
"""

from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "placement_model.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURE_ORDER = [
    "CGPA",
    "Communication_Skills",
    "Resume_Score",
    "Coding_Score",
    "Attendance",
    "Internships",
]


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = [float(request.form[feat]) for feat in FEATURE_ORDER]
        X = pd.DataFrame([values], columns=FEATURE_ORDER)

        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1] * 100  # probability of being placed

        result = {
            "label": "Placed ✅" if prediction == 1 else "Not Placed ❌",
            "probability": round(probability, 2),
            "placed": bool(prediction == 1),
        }
        return render_template("index.html", result=result, form=request.form)

    except Exception as e:
        return render_template("index.html", result={"error": str(e)})


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
