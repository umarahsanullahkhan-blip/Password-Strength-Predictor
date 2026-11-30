"""Flask backend: serves the web page and the /predict API."""
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from features import features

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4096
model = joblib.load("model.joblib")
LABELS = {0: "Weak", 1: "Medium", 2: "Strong"}

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    pw = data.get("password") if isinstance(data, dict) else None
    if not isinstance(pw, str) or not pw or len(pw) > 256:
        return jsonify(error="Enter a password of 1 to 256 characters."), 400
    if not (pw.isascii() and pw.isprintable()):
        return jsonify(error="Use English letters, digits, symbols and spaces only."), 400
    X = features(pd.Series([pw]))
    label = int(model.predict(X)[0])
    # the password is never stored or logged
    return jsonify(strength=label, label=LABELS[label],
                   confidence=float(model.predict_proba(X)[0].max()),
                   features={k: int(v) for k, v in X.iloc[0].items()})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
