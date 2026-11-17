"""Flask web app: a form for patient values plus a JSON API.

Run from the project root:  python app/app.py
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import FEATURES  # noqa: E402
from predict import predict  # noqa: E402

app = Flask(__name__)

FIELD_INFO = {
    "Pregnancies": ("Number of pregnancies", "0", "1"),
    "Glucose": ("Plasma glucose (mg/dL, 2h OGTT)", "0", "1"),
    "BloodPressure": ("Diastolic blood pressure (mm Hg)", "0", "1"),
    "SkinThickness": ("Triceps skin fold (mm)", "0", "1"),
    "Insulin": ("2-hour serum insulin (µU/mL)", "0", "1"),
    "BMI": ("Body mass index (kg/m²)", "0", "0.1"),
    "DiabetesPedigreeFunction": ("Diabetes pedigree function", "0", "0.001"),
    "Age": ("Age (years)", "1", "1"),
}


def parse(source) -> dict:
    missing = [f for f in FEATURES if source.get(f) in (None, "")]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")
    values = {f: float(source[f]) for f in FEATURES}
    if any(v < 0 for v in values.values()):
        raise ValueError("Values cannot be negative")
    return values


@app.route("/", methods=["GET", "POST"])
def index():
    result, error, values = None, None, {}
    if request.method == "POST":
        values = request.form.to_dict()
        try:
            result = predict(parse(values))
        except (ValueError, FileNotFoundError) as exc:
            error = str(exc)
    return render_template("index.html", fields=FIELD_INFO, values=values, result=result, error=error)


@app.post("/api/predict")
def api_predict():
    try:
        return jsonify(predict(parse(request.get_json(force=True) or {})))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503


if __name__ == "__main__":
    app.run(debug=True)
