# file: app.py
from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64
from io import BytesIO

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    data = pickle.load(f)

ml_model = data["model"]
encoders = data["encoders"]
feature_order = data["features"]

explainer = shap.TreeExplainer(ml_model)


def encode_safe(encoder, value):
    value = str(value)
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    return encoder.transform([encoder.classes_[0]])[0]


def get_feature_importance():
    importances = ml_model.feature_importances_

    plt.figure(figsize=(8, 5))
    plt.barh(feature_order, importances)
    plt.xlabel("Importance")
    plt.title("Model Feature Importance")

    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)

    img = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close()

    return img


def get_credit_rating(score):
    if score < 580:
        return "Poor"
    if score < 670:
        return "Fair"
    if score < 740:
        return "Good"
    if score < 800:
        return "Very Good"
    return "Excellent"


def get_financial_persona(age, saving, duration):
    if age < 30 and saving == "little":
        return "Young Risk Taker"
    if saving in ["quite rich", "rich"]:
        return "Careful Saver"
    if duration > 36:
        return "Credit Dependent"
    return "Stable Borrower"


def generate_ai_comment(probability, duration, saving, housing, purpose):
    if probability < 0.3:
        risk_text = "low credit risk"
    elif probability < 0.6:
        risk_text = "moderate credit risk"
    else:
        risk_text = "high credit risk"

    comment = f"The applicant shows {risk_text}. "

    if purpose == "business":
        comment += "Business loans often require longer repayment periods. "

    if duration > 36:
        comment += "A longer loan duration increases repayment uncertainty. "

    if saving in ["quite rich", "rich"]:
        comment += "Strong savings reduce financial vulnerability. "

    if housing == "own":
        comment += "Owning a home improves long-term financial stability. "

    comment += "The final loan decision should consider both the AI risk estimate and human credit assessment."
    return comment


def get_top_risk_factors(shap_values):
    pairs = list(zip(feature_order, shap_values))
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)
    return pairs_sorted[:3]


def get_risk_confidence(probability):
    confidence = abs(probability - 0.5) * 2

    if confidence > 0.75:
        return "High Confidence"
    if confidence > 0.4:
        return "Moderate Confidence"
    return "Low Confidence"


def build_feature_frame(raw_data: dict) -> pd.DataFrame:
    age = int(raw_data["Age"])
    sex = str(raw_data["Sex"])
    job = int(raw_data["Job"])
    housing = str(raw_data["Housing"])
    saving = str(raw_data["Saving accounts"])
    checking = str(raw_data["Checking account"])
    duration = int(raw_data["Duration"])
    purpose = str(raw_data["Purpose"])

    sex_enc = encode_safe(encoders["Sex"], sex)
    housing_enc = encode_safe(encoders["Housing"], housing)
    saving_enc = encode_safe(encoders["Saving accounts"], saving)
    checking_enc = encode_safe(encoders["Checking account"], checking)
    purpose_enc = encode_safe(encoders["Purpose"], purpose)

    features = pd.DataFrame([{
        "Age": age,
        "Sex": sex_enc,
        "Job": job,
        "Housing": housing_enc,
        "Saving accounts": saving_enc,
        "Checking account": checking_enc,
        "Duration": duration,
        "Purpose": purpose_enc,
    }])

    return features[feature_order]


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("predict.html")


@app.route("/credit-guide")
def credit_guide():
    return render_template("credit_guide.html")


@app.route("/model-insights")
def model_page():
    importance_img = get_feature_importance()
    return render_template(
        "model_insight.html",
        importance_plot=importance_img
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        raw_data = {
            "Age": request.form["Age"],
            "Sex": request.form["Sex"],
            "Job": request.form["Job"],
            "Housing": request.form["Housing"],
            "Saving accounts": request.form["Saving accounts"],
            "Checking account": request.form["Checking account"],
            "Duration": request.form["Duration"],
            "Purpose": request.form["Purpose"],
        }

        age = int(raw_data["Age"])
        housing = raw_data["Housing"]
        saving = raw_data["Saving accounts"]
        duration = int(raw_data["Duration"])
        purpose = raw_data["Purpose"]

    except Exception:
        return "Invalid input detected."

    features = build_feature_frame(raw_data)

    probability = float(ml_model.predict_proba(features)[0][1])
    credit_score = int(850 - probability * 550)

    rating = get_credit_rating(credit_score)
    confidence = get_risk_confidence(probability)

    if probability < 0.3:
        result = "Low Risk 🟢"
        recommendation = "Loan Approved"
    elif probability < 0.6:
        result = "Medium Risk 🟡"
        recommendation = "Manual Review Required"
    else:
        result = "High Risk 🔴"
        recommendation = "Loan Rejected"

    persona = get_financial_persona(age, saving, duration)
    comment = generate_ai_comment(probability, duration, saving, housing, purpose)

    shap_values = explainer.shap_values(features)

    if isinstance(shap_values, list):
        shap_val = shap_values[1][0]
        base_val = explainer.expected_value[1]
    else:
        shap_val = shap_values[0]
        base_val = explainer.expected_value

    features_float = features.astype(float)

    plt.figure()
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_val,
            base_values=base_val,
            data=features_float.iloc[0],
            feature_names=features_float.columns
        ),
        show=False
    )

    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    shap_img = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close()

    top_risks = get_top_risk_factors(shap_val)
    importance_img = get_feature_importance()

    return render_template(
        "result.html",
        prediction_text=result,
        probability=probability,
        credit_score=credit_score,
        rating=rating,
        confidence=confidence,
        recommendation=recommendation,
        shap_plot=shap_img,
        importance_plot=importance_img,
        persona=persona,
        ai_comment=comment,
        top_risks=top_risks
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        raw_data = request.get_json(force=True)

        features = build_feature_frame(raw_data)

        probability = float(ml_model.predict_proba(features)[0][1])
        credit_score = int(850 - probability * 550)
        rating = get_credit_rating(credit_score)

        return jsonify({
            "probability": probability,
            "credit_score": credit_score,
            "rating": rating
        })
    except Exception as exc:
        return jsonify({
            "error": f"Prediction failed: {str(exc)}"
        }), 400


if __name__ == "__main__":
    app.run(debug=True)