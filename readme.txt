# 🧠 AI Credit Risk Engine

An end-to-end machine learning system that predicts loan default risk, generates credit scores, and provides explainable AI insights using SHAP. The system is deployed using Flask with an interactive dashboard for real-time decision analysis.

---

## 🚀 Overview

This project demonstrates how machine learning can be applied to credit risk assessment in financial systems. It combines predictive modeling with explainability and a user-friendly interface to simulate real-world loan evaluation workflows.

The system performs the following:

* Predicts probability of loan default
* Converts probability into a credit score (300–850)
* Provides approval recommendations (Approve / Review / Reject)
* Explains predictions using SHAP (feature-level reasoning)

---

## ⚙️ Key Features

* 📊 Risk Prediction using LightGBM
* 📈 Credit Score Generation from probability
* 🧠 Explainable AI using SHAP
* 🌐 Flask Web Application for real-time predictions
* 🎛️ Interactive Dashboard with visual insights
* 🔍 Feature Importance and model transparency

---

## 🏗️ System Architecture

User Input → Data Encoding → ML Model (LightGBM) → Default Probability → Credit Score → SHAP Explanation → Dashboard

---

## 📊 Dataset

* Dataset Used: German Credit Dataset
* The dataset contains borrower demographic and financial attributes used to predict credit risk

### Features Used:

* Age
* Gender
* Job Level
* Housing Status
* Savings Balance
* Checking Account Balance
* Loan Duration
* Loan Purpose

---

## 🤖 Machine Learning

### Models Used:

* Logistic Regression (baseline model)
* LightGBM (final model)

### Why LightGBM?

* Performs well on structured/tabular financial data
* Captures complex non-linear relationships
* Fast and efficient for real-time applications

### Evaluation Metrics:

* Accuracy
* Precision
* Recall
* ROC-AUC

---

## 🧠 Explainable AI (SHAP)

The system integrates SHAP (SHapley Additive Explanations) to interpret predictions.

It provides:

* Features increasing default risk
* Features reducing risk
* Relative contribution of each feature

This improves transparency and makes the model more suitable for real-world financial decision-making.

---

## 🖥️ Application Interface

The Flask application provides:

* Input form for applicant details
* Real-time prediction dashboard including:

  * Default probability
  * Credit score
  * Risk level
  * Financial persona classification
* SHAP visualization for explainability
* Feature importance charts

---

## 📸 Screenshots

(Add screenshots here: dashboard, prediction results, SHAP output, UI)

---

## 🛠️ Tech Stack

* Python
* Flask
* LightGBM
* Scikit-learn
* Pandas / NumPy
* SHAP
* Bootstrap / HTML / CSS
* Chart.js

---

## ▶️ How to Run

Clone the repository:
git clone https://github.com/yourusername/ai-credit-risk-engine.git

Navigate into the project folder:
cd ai-credit-risk-engine

Install dependencies:
pip install -r requirements.txt

Run the application:
python app.py

Open your browser and go to:
http://127.0.0.1:5000

---

## 📁 Project Structure

ai-credit-risk-engine/
│
├── app.py
├── train_model.py
├── model/
├── templates/
├── static/
├── data/
├── screenshots/
├── docs/
└── results/

---

## ⚠️ Limitations

* The dataset is limited and may not fully represent real-world financial scenarios
* Risk labels may be derived or simplified for demonstration purposes
* The system is a prototype and not integrated with real banking infrastructure

---

## 🔮 Future Improvements

* Use real-world financial datasets
* Improve feature engineering and model tuning
* Add automated retraining pipeline
* Deploy on cloud platforms (AWS / GCP)
* Add fraud detection and anomaly detection modules
* Introduce adversarial testing for model robustness

---

## 📌 Conclusion

This project demonstrates how machine learning, explainable AI, and web deployment can be combined to build intelligent decision-support systems for financial applications. It highlights the importance of transparency, usability, and real-time prediction in modern AI-driven systems.

---

## 👤 Author

Ali Memon
Data Science & Cybersecurity Enthusiast
