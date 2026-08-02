# ChurnGuard — Customer Churn Prediction

Predicting which telecom customers are at risk of cancelling their subscription, from raw, messy multi-source data to a deployable prediction tool.

## Business Problem

Telecom companies lose recurring revenue every time a customer cancels their subscription — and it's far cheaper to retain an existing customer than to acquire a new one. This project builds a model that flags at-risk customers *before* they churn, so a retention team can intervene (offers, outreach, contract incentives) while there's still time.

## Dataset

Raw customer records collected from multiple regional offices — 12 columns covering demographics, account details (tenure, contract, billing), and churn status. The data arrived genuinely messy: inconsistent casing, typos, junk text in numeric fields, duplicate records, and physically impossible values (e.g. negative tenure). Cleaning this data was as much a part of the project as the modeling.

## Approach

1. **Explore** — profiled the raw data to catalogue every quality issue (missing values, duplicates, inconsistent categories, outliers).
2. **Clean** — built a single reusable cleaning function so every downstream script (EDA, training, prediction) applies identical rules. See `src/data_cleaning.py`.
3. **Analyze** — checked class balance and visualized how churn relates to contract type, tenure, and billing. See `src/eda.py` and `outputs/figures/`.
4. **Model** — trained and compared Logistic Regression against Random Forest, using `class_weight="balanced"` to account for the imbalanced target. See `src/train_model.py`.
5. **Deploy** — built both a CLI and a Streamlit web app so the trained model can be used interactively, without retraining. See `src/predict.py` and `app.py`.

## Key Findings

- **Churn is imbalanced** (68.3% stay / 31.7% churn) — a model that predicted "no churn" for every customer would still score ~68% accuracy while being useless. This is why the model is evaluated on precision/recall/F1 for the churn class, not accuracy alone.
- **Contract type is the strongest driver of churn.** Month-to-month customers churn at a substantially higher rate than customers on one- or two-year contracts.
- **Tenure matters** — customers in their first few months are markedly more likely to churn than long-tenured customers.
- **Billing amount has a smaller but real effect** on churn likelihood.

## Model Performance

| Model | Accuracy | F1 (Churn) | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.65 | 0.643 | — |
| Random Forest | 0.653 | 0.575 | 0.746 |

Logistic Regression was selected as the best model, based on F1 score for the churn class — the metric that matters most given the class imbalance above. The script automatically saves the better-performing model to `outputs/model/churn_model.pkl` for use in prediction.

## Business Recommendation

Month-to-month customers with short tenure represent the highest-risk segment. A targeted retention offer — such as a discount for switching to an annual contract — aimed at this group could meaningfully reduce churn at relatively low cost.

## Project Structure

Customer-Churn-Prediction/
- README.md
- requirements.txt
- app.py
- data/ (churnguard_data.csv)
- src/ (data_cleaning.py, eda.py, train_model.py, predict.py)
- outputs/ (figures/, model/)

## Setup

Clone the repo, create a virtual environment, and install dependencies:

git clone https://github.com/rajulaanusree937-hub/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

## How to Run

cd src
python eda.py
python train_model.py
python predict.py

Or launch the web app instead (from the project root):

streamlit run app.py

## Tech Stack

Python, pandas, scikit-learn, matplotlib, seaborn, Streamlit

## Possible Extensions

- Hyperparameter tuning (GridSearchCV) for the Random Forest
- Try gradient boosting (XGBoost / LightGBM) as a third comparison model
- SHAP values for per-customer explanation
- A FastAPI endpoint for CRM integration