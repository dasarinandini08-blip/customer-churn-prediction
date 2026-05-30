# Customer Churn Prediction

> Predict whether a telecom customer will churn using machine learning models trained on behavioral and account data.

![Dashboard](screenshots/dashboard_overview.png)

---

## Project Structure

```
churn_project/
├── data/
│   └── churn_data.csv              # 5,000-customer synthetic dataset
├── models/
│   ├── xgb_model.pkl               # Saved XGBoost model
│   └── preprocessor.pkl            # Fitted sklearn preprocessor
├── outputs/
│   ├── results.json                # All model metrics + ROC/CM data
│   ├── feature_importance.json     # Top 20 feature importances
│   └── eda.json                    # EDA summary statistics
├── data_generator.py               # Synthetic dataset creation
├── ml_pipeline.py                  # Full training + evaluation pipeline
├── churn_results.html              # Interactive results dashboard
└── README.md
```

---

## Setup

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn joblib matplotlib seaborn
```

---

## How to Run

```bash
# Step 1 — Generate the dataset
python data_generator.py

# Step 2 — Train all models and evaluate
python ml_pipeline.py

# Step 3 — Open the results dashboard
start "churn_results.html"
```

---

## Dataset Features

The dataset contains **5,000 rows** and **17 columns** generated synthetically to mimic real telecom customer behaviour. Overall churn rate is **27.1%**.

| Feature | Type | Description |
|---------|------|-------------|
| `customer_id` | String | Unique customer identifier (CUS00000–CUS04999) |
| `age` | Numeric | Customer age (18–80 years) |
| `gender` | Categorical | Male / Female |
| `senior_citizen` | Binary | 0 = not senior, 1 = senior citizen (65+) |
| `tenure` | Numeric | Months with the service (1–72) |
| `phone_service` | Binary | Whether customer has phone service (0/1) |
| `multiple_lines` | Categorical | Whether customer has multiple phone lines |
| `internet_service` | Categorical | DSL / Fiber optic / No internet |
| `online_security` | Categorical | Whether customer has online security add-on (Yes/No) |
| `tech_support` | Categorical | Whether customer has tech support add-on (Yes/No) |
| `streaming_tv` | Categorical | Whether customer subscribes to streaming TV |
| `contract` | Categorical | Month-to-month / One year / Two year |
| `paperless_billing` | Binary | 0 = paper billing, 1 = paperless/email |
| `payment_method` | Categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| `monthly_charges` | Numeric | Monthly bill amount in USD |
| `total_charges` | Numeric | Cumulative total bill since joining |
| `churn` | Binary | **Target** — 1 = churned, 0 = retained |

---

## Model Results

Five classifiers were trained on a SMOTE-balanced dataset (50/50 churn split in training). Evaluated on a held-out 20% test set.

![Leaderboard](Screenshot_2026-05-30_200807.png)

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression** ⭐ | 68.4% | 44.8% | **71.2%** | **55.0%** | **0.7486** |
| Random Forest | 71.4% | 47.8% | 59.8% | 53.1% | 0.7398 |
| XGBoost | **72.5%** | **49.2%** | 46.1% | 47.6% | 0.7351 |
| Gradient Boosting | 72.2% | 48.6% | 44.3% | 46.3% | 0.7326 |
| Neural Network (MLP) | 68.4% | 41.4% | 40.2% | 40.8% | 0.6623 |

> ⭐ **Best model: Logistic Regression** — highest AUC (0.749) and F1 (0.550), and best recall (71.2%) meaning it catches the most churners.

---

## ROC Curve & Confusion Matrix

The dashboard shows interactive ROC curves and confusion matrices for all 5 models. Switch between models using the tab buttons.

![ROC and Confusion Matrix](Screenshot_2026-05-30_200818.png)

- **ROC curve** — plots true positive rate vs false positive rate across all thresholds. A higher AUC means better discrimination.
- **Confusion matrix** — shows counts of true negatives, true positives, false positives, and false negatives for the default 0.5 threshold.

---

## Feature Importance

Feature importance was calculated as the average of Random Forest and XGBoost importances.

![Feature Importance](Screenshot_2026-05-30_200826.png)

| Rank | Feature | Importance | Insight |
|------|---------|------------|---------|
| 1 | Contract (1 yr) | 19.0% | Month-to-month customers churn at 39% vs 10% for 2-year |
| 2 | Contract (2 yr) | 17.1% | Two-year contracts are the strongest retention factor |
| 3 | Fiber optic internet | 7.6% | Fiber customers churn 35% — highest of any service type |
| 4 | Tenure | 5.6% | Longer-tenured customers are significantly less likely to churn |
| 5 | Total charges | 5.4% | Higher cumulative spend correlates with higher churn risk |
| 6 | Monthly charges | 5.0% | High bills increase churn likelihood |
| 7 | Online security | 4.5% | Customers without security features churn more |
| 8 | Age | 4.2% | Younger customers churn at a higher rate |
| 9 | Paperless billing | 3.7% | Paperless customers show slightly higher churn |
| 10 | Electronic check | 3.7% | Electronic check users churn at ~34% |

---

## Churn Rate by Segment

![Segments](Screenshot_2026-05-30_200834.png)

### By Contract Type
| Contract | Churn Rate |
|----------|-----------|
| Month-to-month | **39%** — highest risk |
| One year | 15.3% |
| Two year | 10.4% — lowest risk |

### By Internet Service
| Service | Churn Rate |
|---------|-----------|
| Fiber optic | **35.3%** — highest |
| DSL | 24.2% |
| No internet | 15.9% — lowest |

### By Tenure Group
| Tenure | Churn Rate |
|--------|-----------|
| 0–12 months | **31%** — new customers most at risk |
| 13–24 months | 28.2% |
| 25–48 months | 25.8% |
| 49+ months | 20.4% — loyal customers churn less |

---

## Live Churn Predictor

The dashboard includes an interactive predictor where you can enter customer details and get an estimated churn probability.

![Predictor](Screenshot_2026-05-30_200845.png)

**Input fields and their risk weights:**

| Field | High-risk value | Risk added |
|-------|----------------|------------|
| Contract type | Month-to-month | +28 points |
| Internet service | Fiber optic | +14 points |
| Tenure | ≤ 12 months | +10 points |
| Monthly charges | > $80 | +7 points |
| Payment method | Electronic check | +9 points |
| Online security | No | +6 points |

**Output:**
- 🔴 **High risk (≥ 40%)** — "Consider proactive outreach, a discount, or upgrading to a longer-term contract."
- 🟢 **Low risk (< 40%)** — "This customer is likely to stay. Continue standard engagement."

---

## Key Insights

1. **Contract type is the #1 churn driver.** Moving customers from month-to-month to annual or two-year contracts is the single highest-ROI retention action.
2. **Fiber optic customers churn at 35%.** Likely driven by higher bills and competitive alternatives — consider bundling security or support add-ons.
3. **New customers (0–12 months) are most at risk.** Early onboarding programs and proactive check-ins in the first year can significantly reduce churn.
4. **Electronic check users churn at ~34%.** Encouraging auto-pay via bank transfer or credit card may improve retention.
5. **Customers without online security churn more.** Bundling security features could add value and reduce churn simultaneously.

---

## Techniques Used

### Data Balancing — SMOTE
The dataset has a 27.1% churn rate (imbalanced). SMOTE (Synthetic Minority Over-sampling Technique) was applied to balance the training set to 50/50, preventing models from simply predicting "no churn" for everyone.

```
After SMOTE — train size: 5,832 | churn balance: 50.00%
```

### Preprocessing Pipeline
A `ColumnTransformer` applies:
- `StandardScaler` — normalizes numeric features (age, tenure, charges)
- `OneHotEncoder` — encodes categorical features (contract, internet_service, etc.)

### Models Trained
- Logistic Regression
- Random Forest
- XGBoost
- Gradient Boosting
- Neural Network (MLP)

### Evaluation Metrics
- **AUC-ROC** — primary metric; measures discrimination ability across all thresholds
- **F1 Score** — balances precision and recall
- **Recall** — priority for churn; catching churners matters more than avoiding false alarms
- **Confusion Matrix** — visual breakdown of TP, TN, FP, FN

---

## Predicting on New Customers

```python
import joblib
import pandas as pd

model        = joblib.load('models/xgb_model.pkl')
preprocessor = joblib.load('models/preprocessor.pkl')

new_customer = pd.DataFrame([{
    'age': 35,
    'tenure': 3,
    'phone_service': 1,
    'multiple_lines': 'No',
    'internet_service': 'Fiber optic',
    'online_security': 'No',
    'tech_support': 'No',
    'streaming_tv': 'Yes',
    'contract': 'Month-to-month',
    'paperless_billing': 1,
    'payment_method': 'Electronic check',
    'monthly_charges': 95.0,
    'total_charges': 285.0,
    'senior_citizen': 0,
    'gender': 'Male'
}])

X_proc = preprocessor.transform(new_customer)
prob   = model.predict_proba(X_proc)[0][1]
print(f"Churn probability: {prob:.1%}")
```

---

## Requirements

```
pandas
numpy
scikit-learn
xgboost
imbalanced-learn
joblib
matplotlib
seaborn
```

---

*Customer Churn Prediction Project · Built with Python · scikit-learn · XGBoost · SMOTE · 5,000 synthetic customer records*