import pandas as pd
import numpy as np
import json, joblib, warnings, os
warnings.filterwarnings('ignore')
 
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)
 
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    classification_report
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
 
# ── Load & prep ──────────────────────────────────────────────────────────────
df = pd.read_csv('data/churn_data.csv')
df = df.drop(columns=['customer_id'])
 
# Binary encode yes/no
binary_cols = ['phone_service', 'paperless_billing', 'senior_citizen']
cat_cols    = ['gender', 'multiple_lines', 'internet_service',
               'online_security', 'tech_support', 'streaming_tv',
               'contract', 'payment_method']
num_cols    = ['age', 'tenure', 'monthly_charges', 'total_charges']
 
X = df.drop(columns=['churn'])
y = df['churn']
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
 
# Preprocessor
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_cols),
    ('bin', 'passthrough', binary_cols),
])
 
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc  = preprocessor.transform(X_test)
 
# SMOTE to handle class imbalance
sm = SMOTE(random_state=42)
X_train_bal, y_train_bal = sm.fit_resample(X_train_proc, y_train)
print(f"After SMOTE — train size: {X_train_bal.shape[0]}, churn balance: {y_train_bal.mean():.2%}")
 
# ── Models ───────────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    'XGBoost':             XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                         use_label_encoder=False, eval_metric='logloss', random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, max_depth=5, random_state=42),
    'Neural Network (MLP)':MLPClassifier(hidden_layer_sizes=(128,64,32), max_iter=300,
                                         early_stopping=True, random_state=42),
}
 
results = {}
trained  = {}
 
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_bal, y_train_bal)
    y_pred      = model.predict(X_test_proc)
    y_prob      = model.predict_proba(X_test_proc)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    pr, rc, _   = precision_recall_curve(y_test, y_prob)
    cm          = confusion_matrix(y_test, y_pred)
 
    results[name] = {
        'accuracy':  round(accuracy_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall':    round(recall_score(y_test, y_pred), 4),
        'f1':        round(f1_score(y_test, y_pred), 4),
        'roc_auc':   round(roc_auc_score(y_test, y_prob), 4),
        'cm':        cm.tolist(),
        'fpr':       fpr.tolist(),
        'tpr':       tpr.tolist(),
        'precision_curve': pr.tolist(),
        'recall_curve':    rc.tolist(),
    }
    trained[name] = model
    print(f"  AUC={results[name]['roc_auc']}  F1={results[name]['f1']}  Acc={results[name]['accuracy']}")
 
# ── Feature importance (RF & XGB) ────────────────────────────────────────────
feature_names = (
    num_cols
    + list(preprocessor.named_transformers_['cat']
           .get_feature_names_out(cat_cols))
    + binary_cols
)
 
fi_rf  = dict(zip(feature_names, trained['Random Forest'].feature_importances_))
fi_xgb = dict(zip(feature_names, trained['XGBoost'].feature_importances_))
 
# Merge & sort
fi_combined = {k: round((fi_rf.get(k,0) + fi_xgb.get(k,0)) / 2, 6) for k in feature_names}
fi_sorted   = dict(sorted(fi_combined.items(), key=lambda x: x[1], reverse=True)[:20])
 
# ── EDA stats ────────────────────────────────────────────────────────────────
eda = {
    'total':        int(len(df)),
    'churned':      int(df['churn'].sum()),
    'retained':     int((df['churn'] == 0).sum()),
    'churn_rate':   round(df['churn'].mean() * 100, 2),
    'avg_tenure':   round(df['tenure'].mean(), 1),
    'avg_monthly':  round(df['monthly_charges'].mean(), 2),
    'contract_churn': df.groupby('contract')['churn'].mean().round(4).to_dict(),
    'internet_churn': df.groupby('internet_service')['churn'].mean().round(4).to_dict(),
    'payment_churn':  df.groupby('payment_method')['churn'].mean().round(4).to_dict(),
    'tenure_bins': {
        '0-12 mo':  round(df[df['tenure']<=12]['churn'].mean()*100, 1),
        '13-24 mo': round(df[(df['tenure']>12)&(df['tenure']<=24)]['churn'].mean()*100, 1),
        '25-48 mo': round(df[(df['tenure']>24)&(df['tenure']<=48)]['churn'].mean()*100, 1),
        '49+ mo':   round(df[df['tenure']>48]['churn'].mean()*100, 1),
    }
}
 
# ── Save artifacts ────────────────────────────────────────────────────────────
with open('outputs/results.json', 'w') as f:
    json.dump(results, f)
with open('outputs/feature_importance.json', 'w') as f:
    json.dump(fi_sorted, f)
with open('outputs/eda.json', 'w') as f:
    json.dump(eda, f)
 
joblib.dump(trained['XGBoost'],    'models/xgb_model.pkl')
joblib.dump(preprocessor,          'models/preprocessor.pkl')
 
print("\n✅ All models trained and artifacts saved!")
print("\n=== FINAL LEADERBOARD ===")
lb = pd.DataFrame(results).T[['accuracy','precision','recall','f1','roc_auc']].sort_values('roc_auc',ascending=False)
print(lb.to_string())