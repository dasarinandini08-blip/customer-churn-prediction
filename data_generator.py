import numpy as np
import pandas as pd
import os
from sklearn.datasets import make_classification

os.makedirs('data', exist_ok=True)

np.random.seed(42)
N = 5000

# Demographics
age = np.random.normal(42, 13, N).clip(18, 80).astype(int)
gender = np.random.choice(['Male', 'Female'], N)
senior_citizen = (age >= 65).astype(int)

# Account info
tenure = np.random.exponential(30, N).clip(1, 72).astype(int)
contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], N, p=[0.55, 0.25, 0.20])
payment_method = np.random.choice(
    ['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], N,
    p=[0.35, 0.22, 0.22, 0.21]
)
paperless_billing = np.random.choice([0, 1], N, p=[0.4, 0.6])

# Services
phone_service = np.random.choice([0, 1], N, p=[0.1, 0.9])
multiple_lines = np.where(phone_service == 0, 'No phone service',
                 np.random.choice(['Yes', 'No'], N, p=[0.48, 0.52]))
internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], N, p=[0.34, 0.44, 0.22])
online_security = np.where(internet_service == 'No', 'No internet service',
                  np.random.choice(['Yes', 'No'], N, p=[0.38, 0.62]))
tech_support = np.where(internet_service == 'No', 'No internet service',
               np.random.choice(['Yes', 'No'], N, p=[0.37, 0.63]))
streaming_tv = np.where(internet_service == 'No', 'No internet service',
               np.random.choice(['Yes', 'No'], N, p=[0.44, 0.56]))

# Financials
monthly_charges = (
    20 + (internet_service == 'Fiber optic') * 35
      + (internet_service == 'DSL') * 20
      + (phone_service == 1) * 15
      + (multiple_lines == 'Yes') * 10
      + (online_security == 'Yes') * 8
      + (streaming_tv == 'Yes') * 8
      + np.random.normal(0, 8, N)
).clip(18, 120)

total_charges = (monthly_charges * tenure + np.random.normal(0, 50, N)).clip(0)

# Churn logic — realistic conditional probability
churn_prob = (
    0.05
    + 0.25 * (contract == 'Month-to-month')
    + 0.10 * (payment_method == 'Electronic check')
    + 0.12 * (internet_service == 'Fiber optic')
    - 0.15 * (tenure > 36)
    - 0.10 * (contract == 'Two year')
    + 0.08 * (online_security == 'No')
    + 0.06 * (tech_support == 'No')
    + 0.04 * (monthly_charges > 80)
    - 0.05 * (paperless_billing == 0)
    + np.random.normal(0, 0.05, N)
).clip(0.02, 0.95)

churn = (np.random.rand(N) < churn_prob).astype(int)

df = pd.DataFrame({
    'customer_id':       [f'CUS{str(i).zfill(5)}' for i in range(N)],
    'age':               age,
    'gender':            gender,
    'senior_citizen':    senior_citizen,
    'tenure':            tenure,
    'phone_service':     phone_service,
    'multiple_lines':    multiple_lines,
    'internet_service':  internet_service,
    'online_security':   online_security,
    'tech_support':      tech_support,
    'streaming_tv':      streaming_tv,
    'contract':          contract,
    'paperless_billing': paperless_billing,
    'payment_method':    payment_method,
    'monthly_charges':   monthly_charges.round(2),
    'total_charges':     total_charges.round(2),
    'churn':             churn
})

df.to_csv('data/churn_data.csv', index=False)
print(f"Dataset created: {df.shape}")
print(f"Churn rate: {df['churn'].mean():.2%}")
print(df.head(3))