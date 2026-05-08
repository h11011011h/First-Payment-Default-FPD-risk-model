import pandas as pd
import xgboost as xgb
import sys
import os

# Allow importing from the src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from features.truvision import extract_fpd_signals

# 1. Mock Data for Subprime Risk (Simulating TransUnion/Plaid)
data = {
    'current_total_balance': [5000, 1000, 8000, 1200, 15000],
    'avg_balance_12m': [1500, 1100, 2000, 1300, 3000],
    'st_lending_inquiries_count': [5, 0, 8, 1, 12],
    'fpd_target': [1, 0, 1, 0, 1] # 1 = Defaulted on first payment
}

df = pd.DataFrame(data)
df = extract_fpd_signals(df)

X = df[['balance_spike_ratio', 'high_inquiry_risk']]
y = df['fpd_target']

# 2. Train Model (Handling Imbalance)
scale_weight = (len(y) - sum(y)) / sum(y)
model = xgb.XGBClassifier(scale_pos_weight=scale_weight, eval_metric='aucpr')
model.fit(X, y)

# 3. Print Results
df['risk_score'] = model.predict_proba(X)[:, 1]
print("\n--- FPD Risk Scores (High = Immediate Denial) ---")
print(df[['risk_score']].sort_values(by='risk_score', ascending=False))
