import pandas as pd
import xgboost as xgb
import sys
import os

# Allow importing from the src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from features.truvision import extract_fpd_signals

# 1. Mock Data for Subprime Risk (Simulating TransUnion/Plaid)
data = {
    'current_total_balance': [10000, 1000, 15000, 1200, 20000], # Extreme high vs low
    'avg_balance_12m': [2000, 1100, 2500, 1300, 3000],        # Spikes vs stability
    'st_lending_inquiries_count': [10, 0, 12, 1, 15],         # High velocity vs none
    'fpd_target': [1, 0, 1, 0, 1]                             # Defaults matched to high risk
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
