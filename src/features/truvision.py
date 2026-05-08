import pandas as pd

def extract_fpd_signals(df):
    # Detect 'Bust-out' risk: Current debt vs 12-month average
    df['balance_spike_ratio'] = df['current_total_balance'] / (df['avg_balance_12m'] + 1)
    # Detect 'Velocity' risk: High volume of recent subprime apps
    df['high_inquiry_risk'] = (df['st_lending_inquiries_count'] > 3).astype(int)
    return df
