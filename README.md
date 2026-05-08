# First Payment Default (FPD) Risk Engine

This project is a predictive modeling framework designed for **Subprime Fintech Lenders**. It focuses on identifying "Hit-and-Run" borrowers—individuals who receive a loan and never make their first payment—using **TransUnion TruVision** behavioral signals and **Plaid** cash-flow indicators.

## 🎯 Industry Context
In high-risk lending environments (e.g., Payday, Installment, and Title loans), First Payment Default (FPD) is the single most expensive type of loss. This engine identifies fraudulent intent and "bust-out" patterns before funds are disbursed.

## 🏗 Modular Structure
The project uses an industry-standard modular layout to separate feature engineering from model training:

- `src/features/`: Logic for converting raw bureau data (Trended Data) into risk signals.
- `src/models/`: Machine learning pipeline using **XGBoost**.
- `data/`: (Local only) Placeholder for TransUnion/Plaid CSV exports.

## 🛠 Features (TruVision & Cash Flow Logic)
- **Balance Spike Detection**: Compares current debt against a 12-month average to flag "spiraling" debt.
- **Inquiry Velocity**: Monitors high volumes of short-term lending applications in the last 30 days.
- **Imbalance Mitigation**: Uses `scale_pos_weight` to handle the low-frequency, high-severity nature of FPD events.

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- VS Code (recommended)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   .\(\venv\Scripts\activate
%%\)MAGIT_PARSER_PROTECT%%   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Model
To run the local training simulation and view risk scores:
```bash
python src/models/train.py
```

## 📊 Evaluation Metric
The model prioritizes **AUCPR (Area Under Precision-Recall Curve)** over standard accuracy. In subprime risk, catching a small group of high-loss defaults is more valuable than correctly identifying thousands of "good" borrowers.
