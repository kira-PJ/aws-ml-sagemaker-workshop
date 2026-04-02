"""
Day 2 — SageMaker Processing Script
Cleans and engineers features from the customer churn dataset.

Usage: Run via SageMaker Processing Job or locally for testing.
Input:  /opt/ml/processing/input/customer_churn_lab_dataset.csv
Output: /opt/ml/processing/output/train/train.csv
        /opt/ml/processing/output/test/test.csv
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os

INPUT_PATH  = "/opt/ml/processing/input/customer_churn_lab_dataset.csv"
OUTPUT_TRAIN = "/opt/ml/processing/output/train/train.csv"
OUTPUT_TEST  = "/opt/ml/processing/output/test/test.csv"

df = pd.read_csv(INPUT_PATH)

# --- Cleaning ---
# 1. Impute age with median BEFORE filtering (avoids dropping blank rows)
df["age"].fillna(df["age"].median(), inplace=True)

# 2. Remove invalid rows
df = df[df["age"] >= 0]
df = df[df["tenure_months"] >= 0]

# 3. Impute numeric columns
df["monthly_charges"].fillna(df["monthly_charges"].median(), inplace=True)
df["total_charges"].fillna(df["total_charges"].median(), inplace=True)

# 4. Impute categorical columns
for col in ["contract_type", "internet_service", "payment_method"]:
    df[col].fillna(df[col].mode()[0], inplace=True)

# 5. Remove duplicates
df.drop_duplicates(inplace=True)

# 6. Remove outlier BEFORE feature engineering
df = df[df["monthly_charges"] < 200]

# --- Feature Engineering ---
df["value_score"]         = df["tenure_months"] * df["monthly_charges"]
df["is_long_term"]        = (df["tenure_months"] > 24).astype(int)
df["high_monthly_charge"] = (df["monthly_charges"] > 80).astype(int)
df["avg_charge_ratio"]    = df["total_charges"] / df["tenure_months"].clip(lower=1)
df["ticket_intensity"]    = df["support_tickets"] / df["tenure_months"].clip(lower=1)

# Bin age
df["age_band"] = pd.cut(
    df["age"],
    bins=[18, 29, 44, 59, 100],
    labels=["18-29", "30-44", "45-59", "60+"]
)

# 7. One-hot encode
df = pd.get_dummies(df, columns=["gender", "contract_type", "internet_service", "payment_method"])

# 8. Drop identifier
df.drop(columns=["customer_id"], inplace=True)

# 9. Scale numeric columns LAST
from sklearn.preprocessing import MinMaxScaler
scale_cols = ["age", "tenure_months", "monthly_charges", "support_tickets", "total_charges"]
scaler = MinMaxScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# --- Label first, no header (XGBoost requirement) ---
cols = ["churn"] + [c for c in df.columns if c != "churn"]
df = df[cols]

# --- Split and save ---
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

os.makedirs(os.path.dirname(OUTPUT_TRAIN), exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_TEST), exist_ok=True)

train_df.to_csv(OUTPUT_TRAIN, index=False, header=False)
test_df.to_csv(OUTPUT_TEST, index=False, header=False)

print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")
print("Preprocessing complete.")
