import pandas as pd
from sklearn.model_selection import train_test_split
import os

# SageMaker Processing mounts input/output to these paths
input_path = '/opt/ml/processing/input/day5_mlops_dataset.csv'
output_train = '/opt/ml/processing/output/train/train.csv'
output_test = '/opt/ml/processing/output/test/test.csv'

# Load data
df = pd.read_csv(input_path)
print(f"Loaded {len(df)} rows, {len(df.columns)} columns")

# Drop non-feature columns
df = df.drop(columns=['customer_id'])

# Encode categoricals
df['contract_type'] = df['contract_type'].map({
    'Month-to-month': 0, 'One year': 1, 'Two year': 2
})
df['internet_service'] = df['internet_service'].map({
    'Fiber': 2, 'DSL': 1, 'None': 0
})

print(f"Churn rate: {df['churn'].mean():.2%}")
print(df.head())

# Split — churn column is target, must be first for XGBoost built-in
cols = ['churn'] + [c for c in df.columns if c != 'churn']
df = df[cols]

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")

# Save — no header, no index (XGBoost built-in expects this)
os.makedirs(os.path.dirname(output_train), exist_ok=True)
os.makedirs(os.path.dirname(output_test), exist_ok=True)

train_df.to_csv(output_train, header=False, index=False)
test_df.to_csv(output_test, header=False, index=False)

print("Preprocessing complete ✓")
