import json
import pandas as pd
import numpy as np
import xgboost as xgb
import tarfile
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Paths SageMaker mounts
model_path = '/opt/ml/processing/model/model.tar.gz'
test_path = '/opt/ml/processing/test/test.csv'
output_path = '/opt/ml/processing/evaluation/evaluation.json'

# Extract model
with tarfile.open(model_path) as tar:
    tar.extractall('/opt/ml/processing/model/')

model = xgb.Booster()
model.load_model('/opt/ml/processing/model/xgboost-model')

# Load test data (no header, first col is label)
df = pd.read_csv(test_path, header=None)
y_test = df.iloc[:, 0].values
X_test = df.iloc[:, 1:].values

dtest = xgb.DMatrix(X_test)
probs = model.predict(dtest)
preds = (probs >= 0.5).astype(int)

# Metrics
accuracy  = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds, zero_division=0)
recall    = recall_score(y_test, preds, zero_division=0)
f1        = f1_score(y_test, preds, zero_division=0)

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1:        {f1:.3f}")

# Save evaluation report
os.makedirs(os.path.dirname(output_path), exist_ok=True)
report = {
    "classification_metrics": {
        "accuracy":  {"value": round(accuracy, 3)},
        "precision": {"value": round(precision, 3)},
        "recall":    {"value": round(recall, 3)},
        "f1":        {"value": round(f1, 3)}
    }
}
with open(output_path, 'w') as f:
    json.dump(report, f)

print("Evaluation complete ✓")
