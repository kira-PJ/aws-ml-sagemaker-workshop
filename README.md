# AWS Machine Learning End to End with SageMaker

A hands-on workshop series covering the full ML lifecycle on AWS — from raw data preparation through model training, deployment, and MLOps pipelines with monitoring.

**YouTube Playlist:** [Watch the full series](https://www.youtube.com/playlist?list=PLOHR6y1Ug2S5IPzYyTo34shskoq67p4zj)  
**Instructor:** Pauline Namwakira — AWS Authorized Instructor | [KiraTechHub](https://www.youtube.com/@kiratechhub)

---

## What You Will Build

A customer churn prediction system on AWS SageMaker — end to end. You will take raw messy data, clean it, engineer features, train an XGBoost model, tune it automatically, deploy it as a real-time endpoint, and wrap everything in a reusable MLOps pipeline with monitoring.

**Business problem:** Predicting which customers are likely to leave before they do, so the business can intervene proactively.

---

## Workshop Structure

| Day | Topic | Video | Notebook |
|-----|-------|-------|----------|
| Day 2 | Data Preparation with SageMaker Data Wrangler | [Watch](https://www.youtube.com/playlist?list=PLOHR6y1Ug2S5IPzYyTo34shskoq67p4zj) | [day2/](./day2-data-wrangler/) |
| Day 3 | Model Training and Hyperparameter Tuning | [Watch](https://www.youtube.com/playlist?list=PLOHR6y1Ug2S5IPzYyTo34shskoq67p4zj) | [day3/](./day3-training/) |
| Day 4 | Model Deployment and Auto Scaling | [Watch](https://www.youtube.com/playlist?list=PLOHR6y1Ug2S5IPzYyTo34shskoq67p4zj) | [day4/](./day4-deployment/) |
| Day 5 | MLOps Pipelines and Model Monitoring | [Watch](https://www.youtube.com/playlist?list=PLOHR6y1Ug2S5IPzYyTo34shskoq67p4zj) | [day5/](./day5-mlops/) |

---

## AWS Services Used

- **Amazon SageMaker** — Data Wrangler, Training Jobs, Hyperparameter Tuning, Endpoints, Pipelines
- **Amazon S3** — Data storage and model artifacts
- **Amazon CloudWatch** — Endpoint monitoring and alerting
- **AWS IAM** — Execution roles and permissions

---

## Day 2 — Data Preparation with SageMaker Data Wrangler

**Dataset:** Customer churn dataset (50 rows, 12 columns)  
**Goal:** Clean raw data, engineer features, build a reusable processing pipeline

### What the data contains
- `churn` — target column (1 = customer left, 0 = stayed)
- Numeric: `age`, `tenure_months`, `monthly_charges`, `total_charges`, `support_tickets`
- Categorical: `gender`, `contract_type`, `internet_service`, `payment_method`

### Data quality issues found
- 5 missing values across multiple columns
- 2 duplicate rows
- Invalid values: `age = -5`, `tenure_months = -1`
- Outlier: `monthly_charges = 999.99`
- Zero tenure edge case requiring division protection

### Cleaning steps (in order)
1. Impute missing `age` with approximate median — before filtering, so the blank row is filled rather than dropped
2. Filter `age >= 0` — removes the -5 row
3. Filter `tenure_months >= 0` — removes the -1 row
4. Impute `monthly_charges` and `total_charges` with median — median chosen specifically because of the 999.99 outlier
5. Impute categorical columns with most frequent value
6. Remove duplicate rows
7. One-hot encode categorical columns (output style: Columns, not Vector)

### Engineered features
```python
df['value_score']        = df['tenure_months'] * df['monthly_charges']
df['is_long_term']       = (df['tenure_months'] > 24).astype(int)
df['high_monthly_charge']= (df['monthly_charges'] > 80).astype(int)
df['avg_charge_ratio']   = df['total_charges'] / df['tenure_months'].clip(lower=1)
df['ticket_intensity']   = df['support_tickets'] / df['tenure_months'].clip(lower=1)
```

> `.clip(lower=1)` prevents division by zero for zero-tenure customers

### Key decisions
- **Impute before filter** — avoids dropping rows with missing values during age filtering
- **Median over mean** — resistant to the 999.99 outlier
- **Remove outlier before feature engineering** — `value_score` multiplies tenure by charges, so the outlier must be gone first
- **Scale last** — all engineered features use raw values; scaling first would break thresholds like `tenure > 24`

---

## Day 3 — Model Training and Hyperparameter Tuning

**Dataset:** 180 rows, 17 columns, ~52% churn rate (balanced)  
**Algorithm:** SageMaker built-in XGBoost 1.5-1

### Data split
```python
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y)
X_val, X_test, y_val, y_test     = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp)
# Result: 126 train / 27 val / 27 test
```

> `stratify=y` preserves the churn ratio in each split

### SageMaker XGBoost format requirement
- Label column must be **first**
- **No header row**
- **No index column**

```python
train_df = pd.concat([y_train, X_train], axis=1)
train_df.to_csv("train.csv", index=False, header=False)
```

### Baseline hyperparameters
```python
objective        = "binary:logistic"
eval_metric      = "auc"
max_depth        = 4
eta              = 0.2
min_child_weight = 1
subsample        = 0.8
num_round        = 80
```

### Hyperparameter tuning
```python
hyperparameter_ranges = {
    "max_depth":        IntegerParameter(3, 8),
    "eta":              ContinuousParameter(0.05, 0.3),
    "min_child_weight": IntegerParameter(1, 6),
    "subsample":        ContinuousParameter(0.6, 1.0),
    "num_round":        IntegerParameter(50, 150),
}
# 6 total jobs, 2 parallel, optimizing validation:auc
```

### Results
| Metric | Score |
|--------|-------|
| Accuracy | 0.741 |
| Precision | 0.733 |
| Recall | 0.786 |
| F1 | 0.759 |

> For churn prediction, **recall is the priority metric** — missing a churner costs more than a false alarm

---

## Day 4 — Model Deployment and Auto Scaling

**Goal:** Deploy the best HPO model as a real-time endpoint with auto scaling

### Deployment
```python
model = sagemaker.model.Model(
    image_uri=container,   # same XGBoost version as training
    model_data=model_artifact,
    role=role,
)
model.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.large",
    endpoint_name="churn-deployment-lab4",
)
```

> Always use the same container version for inference as training

### Schema matching
The inference payload must match the training schema exactly — same columns, same order, same encoding.

```python
model_columns = [
    "age", "tenure_months", "monthly_charges", "total_charges",
    "support_tickets_last_6m", "avg_monthly_usage_gb", "payment_delay_days",
    "is_paperless", "has_streaming",
    "contract_month_to_month", "contract_one_year", "contract_two_year",
    "internet_dsl", "internet_fiber", "internet_none"
]
df_final = df_encoded.reindex(columns=model_columns, fill_value=0)
```

### Test cases
| Case | Profile | Churn Probability | Risk |
|------|---------|-------------------|------|
| A | Age 28, 4 months tenure, month-to-month, fiber, no support | 0.696 | HIGH |
| B | Age 57, 46 months tenure, two-year contract, DSL, tech support | 0.132 | LOW |
| C | Age 35, 18 months tenure, one-year contract, fiber, no support | 0.373 | MEDIUM |

### Auto scaling configuration
```python
# Register scalable target
MinCapacity=1, MaxCapacity=3

# Target tracking policy
TargetValue=70.0  # invocations per instance per minute
ScaleOutCooldown=60   # seconds before adding another instance
ScaleInCooldown=300   # seconds before removing an instance
```

> Always delete the endpoint when done — ~$0.13/hour for ml.m5.large

---

## Day 5 — MLOps Pipelines and Model Monitoring

**Goal:** Automate the full ML workflow as a SageMaker Pipeline and monitor for data drift

### Pipeline structure
```
ProcessingStep (sklearn) → TrainingStep (XGBoost) → EvaluationStep (custom script)
```

Steps pass data via pipeline properties — no hardcoded S3 paths:
```python
s3_data=step_process.properties.ProcessingOutputConfig.Outputs['train-data'].S3Output.S3Uri
```

### Preprocessing script requirements
- Input path: `/opt/ml/processing/input/`
- Output path: `/opt/ml/processing/output/`
- SageMaker handles S3 upload/download automatically

### Pipeline results
| Metric | Score |
|--------|-------|
| Accuracy | 0.975 |
| Precision | 1.0 |
| Recall | 0.944 |
| F1 | 0.971 |

### Data drift example
```
Contract Type Distribution
Month-to-month:  Training 55%  →  New data 20%  ⚠️ DRIFT
Two year:        Training 20%  →  New data 50%  ⚠️ DRIFT
```

When drift is detected, re-run the pipeline with new data:
```python
execution = pipeline.start()
```

---

## Prerequisites

- AWS account with SageMaker Studio configured
- IAM execution role with SageMaker and S3 permissions
- Python 3, boto3, sagemaker SDK

---

## Cleanup

Always delete endpoints after each lab:
```python
predictor.delete_endpoint()
# or
sm_client.delete_endpoint(EndpointName="your-endpoint-name")
```

---

## About the Instructor

Pauline Namwakira is an AWS Authorized Instructor and Cloud Solutions Architect based in Nairobi, Kenya. She delivers AWS training across banking, fintech, aviation, and energy sectors.

- YouTube: [KiraTechHub](https://www.youtube.com/@kiratechhub)
- LinkedIn: [paulinenamwakira](https://www.linkedin.com/in/paulinenamwakira/)
- Website: [kiratechhub.com](https://kiratechhub.com)
