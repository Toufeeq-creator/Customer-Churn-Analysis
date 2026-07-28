# Customer Churn Analysis

Small end-to-end pipeline to analyze and predict customer churn.

## What it does

1. **Generate data** — synthetic telecom-style customer records
2. **Train model** — Random Forest with balanced classes
3. **Evaluate** — accuracy, ROC-AUC, confusion matrix, plots
4. **Score customers** — rank at-risk customers by churn probability

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# Full pipeline (data + train + evaluate)
python main.py

# Score top at-risk customers
python predict.py
```

## Outputs

| File | Description |
|------|-------------|
| `data/customers.csv` | Generated dataset |
| `output/churn_model.joblib` | Trained model |
| `output/model_evaluation.png` | Confusion matrix + ROC curve |
| `output/churn_by_contract.png` | Churn rate by contract type |

## Project structure

```
Customer Churn Analysis/
├── main.py           # End-to-end pipeline
├── predict.py        # Score customers
├── requirements.txt
├── src/
│   ├── data.py       # Data generation
│   └── model.py      # Training & evaluation
├── data/             # Generated CSV
└── output/           # Model & plots
```
InternID - CITS5374