# Employee Attrition Prediction and Risk Scoring System

A machine learning project that predicts which employees are likely to leave, gives each one a risk score, and explains why. It comes with an interactive Streamlit dashboard.

**Live dashboard:** https://attribition-dashboard-xrjb7rhlh7zjxijzxxz5mr.streamlit.app/

## Problem
HR teams usually find out about resignations too late. This project predicts attrition early so retention action can be planned instead of reactive.

## Dataset
IBM HR Analytics Employee Attrition dataset: 1,470 employees, 35 fields. 16.1% of employees left, so the classes are imbalanced.

## Method
1. **Preprocessing:** one-hot encoding, standard scaling, stratified train-test split, SMOTE for class imbalance
2. **Feature engineering:** income per experience year, promotion delay flag, engagement score, workload stress flag
3. **Models:** Logistic Regression, Random Forest, XGBoost
4. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, plus 5-fold cross-validation
5. **Risk scoring:** attrition probability with Low (<30%), Medium (30-60%) and High (>60%) bands

## Results
Logistic Regression was selected because it caught the most leavers and is easy to explain.

| Metric (5-fold CV) | Value |
|---|---|
| ROC-AUC | 0.82 |
| Recall | 0.72 |
| Precision | 0.38 |
| F1 | 0.50 |

| Risk band | Employees | Actual attrition |
|---|---|---|
| Low | 790 | 4.7% |
| Medium | 322 | 14.3% |
| High | 358 | 43.0% |

**Main drivers:** overtime, frequent business travel, single marital status, low income, short time with the current manager, and the Sales Representative role.

## Dashboard modules
- **Attrition Risk Dashboard:** risk distribution and high-risk counts
- **Employee Risk Profile:** individual probability and key contributing factors
- **Department-Level View:** average risk by department and job role
- **Explainability and What-If:** model drivers and scenario testing
- Filters for department and role, a risk threshold slider, and an employee ID selector

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `model_params.json` | Saved model parameters |
| `scored_employees.csv` | Every employee with probability and risk band |
| `pipeline.py` | Preprocessing, training and evaluation code |
| `data.csv` | Dataset |

## Limitations
- The dataset is a public, simulated sample, not real company data.
- SMOTE raises the predicted probabilities above the true 16% base rate, so scores should be read as a **ranking of relative risk**, not an exact chance of leaving.
- Results show correlation, not proof of cause.
- Scores should support retention conversations, not penalise employees.

## Author
Jenefer E
B.Com (Corporate Secretaryship), Ethiraj College
