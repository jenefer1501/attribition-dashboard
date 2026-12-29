"""Employee Attrition Prediction - full pipeline on Palo_Alto_Networks.csv
Run:  python pipeline.py
Outputs: scored_employees.csv, model_params.json, model_results.csv, roc.png, importance.png, eda.png
"""
import pandas as pd, numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# 1. Load data (Attrition already 0/1; no ID column, so EmployeeID = row number)
df = pd.read_csv("Palo_Alto_Networks.csv", encoding="utf-8-sig")
df.insert(0, "EmployeeID", np.arange(1, len(df) + 1))

# 2. Feature engineering
df["IncomePerExperienceYear"] = df.MonthlyIncome / (df.TotalWorkingYears + 1)
df["PromotionDelayFlag"] = (df.YearsSinceLastPromotion >= 3).astype(int)
df["EngagementScore"] = df[["EnvironmentSatisfaction","JobSatisfaction","RelationshipSatisfaction","JobInvolvement","WorkLifeBalance"]].mean(axis=1)
df["WorkloadStressFlag"] = ((df.OverTime == "Yes") & (df.WorkLifeBalance <= 2)).astype(int)

# 3. Encode
y = df["Attrition"]
X = pd.get_dummies(df.drop(columns=["Attrition", "EmployeeID"]), drop_first=True).astype(float)
cols = list(X.columns)

# 4. Compare three models on a stratified 80/20 split (SMOTE on training data only)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
sc = StandardScaler().fit(Xtr)
Xtr_sm, ytr_sm = SMOTE(random_state=42).fit_resample(sc.transform(Xtr), ytr)
Xte_s = sc.transform(Xte)
models = {
 "Logistic Regression": LogisticRegression(max_iter=2000, C=0.5),
 "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=10, random_state=42, n_jobs=-1),
 "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42),
}
res = {}; plt.figure(figsize=(6, 5))
for n, m in models.items():
    m.fit(Xtr_sm, ytr_sm)
    p = m.predict_proba(Xte_s)[:, 1]; pred = (p >= 0.5).astype(int)
    res[n] = dict(Accuracy=accuracy_score(yte, pred), Precision=precision_score(yte, pred), Recall=recall_score(yte, pred), F1=f1_score(yte, pred), ROC_AUC=roc_auc_score(yte, p))
    fpr, tpr, _ = roc_curve(yte, p); plt.plot(fpr, tpr, label=f"{n} (AUC={res[n]['ROC_AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curves"); plt.legend(); plt.tight_layout(); plt.savefig("roc.png", dpi=150); plt.close()
R = pd.DataFrame(res).T.round(3); R.to_csv("model_results.csv"); print(R)

# 5. Deployed model = Logistic Regression (best recall, explainable). Honest scores via 5-fold CV
mk = lambda: Pipeline([("sc", StandardScaler()), ("sm", SMOTE(random_state=42)), ("m", LogisticRegression(max_iter=2000, C=0.5))])
oof = np.zeros(len(X))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
    oof[te] = mk().fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
pred = (oof >= 0.5).astype(int)
print("5-fold CV: AUC %.3f Recall %.3f Precision %.3f F1 %.3f" % (roc_auc_score(y, oof), recall_score(y, pred), precision_score(y, pred), f1_score(y, pred)))
out = df.copy(); out["AttritionProbability"] = oof.round(4)
out["RiskCategory"] = pd.cut(oof, [-1, 0.3, 0.6, 2], labels=["Low", "Medium", "High"])
out.to_csv("scored_employees.csv", index=False)
print(out.RiskCategory.value_counts()); print(out.groupby("RiskCategory", observed=True).Attrition.agg(["count", "sum", "mean"]).round(3))

# 6. Final model on all data -> save plain parameters (no pickle, works on any Python version)
final = mk().fit(X, y); s, l = final.named_steps["sc"], final.named_steps["m"]
json.dump(dict(cols=cols, mean=s.mean_.tolist(), scale=s.scale_.tolist(), coef=l.coef_[0].tolist(), intercept=float(l.intercept_[0])), open("model_params.json", "w"))

# 7. Charts
imp = pd.Series(models["XGBoost"].feature_importances_, index=cols).sort_values(ascending=False).head(12)
plt.figure(figsize=(7, 5)); imp[::-1].plot.barh(color="#1f4e79"); plt.title("Top 12 Drivers of Attrition (XGBoost)"); plt.tight_layout(); plt.savefig("importance.png", dpi=150); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
df.assign(OT=df.OverTime).groupby("OT").Attrition.mean().mul(100).plot.bar(ax=ax[0], color="#c0392b"); ax[0].set_title("Attrition % by OverTime")
df.groupby("JobSatisfaction").Attrition.mean().mul(100).plot.bar(ax=ax[1], color="#2e86c1"); ax[1].set_title("Attrition % by Job Satisfaction")
df.groupby("Department").Attrition.mean().mul(100).plot.bar(ax=ax[2], color="#117a65"); ax[2].set_title("Attrition % by Department")
plt.tight_layout(); plt.savefig("eda.png", dpi=150); plt.close()
print(df.PerformanceRating.value_counts().to_dict())
