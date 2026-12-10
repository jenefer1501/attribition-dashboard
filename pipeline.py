import pandas as pd, numpy as np, joblib, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

df = pd.read_csv("data.csv", encoding="utf-8-sig")
df["Attrition"] = (df["Attrition"]=="Yes").astype(int)
df = df.drop(columns=["EmployeeCount","StandardHours","Over18"])

# Feature engineering
df["IncomePerExperienceYear"] = df.MonthlyIncome/(df.TotalWorkingYears+1)
df["PromotionDelayFlag"] = (df.YearsSinceLastPromotion>=3).astype(int)
df["EngagementScore"] = df[["EnvironmentSatisfaction","JobSatisfaction","RelationshipSatisfaction","JobInvolvement","WorkLifeBalance"]].mean(axis=1)
df["WorkloadStressFlag"] = ((df.OverTime=="Yes")&(df.WorkLifeBalance<=2)).astype(int)

ids = df["EmployeeNumber"]; y = df["Attrition"]
X = df.drop(columns=["Attrition","EmployeeNumber"])
X = pd.get_dummies(X, drop_first=True).astype(float)
cols = list(X.columns)

Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
sc = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
Xtr_sm, ytr_sm = SMOTE(random_state=42).fit_resample(Xtr_s, ytr)

models = {
 "Logistic Regression": LogisticRegression(max_iter=2000, C=0.5),
 "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=10, random_state=42, n_jobs=-1),
 "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42),
}
res = {}; plt.figure(figsize=(6,5))
for n,m in models.items():
    m.fit(Xtr_sm, ytr_sm)
    p = m.predict_proba(Xte_s)[:,1]; pred = (p>=0.5).astype(int)
    res[n] = dict(Accuracy=accuracy_score(yte,pred), Precision=precision_score(yte,pred), Recall=recall_score(yte,pred), F1=f1_score(yte,pred), ROC_AUC=roc_auc_score(yte,p))
    fpr,tpr,_ = roc_curve(yte,p); plt.plot(fpr,tpr,label=f"{n} (AUC={res[n]['ROC_AUC']:.3f})")
plt.plot([0,1],[0,1],"k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curves"); plt.legend(); plt.tight_layout(); plt.savefig("roc.png",dpi=150); plt.close()
R = pd.DataFrame(res).T.round(3); print(R); R.to_csv("model_results.csv")

best = R["ROC_AUC"].idxmax(); print("BEST:",best)
bm = models[best]
allp = bm.predict_proba(sc.transform(X))[:,1]
out = df.copy(); out["AttritionProbability"]=allp
out["RiskCategory"]=pd.cut(allp,[-1,0.3,0.6,2],labels=["Low","Medium","High"])
out.to_csv("scored_employees.csv",index=False)
print(out.RiskCategory.value_counts())
joblib.dump(dict(model=bm,scaler=sc,cols=cols,best=best),"model.joblib")

# Feature importance from RF and XGB
imp = pd.Series(models["XGBoost"].feature_importances_,index=cols).sort_values(ascending=False).head(12)
imp.to_csv("importance.csv"); print(imp)
plt.figure(figsize=(7,5)); imp[::-1].plot.barh(color="#1f4e79"); plt.title("Top 12 Drivers of Attrition (XGBoost)"); plt.tight_layout(); plt.savefig("importance.png",dpi=150); plt.close()

# EDA charts
fig,ax=plt.subplots(1,3,figsize=(14,4))
df.groupby("OverTime").Attrition.mean().mul(100).plot.bar(ax=ax[0],color="#c0392b"); ax[0].set_title("Attrition % by OverTime")
df.groupby("JobSatisfaction").Attrition.mean().mul(100).plot.bar(ax=ax[1],color="#2e86c1"); ax[1].set_title("Attrition % by Job Satisfaction")
df.groupby("Department").Attrition.mean().mul(100).plot.bar(ax=ax[2],color="#117a65"); ax[2].set_title("Attrition % by Department")
plt.tight_layout(); plt.savefig("eda.png",dpi=150); plt.close()
print(df.groupby("OverTime").Attrition.mean().round(3).to_dict(), round(df.Attrition.mean(),3))
