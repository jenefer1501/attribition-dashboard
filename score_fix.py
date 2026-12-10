import pandas as pd, numpy as np, joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

out = pd.read_csv("scored_employees.csv")
art = joblib.load("model.joblib"); cols = art["cols"]
df = out.drop(columns=["AttritionProbability","RiskCategory"])
X = pd.get_dummies(df.drop(columns=["Attrition","EmployeeNumber"]),drop_first=True).astype(float)[cols]; y=df.Attrition
mk = lambda: Pipeline([("sc",StandardScaler()),("sm",SMOTE(random_state=42)),("m",LogisticRegression(max_iter=2000,C=0.5))])
oof = np.zeros(len(X))
for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
    p=mk().fit(X.iloc[tr],y.iloc[tr]); oof[te]=p.predict_proba(X.iloc[te])[:,1]
pred=(oof>=0.5).astype(int)
print("5-fold CV LogReg: AUC %.3f Recall %.3f Prec %.3f F1 %.3f"%(roc_auc_score(y,oof),recall_score(y,pred),precision_score(y,pred),f1_score(y,pred)))
out["AttritionProbability"]=oof.round(4)
out["RiskCategory"]=pd.cut(oof,[-1,0.3,0.6,2],labels=["Low","Medium","High"])
out.to_csv("scored_employees.csv",index=False)
print(out.RiskCategory.value_counts())
print(out.groupby("RiskCategory",observed=True).Attrition.mean().round(3))
final=mk().fit(X,y)
joblib.dump(dict(model=final,cols=cols,best="Logistic Regression"),"model.joblib")
coef=pd.Series(final.named_steps["m"].coef_[0],index=cols).sort_values(key=abs,ascending=False).head(12); print(coef.round(2))
