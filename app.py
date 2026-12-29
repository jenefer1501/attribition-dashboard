import streamlit as st, pandas as pd, numpy as np, json
import plotly.express as px

st.set_page_config(page_title="Attrition Risk Dashboard", layout="wide")
df = pd.read_csv("scored_employees.csv")
P = json.load(open("model_params.json")); cols = P["cols"]
MEAN, SCALE, COEF, B = np.array(P["mean"]), np.array(P["scale"]), np.array(P["coef"]), P["intercept"]
def predict_prob(x):
    z = ((x.values.astype(float) - MEAN) / SCALE) @ COEF + B
    return 1 / (1 + np.exp(-z))
LABELS = pd.CategoricalDtype(["Low","Medium","High"], ordered=True)
COLORS = {"Low":"#2e9e5b","Medium":"#e6a817","High":"#c0392b"}

# ---------- Sidebar filters ----------
st.sidebar.title("Filters")
depts = st.sidebar.multiselect("Department", sorted(df.Department.unique()), default=sorted(df.Department.unique()))
role_opts = sorted(df[df.Department.isin(depts)].JobRole.unique())
roles = st.sidebar.multiselect("Job Role", role_opts, default=role_opts)
perfs = st.sidebar.multiselect("Performance rating (4 = outstanding)", sorted(df.PerformanceRating.unique()), default=sorted(df.PerformanceRating.unique()))
thr = st.sidebar.slider("High-risk threshold", 0.1, 0.9, 0.6, 0.05)
f = df[df.Department.isin(depts) & df.JobRole.isin(roles) & df.PerformanceRating.isin(perfs)].copy()
f["RiskCategory"] = f.RiskCategory.astype(LABELS)

page = st.sidebar.radio("Module", ["Attrition Risk Dashboard","Employee Risk Profile","Department-Level View","Explainability & What-If"])

if f.empty:
    st.warning("No employees match these filters. Clear them or pick matching ones (e.g. Research Director belongs to Research & Development).")
    st.stop()

def prep(row):
    d = pd.DataFrame([row]); d = pd.get_dummies(d, drop_first=False).astype(float)
    return d.reindex(columns=cols, fill_value=0.0)

def reasons(r):
    out=[]
    if r.OverTime=="Yes": out.append("Works overtime")
    if r.JobSatisfaction<=2: out.append("Low job satisfaction")
    if r.EnvironmentSatisfaction<=2: out.append("Low environment satisfaction")
    if r.WorkLifeBalance<=2: out.append("Poor work-life balance")
    if r.YearsSinceLastPromotion>=3: out.append("Promotion overdue (3+ yrs)")
    if r.BusinessTravel=="Travel_Frequently": out.append("Frequent business travel")
    if r.StockOptionLevel==0: out.append("No stock options")
    if r.MaritalStatus=="Single": out.append("Single (higher-risk group)")
    if r.NumCompaniesWorked>=5: out.append("Many previous employers")
    if r.MonthlyIncome<3000: out.append("Low monthly income")
    return out or ["No major risk flags"]

if page=="Attrition Risk Dashboard":
    st.title("Attrition Risk Dashboard")
    hi = (f.AttritionProbability>=thr).sum()
    hp = f[(f.PerformanceRating>=4) & (f.AttritionProbability>=thr)]
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Employees", len(f)); c2.metric(f"High risk (≥{thr:.0%})", int(hi))
    c3.metric("High performers at risk", len(hp)); c4.metric("Avg risk", f"{f.AttritionProbability.mean():.1%}"); c5.metric("Actual attrition", f"{f.Attrition.mean():.1%}")
    a,b = st.columns(2)
    cnt = f.RiskCategory.value_counts().reindex(["Low","Medium","High"]).reset_index(); cnt.columns=["Risk","Employees"]
    a.plotly_chart(px.bar(cnt,x="Risk",y="Employees",color="Risk",color_discrete_map=COLORS,title="Risk distribution"),width="stretch")
    b.plotly_chart(px.histogram(f,x="AttritionProbability",nbins=30,title="Attrition probability distribution"),width="stretch")
    st.subheader("High performers at high risk (rating 4, above threshold)")
    st.caption("Critical talent to prioritise for retention conversations.")
    st.dataframe(hp.sort_values("AttritionProbability",ascending=False)[["EmployeeID","Department","JobRole","PerformanceRating","MonthlyIncome","OverTime","AttritionProbability"]].head(20),width="stretch")
    st.subheader("Top 20 highest-risk employees")
    st.dataframe(f.sort_values("AttritionProbability",ascending=False)[["EmployeeID","Department","JobRole","OverTime","JobSatisfaction","MonthlyIncome","AttritionProbability","RiskCategory"]].head(20),width="stretch")

elif page=="Employee Risk Profile":
    st.title("Employee Risk Profile")
    emp = st.selectbox("Employee ID", f.EmployeeID.sort_values())
    r = f[f.EmployeeID==emp].iloc[0]
    p = r.AttritionProbability; cat = r.RiskCategory
    c1,c2,c3 = st.columns(3)
    c1.metric("Attrition probability", f"{p:.1%}"); c2.metric("Risk category", cat); c3.metric("Role", r.JobRole)
    st.progress(float(min(p,1.0)))
    st.subheader("Key contributing factors")
    for x in reasons(r): st.write("• "+x)
    st.subheader("Employee details")
    st.dataframe(r.drop(["AttritionProbability","RiskCategory"]).astype(str).to_frame("Value"),width="stretch")

elif page=="Department-Level View":
    st.title("Department-Level Risk View")
    g = f.groupby("Department").agg(Employees=("EmployeeID","count"),AvgRisk=("AttritionProbability","mean"),HighRisk=("AttritionProbability",lambda s:(s>=thr).sum())).reset_index()
    st.plotly_chart(px.bar(g,x="Department",y="AvgRisk",color="AvgRisk",color_continuous_scale="Reds",title="Average risk by department"),width="stretch")
    st.dataframe(g,width="stretch")
    r_ = f.groupby("JobRole").AttritionProbability.mean().sort_values().reset_index()
    st.plotly_chart(px.bar(r_,x="AttritionProbability",y="JobRole",orientation="h",title="Average risk by job role"),width="stretch")

else:
    st.title("Explainability & What-If")
    imp = pd.Series(COEF,index=cols).sort_values(key=abs,ascending=False).head(15)
    imp = imp.reset_index(); imp.columns=["Feature","Coefficient"]; imp["Effect"]=np.where(imp.Coefficient>0,"Raises risk","Lowers risk")
    st.plotly_chart(px.bar(imp.iloc[::-1],x="Coefficient",y="Feature",color="Effect",orientation="h",color_discrete_map={"Raises risk":"#c0392b","Lowers risk":"#2e9e5b"},title="Top drivers (model coefficients)"),width="stretch")
    st.subheader("What-if scenario")
    emp = st.selectbox("Employee ID", f.EmployeeID.sort_values(), key="wi")
    base = df[df.EmployeeID==emp].iloc[0].copy()
    c1,c2,c3 = st.columns(3)
    ot = c1.selectbox("OverTime",["Yes","No"],index=0 if base.OverTime=="Yes" else 1)
    js = c2.slider("Job satisfaction",1,4,int(base.JobSatisfaction))
    wl = c3.slider("Work-life balance",1,4,int(base.WorkLifeBalance))
    c4,c5,c6 = st.columns(3)
    so = c4.slider("Stock option level",0,3,int(base.StockOptionLevel))
    inc = c5.number_input("Monthly income",1000,30000,int(base.MonthlyIncome),500)
    ysp = c6.slider("Years since promotion",0,15,int(base.YearsSinceLastPromotion))
    new = base.copy()
    new["OverTime"]=ot; new["JobSatisfaction"]=js; new["WorkLifeBalance"]=wl; new["StockOptionLevel"]=so; new["MonthlyIncome"]=inc; new["YearsSinceLastPromotion"]=ysp
    new["IncomePerExperienceYear"]=inc/(new.TotalWorkingYears+1); new["PromotionDelayFlag"]=int(ysp>=3)
    new["WorkloadStressFlag"]=int(ot=="Yes" and wl<=2)
    new["EngagementScore"]=np.mean([new.EnvironmentSatisfaction,js,new.RelationshipSatisfaction,new.JobInvolvement,wl])
    row = new.drop(["Attrition","EmployeeID","AttritionProbability","RiskCategory"])
    p_new = predict_prob(prep(row))[0]
    st.metric("Scenario risk", f"{p_new:.1%}", delta=f"{(p_new-base.AttritionProbability)*100:+.1f} pts vs original ({base.AttritionProbability:.1%})", delta_color="inverse")
