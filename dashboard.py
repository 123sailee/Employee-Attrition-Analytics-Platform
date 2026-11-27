import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Employee Attrition Analytics Platform", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    df["AttritionFlag"] = df["Attrition"].map({"Yes": 1, "No": 0})
    return df

@st.cache_resource
def load_model():
    return joblib.load("attrition_model.pkl")

df = load_data()
artifact = load_model()
pipeline = artifact["pipeline"]
feature_cols = artifact["feature_columns"]

df["AttritionProb"] = pipeline.predict_proba(df[feature_cols])[:, 1]
df["RiskCategory"] = pd.cut(
    df["AttritionProb"], bins=[-0.01, 0.30, 0.60, 1.01],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

st.title("Employee Attrition Analytics Platform")
st.caption(f"Production Model: **{artifact['model_name']}** | Test ROC-AUC: **{artifact['metrics']['roc_auc']}** | F1-Score: **{artifact['metrics']['f1']}**")

dept_filter = st.sidebar.multiselect("Filter by Department", df["Department"].unique(), default=df["Department"].unique())
filtered = df[df["Department"].isin(dept_filter)]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Workforce", f"{len(filtered):,}")
k2.metric("Retention Rate", f"{100 - filtered['AttritionFlag'].mean()*100:.1f}%")
k3.metric("Historical Attrition Rate", f"{filtered['AttritionFlag'].mean()*100:.1f}%")
k4.metric("Active High-Risk Employees", f"{(filtered['RiskCategory'] == 'High Risk').sum()}")

tab1, tab2, tab3 = st.tabs(["Workforce & Department Trends", "Live Attrition Simulator", "Model Performance & SHAP"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        dept_summary = filtered.groupby("Department", as_index=False)["AttritionFlag"].mean()
        dept_summary["AttritionRate(%)"] = dept_summary["AttritionFlag"] * 100
        st.plotly_chart(px.bar(dept_summary, x="Department", y="AttritionRate(%)", color="Department", title="Attrition Rate by Department"), width="stretch")
    with c2:
        risk_counts = filtered["RiskCategory"].value_counts().reset_index()
        risk_counts.columns = ["RiskCategory", "Count"]
        st.plotly_chart(px.pie(risk_counts, names="RiskCategory", values="Count", hole=0.45, title="Workforce Risk Categories"), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(px.histogram(filtered, x="Age", color="Attrition", barmode="overlay", title="Workforce Age Demographics vs. Attrition"), width="stretch")
    with c4:
        st.plotly_chart(px.bar(
            filtered.groupby(["OverTime", "JobRole"], as_index=False)["AttritionProb"].mean(),
            x="JobRole", y="AttritionProb", color="OverTime", barmode="group",
            title="Predicted Risk by Job Role & OverTime"
        ), width="stretch")

with tab2:
    st.subheader("Real-Time Employee Attrition Risk Scoring")
    col_a, col_b, col_c = st.columns(3)
    age = col_a.slider("Age", 18, 60, 30)
    dept = col_b.selectbox("Department", df["Department"].unique())
    role = col_c.selectbox("Job Role", df["JobRole"].unique())
    income = col_a.number_input("Monthly Income ($)", 1000, 20000, 3500, step=250)
    overtime = col_b.selectbox("OverTime", ["Yes", "No"])
    env_sat = col_c.select_slider("Environment Satisfaction (1=Low, 4=High)", options=[1, 2, 3, 4], value=2)
    job_sat = col_a.select_slider("Job Satisfaction (1=Low, 4=High)", options=[1, 2, 3, 4], value=2)
    dist = col_b.slider("Distance From Home (km)", 1, 30, 10)
    total_yrs = col_c.slider("Total Working Years", 0, 40, 4)

    if st.button("Predict Attrition Risk", type="primary"):
        sample = {col: (df[col].median() if col in artifact["numeric_columns"] else df[col].mode()[0]) for col in feature_cols}
        sample.update({
            "Age": age, "Department": dept, "JobRole": role,
            "MonthlyIncome": income, "OverTime": overtime,
            "EnvironmentSatisfaction": env_sat, "JobSatisfaction": job_sat,
            "DistanceFromHome": dist, "TotalWorkingYears": total_yrs
        })
        prob = float(pipeline.predict_proba(pd.DataFrame([sample])[feature_cols])[0][1])
        risk = "High Risk" if prob >= 0.60 else ("Medium Risk" if prob >= 0.30 else "Low Risk")
        st.success(f"**Predicted Attrition Probability:** {prob*100:.1f}% — **{risk}**")

with tab3:
    st.subheader("Model Benchmark Comparison & SHAP Explainability")
    perf_df = pd.DataFrame([
        {"Model": "Linear Discriminant Analysis (LDA)", "ROC-AUC": 0.7971, "F1-Score": 0.4737, "Status": "Deployed"},
        {"Model": "Neural Network (MLP)", "ROC-AUC": 0.7956, "F1-Score": 0.4658, "Status": "Evaluated"},
        {"Model": "XGBoost (Classical ML)", "ROC-AUC": 0.7523, "F1-Score": 0.4348, "Status": "Evaluated"},
        {"Model": "Quadratic Discriminant Analysis (QDA)", "ROC-AUC": 0.7222, "F1-Score": 0.4673, "Status": "Evaluated"},
        {"Model": "Bayesian (GaussianNB)", "ROC-AUC": 0.7032, "F1-Score": 0.3735, "Status": "Evaluated"},
    ])
    st.dataframe(perf_df, width="stretch")
    st.image("shap_summary.png", caption="SHAP Feature Impact on Attrition Prediction")
