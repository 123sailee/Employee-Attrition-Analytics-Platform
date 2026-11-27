\# Employee Attrition Analytics Platform



An end-to-end predictive HR analytics platform combining multi-family machine learning benchmarking, SHAP explainability, a secured FastAPI REST scoring endpoint, an interactive Streamlit executive dashboard, and automated CI/CD retraining.



\---



\## 1. Project Architecture \& Workflow

1\. \*\*Data Engineering \& Preprocessing:\*\* Stratified 80/20 split on the IBM HR Analytics dataset ($N = 1,470$, 35 attributes, 16.1% baseline attrition), applying `StandardScaler` to numerical features and `OneHotEncoder(handle\_unknown="ignore")` to categorical features.

2\. \*\*Multi-Family Model Benchmarking:\*\* Evaluated five distinct algorithmic families—Linear Discriminant Analysis (LDA), Multi-Layer Perceptron (MLP), XGBoost, Quadratic Discriminant Analysis (QDA), and Gaussian Naive Bayes—selecting \*\*LDA\*\* as the production champion.

3\. \*\*Explainable AI (SHAP):\*\* Computed global feature attributions via `shap.LinearExplainer` to surface root-cause drivers of employee turnover.

4\. \*\*REST API Serving (`app.py`):\*\* Production FastAPI service protected with `X-API-Key` header authentication, default median/mode imputation for partial payloads, and live `/metrics` latency telemetry.

5\. \*\*Interactive HR Dashboard (`dashboard.py`):\*\* Streamlit + Plotly executive interface featuring workforce KPIs, departmental attrition trends, risk tier segmentation, and a real-time employee risk simulator.

6\. \*\*Automated Retraining (`.github/workflows/retrain.yml`):\*\* Monthly GitHub Actions pipeline that retrains the LDA pipeline and enforces a `ROC-AUC >= 0.75` quality gate.



\---



\## 2. Model Benchmark Comparison

Evaluated on the held-out stratified test set ($n = 294$):



| Model Family | Algorithm | ROC-AUC | F1-Score | Deployment Status |

| :--- | :--- | :---: | :---: | :--- |

| \*\*Discriminant Analysis\*\* | \*\*Linear Discriminant Analysis (LDA)\*\* | \*\*0.7971\*\* | \*\*0.4737\*\* | \*\*Deployed (Production)\*\* |

| \*\*Neural Networks\*\* | Multi-Layer Perceptron (`(64, 32)`, ReLU, early stopping) | 0.7956 | 0.4658 | Evaluated |

| \*\*Classical ML (Ensemble)\*\* | XGBoost (`scale\_pos\_weight=5`) | 0.7523 | 0.4348 | Evaluated |

| \*\*Discriminant Analysis\*\* | Quadratic Discriminant Analysis (`reg\_param=0.1`) | 0.7222 | 0.4673 | Evaluated |

| \*\*Bayesian Classification\*\* | Gaussian Naive Bayes (`GaussianNB`) | 0.7032 | 0.3735 | Evaluated |



\---



\## 3. Key Workforce \& SHAP Insights

\* \*\*Workforce Baseline:\*\* \*\*83.9%\*\* retention rate vs. \*\*16.1%\*\* historical attrition; \*\*103 employees (7.01%)\*\* are actively flagged as \*\*High Risk\*\* ($\\ge 60\\%$ attrition probability).

\* \*\*High-Risk Segments:\*\* \*\*Sales\*\* leads departmental turnover (\~20.6%), with \*\*Sales Representatives\*\* (`>70%` predicted risk) and \*\*Laboratory Technicians\*\* (`\~47%` predicted risk) working \*\*OverTime\*\* exhibiting the highest turnover vulnerability.

\* \*\*Primary Drivers (SHAP):\*\* Low `EnvironmentSatisfaction`, `OverTime = Yes`, higher `NumCompaniesWorked`, and lower `TotalWorkingYears` are the top positive contributors pushing employees toward attrition.

\* \*\*Projected Retention ROI:\*\* Retaining 25 high-risk employees annually (at an average replacement cost of $15,000 per role) saves \*\*$375,000 per year\*\*.



!\[SHAP Summary Plot](shap\_summary.png)



\---



\## 4. REST API Documentation (`app.py`)

\* \*\*Authentication Header:\*\* `X-API-Key: hr-attrition-secret-2026` (`401 Unauthorized` on missing/invalid keys)



| Method | Endpoint | Auth | Description |

| :--- | :--- | :---: | :--- |

| `GET` | `/health` | No | Returns service health and deployed model metrics |

| `GET` | `/metrics` | No | Returns live request count, average latency (`ms`), and high-risk alerts |

| `POST` | `/predict` | Yes | Predicts attrition probability, binary label, and risk tier (`Low`/`Medium`/`High`) |



\*\*Sample Request (`POST /predict`):\*\*

```json

{

&#x20; "features": {

&#x20;   "Age": 28,

&#x20;   "Department": "Sales",

&#x20;   "JobRole": "Sales Representative",

&#x20;   "MonthlyIncome": 3200,

&#x20;   "OverTime": "Yes",

&#x20;   "EnvironmentSatisfaction": 1,

&#x20;   "JobSatisfaction": 2,

&#x20;   "DistanceFromHome": 18,

&#x20;   "TotalWorkingYears": 3

&#x20; }

}

