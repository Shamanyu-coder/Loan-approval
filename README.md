# 🏦 Dynamic Loan Approval System

An end-to-end Machine Learning project that predicts loan approvals beyond a simple binary choice. It dynamically categorizes applicants into "Approve", "Conditional Approval", and "Reject" based on their risk profile, implements an explicit Risk Score, and utilizes SHAP to explain its reasoning in real-time.

---

## 🌟 Key Features

1. **Realistic Synthetic Data Generation**: Contains custom relationships between `Income`, `Credit_Score`, `Loan_Amount`, and perceived risk to mirror real-world applicant distributions.
2. **Comprehensive ML Pipeline (Jupyter Notebook)**:
   - **Data Processing**: Missing value imputation, outlier identification using standard methods, and `scikit-learn` Pipeline integration.
   - **Exploratory Data Analysis (EDA)**: Visualizations of Income ranges, Credit Score distributions, and Correlation Heatmaps using Seaborn & Matplotlib.
   - **Feature Engineering**: Engineered powerful features like `Debt-to-Income (DTI)`, `Credit_Utilization`, and a scaled `Risk_Score`.
   - **Modeling**: Benchmarked Logistic Regression, Decision Tree, Random Forest, and XGBoost.
   - **Hyperparameter Tuning**: Utilized `RandomizedSearchCV` on Random Forest to achieve an optimized ROC-AUC.
3. **Dynamic Decision System**: Rather than strict approval/rejection, the system issues conditional approvals (e.g., suggesting a higher interest rate) for "fence-sitter" applicants with moderate predictive probabilities.
4. **Explainable AI (XAI)**: Integrated `SHAP` (SHapley Additive exPlanations) to provide explicit, localized reasoning for *why* a particular loan was approved or rejected.
5. **Interactive Streamlit Dashboard**: 
   - A friendly UI to input applicant features.
   - Shows the immediate logic and real-time computation of `DTI` and `Risk_Score`.
   - Features a **What-If Simulation** tool to watch the predictive probability shift as requested loan limits or incomes change dynamically.
6. **Bias & Fairness Evaluation**: Examined disparate impact across `Gender` to ensure the final model generalizes fairly and responsibly.

---

## 📂 Project Structure

```text
├── app.py                            # Streamlit Application
├── create_notebook.py                # Script to recreate Notebook programmatically
├── generate_data.py                  # Script to generate synthetic dataset
├── loan_approval_pipeline.ipynb      # Main Jupyter Notebook
├── loan_approval_model.pkl           # Saved Scikit-Learn Pipeline
├── loan_data.csv                     # The synthetic generated dataset
└── README.md                         # This readme
```

---

## 🚀 How to Run Locally

### 1. Setup Virtual Environment
Ensure you have Python 3.8+ installed.

```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install pandas numpy scikit-learn xgboost shap streamlit matplotlib seaborn jupyter nbformat
```

### 3. Generate Data & Execute Notebook
Generate the data and run the notebook pipeline to generate the `.pkl` model:
```bash
python generate_data.py
python create_notebook.py
jupyter nbconvert --to notebook --execute loan_approval_pipeline.ipynb --inplace
```

### 4. Run the Streamlit Application
Start the Streamlit dashboard on `localhost`:
```bash
streamlit run app.py
```

---

## 📈 Business Insights
- **Heaviest Influencers**: `Credit_Score` and `Debt-to-Income (DTI)` overwhelmingly impact the raw probability of approval.
- **Risk Reductions for Banks**: By offering the "Conditional Approval" tier, banks capture high-interest revenue on moderately risky users while avoiding outright defaults (Rejects).
- **Applicant Recommendations**: The application explicitly instructs lower-tier applicants to focus heavily on reducing existing debt footprints rather than organically growing income, as DTI ratio improvements mathematically improve probability faster.
