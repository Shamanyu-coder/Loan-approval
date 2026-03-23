import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

# Markdown cells with introduction
cells = [
    nbf.v4.new_markdown_cell("# Dynamic Loan Approval System - Complete ML Pipeline\n\n## 1. Introduction\nThis notebook builds a comprehensive ML pipeline for a dynamic loan approval system. We will perform Data Processing, EDA, Feature Engineering, Modeling, Hyperparameter Tuning, Explainability (SHAP), Fairness checks, and more."),
    
    nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\nimport shap\nfrom sklearn.model_selection import train_test_split, RandomizedSearchCV\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.tree import DecisionTreeClassifier\nfrom sklearn.ensemble import RandomForestClassifier\nimport xgboost as xgb\nfrom sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix\nfrom sklearn.preprocessing import StandardScaler, OneHotEncoder\nfrom sklearn.compose import ColumnTransformer\nfrom sklearn.pipeline import Pipeline\nfrom sklearn.impute import SimpleImputer\nimport pickle\n\nwarnings.filterwarnings('ignore')\n%matplotlib inline"),
    
    nbf.v4.new_markdown_cell("## 2. Data Loading & Initial Exploration"),
    nbf.v4.new_code_cell("df = pd.read_csv('loan_data.csv')\nprint(df.head())\nprint('\\nDataset Shape:', df.shape)\nprint('\\nMissing Values:\\n', df.isnull().sum())"),
    
    nbf.v4.new_markdown_cell("## 3. Exploratory Data Analysis (EDA)"),
    nbf.v4.new_code_cell("plt.figure(figsize=(10, 6))\nsns.histplot(df['Income'], bins=50, kde=True)\nplt.title('Income Distribution')\nplt.show()"),
    
    nbf.v4.new_code_cell("plt.figure(figsize=(10, 6))\nsns.boxplot(x='Loan_Approved', y='Income', data=df)\nplt.title('Income vs Loan Approval')\nplt.show()"),
    
    nbf.v4.new_code_cell("plt.figure(figsize=(10, 6))\nsns.histplot(df['Credit_Score'], bins=30, kde=True)\nplt.title('Credit Score Distribution')\nplt.show()"),
    
    nbf.v4.new_code_cell("plt.figure(figsize=(10, 8))\n# Select only numeric columns for correlation\nnumeric_df = df.select_dtypes(include=[np.number])\ncorr = numeric_df.corr()\nsns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')\nplt.title('Correlation Heatmap')\nplt.show()"),
    
    nbf.v4.new_markdown_cell("## 4. Feature Engineering & Preprocessing\n- **Debt-to-Income (DTI)**: Approximates the ratio of a user's total debt to their income.\n- **Credit Utilization Score**: A scaled estimate based on debt & income.\n- **Risk Score**: A composite feature that explicitly captures perceived risk (0-100)."),
    
    nbf.v4.new_code_cell("# Impute missing values for feature engineering first\nfor col in ['Income', 'Employment_Length', 'Credit_Score']:\n    df[col].fillna(df[col].median(), inplace=True)\n\n# Feature Engineering\ndf['DTI'] = (df['Existing_Debt'] + (df['Loan_Amount'] * 0.1)) / df['Income']\ndf['Credit_Utilization'] = df['Existing_Debt'] / (df['Income'] + 1) # simple proxy\n\n# Risk Score (0-100 where higher is riskier)\n# Combine low credit score, high DTI into a risk scale\nraw_risk = ((850 - df['Credit_Score']) / 550) * 50 + (df['DTI'] * 50)\ndf['Risk_Score'] = raw_risk.clip(0, 100)\n\n# Risk Category based on score\ndef categorize_risk(score):\n    if score < 30: return 'Low Risk'\n    elif score < 60: return 'Medium Risk'\n    else: return 'High Risk'\n\ndf['Risk_Category'] = df['Risk_Score'].apply(categorize_risk)"),
    
    nbf.v4.new_markdown_cell("## 5. Model Preparation & Tuning\nWe will use a proper `scikit-learn` Pipeline so we avoid data leakage."),
    nbf.v4.new_code_cell("X = df.drop(['Loan_Approved', 'Risk_Category'], axis=1)\ny = df['Loan_Approved']\n\n# Identify column types for the pipeline\nnum_cols = X.select_dtypes(include=[np.number]).columns.tolist()\ncat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()\n\n# Preprocessing pipeline\nnum_transformer = Pipeline(steps=[\n    ('imputer', SimpleImputer(strategy='median')),\n    ('scaler', StandardScaler())\n])\ncat_transformer = Pipeline(steps=[\n    ('imputer', SimpleImputer(strategy='most_frequent')),\n    ('onehot', OneHotEncoder(handle_unknown='ignore'))\n])\n\npreprocessor = ColumnTransformer(transformers=[\n    ('num', num_transformer, num_cols),\n    ('cat', cat_transformer, cat_cols)\n])\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"),
    
    nbf.v4.new_markdown_cell("### Train Multiple Models"),
    nbf.v4.new_code_cell("models = {\n    'Logistic Regression': LogisticRegression(max_iter=1000),\n    'Decision Tree': DecisionTreeClassifier(random_state=42),\n    'Random Forest': RandomForestClassifier(random_state=42),\n    'XGBoost': xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)\n}\n\nresults = {}\n\nfor name, model in models.items():\n    clf = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])\n    clf.fit(X_train, y_train)\n    y_pred = clf.predict(X_test)\n    \n    acc = accuracy_score(y_test, y_pred)\n    prec = precision_score(y_test, y_pred)\n    rec = recall_score(y_test, y_pred)\n    f1 = f1_score(y_test, y_pred)\n    \n    # ROC AUC\n    if hasattr(clf.named_steps['classifier'], 'predict_proba'):\n        y_prob = clf.predict_proba(X_test)[:, 1]\n        auc = roc_auc_score(y_test, y_prob)\n    else:\n        auc = np.nan\n        \n    results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'AUC': auc}\n    \nresults_df = pd.DataFrame(results).T\nprint(results_df)"),
    
    nbf.v4.new_markdown_cell("### Hyperparameter Tuning (Random Forest)\nUsing `RandomizedSearchCV` on Random Forest as our chosen strong model."),
    nbf.v4.new_code_cell("rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', RandomForestClassifier(random_state=42))])\n\nparam_grid = {\n    'classifier__n_estimators': [100, 200, 300],\n    'classifier__max_depth': [None, 10, 20, 30],\n    'classifier__min_samples_split': [2, 5, 10]\n}\n\nsearch = RandomizedSearchCV(rf_pipeline, param_grid, n_iter=10, cv=3, scoring='roc_auc', random_state=42, n_jobs=-1)\nsearch.fit(X_train, y_train)\n\nbest_model = search.best_estimator_\nprint('Best Params:', search.best_params_)\n\n# Evaluate best model\ny_pred_best = best_model.predict(X_test)\nprint('\\nOverall Accuracy:', accuracy_score(y_test, y_pred_best))\nprint('ROC AUC:', roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1]))"),
    
    nbf.v4.new_markdown_cell("## 6. Dynamic Decision System\nOutputs:\n- **Approve**: highly likely to repay (Probability >= 0.7)\n- **Conditional Approval**: Moderate risk, might require a higher interest rate (0.4 <= Prob < 0.7)\n- **Reject**: High risk (Prob < 0.4)"),
    nbf.v4.new_code_cell("def dynamic_decision(prob):\n    if prob >= 0.7: return 'Approve'\n    elif prob >= 0.4: return 'Conditional Approval (High Interest / Lower Amount)'\n    else: return 'Reject'\n\n# Test on a few samples\nprobs = best_model.predict_proba(X_test[:10])[:, 1]\ndecisions = [dynamic_decision(p) for p in probs]\n\ndemo_df = X_test[:10].copy()\ndemo_df['Predicted_Prob'] = probs\ndemo_df['System_Decision'] = decisions\nprint(demo_df[['Income', 'Loan_Amount', 'Credit_Score', 'Predicted_Prob', 'System_Decision']])"),
    
    nbf.v4.new_markdown_cell("## 7. Explainability (SHAP)\nUsing SHAP to explain feature impact on the model's decisions."),
    nbf.v4.new_code_cell("import shap\n\n# SHAP requires the preprocessed data directly since it works specifically on the classifier\nX_train_tf = best_model.named_steps['preprocessor'].transform(X_train)\nX_test_tf = best_model.named_steps['preprocessor'].transform(X_test)\n\n# Get feature names after one-hot encoding\nnum_features = num_cols\ncat_features = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_cols)\nall_features = num_features + list(cat_features)\n\n# Initialize TreeExplainer for Random Forest\nexplainer = shap.TreeExplainer(best_model.named_steps['classifier'])\n# Use a small background dataset for speed in the notebook\nshap_values = explainer.shap_values(X_test_tf[:100])\n\n# We plot for the positive class (approval)\n# Plot summary\nshap.summary_plot(shap_values[1] if isinstance(shap_values, list) else shap_values, X_test_tf[:100], feature_names=all_features)"),
    
    nbf.v4.new_markdown_cell("## 8. Bias & Fairness Check\nCheck disparate impact on \"Gender\" to ensure fairness. Does one gender get rejected way more than another?"),
    nbf.v4.new_code_cell("test_analysis = X_test.copy()\ntest_analysis['Actual'] = y_test\ntest_analysis['Prediction'] = best_model.predict(X_test)\n\nfairness_df = test_analysis.groupby('Gender').agg(\n    Approval_Rate=('Prediction', 'mean'),\n    Count=('Gender', 'count')\n).reset_index()\n\nprint(\"Approval Rate by Gender:\")\nprint(fairness_df)\n\nplt.figure(figsize=(8, 5))\nsns.barplot(x='Gender', y='Approval_Rate', data=fairness_df)\nplt.title('Approval Rate by Gender (Model Predictions)')\nplt.ylabel('Approval Rate')\nplt.show()"),
    
    nbf.v4.new_markdown_cell("## 9. Insights & Model Saving\n- **Factors influencing loan approval**: Credit score and DTI are massive. Higher income increases probability, bigger loans reduce it.\n- **Recommendations**: Users with conditional approval should increase their credit score above 720 and pay off existing debt to lower their DTI below 30%.\n\nNow we save the final model for the Streamlit app."),
    nbf.v4.new_code_cell("with open('loan_approval_model.pkl', 'wb') as f:\n    pickle.dump(best_model, f)\n\nprint('Model saved successfully for deployment!')")
]

nb['cells'] = cells

with open('loan_approval_pipeline.ipynb', 'w') as f:
    nbf.write(nb, f)

print('Successfully created loan_approval_pipeline.ipynb')
