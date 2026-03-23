import pandas as pd
import numpy as np
import random
import os

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_loan_data(num_records=5000):
    # Base distributions
    age = np.random.randint(21, 65, num_records)
    gender = np.random.choice(['Male', 'Female', 'Other'], num_records, p=[0.48, 0.48, 0.04])
    employment_length = np.random.randint(0, 40, num_records) # years
    
    # Introduce some logical correlation (older people generally have longer employment, higher income)
    # Income based on age and a random component
    base_income = 30000 + (age - 20) * 1500 + np.random.normal(0, 10000, num_records)
    base_income = np.maximum(base_income, 15000) # Minimum wage floor
    
    # High-income outliers
    outlier_idx = np.random.choice(num_records, int(num_records * 0.02), replace=False)
    base_income[outlier_idx] = base_income[outlier_idx] * np.random.uniform(5, 10, len(outlier_idx))
    income = np.round(base_income, 2)
    
    # Loan amount correlated with income but with some randomness
    loan_amount = income * np.random.uniform(0.1, 3.5, num_records)
    
    # High loan amount outliers
    out_loan_idx = np.random.choice(num_records, int(num_records * 0.02), replace=False)
    loan_amount[out_loan_idx] = loan_amount[out_loan_idx] * np.random.uniform(2, 5, len(out_loan_idx))
    loan_amount = np.round(loan_amount, 2)
    
    # Credit score: 300 - 850
    # Positively correlated with income, negatively correlated with huge loans
    score_base = 500 + (income / 1000) * 1.5 - (loan_amount / 1000) * 0.5 + np.random.normal(0, 50, num_records)
    credit_score = np.clip(score_base, 300, 850).astype(int)
    
    # Existing debt
    existing_debt = income * np.random.uniform(0.0, 0.8, num_records)
    existing_debt = np.round(existing_debt, 2)
    
    # Calculate true risk internally to generate labels
    # Not all these features will be directly present, we just use them for label gen
    dti_true = (existing_debt + (loan_amount * 0.1)) / income # Approximate annual debt obligation vs income
    risk_score = (850 - credit_score)/550 * 0.4 + dti_true * 0.4 + (loan_amount/income) * 0.2
    
    # Probability of default
    prob_default = 1 / (1 + np.exp(-(risk_score - 0.5) * 10))
    
    # Loan decision (1 = Approved, 0 = Rejected)
    # The bank approves if default probability is low
    approved = (np.random.rand(num_records) > prob_default).astype(int)
    
    # Construct DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Gender': gender,
        'Income': income,
        'Employment_Length': employment_length,
        'Credit_Score': credit_score,
        'Loan_Amount': loan_amount,
        'Existing_Debt': existing_debt,
        'Loan_Approved': approved
    })
    
    # Introduce missing values completely at random
    for col in ['Income', 'Employment_Length', 'Credit_Score']:
        missing_idx = np.random.choice(num_records, int(num_records * 0.05), replace=False)
        df.loc[missing_idx, col] = np.nan
        
    return df

if __name__ == "__main__":
    print("Generating synthetic loan data...")
    df = generate_loan_data(10000)
    output_path = "loan_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved dataset with {len(df)} records to {output_path}")
    
    print("\nSample Data:")
    print(df.head())
    
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    print("\nApproval Rate:")
    print(df['Loan_Approved'].value_counts(normalize=True))
