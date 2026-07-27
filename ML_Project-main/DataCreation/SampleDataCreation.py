import pandas as pd
import numpy as np
import random

np.random.seed(42)

n = 32000  # total samples

# Personal features
age = np.random.randint(21, 65, n)
income = np.random.normal(80000, 25000, n).astype(int)
home_type = np.random.choice(['rent', 'mortgage', 'own'], n, p=[0.35, 0.45, 0.2])
emp_years = np.clip(np.random.normal(7, 5, n).astype(int), 0, 40)
past_default = np.random.choice(['Y', 'N'], n, p=[0.12, 0.88])
credit_hist_years = np.clip(np.random.normal(9, 4, n).astype(int), 1, 30)

# Loan purpose (varied within small business)
loan_purpose = np.random.choice([
    'venture_expansion', 'equipment_purchase', 'medical_practice',
    'retail_store', 'manufacturing_unit', 'restaurant', 'consulting_firm',
    'logistics_business', 'construction_project', 'technology_startup'
], n, p=[0.12, 0.1, 0.07, 0.1, 0.1, 0.1, 0.08, 0.1, 0.08, 0.15])

# Loan grade and amount
loan_grade = np.random.choice(['A', 'B', 'C', 'D', 'E'], n, p=[0.25, 0.3, 0.25, 0.15, 0.05])

# Adjusted loan amount by purpose
base_amount = {
    'venture_expansion': (50000, 150000),
    'equipment_purchase': (40000, 120000),
    'medical_practice': (60000, 200000),
    'retail_store': (30000, 100000),
    'manufacturing_unit': (80000, 250000),
    'restaurant': (40000, 150000),
    'consulting_firm': (20000, 80000),
    'logistics_business': (60000, 180000),
    'construction_project': (100000, 250000),
    'technology_startup': (70000, 200000)
}
loan_amount = np.array([np.random.randint(*base_amount[p]) for p in loan_purpose])

# Interest rate slightly depends on grade
grade_interest = {'A': (6, 10), 'B': (9, 12), 'C': (11, 15), 'D': (14, 18), 'E': (17, 24)}
int_rate = np.array([np.round(np.random.uniform(*grade_interest[g]), 2) for g in loan_grade])

loan_to_income = np.round(loan_amount / income, 2)
zero_sales_days = np.clip(np.random.poisson(8, n), 0, 60)
cust_concentration = np.round(np.random.uniform(0.1, 0.9, n), 2)

# Compute risk score (influences loan_status)
risk_score = (
    (loan_to_income > 1.5).astype(float) * 0.3 +
    (past_default == 'Y').astype(float) * 0.4 +
    (int_rate > 15).astype(float) * 0.2 +
    (cust_concentration > 0.8).astype(float) * 0.1
)

# Convert to binary class (balanced 0/1)
prob_default = risk_score + np.random.normal(0, 0.1, n)
threshold = np.percentile(prob_default, 50)  # median split for balance
loan_status = (prob_default > threshold).astype(int)  # 0 = fully paid, 1 = default

# Combine all into DataFrame
df = pd.DataFrame({
    'age': age,
    'income': income,
    'home_type': home_type,
    'emp_years': emp_years,
    'past_default': past_default,
    'credit_hist_years': credit_hist_years,
    'loan_purpose': loan_purpose,
    'loan_grade': loan_grade,
    'loan_amount': loan_amount,
    'int_rate': int_rate,
    'loan_to_income': loan_to_income,
    'zero_sales_days': zero_sales_days,
    'cust_concentration': cust_concentration,
    'loan_status': loan_status
})

# Shuffle and save
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("balanced_small_business_loans.csv", index=False)

# Check balance
print(df['loan_status'].value_counts())
print("✅ Balanced synthetic dataset saved as 'balanced_small_business_loans.csv'")
print(df.head(10))
