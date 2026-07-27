import math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load dataset
df = pd.read_csv("balanced_small_business_loans.csv")

# Check feature types
num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object']).columns.tolist()

print("Numerical columns:", num_cols)
print("Categorical columns:", cat_cols)

# Observation 1: Mixed feature types

# → Model must handle both numerical and categorical data
# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Observation 2: Only `loan_int_rate` and `person_emp_length` have small missing counts

# → Simple imputation won't bias the data
#  Correlation analysis (numerical)
plt.figure(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap (Numerical Features)")
plt.show()

# Observation 3: Weak correlations between features and target (`loan_status`)
# → Logistic Regression might not capture nonlinear relationships well
#  Relationship between categorical vars & target
# cat_features = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
cat_features = ['home_type','past_default','loan_purpose','loan_grade']
plt.figure(figsize=(12, 10))
for i, col in enumerate(cat_features, 1):
    plt.subplot(2, 2, i)
    sns.barplot(x=col, y='loan_status', data=df, estimator=np.mean, palette='coolwarm')
    plt.title(f"Default Rate by {col}")
plt.tight_layout()
plt.show()

# Observation 4: Nonlinear relations (e.g. some loan grades/intents default much more)
# → Tree-based models handle this better
#  Distribution & skewness (numerical)
# plt.figure(figsize=(15, 10))
# for i, col in enumerate(num_cols, 1):
#     plt.subplot(3, 3, i)
#     sns.histplot(df[col], kde=True, bins=30, color='skyblue')
#     plt.title(f'Distribution of {col}')
# plt.tight_layout()
# plt.show()
plt.figure(figsize=(15, 10))
rows = math.ceil(len(num_cols) / 3)
for i, col in enumerate(num_cols, 1):
    plt.subplot(rows, 3, i)
    sns.histplot(df[col], kde=True, bins=30, color='skyblue')
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# Quantify skewness numerically
skew_values = df[num_cols].skew().sort_values(ascending=False)
print("\nSkewness of numerical features:\n", skew_values)

