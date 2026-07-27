# ==========================================
# Exploratory Data Analysis (EDA) Script
# ==========================================

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Settings for better visuals
pd.set_option('display.max_columns', None)
sns.set(style='whitegrid', palette='pastel')

# Load dataset
df = pd.read_csv('balanced_small_business_loans.csv')

# -------------------------------
# 1. Basic Info
# -------------------------------
print("🔹 Shape of dataset:", df.shape)
print("\n🔹 Data types:\n", df.dtypes)
print("\n🔹 Missing values:\n", df.isnull().sum())
print("\n🔹 Duplicate rows:", df.duplicated().sum())

# -------------------------------
# 2. Descriptive Statistics
# -------------------------------
print("\n🔹 Summary statistics for numerical columns:\n", df.describe())

# -------------------------------
# 3. Check Target Variable
# -------------------------------
target_col = 'loan_status'  # Change this if your target is named differently
if target_col in df.columns:
    print("\n🔹 Target distribution:\n", df[target_col].value_counts(normalize=True) * 100)
    sns.countplot(x=target_col, data=df)
    plt.title('Target Variable Distribution')
    plt.show()
else:
    print("⚠️ Target column not found. Please specify the correct target variable name.")

# -------------------------------
# 4. Handling Missing Values
# -------------------------------
missing = df.isnull().sum()
missing = missing[missing > 0]
if not missing.empty:
    plt.figure(figsize=(8, 4))
    missing.sort_values().plot(kind='barh', color='skyblue')
    plt.title("Missing Values per Column")
    plt.show()

# -------------------------------
# 5. Numerical Features Analysis
# -------------------------------
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in num_cols:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col].dropna(), kde=True)
    plt.title(f'Distribution of {col}')
    plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap (Numerical Features)")
plt.show()

# -------------------------------
# 6. Categorical Features Analysis
# -------------------------------
cat_cols = df.select_dtypes(include=['object']).columns

for col in cat_cols:
    plt.figure(figsize=(6, 4))
    sns.countplot(y=col, data=df, order=df[col].value_counts().index)
    plt.title(f'Category Counts: {col}')
    plt.show()

# -------------------------------
# 7. Relationship between Variables
# -------------------------------
if target_col in df.columns:
    for col in num_cols:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=target_col, y=col, data=df)
        plt.title(f'{col} vs {target_col}')
        plt.show()

    for col in cat_cols:
        plt.figure(figsize=(6, 4))
        sns.countplot(x=col, hue=target_col, data=df)
        plt.title(f'{col} vs {target_col}')
        plt.xticks(rotation=30)
        plt.show()

# -------------------------------
# 8. Outlier Detection
# -------------------------------
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[num_cols])
plt.title("Boxplot for Outlier Detection (Numerical Columns)")
plt.show()

# -------------------------------
# 9. Correlation with Target
# -------------------------------
if target_col in df.columns:
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=['int64', 'float64'])

    if target_col in numeric_df.columns:
        corr_with_target = numeric_df.corr()[target_col].sort_values(ascending=False)
        print("\n🔹 Correlation with target:\n", corr_with_target)
    else:
        print("\nℹ️ Target column is not numeric, using encoded version for correlation.")

        # Encode target temporarily for correlation
        df_encoded = df.copy()
        df_encoded[target_col] = df_encoded[target_col].astype('category').cat.codes

        corr_with_target = df_encoded[numeric_df.columns.tolist() + [target_col]].corr()[target_col].sort_values(ascending=False)
        print("\n🔹 Correlation with target (using encoded target):\n", corr_with_target)
else:
    print("\n⚠️ Target column not found. Please check the name.")

# -------------------------------
# 10. Summary & Next Steps
# -------------------------------
print("\n✅ EDA Completed Successfully!")

print("""
Next Steps:
1. Handle missing values and outliers.
2. Encode categorical variables.
3. Normalize or scale numerical features if needed.
4. Split into train/test and try algorithms like:
   - Logistic Regression (if target is binary)
   - Random Forest / XGBoost (if data is complex)
   - KNN or SVM (if features are numerical and scaled)
""")
