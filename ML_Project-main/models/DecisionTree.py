# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("balanced_small_business_loans.csv")

# Check data info
print("Shape of data:", data.shape)
print(data.head())

# Handle missing values (fill or drop)
print("\nMissing values per column:\n", data.isnull().sum().sort_values(ascending=False).head(20))
data = data.dropna()  # you can also use fillna(data.mean()) if you prefer

# Encode categorical columns (convert text → numbers)
label_encoders = {}
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# Separate features (X) and target (y)
X = data.drop("loan_status", axis=1)
y = data["loan_status"]

# Split data into training & testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and train the Random Forest model
clf = DecisionTreeClassifier(
    criterion='entropy',  
    random_state=42
)

# Fit the classifier to the training data
clf.fit(X_train, y_train)

# Make Predictions
y_pred = clf.predict(X_test)

# Evaluate model
print("\n✅ Model Evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Show important features
# importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
# print("\nTop 10 Important Features:\n", importances.head(10))
# plt.figure(figsize=(10,6))
# importances.head(10).plot(kind='bar')
# plt.title("Top 10 Feature Importances")
# plt.show()


