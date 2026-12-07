import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/subscribers.csv")

# Remove subscriber ID
df = df.drop(columns=["subscriber_id"])

# Remove next-cycle recharge to avoid target leakage
df = df.drop(columns=["next_cycle_recharge_inr"])

# Separate features and target
X = df.drop(columns=["churned"])
y = df["churned"]

# Convert categorical columns
X = pd.get_dummies(X, drop_first=True)

# Display information
print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFirst 5 rows:")
print(X.head())

print("\nTarget Distribution:")
print(y.value_counts())

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate model
print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC Score:", round(
    roc_auc_score(y_test, y_prob), 4
))

print("\nRandom Forest Training Completed!")


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(importance.head(10).to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Features Influencing Customer Churn")
plt.tight_layout()

plt.savefig("feature_importance.png")
plt.show()

import os
import joblib

# Create models folder
os.makedirs("models", exist_ok=True)

# Save trained model
joblib.dump(model, "models/churn_model.pkl")

# Save feature names
joblib.dump(
    list(X_train.columns),
    "models/feature_names.pkl"
)

print("\nModel saved successfully!")
print("Location: models/churn_model.pkl")