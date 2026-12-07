
import pandas as pd
import joblib
import os

# Load tuned model and threshold
saved = joblib.load("models/tuned_churn_model.pkl")

model = saved["model"]
threshold = saved["threshold"]

# Load test data
X_test = pd.read_csv("data/clean/X_test.csv")
y_test = pd.read_csv("data/clean/y_test.csv").squeeze()

# Get feature names after preprocessing
preprocessor = model.named_steps["preprocessor"]
estimator = model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()

# Calculate feature importance
if hasattr(estimator, "feature_importances_"):
    importance = estimator.feature_importances_
else:
    importance = abs(estimator.coef_[0])

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

# Save feature importance
os.makedirs("reports", exist_ok=True)

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

print("TOP 10 IMPORTANT FEATURES")
print(importance_df.head(10).to_string(index=False))

# Generate churn predictions
probabilities = model.predict_proba(X_test)[:, 1]

predictions = (probabilities >= threshold).astype(int)

results = pd.DataFrame({
    "row_number": range(1, len(X_test) + 1),
    "actual_churn": y_test,
    "churn_probability": probabilities,
    "predicted_churn": predictions
})

results.to_csv(
    "reports/test_predictions.csv",
    index=False
)

print("\nSelected threshold:", threshold)
print("Total predictions:", len(results))
print("Predicted churn cases:", int(predictions.sum()))

print("\nPREDICTIONS GENERATED SUCCESSFULLY!")
