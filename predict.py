import pandas as pd
import joblib

# Load trained model and feature names
model = joblib.load("models/churn_model.pkl")
feature_names = joblib.load("models/feature_names.pkl")

print("\n================================")
print(" CUSTOMER CHURN PREDICTION SYSTEM")
print("================================\n")

# Collect customer information
customer = {
    "city": input("Enter city: "),
    "plan_id": input("Enter plan ID: "),
    "tenure_months": float(input("Enter tenure months: ")),
    "age": float(input("Enter age: ")),
    "payment_mode": input("Enter payment mode: "),
    "auto_renew": input("Auto renew (Yes/No): "),
    "add_on_bundle": input("Add-on bundle: "),
    "monthly_recharge_inr": float(input("Monthly recharge INR: ")),
    "hours_watched_per_week": float(input("Hours watched per week: ")),
    "hd_hours_per_week": float(input("HD hours per week: ")),
    "sports_hours_per_week": float(input("Sports hours per week: ")),
    "channels_watched": float(input("Channels watched: ")),
    "support_calls_90d": float(input("Support calls in 90 days: ")),
    "closure_request_logged": input("Closure request logged (Yes/No): ")
}

# Convert input into DataFrame
customer_df = pd.DataFrame([customer])

# Encode categorical columns
customer_df = pd.get_dummies(customer_df, drop_first=True)

# Match training columns
customer_df = customer_df.reindex(
    columns=feature_names,
    fill_value=0
)

# Predict churn
prediction = model.predict(customer_df)[0]
probability = model.predict_proba(customer_df)[0][1]

# Display result
print("\n================================")
print("         PREDICTION RESULT")
print("================================")

print(f"Churn probability: {probability:.2%}")

if prediction == 1:
    print("Result: CUSTOMER LIKELY TO CHURN")
else:
    print("Result: CUSTOMER LIKELY TO STAY")

print("================================")