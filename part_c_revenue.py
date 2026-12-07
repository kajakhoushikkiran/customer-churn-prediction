
import pandas as pd
import joblib

# 1. Load the saved Ridge model
ridge_model = joblib.load("outputs/best_ridge_model.joblib")

# 2. Load subscriber and test data
subs = pd.read_csv("data/clean/subscribers_clean.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

# 3. Get all 480 test subscribers
test_data = test_scores.merge(
    subs,
    on="subscriber_id",
    how="left",
    suffixes=("_test", "_data")
)

test_data = test_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

assert len(test_data) == 480

# 4. Predict next-cycle recharge for every test subscriber
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

test_data["predicted_next_recharge_inr"] = (
    ridge_model.predict(test_data[features])
)

# 5. Calculate revenue at risk
test_data["revenue_at_risk_inr"] = (
    test_data["churn_probability"]
    * test_data["predicted_next_recharge_inr"]
)

# 6. Select the top 15 subscribers
priority = test_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# 7. Prepare required output columns
priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned_test"
    ]
].rename(columns={"churned_test": "churned"})

# 8. Save the priority list
priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

# 9. Display results
print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(priority.round(2).to_string(index=False))

print("\nTOTAL REVENUE AT RISK:")
print(
    round(priority["revenue_at_risk_inr"].sum(), 2),
    "INR"
)

actually_churned = int(priority["churned"].sum())

print("\nNUMBER OF ACTUALLY CHURNED SUBSCRIBERS:")
print(actually_churned, "out of 15")

print("\nSaved: outputs/retention_priority.csv")
print("\nPART C REVENUE AT RISK FINISHED.")
