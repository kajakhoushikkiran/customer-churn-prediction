
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Load data
subs = pd.read_csv("data/clean/subscribers_clean.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subs[features]

# 2. Standardize and fit K-means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subs["segment_id"] = kmeans.fit_predict(X_scaled)

# 3. Profile each segment
profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

# 4. Assign business names
premium_id = profile.loc[
    profile["mean_monthly_recharge"].idxmax(), "segment_id"
]

at_risk_id = profile.loc[
    profile["churn_rate"].idxmax(), "segment_id"
]

names = {}
actions = {}

for _, row in profile.iterrows():
    sid = int(row["segment_id"])

    if sid == premium_id:
        names[sid] = "Premium"
        actions[sid] = "Offer loyalty rewards and premium benefits"

    elif sid == at_risk_id:
        names[sid] = "At-Risk"
        actions[sid] = "Prioritize retention calls and suitable offers"

    elif row["mean_weekly_hours"] >= profile[
        profile["segment_id"] != premium_id
    ]["mean_weekly_hours"].median():
        names[sid] = "Engaged"
        actions[sid] = "Encourage continued engagement with relevant plans"

    else:
        names[sid] = "Casual"
        actions[sid] = "Offer suitable plans to increase engagement"

profile["segment_name"] = profile["segment_id"].map(names)
profile["recommended_action"] = profile["segment_id"].map(actions)

# 5. Display segment profile
print("\nSEGMENT PROFILES")
print(profile.round(3).to_string(index=False))

# 6. Save all subscriber assignments
subs["segment_name"] = subs["segment_id"].map(names)

segments = subs[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments.to_csv("outputs/segments.csv", index=False)

print("\nSaved outputs/segments.csv")
print("Total subscribers:", len(segments))

# 7. Assign a new subscriber by hand
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[features])

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_id = int(np.argmin(distances))

predicted_id = int(kmeans.predict(new_scaled)[0])

print("\nNEW SUBSCRIBER ASSIGNMENT")
for sid, distance in enumerate(distances):
    print(f"Segment {sid}: distance = {distance:.4f}")

print("Nearest segment:", nearest_id)
print("Nearest distance:", round(distances[nearest_id], 4))
print("KMeans predict result:", predicted_id)
print("Segment name:", names[predicted_id])

assert nearest_id == predicted_id

print("\nManual assignment agrees with kmeans.predict()!")
