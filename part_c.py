
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load subscriber data
subs = pd.read_csv("data/clean/subscribers_clean.csv")

# 2. Select the three required features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subs[features].copy()

# 3. Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Test K values from 2 to 8
results = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })

# 5. Display results
results_df = pd.DataFrame(results)

print("\nK-MEANS CLUSTERING RESULTS")
print(results_df.round(3).to_string(index=False))

# 6. Save results
results_df.to_csv("outputs/kmeans_metrics.csv", index=False)

print("\nK-means results saved successfully!")
