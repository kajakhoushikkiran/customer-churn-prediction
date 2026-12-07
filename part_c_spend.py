
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==========================================
# 1. LOAD DATA
# ==========================================

subs = pd.read_csv("data/clean/subscribers_clean.csv")

print("\n1. COLLINEARITY ANALYSIS")

corr_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr = subs[corr_features].corr()

print("\nCORRELATION MATRIX")
print(corr.round(3))

print("\nCORRELATION PAIRS ABOVE 0.9")
for i in range(len(corr_features)):
    for j in range(i + 1, len(corr_features)):
        value = corr.iloc[i, j]
        if abs(value) > 0.9:
            print(
                corr_features[i],
                "<->",
                corr_features[j],
                ":",
                round(value, 3)
            )

corr.to_csv("outputs/correlation_matrix.csv")

# ==========================================
# 2. PREPARE SPEND MODEL DATA
# ==========================================

print("\n2. SPEND MODEL")

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# Use only subscribers who have not churned
active = subs[subs["churned"] == 0].copy()

X = active[features]
y = active[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))

# ==========================================
# 3. CREATE PIPELINES
# ==========================================

alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# ==========================================
# 4. TRAIN AND TUNE MODELS
# ==========================================

print("\n3. TRAINING REGRESSION MODELS")

ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=1
)

lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=1
)

linear_pipeline.fit(X_train, y_train)
ridge_search.fit(X_train, y_train)
lasso_search.fit(X_train, y_train)

models = {
    "Linear Regression": (
        linear_pipeline,
        cross_val_score(
            linear_pipeline, X_train, y_train,
            cv=5, scoring="r2"
        ).mean(),
        None
    ),
    "Ridge": (
        ridge_search.best_estimator_,
        ridge_search.best_score_,
        ridge_search.best_params_["model__alpha"]
    ),
    "Lasso": (
        lasso_search.best_estimator_,
        lasso_search.best_score_,
        lasso_search.best_params_["model__alpha"]
    )
}

# ==========================================
# 5. EVALUATE ALL MODELS
# ==========================================

print("\n4. MODEL EVALUATION")

metrics = []

for name, (model, cv_r2, alpha) in models.items():

    predictions = model.predict(X_test)

    test_r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("\n", name)
    if alpha is not None:
        print("Best alpha:", alpha)

    print("Cross-validated R2:", round(cv_r2, 4))
    print("Test R2:", round(test_r2, 4))
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))

    metrics.append({
        "model": name,
        "best_alpha": alpha,
        "cv_r2": cv_r2,
        "test_r2": test_r2,
        "MAE": mae,
        "RMSE": rmse
    })

metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv("outputs/spend_model_metrics.csv", index=False)

# ==========================================
# 6. LASSO ZERO COEFFICIENTS
# ==========================================

print("\n5. LASSO COEFFICIENTS")

lasso_model = lasso_search.best_estimator_
lasso_coefficients = lasso_model.named_steps["model"].coef_

lasso_df = pd.DataFrame({
    "feature": features,
    "coefficient": lasso_coefficients
})

print(lasso_df.to_string(index=False))

print("\nFeatures with exactly zero coefficients:")
print(
    lasso_df.loc[
        lasso_df["coefficient"] == 0,
        "feature"
    ].tolist()
)

lasso_df.to_csv("outputs/lasso_coefficients.csv", index=False)

# ==========================================
# 7. STABILITY EXPERIMENT
# ==========================================

print("\n6. STABILITY EXPERIMENT")

linear_values = []
ridge_values = []

feature_index = features.index("hours_watched_per_week")

for k in range(5):

    sample_X = X_train.sample(frac=0.8, random_state=k)
    sample_y = y_train.loc[sample_X.index]

    # Linear Regression
    linear_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_stability.fit(sample_X, sample_y)

    linear_coef = linear_stability.named_steps[
        "model"
    ].coef_[feature_index]

    linear_values.append(linear_coef)

    # Ridge alpha = 30
    ridge_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_stability.fit(sample_X, sample_y)

    ridge_coef = ridge_stability.named_steps[
        "model"
    ].coef_[feature_index]

    ridge_values.append(ridge_coef)

    print(
        f"Sample {k}: "
        f"Linear={linear_coef:.4f}, "
        f"Ridge={ridge_coef:.4f}"
    )

print("\nPOPULATION STANDARD DEVIATION (ddof=0)")
print("Linear Regression:", np.std(linear_values, ddof=0))
print("Ridge:", np.std(ridge_values, ddof=0))

print("\nSAMPLE STANDARD DEVIATION (ddof=1)")
print("Linear Regression:", np.std(linear_values, ddof=1))
print("Ridge:", np.std(ridge_values, ddof=1))

stability_df = pd.DataFrame({
    "sample": range(5),
    "linear_coefficient": linear_values,
    "ridge_coefficient": ridge_values
})

stability_df.to_csv("outputs/stability_results.csv", index=False)

# ==========================================
# 8. SAVE BEST RIDGE MODEL
# ==========================================

joblib.dump(
    ridge_search.best_estimator_,
    "outputs/best_ridge_model.joblib"
)

print("\nBest Ridge model saved!")
print("PART C SPEND MODEL FINISHED.")
