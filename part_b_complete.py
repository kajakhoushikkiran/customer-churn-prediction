
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

os.makedirs("outputs", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1. LOAD DATA
print("\n1. LOADING DATA")

subs = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

AS_OF = pd.Timestamp("2026-03-31")

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)
recharges["status"] = recharges["status"].astype(str).str.lower().str.strip()

# Keep recharge records available by the prediction date
recharges = recharges[
    recharges["recharge_date"].notna()
    & (recharges["recharge_date"] <= AS_OF)
].copy()

six_month_start = AS_OF - pd.DateOffset(months=6)
recent = recharges[
    recharges["recharge_date"] >= six_month_start
].copy()

success = recent[recent["status"] == "success"]
failed = recent[recent["status"].isin(["failed", "failure"])]

n_success = success.groupby("subscriber_id").size().rename("n_success_6m")
n_failed = failed.groupby("subscriber_id").size().rename("n_failed_6m")

last_success = (
    recharges[recharges["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
)

recency = (
    (AS_OF - last_success).dt.days
    .rename("recency_days")
)

features_recharge = pd.concat(
    [n_success, n_failed, recency], axis=1
)

subs = subs.merge(
    features_recharge,
    on="subscriber_id",
    how="left"
)
# Normalize categorical values
subs["city"] = subs["city"].astype(str).str.strip().str.title()

city_mapping = {
    "Hyd": "Hyderabad",
    "Madras": "Chennai",
    "New Delhi": "Delhi"
}

subs["city"] = subs["city"].replace(city_mapping)

subs["auto_renew"] = (
    subs["auto_renew"].astype(str).str.strip().str.lower()
    .map({"y": "Yes", "yes": "Yes", "n": "No", "no": "No"})
)

subs["payment_mode"] = (
    subs["payment_mode"].astype(str).str.strip().str.title()
)

subs["plan_id"] = subs["plan_id"].astype(str).str.strip()

subs["n_success_6m"] = subs["n_success_6m"].fillna(0)
subs["n_failed_6m"] = subs["n_failed_6m"].fillna(0)

print("Subscribers:", len(subs))
print("Recharge features added.")
print("Missing recency values:", subs["recency_days"].isna().sum())

# 2. FEATURES AND LEAKAGE EXPERIMENT
print("\n2. FEATURE PREPARATION")

numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_failed_6m", "n_success_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]

leakage_features = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

target = "churned"

X = subs[numeric_features + categorical_features].copy()
y = subs[target].astype(int)

# Split: 20% test first, then 25% of remaining for validation
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval,
    test_size=0.25,
    stratify=y_trainval,
    random_state=42
)

print("Train:", len(X_train), "Churners:", int(y_train.sum()))
print("Validation:", len(X_val), "Churners:", int(y_val.sum()))
print("Test:", len(X_test), "Churners:", int(y_test.sum()))

# Save split data
X_train.to_csv("data/clean/part_b_X_train.csv", index=False)
X_val.to_csv("data/clean/part_b_X_validation.csv", index=False)
X_test.to_csv("data/clean/part_b_X_test.csv", index=False)
y_train.to_csv("data/clean/part_b_y_train.csv", index=False)
y_val.to_csv("data/clean/part_b_y_validation.csv", index=False)
y_test.to_csv("data/clean/part_b_y_test.csv", index=False)

# Leakage demonstration
print("\nLEAKAGE EXPERIMENT")

X_leaky = subs[
    numeric_features + categorical_features + leakage_features
].copy()

Xl_trainval, Xl_test, yl_trainval, yl_test = train_test_split(
    X_leaky, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

Xl_train, Xl_val, yl_train, yl_val = train_test_split(
    Xl_trainval, yl_trainval,
    test_size=0.25,
    stratify=yl_trainval,
    random_state=42
)

leaky_numeric = numeric_features + ["next_cycle_recharge_inr"]
leaky_categorical = categorical_features + ["closure_request_logged"]

leaky_preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), leaky_numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), leaky_categorical)
])

leaky_model = Pipeline([
    ("preprocess", leaky_preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100, random_state=42
    ))
])

leaky_model.fit(Xl_train, yl_train)
leaky_pred = leaky_model.predict(Xl_val)

print("With leakage accuracy:", round(
    accuracy_score(yl_val, leaky_pred), 3
))
print("With leakage churn F1:", round(
    f1_score(yl_val, leaky_pred), 3
))

# 3. PREPROCESSING WITHOUT LEAKAGE
print("\n3. PREPROCESSING")

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Fit preprocessing on training rows only
preprocessor.fit(X_train)

transformed_train = preprocessor.transform(X_train)
feature_names = preprocessor.get_feature_names_out()

print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Transformed output columns:", len(feature_names))

age_median = preprocessor.named_transformers_["num"] \
    .named_steps["imputer"].statistics_[1]

tenure_mean = preprocessor.named_transformers_["num"] \
    .named_steps["scaler"].mean_[0]

print("Learned age median:", age_median)
print("Scaler learned tenure mean:", round(tenure_mean, 2))
print("Full-data tenure mean:", round(subs["tenure_months"].mean(), 2))

# 4. BASELINES AND SIMPLE MODELS
print("\n4. BASELINES AND SIMPLE MODELS")

def report_model(name, model, train_data, train_labels,
                 val_data, val_labels):
    model.fit(train_data, train_labels)
    pred = model.predict(val_data)

    print("\n", name)
    print("Training accuracy:", round(
        model.score(train_data, train_labels), 3
    ))
    print("Validation accuracy:", round(
        accuracy_score(val_labels, pred), 3
    ))
    print("Validation precision:", round(
        precision_score(val_labels, pred, zero_division=0), 3
    ))
    print("Validation recall:", round(
        recall_score(val_labels, pred, zero_division=0), 3
    ))
    print("Validation churn F1:", round(
        f1_score(val_labels, pred, zero_division=0), 3
    ))
    return model


majority = DummyClassifier(strategy="most_frequent")
report_model(
    "Majority baseline", majority,
    X_train, y_train, X_val, y_val
)

lr_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

report_model(
    "Logistic Regression", lr_pipeline,
    X_train, y_train, X_val, y_val
)

tree_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

report_model(
    "Decision Tree", tree_pipeline,
    X_train, y_train, X_val, y_val
)

rf_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100, random_state=42
    ))
])

report_model(
    "Random Forest", rf_pipeline,
    X_train, y_train, X_val, y_val
)

# Decision tree depth experiment
print("\nDECISION TREE DEPTH EXPERIMENT")

for depth in range(1, 11):
    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=depth, random_state=42
        ))
    ])
    pipe.fit(X_train, y_train)

    train_acc = pipe.score(X_train, y_train)
    val_pred = pipe.predict(X_val)

    print(
        "Depth:", depth,
        "| Train accuracy:", round(train_acc, 3),
        "| Validation F1:", round(
            f1_score(y_val, val_pred, zero_division=0), 3
        )
    )

# 5. CROSS-VALIDATION GRID SEARCH
print("\n5. GRID SEARCH")

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

lr_grid_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

lr_grid = GridSearchCV(
    lr_grid_pipeline,
    {"model__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv,
    n_jobs=1,
    pre_dispatch=1
)

lr_grid.fit(X_train, y_train)

rf_grid_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_grid = GridSearchCV(
    rf_grid_pipeline,
    {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5]
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=False
)

rf_grid.fit(X_train, y_train)

print("\nLogistic Regression")
print("Combinations:", len(lr_grid.cv_results_["params"]))
print("Best parameters:", lr_grid.best_params_)
print("Best CV F1:", round(lr_grid.best_score_, 3))
print("CV F1 standard deviation:", round(
    lr_grid.cv_results_["std_test_score"][lr_grid.best_index_], 3
))

print("\nRandom Forest")
print("Combinations:", len(rf_grid.cv_results_["params"]))
print("Model fits:", len(rf_grid.cv_results_["params"]) * 5)
print("Best parameters:", rf_grid.best_params_)
print("Best CV F1:", round(rf_grid.best_score_, 3))
print("CV F1 standard deviation:", round(
    rf_grid.cv_results_["std_test_score"][rf_grid.best_index_], 3
))

# 6. COST-BASED THRESHOLD SELECTION
print("\n6. THRESHOLD SELECTION")

def find_best_threshold(model, X_validation, y_validation):
    probabilities = model.predict_proba(X_validation)[:, 1]
    rows = []

    for threshold in np.arange(0.10, 0.901, 0.05):
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_validation, predictions, labels=[0, 1]
        ).ravel()

        cost = 1200 * fn + 300 * fp

        rows.append({
            "threshold": round(float(threshold), 2),
            "cost": int(cost),
            "precision": precision_score(
                y_validation, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_validation, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_validation, predictions, zero_division=0
            )
        })

    table = pd.DataFrame(rows)
    best = table.loc[table["cost"].idxmin()]

    print(table.to_string(index=False))
    print("Selected threshold:", best["threshold"])
    print("Validation cost:", best["cost"])

    return float(best["threshold"]), table


lr_threshold, lr_cost_table = find_best_threshold(
    lr_grid.best_estimator_, X_val, y_val
)

rf_threshold, rf_cost_table = find_best_threshold(
    rf_grid.best_estimator_, X_val, y_val
)

lr_cost_table.to_csv("outputs/logistic_threshold_costs.csv", index=False)
rf_cost_table.to_csv("outputs/random_forest_threshold_costs.csv", index=False)

# Choose model using validation cost only
lr_val_cost = int(lr_cost_table["cost"].min())
rf_val_cost = int(rf_cost_table["cost"].min())

if lr_val_cost <= rf_val_cost:
    selected_name = "Logistic Regression"
    selected_model = lr_grid.best_estimator_
    selected_threshold = lr_threshold
else:
    selected_name = "Random Forest"
    selected_model = rf_grid.best_estimator_
    selected_threshold = rf_threshold

print("\nSELECTED MODEL:", selected_name)
print("Selected threshold:", selected_threshold)

# 7. FINAL TEST EVALUATION
print("\n7. FINAL TEST EVALUATION")

def test_report(name, model, threshold):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    cost = 1200 * fn + 300 * fp

    print("\n", name)
    print("TN, FP, FN, TP:", tn, fp, fn, tp)
    print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
    print("Precision:", round(
        precision_score(y_test, predictions, zero_division=0), 3
    ))
    print("Recall:", round(
        recall_score(y_test, predictions, zero_division=0), 3
    ))
    print("F1:", round(
        f1_score(y_test, predictions, zero_division=0), 3
    ))
    print("Total cost: INR", cost)

    return probabilities, predictions, cost


lr_prob, lr_pred, lr_test_cost = test_report(
    "Tuned Logistic Regression", lr_grid.best_estimator_, lr_threshold
)

rf_prob, rf_pred, rf_test_cost = test_report(
    "Tuned Random Forest", rf_grid.best_estimator_, rf_threshold
)

selected_prob, selected_pred, selected_test_cost = test_report(
    "Selected model", selected_model, selected_threshold
)

# Save selected model pipeline
joblib.dump(selected_model, "outputs/churn_model.joblib")

# Save selected model test scores
test_scores = pd.DataFrame({
    "subscriber_id": subs.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": selected_prob,
    "churned": y_test.values
})

test_scores.to_csv("outputs/test_scores.csv", index=False)

# Save test scores for both models as well
pd.DataFrame({
    "subscriber_id": subs.loc[X_test.index, "subscriber_id"].values,
    "logistic_churn_probability": lr_prob,
    "random_forest_churn_probability": rf_prob,
    "churned": y_test.values
}).to_csv("outputs/both_model_test_probabilities.csv", index=False)

# 8. FEATURE IMPORTANCE AND MODEL EXPLANATION
print("\n8. FEATURE IMPORTANCE")

rf_best = rf_grid.best_estimator_
rf_model = rf_best.named_steps["model"]
rf_names = rf_best.named_steps["preprocess"].get_feature_names_out()

importance = pd.DataFrame({
    "feature": rf_names,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop five Random Forest features:")
print(importance.head(5).to_string(index=False))

importance.to_csv("outputs/random_forest_feature_importance.csv", index=False)

lr_best = lr_grid.best_estimator_
lr_model = lr_best.named_steps["model"]
lr_names = lr_best.named_steps["preprocess"].get_feature_names_out()

coefficients = pd.DataFrame({
    "feature": lr_names,
    "coefficient": lr_model.coef_[0]
}).sort_values("coefficient", key=abs, ascending=False)

print("\nLogistic Regression coefficients:")
print(coefficients.head(10).to_string(index=False))

coefficients.to_csv("outputs/logistic_regression_coefficients.csv", index=False)

# Save run summary
with open("outputs/part_b_summary.txt", "w", encoding="utf-8") as file:
    file.write(f"Selected model: {selected_name}\n")
    file.write(f"Selected threshold: {selected_threshold}\n")
    file.write(f"Validation cost: {min(lr_val_cost, rf_val_cost)}\n")
    file.write(f"Test cost: {selected_test_cost}\n")
    file.write(f"Logistic CV F1: {lr_grid.best_score_}\n")
    file.write(f"Random Forest CV F1: {rf_grid.best_score_}\n")

print("\nPART B SCRIPT FINISHED.")
print("Check the outputs folder.")
