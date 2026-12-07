
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load training and testing data
X_train = pd.read_csv("data/clean/X_train.csv")
X_test = pd.read_csv("data/clean/X_test.csv")
y_train = pd.read_csv("data/clean/y_train.csv").squeeze()
y_test = pd.read_csv("data/clean/y_test.csv").squeeze()

# Separate training and validation data
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Identify column types
numeric = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

# Model pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Hyperparameter tuning
parameters = [
    {
        "model": [LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )],
        "model__C": [0.1, 1, 10]
    },
    {
        "model": [RandomForestClassifier(
            class_weight="balanced",
            random_state=42
        )],
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10, 20]
    }
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    pipeline,
    parameters,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

print("Tuning models...")
search.fit(X_subtrain, y_subtrain)

best_model = search.best_estimator_

print("\nBest parameters:", search.best_params_)
print("Best CV ROC-AUC:", round(search.best_score_, 4))

# Select threshold using validation data
val_probabilities = best_model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.10, 0.91, 0.05)
best_threshold = 0.50
best_f1 = -1

for threshold in thresholds:
    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    score = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("\nSelected threshold:", round(best_threshold, 2))
print("Validation F1:", round(best_f1, 4))

# Final test evaluation
test_probabilities = best_model.predict_proba(X_test)[:, 1]
test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL TEST RESULTS")
print("Precision:", round(precision_score(
    y_test, test_predictions, zero_division=0
), 4))
print("Recall:", round(recall_score(
    y_test, test_predictions, zero_division=0
), 4))
print("F1 Score:", round(f1_score(
    y_test, test_predictions, zero_division=0
), 4))
print("ROC-AUC:", round(roc_auc_score(
    y_test, test_probabilities
), 4))

# Save model and threshold
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": best_model,
        "threshold": best_threshold
    },
    "models/tuned_churn_model.pkl"
)

print("\nTUNED MODEL SAVED SUCCESSFULLY!")
